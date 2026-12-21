"""
The NODES: each one is a step of the agent, written as a plain Python function.

Every node:
  * receives the current state (and the run's `config`)
  * does one job
  * returns a dict with ONLY the state keys it changes

The order the nodes run in is NOT decided here; that's the graph's job (graph.py).
Keeping "what each step does" separate from "what runs next" is the main idea
behind LangGraph.

Nodes in this file:
  planner       understand the question, rewrite follow-ups, make a plan
  human_review  pause and let the user approve, edit or cancel the plan
  researcher    let the LLM pick tools, run them safely, store the evidence
  grader        decide if the evidence is enough or another round is needed
  responder     write the answer with [n] citations
  fact_checker  verify the citations and claims, send back for one rewrite if needed
  finalize      attach the real source list, save the answer to the chat history
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Optional

from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from . import heuristics
from . import prompts as P
from .config import Settings
from .llm import LangChainLLM, LLMError
from .schemas import FactCheckReport, ResearchPlan, SufficiencyVerdict
from .state import Evidence, ResearchState, ToolCallRecord
from .tools.base import ToolRegistry

MAX_QUESTION_CHARS = 2000


@dataclass
class AgentDeps:
    """Everything the nodes need from outside: settings, the LLM (None = offline) and the tools."""
    settings: Settings
    llm: Optional[LangChainLLM]
    tools: ToolRegistry


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def runtime_option(config: Optional[RunnableConfig], key: str, default: Any) -> Any:
    """Per-run switches (e.g. require_approval) arrive in config["configurable"]."""
    value = ((config or {}).get("configurable") or {}).get(key)
    return default if value is None else value


def latest_user_message(messages: list[AnyMessage]) -> str:
    for message in reversed(messages):
        if message.type == "human":
            return message.text
    return ""


def format_history(messages: list[AnyMessage], limit: int = 6, max_chars: int = 600) -> str:
    """The last few chat messages (excluding the newest question) as plain text for prompts."""
    earlier = messages[:-1] if messages and messages[-1].type == "human" else messages
    lines = []
    for message in earlier[-limit:]:
        who = "User" if message.type == "human" else "Assistant"
        text = message.text.replace("\n", " ")
        lines.append(f"{who}: {text[:max_chars]}{'...' if len(text) > max_chars else ''}")
    return "\n".join(lines) or "(no earlier messages)"


def format_evidence(evidence: list[Evidence], max_chars: int = 700) -> str:
    if not evidence:
        return "(no evidence)"
    return "\n\n".join(
        f"[{e['id']}] {e['title']} ({e['tool']}) {e['url']}\n{e['snippet'][:max_chars]}" for e in evidence)


def current_turn(state: ResearchState) -> int:
    return state.get("turn", 0) + 1


def evidence_for_prompt(state: ResearchState, limit: int = 20) -> list[Evidence]:
    """The evidence the writer and fact-checker are allowed to use.

    New research: only what was found THIS turn, so sources from earlier, unrelated
    questions can't leak into the answer. A "reuse" follow-up (e.g. "summarise
    that"): the most recent earlier sources, since no new search was done.
    """
    turn = current_turn(state)
    evidence = state.get("evidence", [])
    if state.get("mode") == "reuse":
        return [e for e in reversed(evidence) if e["turn"] != turn][:limit]
    return [e for e in evidence if e["turn"] == turn][:limit]


def short_tool_error(error: str) -> str:
    """'ToolError: DuckDuckGo search failed: <long details>' -> 'DuckDuckGo search failed'."""
    text = error.split("ToolError: ", 1)[-1]
    text = text.split(" | ")[0]
    head = text.split(": ")[0]
    return head[:90]


def add_trace(state: ResearchState, node: str) -> list[str]:
    return [*state.get("trace", []), node]


# ----------------------------------------------------------------------------
# The nodes
# ----------------------------------------------------------------------------
class ResearchNodes:
    def __init__(self, deps: AgentDeps):
        self.deps = deps

    @property
    def llm(self) -> Optional[LangChainLLM]:
        return self.deps.llm

    # 1. PLANNER ---------------------------------------------------------------
    def planner(self, state: ResearchState, config: RunnableConfig) -> dict:
        question = latest_user_message(state.get("messages", [])).strip()
        evidence = state.get("evidence", [])
        topic = state.get("topic", "")

        # Reset all turn-level fields so nothing leaks from the previous question.
        reset = {"question": question, "plan": [], "plan_status": "auto", "open_questions": [],
                 "research_rounds": 0, "grade": {}, "draft": "", "revisions": 0, "fact_check": {},
                 "tool_log": [], "notices": [], "trace": ["planner"], "final_answer": ""}

        # Error case: empty or oversized input. Handled inside the graph, not with a crash.
        if not question:
            return {**reset, "mode": "invalid", "standalone_question": "",
                    "final_answer": "Your message was empty. Please type a research question."}
        if len(question) > MAX_QUESTION_CHARS:
            return {**reset, "mode": "invalid", "standalone_question": "",
                    "final_answer": (f"That message is {len(question)} characters long. Please keep "
                                     f"questions under {MAX_QUESTION_CHARS} characters.")}

        notices: list[str] = []
        if self.llm:
            try:
                plan = self.llm.structured(ResearchPlan, P.PLANNER_SYSTEM, P.PLANNER_USER.format(
                    history=format_history(state.get("messages", [])),
                    source_count=len(evidence), question=question))
            except LLMError as exc:
                notices.append(f"The AI planner was unavailable ({exc}), so a simpler rule-based plan was used.")
                plan = heuristics.plan(question, topic, bool(evidence))
        else:
            plan = heuristics.plan(question, topic, bool(evidence))

        # Guardrails on the LLM's output: never trust it blindly.
        mode = plan.mode
        if mode == "reuse" and not evidence:
            mode = "research"   # nothing to reuse yet
        standalone = plan.standalone_question.strip() or question
        subs, seen = [], set()
        for sub in plan.sub_questions:
            text = sub.question.strip()
            if text and text.lower() not in seen:
                seen.add(text.lower())
                subs.append({"question": text, "why": sub.why.strip()})
        if mode == "research" and not subs:
            subs = [{"question": standalone, "why": "Answer the question directly."}]
        subs = subs[:4]

        return {**reset, "mode": mode, "standalone_question": standalone, "plan": subs,
                "open_questions": [s["question"] for s in subs], "notices": notices}

    # 2. HUMAN REVIEW (human-in-the-loop) ---------------------------------------
    def human_review(self, state: ResearchState, config: RunnableConfig) -> dict:
        # interrupt() pauses the whole graph here and saves the state to the checkpointer.
        # The value we pass is shown to the user. When the app resumes the graph with
        # Command(resume=...), interrupt() returns that value and the node carries on.
        #
        # Important LangGraph detail: on resume, this node runs again FROM THE TOP.
        # So nothing with side effects (API calls, appending to lists) may happen
        # before interrupt(), or it would happen twice.
        decision = interrupt({
            "type": "plan_approval",
            "question": state.get("standalone_question", ""),
            "plan": state.get("plan", []),
        })
        if isinstance(decision, str):
            decision = {"action": decision}
        action = (decision or {}).get("action", "approve")

        if action == "cancel":
            return {"plan_status": "cancelled", "trace": add_trace(state, "human_review"),
                    "final_answer": "Okay, I cancelled that research. Ask me something else whenever you like."}

        if action == "edit":
            edited = [q.strip() for q in decision.get("sub_questions", []) if q and q.strip()][:4]
            if edited:
                return {"plan_status": "edited", "trace": add_trace(state, "human_review"),
                        "plan": [{"question": q, "why": "Edited by the user."} for q in edited],
                        "open_questions": edited}

        return {"plan_status": "approved", "trace": add_trace(state, "human_review")}

    # 3. RESEARCHER (tool calling) ---------------------------------------------
    def researcher(self, state: ResearchState, config: RunnableConfig) -> dict:
        settings = self.deps.settings
        round_no = state.get("research_rounds", 0) + 1
        open_questions = state.get("open_questions") or [state.get("standalone_question", "")]
        max_calls = settings.max_tool_calls_per_round
        notices = list(state.get("notices", []))

        # Step A: the LLM decides which tools to call (native function calling).
        calls: list[dict] = []
        if self.llm:
            try:
                calls = self.llm.choose_tools(
                    P.RESEARCHER_SYSTEM.format(max_calls=max_calls),
                    P.RESEARCHER_USER.format(
                        standalone_question=state.get("standalone_question", ""),
                        open_questions="\n".join(f"- {q}" for q in open_questions)),
                    self.deps.tools.as_langchain_tools())
            except LLMError as exc:
                notices.append(f"The AI couldn't choose tools ({exc}), so default searches were used.")
        if not calls:  # offline mode, LLM failure, or the LLM chose nothing
            calls = heuristics.tool_calls(open_questions, max_calls)

        # Drop duplicate calls (same tool + same query) and respect the call budget.
        unique, seen = [], set()
        for call in calls:
            key = (call.get("name"), str((call.get("args") or {}).get("query", "")).lower().strip())
            if key not in seen:
                seen.add(key)
                unique.append(call)
        calls = unique[:max_calls]

        # Step B: run the calls in parallel. registry.run() never raises.
        simulate = runtime_option(config, "simulate_failure", settings.simulate_failure)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(
                lambda c: self.deps.tools.run(c.get("name", ""), c.get("args") or {}, simulate), calls))

        # Step C: turn results into numbered evidence (deduplicated by URL).
        turn = current_turn(state)
        evidence = [dict(e) for e in state.get("evidence", [])]
        by_url = {e["url"]: e for e in evidence}
        next_id = max((e["id"] for e in evidence), default=0) + 1
        log: list[ToolCallRecord] = list(state.get("tool_log", []))
        for result in results:
            for hit in result.hits:
                if hit.url in by_url:
                    by_url[hit.url]["turn"] = turn   # seen before: mark it relevant to this turn too
                    continue
                item: Evidence = {"id": next_id, "title": hit.title, "url": hit.url, "snippet": hit.snippet,
                                  "tool": result.used_fallback or result.tool,
                                  "query": result.args.get("query", ""), "turn": turn}
                evidence.append(item)
                by_url[hit.url] = item
                next_id += 1
            log.append({"tool": result.tool, "args": result.args, "status": result.status,
                        "attempts": result.attempts, "used_fallback": result.used_fallback,
                        "error": result.error, "results": len(result.hits), "round": round_no})
            if result.used_fallback:
                notices.append(f"{result.tool} failed ({short_tool_error(result.error)}), so I used "
                               f"{result.used_fallback} instead.")
            elif result.status == "failed":
                notices.append(f"{result.tool} failed and was skipped ({short_tool_error(result.error)}).")

        return {"evidence": evidence, "tool_log": log, "research_rounds": round_no,
                "open_questions": [], "notices": notices, "trace": add_trace(state, "researcher")}

    # 4. GRADER (decides the loop) ----------------------------------------------
    def grader(self, state: ResearchState, config: RunnableConfig) -> dict:
        turn = current_turn(state)
        turn_evidence = [e for e in state.get("evidence", []) if e["turn"] == turn]
        tried = [r["args"].get("query", "") for r in state.get("tool_log", [])]
        notices = list(state.get("notices", []))

        if self.llm and turn_evidence:
            try:
                verdict = self.llm.structured(SufficiencyVerdict, P.GRADER_SYSTEM, P.GRADER_USER.format(
                    standalone_question=state.get("standalone_question", ""),
                    plan="\n".join(f"- {s['question']}" for s in state.get("plan", [])),
                    tried=", ".join(tried) or "(none)", evidence=format_evidence(turn_evidence, 400)))
            except LLMError as exc:
                notices.append(f"The evidence check used a simple rule ({exc}).")
                verdict = heuristics.grade(state.get("standalone_question", ""), turn_evidence, tried)
        else:
            verdict = heuristics.grade(state.get("standalone_question", ""), turn_evidence, tried)

        tried_lower = {t.lower().strip() for t in tried}
        follow_ups = [q.strip() for q in verdict.follow_up_queries
                      if q.strip() and q.lower().strip() not in tried_lower][:3]
        grade = {"sufficient": verdict.sufficient, "missing": verdict.missing,
                 "follow_up_queries": follow_ups, "evidence_this_turn": len(turn_evidence)}
        return {"grade": grade, "open_questions": follow_ups, "notices": notices,
                "trace": add_trace(state, "grader")}

    # 5. RESPONDER ---------------------------------------------------------------
    def responder(self, state: ResearchState, config: RunnableConfig) -> dict:
        evidence = evidence_for_prompt(state)
        question = state.get("standalone_question", "")
        notices = list(state.get("notices", []))

        if not evidence:  # every tool failed: be honest instead of letting the LLM guess
            return {"draft": heuristics.answer(question, []), "trace": add_trace(state, "responder")}

        if not self.llm:
            return {"draft": heuristics.answer(question, evidence), "trace": add_trace(state, "responder")}

        fact_check = state.get("fact_check") or {}
        revision_note = ""
        if fact_check.get("send_back"):
            revision_note = P.REVISION_NOTE.format(
                feedback=fact_check.get("feedback", ""),
                claims="; ".join(fact_check.get("unsupported_claims", [])),
                draft=state.get("draft", ""))
        try:
            draft = self.llm.write(P.RESPONDER_SYSTEM, P.RESPONDER_USER.format(
                history=format_history(state.get("messages", [])), standalone_question=question,
                revision_note=revision_note, evidence=format_evidence(evidence)))
            draft = heuristics.normalize_citations(draft)
        except LLMError as exc:
            notices.append(f"The AI writer was unavailable ({exc}), so this answer was assembled "
                           "directly from the sources.")
            draft = heuristics.answer(question, evidence)
        return {"draft": draft, "notices": notices, "trace": add_trace(state, "responder")}

    # 6. FACT CHECKER --------------------------------------------------------------
    def fact_checker(self, state: ResearchState, config: RunnableConfig) -> dict:
        draft = state.get("draft", "")
        evidence = state.get("evidence", [])
        notices = list(state.get("notices", []))

        # Layer 1 (always): do the [n] citations point at sources the writer was given?
        report = heuristics.check_citations(draft, evidence_for_prompt(state))
        checked_by = "citation check"
        # Layer 2 (with an LLM): does each cited source actually support the claim?
        if self.llm and evidence and not report.unsupported_claims:
            try:
                report = self.llm.structured(FactCheckReport, P.FACT_CHECK_SYSTEM, P.FACT_CHECK_USER.format(
                    draft=draft, evidence=format_evidence(evidence_for_prompt(state))))
                checked_by = "citation check + AI fact-check"
            except LLMError as exc:
                notices.append(f"The AI fact-check was skipped ({exc}); citations were still checked.")

        passed = not report.unsupported_claims
        revisions = state.get("revisions", 0)
        send_back = (not passed) and revisions < self.deps.settings.max_revisions
        return {"fact_check": {"passed": passed, "send_back": send_back, "checked_by": checked_by,
                               "unsupported_claims": report.unsupported_claims, "feedback": report.feedback},
                "revisions": revisions + (1 if send_back else 0), "notices": notices,
                "trace": add_trace(state, "fact_checker")}

    # 7. FINALIZE ------------------------------------------------------------------
    def finalize(self, state: ResearchState, config: RunnableConfig) -> dict:
        mode = state.get("mode")
        if mode == "invalid" or state.get("plan_status") == "cancelled":
            text = state.get("final_answer", "")
        else:
            text = build_final_answer(state)
        update = {"final_answer": text, "messages": [AIMessage(content=text)],
                  "turn": state.get("turn", 0) + 1, "trace": add_trace(state, "finalize")}
        if mode in ("research", "reuse") and state.get("plan_status") != "cancelled":
            update["topic"] = state.get("standalone_question", "")
        return update


def build_final_answer(state: ResearchState) -> str:
    """Answer + a source list built by CODE from the evidence, so URLs can never be made up."""
    draft = state.get("draft", "").strip()
    evidence = {e["id"]: e for e in state.get("evidence", [])}
    cited = []
    for n in heuristics.CITATION.findall(draft):
        if int(n) in evidence and int(n) not in cited:
            cited.append(int(n))
    parts = [draft]
    if cited:
        parts.append("**Sources**\n" + "\n".join(
            f"- [{n}] {evidence[n]['title']} - {evidence[n]['url']}" for n in sorted(cited)))
    fact_check = state.get("fact_check") or {}
    if fact_check and not fact_check.get("passed", True):
        claims = fact_check.get("unsupported_claims", [])[:3]
        parts.append("> **Verification note:** some statements could not be fully matched to a source: "
                     + "; ".join(claims))
    notices = list(dict.fromkeys(state.get("notices", [])))  # remove duplicates, keep order
    if notices:
        parts.append("> **Notes:** " + " ".join(notices))
    return "\n\n".join(p for p in parts if p)
