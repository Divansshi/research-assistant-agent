"""
Web interface for the research agent (Streamlit).

Run:  streamlit run app.py

What you can see here that the CLI only prints as text:
  * each node lighting up live as the graph runs
  * the research plan, which you can approve, edit or cancel (human-in-the-loop)
  * every tool call, its status, retries and fallbacks
  * all sources collected in the conversation
  * saved conversations you can switch between (state persistence)
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from research_agent import ResearchAssistant, new_thread_id

ROOT = Path(__file__).resolve().parent
NODE_LABELS = {
    "planner": "Planner", "human_review": "Plan review", "researcher": "Researcher",
    "grader": "Evidence grader", "responder": "Responder", "fact_checker": "Fact-checker",
    "finalize": "Finalize",
}

st.set_page_config(page_title="Research Assistant Agent", layout="wide")


@st.cache_resource
def get_assistant() -> ResearchAssistant:
    """Created once and shared across reruns (Streamlit reruns this script on every click)."""
    return ResearchAssistant()


try:
    assistant = get_assistant()
except ValueError as exc:
    st.error(f"Configuration problem: {exc}")
    st.stop()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = new_thread_id()
if "pending" not in st.session_state:
    st.session_state.pending = None  # plan waiting for approval, if any

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Research Assistant")
    st.caption(f"Model: {assistant.model_label}")

    st.subheader("Conversation")
    threads = assistant.list_threads()
    current = st.session_state.thread_id
    options = [current] + [t for t in threads if t != current]
    picked = st.selectbox("Saved conversations", options, index=0,
                          help="Every conversation is saved in SQLite. Pick one to continue it.")
    if picked != current:
        st.session_state.thread_id = picked
        st.session_state.pending = assistant.pending_interrupt(picked)
        st.rerun()
    if st.button("New conversation", width="stretch"):
        st.session_state.thread_id = new_thread_id()
        st.session_state.pending = None
        st.rerun()

    st.subheader("Options")
    require_approval = st.toggle("Ask me to approve the plan", value=assistant.settings.require_plan_approval,
                                 help="Human-in-the-loop: the agent pauses after planning.")
    simulate = st.toggle("Simulate web search outage", value=False,
                         help="Breaks web_search on purpose to show retries and fallback.")

    with st.expander("Agent graph"):
        image = ROOT / "docs" / "architecture.png"
        if image.exists():
            st.image(str(image))
        else:
            st.code(open(ROOT / "docs" / "graph.mmd").read() if (ROOT / "docs" / "graph.mmd").exists()
                    else "Run: python scripts/export_graph.py")

thread = st.session_state.thread_id
run_options = {"require_approval": require_approval,
               "simulate_failure": "web_search" if simulate else ""}


def describe(node: str, data: dict) -> str:
    if node == "planner":
        if data.get("mode") == "reuse":
            return "Follow-up detected, reusing sources from earlier turns."
        if data.get("mode") == "invalid":
            return "Input rejected."
        return "Plan: " + " | ".join(p["question"] for p in data.get("plan", []))
    if node == "researcher":
        rnd = data.get("research_rounds")
        calls = [r for r in data.get("tool_log", []) if r["round"] == rnd]
        return f"Round {rnd}: " + "; ".join(
            f"`{r['tool']}` ({r['status']}{', fallback ' + r['used_fallback'] if r['used_fallback'] else ''})"
            for r in calls)
    if node == "grader":
        g = data.get("grade", {})
        if g.get("sufficient"):
            return "Enough evidence."
        follow = g.get("follow_up_queries", [])
        return ("Needs more: " + ", ".join(follow)) if follow else "Gaps remain, answering with what we have."
    if node == "fact_checker":
        c = data.get("fact_check", {})
        return "Passed." if c.get("passed") else ("Problems found, rewriting." if c.get("send_back")
                                                  else "Issues noted in the answer.")
    if node == "human_review":
        return f"Plan {data.get('plan_status', '')}."
    return ""


def run(**kwargs) -> None:
    """Stream the graph, showing each node as it finishes."""
    with st.status("Agent working...", expanded=True) as status:
        for event in assistant.stream(thread, **run_options, **kwargs):
            if event.kind == "node":
                st.markdown(f"**{NODE_LABELS.get(event.node, event.node)}** - {describe(event.node, event.data)}")
            elif event.kind == "interrupt":
                st.session_state.pending = event.data
                status.update(label="Waiting for your approval", state="complete")
                return
        status.update(label="Done", state="complete", expanded=False)
    st.session_state.pending = None


# ---------------------------------------------------------------- main area
state = assistant.state(thread)
chat_col, info_col = st.columns([3, 2], gap="large")

with chat_col:
    st.title("Research Assistant Agent")
    st.caption(f"Conversation `{thread}` - turn {state.get('turn', 0)}. Built with LangGraph.")
    for message in state.get("messages", []):
        with st.chat_message("user" if message.type == "human" else "assistant"):
            st.markdown(message.text)

    pending = st.session_state.pending
    if pending:
        with st.chat_message("assistant"):
            st.markdown("**Here's my research plan. Approve it, edit it, or cancel.**")
            with st.form("plan_review"):
                edited = [st.text_input(f"Step {i}", value=step["question"], key=f"step_{thread}_{i}")
                          for i, step in enumerate(pending.get("plan", []), 1)]
                extra = st.text_input("Add a step (optional)", key=f"extra_{thread}")
                approve, cancel = st.columns(2)
                go = approve.form_submit_button("Approve and research", type="primary", width="stretch")
                stop = cancel.form_submit_button("Cancel", width="stretch")
            if go:
                steps = [s for s in edited + [extra] if s.strip()]
                original = [s["question"] for s in pending.get("plan", [])]
                decision = ({"action": "approve"} if steps == original
                            else {"action": "edit", "sub_questions": steps})
                run(resume=decision)
                st.rerun()
            if stop:
                run(resume={"action": "cancel"})
                st.rerun()

    question = st.chat_input("Ask a research question...", disabled=bool(pending))
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        run(question=question)
        st.rerun()

with info_col:
    sources_tab, tools_tab, path_tab = st.tabs(["Sources", "Tool calls", "Last run"])
    with sources_tab:
        evidence = state.get("evidence", [])
        if not evidence:
            st.caption("Sources the agent collects will appear here.")
        for e in reversed(evidence):
            link = e["url"] if e["url"].startswith("http") else f"`{e['url']}`"
            st.markdown(f"**[{e['id']}] {e['title']}**  \n{link}  \n"
                        f"<small>{e['tool']} - turn {e['turn']} - query: {e['query']}</small>",
                        unsafe_allow_html=True)
    with tools_tab:
        log = state.get("tool_log", [])
        if log:
            st.dataframe([{"round": r["round"], "tool": r["tool"], "query": r["args"].get("query", ""),
                           "status": r["status"], "attempts": r["attempts"],
                           "fallback": r["used_fallback"], "results": r["results"],
                           "error": r["error"][:80]} for r in log], width="stretch", hide_index=True)
        else:
            st.caption("No tool calls in the last turn.")
    with path_tab:
        trace = state.get("trace", [])
        st.markdown(" -> ".join(f"`{n}`" for n in trace) if trace else "No runs yet.")
        if state.get("grade"):
            st.json({"grade": state.get("grade"), "fact_check": state.get("fact_check"),
                     "research_rounds": state.get("research_rounds"), "revisions": state.get("revisions")},
                    expanded=False)
