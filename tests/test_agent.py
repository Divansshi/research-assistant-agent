"""End-to-end tests of the graph: routing, loops, memory, human-in-the-loop and error handling."""

from __future__ import annotations

from research_agent.schemas import FactCheckReport, ResearchPlan, SufficiencyVerdict

from .conftest import broken

FULL_PATH = ["planner", "researcher", "grader", "responder", "fact_checker", "finalize"]


# ---------------------------------------------------------------- structure
def test_graph_has_expected_nodes_and_conditional_edges(make_assistant):
    graph = make_assistant().graph.get_graph()
    assert {"planner", "human_review", "researcher", "grader", "responder",
            "fact_checker", "finalize"} <= set(graph.nodes)
    conditional = {(e.source, e.target) for e in graph.edges if e.conditional}
    assert ("grader", "researcher") in conditional          # research loop
    assert ("fact_checker", "responder") in conditional     # rewrite loop
    assert ("planner", "human_review") in conditional       # human-in-the-loop branch


# ---------------------------------------------------------------- basic run
def test_offline_turn_answers_with_real_sources(make_assistant):
    agent = make_assistant()
    agent.ask("t", "How do I calculate safety stock?")
    state = agent.state("t")
    assert state["trace"] == FULL_PATH
    assert "**Sources**" in state["final_answer"]
    assert "inventory_management.md" in state["final_answer"]
    assert state["turn"] == 1
    assert any(r["tool"] == "knowledge_base_search" and r["status"] == "ok" for r in state["tool_log"])


def test_llm_path_uses_tool_calls_from_the_model(make_assistant, fake_llm_cls):
    llm = fake_llm_cls(tool_calls=[[{"name": "arxiv_search", "args": {"query": "demand forecasting deep learning"}},
                                    {"name": "knowledge_base_search", "args": {"query": "demand forecasting"}}]])
    agent = make_assistant(llm=llm)
    agent.ask("t", "What methods exist for demand forecasting?")
    state = agent.state("t")
    assert [r["tool"] for r in state["tool_log"]] == ["arxiv_search", "knowledge_base_search"]
    assert state["fact_check"]["passed"] is True
    assert "AI fact-check" in state["fact_check"]["checked_by"]


# ---------------------------------------------------------------- memory across turns
def test_state_persists_across_turns_and_follow_up_reuses_sources(make_assistant):
    agent = make_assistant()
    agent.ask("t", "What is cycle counting in a warehouse?")
    sources_after_first = len(agent.state("t")["evidence"])

    agent.ask("t", "Summarize that in simple terms")
    state = agent.state("t")
    assert state["turn"] == 2
    assert len(state["messages"]) == 4                     # 2 questions + 2 answers
    assert state["mode"] == "reuse"
    assert "researcher" not in state["trace"]              # no new searching needed
    assert len(state["evidence"]) == sources_after_first


def test_follow_up_question_is_rewritten_with_context(make_assistant, fake_llm_cls):
    plans = [ResearchPlan(standalone_question="What is OEE?", mode="research",
                          sub_questions=[{"question": "What is OEE?", "why": "core"}]),
             ResearchPlan(standalone_question="How is OEE calculated in an MES?", mode="research",
                          sub_questions=[{"question": "OEE formula", "why": "core"}])]
    agent = make_assistant(llm=fake_llm_cls(plans=plans))
    agent.ask("t", "What is OEE?")
    agent.ask("t", "How is it calculated?")
    assert agent.state("t")["standalone_question"] == "How is OEE calculated in an MES?"


def test_threads_are_isolated(make_assistant):
    agent = make_assistant()
    agent.ask("a", "What is a WMS?")
    agent.ask("b", "What is an MES?")
    assert agent.state("a")["messages"][0].text == "What is a WMS?"
    assert agent.state("b")["messages"][0].text == "What is an MES?"
    assert agent.state("a")["turn"] == agent.state("b")["turn"] == 1


def test_conversation_survives_a_restart(make_assistant):
    first = make_assistant(db_name="shared.sqlite")
    first.ask("demo", "What is FEFO?")
    first.close()
    second = make_assistant(db_name="shared.sqlite")        # brand new object, same database file
    assert second.state("demo")["turn"] == 1
    assert "demo" in second.list_threads()


# ---------------------------------------------------------------- conditional loops
def test_grader_loops_back_for_more_research(make_assistant, fake_llm_cls):
    verdicts = [SufficiencyVerdict(sufficient=False, missing=["formula"],
                                   follow_up_queries=["reorder point formula"]),
                SufficiencyVerdict(sufficient=True)]
    agent = make_assistant(llm=fake_llm_cls(verdicts=verdicts))
    agent.ask("t", "Explain reorder points")
    state = agent.state("t")
    assert state["trace"].count("researcher") == 2
    assert state["research_rounds"] == 2


def test_research_loop_is_capped(make_assistant, fake_llm_cls):
    never_enough = [SufficiencyVerdict(sufficient=False, follow_up_queries=[f"query {i}"]) for i in range(10)]
    agent = make_assistant(llm=fake_llm_cls(verdicts=never_enough), max_research_rounds=2)
    agent.ask("t", "Explain reorder points")
    assert agent.state("t")["trace"].count("researcher") == 2   # stops at the budget


def test_fact_checker_sends_bad_draft_back_once(make_assistant, fake_llm_cls):
    drafts = ["Warehouses always use robots [99].", "A WMS tracks stock locations [1]."]
    agent = make_assistant(llm=fake_llm_cls(drafts=drafts))
    agent.ask("t", "What is a WMS?")
    state = agent.state("t")
    assert state["trace"] == ["planner", "researcher", "grader", "responder", "fact_checker",
                              "responder", "fact_checker", "finalize"]
    assert state["fact_check"]["passed"] is True
    assert "[99]" not in state["final_answer"]


def test_unfixable_claims_are_flagged_not_hidden(make_assistant, fake_llm_cls):
    report = FactCheckReport(unsupported_claims=["robots are mandatory"], feedback="remove it")
    agent = make_assistant(llm=fake_llm_cls(checks=[report, report]), max_revisions=1)
    agent.ask("t", "What is a WMS?")
    assert "Verification note" in agent.state("t")["final_answer"]


# ---------------------------------------------------------------- human in the loop
def test_plan_approval_pauses_and_resumes(make_assistant):
    agent = make_assistant()
    event = agent.ask("t", "What is slotting?", require_approval=True)
    assert event.kind == "interrupt" and event.data["plan"]
    assert agent.pending_interrupt("t") is not None
    assert "researcher" not in agent.state("t")["trace"]       # nothing searched yet

    agent.resume("t", {"action": "approve"}, require_approval=True)
    state = agent.state("t")
    assert state["plan_status"] == "approved"
    assert state["trace"][-1] == "finalize"


def test_user_can_edit_the_plan(make_assistant):
    agent = make_assistant()
    agent.ask("t", "Tell me about warehouses", require_approval=True)
    agent.resume("t", {"action": "edit", "sub_questions": ["What is batch picking?"]}, require_approval=True)
    state = agent.state("t")
    assert state["plan_status"] == "edited"
    assert state["tool_log"][0]["args"]["query"].lower().startswith("what is batch picking")


def test_user_can_cancel_the_plan(make_assistant):
    agent = make_assistant()
    agent.ask("t", "Tell me about warehouses", require_approval=True)
    agent.resume("t", {"action": "cancel"}, require_approval=True)
    state = agent.state("t")
    assert state["trace"] == ["planner", "human_review", "finalize"]
    assert "cancelled" in state["final_answer"]


def test_new_question_while_waiting_cancels_old_plan(make_assistant):
    agent = make_assistant()
    agent.ask("t", "Tell me about warehouses", require_approval=True)
    agent.ask("t", "What is FIFO?")
    state = agent.state("t")
    assert state["turn"] == 2 and agent.pending_interrupt("t") is None


# ---------------------------------------------------------------- error handling
def test_empty_question_is_handled_gracefully(make_assistant):
    agent = make_assistant()
    agent.ask("t", "   ")
    state = agent.state("t")
    assert state["trace"] == ["planner", "finalize"]
    assert "empty" in state["final_answer"].lower()


def test_web_outage_falls_back_and_tells_the_user(make_assistant):
    agent = make_assistant(web=broken)
    agent.ask("t", "What is wave picking?")
    state = agent.state("t")
    web_calls = [r for r in state["tool_log"] if r["tool"] == "web_search"]
    assert web_calls and web_calls[0]["used_fallback"] == "knowledge_base_search"
    assert web_calls[0]["attempts"] >= 2                          # retried before falling back
    assert "web_search failed" in state["final_answer"]
    assert "**Sources**" in state["final_answer"]                  # still a useful answer


def test_simulated_outage_switch(make_assistant):
    agent = make_assistant()
    agent.ask("t", "What is wave picking?", simulate_failure="web_search")
    assert any(r["used_fallback"] for r in agent.state("t")["tool_log"])


def test_all_tools_down_gives_honest_answer(make_assistant):
    agent = make_assistant(web=broken, arxiv=broken, kb=broken)
    agent.ask("t", "What is wave picking?")
    state = agent.state("t")
    assert "couldn't find any sources" in state["final_answer"]
    assert state["trace"][-1] == "finalize"


def test_llm_failure_degrades_to_rules(make_assistant, fake_llm_cls, llm_error):
    llm = fake_llm_cls(plans=[llm_error], tool_calls=[llm_error], verdicts=[llm_error],
                       drafts=[llm_error], checks=[llm_error])
    agent = make_assistant(llm=llm)
    agent.ask("t", "What is ABC analysis?")
    state = agent.state("t")
    assert state["trace"][-1] == "finalize"
    assert "rule-based plan" in state["final_answer"]
    assert "**Sources**" in state["final_answer"]


def test_unknown_tool_from_llm_is_rejected_safely(make_assistant, fake_llm_cls):
    llm = fake_llm_cls(tool_calls=[[{"name": "delete_database", "args": {"query": "x"}},
                                    {"name": "knowledge_base_search", "args": {"query": "ABC analysis"}}]])
    agent = make_assistant(llm=llm)
    agent.ask("t", "What is ABC analysis?")
    log = agent.state("t")["tool_log"]
    assert log[0]["status"] == "failed" and "Unknown tool" in log[0]["error"]
    assert log[1]["status"] == "ok"


def test_new_research_only_uses_this_turns_sources(make_assistant, fake_llm_cls):
    # Turn 2's writer cites [1], a source found in turn 1 for a different question.
    # The fact-checker must reject that, because only turn 2's sources are allowed.
    drafts = ["A WMS tracks stock [1].", "OEE multiplies three factors [1].", "OEE multiplies three factors [4]."]
    tool_calls = [[{"name": "knowledge_base_search", "args": {"query": "warehouse management system"}}],
                  [{"name": "knowledge_base_search", "args": {"query": "overall equipment effectiveness OEE"}}]]
    agent = make_assistant(llm=fake_llm_cls(drafts=drafts, tool_calls=tool_calls))
    agent.ask("t", "What is a WMS?")
    agent.ask("t", "What is OEE?")
    state = agent.state("t")
    this_turn_ids = {e["id"] for e in state["evidence"] if e["turn"] == 2}
    assert 1 not in this_turn_ids and 4 in this_turn_ids
    assert state["trace"].count("responder") == 2          # stale [1] was sent back for a rewrite
    assert state["fact_check"]["passed"] is True            # the rewrite cites [4], a turn-2 source


def test_grouped_citations_all_reach_the_source_list(make_assistant, fake_llm_cls):
    tool_calls = [[{"name": "knowledge_base_search", "args": {"query": "picking strategies batch zone wave"}}]]
    agent = make_assistant(llm=fake_llm_cls(tool_calls=tool_calls, drafts=["Picking methods differ [1, 2]."]))
    agent.ask("t", "Compare picking methods")
    answer = agent.state("t")["final_answer"]
    assert "[1][2]" in answer and "- [1]" in answer and "- [2]" in answer
