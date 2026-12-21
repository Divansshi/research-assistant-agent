"""
The GRAPH: wires the nodes together.

Reading this file top to bottom gives you the agent's whole control flow:

    START -> planner
    planner      --(route_after_planner)-->  human_review | researcher | responder | finalize
    human_review --(route_after_review)--->  researcher | finalize
    researcher   ------------------------->  grader
    grader       --(route_after_grader)--->  researcher (loop) | responder
    responder    ------------------------->  fact_checker
    fact_checker --(route_after_fact_check)> responder (rewrite) | finalize
    finalize     ------------------------->  END

A "conditional edge" is a routing function: it looks at the state and returns
the NAME of the next node. That's how the agent makes decisions. The loops
always have a limit (max research rounds, max revisions), so the agent can
never get stuck going round forever.
"""

from __future__ import annotations

from typing import Literal, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from .nodes import AgentDeps, ResearchNodes, runtime_option
from .state import ResearchState


def build_graph(deps: AgentDeps, checkpointer=None):
    nodes = ResearchNodes(deps)
    settings = deps.settings

    # ---- routing functions (the decisions) -------------------------------------
    def route_after_planner(state: ResearchState, config: RunnableConfig
                            ) -> Literal["human_review", "researcher", "responder", "finalize"]:
        if state.get("mode") == "invalid":
            return "finalize"                      # bad input: explain and stop
        if state.get("mode") == "reuse":
            return "responder"                     # follow-up answerable from existing sources
        if runtime_option(config, "require_approval", settings.require_plan_approval):
            return "human_review"                  # ask the user to approve the plan first
        return "researcher"

    def route_after_review(state: ResearchState) -> Literal["researcher", "finalize"]:
        return "finalize" if state.get("plan_status") == "cancelled" else "researcher"

    def route_after_grader(state: ResearchState) -> Literal["researcher", "responder"]:
        grade = state.get("grade") or {}
        if grade.get("sufficient"):
            return "responder"
        if state.get("research_rounds", 0) >= settings.max_research_rounds:
            return "responder"                     # budget used up: answer with what we have
        if not grade.get("follow_up_queries"):
            return "responder"                     # nothing new to search for
        return "researcher"                        # loop back for another round

    def route_after_fact_check(state: ResearchState) -> Literal["responder", "finalize"]:
        return "responder" if (state.get("fact_check") or {}).get("send_back") else "finalize"

    # ---- assemble the graph ---------------------------------------------------
    graph = StateGraph(ResearchState)
    graph.add_node("planner", nodes.planner)
    graph.add_node("human_review", nodes.human_review)
    graph.add_node("researcher", nodes.researcher)
    graph.add_node("grader", nodes.grader)
    graph.add_node("responder", nodes.responder)
    graph.add_node("fact_checker", nodes.fact_checker)
    graph.add_node("finalize", nodes.finalize)

    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", route_after_planner,
                                ["human_review", "researcher", "responder", "finalize"])
    graph.add_conditional_edges("human_review", route_after_review, ["researcher", "finalize"])
    graph.add_edge("researcher", "grader")
    graph.add_conditional_edges("grader", route_after_grader, ["researcher", "responder"])
    graph.add_edge("responder", "fact_checker")
    graph.add_conditional_edges("fact_checker", route_after_fact_check, ["responder", "finalize"])
    graph.add_edge("finalize", END)

    # compile() checks the wiring and returns a runnable app. With a checkpointer,
    # every step's state is saved per thread_id, which gives us memory and lets
    # interrupt() pause and resume.
    return graph.compile(checkpointer=checkpointer)


def mermaid_diagram(deps: Optional[AgentDeps] = None) -> str:
    """Mermaid text of the compiled graph, generated from the code itself."""
    from .config import load_settings
    from .tools import build_registry
    if deps is None:
        settings = load_settings()
        deps = AgentDeps(settings=settings, llm=None, tools=build_registry(settings))
    return build_graph(deps).get_graph().draw_mermaid()
