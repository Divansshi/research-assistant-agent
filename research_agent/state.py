"""
State shared by all nodes.

Nodes return only the keys they change and LangGraph merges them in. Most keys
are overwritten; `messages` uses the `add_messages` reducer so new messages are
appended. After each node the checkpointer saves the state to SQLite under the
conversation's thread_id, which is how memory survives restarts.

Conversation-level fields (messages, evidence, turn, topic) carry over between
questions. Turn-level fields describe the current question and are reset by
the planner at the start of each turn.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class Evidence(TypedDict):
    """One piece of information a tool found. Every citation [n] points to one of these."""
    id: int              # citation number shown to the user, stable for the whole conversation
    title: str
    url: str
    snippet: str
    tool: str            # which tool found it
    query: str           # the search query that found it
    turn: int            # which conversation turn it was found in


class ToolCallRecord(TypedDict):
    """An audit log entry for every tool call. Shown in the UI and used in tests."""
    tool: str            # the tool the LLM asked for
    args: dict[str, Any]
    status: Literal["ok", "empty", "failed"]
    attempts: int
    used_fallback: str   # name of the fallback tool if the main one failed, else ""
    error: str
    results: int
    round: int


class SubQuestion(TypedDict):
    question: str
    why: str


class ResearchState(TypedDict, total=False):
    # ---- conversation-level (kept across turns) ----------------------------
    messages: Annotated[list[AnyMessage], add_messages]  # full chat history
    evidence: list[Evidence]     # every source found so far in this conversation
    turn: int                    # how many questions have been answered
    topic: str                   # the last standalone question, for resolving "it"/"that"

    # ---- turn-level (reset by the planner each turn) -----------------------
    question: str                # the user's latest message, as typed
    standalone_question: str     # rewritten so it makes sense without the history
    mode: Literal["research", "reuse", "invalid"]
    plan: list[SubQuestion]
    plan_status: Literal["auto", "approved", "edited", "cancelled"]
    open_questions: list[str]    # what the researcher should look up in its next round
    research_rounds: int
    grade: dict[str, Any]        # the grader's verdict
    draft: str                   # the responder's latest answer
    revisions: int
    fact_check: dict[str, Any]   # the fact-checker's report
    tool_log: list[ToolCallRecord]
    notices: list[str]           # things the user should know (tool failures, fallbacks...)
    trace: list[str]             # the path of nodes taken this turn, e.g. planner > researcher > ...
    final_answer: str
