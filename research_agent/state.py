"""
The agent's STATE: the shared notebook every node reads from and writes to.

How LangGraph uses this:
  * Each node is a function `node(state) -> dict`. It receives the current
    state and returns ONLY the keys it wants to change.
  * LangGraph merges that dict into the state. For most keys, "merge" means
    "overwrite". For `messages` we attach a *reducer* (`add_messages`) so new
    messages are APPENDED instead of replacing the whole list.
  * After every node, the checkpointer saves a snapshot of this state to
    SQLite under the conversation's `thread_id`. That's what gives us memory
    across turns and across program restarts.

There are two kinds of fields here:
  1. Conversation-level: survive from one question to the next
     (messages, evidence, turn, topic).
  2. Turn-level: describe the question being worked on right now. The planner
     resets them at the start of every turn.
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
