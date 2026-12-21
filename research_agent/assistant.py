"""
ResearchAssistant: the one object the CLI, the web UI and the tests talk to.

It owns the compiled graph and the SQLite checkpointer, and turns LangGraph's
raw stream into simple events:
  Event("node", node="researcher", data={...})   a node finished
  Event("interrupt", data={"plan": [...]})        the graph is waiting for plan approval
  Event("done", data={"answer": "..."})           the turn is complete

About THREADS: every conversation has a thread_id. The checkpointer stores
state per thread_id, so using the same id continues a conversation (even
after restarting the program), and a new id starts a fresh one.
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .config import Settings, load_settings
from .graph import build_graph
from .llm import LangChainLLM, build_llm
from .nodes import AgentDeps
from .tools import ToolRegistry, build_registry

RECURSION_LIMIT = 40  # hard safety cap on steps per turn (our loops are already bounded)


@dataclass
class Event:
    kind: str                          # "node", "interrupt" or "done"
    node: str = ""
    data: dict[str, Any] = field(default_factory=dict)


def new_thread_id() -> str:
    return f"chat-{uuid.uuid4().hex[:8]}"


class ResearchAssistant:
    _UNSET = object()

    def __init__(self, settings: Optional[Settings] = None, llm: Any = _UNSET,
                 tools: Optional[ToolRegistry] = None, db_path: Optional[Path] = None):
        self.settings = settings or load_settings()
        self.llm: Optional[LangChainLLM] = build_llm(self.settings) if llm is self._UNSET else llm
        self.tools = tools or build_registry(self.settings)
        path = Path(db_path or self.settings.checkpoint_db)
        path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False lets Streamlit's worker threads share the connection.
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self.checkpointer = SqliteSaver(self._conn)
        self.graph = build_graph(AgentDeps(self.settings, self.llm, self.tools), self.checkpointer)

    # ------------------------------------------------------------------ info
    @property
    def model_label(self) -> str:
        return self.llm.label if self.llm else "offline mode (no LLM, rule-based)"

    def _config(self, thread_id: str, **options) -> dict:
        configurable = {"thread_id": thread_id}
        configurable.update({k: v for k, v in options.items() if v is not None})
        return {"configurable": configurable, "recursion_limit": RECURSION_LIMIT}

    def state(self, thread_id: str) -> dict:
        return self.graph.get_state(self._config(thread_id)).values or {}

    def pending_interrupt(self, thread_id: str) -> Optional[dict]:
        snapshot = self.graph.get_state(self._config(thread_id))
        for task in snapshot.tasks:
            for item in task.interrupts:
                return item.value
        return None

    def list_threads(self) -> list[str]:
        seen: dict[str, None] = {}
        for checkpoint in self.checkpointer.list(None):
            seen.setdefault(checkpoint.config["configurable"]["thread_id"], None)
        return list(seen)

    # ------------------------------------------------------------------ running
    def stream(self, thread_id: str, question: Optional[str] = None, resume: Any = None,
               require_approval: Optional[bool] = None, simulate_failure: Optional[str] = None
               ) -> Iterator[Event]:
        """Run one turn (a new question, or resuming after plan approval) and yield events."""
        config = self._config(thread_id, require_approval=require_approval,
                              simulate_failure=simulate_failure)
        if question is not None:
            # A new question while a plan is still waiting for approval: cancel the old one first.
            if self.pending_interrupt(thread_id) is not None:
                for _ in self.graph.stream(Command(resume={"action": "cancel"}), config, stream_mode="updates"):
                    pass
            graph_input: Any = {"messages": [HumanMessage(content=question)]}
        else:
            graph_input = Command(resume=resume if resume is not None else {"action": "approve"})

        for chunk in self.graph.stream(graph_input, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    yield Event("interrupt", data=dict(update[0].value))
                    return
                yield Event("node", node=node, data=dict(update or {}))
        yield Event("done", data={"answer": self.state(thread_id).get("final_answer", "")})

    def ask(self, thread_id: str, question: str, **options) -> Event:
        """Run a question to completion (or to the approval pause) and return the last event."""
        last = Event("done")
        for event in self.stream(thread_id, question=question, **options):
            last = event
        return last

    def resume(self, thread_id: str, decision: Any = None, **options) -> Event:
        last = Event("done")
        for event in self.stream(thread_id, resume=decision or {"action": "approve"}, **options):
            last = event
        return last

    def close(self) -> None:
        self._conn.close()
