"""
The tool-calling mechanism.

How "tool calling" works in this project, step by step:
  1. Each tool is registered with a name, a description and an argument schema
     (a pydantic model). See `ToolSpec` below.
  2. The researcher node shows those specs to the LLM (LangChain's
     `bind_tools`). The LLM doesn't run anything itself. It replies with
     something like: {"name": "web_search", "args": {"query": "WMS trends"}}.
  3. Our `ToolRegistry.run()` takes that request, checks the tool exists,
     validates the arguments, runs the Python function, and wraps whatever
     happens (success, empty result, crash) in a `ToolResult`.

Error handling lives here so no tool can crash the agent:
  * bad tool name or bad arguments  -> "failed" result with a clear message
  * exception or timeout            -> retried once, then the tool's fallback
                                       tool is tried with the same query
  * everything failed               -> "failed" result; the agent carries on
                                       with whatever other evidence it has
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Callable

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationError


class ToolError(Exception):
    """Raised by a tool when it cannot do its job (network down, bad response...)."""


class SearchArgs(BaseModel):
    """All three of our tools take the same argument: a search query."""
    query: str = Field(description="A short, specific search query (3 to 10 words works best).")
    max_results: int = Field(default=3, ge=1, le=5, description="How many results to return (1 to 5).")


@dataclass
class SearchHit:
    """What every tool returns: a list of these. One hit becomes one piece of Evidence."""
    title: str
    url: str
    snippet: str


@dataclass
class ToolSpec:
    name: str
    description: str                        # the LLM reads this to decide when to use the tool
    func: Callable[[str, int], list[SearchHit]]
    fallback: str = ""                      # tool to try if this one fails
    args_schema: type[BaseModel] = SearchArgs


@dataclass
class ToolResult:
    tool: str
    args: dict
    status: str                             # "ok", "empty" or "failed"
    hits: list[SearchHit] = field(default_factory=list)
    attempts: int = 0
    used_fallback: str = ""
    error: str = ""


class ToolRegistry:
    def __init__(self, specs: list[ToolSpec], timeout_seconds: int = 15, retries: int = 1,
                 retry_delay: float = 0.5):
        self.specs = {spec.name: spec for spec in specs}
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.retry_delay = retry_delay

    @property
    def names(self) -> list[str]:
        return list(self.specs)

    def as_langchain_tools(self) -> list[StructuredTool]:
        """Describe our tools in LangChain's format so `bind_tools` can show them to the LLM.

        The functions attached here are never called by LangChain. We only need
        the name, description and argument schema; `run()` does the real work.
        """
        tools = []
        for spec in self.specs.values():
            def _not_called(**_kwargs):  # pragma: no cover - never executed
                raise RuntimeError("Tools are executed by ToolRegistry.run, not by LangChain.")
            tools.append(StructuredTool.from_function(
                func=_not_called, name=spec.name, description=spec.description,
                args_schema=spec.args_schema,
            ))
        return tools

    # ------------------------------------------------------------------ #
    def run(self, name: str, args: dict, simulate_failure: str = "") -> ToolResult:
        """Run one tool call safely. Never raises."""
        if name not in self.specs:
            return ToolResult(tool=name, args=args, status="failed",
                              error=f"Unknown tool '{name}'. Available: {', '.join(self.names)}")
        spec = self.specs[name]
        try:
            parsed = spec.args_schema.model_validate(args or {})
        except ValidationError as exc:
            first = exc.errors()[0]
            return ToolResult(tool=name, args=args, status="failed",
                              error=f"Invalid arguments: {first['loc']} {first['msg']}")
        if not parsed.query.strip():
            return ToolResult(tool=name, args=args, status="failed", error="Empty search query.")

        result = self._run_with_retries(spec, parsed, simulate_failure)
        result.args = parsed.model_dump()
        if result.status == "failed" and spec.fallback and spec.fallback in self.specs:
            backup = self._run_with_retries(self.specs[spec.fallback], parsed, simulate_failure)
            if backup.status != "failed":
                backup.tool = name                 # keep the original request visible in the log
                backup.args = parsed.model_dump()
                backup.used_fallback = spec.fallback
                backup.error = result.error        # remember why the main tool failed
                backup.attempts += result.attempts
                return backup
            result.error += f" | fallback {spec.fallback} also failed: {backup.error}"
            result.attempts += backup.attempts
        return result

    def _run_with_retries(self, spec: ToolSpec, args: SearchArgs, simulate_failure: str) -> ToolResult:
        last_error = ""
        attempts = 0
        for attempt in range(self.retries + 1):
            attempts += 1
            try:
                if simulate_failure and simulate_failure in (spec.name, "all"):
                    raise ToolError(f"simulated outage of {spec.name} (demo mode)")
                hits = self._call_with_timeout(spec, args)
                status = "ok" if hits else "empty"
                return ToolResult(tool=spec.name, args={}, status=status, hits=hits, attempts=attempts)
            except Exception as exc:  # any crash inside a tool is caught here
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < self.retries:
                    time.sleep(self.retry_delay * (attempt + 1))  # small backoff before retrying
        return ToolResult(tool=spec.name, args={}, status="failed", attempts=attempts, error=last_error)

    def _call_with_timeout(self, spec: ToolSpec, args: SearchArgs) -> list[SearchHit]:
        """Run the tool in a worker thread so a hanging network call can't freeze the agent."""
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(spec.func, args.query, args.max_results)
        try:
            return future.result(timeout=self.timeout_seconds)
        except FutureTimeout as exc:
            raise ToolError(f"timed out after {self.timeout_seconds}s") from exc
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
