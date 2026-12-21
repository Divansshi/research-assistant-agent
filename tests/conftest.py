"""
Shared test fixtures.

The tests never touch the internet or a paid API:
  * web and arXiv search are replaced with fake functions
  * the knowledge base tool is real (it's local)
  * the LLM is either None (offline rules) or a FakeLLM with scripted replies
"""

from __future__ import annotations

import pytest

from research_agent.assistant import ResearchAssistant
from research_agent.config import PROJECT_ROOT, Settings
from research_agent.llm import LLMError
from research_agent.schemas import FactCheckReport, ResearchPlan, SufficiencyVerdict
from research_agent.tools import SearchHit, ToolError, build_registry


def fake_web(query: str, max_results: int) -> list[SearchHit]:
    slug = "-".join(query.lower().split())[:40]
    return [SearchHit(title=f"Web result for {query}", url=f"https://example.com/{slug}",
                      snippet=f"An article explaining {query} in detail.")]


def fake_arxiv(query: str, max_results: int) -> list[SearchHit]:
    return [SearchHit(title=f"A paper on {query} (2025)", url="https://arxiv.org/abs/2501.00001",
                      snippet="Authors. We study the problem and propose a method.")]


def broken(query: str, max_results: int) -> list[SearchHit]:
    raise ToolError("service unavailable")


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(provider="offline", checkpoint_db=tmp_path / "test.sqlite",
                    knowledge_base_dir=PROJECT_ROOT / "knowledge_base", tool_timeout_seconds=5)


@pytest.fixture
def make_assistant(settings, tmp_path):
    created = []

    def _make(llm=None, web=fake_web, arxiv=fake_arxiv, kb=None, db_name="test.sqlite", **overrides):
        for key, value in overrides.items():
            setattr(settings, key, value)
        registry = build_registry(settings, web_fn=web, arxiv_fn=arxiv, kb_fn=kb, retry_delay=0)
        assistant = ResearchAssistant(settings=settings, llm=llm, tools=registry, db_path=tmp_path / db_name)
        created.append(assistant)
        return assistant

    yield _make
    for assistant in created:
        assistant.close()


class FakeLLM:
    """Same three methods as LangChainLLM, with replies scripted per test.

    Each script entry is either a value to return or an Exception to raise.
    When a script runs out, sensible defaults are returned.
    """
    label = "fake"

    def __init__(self, plans=None, tool_calls=None, verdicts=None, drafts=None, checks=None):
        self.scripts = {ResearchPlan: list(plans or []), SufficiencyVerdict: list(verdicts or []),
                        FactCheckReport: list(checks or []), "tools": list(tool_calls or []),
                        "write": list(drafts or [])}
        self.calls = {"plan": 0, "tools": 0, "grade": 0, "write": 0, "check": 0}

    @staticmethod
    def _next(script, default):
        item = script.pop(0) if script else default
        if isinstance(item, Exception):
            raise item
        return item

    def structured(self, schema, system, user):
        key = {ResearchPlan: "plan", SufficiencyVerdict: "grade", FactCheckReport: "check"}[schema]
        self.calls[key] += 1
        defaults = {
            ResearchPlan: ResearchPlan(standalone_question="What is a WMS?", mode="research",
                                       sub_questions=[{"question": "What is a WMS?", "why": "core"}]),
            SufficiencyVerdict: SufficiencyVerdict(sufficient=True),
            FactCheckReport: FactCheckReport(),
        }
        return self._next(self.scripts[schema], defaults[schema])

    def choose_tools(self, system, user, tools):
        self.calls["tools"] += 1
        return self._next(self.scripts["tools"],
                          [{"name": "knowledge_base_search", "args": {"query": "warehouse management system"}}])

    def write(self, system, user):
        self.calls["write"] += 1
        return self._next(self.scripts["write"], "A WMS controls stock movement inside a warehouse [1].")


@pytest.fixture
def fake_llm_cls():
    return FakeLLM


@pytest.fixture
def llm_error():
    return LLMError("quota exceeded (simulated)")
