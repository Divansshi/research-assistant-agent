"""Unit tests for the tools and the tool-calling mechanism."""

from __future__ import annotations

import time

from research_agent.config import PROJECT_ROOT
from research_agent.tools import SearchHit, ToolRegistry, ToolSpec
from research_agent.tools.arxiv_search import parse_arxiv_feed
from research_agent.tools.knowledge_base import KnowledgeBase

from .conftest import broken


def test_knowledge_base_finds_the_right_section():
    kb = KnowledgeBase(PROJECT_ROOT / "knowledge_base")
    hits = kb.search("economic order quantity formula", 3)
    assert hits and "Economic Order Quantity" in hits[0].title
    assert hits[0].url.startswith("knowledge_base/inventory_management.md#")


def test_knowledge_base_handles_stopword_only_query():
    assert KnowledgeBase(PROJECT_ROOT / "knowledge_base").search("what is the", 3) == []


def test_registry_validates_arguments():
    registry = ToolRegistry([ToolSpec("t", "test", lambda q, n: [])], retry_delay=0)
    assert registry.run("t", {}).status == "failed"                       # missing query
    assert registry.run("t", {"query": "x", "max_results": 50}).status == "failed"  # out of range
    assert registry.run("t", {"query": "   "}).error == "Empty search query."


def test_registry_retries_then_succeeds():
    calls = {"n": 0}

    def flaky(query, n):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("temporary glitch")
        return [SearchHit("ok", "https://ok", "fine")]

    result = ToolRegistry([ToolSpec("flaky", "d", flaky)], retry_delay=0).run("flaky", {"query": "x"})
    assert result.status == "ok" and result.attempts == 2


def test_registry_times_out_slow_tools():
    def slow(query, n):
        time.sleep(3)
        return []

    registry = ToolRegistry([ToolSpec("slow", "d", slow)], timeout_seconds=1, retries=0)
    started = time.time()
    result = registry.run("slow", {"query": "x"})
    assert result.status == "failed" and "timed out" in result.error
    assert time.time() - started < 2.5


def test_fallback_chain_reports_both_failures():
    registry = ToolRegistry([ToolSpec("a", "d", broken, fallback="b"), ToolSpec("b", "d", broken)], retry_delay=0)
    result = registry.run("a", {"query": "x"})
    assert result.status == "failed" and "fallback b also failed" in result.error


def test_arxiv_parser():
    xml = """<feed xmlns="http://www.w3.org/2005/Atom"><entry>
      <id>http://arxiv.org/abs/1234.5678v1</id><published>2024-05-01T00:00:00Z</published>
      <title>Deep  Demand
      Forecasting</title><summary>We forecast demand.</summary>
      <author><name>A. Author</name></author></entry></feed>"""
    hits = parse_arxiv_feed(xml)
    assert hits[0].title == "Deep Demand Forecasting (2024)"
    assert hits[0].url == "http://arxiv.org/abs/1234.5678v1"
    assert "A. Author" in hits[0].snippet


def test_arxiv_query_requires_every_key_term():
    from research_agent.tools.arxiv_search import build_arxiv_query
    query = build_arxiv_query("recent research approaches to demand forecasting with machine learning")
    assert query == "all:demand AND all:forecasting AND all:machine AND all:learning"


def test_grouped_citations_are_split():
    from research_agent.heuristics import normalize_citations
    assert normalize_citations("Models vary [17, 19] and [3,4].") == "Models vary [17][19] and [3][4]."


def test_knowledge_base_answers_small_order_picking():
    kb = KnowledgeBase(PROJECT_ROOT / "knowledge_base")
    hits = kb.search("batch or zone picking for orders with one or two items", 1)
    assert "Choosing a picking strategy" in hits[0].title
