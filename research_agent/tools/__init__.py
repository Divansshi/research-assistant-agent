"""
Builds the tool registry the agent uses.

The descriptions below are prompts in disguise: the LLM reads them to decide
which tool fits which question, so they say clearly what each tool is good at.
The `fallback` field wires up graceful degradation (web -> knowledge base,
arXiv -> web).
"""

from __future__ import annotations

from typing import Callable, Optional

from ..config import Settings
from .arxiv_search import make_arxiv_search
from .base import SearchHit, ToolError, ToolRegistry, ToolResult, ToolSpec
from .knowledge_base import make_knowledge_base_search
from .web_search import make_web_search

SearchFn = Callable[[str, int], list[SearchHit]]


def build_registry(settings: Settings, web_fn: Optional[SearchFn] = None,
                   arxiv_fn: Optional[SearchFn] = None, kb_fn: Optional[SearchFn] = None,
                   retry_delay: float = 0.5) -> ToolRegistry:
    """Create the three tools. Tests pass fake functions in so they never touch the network."""
    timeout = settings.tool_timeout_seconds
    specs = [
        ToolSpec(
            name="web_search",
            description=("Search the public web. Best for current events, companies, products, "
                         "market trends, news and anything recent."),
            func=web_fn or make_web_search(settings.tavily_api_key, timeout),
            fallback="knowledge_base_search",
        ),
        ToolSpec(
            name="arxiv_search",
            description=("Search arXiv for academic research papers. Best for scientific methods, "
                         "algorithms, machine learning techniques and the state of research."),
            func=arxiv_fn or make_arxiv_search(timeout),
            fallback="web_search",
        ),
        ToolSpec(
            name="knowledge_base_search",
            description=("Search the internal knowledge base of reference notes on warehouse management "
                         "(WMS), manufacturing execution (MES), inventory control, demand forecasting, "
                         "ERP integration and AI agents in operations. Best for definitions, formulas "
                         "and established practice."),
            func=kb_fn or make_knowledge_base_search(settings.knowledge_base_dir),
        ),
    ]
    return ToolRegistry(specs, timeout_seconds=timeout, retry_delay=retry_delay)


__all__ = ["build_registry", "SearchHit", "ToolError", "ToolRegistry", "ToolResult", "ToolSpec"]
