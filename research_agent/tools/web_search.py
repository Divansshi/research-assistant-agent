"""
Tool 1: web search.

Uses Tavily (a search API built for AI agents) when TAVILY_API_KEY is set,
and DuckDuckGo otherwise, which needs no key at all. Both return a list of
SearchHit objects so the rest of the agent doesn't care which one ran.
"""

from __future__ import annotations

import json
import urllib.request

from .base import SearchHit, ToolError
from .http import urlopen

TAVILY_URL = "https://api.tavily.com/search"


def make_web_search(tavily_api_key: str = "", timeout: int = 15):
    """Return the web search function. A factory lets tests swap in a fake."""

    def tavily_search(query: str, max_results: int) -> list[SearchHit]:
        payload = json.dumps({"query": query, "max_results": max_results,
                              "search_depth": "basic"}).encode()
        request = urllib.request.Request(
            TAVILY_URL, data=payload, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {tavily_api_key}"},
        )
        try:
            with urlopen(request, timeout) as response:
                data = json.loads(response.read().decode())
        except Exception as exc:
            raise ToolError(f"Tavily request failed: {exc}") from exc
        return [SearchHit(title=r.get("title", "Untitled"), url=r.get("url", ""),
                          snippet=(r.get("content") or "")[:1200])
                for r in data.get("results", []) if r.get("url")]

    def duckduckgo_search(query: str, max_results: int) -> list[SearchHit]:
        try:
            from ddgs import DDGS  # imported here so the package is only needed if used
        except ImportError as exc:
            raise ToolError("The 'ddgs' package is not installed (pip install ddgs).") from exc
        try:
            results = DDGS(timeout=timeout).text(query, max_results=max_results) or []
        except Exception as exc:
            raise ToolError(f"DuckDuckGo search failed: {exc}") from exc
        return [SearchHit(title=r.get("title", "Untitled"), url=r.get("href", ""),
                          snippet=(r.get("body") or "")[:1200])
                for r in results if r.get("href")]

    return tavily_search if tavily_api_key else duckduckgo_search
