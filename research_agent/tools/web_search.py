"""
Web search.

Uses Tavily if TAVILY_API_KEY is set, otherwise DuckDuckGo (no key needed).
Both return SearchHit objects, so callers don't need to know which ran.
"""

from __future__ import annotations

import json
import urllib.request

from .base import SearchHit, ToolError
from .http import urlopen

TAVILY_URL = "https://api.tavily.com/search"
SEARCH_TRIES = 3  # the free search can return only ad links, so try again before giving up
AD_LINKS = ("bing.com/aclick", "duckduckgo.com/y.js", "google.com/aclk", "googleadservices.com")


def is_real_link(url: str) -> bool:
    """False for ad links and for cut-off redirect paths such as '/go/v1/...'."""
    return url.startswith(("http://", "https://")) and not any(ad in url for ad in AD_LINKS)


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
        last_error = "only ad or redirect links came back"
        for _ in range(SEARCH_TRIES):
            try:
                # Ask for extra results, because some are dropped below.
                results = DDGS(timeout=timeout).text(query, max_results=max_results * 3) or []
            except Exception as exc:
                last_error = str(exc)
                continue
            hits = [SearchHit(title=r.get("title", "Untitled"), url=r["href"],
                              snippet=(r.get("body") or "")[:1200])
                    for r in results if is_real_link(r.get("href", ""))]
            if hits:
                return hits[:max_results]
        raise ToolError(f"DuckDuckGo search failed: {last_error}")

    return tavily_search if tavily_api_key else duckduckgo_search
