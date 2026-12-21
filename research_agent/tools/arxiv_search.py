"""
Tool 2: academic paper search on arXiv.

arXiv has a free public API (no key needed) that returns results as Atom XML.
We parse the XML with Python's built-in ElementTree, so there's no extra
dependency.
"""

from __future__ import annotations

import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from .base import SearchHit, ToolError
from .http import urlopen

ARXIV_URL = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def parse_arxiv_feed(xml_text: str) -> list[SearchHit]:
    """Turn arXiv's Atom XML into SearchHits. Separate function so tests can call it offline."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ToolError(f"arXiv returned invalid XML: {exc}") from exc
    hits = []
    for entry in root.findall(f"{ATOM}entry"):
        title = _clean(entry.findtext(f"{ATOM}title", ""))
        url = _clean(entry.findtext(f"{ATOM}id", ""))
        summary = _clean(entry.findtext(f"{ATOM}summary", ""))
        published = _clean(entry.findtext(f"{ATOM}published", ""))[:10]
        authors = [_clean(a.findtext(f"{ATOM}name", "")) for a in entry.findall(f"{ATOM}author")]
        byline = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
        if title and url:
            hits.append(SearchHit(
                title=f"{title} ({published[:4]})" if published else title,
                url=url,
                snippet=f"{byline}. {summary}"[:1200],
            ))
    return hits


GENERIC_WORDS = {"recent", "latest", "new", "approaches", "approach", "research", "paper", "papers",
                 "study", "studies", "methods", "method", "techniques", "overview", "survey", "using", "based",
                 "current", "state", "art", "trends"}


def build_arxiv_query(query: str) -> str:
    """Turn a plain query into arXiv's search syntax.

    arXiv treats `all:demand forecasting machine learning` as "demand" in any field
    OR'd loosely with the other words, which returns unrelated papers. Requiring
    every meaningful word (AND) in the title or abstract gives relevant results.
    Generic words like "recent" or "approaches" are dropped because papers rarely
    use them in a way that helps matching.
    """
    from .knowledge_base import tokenize  # same stopword list as the knowledge base
    words = [w for w in tokenize(query) if w not in GENERIC_WORDS][:6]
    if not words:
        words = tokenize(query)[:6] or [query.strip()]
    return " AND ".join(f"all:{w}" for w in words)


def make_arxiv_search(timeout: int = 15):
    def arxiv_search(query: str, max_results: int) -> list[SearchHit]:
        params = urllib.parse.urlencode({
            "search_query": build_arxiv_query(query), "start": 0,
            "max_results": max_results, "sortBy": "relevance",
        })
        request = urllib.request.Request(f"{ARXIV_URL}?{params}",
                                         headers={"User-Agent": "research-assistant-agent/1.0"})
        try:
            with urlopen(request, timeout) as response:
                xml_text = response.read().decode("utf-8", errors="replace")
        except Exception as exc:
            raise ToolError(f"arXiv request failed: {exc}") from exc
        return parse_arxiv_feed(xml_text)

    return arxiv_search
