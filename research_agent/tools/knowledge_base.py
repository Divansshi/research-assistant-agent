"""
Search over the local Markdown files in `knowledge_base/`.

Each file is split into sections at its headings, and sections are ranked
against the query with BM25. Pure Python, works offline, and is fast enough
for a few hundred sections. A larger corpus would need embeddings and a vector
store (see the write-up). Add a .md or .txt file to `knowledge_base/` to extend it.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .base import SearchHit, ToolError

STOPWORDS = set("""
a an and are as at be by can do does for from how i in is it its of on or
that the their this to was what when where which who why will with you your
about into than then there these those we our they them vs versus
""".split())


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


@dataclass
class Section:
    doc_title: str
    heading: str
    text: str
    path: str
    tokens: list[str]


class KnowledgeBase:
    k1 = 1.5    # BM25 parameter: how quickly repeated words stop adding score
    b = 0.75    # BM25 parameter: how much long sections are penalised

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.sections: list[Section] = []
        self._load()
        self.doc_freq = Counter()
        for section in self.sections:
            self.doc_freq.update(set(section.tokens))
        self.avg_len = (sum(len(s.tokens) for s in self.sections) / len(self.sections)) if self.sections else 0

    def _load(self) -> None:
        if not self.directory.exists():
            return
        for file in sorted(self.directory.glob("*")):
            if file.suffix.lower() not in {".md", ".txt"} or file.name.lower() == "readme.md":
                continue
            text = file.read_text(encoding="utf-8", errors="replace")
            title_match = re.search(r"^#\s+(.+)$", text, flags=re.M)
            doc_title = title_match.group(1).strip() if title_match else file.stem.replace("_", " ").title()
            # Split on level-2 headings ("## ..."); each piece becomes one searchable section.
            parts = re.split(r"^##\s+", text, flags=re.M)
            intro = re.sub(r"^#\s+.+$", "", parts[0], flags=re.M).strip()
            chunks = [("Overview", intro)] if intro else []
            for part in parts[1:]:
                heading, _, body = part.partition("\n")
                chunks.append((heading.strip(), body.strip()))
            for heading, body in chunks:
                if not body:
                    continue
                rel = f"knowledge_base/{file.name}#{_slug(heading)}"
                self.sections.append(Section(doc_title, heading, body, rel,
                                             tokenize(f"{doc_title} {heading} {body}")))

    def search(self, query: str, max_results: int = 3) -> list[SearchHit]:
        if not self.sections:
            raise ToolError(f"Knowledge base folder is empty or missing: {self.directory}")
        terms = tokenize(query)
        if not terms:
            return []
        n_docs = len(self.sections)
        scored = []
        for section in self.sections:
            counts = Counter(section.tokens)
            score = 0.0
            for term in terms:
                freq = counts.get(term, 0)
                if not freq:
                    continue
                df = self.doc_freq[term]
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                norm = freq + self.k1 * (1 - self.b + self.b * len(section.tokens) / self.avg_len)
                score += idf * freq * (self.k1 + 1) / norm
            if score > 0:
                scored.append((score, section))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [SearchHit(title=f"{s.doc_title}: {s.heading}", url=s.path,
                          snippet=re.sub(r"\s+", " ", s.text)[:1200])
                for _, s in scored[:max_results]]


def make_knowledge_base_search(directory: Path):
    kb = KnowledgeBase(directory)

    def knowledge_base_search(query: str, max_results: int) -> list[SearchHit]:
        return kb.search(query, max_results)

    return knowledge_base_search
