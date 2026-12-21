"""
Rule-based stand-ins for every LLM step.

These run in two situations:
  1. Offline mode (no API key): the whole agent still works end to end, which
     makes the tests free and lets anyone try the project straight after cloning.
  2. Graceful degradation: if the LLM fails mid-conversation (quota, outage,
     invalid JSON), the node uses these rules for that step, tells the user,
     and keeps going.

They're deliberately simple. The quality comes from the LLM; this is the safety net.
"""

from __future__ import annotations

import re

from .schemas import FactCheckReport, PlannedSubQuestion, ResearchPlan, SufficiencyVerdict
from .state import Evidence
from .tools.knowledge_base import tokenize

REUSE_PATTERNS = re.compile(
    r"\b(summari[sz]e|summary|shorter|shorten|simplify|simpler|in simple terms|bullet|tl;?dr|"
    r"rephrase|rewrite|explain (that|this|it) (again|differently)|eli5)\b", re.I)
FOLLOW_UP_PRONOUNS = re.compile(r"\b(it|its|that|those|these|they|them|this)\b", re.I)
ACADEMIC_WORDS = re.compile(
    r"\b(paper|papers|research|study|studies|algorithm|model|models|neural|learning|"
    r"deep|transformer|method|methods|arxiv|state of the art|benchmark)\b", re.I)
CITATION = re.compile(r"\[(\d+)\]")
GROUPED_CITATION = re.compile(r"\[\s*(\d+(?:\s*[,;]\s*\d+)+)\s*\]")


def normalize_citations(text: str) -> str:
    """Rewrite grouped citations like [17, 19] as [17][19], so every number is
    recognised by the source list and the fact-checker."""
    return GROUPED_CITATION.sub(
        lambda m: "".join(f"[{n}]" for n in re.split(r"\s*[,;]\s*", m.group(1).strip())), text)


def plan(question: str, topic: str, has_evidence: bool) -> ResearchPlan:
    q = question.strip()
    if has_evidence and REUSE_PATTERNS.search(q):
        return ResearchPlan(standalone_question=f"{q} (about: {topic})" if topic else q,
                            mode="reuse", sub_questions=[])
    standalone = q
    if topic and FOLLOW_UP_PRONOUNS.search(q) and len(q.split()) < 15:
        standalone = f"{q} (in the context of: {topic})"

    # Split comparisons and multi-part questions into separate sub-questions.
    parts: list[str] = []
    core = re.sub(r"^(compare|what('s| is) the difference between|difference between)\s+", "", q, flags=re.I)
    versus = re.split(r"\s+(?:vs\.?|versus|compared to|compared with|and)\s+", core, flags=re.I, maxsplit=1)
    if not re.match(r"^(compare|what('s| is) the difference|difference)|.*\b(vs\.?|versus|compared)\b", q, re.I):
        versus = [core]
    if len(versus) == 2:
        parts = [f"What is {versus[0].strip(' ?')}?", f"What is {versus[1].strip(' ?')}?", q]
    else:
        parts = [p.strip() + "?" for p in re.split(r"\?|;|\band also\b", q) if len(p.strip()) > 8]
    parts = parts or [q]
    subs = [PlannedSubQuestion(question=p, why="Part of the user's question.") for p in parts[:4]]
    return ResearchPlan(standalone_question=standalone, mode="research", sub_questions=subs)


def tool_calls(open_questions: list[str], max_calls: int) -> list[dict]:
    calls: list[dict] = []
    for question in open_questions:
        query = question.strip(" ?")[:120]
        calls.append({"name": "knowledge_base_search", "args": {"query": query}})
        calls.append({"name": "web_search", "args": {"query": query}})
        if ACADEMIC_WORDS.search(question):
            calls.append({"name": "arxiv_search", "args": {"query": query}})
    return calls[:max_calls]


def grade(standalone_question: str, turn_evidence: list[Evidence], tried: list[str]) -> SufficiencyVerdict:
    if len(turn_evidence) >= 2:
        return SufficiencyVerdict(sufficient=True)
    follow_up = f"{standalone_question} overview"
    if follow_up in tried:
        return SufficiencyVerdict(sufficient=True, missing=["Little evidence found."])
    return SufficiencyVerdict(sufficient=False, missing=["Not enough evidence yet."],
                              follow_up_queries=[follow_up])


def _first_sentences(text: str, n: int = 2) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(sentences[:n]).strip()


def answer(standalone_question: str, evidence: list[Evidence]) -> str:
    """Extractive answer: pick the most relevant snippets and cite them."""
    if not evidence:
        return ("I couldn't find any sources for this question, so I can't give a reliable answer. "
                "Try rephrasing it or asking about a narrower topic.")
    q_terms = set(tokenize(standalone_question))
    ranked = sorted(evidence, key=lambda e: len(q_terms & set(tokenize(e["title"] + " " + e["snippet"]))),
                    reverse=True)
    lines = ["*Offline mode: this answer was assembled from the sources without an LLM.*", ""]
    for item in ranked[:4]:
        lines.append(f"- **{item['title']}**: {_first_sentences(item['snippet'])} [{item['id']}]")
    return "\n".join(lines)


def check_citations(draft: str, evidence: list[Evidence]) -> FactCheckReport:
    """Deterministic check that runs in every mode: are the citations real?"""
    valid = {e["id"] for e in evidence}
    cited = {int(n) for n in CITATION.findall(draft)}
    problems = []
    if evidence and not cited:
        problems.append("The answer does not cite any sources.")
    for n in sorted(cited - valid):
        problems.append(f"Citation [{n}] does not match any collected source.")
    feedback = ("Only cite source numbers from the evidence list, and cite a source for every factual "
                "sentence." if problems else "")
    return FactCheckReport(unsupported_claims=problems, feedback=feedback)
