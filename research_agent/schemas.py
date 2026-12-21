"""
Pydantic schemas for STRUCTURED OUTPUT.

Instead of asking the LLM for free text and hoping we can parse it, we hand it
one of these classes and it must reply with JSON that fits. LangChain's
`with_structured_output(Schema)` does the conversion and gives us back a real
Python object, so `plan.sub_questions[0].question` just works.

The `description=` texts matter: they are sent to the LLM as instructions.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PlannedSubQuestion(BaseModel):
    question: str = Field(description="A focused question that can be answered with one or two searches.")
    why: str = Field(description="One short sentence on why this helps answer the user's question.")


class ResearchPlan(BaseModel):
    standalone_question: str = Field(
        description="The user's latest question rewritten so it makes sense on its own, "
        "with words like 'it', 'that' or 'those' replaced using the conversation history."
    )
    mode: Literal["research", "reuse"] = Field(
        description="'reuse' ONLY if the user is asking to reformat, summarise, shorten or explain "
        "an earlier answer and the sources already collected are enough. Otherwise 'research'."
    )
    sub_questions: list[PlannedSubQuestion] = Field(
        default_factory=list,
        description="Between 1 and 4 sub-questions that together answer the question. Empty if mode is 'reuse'.",
    )


class SufficiencyVerdict(BaseModel):
    sufficient: bool = Field(description="True if the evidence is enough to answer every part of the question well.")
    missing: list[str] = Field(default_factory=list, description="Parts of the question the evidence does not cover yet.")
    follow_up_queries: list[str] = Field(
        default_factory=list,
        description="At most 3 new search queries that would fill the gaps. Empty if sufficient.",
    )


class FactCheckReport(BaseModel):
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Claims in the answer that are NOT supported by the source they cite (or cite nothing). "
        "Quote each claim briefly. Empty if everything is supported.",
    )
    feedback: str = Field(
        default="",
        description="If there are unsupported claims: short instructions for fixing the answer. Otherwise empty.",
    )
