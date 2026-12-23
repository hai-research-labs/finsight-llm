"""Request/response contract of /ask. Already shaped for RAG (v2):
`filters` and `citations` exist now, so adding retrieval changes no client code."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Filters(BaseModel):
    ticker: str | None = Field(default=None, max_length=10, pattern=r"^[A-Za-z.\-]+$")
    year: int | None = Field(default=None, ge=1993, le=2100)


class AddCompanyRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=10, pattern=r"^[A-Za-z.\-]+$")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    context: str | None = Field(
        default=None, max_length=12_000, description="Optional pasted 10-K excerpt"
    )
    filters: Filters | None = None


class Citation(BaseModel):
    tag: str  # "Source 1"
    text: str  # the passage, truncated for display
    source: str  # "pasted context" or, with RAG, "AAPL 10-K 2023, Item 7"


class CalculationInfo(BaseModel):
    """Set when the answer was computed by finsight.calculator."""

    inputs: dict[str, str]  # {"A": "$391,035 million [Source 1]"}
    formula: str  # "(A - B) / B * 100"
    result: str  # recomputed, e.g. "2.0%"
    model_answer: str | None  # what the model wrote on its Answer line
    model_was_right: bool


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    refused: bool
    reason: str | None
    model: str
    request_id: str
    latency_ms: int
    calculation: CalculationInfo | None = None
    # True when the same question was answered before and the stored answer is returned.
    cached: bool = False
