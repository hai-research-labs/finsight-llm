"""Request/response contract of /ask. Already shaped for RAG (v2):
`filters` and `citations` exist now, so adding retrieval changes no client code."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Filters(BaseModel):
    ticker: str | None = Field(default=None, max_length=10, pattern=r"^[A-Za-z.\-]+$")
    year: int | None = Field(default=None, ge=1993, le=2100)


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


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    refused: bool
    reason: str | None
    model: str
    request_id: str
    latency_ms: int
