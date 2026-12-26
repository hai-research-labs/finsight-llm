"""Request/response contract of /ask. Already shaped for RAG (v2):
`filters` and `citations` exist now, so adding retrieval changes no client code."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class Filters(BaseModel):
    ticker: str | None = Field(default=None, max_length=10, pattern=r"^[A-Za-z.\-]+$")
    year: int | None = Field(default=None, ge=1993, le=2100)


class AddCompanyRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=10, pattern=r"^[A-Za-z.\-]+$")
    # None: the latest 10-K. EDGAR has full-text 10-Ks from 2001 on.
    fiscal_year: int | None = Field(default=None, ge=2001, le=2100)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    context: str | None = Field(
        default=None, max_length=12_000, description="Optional pasted 10-K excerpt"
    )
    filters: Filters | None = None
    previous: str | None = Field(
        default=None,
        max_length=1000,
        description="The question before this one, to complete a follow-up such as 'and in 2024?'",
    )

    @field_validator("question", "previous")
    @classmethod
    def _straight_apostrophes(cls, value: str | None) -> str | None:
        """Phones type "Adobe\u2019s"; questions are read with "Adobe's"."""
        return value and value.replace("\u2019", "'")


class Citation(BaseModel):
    tag: str  # "Source 1"
    text: str  # the passage, truncated for display
    source: str  # "pasted context" or, with RAG, "AAPL 10-K 2023, Item 7"


class Filing(BaseModel):
    """A 10-K on sec.gov."""

    filed: str  # date
    url: str | None  # its folder


class CalculationInfo(BaseModel):
    """Set when code computed the answer: from the model's formula (finsight.checks.calculator)
    or from SEC data, without the model (finsight.sec.ratios)."""

    inputs: dict[str, str]  # {"A": "$391,035 million [Source 1]"}
    formula: str  # "(A - B) / B * 100"
    result: str  # recomputed, e.g. "2.0%"
    model_answer: str | None  # what the model wrote on its Answer line
    model_was_right: bool
    filings: list[Filing] = []  # the 10-Ks, when the inputs are SEC data


class SeriesPoint(BaseModel):
    fiscal_year: int
    value_usd: float | None  # None: no 10-K reports this item for that year, or a ratio
    ratio: float | None = None  # a percentage or ratio, by the `unit` of the series
    period_end: str | None = None  # "2026-01-31"
    filed: str | None = None  # date of the 10-K the value comes from
    filing_url: str | None = None  # folder of that 10-K on sec.gov
    note: str | None = None  # which of several figures of one year this is

    @property
    def known(self) -> bool:
        return self.value_usd is not None or self.ratio is not None


class SeriesInfo(BaseModel):
    """Set when a multi-year question was answered from SEC XBRL data (finsight.sec.series)."""

    ticker: str
    company: str
    metric: str  # "total revenue"
    points: list[SeriesPoint]  # one for each year asked, in order
    source_url: str  # the SEC company-facts document
    unit: Literal["usd", "pct", "ratio"] = "usd"


class TraceStep(BaseModel):
    """One stage of an answer, for the "How this answer was made" panel."""

    name: str  # "search", "model", "checks", ...
    ms: int
    detail: str  # plain words, e.g. "4 passages from AAPL 10-K FY2026"
    ok: bool | None = None  # for checks: passed or not
    # Extra OpenTelemetry span attributes; not sent to the browser.
    attributes: dict[str, Any] = Field(default_factory=dict, exclude=True)


class TracePassage(BaseModel):
    source: str  # "AAPL 10-K FY2026, Item 8. Financial Statements"
    similarity: float | None  # cosine similarity to the question (None: pasted)
    cited: bool  # the answer cites it


class Trace(BaseModel):
    steps: list[TraceStep]
    passages: list[TracePassage] = []
    total_ms: int


# How far an answer was checked, shown as a label beside it:
#   sec_verified  the final figure equals what the company filed for the item and year asked
#   in_source     each figure is in the passage it cites, but this item was not compared
#                 with SEC data (not recognized, not filed, no figure, or SEC unreachable)
#   withheld      an answer was written, failed a check and is not shown
Verification = Literal["sec_verified", "in_source", "withheld"]


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    refused: bool
    reason: str | None
    # None when no answer was written (question declined, or nothing found).
    verification: Verification | None = None
    # The passages did not hold the answer; `answer` gives the value filed with the SEC.
    from_sec: bool = False
    model: str
    request_id: str
    latency_ms: int
    calculation: CalculationInfo | None = None
    # True when the same question was answered before and the stored answer is returned.
    cached: bool = False
    trace: Trace | None = None
    # Multi-year answers from SEC XBRL data, shown as a table.
    series: SeriesInfo | None = None
    # The question as searched, when spelling was corrected ("Marin" -> "margin") or a
    # follow-up was completed ("and in 2024?").
    interpreted: str | None = None
    # What to send as `previous` with the next question. Not always this question: after
    # "why did it fall?" a follow-up is still about the company and item before it.
    carried: str | None = None
    # Versions of an ambiguous question, or of one with a misspelt company, to choose from.
    suggestions: list[str] = []
