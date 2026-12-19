"""Library retriever: question -> company/year filters -> hybrid search -> passages."""

from __future__ import annotations

import re

from finsight.rag.index import HybridIndex
from finsight.schemas import Filters
from finsight.service import Passage

_YEAR = re.compile(r"\b(?:FY\s?)?(20[0-3]\d)\b", re.IGNORECASE)
_LEGAL_SUFFIX = re.compile(r"\b(inc|corp|corporation|co|company|ltd|plc|holdings|group)\.?$", re.I)


def _short_name(company: str) -> str:
    """'APPLE INC.' -> 'apple', 'Microsoft Corp' -> 'microsoft'."""
    name = company.lower().replace(",", " ").strip()
    while True:
        stripped = _LEGAL_SUFFIX.sub("", name).strip(" .")
        if stripped == name:
            return name
        name = stripped


def detect_tickers(question: str, companies: dict[str, str]) -> list[str]:
    """Tickers whose symbol (as a word, upper-case) or short name appear in the question."""
    found = []
    lowered = question.lower()
    for ticker, company in companies.items():
        if re.search(rf"(?<![A-Za-z]){re.escape(ticker)}(?![A-Za-z])", question):
            found.append(ticker)
            continue
        name = _short_name(company)
        if name and re.search(rf"\b{re.escape(name)}\b", lowered):
            found.append(ticker)
    return found


def detect_year(question: str) -> int | None:
    m = _YEAR.search(question)
    return int(m.group(1)) if m else None


class LibraryRetriever:
    def __init__(self, index: HybridIndex, k: int = 4, min_similarity: float = 0.5) -> None:
        self.index = index
        self.k = k
        # Below this cosine similarity the best chunk is not about the question:
        # return nothing, and the service refuses instead of answering from noise.
        self.min_similarity = min_similarity

    def retrieve(self, question: str, filters: Filters | None) -> list[Passage]:
        tickers = [filters.ticker] if filters and filters.ticker else None
        tickers = tickers or detect_tickers(question, self.index.companies) or None
        year = filters.year if filters and filters.year else detect_year(question)

        hits = self.index.search(question, k=self.k, tickers=tickers, year=year)
        if not hits and year is not None and not (filters and filters.year):
            # The year came from the question text and the library has no filing for it:
            # search all years rather than return nothing.
            hits = self.index.search(question, k=self.k, tickers=tickers)
        if not hits or max(h.dense for h in hits) < self.min_similarity:
            return []
        return [Passage(text=h.chunk.text, source=h.chunk.label) for h in hits]
