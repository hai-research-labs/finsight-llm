"""Library retriever: question -> company/year filters -> hybrid search -> passages."""

from __future__ import annotations

import re

from finsight.rag.index import Hit, HybridIndex
from finsight.rag.query import expand_keywords, wants_figures
from finsight.schemas import Filters
from finsight.service import Passage

_YEAR = re.compile(r"\b(?:FY\s?)?(20[0-3]\d)\b", re.IGNORECASE)
_FY_SHORT = re.compile(r"\bFY\s?(\d{2})\b", re.IGNORECASE)
_LEGAL_SUFFIX = re.compile(r"\b(inc|corp|corporation|co|company|ltd|plc|holdings|group)\.?$", re.I)


# Names people use that the SEC company name does not contain.
ALIASES: dict[str, tuple[str, ...]] = {
    "JNJ": ("jnj", "j&j"),
    "AXP": ("amex",),
    "GOOGL": ("google", "alphabet"),
    "META": ("facebook",),
    "XYZ": ("square",),
    "MMM": ("3m",),
}
# First words too common to identify a company on their own.
_GENERIC_FIRST = {"american", "general", "united", "international", "national", "first", "best"}


def _short_name(company: str) -> str:
    """'APPLE INC.' -> 'apple', 'CORNING INC /NY' -> 'corning', 'AMAZON COM INC' -> 'amazon'."""
    name = company.lower().replace(",", " ")
    name = re.sub(r"\s*/\w+/?$", "", name).strip()  # EDGAR state suffixes: "/NY", "/NEW"
    while True:
        stripped = _LEGAL_SUFFIX.sub("", name).strip(" .")
        stripped = re.sub(r"\s+com$", "", stripped)  # "AMAZON COM"
        if stripped == name:
            return name
        name = stripped


def _name_variants(ticker: str, company: str) -> list[str]:
    name = _short_name(company)
    variants = [name] if name else []
    first = name.split()[0] if name else ""
    if " " in name and len(first) >= 5 and first not in _GENERIC_FIRST:
        variants.append(first)  # "costco wholesale" -> "costco", "verizon communications"
    return variants + list(ALIASES.get(ticker, ()))


def detect_tickers(question: str, companies: dict[str, str]) -> list[str]:
    """Tickers whose symbol (as a word, upper-case), name or alias appear in the question."""
    found = []
    lowered = question.lower()
    for ticker, company in companies.items():
        if re.search(rf"(?<![A-Za-z]){re.escape(ticker)}(?![A-Za-z])", question):
            found.append(ticker)
            continue
        if any(
            re.search(rf"(?<![a-z0-9]){re.escape(v)}(?![a-z0-9])", lowered)
            for v in _name_variants(ticker, company)
        ):
            found.append(ticker)
    return found


def detect_year(question: str) -> int | None:
    """The latest fiscal year mentioned ("FY2015 - FY2017" -> 2017, "FY22" -> 2022).
    The latest filing also reports the earlier years, so it is the one to search."""
    years = [int(y) for y in _YEAR.findall(question)]
    years += [2000 + int(y) for y in _FY_SHORT.findall(question)]
    return max(years) if years else None


class LibraryRetriever:
    def __init__(
        self,
        index: HybridIndex,
        k: int = 4,
        min_similarity: float = 0.5,
        table_boost: float = 2.0,
    ) -> None:
        self.index = index
        self.k = k
        self.table_boost = table_boost
        # Below this cosine similarity the best chunk is not about the question:
        # return nothing, and the service refuses instead of answering from noise.
        self.min_similarity = min_similarity

    def search(self, question: str, filters: Filters | None, k: int | None = None) -> list[Hit]:
        """Ranked hits without the relevance threshold (used by retrieve and by the
        retrieval evaluation, which needs to see what a larger k would add)."""
        k = k or self.k
        tickers = [filters.ticker] if filters and filters.ticker else None
        tickers = tickers or detect_tickers(question, self.index.companies) or None
        year = filters.year if filters and filters.year else detect_year(question)

        keywords = expand_keywords(question)
        boost = self.table_boost if wants_figures(question) else 0.0
        hits = self.index.search(
            question, k=k, tickers=tickers, year=year, keyword_query=keywords, table_boost=boost
        )
        if not hits and year is not None and not (filters and filters.year):
            # The year came from the question text and the library has no filing for it:
            # search all years rather than return nothing.
            hits = self.index.search(
                question, k=k, tickers=tickers, keyword_query=keywords, table_boost=boost
            )
        return hits

    def retrieve(self, question: str, filters: Filters | None) -> list[Passage]:
        hits = self.search(question, filters)
        if not hits or max(h.dense for h in hits) < self.min_similarity:
            return []
        return [Passage(text=h.chunk.text, source=h.chunk.label) for h in hits]
