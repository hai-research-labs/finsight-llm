"""Library retriever: question -> company/year filters -> hybrid search -> passages."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from functools import lru_cache
from typing import Any, Protocol

from finsight.rag.index import Hit, HybridIndex
from finsight.rag.query import expand_keywords, wants_figures
from finsight.schemas import Filters
from finsight.service import Passage

_YEAR = re.compile(r"\b(?:FY\s?)?(20[0-3]\d)\b", re.IGNORECASE)
_FY_SHORT = re.compile(r"\bFY\s?(\d{2})\b", re.IGNORECASE)
_LEGAL = "inc|corp|corporation|co|company|ltd|plc|holdings|group"
_LEGAL_SUFFIX = re.compile(rf"\b({_LEGAL})\.?$", re.I)
# The rest of the full name, as the company list shows it: "Boeing Co", "Amazon.com, Inc.".
_FULL_NAME = rf"(?:\.com\b)?(?:,?\s+(?:com|{_LEGAL})\b\.?)*"


# Names people use that the SEC company name does not contain.
ALIASES: dict[str, tuple[str, ...]] = {
    "JNJ": ("jnj", "j&j"),
    "AWK": ("american water",),
    "AXP": ("amex",),
    "GOOGL": ("google", "alphabet"),
    "META": ("meta", "facebook"),
    "KO": ("coca-cola", "coke"),
    "PEP": ("pepsi",),
    "JPM": ("jpmorgan", "jp morgan"),
    "XYZ": ("square",),
    "MMM": ("3m",),
}
# Products and services that belong to one company only. They name it when the question names
# no company, and stay in the question, because the question is about them.
BRANDS: dict[str, tuple[str, ...]] = {
    "AAPL": ("iphone", "ipad"),
    "AMZN": ("aws",),
    "GOOGL": ("youtube",),
    "MSFT": ("azure", "linkedin", "xbox"),
    "META": ("instagram", "whatsapp"),
}
# First words too common to identify a company on their own.
_GENERIC_FIRST = {"american", "general", "united", "international", "national", "first", "best"}


def short_name(company: str) -> str:
    """'APPLE INC.' -> 'apple', 'CORNING INC /NY' -> 'corning', 'AMAZON COM INC' -> 'amazon'."""
    name = company.lower().replace(",", " ")
    name = re.sub(r"\s*/\s*\w+\s*/?$", "", name).strip()  # EDGAR state suffixes: "/NY", "/ MA"
    while True:
        stripped = _LEGAL_SUFFIX.sub("", name).strip(" .")
        stripped = re.sub(r"\s+com$", "", stripped)  # "AMAZON COM"
        if stripped == name:
            return name
        name = stripped


def name_variants(ticker: str, company: str) -> list[str]:
    name = short_name(company)
    variants = [name] if name else []
    first = name.split()[0] if name else ""
    if " " in name and len(first) >= 5 and first not in _GENERIC_FIRST:
        variants.append(first)  # "costco wholesale" -> "costco", "verizon communications"
    return variants + list(ALIASES.get(ticker, ()))


# Tickers that are also ordinary words: matched only when written in capitals.
_WORD_TICKERS = {
    "all",
    "an",
    "are",
    "big",
    "cost",
    "core",
    "fast",
    "good",
    "home",
    "key",
    "life",
    "love",
    "low",
    "main",
    "meta",
    "now",
    "on",
    "one",
    "play",
    "safe",
    "see",
    "sell",
    "site",
    "star",
    "true",
    "well",
    "work",
    "cash",
    "bank",
    "gold",
    "plan",
    "nice",
    "hope",
    "wash",
    "net",
}
# Common three-letter words, which a lower-case three-letter ticker must not be
# ("cat" is Caterpillar only as "CAT"; "awk" is American Water Works either way).
_SHORT_WORDS_TEXT = """
    ups dow met peg reg hon luv yum wat jan feb mar apr jun jul aug sep oct nov dec
    the and for are but not you all any can had her was one our out day get has him his
    how man new now old see two way who did its let put say she too use per net low key
    big cat car pay top buy sum tax fee gap hum dis yes off own end far few why ask run
    set act add age ago air art bad bit box boy bus cut die dog due eat eye fit fly fun
    god guy hit hot ice job lay leg lie lot mom oil pop raw red sea sir sit six son ten
    tie toy try war win won yet aim arm bed bet bid bio cap cop cow cry dry ear egg era
    fan fat fix fox gas gun hat hey lab lap law led lip log mad map mix nor nut odd pan
    pet pin pit pot pro rat ray rid row sad sat sky spy sun tap tea tin tip van wet via
    inc ltd plc com usa
"""
SHORT_WORDS = frozenset(_SHORT_WORDS_TEXT.split())


@lru_cache(maxsize=4096)
def mention(ticker: str, company: str) -> re.Pattern[str]:
    """Matches the ways a question can name the company: its symbol in capitals, or in
    any case when it has 3+ letters and is not an ordinary word ("nflx", "awk" yes;
    "cost", "cat" no: those tickers are also words), its name, or an alias. Also the plural
    or possessive without an apostrophe: "apples risk factors", and the full legal name."""
    low = ticker.lower()
    loose = [re.escape(v) for v in name_variants(ticker, company)]
    if len(low) >= 3 and low.isalpha() and low not in _WORD_TICKERS and low not in SHORT_WORDS:
        loose.append(re.escape(low))
    names = "|".join(sorted(loose, key=len, reverse=True))
    symbol = rf"(?<![A-Za-z]){re.escape(ticker)}(?:'s)?(?![A-Za-z])"
    if not names:
        return re.compile(symbol)
    return re.compile(rf"(?i:(?<![a-z0-9])(?:{names}){_FULL_NAME}(?:'?s'?)?(?![a-z0-9]))|{symbol}")


def without_names(question: str, tickers: Iterable[str], companies: dict[str, str]) -> str:
    """The question without the names of the companies it asks about. The search already
    looks only in their filings, where the name says nothing about which passage holds
    the answer: it favours the passages that repeat it (the cover page, legal notes)."""
    out = question
    for ticker in tickers:
        if ticker in companies:
            out = mention(ticker, companies[ticker]).sub(" ", out)
    return out if re.search(r"[A-Za-z]{2}|[A-Za-z]&[A-Za-z]", out) else question


def detect_tickers(question: str, companies: dict[str, str]) -> list[str]:
    """Tickers whose symbol, name or alias appear in the question (mention), else those of
    the brands in it: "AWS revenue in 2024" is about Amazon."""
    named = [t for t, company in companies.items() if mention(t, company).search(question)]
    if named:
        return named
    words = set(re.findall(r"[a-z]+", question.lower()))
    return [t for t, brands in BRANDS.items() if t in companies and words.intersection(brands)]


def detect_year(question: str) -> int | None:
    """The latest fiscal year mentioned ("FY2015 - FY2017" -> 2017, "FY22" -> 2022).
    The latest filing also reports the earlier years, so it is the one to search."""
    years = [int(y) for y in _YEAR.findall(question)]
    years += [2000 + int(y) for y in _FY_SHORT.findall(question)]
    return max(years) if years else None


# A 10-K shows the income statement of three years, so a year's figures are also in the
# two reports after its own. (The balance sheet covers two years: the next report only.)
LATER_REPORTS = 2


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Reads the question and a chunk together (a cross-encoder), which judges
    relevance far better than comparing two separate embeddings, but costs one
    model pass per chunk. So it only reorders the few dozen candidates the
    hybrid search returns. ONNX through fastembed: CPU-only, no torch."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = model_name
        self._model = TextCrossEncoder(model_name=model_name)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, list(texts))]


def make_reranker(model_name: str | None) -> Reranker | None:
    return CrossEncoderReranker(model_name) if model_name else None


class LibraryRetriever:
    def __init__(
        self,
        index: HybridIndex,
        k: int = 4,
        min_similarity: float = 0.5,
        table_boost: float = 2.0,
        reranker: Reranker | None = None,
        candidates: int = 30,
        rerank_mode: str = "fuse",
        figure_dense_weight: float = 0.0,
    ) -> None:
        self.index = index
        self.k = k
        self.table_boost = table_boost
        # With a reranker: fetch this many hybrid-search hits, keep the best k.
        self.reranker = reranker
        self.candidates = candidates
        # "replace": order by the reranker alone. "fuse": reciprocal-rank fusion of
        # the hybrid order and the reranker order, so the finance-specific signals
        # of the hybrid search (glossary, table boost) are not thrown away.
        self.rerank_mode = rerank_mode
        # Below this cosine similarity the best chunk is not about the question:
        # return nothing, and the service refuses instead of answering from noise.
        self.min_similarity = min_similarity
        # Weight of the meaning-based ranking for questions that want figures. 0 = keyword
        # search alone, which finds more of them (docs/engineering-log.md, 2026-12-23).
        self.figure_dense_weight = figure_dense_weight

    def latest_year(self, ticker: str) -> int | None:
        """The most recent fiscal year held for `ticker`, or None."""
        catalog = getattr(self.index, "catalog", None)
        if catalog is not None:
            entry = catalog().get(ticker)
            return max(entry[1]) if entry and entry[1] else None
        years = {c.fiscal_year for c in getattr(self.index, "chunks", ()) if c.ticker == ticker}
        return max(years) if years else None

    def search(
        self,
        question: str,
        filters: Filters | None,
        k: int | None = None,
        latest_by_default: bool = False,
    ) -> list[Hit]:
        """Ranked hits without the relevance threshold (used by retrieve and by the
        retrieval evaluation, which needs to see what a larger k would add).
        With `latest_by_default`, a question about one company that names no year
        searches that company's latest filing, instead of mixing passages from
        several years (user test: an undated Apple question cited FY2018 and FY2022)."""
        k = k or self.k
        n = max(k, self.candidates) if self.reranker else k
        tickers = [filters.ticker] if filters and filters.ticker else None
        tickers = tickers or detect_tickers(question, self.index.companies) or None
        year = filters.year if filters and filters.year else detect_year(question)
        if year is None and latest_by_default and tickers and len(tickers) == 1:
            year = self.latest_year(tickers[0])

        keywords = expand_keywords(without_names(question, tickers or (), self.index.companies))
        figures = wants_figures(question)
        boost = self.table_boost if figures else 0.0
        w = self.figure_dense_weight
        weight: dict[str, Any] = {"dense_weight": w} if figures and w != 1.0 else {}
        years: list[int | None] = [year]
        if year is not None and not (filters and filters.year):
            # The year came from the question text. If the library has no filing for it, take
            # the next one that still reports it, and search all years only after that.
            years += [*(year + later for later in range(1, LATER_REPORTS + 1)), None]
        hits: list[Hit] = []
        for searched in years:
            hits = self.index.search(
                question,
                k=n,
                tickers=tickers,
                year=searched,
                keyword_query=keywords,
                table_boost=boost,
                **weight,
            )
            if hits:
                break
        if self.reranker and hits:
            # The section title helps: "Item 8. Financial Statements" vs "Item 1A. Risk".
            scores = self.reranker.score(
                question, [f"{h.chunk.label}\n{h.chunk.text}" for h in hits]
            )
            order = sorted(range(len(hits)), key=lambda i: scores[i], reverse=True)
            if self.rerank_mode == "fuse":
                rerank_rank = {i: r for r, i in enumerate(order)}
                fused = {i: 1 / (60 + i) + 1 / (60 + rerank_rank[i]) for i in range(len(hits))}
                order = sorted(fused, key=lambda i: fused[i], reverse=True)
            hits = [hits[i] for i in order]
        return hits[:k]

    def retrieve(self, question: str, filters: Filters | None) -> list[Passage]:
        # No company named: searching all filings returns some company's passage,
        # and the model then attributes it to whatever the question implied
        # (user tests: "Meta legal proceedings" answered from a JPMorgan filing).
        # Return nothing, so the user is asked to name a company.
        if not (filters and filters.ticker) and not detect_tickers(question, self.index.companies):
            return []
        hits = self.search(question, filters, latest_by_default=True)
        if not hits or max(h.dense for h in hits) < self.min_similarity:
            return []
        return [Passage(text=h.chunk.text, source=h.chunk.label, score=h.dense) for h in hits]
