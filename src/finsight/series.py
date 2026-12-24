"""Multi-year questions ("Walmart's total revenue from 2018 to 2026") answered
from the SEC's XBRL data instead of the language model.

A question about a range of years ("from 2020 to 2022") asks for one figure
per year. Answered from report text, that needs one model answer per year
(about 20 s each on the server), every report in the range loaded, and the
model is tempted to add the years up instead. Companies also file each figure
in machine-readable form (XBRL), and the SEC publishes all of a company's
figures in one JSON document
("company facts"). For standard items (revenue, net income, total assets, ...)
that gives the whole range in one request, each value tied to the 10-K it was
filed in, which the answer links to.

For each fiscal year the value from the earliest 10-K that reports it is used:
the figure as originally published in that year's report, not a later
restatement. Fiscal years are labelled by the calendar year the period ends in,
as in the rest of the app (Walmart's fiscal 2026 ends in January 2026).
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol

from finsight.data.sft_v2 import METRICS, Metric
from finsight.rag.retriever import detect_tickers
from finsight.schemas import SeriesInfo, SeriesPoint

log = logging.getLogger(__name__)

FACTS_SOURCE = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
FILING_FOLDER = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/"

_RANGE = re.compile(
    r"\b(?:fiscal\s+|FY\s*)?((?:19|20)\d{2})\s*(?:to|through|until|and|-|\u2013)\s*"
    r"(?:fiscal\s+|FY\s*)?((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
# Ratios and per-share figures are not single XBRL items: leave them to the model.
_NOT_A_SERIES = re.compile(
    r"\b(margin|ratio|growth|grew|change|per share|percentage|percent|average|turnover)\b|%",
    re.IGNORECASE,
)
# First match wins, so the more specific phrases come first.
_METRIC_WORDS: tuple[tuple[str, str], ...] = (
    (
        r"operating cash flow|cash (?:flow )?from operati|operating activities",
        "operating_cash_flow",
    ),
    (r"capital expenditure|\bcapex\b", "capex"),
    (r"dividend", "dividends"),
    (r"research and development|\br&d\b", "rnd"),
    (r"gross profit", "gross_profit"),
    (r"operating income|operating profit|income from operations", "operating_income"),
    (r"net income|net earnings|net profit|\bprofit\b|\bearnings\b|bottom line", "net_income"),
    (r"current assets", "current_assets"),
    (r"current liabilities", "current_liabilities"),
    (r"total assets|\bassets\b", "total_assets"),
    (r"\bcash\b", "cash"),
    (r"inventor", "inventory"),
    (r"revenue|net sales|\bsales\b|top line", "revenue"),
)
MIN_SPAN = 1  # a range is at least two fiscal years
_ONE_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
MAX_YEARS = 25


@dataclass(frozen=True)
class SeriesQuery:
    ticker: str
    company: str
    metric_key: str
    start: int
    end: int

    @property
    def metric(self) -> Metric:
        return METRICS[self.metric_key]


def parse_range(question: str) -> tuple[int, int] | None:
    m = _RANGE.search(question)
    if not m:
        return None
    start, end = sorted((int(m.group(1)), int(m.group(2))))
    if end - start + 1 <= MIN_SPAN or end - start + 1 > MAX_YEARS:
        return None
    return start, end


def detect_metric(question: str) -> str | None:
    if _NOT_A_SERIES.search(question):
        return None
    lowered = question.lower()
    for pattern, key in _METRIC_WORDS:
        if re.search(pattern, lowered):
            return key
    return None


def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def annual_values(facts: dict[str, Any], metric: Metric, start: int, end: int) -> list[SeriesPoint]:
    """One point per fiscal year: the value as first reported in a 10-K."""
    us_gaap: dict[str, Any] = facts.get("facts", {}).get("us-gaap", {})
    cik = int(facts.get("cik", 0))
    points = []
    for year in range(start, end + 1):
        best: dict[str, Any] | None = None
        # Companies change tags over the years (Revenues -> RevenueFromContract...):
        # the first tag with a value for this year wins.
        for tag in metric.tags:
            for r in us_gaap.get(tag, {}).get("units", {}).get("USD", []):
                if r.get("form") != "10-K" or int(str(r.get("end", "0"))[:4]) != year:
                    continue
                if metric.kind == "duration" and (
                    not r.get("start") or not 350 <= _days(r["start"], r["end"]) <= 380
                ):
                    continue
                if best is None or str(r.get("filed", "")) < str(best.get("filed", "")):
                    best = r
            if best is not None:
                break
        if best is None:
            points.append(SeriesPoint(fiscal_year=year, value_usd=None))
            continue
        accession = str(best.get("accn", ""))
        points.append(
            SeriesPoint(
                fiscal_year=year,
                value_usd=float(best["val"]),
                period_end=str(best.get("end")),
                filed=str(best.get("filed")),
                filing_url=FILING_FOLDER.format(cik=cik, accession=accession.replace("-", ""))
                if accession and cik
                else None,
            )
        )
    return points


def money(value: float) -> str:
    return f"${value / 1e6:,.0f} million"


def series_text(info: SeriesInfo) -> str:
    """Plain-text answer (MCP clients, logs); the chat page shows a table."""
    span = str(info.start) if info.start == info.end else f"{info.start}\u2013{info.end}"
    lines = [
        f"{info.metric.capitalize()} of {info.company}, fiscal {span}, "
        "as first reported in each year's 10-K (SEC XBRL data):"
    ]
    for p in info.points:
        value = money(p.value_usd) if p.value_usd is not None else "not reported in a 10-K"
        lines.append(f"FY{p.fiscal_year}: {value}")
    return "\n".join(lines)


class Edgar(Protocol):
    def lookup(self, ticker: str) -> tuple[int, str]: ...
    def company_facts(self, cik: int) -> dict[str, Any]: ...


@dataclass
class SeriesLookup:
    """Detects range questions and answers them from SEC company facts."""

    edgar: Callable[[], Edgar]
    companies: Callable[[], dict[str, str]]  # ticker -> name of companies in the library
    # ticker -> fiscal years of the 10-Ks held. A one-year question about a year no
    # held report covers is answered from XBRL too, instead of "not in the report".
    years: Callable[[], dict[str, set[int]]] | None = None
    cache_s: float = 24 * 3600
    cache_size: int = 64
    _client: Edgar | None = field(default=None, init=False, repr=False)
    _cache: OrderedDict[int, tuple[float, dict[str, Any]]] = field(
        default_factory=OrderedDict, init=False, repr=False
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def match(self, question: str) -> SeriesQuery | None:
        """Cheap, no network: one standard item, exactly one company the app knows,
        and either a range of two or more years, or one year that no 10-K held
        for that company covers (a 10-K reports its own year and the year before)."""
        years = parse_range(question) or self._missing_year(question)
        key = detect_metric(question) if years else None
        if years is None or key is None:
            return None
        known = self.companies()
        tickers = detect_tickers(question, known)
        if len(tickers) != 1:
            return None
        if years[0] == years[1] and self._covered(tickers[0], years[0]):
            return None
        return SeriesQuery(tickers[0], known[tickers[0]], key, *years)

    def _missing_year(self, question: str) -> tuple[int, int] | None:
        found = {int(y) for y in _ONE_YEAR.findall(question)}
        if self.years is None or len(found) != 1:
            return None
        year = found.pop()
        return year, year

    def _covered(self, ticker: str, year: int) -> bool:
        held = self.years().get(ticker, set()) if self.years else set()
        return any(y - 1 <= year <= y for y in held)

    def facts(self, ticker: str) -> tuple[int, dict[str, Any]]:
        """The company's CIK and SEC company facts, cached for a day."""
        with self._lock:
            if self._client is None:
                self._client = self.edgar()
            cik, _ = self._client.lookup(ticker)
            hit = self._cache.get(cik)
            if hit is None or time.monotonic() - hit[0] > self.cache_s:
                hit = (time.monotonic(), self._client.company_facts(cik))
                self._cache[cik] = hit
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
            self._cache.move_to_end(cik)
            return cik, hit[1]

    def company(self, question: str) -> tuple[str, str] | None:
        """(ticker, name) when the question names exactly one company the app knows."""
        known = self.companies()
        tickers = detect_tickers(question, known)
        return (tickers[0], known[tickers[0]]) if len(tickers) == 1 else None

    def fetch(self, query: SeriesQuery) -> SeriesInfo:
        cik, facts = self.facts(query.ticker)
        return SeriesInfo(
            ticker=query.ticker,
            company=query.company,
            metric=query.metric.label,
            start=query.start,
            end=query.end,
            points=annual_values(facts, query.metric, query.start, query.end),
            source_url=FACTS_SOURCE.format(cik=cik),
        )
