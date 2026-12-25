"""Multi-year questions ("Walmart's total revenue from 2018 to 2026", "in 2018 and 2022") answered
from the SEC's XBRL data instead of the language model.

A question about several years asks for one figure per year, and for no other
year. Answered from report text, that needs one model answer per year (about
20 s each on the server) and every report loaded, and the model is tempted to
add the years up, or to give the years its page happens to show. Companies also
file each figure in machine-readable form (XBRL), and the SEC publishes all of a
company's figures in one JSON document ("company facts"). For standard items
(revenue, net income, total assets, ...) that gives all the years in one request,
each value tied to the 10-K it was filed in, which the answer links to.

For each fiscal year the value from the earliest 10-K that reports it is used:
the figure as originally published in that year's report, not a later
restatement. Fiscal years are labelled as in the rest of the app (finsight.sec.fiscal).
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from finsight.rag.retriever import detect_tickers
from finsight.schemas import SeriesInfo, SeriesPoint
from finsight.sec import totals
from finsight.sec.facts import METRICS, Metric

log = logging.getLogger(__name__)

FACTS_SOURCE = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
FILING_FOLDER = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/"

_YEAR = r"(?:fiscal\s+(?:year\s+)?|FY\s*)?(?<!\d)((?:19|20)\d{2})(?!\d)"
_RANGE = re.compile(
    rf"\bbetween\s+{_YEAR}\s+and\s+{_YEAR}"
    rf"|\b{_YEAR}\s*(?:to|through|until|till|-|\u2013)\s*{_YEAR}",
    re.IGNORECASE,
)
# "2018, 2020 and 2022": years with at most one short word between them, however it is
# typed ("2001 ans 2022").
_LIST = re.compile(rf"\b{_YEAR}(?:[\s,&/]+(?:[a-z]{{1,6}}\s+)?{_YEAR})+", re.IGNORECASE)
_FIRST_YEAR = 2009  # about when companies began to file their figures as data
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
_ONE_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
MAX_YEARS = 25


@dataclass(frozen=True)
class SeriesQuery:
    ticker: str
    company: str
    metric_key: str
    years: tuple[int, ...]  # in order

    @property
    def metric(self) -> Metric:
        return METRICS[self.metric_key]


def parse_years(question: str) -> tuple[int, ...] | None:
    """The years of a range ("2018 to 2020": three) or a list ("2018 and 2020": two)."""
    if m := _RANGE.search(question):
        start, end = sorted(int(y) for y in m.groups() if y)
        years = tuple(range(start, end + 1))
    elif m := _LIST.search(question):
        years = tuple(sorted({int(y) for y in _ONE_YEAR.findall(m.group(0))}))
    else:
        return None
    return years if 2 <= len(years) <= MAX_YEARS else None


def detect_metric(question: str) -> str | None:
    if _NOT_A_SERIES.search(question):
        return None
    lowered = question.lower()
    for pattern, key in _METRIC_WORDS:
        if re.search(pattern, lowered):
            return key
    return None


def annual_values(facts: dict[str, Any], metric: Metric, years: Iterable[int]) -> list[SeriesPoint]:
    """One point for each of `years`: the value as first reported in a 10-K."""
    cik = int(facts.get("cik", 0))
    first: dict[int, totals.Reported] = {}
    for r in totals.annual(facts, metric.tags, metric.kind):
        if r.year not in first or r.filed < first[r.year].filed:
            first[r.year] = r
    points = []
    for year in years:
        best = first.get(year)
        if best is None:
            points.append(SeriesPoint(fiscal_year=year, value_usd=None))
            continue
        folder = best.accession.replace("-", "")
        points.append(
            SeriesPoint(
                fiscal_year=year,
                value_usd=best.value,
                period_end=best.period_end,
                filed=best.filed,
                filing_url=FILING_FOLDER.format(cik=cik, accession=folder)
                if folder and cik
                else None,
            )
        )
    return points


def money(value: float) -> str:
    return f"${value / 1e6:,.0f} million"


def _years_text(points: Sequence[SeriesPoint]) -> str:
    """ "2018\u20132022" without a gap, else "2018, 2020 and 2022"."""
    years = [p.fiscal_year for p in points]
    if len(years) > 1 and years[-1] - years[0] == len(years) - 1:
        return f"{years[0]}\u2013{years[-1]}"
    return " and ".join(filter(None, [", ".join(map(str, years[:-1])), str(years[-1])]))


def _why_missing(year: int) -> str:
    if year < _FIRST_YEAR:
        return f"not available: the SEC's figure data starts around {_FIRST_YEAR}"
    return "not reported in a 10-K"


def series_text(info: SeriesInfo) -> str:
    """Plain-text answer (MCP clients, logs); the chat page shows a table."""
    lines = [
        f"{info.metric.capitalize()} of {info.company}, fiscal {_years_text(info.points)}, "
        "as first reported in each year's 10-K (SEC XBRL data):"
    ]
    for p in info.points:
        value = money(p.value_usd) if p.value_usd is not None else _why_missing(p.fiscal_year)
        lines.append(f"FY{p.fiscal_year}: {value}")
    return "\n".join(lines)


class Edgar(Protocol):
    def lookup(self, ticker: str) -> tuple[int, str]: ...
    def company_facts(self, cik: int) -> dict[str, Any]: ...


@dataclass
class SeriesLookup:
    """Detects questions about several years and answers them from SEC company facts."""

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
        and either a range or list of years, or one year that no 10-K held
        for that company covers (a 10-K reports its own year and the year before)."""
        years = parse_years(question) or self._missing_year(question)
        key = detect_metric(question) if years else None
        if years is None or key is None:
            return None
        known = self.companies()
        tickers = detect_tickers(question, known)
        if len(tickers) != 1:
            return None
        if len(years) == 1 and self._covered(tickers[0], years[0]):
            return None
        return SeriesQuery(tickers[0], known[tickers[0]], key, years)

    def _missing_year(self, question: str) -> tuple[int, ...] | None:
        found = {int(y) for y in _ONE_YEAR.findall(question)}
        if self.years is None or len(found) != 1:
            return None
        return (found.pop(),)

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

    def company(self, question: str, ticker: str | None = None) -> tuple[str, str] | None:
        """(ticker, name) when the request picks a company the app knows (`ticker`), or the
        question names exactly one."""
        known = self.companies()
        if ticker is not None:
            return (ticker, known[ticker]) if ticker in known else None
        tickers = detect_tickers(question, known)
        return (tickers[0], known[tickers[0]]) if len(tickers) == 1 else None

    def fetch(self, query: SeriesQuery) -> SeriesInfo:
        cik, facts = self.facts(query.ticker)
        return SeriesInfo(
            ticker=query.ticker,
            company=query.company,
            metric=query.metric.label,
            points=annual_values(facts, query.metric, query.years),
            source_url=FACTS_SOURCE.format(cik=cik),
        )
