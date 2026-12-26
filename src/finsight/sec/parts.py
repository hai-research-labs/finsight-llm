"""Figures of a part of a company: iPhone revenue, sales in Japan, assets of a segment.

The SEC's company facts hold only totals of the whole company. The report itself tags the
figures of its segments, products and regions too (finsight.sec.inline). `part_figures`
collects them under the names the company uses, and `read` finds the ones a question asks
for, without the model. `PartsLookup` reads a report when it is first asked about and keeps
its figures, so this works for each company and year whose report is tagged.

A question is read strictly, as in finsight.sec.asked: every word must belong to the item
("operating income"), to the part ("Steel Mills") or to neither meaningfully ("segment").
"iPhone cost of sales" leaves "cost", so it is not recognized and the report is searched.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from finsight.rag.retriever import mention, short_name
from finsight.schemas import SeriesInfo, SeriesPoint
from finsight.sec import totals
from finsight.sec.asked import WITHOUT_MEANING, words_left
from finsight.sec.edgar import EdgarError, FilingRef
from finsight.sec.fiscal import fiscal_year_of
from finsight.sec.inline import TaggedFact, labels, read_facts
from finsight.sec.ratios import filing_url
from finsight.sec.years import in_full, years_in

log = logging.getLogger(__name__)

Kind = Literal["segment", "product", "region"]
AXES: dict[str, Kind] = {
    "us-gaap:StatementBusinessSegmentsAxis": "segment",
    "srt:ProductOrServiceAxis": "product",
    "srt:StatementGeographicalAxis": "region",
}
_CONSOLIDATION = re.compile(r":ConsolidationItemsAxis$")

_PRETAX = "IncomeLossFromContinuingOperationsBeforeIncomeTaxes"
# Item -> its words in an answer and the tags that hold it.
ITEMS: dict[str, tuple[str, frozenset[str]]] = {
    "revenue": ("revenue", frozenset(tag for group in totals.REVENUE for tag in group)),
    "operating_income": ("operating income", frozenset({"OperatingIncomeLoss"})),
    "pretax_income": (
        "income before income taxes",
        frozenset(
            {
                f"{_PRETAX}ExtraordinaryItemsNoncontrollingInterest",
                f"{_PRETAX}MinorityInterestAndIncomeLossFromEquityMethodInvestments",
            }
        ),
    ),
    "depreciation": (
        "depreciation and amortization",
        frozenset(tag for group in totals.DEPRECIATION for tag in group),
    ),
    "capex": ("capital expenditure", frozenset({"SegmentExpenditureAdditionToLongLivedAssets"})),
    "total_assets": ("total assets", frozenset({"Assets"})),
    "goodwill": ("goodwill", frozenset({"Goodwill"})),
}
BALANCES = frozenset({"total_assets", "goodwill"})
_ITEM_OF = {tag: item for item, (_, tags) in ITEMS.items() for tag in tags}


@dataclass(frozen=True)
class PartFigure:
    item: str  # an entry of ITEMS
    part: str  # "Steel Mills", as a sentence gives the company's name for it
    label: str  # the name as filed: "STEEL MILLS"
    kind: Kind
    year: int
    period_end: str
    value: float  # USD
    # The company's measure of the segment before eliminations and corporate items. A report
    # can hold it beside the part of the consolidated total: with and without sales to other
    # segments.
    own_measure: bool
    # The company's words for the item: Walmart gives "Net sales" and "Total revenues" of a
    # segment. Left out of comparisons: one value under two names is one figure.
    named: str = field(default="", compare=False)


def year_names(ends: Iterable[date], fiscal_year: int) -> dict[date, int]:
    """The last days of the full years in a report -> the company's name for each year, where
    the report itself is for `fiscal_year`."""
    days = set(ends)
    after_start = bool(days) and fiscal_year_of(max(days).isoformat()) > fiscal_year
    return {day: fiscal_year_of(day.isoformat(), after_start) for day in days}


def part_figures(
    facts: Sequence[TaggedFact], words: Mapping[str, str], fiscal_year: int
) -> list[PartFigure]:
    """The full-year figures and year-end balances of each part in one report. `words` are
    the company's names for its tags (finsight.sec.inline.labels)."""
    years = year_names((f.end for f in facts if 350 <= f.days <= 380), fiscal_year)
    out: dict[PartFigure, None] = {}
    for fact in facts:
        item = _ITEM_OF.get(fact.tag.split(":")[-1])
        full = fact.start is None or 350 <= fact.days <= 380
        if item is None or fact.unit != "USD" or not full or fact.end not in years:
            continue
        # "Operating segments" says that the figure is a segment's own, before corporate items.
        members = [
            (axis, member)
            for axis, member in fact.members
            if not (_CONSOLIDATION.search(axis) and member.endswith(":OperatingSegmentsMember"))
        ]
        if len(members) != 1 or members[0][0] not in AXES:
            continue
        axis, member = members[0]
        # A company may use its words for the US in a table on pensions: "U.S. Plans".
        label = "United States" if member == "country:US" else words.get(member, "")
        if len(label) < 3:
            continue
        out[
            PartFigure(
                item=item,
                part=_part_name(label, AXES[axis]),
                label=label,
                kind=AXES[axis],
                year=years[fact.end],
                period_end=fact.end.isoformat(),
                value=fact.value,
                own_measure=len(fact.members) > 1,
                named=words.get(fact.tag, ""),
            )
        ] = None
    return list(out)


def _part_name(label: str, kind: Kind) -> str:
    """The part as it stands in a sentence: "TAIWAN" -> "Taiwan", "Agency revenues" -> "Agency"."""
    name = re.sub(r"^the\s+", "", label.strip(), flags=re.IGNORECASE)
    if kind == "product":
        name = re.sub(r"\s+revenues?$", "", name, flags=re.IGNORECASE)
    if name.isupper() and len(name) > 4:
        name = name.title()
    return name


# ---- questions ----------------------------------------------------------------------------

# An item's words, as they stand after the filler words are gone ("total assets" -> "assets").
_ASKED: tuple[tuple[str, str], ...] = (
    (r"operating (?:income|profit|earnings|loss)", "operating_income"),
    (r"(?:pretax|pre-tax) (?:income|profit|earnings|loss)", "pretax_income"),
    (r"(?:income|profit|earnings) before (?:income )?tax(?:es)?", "pretax_income"),
    (r"depreciation(?: amortization)?|d&a", "depreciation"),
    (r"capex|capital (?:expenditures?|spending)", "capex"),
    (r"goodwill", "goodwill"),
    (r"assets", "total_assets"),
    (r"net (?:revenues?|sales)|revenues?|sales", "revenue"),
)
_KIND_WORDS: dict[str, Kind] = {
    "segment": "segment", "segments": "segment", "division": "segment",
    "product": "product", "region": "region", "country": "region",
}  # fmt: skip
# Words around the name of a part that say nothing more about it.
_AROUND_TEXT = """
    business group area geography line category customers earn earned generate generated
    make made come came coming bring brought get got contribute contributed located
"""
_AROUND = frozenset(_AROUND_TEXT.split())
# What a short name may leave out: "KFC" is the "KFC Global Division". Not "Neurotechnology"
# for "MedSurg and Neurotechnology", which is a larger part of the company.
_LEFT_OUT_TEXT = "global group division segment business unit operation net"
_LEFT_OUT = frozenset(_LEFT_OUT_TEXT.split())
# Several ways to write one place.
_PLACES: tuple[tuple[str, str], ...] = (
    (r"\b(?i:u\.\s?s\.(?:\s?a\.)?)|\bUS\b|\bUSA\b", " unitedstates "),
    (r"\b(?i:united states(?: of america)?)\b", " unitedstates "),
    (r"\b(?i:u\.\s?k\.)|\bUK\b|\b(?i:united kingdom)\b", " unitedkingdom "),
    (r"\b(?i:emea)\b|\b(?i:europe,? middle east,?(?: and| &)? africa)\b", " emea "),
    (r"\b(?i:apac)\b|\b(?i:asia[ -]pacific)\b", " asiapacific "),
)
# "the year ended January 31, 2024", "as of December 31, 2025".
_ENDED = re.compile(
    r"\b(?:(?:fiscal |full )?(?:year|12 months|twelve months|period) (?:that )?(?:ended|ending)"
    r"(?: on)?|ended|ending|as of|as at)\s+([a-z]{3})[a-z]*\.?\s+(\d{1,2}),?\s+((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_BUSINESS_UNIT = re.compile(r"\bbusiness units?\b", re.IGNORECASE)  # not "unit sales"
_TOKEN = re.compile(r"[^\W_]+(?:[&'-][^\W_]+)*")


@dataclass(frozen=True)
class Found:
    """What a question about a part of the company asks for."""

    item: str
    year: int
    figures: tuple[PartFigure, ...]  # several when the report gives the part several ways
    parts: tuple[str, ...] = ()  # several parts fit the words: the reader has to choose


def _one_way(text: str) -> str:
    for pattern, place in _PLACES:
        text = re.sub(pattern, place, text)
    return text


def _stem(word: str) -> str:
    word = re.sub(r"'s?$", "", word)
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _name_words(part: str, ticker: str, companies: Mapping[str, str]) -> frozenset[str]:
    """ "Google Cloud" of Alphabet -> {"cloud"}: without the company, as in a question."""
    found = {_stem(w) for w in words_left(_one_way(part), ticker, companies)}
    if not found:  # the name is the company's own, or made of filler words only
        found = {_stem(w) for w in _TOKEN.findall(_one_way(part).lower())}
    return frozenset(found)


@dataclass(frozen=True)
class Reading:
    """A question that can be about a part of a company, before its report is read."""

    ticker: str
    company: str
    year: int | None  # None: the latest report
    # Each item the words can mean, with the words that are left for the name of the part.
    items: tuple[tuple[str, tuple[str, ...]], ...]
    end: str | None = None  # the last day of the year, when the question gives that instead
    # The last word of the company's name, where it may also be the first of the part's name:
    # "health" in "CVS Health Services".
    shared: str | None = None


_READER = 2  # raise it when `part_figures` finds other figures, so that kept files are renewed
_MOST_WORDS = 10  # more words than this do not name a part


def read(question: str, ticker: str, companies: Mapping[str, str]) -> Reading | None:
    """What the question can ask for, or None when it cannot be about a part. No network."""
    question = _BUSINESS_UNIT.sub("business", in_full(question))
    end = None
    if ended := _ENDED.search(question):
        try:
            day = datetime.strptime(f"{ended[1].title()} {ended[2]} {ended[3]}", "%b %d %Y")
        except ValueError:
            return None
        end = day.date().isoformat()
        question = f"{question[: ended.start()]} {question[ended.end() :]}"
    years = years_in(question)
    if len(years) > 1 or (years and end):
        return None
    left = " ".join(words_left(_one_way(question), ticker, companies))
    items = []
    for pattern, item in _ASKED:
        for m in re.finditer(rf"\b(?:{pattern})\b", left):
            rest = tuple(_TOKEN.findall(f"{left[: m.start()]} {left[m.end() :]}"))
            # "Verizon Business revenue" can be about a part of that name.
            nameless = set(rest) <= _AROUND and "business" not in rest
            if 0 < len(rest) <= _MOST_WORDS and not nameless:
                items.append((item, rest))
    if not items:
        return None
    shared = _shared_word(question, ticker, companies[ticker])
    return Reading(ticker, companies[ticker], max(years, default=None), tuple(items), end, shared)


def _shared_word(question: str, ticker: str, company: str) -> str | None:
    """The last word of the company's name when the next word follows it directly. Not in
    "CVS Health's services" or "CVS Health Corp Services", where the name ends."""
    m = mention(ticker, company).search(question)
    if m is None or not re.match(r"\s+[^\W\d]", question[m.end() :]):
        return None
    said, name = m[0].lower().split(), short_name(company).split()
    return _stem(said[-1]) if len(said) > 1 and said[-1] == name[-1] else None


def find(
    reading: Reading, figures: Sequence[PartFigure], year: int, companies: Mapping[str, str]
) -> Found | None:
    """The figures of the year that the question asks for, or None when it is not certain."""
    names: dict[str, frozenset[str]] = {}
    for item, rest in reading.items:
        here = [f for f in figures if f.item == item and f.year == year]
        for f in here:
            if f.part not in names:
                names[f.part] = _name_words(f.part, reading.ticker, companies)
        found = _match(rest, here, names, reading.shared)
        if found:
            return Found(item, year, *found)
    return None


def _match(
    rest: Sequence[str],
    figures: Sequence[PartFigure],
    names: Mapping[str, frozenset[str]],
    shared: str | None = None,
) -> tuple[tuple[PartFigure, ...], tuple[str, ...]] | None:
    kinds = {_KIND_WORDS[w] for w in rest if w in _KIND_WORDS}
    said = {_stem(w) for w in rest if w not in _AROUND and w not in WITHOUT_MEANING}
    asked = {_stem(w) for w in rest if w not in _AROUND and w not in _KIND_WORDS}
    if not said:  # filler words only: a part can still be called "Business Group"
        said = asked = {_stem(w) for w in rest}
    fitting = [f for f in figures if names[f.part] in (said, asked)]
    if not fitting and asked:
        fitting = [
            f for f in figures if asked < names[f.part] and names[f.part] - asked <= _LEFT_OUT
        ]
    if shared:  # "CVS Health Services": the part "Services", or "Health Services"
        fitting += [f for f in figures if names[f.part] == asked | {shared} and shared not in asked]
    if kinds:  # "Health Services segment" is not the product line "Services"
        fitting = [f for f in fitting if f.kind in kinds]
    if len({names[f.part] for f in fitting}) != 1:
        wider = fitting or [f for f in figures if asked and asked < names[f.part]]
        parts = tuple(dict.fromkeys(f.part for f in wider))
        return ((), parts) if parts else None
    return _different(fitting), ()


def _different(figures: Sequence[PartFigure]) -> tuple[PartFigure, ...]:
    """One figure for each value."""
    first = {f.value: f for f in reversed(figures)}
    kept = [first[value] for value in without_rounded(first)]
    return tuple(sorted(kept, key=lambda f: f.own_measure))


def without_rounded(values: Iterable[float]) -> list[float]:
    """The values without rounded repetitions: "$2.1 billion" in the text is the $2,073
    million of the table. The most exact one stays."""
    kept: list[float] = []
    for value in sorted(set(values), key=lambda v: -len(f"{abs(v):.0f}".rstrip("0"))):
        digits = f"{abs(value):.0f}"
        exact = digits.rstrip("0")
        step = 10.0 ** (len(digits) - len(exact)) if len(exact) >= 2 else 0.0
        if all(abs(value - other) > step / 2 for other in kept):
            kept.append(value)
    return sorted(kept, reverse=True)


# ---- reports ------------------------------------------------------------------------------


class Edgar(Protocol):
    def find_10k(self, ticker: str, fiscal_year: int | None = None) -> FilingRef: ...
    def fetch_html(self, ref: FilingRef) -> str: ...
    def fetch_labels(self, ref: FilingRef) -> dict[str, Any]: ...


@dataclass
class PartsLookup:
    """Answers questions about a part of a company from the tags of its reports."""

    edgar: Callable[[], Edgar]
    directory: Path | None = None  # keeps the figures of the reports read; None: memory only
    refs_kept_s: float = 24 * 3600  # a new 10-K is found within a day
    _client: Edgar | None = field(default=None, init=False, repr=False)
    _refs: dict[tuple[str, int | None], tuple[float, FilingRef | None]] = field(
        default_factory=dict, init=False, repr=False
    )
    _figures: dict[str, list[PartFigure]] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def find(
        self, reading: Reading, companies: Mapping[str, str]
    ) -> tuple[Found, FilingRef] | None:
        """The figures asked for and the report they stand in: the one of that year, or the
        next one, where a part can have a new name. Raises when the SEC cannot be reached."""
        year = reading.year
        reports: Sequence[int | None] = (None,) if year is None else (year, year + 1)
        if reading.end:  # companies name a year ending in January in two ways
            last = fiscal_year_of(reading.end)
            reports = (last, last - 1, last + 1)
        for of_year in reports:
            ref, figures = self._report(reading.ticker, of_year)
            if ref is not None:
                if reading.end:
                    ending = {f.year for f in figures if f.period_end == reading.end}
                    if not ending:
                        continue
                    year = max(ending)
                found = find(reading, figures, year or ref.fiscal_year, companies)
                if found:
                    return found, ref
        return None

    def _report(
        self, ticker: str, year: int | None
    ) -> tuple[FilingRef | None, Sequence[PartFigure]]:
        """A report and its figures. One report is downloaded and read at a time, which
        bounds the memory; a question about a report read before does not wait for that."""
        hit = self._refs.get((ticker, year))
        if hit and time.monotonic() - hit[0] <= self.refs_kept_s:
            ref = hit[1]
            if ref is None or ref.accession in self._figures:
                return ref, self._figures[ref.accession] if ref else []
        with self._lock:
            ref = self._ref(ticker, year)
            return ref, self._read(ref) if ref else []

    def _ref(self, ticker: str, year: int | None) -> FilingRef | None:
        hit = self._refs.get((ticker, year))
        if hit is None or time.monotonic() - hit[0] > self.refs_kept_s:
            if self._client is None:
                self._client = self.edgar()
            try:
                ref = self._client.find_10k(ticker, year)
            except EdgarError as e:
                if not str(e).startswith("No 10-K"):
                    raise
                ref = None
            hit = (time.monotonic(), ref)
            self._refs[ticker, year] = hit
        return hit[1]

    def _read(self, ref: FilingRef) -> list[PartFigure]:
        if ref.accession in self._figures:
            return self._figures[ref.accession]
        file = self.directory / f"{ref.accession}.json" if self.directory else None
        kept = json.loads(file.read_text("utf-8")) if file and file.exists() else {}
        if kept.get("reader") == _READER:
            figures = [PartFigure(**row) for row in kept["figures"]]
        else:
            assert self._client is not None
            start = time.perf_counter()
            facts = read_facts(self._client.fetch_html(ref))
            words = labels(self._client.fetch_labels(ref)) if facts else {}
            figures = part_figures(facts, words, ref.fiscal_year)
            log.info(
                "read %d figures on parts of %s FY%d in %.1f s",
                len(figures),
                ref.ticker,
                ref.fiscal_year,
                time.perf_counter() - start,
            )
            if file is not None:
                file.parent.mkdir(parents=True, exist_ok=True)
                new = file.with_suffix(".new")
                rows = {"reader": _READER, "figures": [asdict(f) for f in figures]}
                new.write_text(json.dumps(rows), "utf-8")
                new.replace(file)
        self._figures[ref.accession] = figures
        return figures


_KIND_NAMES: dict[Kind, str] = {
    "segment": "as a segment",
    "product": "as a product or service",
    "region": "as a region",
}


def parts_info(found: Found, company: str, ref: FilingRef) -> SeriesInfo:
    """The figures as the page and the text answer show them. Where the report gives the part
    in several ways, each row says which one it is."""
    several = len(found.figures) > 1
    kinds = {f.kind for f in found.figures}
    url = filing_url(ref.cik, ref.accession)
    item = ITEMS[found.item][0]
    ways = Counter((f.kind, f.own_measure) for f in found.figures)

    def note(f: PartFigure) -> str:
        way = "before eliminations" if f.own_measure else f"its part of the company's total {item}"
        if ways[f.kind, f.own_measure] > 1 and f.named:
            way = f'"{f.named}" in the report, {way}'
        return f"{_KIND_NAMES[f.kind]}, {way}" if len(kinds) > 1 else way

    return SeriesInfo(
        ticker=ref.ticker,
        company=company,
        metric=f"{found.figures[0].part} {item}",
        points=[
            SeriesPoint(
                fiscal_year=f.year,
                value_usd=f.value,
                period_end=f.period_end,
                filed=ref.filed or None,
                filing_url=url,
                note=note(f) if several else None,
            )
            for f in found.figures
        ],
        source_url=ref.url,
    )
