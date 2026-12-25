"""Which reported item a question asks for: ("capex", 2023) for "how much did Amcor
spend on property and equipment in 2023".

The cross-check (finsight.sec.xbrl_check) compares an answer with this item, so a wrong
reading would hold back a right answer. The reading is therefore strict: the company, the
year and words that carry no meaning here ("what was", "how much did") are removed, and
what is left must be the item's name and nothing else. "Apple's iPhone revenue in 2023"
leaves "iphone revenue", which is not a company total, so it is not recognized.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from finsight.rag.retriever import without_names
from finsight.sec.facts import COMPUTED, METRICS

_FILLER_TEXT = """
    a an the of in on at as by for to from and is are was were be been do does did has have had
    what what's whats can could you please tell give show me hey hi
    hello thanks thank i we want need know its it their they whole overall
    company fiscal fy year years year-end end ended total annual full latest reported report
    amount level figure value usd dollar dollars million millions billion billions thousand
    thousands percents all over
"""
_WITHOUT_MEANING = frozenset(_FILLER_TEXT.split())
_SALES = r"(?:net )?(?:revenues?|sales)"
_OPERATING = r"operating (?:income|profit|earnings|loss)"
_NET = r"net (?:income|profit|earnings|loss)"
_SPEND = r"(?:spend|spent|spending) "
_CHANGE = r"(?:change|grow|growth|shrink|rise|fall|increase|decrease|decline)"

# What may be left of a question -> the item. The whole remainder must match.
_NAMES: tuple[tuple[str, str], ...] = (
    (rf"{_SALES}", "revenue"),
    (r"gross (?:profit|income)", "gross_profit"),
    (rf"{_OPERATING}|(?:income|profit) operations", "operating_income"),
    (
        rf"(?:{_NET}|profits?|earnings|bottom line)(?: after (?:costs|expenses|tax|taxes| )+)?"
        r"|net income attributable (?:common )?shareholders",
        "net_income",
    ),
    (rf"(?:{_SPEND})?(?:r&d|research development)(?: (?:expenses?|costs?|spending))?", "rnd"),
    (
        r"(?:net )?cash (?:flows? )?(?:generated? |provided )?(?:operations|operating activities)"
        r"|(?:generated? )?cash flows? (?:operations|operating activities)"
        r"|operating cash flows?",
        "operating_cash_flow",
    ),
    (
        rf"capex|capital expenditures?|{_SPEND}(?:capex|capital expenditures?)"
        rf"|{_SPEND}property(?: plant)? equipment|purchases? property(?: plant)? equipment",
        "capex",
    ),
    (r"(?:cash )?dividends? paid|(?:pay|paid) (?:cash )?dividends", "dividends"),
    (r"assets(?: worth)?", "total_assets"),
    (r"current assets", "current_assets"),
    (r"current liabilities", "current_liabilities"),
    (r"cash(?: cash equivalents)?", "cash"),
    (r"(?:net )?inventor(?:y|ies)", "inventory"),
    (r"net (?:pp&e|ppe|ppne|property(?: plant)? equipment)", "ppe"),
    (r"cogs|costs? (?:goods sold|sales|revenue)", "cogs"),
    (r"accounts payable", "accounts_payable"),
    (r"(?:net )?accounts receivable", "accounts_receivable"),
    (r"operating (?:(?:income|profit) )?margin", "operating_margin"),
    (rf"percent(?:age)? {_SALES} (?:keep|kept) {_OPERATING}", "operating_margin"),
    (r"net (?:profit |income )?margin", "net_margin"),
    (rf"percent(?:age)? {_SALES} (?:keep|kept) {_NET}", "net_margin"),
    (r"gross (?:profit )?margin", "gross_margin"),
    (
        rf"(?:yoy )?(?:{_SALES} growth(?: rate)?|growth(?: rate)? {_SALES})(?: yoy)?",
        "revenue_growth",
    ),
    (rf"percent(?:age)? {_SALES} {_CHANGE}(?: or {_CHANGE})?", "revenue_growth"),
    (rf"percent(?:age)? change {_SALES}", "revenue_growth"),
    (r"free cash flows?|fcf", "free_cash_flow"),
    (r"current ratio", "current_ratio"),
    (r"effective tax rate", "effective_tax_rate"),
)
_YEAR = re.compile(r"\b(?:FY\s?)?((?:19|20)\d{2})\b|\bFY\s?(\d{2})\b", re.IGNORECASE)
_WORD = re.compile(r"[a-z0-9]+(?:[&'-][a-z0-9]+)*")
# "(in USD millions)" and "(formerly known as Square)" say nothing about the item.
_ASIDE = re.compile(
    r"\((?:in (?:units of )?(?:usd|us\$|\$|dollars|thousand|million|billion|percent|%)|formerly\b)"
    r"[^)]*\)",
    re.IGNORECASE,
)
# "tell us" is not the United States, and the points of "U.S." do not end a sentence.
_TELL_US = re.compile(r"\b(?:tell|give|show) us\b", re.IGNORECASE)
_UNITED_STATES = re.compile(r"\bU\.S\.(?:A\.)?", re.IGNORECASE)
# "How much did it make in sales" asks for an amount; "how did it make its sales" does not.
_HOW_MUCH = re.compile(r"\bhow (?:much|many)\b", re.IGNORECASE)
_MAKE = re.compile(r"\b(?:make|made)\b", re.IGNORECASE)
_IN_UNITS_OF = re.compile(r"\bin units? of\b", re.IGNORECASE)  # "in units of percents"
_YEAR_OVER_YEAR = re.compile(r"\byear[- ](?:over|on)[- ]year\b|\by/y\b", re.IGNORECASE)
# "Using the balance sheet, how much ...": each sentence or lead-in is read by itself.
_PART = re.compile(r"(?<=[.?!:])\s+|,\s+(?=what\b|how\b)", re.IGNORECASE)
# Words a sentence around the question may use ("Answer in USD millions."). Any other word,
# as in "In Europe, what was revenue?", can change what is asked.
_FRAMING_TEXT = """
    answer question questions following respond response state round rounded calculate compute
    using use based basing base your judgments judgment primarily provided provide only within
    information details shown stated clearly plainly displayed outlined line items item relying
    drawing conclusions according when referencing assume assuming that public equities analyst
    investment banking perspective standpoint metric off who access has
    given one two decimal place places solution
    income statement statements balance sheet cash flow flows operations financial position
    p&l profit loss best abilities approach asked utilizing utilize percents here's here percent
"""
_FRAMING = frozenset(_FRAMING_TEXT.split())
# A question with its own definition may mean something else than the usual item.
_OWN_DEFINITION = re.compile(r"\bdefin|\bexclud|\badjusted\b|\bsegment", re.IGNORECASE)


@dataclass(frozen=True)
class Asked:
    key: str  # an entry of METRICS or COMPUTED
    year: int | None  # None: the question names no year

    @property
    def label(self) -> str:
        return METRICS[self.key].label if self.key in METRICS else COMPUTED[self.key].label

    @property
    def fmt(self) -> str:
        """usd, pct, ratio or usd_m, as COMPUTED writes it."""
        return "usd" if self.key in METRICS else COMPUTED[self.key].fmt


def years_in(text: str) -> set[int]:
    return {int(full) if full else 2000 + int(short) for full, short in _YEAR.findall(text)}


def one_year(years: set[int], key: str) -> int | None:
    """The year meant: the only one, or for growth the later of two consecutive years."""
    if len(years) == 1 or (key == "revenue_growth" and len(years) == 2 and _consecutive(years)):
        return max(years)
    return None


# "Total revenue, FY2021: $9,680 million": the years a line of an answer is about.
_ANSWER_LINE = re.compile(r"^([^\n:=]*):\s*[-($]*\d", re.MULTILINE)


# "the year before 2022" asks for a year it does not name.
_OTHER_YEAR = re.compile(r"\b(?:before|after|prior|previous|following|next)\b", re.IGNORECASE)


def other_years(question: str, answer: str) -> tuple[list[int], list[int]] | None:
    """(years asked for but not given, years given instead), when the answer has figures of
    another year in place of one that was asked for. A further year next to all those
    asked, as in a comparison, is fine."""
    asked = years_in(question)
    given = {y for label in _ANSWER_LINE.findall(answer) for y in years_in(label)}
    if not given or asked <= given or given <= asked or _OTHER_YEAR.search(question):
        return None
    return sorted(asked - given), sorted(given - asked)


def _consecutive(years: set[int]) -> bool:
    return max(years) - min(years) == 1


def _left(text: str) -> list[str]:
    text = _YEAR_OVER_YEAR.sub("yoy", _IN_UNITS_OF.sub("in ", text))
    if _HOW_MUCH.search(text):
        text = _MAKE.sub(" ", _HOW_MUCH.sub(" ", text))
    words = _WORD.findall(_YEAR.sub(" ", text).replace("%", " percent ").lower())
    return [w for w in words if w not in _WITHOUT_MEANING]


def _item(words: list[str]) -> str | None:
    left = " ".join(words)
    return next((key for names, key in _NAMES if re.fullmatch(names, left)), None)


def asked_item(question: str, ticker: str, companies: Mapping[str, str]) -> Asked | None:
    """The one reported item the question asks for, or None when it is not certain."""
    if _OWN_DEFINITION.search(question):
        return None
    text = _TELL_US.sub(" ", _UNITED_STATES.sub("US ", _ASIDE.sub(" ", question)))
    parts = [_left(p) for p in _PART.split(without_names(text, [ticker], dict(companies)))]
    items = [_item(words) for words in parts]
    found = {key for key in items if key}
    around = {w for words, key in zip(parts, items, strict=True) if not key for w in words}
    if len(found) != 1 or not around <= _FRAMING:
        return None
    key = found.pop()
    years = years_in(question)
    year = one_year(years, key)
    return None if years and year is None else Asked(key, year)
