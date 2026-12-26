"""Questions about figures that the SEC's company data does not hold (A1).

The held-out questions (finsight.evals.heldout) ask for items of the whole company, which
the app looks up in SEC data. This set asks for what lies beyond them, of three kinds:

- `part`: an item of one segment, product or region. The right answer comes from the tags
  inside the report (finsight.sec.inline), so no model and nobody by hand decides it.
- `ambiguous`: the report gives two different figures for the words of the question, as when
  a segment's sales are given with and without sales to other segments. The app must name
  both or ask; picking one without saying so is wrong.
- `discussion`: a figure from a table of the management discussion that no tag holds. The
  answer is read from the table by its row and its year column. Only plain tables are used:
  one row of years, one figure for each year.

scripts/build_breakdown.py builds the development set and the sealed final test with it.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import asdict, dataclass, replace
from datetime import date
from itertools import pairwise
from typing import Any, Literal

from bs4 import BeautifulSoup, Tag

from finsight.rag.retriever import short_name
from finsight.sec import totals
from finsight.sec.fiscal import fiscal_year_of
from finsight.sec.inline import TaggedFact

Kind = Literal["part", "ambiguous", "discussion"]
Unit = Literal["USD", "percent", "as printed"]


@dataclass(frozen=True)
class Question:
    id: str
    ticker: str
    company: str
    kind: Kind
    year: int
    item: str  # "revenue", or the row's words for a figure of the discussion
    part: str  # "Steel Mills"; empty for a figure of the discussion
    question: str
    answers: tuple[float, ...]  # one figure, or every figure that fits an ambiguous question
    unit: Unit

    def row(self) -> dict[str, Any]:
        return asdict(self)


# ---- figures of a part of the company -------------------------------------------------

SEGMENT = "us-gaap:StatementBusinessSegmentsAxis"
PRODUCT = "srt:ProductOrServiceAxis"
REGION = "srt:StatementGeographicalAxis"
_CONSOLIDATION = re.compile(r":ConsolidationItemsAxis$")
_WHERE = {SEGMENT: "in its {part} segment", PRODUCT: "from {part}", REGION: "in {part}"}

# How the questions are put. The final test uses other words than the development set, so
# that rules and prompts fitted to one wording show it. {item} is "revenue", {where} is
# "in its Steel Mills segment", {when} is "in fiscal 2025".
Wording = Literal["development", "final"]
_PART: dict[Wording, tuple[str, ...]] = {
    "development": ("What was {company_s} {item} {where} {when}?",),
    "final": (
        "How much {item} did {company} report {where} {when}?",
        "{company}: {item} {where} {when}",
        "I need {company_s} {item} {where} {when}.",
    ),
}
_AMBIGUOUS: dict[Wording, tuple[str, ...]] = {
    "development": ("What was the {item} of {company_s} {part} {when}?",),
    "final": ("{company} {part} {item} {when}", "How high was {part} {item} at {company} {when}?"),
}
_DISCUSSION: dict[Wording, tuple[str, ...]] = {
    "development": ('What does {company} report for "{label}"{table} {when}?',),
    "final": (
        "{company} {label}{table} {when}",
        "Please find {label} for {company}{table} {when}.",
    ),
}

_PRETAX = "IncomeLossFromContinuingOperationsBeforeIncomeTaxes"
# Item -> its words in a question and the tags that hold it.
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
# Parts that are sums or remainders and not a name a person would ask for.
_NOT_A_NAME = re.compile(
    r"\b(?:total|others?|corporate|eliminations?|reportable|segments?|unallocated|reconcil\w*|"
    r"excluding|including|outside|cost|pension|plans?|benefits|non-?recurring|non-?\s?u\.?s|foreign|all|transferred|adjustments?|rest|domestic)\b"
    r"|^products?$|^services?$|\W&\s*$",
    re.IGNORECASE,
)
_WORDS = frozenset({"air", "gas", "oil", "and", "the", "new", "old", "one", "all", "bed", "sun"})
_TOO_CLOSE = 0.01  # figures nearer than this count as the same when an answer is scored


def _different(values: Iterable[float]) -> list[float]:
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


def _too_close(values: Sequence[float]) -> bool:
    return any(a - b < _TOO_CLOSE * abs(a) for a, b in pairwise(values))


def _year_names(facts: Sequence[TaggedFact], fiscal_year: int) -> dict[date, int]:
    """The last day of each full year in a report -> the company's name for the year, where
    the report itself is for `fiscal_year`."""
    ends = {f.end for f in facts if 350 <= f.days <= 380}
    after_start = bool(ends) and fiscal_year_of(max(ends).isoformat()) > fiscal_year
    return {end: fiscal_year_of(end.isoformat(), after_start) for end in ends}


def _fiscal_year(fact: TaggedFact, year_ends: Mapping[Any, int]) -> int | None:
    """The fiscal year of a full-year amount or of a balance on its last day."""
    if fact.start is not None and not 350 <= fact.days <= 380:
        return None
    return year_ends.get(fact.end)


def _part_name(label: str, axis: str) -> str:
    """The part as it stands in a sentence: "TAIWAN" -> "Taiwan", "Agency revenues" -> "Agency"."""
    name = re.sub(r"^the\s+", "", label.strip(), flags=re.IGNORECASE)
    if axis == PRODUCT:
        name = re.sub(r"\s+revenues?$", "", name, flags=re.IGNORECASE)
    if name.isupper() and len(name) > 4:
        name = name.title()
    if axis == SEGMENT:
        return name
    return f"the {name}" if re.match(r"(?:united|netherlands|u\.?s\b)", name, re.I) else name


def company_name(title: str) -> str:
    """'VERTEX PHARMACEUTICALS INC / MA' -> 'Vertex Pharmaceuticals'."""
    name = short_name(re.sub(r"\s*/\s*\w+\s*/?$", "", title)).rstrip(" &")
    return " ".join(
        w.upper() if len(w) == 3 and w not in _WORDS else w.capitalize() for w in name.split()
    )


def part_questions(
    ticker: str,
    company: str,
    fiscal_year: int,
    facts: Sequence[TaggedFact],
    words: Mapping[str, str],
    wording: Wording = "development",
) -> list[Question]:
    """One question for each item and part of the two latest years, clear or ambiguous."""
    year_ends = _year_names(facts, fiscal_year)
    item_of = {tag: key for key, (_, tags) in ITEMS.items() for tag in tags}
    found: dict[tuple[str, str, int], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for fact in facts:
        item = item_of.get(fact.tag.split(":")[-1])
        year = _fiscal_year(fact, year_ends)
        if item is None or fact.unit != "USD" or year not in (fiscal_year, fiscal_year - 1):
            continue
        # "Operating segments" says that the figure is a segment's own, before corporate items.
        members = [
            (axis, member)
            for axis, member in fact.members
            if not (_CONSOLIDATION.search(axis) and member.endswith(":OperatingSegmentsMember"))
        ]
        if len(members) != 1 or members[0][0] not in _WHERE:
            continue
        axis, member = members[0]
        # A company may use its words for the US in a table on pensions: "U.S. Plans".
        label = "United States" if member == "country:US" else words.get(member, "")
        if len(label) < 3 or _NOT_A_NAME.search(label):
            continue
        part = _part_name(label, axis)
        found[item, part, year][axis].append(fact.value)

    out = []
    for (item, part, year), by_axis in sorted(found.items()):
        values = _different(v for some in by_axis.values() for v in some)
        axis = next(a for a in _WHERE if a in by_axis)
        clear = len(values) == 1
        if (clear and not values[0]) or _too_close(values):
            continue  # a dash, or two figures that an answer cannot tell apart
        balance = item in {"total_assets", "goodwill"}
        text = _phrase(
            (_PART if clear else _AMBIGUOUS)[wording],
            company=company,
            company_s=possessive(company),
            item=ITEMS[item][0],
            where=_WHERE[axis].format(part=part),
            part=part,
            when=f"{'at the end of' if balance else 'in'} fiscal {year}",
        )
        out.append(
            Question(
                id=f"{ticker}-{year}-{item}-{re.sub(r'[^a-z0-9]+', '-', part.lower()).strip('-')}",
                ticker=ticker,
                company=company,
                kind="part" if clear else "ambiguous",
                year=year,
                item=item,
                part=part,
                question=text,
                answers=tuple(values),
                unit="USD",
            )
        )
    return out


def _phrase(templates: Sequence[str], **words: str) -> str:
    """One of the templates, always the same one for the same words."""
    return random.Random(repr(sorted(words.items()))).choice(templates).format(**words)


def possessive(company: str) -> str:
    return f"{company}'" if company.endswith("s") else f"{company}'s"


# ---- figures of the management discussion -----------------------------------------------

_START = re.compile(
    r"^\W*(?:item\s*7\s*[.:\-\u2014\u2013]?\s*(?!a\b)|management\W{0,2}s\s+discussion\s+and\s+analysis)",
    re.IGNORECASE,
)
_END = re.compile(
    r"^\W*(?:item\s*(?:7a|8)\b|quantitative\s+and\s+qualitative\s+disc|report\s+of\s+independent|"
    r"consolidated\s+(?:statements?\s+of|balance\s+sheets?))",
    re.IGNORECASE,
)
_HEADING_LENGTH = 160
_YEAR_CELL = re.compile(r"^(?:fiscal\s+(?:year\s+)?|fy\s*)?(20\d{2})$", re.IGNORECASE)
_NUMBER = re.compile(r"^\(?-?\$?\s*\(?(\d[\d,]*(?:\.\d+)?)\)?\s*(%?)\)?$")
# Footnote marks after a label: "(1)", "[a]", "*", "ratio 4".
_NOTE = re.compile(r"\s*(?:[(\[](?:\d{1,2}|[a-zA-Z])[)\]]|\*+|(?<=[a-z])\s\d$)(?=[\s(\[]|$)")
# A label that says too little without its table: "Total", "Net", "Other", "Volume".
_NEEDS_TABLE = re.compile(
    r"^(?:sub-?)?total|^others?\b|^net$|^change|^all\b|^balance|^beginning|^ending|\bnon-?gaap\b"
    r"|^gaap|^adjust|^as\s|:$|\bquarter$|\bprior\s+year\b|\bnet cash provided$"
    r"|^percent(?:age)? of (?:total|net sales$|revenues?$)|^add\b|^excluding\b"
    r"|\b(?:beginning|end|ending)\s+(?:of\s+(?:the\s+)?(?:period|year)|balance)\b"
    r"|^(?:new|existing|closed|open)\b",
    re.IGNORECASE,
)


_SHARE = re.compile(
    r"%|percent|\brates?\b|margin|ratio|\bshare of\b|yield|return on", re.IGNORECASE
)


@dataclass(frozen=True)
class DiscussionFigure:
    label: str  # "Outside steel shipments"
    year: int
    value: float  # as printed: 19,848 may be thousands of tons
    percent: bool
    table: str = ""  # what the table is about, if the label needs it: "under capital expenditures"
    balance: bool = False  # on the last day of the year, not over the year


@dataclass(frozen=True)
class _Cell:
    text: str
    start: int  # first and last column it covers, counted in the narrow columns of the page
    end: int

    def below(self, other: _Cell) -> bool:
        return self.start <= other.end and other.start <= self.end


def _cells(row: Tag) -> list[_Cell]:
    """The filled cells; signs that stand in a cell of their own go to their number."""
    out: list[_Cell] = []
    column = 0
    for cell in row.find_all(["td", "th"]):
        start = column
        width = str(cell.get("colspan") or "1")
        column += int(width) if width.isdigit() else 1
        text = re.sub(r"\s+", " ", cell.get_text(" ", strip=True).replace("\xa0", " ")).strip()
        if text in {"", "$", ")"}:
            continue
        if text in {"%", ")%", ") %"}:
            if out:
                out[-1] = replace(out[-1], text=out[-1].text + "%")
            continue
        out.append(_Cell(re.sub(r"^\$\s*", "", text), start, column - 1))
    return out


def _number(text: str) -> tuple[float, bool] | None:
    match = _NUMBER.match(text)
    if not match:
        return None
    value = float(match.group(1).replace(",", ""))
    return (-value if "(" in text or text.startswith("-") else value), text.endswith("%")


_ADJUSTED = "in its table of adjusted (non-GAAP) results"
_PER_SHARE = "as a per-share amount in its non-GAAP adjustments"
# What a table says about all its rows, looked for in its headings and the text before it.
# "Net income" is another figure in each of them. The first match counts.
_ABOUT = (
    (
        re.compile(r"guarantor|obligor|\bissuers\b", re.IGNORECASE),
        "in the summarized financial information of its debt issuers and guarantors",
    ),
    (
        re.compile(r"per[- ]share (?:impact|effect)", re.IGNORECASE),
        _PER_SHARE,
    ),
    (
        re.compile(r"\bper (?:barrel of oil equivalent|boe)\b", re.IGNORECASE),
        "per barrel of oil equivalent",
    ),
    (
        re.compile(r"non-?gaap|\badjusted\b|believes? this adjustment", re.IGNORECASE),
        _ADJUSTED,
    ),
)
_LAST_DAY = re.compile(
    r"\bas (?:of|at)\b|^(?:january|february|march|april|may|june|july|august|september|october|"
    r"november|december) \d{1,2},?$",
    re.IGNORECASE,
)
_NO_TITLE = re.compile(
    r"\b(?:years?|months|fiscal|ended|change|amounts?|vs|compared|summarized|20\d\d|"
    r"(?:thousand|million|billion)s?|except|percent\w*|after|before)\b",
    re.IGNORECASE,
)
_LONGEST_TITLE = 60


# "(b) Structural optimization charges represent the costs associated with:"
_SUBJECT = re.compile(
    r"^(?:\([a-z0-9]\)\s*)?(?!the following|this |these |we |our )(.{8,70}?)\s+"
    r"(?:represents?|consists?\s+of|comprises?)\b[^.]*:$",
    re.IGNORECASE,
)


def _subject(before: str) -> str:
    match = _SUBJECT.match(before.strip())
    if not match or len(re.findall(r"[A-Za-z]{3,}", match.group(1))) < 2:
        return ""
    return f'as part of "{match.group(1)}"'


def _heading(headings: Sequence[str]) -> str:
    for text in headings:
        name = re.sub(r"\([^)]*\)", "", text).strip(" :")
        if (
            len(re.findall(r"[A-Za-z]{3,}", name)) >= 2
            and len(name) <= _LONGEST_TITLE
            and not _NO_TITLE.search(name)
            and not _LAST_DAY.search(name)
        ):
            return f'under "{name}"'
    return ""


def _part_of(figures: Sequence[DiscussionFigure]) -> dict[DiscussionFigure, str]:
    """The total to which rows add up: "Distribution" is a part of capital expenditures."""
    out: dict[DiscussionFigure, str] = {}
    for year in {f.year for f in figures}:
        column = [f for f in figures if f.year == year]
        for i, total in enumerate(column):
            if len(f"{abs(total.value):g}".replace(".", "")) < 3 or total.percent:
                continue
            name = re.sub(r"^total\s+", "", total.label, flags=re.IGNORECASE)
            added = 0.0
            for j in range(i - 1, -1, -1):
                added += column[j].value
                if i - j >= 2 and abs(added - total.value) < 0.002 * abs(total.value):
                    if (
                        len(re.findall(r"[A-Za-z]{3,}", name)) >= 2
                        and len(name) <= _LONGEST_TITLE
                        and "balance" not in name
                    ):
                        out |= {f: f'as part of "{name}"' for f in column[j:i] if f not in out}
                    break
    return out


def _with_table(
    figures: Sequence[DiscussionFigure], headings: Sequence[str], before: str
) -> list[DiscussionFigure]:
    """The figures, each with the words of its table that a question needs to be clear."""
    around = " ".join([before, *headings, *(f.label for f in figures)])
    about = [words for pattern, words in _ABOUT if pattern.search(around)]
    if any(re.search(r"\badjusted\b|\bgaap\b", f.label, re.IGNORECASE) for f in figures):
        # "Operating margin" above "Adjusted operating margin" is the unadjusted one.
        about = [words for words in about if words != _ADJUSTED]
    heading, parts = _heading(headings), _part_of(figures)
    balance = any(_LAST_DAY.search(h) for h in headings) and not any(
        re.search(r"\bended\b", h, re.IGNORECASE) for h in headings
    )
    out = []
    for figure in figures:
        # A table of per-share effects can also hold amounts in millions.
        fitting = [w for w in about if w != _PER_SHARE or _is_per_share(figure)]
        table = fitting[0] if fitting else _subject(before) or heading or parts.get(figure, "")
        words = set(re.findall(r"[a-z]{3,}", table.lower())) - {"under", "part"}
        if words <= set(re.findall(r"[a-z]{3,}", figure.label.lower())):
            table = ""  # says nothing new: "Room nights" under "Room nights"
        out.append(replace(figure, table=table, balance=balance))
    return out


def _is_per_share(figure: DiscussionFigure) -> bool:
    return not figure.percent and abs(figure.value) < 100 and figure.value % 1 != 0


def _read_table(table: Tag, before: str = "") -> list[DiscussionFigure]:
    """The figures of a plain table; nothing for any other shape. `before` is the text
    that introduces it.

    A figure belongs to the year whose heading stands above it. Counting along the row is
    not enough: "2025 | % of sales | 2024" has a share between the two amounts."""
    years: dict[int, _Cell] = {}
    headings: list[str] = []
    out: list[DiscussionFigure] = []
    for row in table.find_all("tr"):
        cells = _cells(row)
        if not cells:
            continue
        in_row = [(int(m.group(1)), c) for c in cells if (m := _YEAR_CELL.match(c.text))]
        if in_row:
            # A second row of years or a year twice: columns that depend on more than the year.
            if years or len({year for year, _ in in_row}) != len(in_row):
                return []
            years = dict(in_row)
        if not out and (in_row or not years):
            headings += [c.text for c in cells if not _YEAR_CELL.match(c.text)]
        if in_row or not years:
            continue
        if len(cells) == 1:
            break  # a heading inside the table: the rows below depend on it
        if _number(cells[0].text):
            continue
        label = _NOTE.sub("", cells[0].text).strip()
        for year, heading in years.items():
            under = [c for c in cells[1:] if c.below(heading)]
            number = _number(under[0].text) if len(under) == 1 else None
            if number:
                out.append(DiscussionFigure(label, year, *number))
    return _with_table(out, headings, before)


@dataclass(frozen=True)
class Discussion:
    figures: list[DiscussionFigure]  # of the plain, untagged tables
    statement_rows: frozenset[str]  # row labels of every table that holds tags, lower case


def read_discussion(html: str) -> Discussion:
    """The tables of the management discussion, and the rows the statements have."""
    soup = BeautifulSoup(html, "html.parser")
    inside = False
    out: list[DiscussionFigure] = []
    tagged: set[str] = set()
    before: deque[str] = deque(maxlen=1)  # the text that introduces a table
    for element in soup.find_all(["table", "p", "div", "span"]):
        if element.find_parent("table"):
            continue
        is_table = element.name == "table"
        if not is_table and element.find(["table", "div", "p"]):
            continue
        rows = element.find_all("tr") if is_table else []
        if is_table and element.find("ix:nonfraction"):
            first = (_cells(row)[:1] for row in rows)
            tagged |= {_NOTE.sub("", c[0].text).strip().lower() for c in first if c}
        elif not is_table or len(rows) <= 2:  # some reports set their headings as a table
            text = re.sub(r"\s+", " ", element.get_text(" ", strip=True))
            if len(re.findall(r"[A-Za-z]{3,}", text)) >= 3 and text not in " ".join(before):
                before.append(text)
            if len(text) <= _HEADING_LENGTH:
                if _END.match(text):
                    inside = False
                elif _START.match(text):
                    inside = True
        elif inside:
            out += _read_table(element, " ".join(before))
    return Discussion(out, frozenset(tagged))


def _without_notes(label: str) -> str:
    return re.sub(r"\s*\([^)]*\)", "", label).strip().lower()


def discussion_questions(
    ticker: str,
    company: str,
    fiscal_year: int,
    figures: Sequence[DiscussionFigure],
    facts: Sequence[TaggedFact],
    statement_rows: Set[str] = frozenset(),
    wording: Wording = "development",
) -> list[Question]:
    """Questions about rows whose label and year name one figure, which no tag holds.

    `statement_rows` are the words that the financial statements and notes use. "Net income"
    in the discussion is that item in other units, or an adjusted one, so it is left out, and
    so is "Rebar sales" (in tons) where the notes give revenue from "Rebar"."""
    names = _year_names(facts, fiscal_year)
    after_start = any(name != fiscal_year_of(end.isoformat()) for end, name in names.items())
    tagged = defaultdict(set)
    for fact in facts:
        tagged[fiscal_year_of(fact.end.isoformat(), after_start)].add(f"{abs(fact.value):.4g}")

    def is_tagged(figure: DiscussionFigure) -> bool:
        scales = (0.01,) if figure.percent else (1.0, 1e3, 1e6, 1e9)
        return any(f"{abs(figure.value) * s:.4g}" in tagged[figure.year] for s in scales)

    by_row: dict[tuple[str, int], set[DiscussionFigure]] = defaultdict(set)
    for figure in figures:
        by_row[figure.label.lower(), figure.year].add(figure)
    # The rows that a question could mean: "Product line exits" and, in another table,
    # "Product line exits (e.g., asset write-offs)", unless the tables tell them apart.
    meant: dict[tuple[str, str, int], set[float]] = defaultdict(set)
    for figure in figures:
        meant[_without_notes(figure.label), figure.table, figure.year].add(figure.value)
    out = []
    for (label, year), same in sorted(by_row.items()):
        figure = max(same, key=lambda f: (len(f.table), f.table))
        if (
            len({(f.value, f.percent) for f in same}) != 1
            or len(meant[_without_notes(label), figure.table, year]) != 1
            or year not in (fiscal_year, fiscal_year - 1)
            or len(re.findall(r"[a-z]{3,}", label)) < 2
            or len(label) > 90
            or _NEEDS_TABLE.search(label)
            or not figure.value
            or label in statement_rows
            or re.sub(r"\s+(?:sales|revenues?)$", "", label) in statement_rows
            # "Gross profit 48.8" is a share of sales, which only the table's heading says.
            or (figure.percent and not _SHARE.search(label))
            or is_tagged(figure)
        ):
            continue
        out.append(
            Question(
                id=f"{ticker}-{year}-discussion-{re.sub(r'[^a-z0-9]+', '-', label).strip('-')}",
                ticker=ticker,
                company=company,
                kind="discussion",
                year=year,
                item=figure.label,
                part="",
                question=_phrase(
                    _DISCUSSION[wording],
                    company=company,
                    label=figure.label,
                    table=f" {figure.table}" if figure.table else "",
                    when=f"{'at the end of' if figure.balance else 'in'} fiscal {year}",
                ),
                answers=(figure.value,),
                unit="percent" if figure.percent else "as printed",
            )
        )
    return out


def sample(questions: Sequence[Question], limits: Mapping[Kind, int], seed: str) -> list[Question]:
    """At most `limits[kind]` questions of one company, spread over the items."""
    rng = random.Random(seed)
    out: list[Question] = []
    for kind, limit in limits.items():
        by_item: dict[str, list[Question]] = defaultdict(list)
        for question in questions:
            if question.kind == kind:
                by_item[question.item].append(question)
        groups = list(by_item.values())
        for group in groups:
            rng.shuffle(group)
        rng.shuffle(groups)
        picked: list[Question] = []
        while groups and len(picked) < limit:
            groups = [g for g in groups if g]
            picked += [g.pop() for g in groups]
        out += picked[:limit]
    return sorted(out, key=lambda q: q.id)
