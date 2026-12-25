"""Cross-check of the figures in an answer against the company's SEC XBRL data.

The output checks before this one prove that every figure the model uses is
printed in the passage it cites. They cannot tell whether it is the right
figure: the prior year's column, the wrong line item ("net income" taken from a
segment table), or the same number written twice for two years all pass, and
were the commonest wrong answers on FinanceBench (entry "XBRL cross-check").

Companies file every reported figure in machine-readable form (XBRL), tagged
with its line item and period. For the standard line items below, each figure
the answer names ("Accounts payable, FY2016: $34,616 million") is looked up in
the SEC's company facts for that fiscal year. A figure that matches none of the
values the company reported for that item and year in any 10-K (the original
or a later restatement) fails the check, and the answer is not shown.

Every figure can be right and the answer still wrong: the equipment a company owns
instead of what it spent on equipment, or a ratio upside down. So `check_asked` compares
the final figure with the item the question asks for (finsight.sec.asked). Only an answer
that passes this second comparison is labelled "SEC verified".

Figures of other line items, figures without a unit, and companies or years
without XBRL data are left unchecked: the check can only decline answers,
never pass one that the earlier checks failed.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

from finsight.checks.calculator import (
    CalculationError,
    Operand,
    answer_line,
    parse,
    parse_number,
)
from finsight.checks.units import says_negative
from finsight.sec import totals
from finsight.sec.asked import Asked, one_year
from finsight.sec.facts import COMPUTED, GROWTH, METRICS, OUTFLOWS
from finsight.sec.totals import Kind, Tags
from finsight.sec.years import years_in

# Label words -> us-gaap tags. First match wins, so specific phrases come first.
# finsight.sec.totals decides which of an item's tags hold the company's total.
_ITEMS: tuple[tuple[str, str, Tags, Kind], ...] = (
    (
        r"operating activities|operating cash flow|cash (?:flow )?from operati",
        "cash from operating activities",
        (("NetCashProvidedByUsedInOperatingActivities",),),
        "duration",
    ),
    (
        r"capital expenditure|\bcapex\b|purchases? of property|payments for property",
        "capital expenditure",
        totals.CAPEX,
        "duration",
    ),
    (
        r"depreciation|\bd&a\b",
        "depreciation and amortization",
        (
            (
                "DepreciationDepletionAndAmortization",
                "DepreciationAndAmortization",
                "DepreciationAmortizationAndAccretionNet",
            ),
        ),
        "duration",
    ),
    (
        r"dividends? paid|cash dividends|dividends",
        "dividends paid",
        totals.DIVIDENDS,
        "duration",
    ),
    (r"gross profit", "gross profit", (("GrossProfit",),), "duration"),
    (
        r"operating income|operating profit|income from operations",
        "operating income",
        (("OperatingIncomeLoss",),),
        "duration",
    ),
    (
        r"\bcogs\b|cost of (?:goods|sales|revenue|products)",
        "cost of goods sold",
        totals.COST_OF_SALES,
        "duration",
    ),
    (r"net income|net earnings", "net income", (("NetIncomeLoss",),), "duration"),
    (r"accounts payable", "accounts payable", (("AccountsPayableCurrent",),), "instant"),
    (
        r"accounts receivable|receivables, net",
        "accounts receivable",
        (("AccountsReceivableNetCurrent",),),
        "instant",
    ),
    (r"inventor", "inventory", (("InventoryNet",),), "instant"),
    (r"total current assets", "total current assets", (("AssetsCurrent",),), "instant"),
    (
        r"total current liabilities",
        "total current liabilities",
        (("LiabilitiesCurrent",),),
        "instant",
    ),
    (r"^total assets$|^total assets\b", "total assets", (("Assets",),), "instant"),
    (
        r"^(?:total )?(?:net )?(?:revenues?|net sales)$",
        "total revenue",
        totals.REVENUE,
        "duration",
    ),
)
# Period words left after the year is removed ("..., fiscal year", "... in fiscal").
_PERIOD_WORDS = re.compile(
    r"[,\s]*\b(?:for |in )?(?:the )?(?:fiscal(?: year)?|year)\b[,\s]*$", re.IGNORECASE
)
# Labels that name a part or a derived figure, never the reported total.
_NOT_TOTAL = re.compile(
    r"per share|margin|ratio|segment|adjusted|non-gaap|excluding|attributable to non"
    r"|quarter|\bq[1-4]\b|average|growth|change|turnover|days|before|after",
    re.IGNORECASE,
)
_YEAR = re.compile(r"\bFY\s?((?:19|20)\d{2})\b|(?<!\d)((?:19|20)\d{2})(?!\d)", re.IGNORECASE)
_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9}
_UNIT = re.compile(r"\b(thousand|million|billion)s?\b", re.IGNORECASE)
# A plain lookup answer: "Capital expenditure, FY2021: $4,625 million [Source 1]".
_LOOKUP_LINE = re.compile(
    r"^\s*(?P<label>[^:\n=]+?):\s*(?P<figure>[^\[\n]+?)\s*\[Source\s+\d+[^\]]*\]\s*$",
    re.MULTILINE,
)


@dataclass(frozen=True)
class Figure:
    label: str  # "Accounts payable, FY2016"
    item: str  # "accounts payable"
    year: int
    stated_usd: float
    tolerance_usd: float  # half a unit of the last digit shown


@dataclass(frozen=True)
class Mismatch:
    figure: Figure
    reported_usd: tuple[float, ...]  # what the company filed for this item and year


@dataclass(frozen=True)
class CrossCheck:
    checked: tuple[Figure, ...]  # figures that matched a reported value
    mismatches: tuple[Mismatch, ...]
    unchecked: int  # figures without a standard item, year, unit or XBRL value

    @property
    def ok(self) -> bool:
        return not self.mismatches


def _item(label: str) -> tuple[str, Tags, Kind] | None:
    # "Total revenue, fiscal year 2025" -> "total revenue": the model writes the
    # year as "FY2025", "fiscal year 2025" or "fiscal 2025"; only the item counts.
    name = _PERIOD_WORDS.sub("", _YEAR.sub("", label)).strip(" ,:-").lower()
    if not name or _NOT_TOTAL.search(name):
        return None
    for pattern, item, tags, kind in _ITEMS:
        if re.search(pattern, name):
            return item, tags, kind
    return None


def _tolerance(text: str, scale: float) -> float:
    """Half a unit of the last digit written: '$4.6 billion' -> $50 million."""
    number = re.search(r"\d[\d,]*(?:\.(\d+))?", text)
    decimals = len(number.group(1) or "") if number else 0
    return 0.5 * 10.0**-decimals * scale


def figure(label: str, text: str) -> Figure | None:
    """A figure the check can look up: a standard line item, one fiscal year and
    an amount with a unit. None otherwise."""
    found = _item(label)
    years = {int(a or b) for a, b in _YEAR.findall(label)}
    unit = _UNIT.search(text)
    if found is None or len(years) != 1 or unit is None or "%" in text:
        return None
    try:
        value = parse_number(text)
    except CalculationError:
        return None
    scale = _SCALE[unit.group(1).lower()]
    return Figure(label.strip(), found[0], years.pop(), abs(value) * scale, _tolerance(text, scale))


def figures(answer: str) -> list[tuple[Figure | None, str]]:
    """Every figure an answer states, with its item when it can be checked.
    Show-your-work inputs ("A = Net income, FY2026: $4,997 million [Source 1]"),
    or the lines of a plain lookup ("Net income, FY2026: $4,997 million [Source 1]")."""
    try:
        calc = parse(answer)
    except CalculationError:
        calc = None
    operands: Sequence[Operand] = calc.operands if calc else ()
    if operands:
        return [(figure(o.label, o.text), o.label) for o in operands]
    return [
        (figure(m.group("label"), m.group("figure")), m.group("label"))
        for m in _LOOKUP_LINE.finditer(answer)
        if not m.group("label").strip().lower().startswith(("answer", "formula"))
    ]


def reported(facts: dict[str, Any], item: str, year: int) -> tuple[float, ...]:
    """Every value the company filed in a 10-K for this item and fiscal year
    (labelled as in the rest of the app, finsight.sec.fiscal)."""
    entry = next((e for e in _ITEMS if e[1] == item), None)
    if entry is None:
        return ()
    _, _, tags, kind = entry
    return tuple(
        sorted(
            {
                abs(value)
                for r in totals.annual(facts, tags, kind)
                if r.year == year
                for value in r.accepted
            }
        )
    )


def cross_check(answer: str, facts: dict[str, Any]) -> CrossCheck:
    checked: list[Figure] = []
    mismatches: list[Mismatch] = []
    unchecked = 0
    for fig, _label in figures(answer):
        values = reported(facts, fig.item, fig.year) if fig else ()
        if fig is None or not values:
            unchecked += 1
            continue
        tolerance = max(fig.tolerance_usd, 0.005 * fig.stated_usd)
        if any(abs(v - fig.stated_usd) <= tolerance for v in values):
            checked.append(fig)
        else:
            mismatches.append(Mismatch(fig, values))
    return CrossCheck(tuple(checked), tuple(mismatches), unchecked)


def money(value: float) -> str:
    """$34,616 million, as the answers write it."""
    if value >= 1e6:
        return f"${value / 1e6:,.0f} million"
    return f"${value:,.0f}"


def explain(result: CrossCheck, company: str) -> str:
    """The message shown instead of an answer that failed the check."""
    first = result.mismatches[0]
    fig = first.figure
    filed = " or ".join(money(v) for v in first.reported_usd[:2])
    return (
        f"I won't show this answer: it uses {money(fig.stated_usd)} for "
        f"{fig.item} in fiscal {fig.year}, but {company} reported {filed} "
        f"to the SEC for that year. The passage I read probably belongs to another "
        f"year or line item."
    )


# ---- the final figure against the item asked for ----------------------------------------

_CITATION = re.compile(r"\[Source[^\]]*\]")
# "$4,625 million", "$(962) million", "$-1,126 million", "14.2%", "1.73"
_FINAL = re.compile(
    r"(?P<sign>[-\u2212(]?\s?)(?P<cur>\$)?\s?(?P<sign2>[-\u2212(]?)(?P<num>\d[\d,]*(?:\.\d+)?)\)?"
    r"\s*(?P<unit>%|percent\b|thousand\b|million\b|billion\b)?",
    re.IGNORECASE,
)
_POINTS = 0.15  # a percentage may differ this much: reports round their inputs differently


@dataclass(frozen=True)
class AskedCheck:
    """The answer's final figure beside what the company filed for the item asked for."""

    ok: bool
    asked: Asked
    year: int
    stated: str  # "$3,762 million"
    filed: tuple[float, ...]  # USD, percent or a ratio, by asked.fmt


def filed_values(facts: dict[str, Any], key: str, year: int) -> tuple[float, ...]:
    """The item's value for the year in every 10-K that reports it, the first report first.
    A ratio is worked out within one 10-K, from the figures printed side by side."""
    operands = ((key, 0),) if key in METRICS else COMPUTED[key].operands
    by_report: dict[tuple[str, str], list[tuple[float, ...]]] = {}
    for metric, offset in operands:
        for r in totals.annual(facts, METRICS[metric].tags, METRICS[metric].kind):
            if r.year == year + offset:
                by_report.setdefault((r.filed, r.accession), []).append(r.accepted)
    out: list[float] = []
    for _, values in sorted(by_report.items()):
        if len(values) < len(operands):
            continue
        for combination in product(*values):
            try:
                value = combination[0] if key in METRICS else COMPUTED[key].compute(combination)
            except ZeroDivisionError:
                continue
            out.append(value * 1e6 if key in COMPUTED and COMPUTED[key].fmt == "usd_m" else value)
    return tuple(dict.fromkeys(out))


def check_asked(asked: Asked | None, answer: str, facts: dict[str, Any]) -> AskedCheck | None:
    """Compare the answer's final figure with the item asked for. None when they cannot be
    compared: the item is not recognized, not filed, or the answer has no single figure."""
    if asked is None:
        return None
    written = years_in(_CITATION.sub("", answer))
    year = asked.year or one_year(written, asked.key)
    if written and year not in written:  # the answer says it is about another year
        return None
    line = _final_line(answer, year, growth=asked.key == GROWTH)
    figures_found = [m for m in _FINAL.finditer(line) if m["cur"] or m["unit"]] if line else []
    if not figures_found and line and asked.fmt == "ratio":
        figures_found = list(_FINAL.finditer(line))
    if year is None or len(figures_found) != 1:
        return None
    filed = filed_values(facts, asked.key, year)
    if not filed:
        return None
    stated = figures_found[0]
    ok = any(_agrees(stated, value, asked, line) for value in filed)
    return AskedCheck(ok, asked, year, stated.group(0).strip(" ("), filed)


def _final_line(answer: str, year: int | None, *, growth: bool) -> str:
    """The text that holds the result: the Answer line of a calculation, or the figure of
    the one lookup line about the year. Empty when there are several."""
    final = answer_line(answer)
    if final is not None:
        return _CITATION.sub("", final)
    lines = [
        (m["label"], m["figure"])
        for m in _LOOKUP_LINE.finditer(answer)
        if year is None or not years_in(m["label"]) or year in years_in(m["label"])
    ]
    if len(lines) == 1:
        label, text = lines[0]
        return f"{text} loss" if says_negative(label, growth=growth) else text
    return "" if lines else _YEAR.sub("", _CITATION.sub("", answer))


def _agrees(stated: re.Match[str], filed: float, asked: Asked, line: str) -> bool:
    unit = (stated["unit"] or "").lower()
    number = float(stated["num"].replace(",", ""))
    percent = asked.fmt == "pct"
    if percent != (unit in ("%", "percent")):
        return False
    minus = bool((stated["sign"] + stated["sign2"]).strip())
    negative = minus or says_negative(line, growth=asked.key == GROWTH)
    # A loss shown as a profit, or growth as a fall, and the reverse.
    if asked.key not in OUTFLOWS and (filed < 0) != negative and number:
        return False
    scale = _SCALE.get(unit, 1.0)
    floor = _POINTS if percent else 0.005 * abs(filed)
    return abs(number * scale - abs(filed)) <= max(_tolerance(stated["num"], scale), floor)


def _written(value: float, fmt: str) -> str:
    if fmt == "pct":
        return f"{value:.1f}%"
    if fmt == "ratio":
        return f"{value:.2f}"
    return f"-{money(-value)}" if value < 0 else money(value)


def explain_asked(result: AskedCheck, company: str) -> str:
    """The message shown instead of an answer that is not the item asked for. It gives the
    filed value, so the visitor still gets what they asked for."""
    return (
        f"I won't show the answer I found ({result.stated}), because it doesn't match the "
        f"company's own data. {filed_sentence(result.asked, result.year, result.filed, company)}"
    )


def filed_sentence(asked: Asked, year: int, filed: Sequence[float], company: str) -> str:
    """What the company filed for the item: the value of the first report that states it."""
    value = _written(filed[0], asked.fmt)
    if asked.key in METRICS:
        text = f"{company} reported {value} to the SEC"
    else:
        text = f"the figures {company} reported to the SEC give {value}"
    return f"For {asked.label} in fiscal {year}, {text}."
