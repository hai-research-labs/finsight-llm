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

Figures of other line items, figures without a unit, and companies or years
without XBRL data are left unchecked: the check can only decline answers,
never pass one that the earlier checks failed.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from finsight.calculator import CalculationError, Operand, parse, parse_number
from finsight.fiscal import fiscal_year_of

# Label words -> us-gaap tags. First match wins, so specific phrases come first.
# Every tag of the item is searched: companies change tags over the years.
_ITEMS: tuple[tuple[str, str, tuple[str, ...], Literal["duration", "instant"]], ...] = (
    (
        r"operating activities|operating cash flow|cash (?:flow )?from operati",
        "cash from operating activities",
        ("NetCashProvidedByUsedInOperatingActivities",),
        "duration",
    ),
    (
        r"capital expenditure|\bcapex\b|purchases? of property|payments for property",
        "capital expenditure",
        ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"),
        "duration",
    ),
    (
        r"depreciation|\bd&a\b",
        "depreciation and amortization",
        (
            "DepreciationDepletionAndAmortization",
            "DepreciationAndAmortization",
            "DepreciationAmortizationAndAccretionNet",
        ),
        "duration",
    ),
    (
        r"dividends? paid|cash dividends|dividends",
        "dividends paid",
        ("PaymentsOfDividends", "PaymentsOfDividendsCommonStock"),
        "duration",
    ),
    (r"gross profit", "gross profit", ("GrossProfit",), "duration"),
    (
        r"operating income|operating profit|income from operations",
        "operating income",
        ("OperatingIncomeLoss",),
        "duration",
    ),
    (
        r"\bcogs\b|cost of (?:goods|sales|revenue|products)",
        "cost of goods sold",
        ("CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold"),
        "duration",
    ),
    (r"net income|net earnings", "net income", ("NetIncomeLoss",), "duration"),
    (r"accounts payable", "accounts payable", ("AccountsPayableCurrent",), "instant"),
    (
        r"accounts receivable|receivables, net",
        "accounts receivable",
        ("AccountsReceivableNetCurrent",),
        "instant",
    ),
    (r"inventor", "inventory", ("InventoryNet",), "instant"),
    (r"total current assets", "total current assets", ("AssetsCurrent",), "instant"),
    (
        r"total current liabilities",
        "total current liabilities",
        ("LiabilitiesCurrent",),
        "instant",
    ),
    (r"^total assets$|^total assets\b", "total assets", ("Assets",), "instant"),
    (
        r"^(?:total )?(?:net )?(?:revenues?|net sales)$",
        "total revenue",
        ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"),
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


def _item(label: str) -> tuple[str, tuple[str, ...], str] | None:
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


def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def reported(facts: dict[str, Any], item: str, year: int) -> tuple[float, ...]:
    """Every value the company filed in a 10-K for this item and fiscal year
    (labelled as in the rest of the app, finsight.fiscal)."""
    entry = next((e for e in _ITEMS if e[1] == item), None)
    if entry is None:
        return ()
    _, _, tags, kind = entry
    us_gaap: dict[str, Any] = facts.get("facts", {}).get("us-gaap", {})
    values: set[float] = set()
    for tag in tags:
        for r in us_gaap.get(tag, {}).get("units", {}).get("USD", []):
            if r.get("form") != "10-K" or not r.get("end") or fiscal_year_of(r["end"]) != year:
                continue
            if kind == "duration" and (
                not r.get("start") or not 350 <= _days(r["start"], r["end"]) <= 380
            ):
                continue
            values.add(abs(float(r["val"])))
    return tuple(sorted(values))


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
