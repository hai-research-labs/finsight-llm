"""Which SEC tag holds a company's total for a line item.

Companies file each figure under a tag of the us-gaap list, but several tags can
name one line item, and the same tag can mean different things in two reports.
Two cases the first version of this lookup ("the first tag that has a value") got wrong:

- General Mills files the sales of its joint ventures as `Revenues` ($2,134 million in
  fiscal 2022) and its own as revenue from contracts with customers ($18,993 million).
- Johnson & Johnson files a small part of its research expense as
  `ResearchAndDevelopmentExpense` ($109 million in 2025) and the line of its income
  statement ($14,665 million) under a longer name.

The rule here: within one report, the tags of an item are tried in order, and a value is
passed over if another tag of the item holds more than twice as much, since a total is
not that much smaller than its own part. In the reports of 129 companies the other tag
was at most 1.4 times the first one, or at least 8 times, never in between.

The multi-year table (finsight.sec.series), the cross-check (finsight.sec.xbrl_check) and the
reference values of the test sets (finsight.data.questions) all read SEC figures through
`annual`, so they agree on what a company reported.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from finsight.sec.fiscal import fiscal_year_of, named_after_start

Kind = Literal["duration", "instant"]  # income or cash-flow item, or balance-sheet item
# Groups of tags. The first group that a report uses counts; the later ones are for
# reports without it. Within a group, tags are in order of preference.
Tags = tuple[tuple[str, ...], ...]

REVENUE: Tags = (
    # Banks and card companies: revenue after interest expense is their total. Their fees
    # from customers (the next group) are only a part of it.
    ("RevenuesNetOfInterestExpense",),
    ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"),
    # Including sales or excise taxes: for Philip Morris nearly three times net revenue,
    # so only for companies that file nothing else (Kraft Heinz).
    ("RevenueFromContractWithCustomerIncludingAssessedTax",),
)
RESEARCH: Tags = (
    (
        "ResearchAndDevelopmentExpense",
        "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
        "ResearchAndDevelopmentExpenseSoftwareExcludingAcquiredInProcessCost",
    ),
)
COST_OF_SALES: Tags = (("CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold"),)
DEPRECIATION: Tags = (
    (
        "DepreciationDepletionAndAmortization",
        "DepreciationAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
    ),
)
# Nike files its inventory only as finished goods, General Mills only all its receivables.
INVENTORY: Tags = (("InventoryNet",), ("InventoryFinishedGoodsNetOfReserves",))
RECEIVABLES: Tags = (("AccountsReceivableNetCurrent",), ("ReceivablesNetCurrent",))
# Where a tag means more than the item's usual name says.
OTHER_NAMES = {"ReceivablesNetCurrent": "total receivables"}
CAPEX: Tags = (("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"),)
DIVIDENDS: Tags = (
    ("PaymentsOfDividends", "PaymentsOfDividendsCommonStock", "PaymentsOfOrdinaryDividends"),
)

_PART = 0.5  # a value below this share of another tag's is a part, not the total


@dataclass(frozen=True)
class Reported:
    """A line item for one fiscal year, as one 10-K reports it."""

    year: int
    value: float  # USD
    period_end: str
    filed: str
    accession: str
    tag: str
    # `value` and the item's other amounts of similar size, such as net sales beside a
    # total that includes membership fees. An answer may state either.
    accepted: tuple[float, ...]


def _full_year(start: str | None, end: str) -> bool:
    if not start:
        return False
    return 350 <= (date.fromisoformat(end) - date.fromisoformat(start)).days <= 380


# Items that every company reports for the year: their periods show when its years end.
_FOR_THE_YEAR = ("NetIncomeLoss", "NetCashProvidedByUsedInOperatingActivities")


def _year_ends(us_gaap: Mapping[str, Any], after_start: bool) -> dict[int, list[date]]:
    ends: dict[int, set[date]] = {}
    for tag in _FOR_THE_YEAR:
        for r in us_gaap.get(tag, {}).get("units", {}).get("USD", []):
            end = r.get("end")
            if r.get("form") == "10-K" and end and _full_year(r.get("start"), end):
                ends.setdefault(fiscal_year_of(end, after_start), set()).add(
                    date.fromisoformat(end)
                )
    return {year: sorted(days) for year, days in ends.items()}


def _at_year_end(end: str, year: int, year_ends: Mapping[int, list[date]]) -> bool:
    """A 10-K can hold a balance of another day too, such as the end of a quarter."""
    days = year_ends.get(year)
    return not days or any(abs((date.fromisoformat(end) - d).days) <= 7 for d in days)


def annual(facts: Mapping[str, Any], tags: Tags, kind: Kind) -> list[Reported]:
    """The item's value for each fiscal year of each 10-K, from SEC company facts."""
    us_gaap: Mapping[str, Any] = facts.get("facts", {}).get("us-gaap", {})
    after_start = named_after_start(us_gaap)
    year_ends = _year_ends(us_gaap, after_start) if kind == "instant" else {}
    # (accession, period end) -> tag -> value
    reports: dict[tuple[str, str], dict[str, float]] = {}
    filed: dict[tuple[str, str], str] = {}
    for tag in (t for group in tags for t in group):
        for r in us_gaap.get(tag, {}).get("units", {}).get("USD", []):
            end = r.get("end")
            if r.get("form") != "10-K" or not end:
                continue
            if kind == "duration" and not _full_year(r.get("start"), end):
                continue
            if kind == "instant" and not _at_year_end(
                end, fiscal_year_of(end, after_start), year_ends
            ):
                continue
            key = (str(r.get("accn", "")), str(end))
            reports.setdefault(key, {}).setdefault(tag, float(r["val"]))
            filed.setdefault(key, str(r.get("filed", "")))
    out = []
    for (accession, end), by_tag in reports.items():
        group = next(g for g in tags if any(t in by_tag for t in g))
        values = [by_tag[t] for t in group if t in by_tag]
        floor = _PART * max(abs(v) for v in values)
        totals = [v for v in values if abs(v) >= floor]
        out.append(
            Reported(
                year=fiscal_year_of(end, after_start),
                value=totals[0],
                period_end=end,
                filed=filed[accession, end],
                accession=accession,
                tag=next(t for t in group if by_tag.get(t) == totals[0]),
                accepted=tuple(totals),
            )
        )
    return out
