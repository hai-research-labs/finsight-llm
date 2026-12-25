"""The line items the app knows, and their values in one 10-K.

METRICS are figures a report states (revenue, total assets) and COMPUTED are ratios
worked out from them. select_facts reads the reported values from a company's SEC data.
Used by the multi-year tables, the training data and the test sets.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from finsight.sec import totals
from finsight.sec.totals import Kind, Tags


@dataclass(frozen=True)
class Metric:
    label: str  # "operating income"
    tags: Tags  # us-gaap tags that can hold it (finsight.sec.totals)
    kind: Kind  # income/cash-flow item vs balance-sheet item
    statement: str  # where FinanceBench would point you
    keywords: tuple[str, ...]  # the chunk holding the number must mention one of these
    direct: bool = True  # False: only an operand of computed metrics, no lookup question


METRICS: dict[str, Metric] = {
    "revenue": Metric(
        "total revenue",
        totals.REVENUE,
        "duration", "income statement", ("revenue", "net sales", "sales"),
    ),
    "gross_profit": Metric(
        "gross profit", (("GrossProfit",),), "duration", "income statement", ("gross",)
    ),
    "operating_income": Metric(
        "operating income", (("OperatingIncomeLoss",),), "duration", "income statement",
        ("operating income", "income from operations", "operating profit"),
    ),
    "net_income": Metric(
        "net income", (("NetIncomeLoss",),), "duration", "income statement", ("net income",)
    ),
    "rnd": Metric(
        "research and development expense", totals.RESEARCH, "duration",
        "income statement", ("research and development",),
    ),
    "operating_cash_flow": Metric(
        "cash from operating activities", (("NetCashProvidedByUsedInOperatingActivities",),),
        "duration", "cash flow statement", ("operating activities",),
    ),
    "capex": Metric(
        "capital expenditure",
        totals.CAPEX,
        "duration", "cash flow statement", ("property", "capital expenditure", "equipment"),
    ),
    "dividends": Metric(
        "dividends paid", totals.DIVIDENDS, "duration",
        "cash flow statement", ("dividend",),
    ),
    "total_assets": Metric(
        "total assets", (("Assets",),), "instant", "balance sheet", ("total assets",)
    ),
    "current_assets": Metric(
        "total current assets", (("AssetsCurrent",),), "instant", "balance sheet",
        ("current assets",),
    ),
    "current_liabilities": Metric(
        "total current liabilities", (("LiabilitiesCurrent",),), "instant", "balance sheet",
        ("current liabilities",),
    ),
    "cash": Metric(
        "cash and cash equivalents", (("CashAndCashEquivalentsAtCarryingValue",),), "instant",
        "balance sheet", ("cash and cash equivalents",),
    ),
    "inventory": Metric(
        "inventory", totals.INVENTORY, "instant", "balance sheet", ("inventor",)
    ),
    # Operands of the multi-step metrics below (v3.1), not asked directly.
    "ppe": Metric(
        "net property, plant and equipment", (("PropertyPlantAndEquipmentNet",),), "instant",
        "balance sheet", ("property", "equipment"), direct=False,
    ),
    "cogs": Metric(
        "cost of goods sold",
        totals.COST_OF_SALES,
        "duration", "income statement", ("cost of",), direct=False,
    ),
    "accounts_payable": Metric(
        "accounts payable", (("AccountsPayableCurrent",),), "instant", "balance sheet",
        ("payable",), direct=False,
    ),
    "accounts_receivable": Metric(
        "accounts receivable", totals.RECEIVABLES, "instant", "balance sheet",
        ("receivable",), direct=False,
    ),
    "income_tax": Metric(
        "income tax expense", (("IncomeTaxExpenseBenefit",),), "duration", "income statement",
        ("income tax", "taxes"), direct=False,
    ),
    "pretax_income": Metric(
        "income before income taxes",
        ((
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
        ),),
        "duration", "income statement", ("before income taxes", "before taxes"), direct=False,
    ),
    "depreciation": Metric(
        "depreciation and amortization", totals.DEPRECIATION, "duration", "cash flow statement",
        ("depreciation",), direct=False,
    ),
}  # fmt: skip

GROWTH = "revenue_growth"  # the one item that is itself a change
# Money paid out. Reports print it in brackets and answers do not, so its sign says nothing.
OUTFLOWS = frozenset({"capex", "dividends", "rnd", "cogs", "income_tax", "depreciation"})

Facts = dict[tuple[str, int], float]  # (metric key, fiscal year) -> USD


def select_facts(companyfacts: dict[str, Any], accession: str) -> Facts:
    """Annual values reported in one 10-K (current and prior years), keyed by
    fiscal year as the library labels filings (finsight.sec.fiscal)."""
    out: Facts = {}
    for key, metric in METRICS.items():
        for r in totals.annual(companyfacts, metric.tags, metric.kind):
            if r.accession == accession:
                out.setdefault((key, r.year), r.value)
    return out


@dataclass(frozen=True)
class Computed:
    label: str  # "operating margin"
    question_hint: str  # how FinanceBench phrases the formula; {y}, {p}, {pp} = FY, FY-1, FY-2
    operands: tuple[tuple[str, int], ...]  # (metric, year offset): 0 = this year, -1 = prior
    compute: Callable[[Sequence[float]], float]
    fmt: Literal["pct", "ratio", "usd_m"]
    formula: str = "{0} / {1}"  # the calculation shown in the answer, {i} = operand i as written


def _avg(a: float, b: float) -> float:
    return (a + b) / 2


COMPUTED: dict[str, Computed] = {
    "operating_margin": Computed(
        "operating margin", "operating income / total revenue, as a percentage",
        (("operating_income", 0), ("revenue", 0)), lambda v: 100 * v[0] / v[1], "pct",
    ),
    "net_margin": Computed(
        "net profit margin", "net income / total revenue, as a percentage",
        (("net_income", 0), ("revenue", 0)), lambda v: 100 * v[0] / v[1], "pct",
    ),
    "gross_margin": Computed(
        "gross margin", "gross profit / total revenue, as a percentage",
        (("gross_profit", 0), ("revenue", 0)), lambda v: 100 * v[0] / v[1], "pct",
    ),
    "revenue_growth": Computed(
        "year-over-year revenue growth", "change in total revenue from the prior year, in %",
        (("revenue", 0), ("revenue", -1)), lambda v: 100 * (v[0] - v[1]) / v[1], "pct",
        "({0} - {1}) / {1}",
    ),
    "capex_to_revenue": Computed(
        "capital expenditure as a percentage of revenue", "capex / total revenue, in %",
        (("capex", 0), ("revenue", 0)), lambda v: 100 * v[0] / v[1], "pct",
    ),
    "free_cash_flow": Computed(
        "free cash flow", "cash from operations minus capital expenditure, in USD millions",
        (("operating_cash_flow", 0), ("capex", 0)), lambda v: (v[0] - v[1]) / 1e6, "usd_m",
        "{0} - {1}",
    ),
    "current_ratio": Computed(
        "current ratio", "total current assets / total current liabilities",
        (("current_assets", 0), ("current_liabilities", 0)), lambda v: v[0] / v[1], "ratio",
    ),
    # v3.1: multi-step metrics as FinanceBench asks them (two-year averages, three-year
    # averages, several operands). v3 refused most of these: it had never seen one.
    "quick_ratio": Computed(
        "quick ratio", "(total current assets - inventory) / total current liabilities",
        (("current_assets", 0), ("inventory", 0), ("current_liabilities", 0)),
        lambda v: (v[0] - v[1]) / v[2], "ratio", "({0} - {1}) / {2}",
    ),
    "effective_tax_rate": Computed(
        "effective tax rate", "income tax expense / income before income taxes, as a percentage",
        (("income_tax", 0), ("pretax_income", 0)), lambda v: 100 * v[0] / v[1], "pct",
    ),
    "fixed_asset_turnover": Computed(
        "fixed asset turnover ratio",
        "FY{y} revenue / average net PP&E between FY{p} and FY{y}",
        (("revenue", 0), ("ppe", 0), ("ppe", -1)),
        lambda v: v[0] / _avg(v[1], v[2]), "ratio", "{0} / (({1} + {2}) / 2)",
    ),
    "inventory_turnover": Computed(
        "inventory turnover ratio",
        "FY{y} cost of goods sold / average inventory between FY{p} and FY{y}",
        (("cogs", 0), ("inventory", 0), ("inventory", -1)),
        lambda v: v[0] / _avg(v[1], v[2]), "ratio", "{0} / (({1} + {2}) / 2)",
    ),
    "return_on_assets": Computed(
        "return on assets (ROA)",
        "FY{y} net income / average total assets between FY{p} and FY{y}, as a percentage",
        (("net_income", 0), ("total_assets", 0), ("total_assets", -1)),
        lambda v: 100 * v[0] / _avg(v[1], v[2]), "pct", "{0} / (({1} + {2}) / 2)",
    ),
    "days_sales_outstanding": Computed(
        "days sales outstanding (DSO)",
        "365 * average accounts receivable between FY{p} and FY{y} / FY{y} revenue",
        (("accounts_receivable", 0), ("accounts_receivable", -1), ("revenue", 0)),
        lambda v: 365 * _avg(v[0], v[1]) / v[2], "ratio", "365 * (({0} + {1}) / 2) / {2}",
    ),
    "days_payable_outstanding": Computed(
        "days payable outstanding (DPO)",
        "365 * average accounts payable between FY{p} and FY{y} / (FY{y} cost of goods sold"
        " + change in inventory between FY{p} and FY{y})",
        (("accounts_payable", 0), ("accounts_payable", -1), ("cogs", 0), ("inventory", 0),
         ("inventory", -1)),
        lambda v: 365 * _avg(v[0], v[1]) / (v[2] + v[3] - v[4]), "ratio",
        "365 * (({0} + {1}) / 2) / ({2} + {3} - {4})",
    ),
    "avg_net_margin_3y": Computed(
        "3-year average net profit margin",
        "average of net income / total revenue for FY{pp}, FY{p} and FY{y}, as a percentage",
        (("net_income", 0), ("revenue", 0), ("net_income", -1), ("revenue", -1),
         ("net_income", -2), ("revenue", -2)),
        lambda v: 100 * (v[0] / v[1] + v[2] / v[3] + v[4] / v[5]) / 3, "pct",
        "({0} / {1} + {2} / {3} + {4} / {5}) / 3",
    ),
    "avg_capex_to_revenue_3y": Computed(
        "3-year average capital expenditure as a percentage of revenue",
        "average of capex / total revenue for FY{pp}, FY{p} and FY{y}, in %",
        (("capex", 0), ("revenue", 0), ("capex", -1), ("revenue", -1),
         ("capex", -2), ("revenue", -2)),
        lambda v: 100 * (v[0] / v[1] + v[2] / v[3] + v[4] / v[5]) / 3, "pct",
        "({0} / {1} + {2} / {3} + {4} / {5}) / 3",
    ),
}  # fmt: skip
