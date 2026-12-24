"""SFT data v2: RAG-shaped prompts over real 10-K chunks, answers from SEC XBRL.

Why v2 exists (docs/engineering-log.md, 2026-12-19): the v1 fine-tune beat base
on its own validation set (right source 82% -> 95%) but lost badly on
FinanceBench, because v1 prompts were short paragraphs while real prompts are
retrieved 10-K chunks full of tables, and most real questions need a number
read from a table or computed. v2 makes training look like serving:

1. Prompts are built by our own retriever (top-4 chunks of the company's 10-K),
   exactly as the app builds them, tables included.
2. Gold numbers come from the company's XBRL financial data, not from a model,
   so every answer is correct by construction.
3. An answer example is kept only when every number it needs appears in a
   retrieved chunk; the answer cites those chunks. Computed metrics (margins,
   growth, ratios) show the calculation, as FinanceBench "metrics-generated"
   questions expect.
4. Refusals happen only when the number is truly absent from the retrieved
   chunks, so the model learns "refuse when the evidence is missing", not
   "refuse when the page is long".
5. Companies in FinanceBench are excluded, so the eval stays clean.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from finsight.fiscal import fiscal_year_of
from finsight.prompts import REFUSAL, SYSTEM_PROMPT, Message, build_user_prompt


@dataclass(frozen=True)
class Metric:
    label: str  # "operating income"
    tags: tuple[str, ...]  # us-gaap tags, first one present wins
    kind: Literal["duration", "instant"]  # income/cash-flow item vs balance-sheet item
    statement: str  # where FinanceBench would point you
    keywords: tuple[str, ...]  # the chunk holding the number must mention one of these
    direct: bool = True  # False: only an operand of computed metrics, no lookup question


METRICS: dict[str, Metric] = {
    "revenue": Metric(
        "total revenue",
        ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"),
        "duration", "income statement", ("revenue", "net sales", "sales"),
    ),
    "gross_profit": Metric(
        "gross profit", ("GrossProfit",), "duration", "income statement", ("gross",)
    ),
    "operating_income": Metric(
        "operating income", ("OperatingIncomeLoss",), "duration", "income statement",
        ("operating income", "income from operations", "operating profit"),
    ),
    "net_income": Metric(
        "net income", ("NetIncomeLoss",), "duration", "income statement", ("net income",)
    ),
    "rnd": Metric(
        "research and development expense", ("ResearchAndDevelopmentExpense",), "duration",
        "income statement", ("research and development",),
    ),
    "operating_cash_flow": Metric(
        "cash from operating activities", ("NetCashProvidedByUsedInOperatingActivities",),
        "duration", "cash flow statement", ("operating activities",),
    ),
    "capex": Metric(
        "capital expenditure",
        ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"),
        "duration", "cash flow statement", ("property", "capital expenditure", "equipment"),
    ),
    "dividends": Metric(
        "dividends paid", ("PaymentsOfDividends", "PaymentsOfDividendsCommonStock"), "duration",
        "cash flow statement", ("dividend",),
    ),
    "total_assets": Metric(
        "total assets", ("Assets",), "instant", "balance sheet", ("total assets",)
    ),
    "current_assets": Metric(
        "total current assets", ("AssetsCurrent",), "instant", "balance sheet",
        ("current assets",),
    ),
    "current_liabilities": Metric(
        "total current liabilities", ("LiabilitiesCurrent",), "instant", "balance sheet",
        ("current liabilities",),
    ),
    "cash": Metric(
        "cash and cash equivalents", ("CashAndCashEquivalentsAtCarryingValue",), "instant",
        "balance sheet", ("cash and cash equivalents",),
    ),
    "inventory": Metric(
        "inventory", ("InventoryNet",), "instant", "balance sheet", ("inventor",)
    ),
    # Operands of the multi-step metrics below (v3.1), not asked directly.
    "ppe": Metric(
        "net property, plant and equipment", ("PropertyPlantAndEquipmentNet",), "instant",
        "balance sheet", ("property", "equipment"), direct=False,
    ),
    "cogs": Metric(
        "cost of goods sold",
        ("CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold"),
        "duration", "income statement", ("cost of",), direct=False,
    ),
    "accounts_payable": Metric(
        "accounts payable", ("AccountsPayableCurrent",), "instant", "balance sheet",
        ("payable",), direct=False,
    ),
    "accounts_receivable": Metric(
        "accounts receivable", ("AccountsReceivableNetCurrent",), "instant", "balance sheet",
        ("receivable",), direct=False,
    ),
    "income_tax": Metric(
        "income tax expense", ("IncomeTaxExpenseBenefit",), "duration", "income statement",
        ("income tax", "taxes"), direct=False,
    ),
    "pretax_income": Metric(
        "income before income taxes",
        (
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
        ),
        "duration", "income statement", ("before income taxes", "before taxes"), direct=False,
    ),
}  # fmt: skip

Facts = dict[tuple[str, int], float]  # (metric key, fiscal year) -> USD


def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def select_facts(companyfacts: dict[str, Any], accession: str) -> Facts:
    """Annual values reported in one 10-K (current and prior years), keyed by
    fiscal year as the library labels filings (finsight.fiscal)."""
    us_gaap: dict[str, Any] = companyfacts.get("facts", {}).get("us-gaap", {})
    out: Facts = {}
    for key, metric in METRICS.items():
        for tag in metric.tags:
            rows = us_gaap.get(tag, {}).get("units", {}).get("USD", [])
            found: dict[int, float] = {}
            for r in rows:
                if r.get("accn") != accession or r.get("form") != "10-K":
                    continue
                if metric.kind == "duration" and (
                    not r.get("start") or not 350 <= _days(r["start"], r["end"]) <= 380
                ):
                    continue
                found.setdefault(fiscal_year_of(r["end"]), float(r["val"]))
            if found:
                out.update({(key, year): v for year, v in found.items()})
                break
    return out


def text_forms(value: float) -> list[tuple[str, str]]:
    """How a USD value can appear in a 10-K table: '383,285' (millions) or
    '383,285,000' (thousands). Small numbers are skipped: '12' matches anything."""
    forms = []
    for divisor, unit in ((1e6, "million"), (1e3, "thousand")):
        q = abs(value) / divisor
        if abs(q - round(q)) < 1e-6 and round(q) >= 100:
            forms.append((f"{round(q):,}", unit))
    return forms


@dataclass(frozen=True)
class Found:
    source: int  # 1-based index of the chunk, as in [Source n]
    shown: str  # the number as written in the chunk, "383,285"
    unit: str  # "million" | "thousand"


def find_value(chunks: Sequence[str], value: float, keywords: Sequence[str]) -> Found | None:
    """First chunk that shows `value` and mentions the metric."""
    for i, text in enumerate(chunks, start=1):
        lowered = text.lower()
        if not any(k in lowered for k in keywords):
            continue
        for shown, unit in text_forms(value):
            if re.search(rf"(?<![\d,.]){re.escape(shown)}(?![\d]|[.,]\d)", text):
                return Found(i, shown, unit)
    return None


def loose_forms(value: float) -> set[str]:
    """Every common way a value can be written: exact millions/thousands, and
    rounded millions or billions with decimals ('65,179', '65,179.0', '65.2')."""
    m, b = abs(value) / 1e6, abs(value) / 1e9
    forms = {shown for shown, _ in text_forms(value)}
    forms |= {f"{round(m):,}", f"{m:,.1f}", f"{b:,.1f}", f"{b:,.2f}"}
    return {f for f in forms if len(f.replace(",", "").replace(".", "")) >= 2}


def visible_anywhere(chunks: Sequence[str], value: float) -> bool:
    """True if the value may be shown in any chunk, whatever the surrounding words.
    Used to keep refusals honest: we only teach "not in the sources" when it is not."""
    text = "\n".join(chunks)
    return any(
        re.search(rf"(?<![\d,.]){re.escape(f)}(?![\d]|[.,]\d)", text) for f in loose_forms(value)
    )


def money(found: Found) -> str:
    return f"${found.shown} {found.unit}"


def millions(value: float) -> float:
    return value / 1e6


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


def format_result(value: float, fmt: str) -> str:
    if fmt == "pct":
        return f"{value:.1f}%"
    if fmt == "ratio":
        return f"{value:.2f}"
    return f"${value:,.0f} million"


def cite_all(sources: Sequence[int]) -> str:
    return " ".join(f"[Source {s}]" for s in sorted(set(sources)))


@dataclass(frozen=True)
class Item:
    """One question with its gold numbers, before retrieval."""

    key: str  # metric or computed key
    question: str
    values: tuple[float, ...]  # operands (one for direct metrics)
    keywords: tuple[tuple[str, ...], ...]  # per operand


def direct_question(company: str, key: str, year: int) -> str:
    m = METRICS[key]
    when = f"at the end of FY{year}" if m.kind == "instant" else f"in FY{year}"
    return (
        f"What was {company}'s {m.label} {when} (in USD millions)? "
        f"Answer using the details shown in the {m.statement}."
    )


def computed_question(company: str, key: str, year: int) -> str:
    c = COMPUTED[key]
    tail = "Round to two decimal places." if c.fmt == "ratio" else "Round to one decimal place."
    if c.fmt == "usd_m":
        tail = "Round to the nearest million."
    hint = c.question_hint.format(y=year, p=year - 1, pp=year - 2)
    return f"What is {company}'s FY{year} {c.label} ({hint})? {tail}"


def items_for(company: str, facts: Facts, year: int) -> list[Item]:
    """All questions whose gold values exist in `facts` for fiscal year `year`."""
    out = []
    for key, m in METRICS.items():
        v = facts.get((key, year))
        if m.direct and v is not None and v > 0:
            out.append(Item(key, direct_question(company, key, year), (v,), (m.keywords,)))
    for key, c in COMPUTED.items():
        vals = [facts.get((metric, year + offset)) for metric, offset in c.operands]
        if any(v is None or v <= 0 for v in vals):
            continue
        out.append(
            Item(
                key,
                computed_question(company, key, year),
                tuple(v for v in vals if v is not None),
                tuple(METRICS[metric].keywords for metric, _ in c.operands),
            )
        )
    return out


def answer_for(item: Item, chunks: Sequence[str]) -> str | None:
    """Gold answer if every operand is visible in the chunks, REFUSAL if no operand
    could be shown in any form, None (drop the item) otherwise: a half-supported
    calculation, or a number our matcher cannot place with certainty, is neither a
    clean answer nor a clean refusal. Wrong refusal labels are what broke v1."""
    found = [find_value(chunks, v, kw) for v, kw in zip(item.values, item.keywords, strict=True)]
    if all(f is None for f in found):
        if any(visible_anywhere(chunks, v) for v in item.values):
            return None
        return REFUSAL
    if any(f is None for f in found):
        return None
    hits = [f for f in found if f is not None]
    if item.key in METRICS:
        f = hits[0]
        extra = ""
        if f.unit == "thousand":
            extra = f" (about ${millions(item.values[0]):,.1f} million)"
        label = METRICS[item.key].label.capitalize()
        return f"{label} was {money(f)}{extra}. {cite_all([f.source])}"
    c = COMPUTED[item.key]
    result = format_result(c.compute(item.values), c.fmt)
    formula = c.formula.format(*(h.shown for h in hits))
    unit_note = f" (figures in USD {hits[0].unit}s)"
    return (
        f"{c.label.capitalize()} = {formula}{unit_note} = {result}. "
        f"{cite_all([h.source for h in hits])}"
    )


def to_messages(question: str, chunks: Sequence[str], answer: str) -> list[Message]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, chunks)},
        {"role": "assistant", "content": answer},
    ]
