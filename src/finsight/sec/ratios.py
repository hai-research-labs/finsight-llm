"""Ratios, growth and averages calculated from the figures a company filed with the SEC.

finsight.sec.formulas says which formula a question asks for. Here the figures are taken from
the company's SEC data, the result is computed, and both are written out for the reader, with
the 10-Ks they come from. No language model is involved.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from finsight.checks.calculator import CalculationError
from finsight.checks.units import asked_unit
from finsight.schemas import CalculationInfo, Filing, SeriesInfo, SeriesPoint
from finsight.sec import totals
from finsight.sec.facts import METRICS
from finsight.sec.fiscal import year_end_note
from finsight.sec.formulas import OPERAND, Query, evaluate_with

_ON_PROFIT = re.compile(r"/ \(*<(?P<key>net_income|pretax_income)@(?P<year>\d{4})>")
FILING_FOLDER = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/"


@dataclass(frozen=True)
class Line:
    year: int
    value: float | None  # percent, a ratio or USD
    # What this value was calculated from. Kept for each line, because the lines of a table can
    # use different reports for the same figure, and a later report can restate it.
    figures: Mapping[tuple[str, int], totals.Reported] = field(default_factory=dict)


@dataclass(frozen=True)
class Result:
    query: Query
    lines: tuple[Line, ...]


def calculate(query: Query, facts: dict[str, Any]) -> Result | None:
    """The result from the company's SEC data. All the figures of one formula come from one
    10-K if there is one with all of them, because a later report can restate a figure.
    None when a figure is missing."""
    reported: dict[tuple[str, int], list[totals.Reported]] = {}
    for key in {k for k, _ in query.needs}:
        for r in totals.annual(facts, METRICS[key].tags, METRICS[key].kind):
            reported.setdefault((key, r.year), []).append(r)
    lines: list[Line] = []
    for i, (year, formula) in enumerate(query.formulas):
        needed = {(k, int(y)) for k, y in OPERAND.findall(formula)}
        found = _from_reports(needed, reported)
        if found is None or not _ends_as_asked(query, found):
            lines.append(Line(year, None))
            continue
        values = {(k, str(y)): r.value for (k, y), r in found.items()}
        try:
            value = _value(query, formula, values, query.bases[i] if query.bases else "")
        except CalculationError:
            lines.append(Line(year, None))
            continue
        lines.append(Line(year, value * 100 if query.unit == "pct" else value, found))
    if all(line.value is None for line in lines):
        return None
    return Result(query, tuple(lines))


def _ends_as_asked(query: Query, found: Mapping[tuple[str, int], totals.Reported]) -> bool:
    """For "the year ended December 31, 2022": not a year that ended in May 2022."""
    if query.year_end is None:
        return True
    last = max(y for _, y in found)
    ends = (date.fromisoformat(r.period_end) for (_, y), r in found.items() if y == last)
    return all(abs((end - query.year_end).days) <= 7 for end in ends)


def _value(query: Query, formula: str, values: Mapping[Any, float], base: str) -> float:
    if base and evaluate_with(base, values) <= 0:
        raise CalculationError("growth from zero or from a loss has no meaning")
    # A payout or tax rate on a loss is a number without a meaning.
    for m in _ON_PROFIT.finditer(formula):
        if values[m["key"], m["year"]] <= 0:
            raise CalculationError("a share of a loss has no meaning")
    value = evaluate_with(formula, values)
    if not query.root:
        return value
    if value < 0:
        raise CalculationError("a loss has no yearly growth rate")
    return float(value ** (1 / query.root) - 1)


def _from_reports(
    needed: set[tuple[str, int]], reported: Mapping[tuple[str, int], list[totals.Reported]]
) -> dict[tuple[str, int], totals.Reported] | None:
    if any(n not in reported for n in needed):
        return None
    reports = sorted({(r.filed, r.accession) for n in needed for r in reported[n]})
    for _, accession in reports:
        found = {
            n: next((r for r in reported[n] if r.accession == accession), None) for n in needed
        }
        if all(found.values()):
            return {n: r for n, r in found.items() if r is not None}
    return {n: min(reported[n], key=lambda r: r.filed) for n in needed}


def written(value: float, query: Query, question: str) -> str:
    """The result as the question asks for it: "14.2%", "1.73" or "$3,215 million"."""
    if query.unit == "pct":
        if query.points:
            return f"{value:,.{query.decimals}f} percentage points"
        percent = f"{value:,.{query.decimals}f}%"
        # "Round to two decimals" without "percent": some mean 0.80, some 79.8%.
        return percent if query.said_percent else f"{percent} ({value / 100:,.4f})"
    if query.unit == "ratio":
        return f"{value:,.{query.decimals}f}"
    unit = asked_unit(question) or "million"
    scale = {"thousand": 1e3, "million": 1e6, "billion": 1e9}[unit]
    digits = 2 if unit == "billion" else 0
    return f"{'-' if value < 0 else ''}${abs(value) / scale:,.{digits}f} {unit}"


def filing_url(cik: int, accession: str) -> str | None:
    folder = accession.replace("-", "")
    return FILING_FOLDER.format(cik=cik, accession=folder) if folder and cik else None


def _money(value: float) -> str:
    size = abs(value) / 1e6
    return f"{'-' if value < 0 else ''}${size:,.{0 if size >= 100 else 1}f} million"


def calculation_info(result: Result, question: str, cik: int) -> CalculationInfo | None:
    """One calculated figure with its inputs, formula and reports."""
    query, line = result.query, result.lines[0]
    if len(result.lines) != 1 or line.value is None:
        return None
    letters: dict[tuple[str, int], str] = {}
    for key, year in OPERAND.findall(query.formulas[0][1]):
        letters.setdefault((key, int(year)), _letter(len(letters)))
    inputs = {}
    for (key, year), letter in letters.items():
        label = totals.OTHER_NAMES.get(line.figures[key, year].tag, METRICS[key].label)
        figure = _money(line.figures[key, year].value)
        inputs[letter] = f"{label[0].upper()}{label[1:]}, FY{year}: {figure}"
    reports = {r.accession: r for r in line.figures.values()}
    return CalculationInfo(
        inputs=inputs,
        formula=_shown_formula(query, letters),
        result=written(line.value, query, question),
        model_answer=None,
        model_was_right=True,
        filings=[
            Filing(filed=r.filed, url=filing_url(cik, r.accession))
            for r in sorted(reports.values(), key=lambda r: r.filed)
        ],
    )


def _letter(i: int) -> str:
    """A, B, ... Z, A2, B2, ..."""
    return chr(ord("A") + i % 26) + (str(i // 26 + 1) if i >= 26 else "")


def _shown_formula(query: Query, letters: Mapping[tuple[str, int], str]) -> str:
    text = OPERAND.sub(lambda m: letters[m[1], int(m[2])], query.formulas[0][1])
    if query.root:
        text = f"({text}) ** (1 / {query.root}) - 1"
    if query.unit == "pct":
        text = f"({text}) * 100"
    # Written anew from its parsed form, which leaves out brackets that change nothing.
    return ast.unparse(ast.parse(text, mode="eval")).replace("**", "^")


def calculation_text(result: Result, info: CalculationInfo) -> str:
    """The answer in words (MCP clients, logs), in the form the model uses too."""
    query = result.query
    last = max((r.period_end for r in result.lines[0].figures.values()), default=None)
    inputs = "\n".join(f"{name} = {value}" for name, value in info.inputs.items())
    period = f"{query.period}{year_end_note(last)}"
    return (
        f"{query.label[0].upper()}{query.label[1:]} of {query.company}, {period}, "
        f"calculated from the figures filed with the SEC:\n{inputs}\n"
        f"Formula: {info.formula}\nAnswer: {info.result}"
    )


def table_info(result: Result, cik: int, source_url: str) -> SeriesInfo:
    """A ratio for each of several years."""
    query = result.query
    points = []
    for line in result.lines:
        last = max(line.figures.values(), key=lambda r: r.filed, default=None)
        end = max((r.period_end for r in line.figures.values()), default=None)
        points.append(
            SeriesPoint(
                fiscal_year=line.year,
                value_usd=line.value if query.unit == "usd" else None,
                ratio=None if query.unit == "usd" else line.value,
                period_end=end,
                filed=last.filed if last else None,
                filing_url=filing_url(cik, last.accession) if last else None,
            )
        )
    return SeriesInfo(
        ticker=query.ticker,
        company=query.company,
        metric=query.label,
        points=points,
        source_url=source_url,
        unit=query.unit,
    )
