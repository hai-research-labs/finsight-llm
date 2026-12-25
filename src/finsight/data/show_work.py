"""SFT data for show-your-work answers (Gemma 4 E2B fine-tune).

What the prompting baseline showed (docs/engineering-log.md, 2026-12-21): with
the show-your-work prompt, Gemma 4 E2B follows the format and the calculator
fixes its arithmetic, but it

1. picks the wrong line item or year (gross profit for operating income), and
2. on questions whose figures are not in the sources, substitutes another
   figure instead of refusing (6 of 7 in the first 60 held-out questions).

Both are reading skills that prompting did not teach. Every example here is
built from the same pieces as v2 (our retriever's top-4 chunks as sources,
SEC XBRL values as gold), written in the exact format the service parses:

    Inputs:
    A = Operating income, FY2025: $123,216 million [Source 2]
    B = Total revenue, FY2025: $391,035 million [Source 2]
    Formula: A / B * 100
    Answer: 31.5% [Source 2]

Each input is labelled with its line item and fiscal year (the skill being
taught), figures are copied as written, and unit conversions are part of the
formula. Every answer is run through finsight.checks.calculator before it is kept:
the inputs must be found in the sources they cite and the result must match
the XBRL gold, so the model is never trained on an answer the service would
block or recompute differently. Refusals are taught only when no operand is
visible in the sources (same rule as v2).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from finsight.checks import calculator
from finsight.data.questions import Found, Item, find_value, format_result, visible_anywhere
from finsight.evals.scoring import number_match
from finsight.prompts import REFUSAL, Message, build_messages
from finsight.sec.facts import COMPUTED, METRICS

LETTERS = "ABCDEFGH"


@dataclass(frozen=True)
class Built:
    answer: str | None  # None: drop the item
    why: str  # "answer" | "refusal" | reason it was dropped


def _label(metric: str, year: int) -> str:
    text = METRICS[metric].label
    return f"{text[0].upper()}{text[1:]}, FY{year}"


def _input(letter: str, metric: str, year: int, found: Found) -> str:
    return f"{letter} = {_label(metric, year)}: ${found.shown} {found.unit} [Source {found.source}]"


def _cite(found: Sequence[Found]) -> str:
    return "[" + ", ".join(f"Source {s}" for s in sorted({f.source for f in found})) + "]"


def _block(inputs: Sequence[str], formula: str, answer: str, found: Sequence[Found]) -> str:
    return (
        "Inputs:\n" + "\n".join(inputs) + f"\nFormula: {formula}\nAnswer: {answer} {_cite(found)}"
    )


def show_work_answer(item: Item, year: int, chunks: Sequence[str]) -> Built:
    """The training answer for one question over its retrieved chunks."""
    found = [find_value(chunks, v, kw) for v, kw in zip(item.values, item.keywords, strict=True)]
    if all(f is None for f in found):
        if any(visible_anywhere(chunks, v) for v in item.values):
            return Built(None, "dropped_unsure_refusal")
        return Built(REFUSAL, "refusal")
    hits = [f for f in found if f is not None]
    if len(hits) != len(found):
        return Built(None, "dropped_partial")
    if len({f.unit for f in hits}) > 1:
        return Built(None, "dropped_mixed_units")
    unit = hits[0].unit

    if item.key in METRICS:
        f = hits[0]
        if unit == "million":  # a plain lookup: copy the figure, cite it
            return Built(f"{_label(item.key, year)}: ${f.shown} million {_cite(hits)}", "answer")
        gold = f"${item.values[0] / 1e6:,.0f} million"
        text = _block([_input("A", item.key, year, f)], "A / 1000", gold, hits)
        return _verified(text, gold, chunks)

    c = COMPUTED[item.key]
    letters = LETTERS[: len(hits)]
    inputs = [
        _input(letter, metric, year + offset, f)
        for letter, (metric, offset), f in zip(letters, c.operands, hits, strict=True)
    ]
    formula = c.formula.format(*letters)
    if c.fmt == "pct":
        formula = f"({formula}) * 100" if any(op in formula for op in "+-") else f"{formula} * 100"
    elif c.fmt == "usd_m" and unit == "thousand":
        formula = f"({formula}) / 1000"
    gold = format_result(c.compute(item.values), c.fmt)
    return _verified(_block(inputs, formula, gold, hits), gold, chunks)


def _verified(text: str, gold: str, chunks: Sequence[str]) -> Built:
    """Keep the answer only if the service would accept it and compute the gold."""
    try:
        checked = calculator.check(text, chunks)
    except calculator.CalculationError:
        return Built(None, "dropped_calculator_error")
    if checked is None or checked.ungrounded:
        return Built(None, "dropped_ungrounded")
    if not number_match(checked.answer, gold):
        return Built(None, "dropped_result_mismatch")
    return Built(calculator.rewrite(text, checked), "answer")


def to_messages(question: str, chunks: Sequence[str], answer: str) -> list[Message]:
    """Exactly the messages the service sends in show_work mode, plus the answer."""
    return [
        *build_messages(question, chunks, "show_work"),
        {"role": "assistant", "content": answer},
    ]
