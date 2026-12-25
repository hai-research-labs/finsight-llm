"""Held-out test set: XBRL-verified questions on companies no model was trained on.

Why (docs/engineering-log.md, 2026-12-20): FinanceBench gives only 51 questions
with a plain-number answer, so differences under ~10 points are noise. This set
has hundreds, built the same way as the v2 training data (gold numbers from
SEC XBRL, top-4 chunks from our own retriever as the sources), with three
deliberate differences:

1. Companies: none in the SFT data, its validation split, the v1 data or
   FinanceBench.
2. Wording: questions are phrased the way FinanceBench phrases them ("X is
   defined as: ..."), not with the training templates, so a fine-tune cannot
   win by recognising its own prompts.
3. Both outcomes are tested: "answer" rows (every operand is in the sources)
   and "refusal" rows (no operand is), so over-refusing and inventing numbers
   are both measured.
"""

from __future__ import annotations

from finsight.data.questions import format_result
from finsight.sec.facts import COMPUTED, METRICS


def question_kind(key: str) -> str:
    """'lookup' (one figure), 'calc' (two operands) or 'multi' (averages, 3+ operands)."""
    if key in METRICS:
        return "lookup"
    return "calc" if len(COMPUTED[key].operands) == 2 else "multi"


def heldout_question(company: str, key: str, year: int) -> str:
    if key in METRICS:
        m = METRICS[key]
        if m.kind == "instant":
            return (
                f"What was {company}'s {m.label} as of the end of FY{year}? "
                f"Answer in USD millions using the {m.statement}."
            )
        return (
            f"Using the {m.statement}, how much {m.label} did {company} report "
            f"for FY{year}? Answer in USD millions."
        )
    c = COMPUTED[key]
    hint = c.question_hint.format(y=year, p=year - 1, pp=year - 2)
    tail = {
        "ratio": "Round your answer to two decimal places.",
        "pct": "Round your answer to one decimal place.",
        "usd_m": "Answer in USD millions.",
    }[c.fmt]
    label = c.label[0].upper() + c.label[1:]
    return f"What is the FY{year} {c.label} for {company}? {label} is defined as: {hint}. {tail}"


def gold_text(key: str, values: tuple[float, ...]) -> str:
    """The expected answer as text, scored with number_match (1% tolerance)."""
    if key in METRICS:
        m = values[0] / 1e6
        return f"${m:,.0f} million" if m >= 100 else f"${m:,.1f} million"
    c = COMPUTED[key]
    return format_result(c.compute(values), c.fmt)
