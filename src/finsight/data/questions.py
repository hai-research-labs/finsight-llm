"""Questions about one 10-K whose answers are known, from the company's SEC data.

Used for the training data and the test sets:

1. Every correct answer comes from the values the company reported to the SEC
   (finsight.sec.facts), not from a model.
2. A question gets an answer only when every number it needs is printed in one of the
   given passages, and the answer cites those passages. Ratios show their calculation.
3. It gets a refusal only when the numbers are truly absent from the passages, so a model
   learns "refuse when the evidence is missing", not "refuse when the page is long".
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from finsight.prompts import REFUSAL, SYSTEM_PROMPT, Message, build_user_prompt
from finsight.sec.facts import COMPUTED, METRICS, Facts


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


def missing_operands(item: Item, year: int, chunks: Sequence[str]) -> list[str]:
    """The figures a calculation lacks when the chunks hold only a part of them, such as
    "revenue, FY2022". Empty when all or none are there, or when a missing one may be
    printed in a form that the matcher does not recognize."""
    if item.key in METRICS:
        return []
    missing, shown = [], 0
    for value, keywords, (metric, offset) in zip(
        item.values, item.keywords, COMPUTED[item.key].operands, strict=True
    ):
        if find_value(chunks, value, keywords) is not None:
            shown += 1
        elif visible_anywhere(chunks, value):
            return []
        else:
            missing.append(f"{METRICS[metric].label}, FY{year + offset}")
    return missing if shown else []


def to_messages(question: str, chunks: Sequence[str], answer: str) -> list[Message]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, chunks)},
        {"role": "assistant", "content": answer},
    ]
