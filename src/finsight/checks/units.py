"""Answer in the unit the question asks for.

FinanceBench-style questions often name a unit ("in USD billions"), while 10-Ks mostly state
amounts in millions or thousands. The model copies the report's unit, which is right for
checking against the source, so the cited value is kept and the asked-for unit is added:

    Answer: $94,827 million [Source 1]   ->   Answer: $94,827 million ($94.83 billion) [Source 1]

Runs after every check, so the added value is never mistaken for an ungrounded figure.
"""

from __future__ import annotations

import re

SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9}

_ASKED = re.compile(
    r"\b(?:in|as|using)\s+(?:(?:usd|us\$|\$|u\.s\. dollars|dollars)\s+)?"
    r"(thousand|million|billion)s?\b",
    re.IGNORECASE,
)
_ANSWER_LINE = re.compile(r"^(?P<head>\s*Answer:\s*)(?P<body>.*)$", re.IGNORECASE | re.MULTILINE)
_AMOUNT = re.compile(
    r"(?P<cur>\$|USD\s?)?(?P<num>-?\d[\d,]*(?:\.\d+)?)\s*(?P<unit>thousand|million|billion)s?\b",
    re.IGNORECASE,
)


# "Net income (loss)" is the name of the line, not a statement that there was a loss.
_LINE_NAME = re.compile(r"\((?:loss|losses|decrease)\)", re.IGNORECASE)
_FALL = re.compile(r"\bloss|decreas|declin|\bfell\b|\bdown\b|shrank|shrunk|negative", re.IGNORECASE)


def says_loss_or_fall(text: str) -> bool:
    """The words give a figure a negative meaning: "net loss of $5 million", "fell by 5%"."""
    return bool(_FALL.search(_LINE_NAME.sub(" ", text)))


def asked_unit(question: str) -> str | None:
    """'What was revenue in USD billions?' -> 'billion'."""
    m = _ASKED.search(question)
    return m.group(1).lower() if m else None


def _format(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:,.0f}"
    return f"{value:,.2f}"


def in_asked_unit(question: str, answer: str) -> str:
    """Add the amount in the question's unit after the first amount on the Answer line."""
    unit = asked_unit(question)
    if unit is None:
        return answer
    line = _ANSWER_LINE.search(answer)
    if line is None:
        return answer
    body = line.group("body")
    amount = _AMOUNT.search(body)
    if amount is None or amount.group("unit").lower() == unit:
        return answer
    value = float(amount.group("num").replace(",", ""))
    converted = value * SCALES[amount.group("unit").lower()] / SCALES[unit]
    currency = "$" if amount.group("cur") else ""
    added = f" ({currency}{_format(converted)} {unit})"
    new_body = body[: amount.end()] + added + body[amount.end() :]
    start, end = line.span("body")
    return answer[:start] + new_body + answer[end:]
