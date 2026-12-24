"""Does the answer depend on how the question is typed? The loose-wording test set (R4).

The search test (finsight.search_eval) measures wording for search alone. This one
measures what a visitor gets: the same fact is asked formally and in five loose ways,
the running app answers, and each answer is compared with the value the company reported
to the SEC. Every loose question is paired with the formal question about the same fact,
so a difference between the two comes from the wording alone.

Companies: those in the app's library that the model was not trained on. Items: amounts
and percentages that the app answers today. scripts/eval_wording.py runs it.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from finsight.data.companies import FINANCEBENCH_TICKERS, TRAIN_TICKERS
from finsight.data.sft_v2 import COMPUTED, METRICS, Facts
from finsight.evaluation import mcnemar_p
from finsight.search_eval import label_of, misspell
from finsight.units import SCALES

Wording = Literal["formal", "short", "ticker", "everyday", "typo", "chatty"]
WORDINGS: tuple[Wording, ...] = ("formal", "short", "ticker", "everyday", "typo", "chatty")
Outcome = Literal["right", "wrong", "declined"]

# Company names as written in a report, and the shorter ones people type.
NAMES: dict[str, str] = {ticker: name for name, ticker in FINANCEBENCH_TICKERS.items()}
NICKNAMES: dict[str, str] = {
    "AWK": "american water", "AXP": "amex", "JNJ": "j&j", "JPM": "jp morgan", "KO": "coke",
    "MGM": "mgm", "PEP": "pepsi", "ULTA": "ulta",
}  # fmt: skip

# The item in plain words, without the report's own term where people avoid it.
EVERYDAY: dict[str, str] = {
    "revenue": "how much did {c} make in sales in {y}",
    "net_income": "how much profit did {c} make in {y} after all costs and taxes",
    "operating_income": "what was {c}s operating profit in {y}",
    "operating_cash_flow": "how much cash did {c} generate from operations in {y}",
    "capex": "how much did {c} spend on property and equipment in {y}",
    "rnd": "how much did {c} spend on r&d in {y}",
    "cash": "how much cash did {c} have at the end of {y}",
    "total_assets": "what were all of {c}s assets worth at the end of {y}",
    "operating_margin": "what percent of sales did {c} keep as operating profit in {y}",
    "net_margin": "what percent of sales did {c} keep as net profit in {y}",
    "revenue_growth": "by what percent did {c}s sales grow or shrink in {y}",
}
ITEMS: tuple[str, ...] = tuple(EVERYDAY)


@dataclass(frozen=True)
class Fact:
    """One value a company reported, asked in every wording."""

    ticker: str
    year: int
    key: str  # an entry of EVERYDAY
    value: float  # US dollars, or percent for margins and growth

    @property
    def id(self) -> str:
        return f"{self.ticker}-{self.year}-{self.key}"

    @property
    def percent(self) -> bool:
        return self.key in COMPUTED


def question(fact: Fact, wording: Wording) -> str:
    name, label, year = NAMES[fact.ticker], label_of(fact.key), fact.year
    nickname = NICKNAMES.get(fact.ticker, name.lower())
    match wording:
        case "formal":
            return f"What was {name}'s {label} in fiscal {year}?"
        case "short":
            return f"{name.lower()} {label} {year}"
        case "ticker":
            return f"{fact.ticker} {label} FY{year % 100:02d}"
        case "everyday":
            return EVERYDAY[fact.key].format(c=nickname, y=year)
        case "typo":
            longest = max(re.findall(r"[a-z]+", label), key=len)
            return f"what was {name.lower()}s {label.replace(longest, misspell(longest), 1)} {year}"
        case "chatty":
            return f"hey can you tell me what {nickname}s {label} was for {year}? thanks"


def value_of(key: str, year: int, facts: Facts) -> float | None:
    """The item's value for `year`, from the values one 10-K reports."""
    if key in METRICS:
        return facts.get((key, year))
    item = COMPUTED[key]
    values = [facts.get((metric, year + offset)) for metric, offset in item.operands]
    known = [v for v in values if v is not None]
    if len(known) < len(values) or known[1] == 0:
        return None
    return item.compute(known)


def filings_to_test(library: Sequence[Mapping[str, Any]]) -> list[tuple[str, int]]:
    """(ticker, latest fiscal year) of each library company outside the training data."""
    return sorted(
        (str(c["ticker"]), max(c["fiscal_years"]))
        for c in library
        if c["ticker"] in NAMES and c["ticker"] not in TRAIN_TICKERS
    )


def pick_facts(ticker: str, year: int, facts: Facts, n: int, start: int) -> list[Fact]:
    """`n` items the company reported, starting at a different one for each company
    (`start`), so all items are asked about equally often."""
    order = [ITEMS[(start + i) % len(ITEMS)] for i in range(len(ITEMS))]
    found = [(key, value_of(key, year, facts)) for key in order]
    return [Fact(ticker, year, key, v) for key, v in found if v is not None][:n]


# ---- scoring -------------------------------------------------------------------------

_ANSWER_LINE = re.compile(r"^\s*Answer:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_SOURCE = re.compile(r"\[Source[^\]]*\]")
_AMOUNT = re.compile(
    r"(?P<dollar>\$\s?)?\(?(?P<num>\d[\d,]*(?:\.\d+)?)\)?\s*"
    r"(?P<unit>%|percent\b|thousand|million|billion)?",
    re.IGNORECASE,
)


def states(answer: str, fact: Fact) -> bool:
    """The answer gives the fact's value: within 1% for an amount, 0.15 points for a
    percentage, or half a point when the answer rounds to a whole number ("12%"), as reports
    do. The unit counts: "$195,929" for 195,929 million is not the value. The sign
    does not, because "fell by 5%" and "-5%" both state it."""
    line = _ANSWER_LINE.findall(answer)
    text = _SOURCE.sub("", line[-1] if line else answer)
    for m in _AMOUNT.finditer(text):
        number = float(m["num"].replace(",", ""))
        unit = (m["unit"] or "").lower()
        if unit in ("%", "percent"):
            tolerance = 0.15 if "." in m["num"] else 0.5
            if fact.percent and abs(number - abs(fact.value)) <= tolerance:
                return True
        elif not fact.percent and (unit or m["dollar"]):
            usd = number * SCALES.get(unit, 1.0)
            if abs(usd - abs(fact.value)) <= 0.01 * abs(fact.value):
                return True
    return False


def outcome(response: Mapping[str, Any], fact: Fact) -> Outcome:
    if response["refused"]:
        return "declined"
    return "right" if states(str(response["answer"]), fact) else "wrong"


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per wording: the outcomes, and the comparison with the formal question on the
    facts asked in both (lost = right only when asked formally, gained = the reverse)."""
    by_wording: dict[str, dict[str, str]] = {}
    for r in rows:
        by_wording.setdefault(r["wording"], {})[r["fact"]] = r["outcome"]
    formal = by_wording.get("formal", {})
    out: dict[str, dict[str, Any]] = {}
    for wording, results in by_wording.items():
        counts = Counter(results.values())
        shared = results.keys() & formal.keys()
        lost = sum(formal[f] == "right" != results[f] for f in shared)
        gained = sum(results[f] == "right" != formal[f] for f in shared)
        out[wording] = {
            "n": len(results),
            **{o: counts[o] for o in ("right", "wrong", "declined")},
            "lost": lost,
            "gained": gained,
            "mcnemar_p": round(mcnemar_p(lost, gained), 4),
        }
    return out
