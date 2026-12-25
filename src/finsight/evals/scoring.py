"""Metrics for grounded financial QA.

FinanceBench answers are short and often numeric ("$1577.00"), so the metrics
are chosen to reward the right fact, not the right wording:

- number_match: a number in the gold answer appears in the prediction
  (1% relative tolerance, so "$1,577 million" matches "$1577.00"). Fiscal years
  ("FY2022", "2021") are ignored on both sides: almost every answer mentions the
  year from the question, so counting them made wrong answers look right.
- value_match: the same amount, whatever the unit: "$141,871 thousand" is "$142 million",
  and "$4 million" is not "$4 billion". A figure without a unit is read in the unit of the
  question. A figure rounded as the gold answer is counts too. number_match stays the score
  that older results are compared by.
- answer_kind: "number" when the gold answer is just a figure ("$1577.00",
  "24.26"), "judgment" when it is a yes/no or an explanation that happens to
  contain numbers, "text" otherwise. number_match is only trustworthy on
  "number": on "judgment" any number the answer repeats from the sources can
  match, so long answers score higher (found 2026-12-20, engineering log).
- token_f1: word overlap with the gold answer (SQuAD-style), for text answers.
- refused / cited / grounded: behaviour flags from the guardrails.
- evidence_overlap / first_hit_rank: retrieval recall. FinanceBench gives the
  evidence page (PDF text); our chunks come from the HTML filing, so exact
  matching is impossible. A chunk counts as a hit when enough of its 5-word
  shingles also occur in the evidence page.

ROUGE/BERTScore are left out on purpose: they reward phrasing, which is the
weakness of the earlier ECTSum evaluation.
"""

from __future__ import annotations

import hashlib
import math
import re
import string
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from finsight.checks.units import SCALES, asked_unit

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
# A bare year like "2022" or "FY2022", but not "$2022", "2,022", "2022.5" or "2022%".
_YEAR = re.compile(r"(?<![\$\d.,])(?:FY\s?)?(?:19[89]\d|20[0-4]\d)(?!\d|%|[.,]\d)", re.IGNORECASE)
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def parse_numbers(text: str) -> list[float]:
    """Numbers in text, ignoring citation tags like [Source 2]."""
    text = re.sub(r"\[Source \d+\]", "", text)
    out = []
    for raw in _NUM.findall(text):
        try:
            out.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return out


def number_match(prediction: str, gold: str, rel_tol: float = 0.01) -> bool | None:
    """None when the gold answer has no number other than years (metric not applicable)."""
    gold_nums = parse_numbers(_YEAR.sub(" ", gold))
    if not gold_nums:
        return None
    pred_nums = parse_numbers(_YEAR.sub(" ", prediction))
    return any(abs(p - g) <= rel_tol * max(abs(g), 1e-9) for g in gold_nums for p in pred_nums)


_AMOUNT = re.compile(
    r"(-?)\$?\s?(-?\d[\d,]*(?:\.\d+)?)\)?\s*(%|percent\b|(?:thousand|million|billion)s?\b)?",
    re.IGNORECASE,
)


def _amounts(text: str) -> list[tuple[float, int, str]]:
    """(number, decimals, unit) of every figure except years; unit "" when none is written."""
    text = _YEAR.sub(" ", re.sub(r"\[Source \d+(?:, Source \d+)*\]", "", text))
    out = []
    for sign, digits, unit in _AMOUNT.findall(text):
        number = float((sign if not digits.startswith("-") else "") + digits.replace(",", ""))
        unit = unit.lower().rstrip("s").replace("percent", "%")
        out.append((number, len(digits.partition(".")[2]), unit))
    return out


def value_match(prediction: str, gold: str, question: str) -> bool | None:
    """Is the amount of the gold answer among those of the prediction, units considered?
    None when the gold answer has no number other than years."""
    wanted = _amounts(gold)
    if not wanted:
        return None
    asked = asked_unit(question) or ""
    percent = re.search(r"%|percent", question, re.IGNORECASE) is not None

    def same(value: float, reference: float, decimals: int) -> bool:
        close = abs(value - reference) <= 0.01 * max(abs(reference), 1e-9)
        return close or (reference != 0 and round(value, decimals) == reference)

    for reference, decimals, unit in wanted:
        unit = unit or asked
        for value, _, shown in _amounts(prediction):
            if shown == "%" and unit != "%":
                # "1.42%" for a ratio of 0.01, unless the question asks for a percentage.
                if unit or (not percent and abs(reference) < 1):
                    value /= 100
            elif shown in SCALES and unit in SCALES:
                value *= SCALES[shown] / SCALES[unit]
            elif shown in SCALES and unit == "%":
                continue
            if same(value, reference, decimals):
                return True
    return False


_NUMBER_GOLD_MAX_CHARS = 25


def answer_kind(gold: str) -> str:
    """'number' | 'judgment' | 'text'; see the module docstring."""
    if not parse_numbers(_YEAR.sub(" ", gold)):
        return "text"
    lowered = gold.strip().lower()
    if len(lowered) <= _NUMBER_GOLD_MAX_CHARS and not lowered.startswith(("yes", "no")):
        return "number"
    return "judgment"


def normalize(text: str) -> list[str]:
    text = re.sub(r"\[source \d+\]", "", text.lower())
    text = text.translate(str.maketrans("", "", string.punctuation))
    return _ARTICLES.sub(" ", text).split()


def token_f1(prediction: str, gold: str) -> float:
    pred, ref = normalize(prediction), normalize(gold)
    if not pred or not ref:
        return float(pred == ref)
    common = Counter(pred) & Counter(ref)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


@dataclass(frozen=True)
class Scored:
    id: str
    group: str
    refused: bool
    cited: bool
    grounded: bool
    number_match: bool | None
    token_f1: float


def summarize(rows: Iterable[Scored]) -> dict[str, float | int]:
    items = list(rows)
    n = len(items)
    if n == 0:
        return {"n": 0}
    numeric = [r.number_match for r in items if r.number_match is not None]
    return {
        "n": n,
        "refusal_rate": sum(r.refused for r in items) / n,
        "cited_rate": sum(r.cited for r in items) / n,
        "grounded_rate": sum(r.grounded for r in items) / n,
        "number_match": (sum(numeric) / len(numeric)) if numeric else float("nan"),
        "n_numeric": len(numeric),
        "token_f1": sum(r.token_f1 for r in items) / n,
    }


def by_group(rows: Sequence[Scored]) -> dict[str, dict[str, float | int]]:
    groups = sorted({r.group for r in rows})
    return {"all": summarize(rows)} | {
        g: summarize(r for r in rows if r.group == g) for g in groups
    }


def mcnemar_p(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar test on paired results: is "A right, B wrong"
    (only_a) really more or less frequent than "B right, A wrong" (only_b)?
    Questions both get right or both get wrong carry no information."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


# --------------------------------------------------------------------------- #
# retrieval
# --------------------------------------------------------------------------- #

_WORD = re.compile(r"[a-z]+|\d[\d,]*(?:\.\d+)?")


def _shingles(text: str, n: int) -> set[tuple[str, ...]]:
    words = [w.replace(",", "") for w in _WORD.findall(text.lower())]
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def evidence_overlap(chunk: str, evidence: str, n: int = 5) -> float:
    """Share of the smaller text's n-word shingles found in the other (0..1)."""
    a, b = _shingles(chunk, n), _shingles(evidence, n)
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def first_hit_rank(
    retrieved: Sequence[str], evidence: Sequence[str], threshold: float = 0.3
) -> int | None:
    """1-based rank of the first retrieved chunk that overlaps any evidence page."""
    for rank, chunk in enumerate(retrieved, start=1):
        if any(evidence_overlap(chunk, ev) >= threshold for ev in evidence):
            return rank
    return None


def index_fingerprint(library_dir: Path) -> dict[str, object]:
    """Which search index a run used: chunk count and a hash of the passages.

    Two runs with the same hash searched the same passages, so a difference in their
    results comes from the model or the checks, not from a rebuilt index. The hash matches
    the published index (scripts/publish_index.py uploads the same chunks.jsonl)."""
    chunks = library_dir / "chunks.jsonl"
    if not chunks.exists():
        return {"library_dir": str(library_dir), "chunks": None, "sha256": None}
    digest = hashlib.sha256()
    count = 0
    with chunks.open("rb") as f:
        for line in f:
            digest.update(line)
            count += 1
    return {"library_dir": str(library_dir), "chunks": count, "sha256": digest.hexdigest()[:16]}
