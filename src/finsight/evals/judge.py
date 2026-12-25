"""Scoring descriptive answers with a judge model (Ragas, run locally).

Questions about a reported number have one correct value, which
`evaluation.number_match` checks exactly. Questions about text ("What drove
the margin change?", "Is the company capital-intensive?") have none, so a
second language model judges them, with two metrics from Ragas:

- Faithfulness: the share of the answer's statements that the passages given
  to the model support. Low faithfulness means the answer adds claims of its
  own, the descriptive form of an invented figure.
- Answer accuracy: agreement with FinanceBench's reference answer, from 0 to 1.

Only answers that were shown (no refusal, every check passed) are judged; the
summary also gives accuracy over all questions with declined ones counted as 0,
so declining everything cannot score well. The judge runs on the local Ollama
server through its OpenAI-compatible API: nothing is sent to a paid service.
"""

from __future__ import annotations

import statistics
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

JUDGED_KINDS = ("text", "judgment")


@dataclass(frozen=True)
class Item:
    id: str
    kind: str  # answer kind: "text" | "judgment"
    question: str
    answer: str
    reference: str
    shown: bool  # answered and passed every check


@dataclass(frozen=True)
class Judged:
    id: str
    kind: str
    shown: bool
    faithfulness: float | None  # None when not shown, or the judge failed
    accuracy: float | None
    error: str | None = None


def select(rows: Iterable[dict[str, Any]], kinds: Sequence[str] = JUDGED_KINDS) -> list[Item]:
    """The descriptive questions of a run's predictions.jsonl."""
    return [
        Item(
            id=r["id"],
            kind=r["answer_kind"],
            question=r["question"],
            answer=r["prediction"],
            reference=r["gold"],
            shown=r.get("reason") is None and not r.get("refused", False),
        )
        for r in rows
        if r.get("answer_kind") in kinds
    ]


Scorer = Callable[[Item, list[str]], Awaitable[tuple[float, float]]]


async def judge(
    items: Sequence[Item],
    contexts: Callable[[Item], list[str]],
    score: Scorer,
    on_done: Callable[[Judged], None] | None = None,
) -> list[Judged]:
    """Judge each shown answer: score(item, passages) -> (faithfulness, accuracy).
    One at a time: a local judge model serves one request at once anyway."""
    out = []
    for item in items:
        if not item.shown:
            result = Judged(item.id, item.kind, False, None, None)
        else:
            try:
                faithful, accurate = await score(item, contexts(item))
                result = Judged(item.id, item.kind, True, faithful, accurate)
            except Exception as e:  # one malformed judge reply must not end the run
                result = Judged(
                    item.id, item.kind, True, None, None, f"{type(e).__name__}: {e}"[:300]
                )
        out.append(result)
        if on_done is not None:
            on_done(result)
    return out


def _mean(values: Iterable[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return round(statistics.fmean(kept), 3) if kept else None


def summarize(results: Sequence[Judged]) -> dict[str, dict[str, Any]]:
    """Per answer kind and overall: counts and mean scores."""
    groups: dict[str, list[Judged]] = {"all": list(results)}
    for r in results:
        groups.setdefault(r.kind, []).append(r)
    summary = {}
    for name, rs in groups.items():
        shown = [r for r in rs if r.shown]
        summary[name] = {
            "n": len(rs),
            "shown": len(shown),
            "judge_errors": sum(r.error is not None for r in rs),
            "faithfulness_shown": _mean(r.faithfulness for r in shown),
            "accuracy_shown": _mean(r.accuracy for r in shown),
            # Declined questions count as 0, judge failures are left out.
            "accuracy_all": _mean((r.accuracy if r.shown else 0.0) for r in rs if r.error is None),
        }
    return summary


def record(result: Judged) -> dict[str, Any]:
    return asdict(result)
