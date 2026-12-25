"""Judging descriptive answers: selection and summary (the judge itself is faked)."""

from __future__ import annotations

import asyncio
from typing import Any

from finsight.evals.judge import Item, judge, select, summarize


def row(i: str, kind: str, reason: str | None = None, refused: bool = False) -> dict[str, Any]:
    return {
        "id": i,
        "answer_kind": kind,
        "question": f"q{i}",
        "prediction": f"answer {i}",
        "gold": f"gold {i}",
        "reason": reason,
        "refused": refused,
    }


ROWS = [
    row("1", "text"),
    row("2", "text", reason="model_refused", refused=True),
    row("3", "judgment"),
    row("4", "number"),  # scored exactly elsewhere, not judged
    row("5", "judgment", reason="ungrounded_numbers"),  # not shown to a visitor
]


def test_select_keeps_descriptive_questions_and_marks_shown() -> None:
    items = select(ROWS)
    assert [(i.id, i.shown) for i in items] == [
        ("1", True),
        ("2", False),
        ("3", True),
        ("5", False),
    ]


def test_judge_scores_only_shown_answers_and_survives_errors() -> None:
    calls: list[str] = []

    async def score(item: Item, passages: list[str]) -> tuple[float, float]:
        calls.append(item.id)
        if item.id == "3":
            raise ValueError("bad judge reply")
        return 0.8, 0.5

    results = asyncio.run(judge(select(ROWS), lambda item: ["passage"], score))
    assert calls == ["1", "3"]
    summary = summarize(results)
    assert summary["all"]["n"] == 4 and summary["all"]["shown"] == 2
    assert summary["all"]["judge_errors"] == 1
    assert summary["text"]["faithfulness_shown"] == 0.8
    # Declined questions count as 0 in accuracy over all; the failed judgement is left out.
    assert summary["all"]["accuracy_all"] == round((0.5 + 0 + 0) / 3, 3)
