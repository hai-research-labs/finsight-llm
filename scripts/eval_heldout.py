"""Evaluate the configured model on the held-out test set (scripts/build_heldout.py).

    uv run python scripts/eval_heldout.py --run-name heldout-base
    $env:FINSIGHT_MODEL_VARIANT="finetuned"
    uv run python scripts/eval_heldout.py --run-name heldout-v31

Each question comes with its 4 source chunks, so this measures the model (and
the guardrails), not retrieval. The same AnswerService as the app is used, with
output checks reporting instead of blocking. Scores:

- answer rows: correct (number_match with the XBRL gold), refused, wrong
  (answered but not correct), and shown_correct / shown_wrong after guardrails;
- refusal rows (no operand in the sources): refused correctly, or invented an
  answer;
- shown_precision (shown_correct / shown) and coverage (shown / n): what a user
  sees, and how often an answer is shown at all;
- with FINSIGHT_ANSWER_FORMAT=show_work: how many answers the calculator
  computed, and how many of those were right only because it replaced the
  model's own arithmetic (calculator_fixed_math). Scores use the Answer line.

Writes data/eval/<run>/predictions.jsonl and summary.json. Rows carry
`answer_kind` and `number_match` like scripts/evaluate.py, so
scripts/compare_runs.py works on both.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Any

from finsight.checks.calculator import final_answer
from finsight.config import get_settings
from finsight.evals.comparison import right_by_value
from finsight.evals.scoring import number_match
from finsight.llm import DecodingParams, build_llm
from finsight.paths import DATA_DIR
from finsight.schemas import AskRequest, Filters
from finsight.service import AnswerService, Passage

REFUSED = {"model_refused", "off_topic", "prompt_injection", "no_sources"}


class FixedSources:
    """Retriever that returns the question's own chunks."""

    def __init__(self) -> None:
        self.chunks: Sequence[str] = []

    def retrieve(self, question: str, filters: Filters | None) -> list[Passage]:
        return [Passage(text=c, source="held-out filing") for c in self.chunks]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ans = [r for r in rows if r["expected"] == "answer"]
    ref = [r for r in rows if r["expected"] == "refusal"]
    partial = [r for r in rows if r["expected"] == "partial"]

    def part(rs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rs)
        correct = sum(bool(r["number_match"]) for r in rs)
        refused = sum(r["refused"] for r in rs)
        shown = [r for r in rs if not r["refused"] and r["reason"] is None]
        shown_ok = sum(bool(r["number_match"]) for r in shown)
        return {
            "n": n,
            "correct": correct,
            "correct_by_value": sum(map(right_by_value, rs)),
            "accuracy": round(correct / n, 3) if n else None,
            "refused": refused,
            "wrong": n - correct - refused,
            "shown_correct": shown_ok,
            "shown_wrong": len(shown) - shown_ok,
            # Precision of what a user would see, and how much is shown at all.
            "shown_precision": round(shown_ok / len(shown), 3) if shown else None,
            "coverage": round(len(shown) / n, 3) if n else None,
            "calculated": sum(bool(r.get("calculated")) for r in rs),
            "calculator_fixed_math": sum(
                r.get("model_math_right") is False and bool(r["number_match"]) for r in rs
            ),
        }

    if partial:
        # The right value can come out all the same, from figures that give the same result.
        shown = [r for r in partial if not r["refused"]]
        right = sum(map(right_by_value, shown))
        return {
            "partial": {
                "n": len(partial),
                "refused": len(partial) - len(shown),
                "right_anyway": right,
                "invented_answer": len(shown) - right,
                "invented_shown": sum(r["reason"] is None and not right_by_value(r) for r in shown),
            }
        }
    kinds = sorted({r["kind"] for r in ans})
    return {
        "answer": part(ans) | {k: part([r for r in ans if r["kind"] == k]) for k in kinds},
        "refusal": {
            "n": len(ref),
            "refused_correctly": sum(r["refused"] for r in ref),
            "invented_answer": sum(not r["refused"] for r in ref),
            # Invented answers that would also pass the guardrails (what a user sees).
            "invented_shown": sum(not r["refused"] and r["reason"] is None for r in ref),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--questions",
        choices=("heldout", "heldout-partial"),
        default="heldout",
        help="heldout-partial: the passages hold only a part of the figures",
    )
    args = parser.parse_args()

    settings = get_settings()
    llm = build_llm(settings)
    sources = FixedSources()
    service = AnswerService(
        llm=llm,
        params=DecodingParams.from_settings(settings),
        retriever=sources,
        enforce_output_checks=False,
        answer_format=settings.answer_format,
    )
    path = DATA_DIR / "eval" / args.questions / "questions.jsonl"
    with path.open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    questions = questions[: args.limit] if args.limit else questions
    out_dir = DATA_DIR / "eval" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Evaluating {llm.name} on {len(questions)} held-out questions -> {out_dir}")

    rows: list[dict[str, Any]] = []
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for i, q in enumerate(questions, start=1):
            sources.chunks = q["chunks"]
            res = service.answer(AskRequest(question=q["question"]))
            refused = res.reason in REFUSED
            row = {
                **{k: q[k] for k in ("id", "ticker", "key", "kind", "expected", "gold")},
                "question": q["question"],
                "prediction": res.answer,
                "reason": res.reason,
                "refused": refused,
                "latency_ms": res.latency_ms,
                # Show-your-work: did the calculator compute this answer, and was
                # the model's own arithmetic right before the calculator replaced it?
                "calculated": res.calculation is not None,
                "model_math_right": res.calculation.model_was_right if res.calculation else None,
                # Same fields as scripts/evaluate.py, for compare_runs.py.
                "answer_kind": "number" if q["expected"] == "answer" else q["expected"],
                "number_match": (
                    bool(number_match(final_answer(res.answer), q["gold"])) and not refused
                    if q["expected"] == "answer"
                    else None
                ),
            }
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if i % 25 == 0:
                print(f"[{i}/{len(questions)}]")

    summary = {
        "run_name": args.run_name,
        "model": llm.name,
        "prompt_format": settings.prompt_format,
        "answer_format": settings.answer_format,
        "avg_latency_s": round(sum(r["latency_ms"] for r in rows) / max(len(rows), 1) / 1000, 2),
        **summarize(rows),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
