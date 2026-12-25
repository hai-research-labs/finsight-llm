"""Side-by-side comparison of models on the same eval runs (the model study).

Each model is a set of runs named ``<model>-<suite>`` under ``data/eval/``:

- ``heldout``    scripts/eval_heldout.py  (623 XBRL questions, 40 unseen companies)
- ``fb-oracle``  scripts/evaluate.py --mode oracle  (FinanceBench, gold pages given)
- ``fb-rag``     scripts/evaluate.py --mode rag     (FinanceBench, our retrieval)
- ``cpu``        scripts/evaluate.py --limit 20 with FINSIGHT_OLLAMA_NUM_GPU=0

Only answers with a plain number count for accuracy (``answer_kind == "number"``),
the same gate as scripts/compare_runs.py. Every model is compared with the
baseline on the questions both answered, with the exact McNemar p-value.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from finsight.checks.calculator import final_answer
from finsight.evals.scoring import mcnemar_p, value_match

SUITES = ("heldout", "fb-oracle", "fb-rag")


def load_predictions(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def right_by_value(row: Mapping[str, Any]) -> bool:
    """The amount is right, whatever its unit (finsight.evals.scoring.value_match)."""
    answer = final_answer(row["prediction"])
    return not row["refused"] and bool(value_match(answer, row["gold"], row["question"]))


def _counts(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    correct = sum(bool(r["number_match"]) for r in rows)
    refused = sum(bool(r["refused"]) and not r["number_match"] for r in rows)
    return {
        "n": n,
        "correct": correct,
        "accuracy": round(correct / n, 3) if n else None,
        "refused": refused,
        "wrong": n - correct - refused,
    }


def suite_stats(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy on number answers; held-out runs also get per-kind and refusal parts."""
    numbers = [r for r in rows if r.get("answer_kind") == "number"]
    out: dict[str, Any] = _counts(numbers)
    if numbers and all(r.keys() >= {"prediction", "gold", "question"} for r in numbers):
        out["correct_by_value"] = sum(map(right_by_value, numbers))
    kinds = sorted({r["kind"] for r in numbers if "kind" in r})
    for k in kinds:
        out[k] = _counts([r for r in numbers if r.get("kind") == k])
    unanswerable = [r for r in rows if r.get("expected") == "refusal"]
    if unanswerable:
        out["unanswerable"] = {
            "n": len(unanswerable),
            "invented_answer": sum(not r["refused"] for r in unanswerable),
        }
    latencies = sorted(r["latency_ms"] for r in rows if r.get("latency_ms") is not None)
    if latencies:
        out["avg_latency_s"] = round(sum(latencies) / len(latencies) / 1000, 2)
        out["p90_latency_s"] = round(latencies[int(0.9 * (len(latencies) - 1))] / 1000, 2)
    return out


def paired(base: Sequence[dict[str, Any]], other: Sequence[dict[str, Any]]) -> dict[str, Any]:
    a = {r["id"]: r for r in base if r.get("answer_kind") == "number"}
    b = {r["id"]: r for r in other if r.get("answer_kind") == "number"}
    ids = a.keys() & b.keys()
    only_base = sum(bool(a[i]["number_match"]) and not b[i]["number_match"] for i in ids)
    only_other = sum(bool(b[i]["number_match"]) and not a[i]["number_match"] for i in ids)
    return {
        "n": len(ids),
        "only_baseline": only_base,
        "only_model": only_other,
        "mcnemar_p": round(mcnemar_p(only_base, only_other), 4),
    }


def compare(eval_dir: Path, models: Sequence[str]) -> dict[str, Any]:
    """Stats for every ``<model>-<suite>`` run that exists; models[0] is the baseline."""
    baseline = models[0]
    result: dict[str, Any] = {"baseline": baseline, "models": {}}
    for model in models:
        entry: dict[str, Any] = {}
        for suite in (*SUITES, "cpu"):
            path = eval_dir / f"{model}-{suite}" / "predictions.jsonl"
            if not path.exists():
                continue
            rows = load_predictions(path)
            stats = suite_stats(rows)
            base_path = eval_dir / f"{baseline}-{suite}" / "predictions.jsonl"
            if model != baseline and suite != "cpu" and base_path.exists():
                stats["vs_baseline"] = paired(load_predictions(base_path), rows)
            entry[suite] = stats
        result["models"][model] = entry
    return result


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def to_markdown(result: dict[str, Any]) -> str:
    """One table per suite, plus CPU latency; ready for the website and the log."""
    lines: list[str] = []
    titles = {
        "heldout": "Held-out XBRL test (number answers)",
        "fb-oracle": "FinanceBench, gold pages given (number answers)",
        "fb-rag": "FinanceBench, our retrieval (number answers)",
    }
    for suite in SUITES:
        rows = [(m, e[suite]) for m, e in result["models"].items() if suite in e]
        if not rows:
            continue
        lines += [f"### {titles[suite]}", ""]
        extra = suite == "heldout"
        head = (
            "| model | correct | wrong | refused | accuracy | multi-step | invented | vs baseline |"
        )
        lines += [
            head if extra else "| model | correct | wrong | refused | accuracy | vs baseline |"
        ]
        lines += ["|" + "---|" * (8 if extra else 6)]
        for m, s in rows:
            vs = s.get("vs_baseline")
            vs_txt = (
                f"+{vs['only_model']} / -{vs['only_baseline']} (p={vs['mcnemar_p']:.3f})"
                if vs
                else "baseline"
            )
            cells = [m, f"{s['correct']}/{s['n']}", s["wrong"], s["refused"], _pct(s["accuracy"])]
            if extra:
                multi = s.get("multi")
                inv = s.get("unanswerable")
                cells += [
                    f"{multi['correct']}/{multi['n']}" if multi else "-",
                    f"{inv['invented_answer']}/{inv['n']}" if inv else "-",
                ]
            cells.append(vs_txt)
            lines.append("| " + " | ".join(str(c) for c in cells) + " |")
        lines.append("")
    cpu = [(m, e["cpu"]) for m, e in result["models"].items() if "cpu" in e]
    if cpu:
        lines += ["### CPU latency (20 FinanceBench questions, GPU off)", ""]
        lines += ["| model | avg seconds | p90 seconds |", "|---|---|---|"]
        lines += [f"| {m} | {s.get('avg_latency_s')} | {s.get('p90_latency_s')} |" for m, s in cpu]
        lines.append("")
    return "\n".join(lines)
