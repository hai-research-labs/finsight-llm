"""Collect the saved test runs into a folder that anyone may download.

``docs/experiments.toml`` lists the experiments. For each run this copies the answer to every
question and its settings, computes the counts from those answers, and compares runs
question by question. For each training run it copies the log and writes the
loss as a table. A checksum is kept for every file.

FinanceBench may not be passed on for commercial use, so only its question ids go out, with
our answers and scores. Private paths and keys stop the build.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from finsight.evals.comparison import load_predictions, paired, suite_stats
from finsight.evals.scoring import mcnemar_p

# Suite -> (file with one row per question, file with the settings).
SUITES = {
    "heldout": ("predictions.jsonl", "summary.json"),
    "financebench": ("predictions.jsonl", "summary.json"),
    "wording": ("predictions.jsonl", "summary.json"),
    "pages": ("retrieval.jsonl", "retrieval_summary.json"),
    "search": ("rows.jsonl", "summary.json"),
}
# Columns taken from FinanceBench's own files.
_NOT_OURS = {"question", "gold", "company", "question_type", "target"}
_FINANCEBENCH = {"financebench", "pages"}
# Settings that say something about the computer only.
_LOCAL = {"library_dir", "health", "ollama_url"}
_PRIVATE = re.compile(
    r"[A-Za-z]:\\\\?Users|/home/\w|/Users/\w|\bhf_[A-Za-z0-9]{20}|\bsk-[A-Za-z0-9]{16}"
    r"|\bAKIA[A-Z0-9]{12}|[\w.+-]+@[\w-]+\.(?:com|org|net|ca)\b"
)


def load_registry(path: Path) -> list[dict[str, Any]]:
    with path.open("rb") as f:
        experiments: list[dict[str, Any]] = tomllib.load(f)["experiment"]
    return experiments


def public_row(row: Mapping[str, Any], suite: str) -> dict[str, Any]:
    hidden = _NOT_OURS if suite in _FINANCEBENCH else set()
    return {k: without_local(v) for k, v in row.items() if k not in hidden}


def without_local(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: without_local(v) for k, v in value.items() if k not in _LOCAL}
    if isinstance(value, float) and math.isnan(value):
        return None  # NaN is not valid JSON
    return [without_local(v) for v in value] if isinstance(value, list) else value


def private_text(text: str) -> str | None:
    """The first private path, key or address in a text, or None."""
    found = _PRIVATE.search(text)
    return found[0] if found else None


def _scored(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Runs before 2026-12-20 did not separate plain numbers from yes/no questions and
    explanations: all their questions with a number in the reference count as numbers."""
    if any(r.get("answer_kind") for r in rows):
        return list(rows)
    return [{**r, "answer_kind": "number"} for r in rows if r.get("number_match") is not None]


def run_stats(suite: str, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The counts of one run, from its rows."""
    if suite == "pages":
        found = [r["rank"] for r in rows if r.get("rank")]
        return {"n": len(rows), "page_in_top_4": sum(rank <= 4 for rank in found)}
    if suite == "wording":
        right = [r for r in rows if r["outcome"] == "right"]
        wordings = sorted({r["wording"] for r in rows})
        return {
            "n": len(rows),
            "correct": len(right),
            "by_wording": {w: sum(r["wording"] == w for r in right) for w in wordings},
        }
    old = not any(r.get("answer_kind") for r in rows)
    scored = "every question with a number in its reference" if old else "plain number answers"
    return {"scored": scored, **suite_stats(_scored(rows))}


def _difference(
    before: Sequence[dict[str, Any]], after: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """How many questions only one of two runs answers right, and the exact McNemar p."""
    result = paired(_scored(before), _scored(after))
    return {
        "questions": result["n"],
        "only_before_right": result["only_baseline"],
        "only_after_right": result["only_model"],
        "p": float(f"{mcnemar_p(result['only_baseline'], result['only_model']):.2g}"),
    }


def search_stats(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per setting and wording: questions with every number of the answer in the top 4,
    among those whose numbers are printed in the report."""
    out: dict[str, Any] = {}
    for r in rows:
        if not r["in_filing"]:
            continue
        entry = out.setdefault(r["config"], {}).setdefault(r["variant"], {"n": 0, "found": 0})
        entry["n"] += 1
        entry["found"] += bool(r["rank"] and r["rank"] <= 4)
    return out


def loss_rows(log: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Step, training loss and validation loss from a trainer's log."""
    steps: dict[int, dict[str, Any]] = {}
    for entry in log:
        row = steps.setdefault(entry["step"], {"step": entry["step"], "epoch": entry["epoch"]})
        for key in ("loss", "eval_loss", "learning_rate"):
            if key in entry:
                row[key] = entry[key]
    return [steps[s] for s in sorted(steps) if steps[s].keys() & {"loss", "eval_loss"}]


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def describe(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        rows = sum(1 for line in f if line.strip()) if path.suffix == ".jsonl" else None
    out = {"bytes": path.stat().st_size, "sha256": checksum(path)}
    return out if rows is None else {"rows": rows, **out}


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # The same bytes on every system, so that the checksums can be compared.
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        "utf-8",
        newline="\n",
    )


def _copy_run(source: Path, target: Path, suite: str) -> list[dict[str, Any]]:
    rows_file, settings_file = SUITES[suite]
    rows = [public_row(r, suite) for r in load_predictions(source / rows_file)]
    target.mkdir(parents=True, exist_ok=True)
    with (target / rows_file).open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)
    settings = json.loads((source / settings_file).read_text("utf-8"))
    _write(target / "summary.json", without_local(settings))
    return rows


def _copy_training(source: Path, target: Path) -> dict[str, Any]:
    log = json.loads((source / "run_log.json").read_text("utf-8"))
    _write(target / "run_log.json", without_local(log))
    with (target / "loss.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, ["step", "epoch", "loss", "eval_loss", "learning_rate"])
        writer.writeheader()
        writer.writerows(loss_rows(log["log_history"]))
    keys = ("train_examples", "val_examples", "train_loss", "eval_loss", "minutes")
    return {k: log[k] for k in keys}


def build(
    registry: Path,
    eval_dir: Path,
    runs_dir: Path,
    inputs: Mapping[str, Path],
    out: Path,
    card: str,
) -> dict[str, Any]:
    """Write everything to ``out`` (replaced) and return the list of files with checksums.
    ``inputs`` are files that are described by size and checksum but not copied."""
    if out.exists():
        shutil.rmtree(out)
    experiments = []
    rows: dict[str, list[dict[str, Any]]] = {}
    for listed in load_registry(registry):
        suite = listed["suite"]
        results: dict[str, Any] = {}
        for run in listed["runs"]:
            folder = eval_dir / "search" / run if suite == "search" else eval_dir / run
            if run not in rows:
                rows[run] = _copy_run(folder, out / "runs" / run, suite)
            if suite == "search":
                results[run] = search_stats(rows[run])
            else:
                results[run] = run_stats(suite, rows[run])
        compared = [
            {"before": a, "after": b, **_difference(rows[a], rows[b])}
            for a, b in listed.get("compare", [])
        ]
        training = {
            name: _copy_training(runs_dir / name, out / "training" / name)
            for name in listed.get("training", [])
        }
        experiments.append(
            {**listed, "results": results, "compared": compared, "training": training}
        )
    _write(out / "experiments.json", experiments)
    (out / "README.md").write_text(card, "utf-8", newline="\n")
    files = {
        p.relative_to(out).as_posix(): describe(p) for p in sorted(out.rglob("*")) if p.is_file()
    }
    for name in files:
        if found := private_text((out / name).read_text("utf-8")):
            raise ValueError(f"{name} holds private text: {found!r}")
    manifest = {"files": files, "inputs_not_published": {k: describe(p) for k, p in inputs.items()}}
    _write(out / "manifest.json", manifest)
    return manifest
