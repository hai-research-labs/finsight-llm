"""The published experiments: what goes out, what stays, and the counts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from finsight.evals import experiments
from finsight.evals.experiments import SUITES, build, load_registry, loss_rows, private_text
from finsight.paths import PROJECT_ROOT

REGISTRY = """
[[experiment]]
id = "reading"
suite = "{suite}"
runs = ["before", "after"]
compare = [["before", "after"]]
training = ["tuned"]
"""


def answer(number: int, right: bool, text: str = "$1 million") -> dict[str, Any]:
    return {
        "id": f"q{number}",
        "company": "3M",
        "question": "What was capex?",
        "gold": "$1577.00",
        "prediction": text,
        "answer_kind": "number",
        "refused": False,
        "number_match": right,
    }


def make(tmp_path: Path, suite: str = "financebench", text: str = "$1 million") -> Path:
    (tmp_path / "experiments.toml").write_text(REGISTRY.format(suite=suite), "utf-8")
    for run, right in (("before", False), ("after", True)):
        folder = tmp_path / "eval" / run
        folder.mkdir(parents=True)
        rows = [answer(1, right, text), answer(2, True)]
        lines = "".join(json.dumps(r) + "\n" for r in rows)
        (folder / "predictions.jsonl").write_text(lines, "utf-8")
        settings = {"model": "m", "index": {"library_dir": "C:\\Users\\someone\\x", "chunks": 3}}
        (folder / "summary.json").write_text(json.dumps(settings), "utf-8")
    log = {
        "config": {"lr": 1, "ollama_url": "http://localhost"},
        "train_examples": 9,
        "val_examples": 2,
        "train_loss": 0.1,
        "eval_loss": 0.2,
        "minutes": 5,
        "log_history": [
            {"step": 10, "epoch": 1, "loss": 0.5},
            {"step": 10, "epoch": 1, "eval_loss": 0.4},
            {"step": 10, "epoch": 1, "train_runtime": 60},
        ],
    }
    (tmp_path / "runs" / "tuned").mkdir(parents=True)
    (tmp_path / "runs" / "tuned" / "run_log.json").write_text(json.dumps(log), "utf-8")
    (tmp_path / "train.jsonl").write_text("{}\n{}\n", "utf-8")
    return tmp_path


def run_build(root: Path) -> tuple[Path, dict[str, Any]]:
    out = root / "out"
    inputs = {"training data": root / "train.jsonl"}
    toml = root / "experiments.toml"
    return out, build(toml, root / "eval", root / "runs", inputs, out, "# Card\n")


def test_financebench_text_and_local_paths_stay_out(tmp_path: Path) -> None:
    out, _ = run_build(make(tmp_path))
    row = json.loads((out / "runs/after/predictions.jsonl").read_text("utf-8").splitlines()[0])
    assert row["id"] == "q1" and row["prediction"] == "$1 million"
    assert not row.keys() & {"question", "gold", "company"}
    settings = json.loads((out / "runs/after/summary.json").read_text("utf-8"))
    assert settings == {"model": "m", "index": {"chunks": 3}}
    assert "localhost" not in (out / "training/tuned/run_log.json").read_text("utf-8")


def test_our_own_questions_are_published(tmp_path: Path) -> None:
    out, _ = run_build(make(tmp_path, suite="heldout"))
    row = json.loads((out / "runs/after/predictions.jsonl").read_text("utf-8").splitlines()[0])
    assert row["question"] == "What was capex?" and row["gold"] == "$1577.00"


def test_counts_come_from_the_answers(tmp_path: Path) -> None:
    out, manifest = run_build(make(tmp_path))
    [experiment] = json.loads((out / "experiments.json").read_text("utf-8"))
    assert experiment["results"]["before"]["correct"] == 1
    assert experiment["results"]["after"]["correct"] == 2
    assert experiment["compared"][0]["only_after_right"] == 1
    assert experiment["training"]["tuned"]["minutes"] == 5
    path = out / "runs/after/predictions.jsonl"
    listed = manifest["files"]["runs/after/predictions.jsonl"]
    assert listed == {"rows": 2, "bytes": path.stat().st_size, "sha256": experiments.checksum(path)}
    assert manifest["inputs_not_published"]["training data"]["rows"] == 2
    assert "README.md" in manifest["files"]


@pytest.mark.parametrize(
    "text", ["see C:\\Users\\someone\\file", "/home/someone/x", "hf_" + "a" * 30, "a.b@mail.com"]
)
def test_private_text_stops_the_build(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValueError, match="private text"):
        run_build(make(tmp_path, text=text))


def test_usual_answers_are_not_private() -> None:
    assert private_text("Revenue, FY2022: $1,577 million [Source 1] @ 3.5% a/b") is None


def test_loss_rows_join_training_and_validation_loss() -> None:
    log: list[dict[str, Any]] = [
        {"step": 20, "epoch": 2, "loss": 0.1},
        {"step": 10, "epoch": 1, "loss": 0.5},
        {"step": 20, "epoch": 2, "eval_loss": 0.2},
        {"step": 21, "epoch": 2, "train_runtime": 60},
    ]
    assert [(r["step"], r.get("loss"), r.get("eval_loss")) for r in loss_rows(log)] == [
        (10, 0.5, None),
        (20, 0.1, 0.2),
    ]


def test_the_registry_is_complete() -> None:
    listed = load_registry(PROJECT_ROOT / "docs" / "experiments.toml")
    assert len({e["id"] for e in listed}) == len(listed)
    for e in listed:
        assert e["suite"] in SUITES and (PROJECT_ROOT / e["script"]).exists()
        assert all(run in e["runs"] for pair in e.get("compare", []) for run in pair)
        assert all(e[k] for k in ("title", "question", "result", "decision", "date"))
        assert isinstance(e["kept"], bool)
