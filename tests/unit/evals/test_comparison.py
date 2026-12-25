import json
from pathlib import Path

from finsight.evals.comparison import compare, suite_stats, to_markdown


def _row(i: int, ok: bool, refused: bool = False, **kw: object) -> dict[str, object]:
    return {
        "id": str(i),
        "answer_kind": "number",
        "number_match": ok,
        "refused": refused,
        "latency_ms": 1000 * (i + 1),
        **kw,
    }


def _write(d: Path, rows: list[dict[str, object]]) -> None:
    d.mkdir(parents=True)
    (d / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows))


def test_suite_stats_counts_wrong_refused_and_invented() -> None:
    rows = [
        _row(0, True, kind="multi", expected="answer"),
        _row(1, False, kind="multi", expected="answer"),
        _row(2, False, refused=True, kind="lookup", expected="answer"),
        {
            "id": "3",
            "answer_kind": "refusal",
            "expected": "refusal",
            "refused": False,
            "number_match": None,
            "latency_ms": 500,
        },
    ]
    s = suite_stats(rows)
    assert (s["n"], s["correct"], s["wrong"], s["refused"]) == (3, 1, 1, 1)
    assert s["multi"]["correct"] == 1 and s["multi"]["n"] == 2
    assert s["unanswerable"] == {"n": 1, "invented_answer": 1}


def test_compare_pairs_each_model_with_the_baseline(tmp_path: Path) -> None:
    _write(tmp_path / "a-fb-oracle", [_row(0, True), _row(1, True), _row(2, False)])
    _write(tmp_path / "b-fb-oracle", [_row(0, False), _row(1, True), _row(2, True)])
    _write(tmp_path / "b-cpu", [_row(0, True)])
    result = compare(tmp_path, ["a", "b"])
    vs = result["models"]["b"]["fb-oracle"]["vs_baseline"]
    assert (vs["n"], vs["only_baseline"], vs["only_model"]) == (3, 1, 1)
    assert "vs_baseline" not in result["models"]["a"]["fb-oracle"]
    md = to_markdown(result)
    assert "| b | 2/3 |" in md and "CPU latency" in md
