"""Live metrics: outcome counts and step latencies, without question text."""

from __future__ import annotations

import pytest

from finsight.ops.metrics import Metrics, percentile
from finsight.schemas import AskResponse, CalculationInfo, Trace, TraceStep


def response(
    *,
    refused: bool = False,
    reason: str | None = None,
    cached: bool = False,
    ms: int = 20_000,
    model_ms: int = 18_000,
    calculation: CalculationInfo | None = None,
) -> AskResponse:
    model = TraceStep(name="model", ms=model_ms, detail="")
    model.attributes["llm.token_count.prompt"] = 2_700
    steps = [TraceStep(name="search", ms=30, detail=""), model]
    return AskResponse(
        answer="secret question text never counted",
        citations=[],
        refused=refused,
        reason=reason,
        model="fake",
        request_id="x",
        latency_ms=ms,
        cached=cached,
        calculation=calculation,
        trace=Trace(steps=[] if cached else steps, total_ms=ms),
    )


def test_percentile_nearest_rank() -> None:
    assert percentile([], 50) is None
    assert percentile([5], 95) == 5
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 95


def test_summary_counts_and_latencies() -> None:
    m = Metrics()
    m.record(response(ms=10_000, model_ms=9_000))
    m.record(response(ms=30_000, model_ms=27_000))
    m.record(response(cached=True, ms=4))
    m.record(response(refused=True, reason="no_sources", ms=200))
    m.record(response(refused=True, reason="ungrounded_numbers"))
    m.record_failure("failed")
    m.record_failure("rate_limited")
    s = m.summary()
    assert (s["questions"], s["answered"], s["declined"]) == (7, 3, 2)
    assert (s["failed"], s["rate_limited"], s["busy"]) == (1, 1, 0)
    assert s["stored_answers"] == 1
    assert s["declined_by_reason"] == {"no_sources": 1, "ungrounded_numbers": 1}
    assert s["blocked_by_checks"] == 1
    lat = s["latency_ms"]
    assert lat["stored_answer"] == {"n": 1, "p50": 4, "p95": 4}
    assert lat["new_answer"]["n"] == 4  # stored answers are kept apart
    assert lat["model"]["p95"] == 27_000
    assert s["model_reading_tokens_per_s"] == 150  # 2,700 tokens / 18 s
    assert "secret" not in str(s)


def test_corrected_calculations_are_counted() -> None:
    m = Metrics()
    calc = CalculationInfo(
        inputs={"A": "$10 million [Source 1]"},
        formula="A * 2",
        result="$20 million",
        model_answer="$21 million",
        model_was_right=False,
    )
    m.record(response(calculation=calc))
    s = m.summary()
    assert (s["calculations"], s["calculations_corrected"]) == (1, 1)


def test_latency_window_keeps_the_most_recent() -> None:
    m = Metrics(window=2)
    for ms in (100, 200, 300):
        m.record(response(ms=ms))
    assert m.summary()["latency_ms"]["new_answer"] == {"n": 2, "p50": 200, "p95": 300}
    assert m.summary()["answered"] == 3


def test_unknown_failure_kind_is_rejected() -> None:
    with pytest.raises(ValueError):
        Metrics().record_failure("weird")


def test_all_visitor_totals_survive_a_restart(tmp_path) -> None:  # type: ignore[no-untyped-def]
    state = tmp_path / "metrics.json"
    first = Metrics(state_file=state)
    first.record(response())
    first.record(response(refused=True, reason="model_refused"))
    first.record_failure("busy")
    since = first.summary()["all_visitors"]["since"]

    second = Metrics(state_file=state)  # e.g. a new release
    second.record(response())
    s = second.summary()
    assert s["questions"] == 1  # since this start
    total = s["all_visitors"]
    assert (total["questions"], total["answered"], total["declined"], total["busy"]) == (4, 2, 1, 1)
    assert total["declined_by_reason"] == {"model_refused": 1}
    assert total["since"] == since


def test_unreadable_state_starts_new_totals(tmp_path) -> None:  # type: ignore[no-untyped-def]
    state = tmp_path / "metrics.json"
    state.write_text("not json", encoding="utf-8")
    m = Metrics(state_file=state)
    m.record(response())
    assert m.summary()["all_visitors"]["questions"] == 1
