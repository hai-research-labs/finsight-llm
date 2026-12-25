"""Traces: the steps of an answer, in the response and as OpenTelemetry spans."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from finsight.llm import FakeLLM
from finsight.ops import tracing
from finsight.schemas import AskRequest
from finsight.service import AnswerService, Passage

CTX = "Net sales were $391,035 million in fiscal 2024."


class OneSource:
    def retrieve(self, question: str, filters: object) -> list[Passage]:
        return [Passage(CTX, "AAPL 10-K FY2024, Item 8. Financial Statements", score=0.81)]


def test_trace_of_an_answer() -> None:
    llm = FakeLLM(reply="Net sales were $391,035 million [Source 1].")
    result = AnswerService(llm, retriever=OneSource()).answer(
        AskRequest(question="What were Apple's net sales in fiscal 2024?")
    )
    trace = result.trace
    assert trace is not None and not result.refused
    steps = {s.name: s for s in trace.steps}
    assert steps["search"].detail == "1 passages from AAPL 10-K FY2024"
    assert steps["answer checks"].ok is True
    assert [p.model_dump() for p in trace.passages] == [
        {
            "source": "AAPL 10-K FY2024, Item 8. Financial Statements",
            "similarity": 0.81,
            "cited": True,
        }
    ]


def test_trace_of_a_refusal_says_which_check() -> None:
    result = AnswerService(FakeLLM()).answer(AskRequest(question="Should I buy Apple stock?"))
    assert result.refused and result.trace is not None
    first = result.trace.steps[0]
    assert first.name == "input checks" and first.ok is False
    assert "investment advice" in first.detail


@pytest.fixture
def spans() -> Iterator[InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing._tracer = provider.get_tracer("test")
    yield exporter
    tracing._tracer = None


def test_spans_follow_openinference(spans: InMemorySpanExporter) -> None:
    llm = FakeLLM(reply="Net sales were $391,035 million [Source 1].")
    AnswerService(llm, retriever=OneSource()).answer(
        AskRequest(question="What were Apple's net sales in fiscal 2024?")
    )
    by_name = {s.name: s for s in spans.get_finished_spans()}
    assert set(by_name) == {
        "answer",
        "input checks",
        "search",
        "topic check",
        "model",
        "answer checks",
    }
    root = by_name["answer"]
    assert all(
        s.parent is not None and s.parent.span_id == root.context.span_id
        for n, s in by_name.items()
        if n != "answer"
    )
    search = by_name["search"].attributes or {}
    assert search["openinference.span.kind"] == "RETRIEVER"
    assert search["retrieval.documents.0.document.score"] == 0.81
    assert (by_name["model"].attributes or {})["openinference.span.kind"] == "LLM"
    assert str((root.attributes or {})["output.value"]).startswith("Net sales")


def test_spans_start_in_step_order(spans: InMemorySpanExporter) -> None:
    """Fast steps must not share a start time (coarse clocks, e.g. on Windows)."""
    llm = FakeLLM(reply="Net sales were $391,035 million [Source 1].")
    AnswerService(llm, retriever=OneSource()).answer(
        AskRequest(question="What were Apple's net sales in fiscal 2024?")
    )
    steps = [s for s in spans.get_finished_spans() if s.name != "answer"]
    starts = [s.start_time or 0 for s in sorted(steps, key=lambda s: s.start_time or 0)]
    assert [s.name for s in sorted(steps, key=lambda s: s.start_time or 0)] == [
        "input checks",
        "search",
        "topic check",
        "model",
        "answer checks",
    ]
    assert len(set(starts)) == len(starts)
