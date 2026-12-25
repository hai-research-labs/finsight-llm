"""Traces: what happened inside one answer, step by step.

Every answer carries a `Trace` (steps with timings, the passages found and
their similarity, the checks): the chat page shows it under "How this answer
was made", so a visitor can see why an answer was given or declined.

The same steps are also sent as OpenTelemetry spans when
FINSIGHT_OTEL_ENDPOINT is set, for example to a self-hosted Arize Phoenix
(`http://phoenix:6006/v1/traces`), where every request can be inspected.
Span attributes follow the OpenInference conventions (span kinds CHAIN,
RETRIEVER and LLM, retrieval.documents.*, llm.token_count.*), which Phoenix
displays as a retrieval-augmented generation trace.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from finsight.ops import identity
from finsight.schemas import Trace, TracePassage, TraceStep

log = logging.getLogger(__name__)

_tracer: Any = None  # an OpenTelemetry Tracer once setup_otel() succeeded


def setup_otel(endpoint: str, service_name: str = "finsight", version: str = "") -> bool:
    """Export spans over OTLP/HTTP to `endpoint`. Returns False (and logs why)
    if OpenTelemetry is not installed; the app then runs without export."""
    global _tracer
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        log.warning("FINSIGHT_OTEL_ENDPOINT is set but opentelemetry is not installed")
        return False
    provider = TracerProvider(
        resource=Resource.create(
            {
                "service.name": service_name,
                "service.version": version,
                # Phoenix files traces under this project instead of "default".
                "openinference.project.name": service_name,
            }
        )
    )
    # Batched and sent in the background: a slow or absent collector never delays answers.
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer("finsight")
    log.info("OpenTelemetry traces -> %s", endpoint)
    return True


class Tracer:
    """Collects the steps of one answer, and mirrors them as OTel spans."""

    def __init__(self, question: str) -> None:
        self.steps: list[TraceStep] = []
        self.passages: list[TracePassage] = []
        self._start = time.perf_counter()
        # Span times come from the high-resolution counter, anchored once to the
        # wall clock. OpenTelemetry's default, time.time_ns(), advances in ~16 ms
        # ticks on Windows, so fast steps got equal start times and Phoenix
        # listed them out of order (search before input checks).
        self._wall_ns = time.time_ns()
        self._perf_ns = time.perf_counter_ns()
        # Spans are parented explicitly, never made "current": a request that
        # fails half-way cannot leave its context attached to a worker thread.
        self._root: Any = None
        self._ctx: Any = None
        if _tracer is not None:
            from opentelemetry.trace import set_span_in_context

            self._root = _tracer.start_span("answer", start_time=self._now_ns())
            self._root.set_attribute("openinference.span.kind", "CHAIN")
            self._root.set_attribute("input.value", question)
            tenant = identity.current.get()
            if tenant is not None:  # so one visitor's traces can be found and deleted
                self._root.set_attribute("user.id", tenant.user_id)
                self._root.set_attribute("finsight.tenant_id", tenant.tenant_id)
            self._ctx = set_span_in_context(self._root)

    def _now_ns(self) -> int:
        return self._wall_ns + (time.perf_counter_ns() - self._perf_ns)

    @contextmanager
    def step(self, name: str, kind: str = "CHAIN") -> Iterator[TraceStep]:
        """Time a step. The body fills in `detail`, `ok` and `attributes`."""
        record = TraceStep(name=name, ms=0, detail="")
        span = (
            _tracer.start_span(name, context=self._ctx, start_time=self._now_ns())
            if self._root is not None
            else None
        )
        start = time.perf_counter()
        try:
            yield record
        finally:
            record.ms = int((time.perf_counter() - start) * 1000)
            self.steps.append(record)
            if span is not None:
                span.set_attribute("openinference.span.kind", kind)
                span.set_attribute("finsight.detail", record.detail)
                if record.ok is not None:
                    span.set_attribute("finsight.ok", record.ok)
                for key, value in record.attributes.items():
                    span.set_attribute(key, value)
                span.end(end_time=self._now_ns())

    def finish(self, answer: str, refused: bool, reason: str | None) -> Trace:
        if self._root is not None:
            self._root.set_attribute("output.value", answer)
            self._root.set_attribute("finsight.refused", refused)
            if reason:
                self._root.set_attribute("finsight.reason", reason)
            self._root.end(end_time=self._now_ns())
            self._root = None
        return Trace(
            steps=list(self.steps),
            passages=list(self.passages),
            total_ms=int((time.perf_counter() - self._start) * 1000),
        )
