"""The steps of an answer reach a trace collector over HTTP, as they reach Phoenix."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from opentelemetry import trace

from finsight.llm import FakeLLM
from finsight.ops import tracing
from finsight.schemas import AskRequest
from finsight.service import AnswerService


@pytest.fixture
def collector() -> Iterator[tuple[str, list[tuple[str, bytes]]]]:
    received: list[tuple[str, bytes]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, body))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1/traces", received
    server.shutdown()
    tracing._tracer = None


def test_an_answer_is_sent_to_the_collector(
    collector: tuple[str, list[tuple[str, bytes]]],
) -> None:
    endpoint, received = collector
    assert tracing.setup_otel(endpoint, service_name="finwren-test", version="1")
    AnswerService(FakeLLM()).answer(AskRequest(question="Should I buy Apple stock?"))
    trace.get_tracer_provider().force_flush()  # type: ignore[attr-defined]
    [(path, body)] = received
    assert path == "/v1/traces"
    for word in (b"finwren-test", b"input checks", b"Should I buy Apple stock?"):
        assert word in body
