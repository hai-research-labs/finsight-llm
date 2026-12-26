from __future__ import annotations

import threading
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from finsight.api import build_retriever, create_app
from finsight.config import Settings
from finsight.llm import DecodingParams, FakeLLM, Generation
from finsight.prompts import Message
from finsight.service import NoRetriever

CTX = "Total net sales were $383,285 million in 2023."


@pytest.fixture
def client() -> Iterator[TestClient]:
    # An explicit retriever keeps the tests independent of any library built in data/.
    settings = Settings(backend="fake", rate_limit_per_minute=3)
    app = create_app(settings, llm=FakeLLM(), retriever=NoRetriever())
    with TestClient(app) as c:
        yield c


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert 0 <= r.json()["disk_used_pct"] <= 100
    assert r.json()["model"] == "fake"
    assert r.json()["commit"] == "dev"


def test_health_reports_what_uses_the_disk(tmp_path: Path) -> None:
    report = tmp_path / "disk.json"
    settings = Settings(backend="fake", disk_report_file=report)
    app = create_app(settings, llm=FakeLLM(), retriever=NoRetriever())
    with TestClient(app) as c:
        assert c.get("/health").json()["disk_report"] is None  # not measured yet
        report.write_text('{"measured_at": "2026-12-24T18:00:00Z", "mb": {"images": 9000}}')
        assert c.get("/health").json()["disk_report"]["mb"] == {"images": 9000}
        report.write_text('{"mb": {"ima')  # half-written
        assert c.get("/health").json()["disk_report"] is None


def test_index_serves_chat_page_with_security_headers(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "finWren" in r.text
    assert r.headers["X-Frame-Options"] == "DENY"
    assert "default-src 'self'" in r.headers["Content-Security-Policy"]


def test_info_pages_and_stylesheet_are_served(client: TestClient) -> None:
    for path in ("/architecture", "/development", "/integrations", "/performance"):
        r = client.get(path)
        assert r.status_code == 200
        assert 'href="/site.css"' in r.text
    for old, new in [
        ("/how-it-works", "/architecture"),
        ("/story", "/development"),
        ("/connect", "/integrations"),
        ("/use-from-claude", "/integrations"),
        ("/status", "/performance"),
    ]:
        r = client.get(old, follow_redirects=False)
        assert (r.status_code, r.headers["location"]) == (301, new)
    css = client.get("/site.css")
    assert css.status_code == 200
    assert css.headers["content-type"].startswith("text/css")


class StuckLLM(FakeLLM):
    """Answers only when told to, and records how many answers run at once."""

    def __init__(self) -> None:
        super().__init__()
        self.finish = threading.Event()
        self.entered = 0
        self.running = 0
        self.most_at_once = 0

    def generate(self, messages: Sequence[Message], params: DecodingParams) -> Generation:
        self.entered += 1
        self.running += 1
        self.most_at_once = max(self.most_at_once, self.running)
        try:
            assert self.finish.wait(timeout=30)
            return super().generate(messages, params)
        finally:
            self.running -= 1


def test_a_timed_out_answer_keeps_its_slot_until_the_model_is_done() -> None:
    llm = StuckLLM()
    settings = Settings(
        backend="fake", request_timeout_s=0.5, max_concurrent_generations=1, max_queued_requests=1
    )
    app = create_app(settings, llm=llm, retriever=NoRetriever())
    first = {"question": "What were net sales in 2023?", "context": CTX}
    second = {"question": "What were total net sales in 2023?", "context": CTX}
    replies: list[int] = []
    with TestClient(app) as c:
        assert c.post("/ask", json=first).status_code == 504
        # The model still works on the first question, so the second one must wait.
        waiting = threading.Thread(
            target=lambda: replies.append(c.post("/ask", json=second).status_code)
        )
        waiting.start()
        waiting.join(timeout=0.5)
        assert waiting.is_alive() and llm.entered == 1
        # Both count towards the queue: a third question is turned away.
        assert c.post("/ask", json={**second, "question": "Sales in 2023?"}).status_code == 503
        llm.finish.set()
        waiting.join(timeout=10)
        assert replies == [200] and llm.most_at_once == 1
        # The slot is free again, and the late answer was stored.
        late = c.post("/ask", json=first)
        assert late.status_code == 200 and late.json()["cached"]


class FailsLate(StuckLLM):
    """Fails the first time, after the request has timed out, then answers."""

    def generate(self, messages: Sequence[Message], params: DecodingParams) -> Generation:
        answer = super().generate(messages, params)
        if self.entered == 1:
            raise ConnectionError("model server down")
        return answer


def test_work_that_fails_after_the_timeout_frees_the_slot() -> None:
    llm = FailsLate()
    settings = Settings(
        backend="fake",
        request_timeout_s=0.5,
        max_concurrent_generations=1,
        max_queued_requests=0,
        rate_limit_per_minute=200,
    )
    app = create_app(settings, llm=llm, retriever=NoRetriever())
    ask = {"question": "What were net sales in 2023?", "context": CTX}
    with TestClient(app) as c:
        assert c.post("/ask", json=ask).status_code == 504
        assert c.post("/ask", json=ask).status_code == 503  # the only place is still taken
        llm.finish.set()
        for _ in range(100):
            if (status := c.post("/ask", json=ask).status_code) != 503:
                break
            time.sleep(0.02)
        assert status == 200


def test_ask_returns_contract(client: TestClient) -> None:
    r = client.post("/ask", json={"question": "What were net sales in 2023?", "context": CTX})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {
        "answer",
        "citations",
        "refused",
        "reason",
        "from_sec",
        "verification",
        "model",
        "request_id",
        "latency_ms",
        "calculation",
        "cached",
        "trace",
        "series",
        "interpreted",
        "carried",
        "suggestions",
    }
    assert body["refused"] is False
    # The trace says what happened, in order, without span-only attributes.
    names = [s["name"] for s in body["trace"]["steps"]]
    assert names == ["input checks", "search", "topic check", "model", "answer checks"]
    assert all("attributes" not in s for s in body["trace"]["steps"])


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "Hi"},  # too short
        {"question": "x" * 1001},  # too long
        {"question": "What was revenue?", "context": "x" * 12_001},
        {"question": "What was revenue?", "filters": {"ticker": "AAPL; DROP"}},
        {},
    ],
)
def test_invalid_requests_are_422(client: TestClient, payload: dict[str, object]) -> None:
    assert client.post("/ask", json=payload).status_code == 422


def test_rate_limit(client: TestClient) -> None:
    payload = {"question": "What were net sales in 2023?", "context": CTX}
    codes = [client.post("/ask", json=payload).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def test_build_retriever_without_library_uses_pasted_context_only(tmp_path: Path) -> None:
    assert isinstance(build_retriever(Settings(library_dir=tmp_path)), NoRetriever)


def test_backend_failure_is_a_503_not_a_500() -> None:
    class DownLLM(FakeLLM):
        def generate(self, messages: Sequence[Message], params: DecodingParams) -> Generation:
            raise ConnectionError("model server down")

    settings = Settings(backend="fake")
    app = create_app(settings, llm=DownLLM(), retriever=NoRetriever())
    with TestClient(app) as c:
        r = c.post("/ask", json={"question": "What were total net sales?", "context": CTX})
    assert r.status_code == 503
    assert "unavailable" in r.json()["detail"]


def test_ask_stream_reports_steps_then_the_checked_answer(client: TestClient) -> None:
    import json

    r = client.post(
        "/ask/stream", json={"question": "What were net sales in 2023?", "context": CTX}
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/x-ndjson")
    lines = [json.loads(line) for line in r.text.splitlines() if line]
    assert [m["step"] for m in lines[:-1]] == ["search", "generate", "verify"]
    result = lines[-1]["result"]
    assert result["refused"] is False and "[Source 1]" in result["answer"]


def test_ask_stream_is_rate_limited_like_ask(client: TestClient) -> None:
    body = {"question": "What were net sales in 2023?", "context": CTX}
    codes = [client.post("/ask/stream", json=body).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def test_ask_stream_reports_model_failure() -> None:
    import json

    class Broken(FakeLLM):
        def generate(self, messages: Sequence[Message], params: DecodingParams) -> Generation:
            raise RuntimeError("llama server down")

    app = create_app(Settings(backend="fake"), llm=Broken(), retriever=NoRetriever())
    with TestClient(app) as c:
        r = c.post("/ask/stream", json={"question": "What were net sales?", "context": CTX})
    last = json.loads(r.text.splitlines()[-1])
    assert last["status"] == 503 and "unavailable" in last["error"]


def test_stats_count_answers(client: TestClient) -> None:
    before = client.get("/stats").json()
    client.post("/ask", json={"question": "Should I buy Apple stock?"})
    after = client.get("/stats").json()
    assert after["questions"] == before["questions"] + 1
    assert after["declined_by_reason"].get("investment_advice", 0) == (
        before["declined_by_reason"].get("investment_advice", 0) + 1
    )
    assert "latency_ms" in after
