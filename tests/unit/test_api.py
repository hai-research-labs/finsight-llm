from __future__ import annotations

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
    assert r.json()["model"] == "fake"
    assert r.json()["commit"] == "dev"


def test_index_serves_chat_page_with_security_headers(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "finsight-llm" in r.text
    assert r.headers["X-Frame-Options"] == "DENY"
    assert "default-src 'self'" in r.headers["Content-Security-Policy"]


def test_ask_returns_contract(client: TestClient) -> None:
    r = client.post("/ask", json={"question": "What were net sales in 2023?", "context": CTX})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {
        "answer",
        "citations",
        "refused",
        "reason",
        "model",
        "request_id",
        "latency_ms",
        "calculation",
        "cached",
    }
    assert body["refused"] is False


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
