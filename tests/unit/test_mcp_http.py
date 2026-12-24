"""The public MCP endpoint at /mcp: same answers and limits as /ask."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from finsight.api import create_app
from finsight.config import Settings
from finsight.llm import FakeLLM
from finsight.schemas import Filters
from finsight.service import Passage

HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
PASSAGE = "Apple total net sales were $383,285 million in fiscal 2023."


class OnePassage:
    def retrieve(self, question: str, filters: Filters | None) -> list[Passage]:
        return [Passage(PASSAGE, "Apple 10-K FY2023, Item 8")]


@pytest.fixture
def client() -> Iterator[TestClient]:
    settings = Settings(backend="fake", rate_limit_per_minute=2)
    app = create_app(settings, llm=FakeLLM(), retriever=OnePassage())
    with TestClient(app) as c:
        yield c


def rpc(client: TestClient, method: str, params: dict[str, Any] | None = None) -> Any:
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    r = client.post("/mcp", headers=HEADERS, content=json.dumps(body))
    assert r.status_code == 200, r.text
    return r.json()


def call(client: TestClient, tool: str, **arguments: Any) -> dict[str, Any]:
    reply = rpc(client, "tools/call", {"name": tool, "arguments": arguments})
    result: dict[str, Any] = reply["result"]
    return result


def test_lists_the_three_tools(client: TestClient) -> None:
    tools = {t["name"] for t in rpc(client, "tools/list")["result"]["tools"]}
    assert tools == {"ask_10k", "search_filings", "list_library"}


def test_ask_10k_answers_like_the_chat_page(client: TestClient) -> None:
    result = call(client, "ask_10k", question="What were Apple's total net sales in 2023?")
    assert not result.get("isError")
    answer = result["structuredContent"]
    assert answer["refused"] is False
    assert "383,285" in answer["answer"]


def test_ask_10k_shares_the_rate_limit_with_ask(client: TestClient) -> None:
    client.post("/ask", json={"question": "What were Apple's total net sales in 2023?"})
    call(client, "ask_10k", question="What were Apple's net sales in fiscal 2023?")
    result = call(client, "ask_10k", question="Apple net sales 2023?")
    assert result.get("isError") is True
    assert "Too many requests" in json.dumps(result)


def test_can_be_turned_off() -> None:
    settings = Settings(backend="fake", mcp_http=False)
    app = create_app(settings, llm=FakeLLM(), retriever=OnePassage())
    with TestClient(app) as c:
        r = c.post("/mcp", headers=HEADERS, content="{}")
        assert r.status_code in (404, 405)
