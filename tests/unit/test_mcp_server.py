"""The MCP server exposes the same pipeline as the web app, over the MCP protocol."""

from __future__ import annotations

from typing import Any

import anyio
import pytest
from mcp import Client

from finsight import mcp_server
from finsight.llm import FakeLLM
from finsight.rag.index import HybridIndex
from finsight.rag.retriever import LibraryRetriever
from finsight.service import AnswerService
from tests.helpers import CHUNKS, HashEmbedder


@pytest.fixture(autouse=True)
def fake_service(monkeypatch: pytest.MonkeyPatch) -> AnswerService:
    index = HybridIndex.build(CHUNKS, HashEmbedder())
    service = AnswerService(llm=FakeLLM(), retriever=LibraryRetriever(index, min_similarity=0.0))
    monkeypatch.setattr(mcp_server, "get_service", lambda: service)
    return service


def call(tool: str, args: dict[str, Any]) -> Any:
    """Call a tool through a real in-process MCP client; return its structured result."""

    async def run() -> Any:
        async with Client(mcp_server.server) as client:
            result = await client.call_tool(tool, args)
            assert not result.is_error, result
            data = result.structured_content or {}
            # Lists come wrapped as {"result": [...]}; models come as their fields.
            return data["result"] if set(data) == {"result"} else data

    return anyio.run(run)


def test_server_lists_the_three_tools() -> None:
    async def names() -> set[str]:
        async with Client(mcp_server.server) as client:
            return {t.name for t in (await client.list_tools()).tools}

    assert anyio.run(names) == {"ask_10k", "search_filings", "list_library"}


def test_list_library_reports_companies_and_years() -> None:
    lib = {row["ticker"]: row["fiscal_years"] for row in call("list_library", {})}
    assert lib == {"AAPL": [2023], "MSFT": [2022, 2023]}


def test_search_filings_respects_filters_and_caps_k() -> None:
    hits = call("search_filings", {"query": "Azure cloud revenue", "ticker": "msft", "k": 50})
    assert 1 <= len(hits) <= mcp_server.MAX_SEARCH_K
    assert all(h["source"].startswith("MSFT") for h in hits)
    hits_2022 = call("search_filings", {"query": "Azure revenue", "ticker": "MSFT", "year": 2022})
    assert {h["source"] for h in hits_2022} == {"MSFT 10-K FY2022, Item 7. MD&A"}


def test_ask_10k_returns_a_cited_answer() -> None:
    out = call("ask_10k", {"question": "How did Azure cloud revenue grow?", "ticker": "MSFT"})
    assert not out["refused"]
    assert "[Source 1]" in out["answer"] and out["citations"]


def test_ask_10k_keeps_the_guardrails() -> None:
    out = call("ask_10k", {"question": "Should I buy Microsoft stock?"})
    assert out["refused"] and out["reason"] == "investment_advice"


def test_a_library_without_a_search_gives_no_passages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_server, "get_service", lambda: AnswerService(llm=FakeLLM()))
    assert call("search_filings", {"query": "revenue"}) == []


def test_the_program_talks_over_standard_input(monkeypatch: pytest.MonkeyPatch) -> None:
    used: list[str] = []
    monkeypatch.setattr(mcp_server.server, "run", used.append)
    mcp_server.main()
    assert used == ["stdio"]
