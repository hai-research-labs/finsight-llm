"""MCP server: finsight's 10-K tools for Claude and other MCP clients.

    uv run python -m finsight.mcp_server          # stdio, for Claude Desktop / Claude Code

Same settings (FINSIGHT_*), model backend, 10-K library and guardrails as the
web app: an MCP client gets exactly the answers the chat page would give.
The model and index load on the first tool call, not at startup, so the client
connects instantly.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from mcp.server.mcpserver import MCPServer

from finsight import __version__
from finsight.api import build_retriever
from finsight.brand import product_id
from finsight.config import get_settings
from finsight.llm import DecodingParams, build_llm
from finsight.schemas import AskRequest, AskResponse, Filters
from finsight.service import AnswerService, library_contents

log = logging.getLogger(__name__)

MAX_SEARCH_K = 10

server = MCPServer(
    name=product_id(get_settings()),
    version=__version__,
    instructions=(
        "Tools over a library of SEC 10-K filings. Call list_library first to see which "
        "companies and fiscal years exist. ask_10k returns a grounded answer with "
        "citations, or a refusal when the filings do not support one; it never gives "
        "investment advice. search_filings returns the raw passages for your own reading."
    ),
)


@lru_cache(maxsize=1)
def get_service() -> AnswerService:
    """Model + index, loaded once on first use."""
    settings = get_settings()
    service = AnswerService(
        llm=build_llm(settings),
        params=DecodingParams.from_settings(settings),
        retriever=build_retriever(settings),
        answer_format=settings.answer_format,
        cache_size=settings.answer_cache_size,
    )
    log.info("finsight MCP ready: %s", service.llm.name)
    return service


def _filters(ticker: str | None, year: int | None) -> Filters | None:
    if not ticker and not year:
        return None
    return Filters(ticker=ticker.upper() if ticker else None, year=year)


@server.tool()
def ask_10k(question: str, ticker: str | None = None, year: int | None = None) -> AskResponse:
    """Answer a question about a company's SEC 10-K filing, with citations.

    Args:
        question: e.g. "What was Apple's total net sales in fiscal 2026?"
        ticker: optional, restricts the search to one company (e.g. "AAPL").
        year: optional fiscal year of the filing (e.g. 2026).

    The answer cites [Source n] passages listed in `citations`. `verification` says how
    far it was checked: "sec_verified" (the result equals the value the company filed with
    the SEC), "in_source" (each figure is in its cited passage, but the result was not
    compared with SEC data; say so when you repeat it) or "withheld" (it failed a check).
    If the filings do not support an answer, `refused` is true and `reason` says why.
    A ratio of standard items is computed from SEC data: `calculation` then holds the inputs,
    the formula and, in `filings`, the 10-Ks they come from, and there are no citations.
    With `from_sec` true, `answer` still gives the value the company filed with the SEC.
    """
    return get_service().answer(AskRequest(question=question, filters=_filters(ticker, year)))


@server.tool()
def search_filings(
    query: str, ticker: str | None = None, year: int | None = None, k: int = 4
) -> list[dict[str, Any]]:
    """Search the 10-K library and return the best-matching passages (no model call).

    Args:
        query: what to look for, e.g. "Netflix content amortization risk".
        ticker: optional company filter (e.g. "NFLX").
        year: optional fiscal year filter.
        k: number of passages, 1-10.
    """
    retriever = get_service().retriever
    search = getattr(retriever, "search", None)
    if search is None:
        return []
    hits = search(query, _filters(ticker, year), k=max(1, min(k, MAX_SEARCH_K)))
    return [
        {"source": h.chunk.label, "similarity": round(h.dense, 3), "text": h.chunk.text}
        for h in hits
    ]


@server.tool()
def list_library() -> list[dict[str, object]]:
    """Companies and fiscal years of the 10-K filings that can be asked about."""
    return library_contents(get_service().retriever)


def main() -> None:
    logging.basicConfig(level=logging.INFO)  # stderr: stdout carries the MCP protocol
    server.run("stdio")


if __name__ == "__main__":
    main()
