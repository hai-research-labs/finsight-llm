"""Public MCP endpoint at /mcp (Streamable HTTP), served by the web app itself.

    claude mcp add --transport http finwren https://finwren.yogasuhas.com/mcp

The stdio server (finsight.mcp_server) runs the whole service on the user's
machine. This endpoint offers the same three tools over HTTPS instead, inside
the web app process, so a tool call shares everything a question from the chat
page goes through: the same model, guardrails and cache, the same per-client
rate limit (one budget for /ask and ask_10k), and the same single-generation
queue. A client cannot use MCP to get more answers or jump the line.

Stateless JSON mode: each POST is one self-contained exchange, no server-side
session to keep or clean up, which suits one process behind a proxy.
"""

from __future__ import annotations

import contextvars
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from finsight import __version__
from finsight.mcp_server import MAX_SEARCH_K, _filters
from finsight.schemas import AskRequest, AskResponse
from finsight.service import AnswerService, library_contents

PATH = "/mcp"

# The calling client's address, set per HTTP request (uvicorn's --proxy-headers
# makes it the visitor's, not the proxy's) and read by the tools for rate limits.
_client: contextvars.ContextVar[str] = contextvars.ContextVar("mcp_client", default="unknown")


RATE_LIMITED = "Too many requests from this address. Please wait a minute."


class ToolRefused(ToolError):
    """Rate limit or full queue: returned to the MCP client as a tool error
    with this message (other exceptions reach it only as a generic error)."""


class _WithClient:
    """ASGI wrapper that records the client address for the tools."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        client = scope.get("client")
        token = _client.set(client[0] if client else "unknown")
        try:
            await self.app(scope, receive, send)
        finally:
            _client.reset(token)


def build(
    service: Callable[[], AnswerService],
    ask: Callable[[AskRequest, str], Awaitable[AskResponse]],
    allow: Callable[[str], bool],
    searching: Callable[[str], AbstractContextManager[None]],
    name: str = "finwren",
) -> tuple[MCPServer, Route]:
    """The MCP server and the /mcp route for the web app.

    ask(request, client) answers through the app's queue and raises ToolRefused
    when the line is full; allow(client) applies the app's rate
    limit to a question. searching(client) wraps a search: limit first, then metering."""
    server = MCPServer(
        name=name,
        version=__version__,
        instructions=(
            "Tools over SEC 10-K annual reports of US companies. Call list_library first "
            "to see which companies and fiscal years exist. ask_10k returns an answer with "
            "citations, every figure checked against its source, or a refusal when the "
            "filings do not support one; it never gives investment advice. An answer takes "
            "about 20 seconds. search_filings returns the raw passages for your own reading."
        ),
    )

    @server.tool()
    async def ask_10k(
        question: str, ticker: str | None = None, year: int | None = None
    ) -> AskResponse:
        """Answer a question about a company's SEC 10-K filing, with citations.

        Args:
            question: e.g. "What was Apple's total net sales in fiscal 2026?"
            ticker: optional, restricts the search to one company (e.g. "AAPL").
            year: optional fiscal year of the filing (e.g. 2026).

        The answer cites [Source n] passages listed in `citations`. A ratio of standard items
        is computed from SEC data: `calculation` then holds the inputs, the formula and, in
        `filings`, the 10-Ks they come from, and there are no citations. If the filings
        do not support an answer, `refused` is true and `reason` says why.
        """
        client = _client.get()
        if not allow(client):
            raise ToolRefused(RATE_LIMITED)
        return await ask(AskRequest(question=question, filters=_filters(ticker, year)), client)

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
        with searching(_client.get()):
            search = getattr(service().retriever, "search", None)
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
        return library_contents(service().retriever)

    app = server.streamable_http_app(
        streamable_http_path=PATH,
        stateless_http=True,
        json_response=True,
        # Host checks guard servers on a user's own machine against DNS rebinding;
        # this one is public and reached only through the proxy's site address.
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    [route] = [r for r in app.routes if isinstance(r, Route) and r.path == PATH]
    return server, Route(PATH, endpoint=_WithClient(route.app), methods=["GET", "POST", "DELETE"])
