"""FastAPI app: chat page at /, JSON API at /ask (and /ask/stream with progress
steps), health at /health.

uv run uvicorn finsight.api:create_app --factory --reload   # local, Ollama by default
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from importlib.resources import files
from typing import TYPE_CHECKING

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse

from finsight import __version__
from finsight.config import Settings, get_settings
from finsight.limits import GenerationGate, RateLimiter
from finsight.llm import LLM, DecodingParams, build_llm
from finsight.schemas import AddCompanyRequest, AskRequest, AskResponse
from finsight.service import (
    AnswerService,
    NoRetriever,
    Retriever,
    StepCallback,
    library_contents,
)

if TYPE_CHECKING:
    from finsight.rag.live import CompanyLoader

log = logging.getLogger("finsight")

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'"
    ),
}


def build_retriever(settings: Settings) -> Retriever:
    """The 10-K library if it has been built (scripts/build_library.py), else none."""
    if not (settings.library_dir / "meta.json").exists():
        log.warning("no 10-K library at %s: pasted context only", settings.library_dir)
        return NoRetriever()
    from finsight.rag.index import FastEmbedder, HybridIndex
    from finsight.rag.live import CompositeIndex
    from finsight.rag.retriever import LibraryRetriever, make_reranker

    base = HybridIndex.load(settings.library_dir, FastEmbedder())
    log.info("10-K library loaded: %d chunks", len(base.chunks))
    # Companies added at run time by ticker are searched next to the built library.
    index = CompositeIndex(base)
    reranker = make_reranker(settings.rerank_model)
    if reranker:
        log.info("reranker: %s over %d candidates", reranker.name, settings.rerank_candidates)
    return LibraryRetriever(
        index,  # type: ignore[arg-type]
        k=settings.retrieval_k,
        min_similarity=settings.min_similarity,
        reranker=reranker,
        candidates=settings.rerank_candidates,
        rerank_mode=settings.rerank_mode,
    )


# def build_retriever(settings: Settings) -> Retriever:
#     """No 10-K library yet: questions are answered from pasted context only.
#     The RAG stage replaces this with the EDGAR library retriever."""
#     log.info("no 10-K library in this version: pasted context only")
#     return NoRetriever()


def build_loader(settings: Settings, retriever: Retriever) -> CompanyLoader | None:
    """Live company loading needs the built library and an SEC User-Agent."""
    from finsight.rag.live import CompanyLoader, CompositeIndex

    index = getattr(retriever, "index", None)
    if not settings.sec_edgar_user_agent or not isinstance(index, CompositeIndex):
        log.info("adding companies by ticker: off")
        return None
    if "@" not in settings.sec_edgar_user_agent:
        # SEC rejects anonymous clients; say so at startup instead of failing every load.
        log.warning("adding companies by ticker: off (SEC_EDGAR_USER_AGENT needs an email)")
        return None
    from finsight.rag.edgar import EdgarClient

    user_agent = settings.sec_edgar_user_agent
    return CompanyLoader(
        index, lambda: EdgarClient(user_agent), max_companies=settings.max_added_companies
    )


def create_app(
    settings: Settings | None = None,
    llm: LLM | None = None,
    retriever: Retriever | None = None,
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Load the model and the index once, at startup.
        model = llm or build_llm(settings)
        app.state.service = AnswerService(
            llm=model,
            params=DecodingParams.from_settings(settings),
            retriever=retriever or build_retriever(settings),
            answer_format=settings.answer_format,
            cache_size=settings.answer_cache_size,
        )
        log.info("model ready: %s", model.name)
        app.state.loader = build_loader(settings, app.state.service.retriever)
        yield

    app = FastAPI(
        title="finsight-llm",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url=None,
    )
    limiter = RateLimiter(settings.rate_limit_per_minute)
    load_limiter = RateLimiter(settings.company_loads_per_hour, window_s=3600)
    gate = GenerationGate(settings.max_concurrent_generations, settings.max_queued_requests)
    page = files("finsight").joinpath("static/index.html").read_text(encoding="utf-8")

    @app.middleware("http")
    async def security_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return page

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        service: AnswerService = request.app.state.service
        return {
            "status": "ok",
            "model": service.llm.name,
            "version": __version__,
            "commit": settings.git_sha,
        }

    @app.get("/library")
    def library(request: Request) -> list[dict[str, object]]:
        """Companies and fiscal years available for questions without pasted context."""
        service: AnswerService = request.app.state.service
        return library_contents(service.retriever)

    def admit(request: Request) -> None:
        """Rate limit per client, then a bounded queue for the single model."""
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            raise HTTPException(
                status_code=429,
                detail="Too many questions. Please wait a minute.",
                headers={"Retry-After": str(limiter.retry_after(client))},
            )
        if not gate.try_enter():
            raise HTTPException(status_code=503, detail="Busy. Please try again shortly.")

    async def run(
        req: AskRequest, request: Request, on_step: StepCallback | None = None
    ) -> AskResponse:
        """Answer off the event loop (generation blocks for seconds). Caller has
        passed admit() and must call gate.leave() afterwards."""
        try:
            async with gate.semaphore:
                service: AnswerService = request.app.state.service
                result = await asyncio.wait_for(
                    asyncio.to_thread(service.answer, req, on_step),
                    timeout=settings.request_timeout_s,
                )
        except TimeoutError as e:
            raise HTTPException(status_code=504, detail="The model took too long.") from e
        except Exception as e:
            # e.g. the model server is down: tell the user, keep the details in the log.
            log.exception("ask failed")
            raise HTTPException(
                status_code=503, detail="The model is unavailable. Please try again shortly."
            ) from e
        log.info(
            "ask id=%s refused=%s reason=%s cached=%s latency_ms=%d",
            result.request_id,
            result.refused,
            result.reason,
            result.cached,
            result.latency_ms,
        )
        return result

    def loader_of(request: Request) -> CompanyLoader:
        loader: CompanyLoader | None = getattr(request.app.state, "loader", None)
        if loader is None:
            raise HTTPException(status_code=503, detail="Adding companies is not enabled here.")
        return loader

    @app.get("/companies")
    def companies_feature(request: Request) -> dict[str, object]:
        """Whether visitors can add a company by ticker on this deployment."""
        return {"enabled": getattr(request.app.state, "loader", None) is not None}

    @app.post("/companies", status_code=202)
    def add_company(body: AddCompanyRequest, request: Request) -> dict[str, object]:
        """Start loading the latest 10-K of `ticker` from SEC EDGAR; poll
        GET /companies/{ticker} until state is "ready" or "failed"."""
        from finsight.rag.live import LoaderBusy

        loader = loader_of(request)
        ticker = body.ticker.upper()
        if not loader.would_start(ticker):
            return asdict(loader.status(ticker))  # type: ignore[arg-type]
        client = request.client.host if request.client else "unknown"
        if not load_limiter.allow(client):
            raise HTTPException(
                status_code=429,
                detail="You can add a few companies per hour. Please try again later.",
                headers={"Retry-After": str(load_limiter.retry_after(client))},
            )
        try:
            return asdict(loader.request(ticker))
        except LoaderBusy as e:
            raise HTTPException(status_code=409, detail=str(e)) from e

    @app.get("/companies/{ticker}")
    def company_status(ticker: str, request: Request) -> dict[str, object]:
        status = loader_of(request).status(ticker)
        if status is None:
            raise HTTPException(status_code=404, detail="This company has not been requested.")
        return asdict(status)

    @app.post("/ask", response_model=AskResponse)
    async def ask(req: AskRequest, request: Request) -> AskResponse:
        admit(request)
        try:
            return await run(req, request)
        finally:
            gate.leave()

    @app.post("/ask/stream")
    async def ask_stream(req: AskRequest, request: Request) -> StreamingResponse:
        """Same answer as /ask, as newline-delimited JSON: one {"step", "text"}
        line per stage while it works, then {"result": AskResponse} or
        {"error", "status"}. The answer itself is sent only after the guardrails
        and the calculator have checked it, so nothing unverified is shown."""
        admit(request)
        loop = asyncio.get_running_loop()
        steps: asyncio.Queue[dict[str, str]] = asyncio.Queue()

        def on_step(key: str, text: str) -> None:  # runs in the worker thread
            loop.call_soon_threadsafe(steps.put_nowait, {"step": key, "text": text})

        async def lines() -> AsyncIterator[str]:
            task = asyncio.ensure_future(run(req, request, on_step))
            try:
                while True:
                    get = asyncio.ensure_future(steps.get())
                    done, _ = await asyncio.wait({get, task}, return_when=asyncio.FIRST_COMPLETED)
                    if get in done:
                        yield json.dumps(get.result()) + "\n"
                        continue
                    get.cancel()
                    break
                while not steps.empty():
                    yield json.dumps(steps.get_nowait()) + "\n"
                try:
                    result = task.result()
                except HTTPException as e:
                    yield json.dumps({"error": e.detail, "status": e.status_code}) + "\n"
                else:
                    yield json.dumps({"result": result.model_dump()}) + "\n"
            finally:
                gate.leave()

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    return app
