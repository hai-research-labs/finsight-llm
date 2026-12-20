"""The answer pipeline, independent of HTTP: guard -> sources -> model -> guard.

Both the API and the evaluation harness call `answer()`, so what is measured
is exactly what is served.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from finsight.guardrails import (
    Reason,
    Verdict,
    attribute_citation,
    check_input,
    check_output,
    cited_sources,
)
from finsight.llm import LLM, DecodingParams
from finsight.prompts import build_messages
from finsight.schemas import AskRequest, AskResponse, Citation, Filters


@dataclass(frozen=True)
class Passage:
    text: str
    source: str


class Retriever(Protocol):
    """v2 plugs a real 10-K retriever in here."""

    def retrieve(self, question: str, filters: Filters | None) -> list[Passage]: ...


class NoRetriever:
    """v1: no library yet, answers come only from pasted context."""

    def retrieve(self, question: str, filters: Filters | None) -> list[Passage]:
        return []


def split_context(context: str, max_passages: int = 6) -> list[Passage]:
    """Pasted text -> passages on blank lines, so the model can cite parts of it."""
    chunks = [c.strip() for c in context.replace("\r\n", "\n").split("\n\n") if c.strip()]
    if len(chunks) > max_passages:  # keep the count small; merge the tail
        chunks = [*chunks[: max_passages - 1], "\n".join(chunks[max_passages - 1 :])]
    return [Passage(text=c, source="pasted context") for c in chunks]


@dataclass
class AnswerService:
    llm: LLM
    params: DecodingParams = field(default_factory=DecodingParams)
    retriever: Retriever = field(default_factory=NoRetriever)
    enforce_output_checks: bool = True

    def answer(self, req: AskRequest) -> AskResponse:
        start = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]

        def respond(text: str, passages: Sequence[Passage], verdict: Verdict) -> AskResponse:
            return AskResponse(
                answer=text,
                citations=_citations(text, passages) if verdict.ok else [],
                refused=not verdict.ok,
                reason=verdict.reason.value if verdict.reason else None,
                model=self.llm.name,
                request_id=request_id,
                latency_ms=int((time.perf_counter() - start) * 1000),
            )

        # Cheap checks first (injection, advice) so abusive requests cost nothing.
        verdict = check_input(req.question, req.context, check_topic=False)
        if not verdict.ok:
            return respond(verdict.message, [], verdict)

        # Pasted context wins; otherwise search the 10-K library.
        if req.context:
            passages = split_context(req.context)
        else:
            passages = self.retriever.retrieve(req.question, req.filters)
        if not passages:
            no_src = Verdict(False, Reason.NO_SOURCES)
            return respond(no_src.message, [], no_src)

        sources = [p.text for p in passages]
        # Topic check against the actual sources (pasted or retrieved).
        verdict = check_input(req.question, "\n\n".join(sources))
        if not verdict.ok:
            return respond(verdict.message, [], verdict)

        generation = self.llm.generate(build_messages(req.question, sources), self.params)
        text = attribute_citation(generation.text, sources)

        out = check_output(text, sources)
        if not out.ok and self.enforce_output_checks:
            return respond(out.message, passages, out)
        # With checks off (evaluation), keep the raw answer but still report the reason.
        return respond(text, passages, out)


def _citations(answer: str, passages: Sequence[Passage]) -> list[Citation]:
    out = []
    for i in cited_sources(answer):
        if 1 <= i <= len(passages):
            p = passages[i - 1]
            text = p.text if len(p.text) <= 400 else p.text[:400] + "..."
            out.append(Citation(tag=f"Source {i}", text=text, source=p.source))
    return out


def library_contents(retriever: Retriever) -> list[dict[str, object]]:
    """Companies and fiscal years the retriever can answer about ([] without a library)."""
    index = getattr(retriever, "index", None)
    if index is None:
        return []
    years: dict[tuple[str, str], set[int]] = {}
    for c in index.chunks:
        years.setdefault((c.ticker, c.company), set()).add(c.fiscal_year)
    return [
        {"ticker": t, "company": name, "fiscal_years": sorted(y)}
        for (t, name), y in sorted(years.items())
    ]
