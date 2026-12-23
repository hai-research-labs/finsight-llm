"""The answer pipeline, independent of HTTP: guard -> sources -> model -> guard.

Both the API and the evaluation harness call `answer()`, so what is measured
is exactly what is served.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from finsight import calculator
from finsight.guardrails import (
    PASS,
    Reason,
    Verdict,
    attribute_citation,
    check_input,
    check_output,
    cited_sources,
)
from finsight.llm import LLM, DecodingParams
from finsight.prompts import AnswerFormat, build_messages
from finsight.schemas import AskRequest, AskResponse, CalculationInfo, Citation, Filters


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
    answer_format: AnswerFormat = "plain"
    # Answers kept for repeated questions (0 = off). Only answers that went
    # through the model are kept; the model, prompt and decoding are fixed for
    # the life of the service, so a repeat would produce the same text.
    cache_size: int = 0
    _cache: OrderedDict[tuple[str, str, str], AskResponse] = field(
        default_factory=OrderedDict, init=False, repr=False
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def answer(self, req: AskRequest, on_step: StepCallback | None = None) -> AskResponse:
        """Answer one question. `on_step(key, text)` reports each stage as it
        starts, so a client can show progress during the ~20 s CPU answer."""
        start = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]

        def step(key: str, text: str) -> None:
            if on_step is not None:
                on_step(key, text)

        def respond(
            text: str,
            passages: Sequence[Passage],
            verdict: Verdict,
            calculation: CalculationInfo | None = None,
        ) -> AskResponse:
            return AskResponse(
                answer=text,
                citations=_citations(text, passages) if verdict.ok else [],
                refused=not verdict.ok,
                reason=verdict.reason.value if verdict.reason else None,
                model=self.llm.name,
                request_id=request_id,
                latency_ms=int((time.perf_counter() - start) * 1000),
                calculation=calculation,
            )

        # Cheap checks first (injection, advice) so abusive requests cost nothing.
        verdict = check_input(req.question, req.context, check_topic=False)
        if not verdict.ok:
            return respond(verdict.message, [], verdict)

        key = _cache_key(req)
        if self.cache_size > 0:
            with self._lock:
                hit = self._cache.get(key)
                if hit is not None:
                    self._cache.move_to_end(key)
            if hit is not None:
                return hit.model_copy(
                    update={
                        "request_id": request_id,
                        "latency_ms": int((time.perf_counter() - start) * 1000),
                        "cached": True,
                    }
                )

        # Pasted context wins; otherwise search the 10-K library.
        if req.context:
            step("search", "Reading the pasted text")
            passages = split_context(req.context)
        else:
            step("search", "Searching the annual reports")
            passages = self.retriever.retrieve(req.question, req.filters)
        if not passages:
            no_src = Verdict(False, Reason.NO_SOURCES)
            return respond(no_src.message, [], no_src)

        sources = [p.text for p in passages]
        # Topic check against the actual sources (pasted or retrieved).
        verdict = check_input(req.question, "\n\n".join(sources))
        if not verdict.ok:
            return respond(verdict.message, [], verdict)

        step(
            "generate",
            f"Reading {len(passages)} passage{'s' if len(passages) != 1 else ''} "
            "and writing the answer",
        )
        messages = build_messages(req.question, sources, self.answer_format)
        generation = self.llm.generate(messages, self.params)
        step("verify", "Checking the numbers and citations")
        text, out, calculation = _verify(generation.text, sources)
        if not out.ok and self.enforce_output_checks:
            result = respond(out.message, passages, out, calculation)
        else:
            # With checks off (evaluation), keep the raw answer but still report the reason.
            result = respond(text, passages, out, calculation)
        if self.cache_size > 0:
            with self._lock:
                self._cache[key] = result
                self._cache.move_to_end(key)
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
        return result


StepCallback = Callable[[str, str], None]


def _cache_key(req: AskRequest) -> tuple[str, str, str]:
    """Same question up to case, spacing and final punctuation = same key."""
    question = " ".join(req.question.lower().split()).rstrip("?.! ")
    context = " ".join((req.context or "").split())
    filters = req.filters.model_dump_json() if req.filters else ""
    return question, context, filters


def _verify(text: str, sources: Sequence[str]) -> tuple[str, Verdict, CalculationInfo | None]:
    """Output checks. A show-your-work answer is recomputed by the calculator and
    its inputs are checked against the sources they cite; any other answer goes
    through the numeric-grounding and citation checks."""
    try:
        checked = calculator.check(text, sources)
    except calculator.CalculationError:
        return text, Verdict(False, Reason.BAD_CALCULATION), None
    if checked is None:
        text = attribute_citation(text, sources)
        return text, check_output(text, sources), None
    calc = checked.calculation
    info = CalculationInfo(
        inputs={
            o.name: f"{o.label + ': ' if o.label else ''}{o.text} "
            + "["
            + ", ".join(f"Source {i}" for i in o.sources)
            + "]"
            for o in calc.operands
        },
        formula=calc.formula,
        result=checked.answer,
        model_answer=calc.model_answer,
        model_was_right=checked.model_was_right,
    )
    verdict = Verdict(False, Reason.UNGROUNDED_INPUTS) if checked.ungrounded else PASS
    return calculator.rewrite(text, checked), verdict, info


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
