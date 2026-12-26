"""The answer pipeline, independent of HTTP: guard -> sources -> model -> guard.

Both the API and the evaluation harness call `answer()`, so what is measured
is exactly what is served.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol

from finsight.checks import calculator
from finsight.checks.guardrails import (
    PASS,
    Reason,
    Verdict,
    attribute_citation,
    check_input,
    check_output,
    cited_sources,
)
from finsight.checks.units import in_asked_unit
from finsight.llm import LLM, DecodingParams
from finsight.ops.tracing import Tracer
from finsight.prompts import AnswerFormat, build_messages
from finsight.rag.normalize import (
    clarify_margin,
    correct_spelling,
    name_words,
    suggest_companies,
    suggest_years,
)
from finsight.schemas import (
    AskRequest,
    AskResponse,
    CalculationInfo,
    Citation,
    Filters,
    TracePassage,
    Verification,
)

if TYPE_CHECKING:
    from finsight.sec.asked import Asked
    from finsight.sec.parts import PartsLookup
    from finsight.sec.series import SeriesLookup

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Passage:
    text: str
    source: str
    score: float | None = None  # cosine similarity to the question, when searched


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
    # Multi-year questions answered from SEC XBRL data (None = off; they are declined).
    series: SeriesLookup | None = None
    parts: PartsLookup | None = None  # figures of segments, products and regions
    # Check each standard figure of an answer against the company's SEC XBRL
    # data before it is shown (finsight.sec.xbrl_check). Needs `series` for SEC access.
    xbrl_check: bool = False
    # Answer range questions from `series` (off in evaluation runs that use
    # `series` only for the cross-check, so the two effects are measured apart).
    series_answers: bool = True
    _cache: OrderedDict[tuple[str, str, str], AskResponse] = field(
        default_factory=OrderedDict, init=False, repr=False
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def is_stored(self, req: AskRequest) -> bool:
        """True if this question was answered before and is still in the cache."""
        if self.cache_size <= 0:
            return False
        req, _ = self._normalized(req)
        with self._lock:
            return _cache_key(req) in self._cache

    def _normalized(self, req: AskRequest) -> tuple[AskRequest, str | None]:
        """The request with misspelt finance terms corrected and what a follow-up leaves out
        added, and the question it became (None if nothing changed). Company names are left
        alone."""
        companies = getattr(getattr(self.retriever, "index", None), "companies", None) or {}
        keep = name_words([*companies, *companies.values()])
        names: list[str] = []
        if companies:
            from finsight.rag.retriever import name_variants  # rag imports this module

            names = [v for t, c in companies.items() for v in name_variants(t, c) if " " not in v]
        question, _ = correct_spelling(req.question, keep, names)
        if req.previous and companies and not req.context and not req.filters:
            from finsight.rag.followup import complete

            question = complete(question, req.previous, self._shown_names()) or question
        changed = question != req.question
        req = req.model_copy(update={"question": question, "previous": None})
        return req, question if changed else None

    def _similar_companies(self, req: AskRequest) -> list[str]:
        """For a question that names no listed company: the same question with each listed
        name that looks like one of its words ("oeing" -> "Boeing")."""
        companies = getattr(getattr(self.retriever, "index", None), "companies", None) or {}
        from finsight.rag.retriever import SHORT_WORDS, detect_tickers, name_variants

        if (req.filters and req.filters.ticker) or detect_tickers(req.question, companies):
            return []  # the company is known; its filing does not hold the answer
        names = [[v.title() for v in name_variants(t, c)] for t, c in companies.items()]
        return suggest_companies(req.question, names, SHORT_WORDS)

    def _possible_years(self, req: AskRequest) -> list[str]:
        """For a question about one listed company and a year that cannot be meant ("2918"):
        the same question with years that can be answered. Only for a standard item, such as
        net income: elsewhere the number can be an amount, or a year that is meant."""
        if req.context or (req.filters and req.filters.year):
            return []
        latest = datetime.now(UTC).year
        if not suggest_years(req.question, (), latest):
            return []
        from finsight.rag.retriever import detect_tickers  # rag imports this module
        from finsight.sec.asked import asked_item

        reports = {str(c["ticker"]): c["fiscal_years"] for c in library_contents(self.retriever)}
        companies = getattr(getattr(self.retriever, "index", None), "companies", None) or {}
        tickers = detect_tickers(req.question, companies)
        if len(tickers) != 1:
            return []
        held = reports.get(tickers[0])
        years = suggest_years(req.question, held if isinstance(held, list) else (), latest)
        return years if asked_item(years[0], tickers[0], companies) else []

    def _shown_names(self) -> dict[str, str]:
        """Ticker -> company name as it is shown, for the companies of the library."""
        companies = getattr(getattr(self.retriever, "index", None), "companies", None) or {}
        return {ticker: display_name(name) for ticker, name in companies.items()}

    def _several_companies(self, req: AskRequest) -> list[str] | None:
        """For a question that compares companies: the question for each of them."""
        if req.context or (req.filters and req.filters.ticker):
            return None
        from finsight.rag.companies import one_at_a_time  # rag imports this module

        return one_at_a_time(req.question, self._shown_names())

    def _growth_rates(self, req: AskRequest) -> list[str]:
        """For the growth of an item over several years: a question for each meaning. Only
        when the answer can come from SEC data."""
        if req.context or not (self.series and self.series_answers):
            return []
        from finsight.sec.formulas import growth_choices

        company = self.series.company(req.question, req.filters.ticker if req.filters else None)
        if company is None:
            return []
        ticker, name = company
        return growth_choices(req.question, ticker, {ticker: display_name(name)})

    def _nothing_asked(self, req: AskRequest) -> tuple[str, list[str]] | None:
        """For a question that names one listed company and nothing to look up ("ok adobe
        2025"): a question back, and questions to choose from."""
        if req.context:
            return None
        from finsight.rag.retriever import detect_tickers  # rag imports this module
        from finsight.sec.asked import asks_nothing
        from finsight.sec.years import years_in

        companies = getattr(getattr(self.retriever, "index", None), "companies", None) or {}
        tickers = detect_tickers(req.question, companies)
        if len(tickers) != 1 or not asks_nothing(req.question, tickers[0], companies):
            return None
        listed = next(c for c in library_contents(self.retriever) if c["ticker"] == tickers[0])
        held = listed["fiscal_years"]
        asked = sorted(years_in(req.question))
        years = asked or ([max(held)] if isinstance(held, list) and held else [])
        when = f" in fiscal {years[0]}" if len(years) == 1 else ""
        if len(years) > 1:
            when = f" from {years[0]} to {years[-1]}"
        name = listed["company"]
        return (
            f"What would you like to know about {name}{when if asked else ''}?",
            [
                f"What was {name}'s {item}{when}?"
                for item in ("total revenue", "net income", "operating margin")
            ],
        )

    def answer(self, req: AskRequest, on_step: StepCallback | None = None) -> AskResponse:
        """Answer one question (see _answer), after correcting its spelling and completing it."""
        from finsight.rag.followup import carried  # rag imports this module

        companies = getattr(getattr(self.retriever, "index", None), "companies", None) or {}
        previous = req.previous
        req, interpreted = self._normalized(req)
        keep = None if req.context else carried(req.question, previous, companies)
        result = self._answer(req, on_step)
        return result.model_copy(update={"interpreted": interpreted, "carried": keep})

    def _answer(self, req: AskRequest, on_step: StepCallback | None = None) -> AskResponse:
        """Answer one question. `on_step(key, text)` reports each stage as it
        starts, so a client can show progress during the ~20 s CPU answer.
        The response carries a trace of every stage (finsight.ops.tracing)."""
        start = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        tracer = Tracer(req.question)

        def step(key: str, text: str) -> None:
            if on_step is not None:
                on_step(key, text)

        def respond(
            text: str,
            passages: Sequence[Passage],
            verdict: Verdict,
            calculation: CalculationInfo | None = None,
            verification: Verification | None = None,
        ) -> AskResponse:
            cited = set(cited_sources(text)) if verdict.ok else set()
            tracer.passages = [
                TracePassage(source=p.source, similarity=p.score, cited=i in cited)
                for i, p in enumerate(passages, start=1)
            ]
            reason = verdict.reason.value if verdict.reason else None
            return AskResponse(
                answer=text,
                citations=_citations(text, passages) if verdict.ok else [],
                refused=not verdict.ok,
                reason=reason,
                verification=verification,
                model=self.llm.name,
                request_id=request_id,
                latency_ms=int((time.perf_counter() - start) * 1000),
                calculation=calculation,
                trace=tracer.finish(text, not verdict.ok, reason),
            )

        # Cheap checks first (injection, advice) so abusive requests cost nothing.
        with tracer.step("input checks") as t:
            verdict = check_input(req.question, req.context, check_topic=False)
            t.ok = verdict.ok
            t.detail = (
                "Passed: no request for investment advice or for changed instructions"
                if verdict.ok
                else f"Declined: {_reason_words(verdict)}"
            )
        if not verdict.ok:
            return respond(verdict.message, [], verdict)

        each = self._several_companies(req)
        if each is not None:
            with tracer.step("clarify") as t:
                t.ok = False
                t.detail = "The question compares companies; one can be asked about at a time"
            several = Verdict(ok=False, reason=Reason.SEVERAL_COMPANIES)
            text = several.message
            if each:
                text = "I can only answer about one company at a time for now. Please choose one."
            return respond(text, [], several).model_copy(update={"suggestions": each})

        options = clarify_margin(req.question)
        if options:
            with tracer.step("clarify") as t:
                t.ok = False
                t.detail = 'Ambiguous: "margin" without gross, operating or net'
            ambiguous = Verdict(ok=False, reason=Reason.AMBIGUOUS)
            return respond(ambiguous.message, [], ambiguous).model_copy(
                update={"suggestions": options}
            )

        years = self._possible_years(req)
        if years:
            with tracer.step("clarify") as t:
                t.ok = False
                t.detail = "No annual report exists for the year in the question"
            wrong_year = Verdict(ok=False, reason=Reason.WRONG_YEAR)
            return respond(wrong_year.message, [], wrong_year).model_copy(
                update={"suggestions": years}
            )

        nothing_asked = self._nothing_asked(req)
        if nothing_asked:
            with tracer.step("clarify") as t:
                t.ok = False
                t.detail = "The question names a company but nothing to look up"
            text, choices = nothing_asked
            return respond(text, [], Verdict(ok=False, reason=Reason.NO_ITEM)).model_copy(
                update={"suggestions": choices}
            )

        rates = self._growth_rates(req)
        if rates:
            with tracer.step("clarify") as t:
                t.ok = False
                t.detail = "Growth over several years: one rate, or one for each year"
            text = (
                "Growth over several years can mean the total growth, the growth in each year, "
                "or the average yearly growth rate (CAGR). Please choose one."
            )
            return respond(text, [], Verdict(ok=False, reason=Reason.AMBIGUOUS)).model_copy(
                update={"suggestions": rates}
            )

        key = _cache_key(req)
        if self.cache_size > 0:
            with self._lock:
                hit = self._cache.get(key)
                if hit is not None:
                    self._cache.move_to_end(key)
            if hit is not None:
                with tracer.step("stored answer") as t:
                    t.detail = "Asked before: the stored answer was returned without the model"
                trace = tracer.finish(hit.answer, hit.refused, hit.reason)
                if hit.trace is not None:
                    trace.passages = hit.trace.passages
                return hit.model_copy(
                    update={
                        "request_id": request_id,
                        "latency_ms": int((time.perf_counter() - start) * 1000),
                        "cached": True,
                        "trace": trace,
                    }
                )

        if self.series and self.series_answers and not req.context:
            answered = self._from_sec_data(req, tracer, step)
            if answered is not None:
                text, update = answered
                return respond(text, [], Verdict(True)).model_copy(
                    update={**update, "verification": "sec_verified"}
                )
            part = self._from_tags(req, tracer, step)
            if part is not None:
                text, update = part
                if "series" in update:
                    return respond(text, [], Verdict(True)).model_copy(
                        update={**update, "verification": "sec_verified"}
                    )
                return respond(text, [], Verdict(False, Reason.AMBIGUOUS)).model_copy(update=update)
            not_filed = self._not_filed(req, tracer)
            if not_filed is not None:
                text, choice = not_filed
                return respond(text, [], Verdict(ok=False, reason=Reason.NOT_FILED)).model_copy(
                    update={"suggestions": [choice]}
                )

        # Pasted context wins; otherwise search the 10-K library.
        with tracer.step("search", kind="RETRIEVER") as t:
            if req.context:
                step("search", "Reading the pasted text")
                passages = split_context(req.context)
                t.detail = f"Pasted text split into {len(passages)} passages"
            else:
                step("search", "Searching the report")
                passages = self.retriever.retrieve(req.question, req.filters)
                reports = sorted({p.source.split(",")[0] for p in passages})
                t.detail = (
                    f"{len(passages)} passages from {', '.join(reports)}"
                    if passages
                    else "No passage of a listed company matched the question"
                )
            t.ok = bool(passages)
            t.attributes["input.value"] = req.question
            for i, p in enumerate(passages):
                t.attributes[f"retrieval.documents.{i}.document.id"] = p.source
                t.attributes[f"retrieval.documents.{i}.document.content"] = p.text
                if p.score is not None:
                    t.attributes[f"retrieval.documents.{i}.document.score"] = p.score
        if not passages:
            no_src = Verdict(False, Reason.NO_SOURCES)
            suggestions = [] if req.context else self._similar_companies(req)
            return respond(no_src.message, [], no_src).model_copy(
                update={"suggestions": suggestions}
            )

        sources = [p.text for p in passages]
        # Topic check against the actual sources (pasted or retrieved).
        with tracer.step("topic check") as t:
            verdict = check_input(req.question, "\n\n".join(sources))
            t.ok = verdict.ok
            t.detail = (
                "Passed: the question is about these passages"
                if verdict.ok
                else f"Declined: {_reason_words(verdict)}"
            )
        if not verdict.ok:
            return respond(verdict.message, [], verdict)

        step("generate", "Writing the answer")
        messages = build_messages(req.question, sources, self.answer_format)
        with tracer.step("model", kind="LLM") as t:
            generation = self.llm.generate(messages, self.params)
            read = (
                f"about {generation.prompt_tokens:,} tokens"
                if generation.prompt_tokens
                else (f"{sum(len(m['content']) for m in messages):,} characters")
            )
            wrote = (
                f", wrote {generation.completion_tokens} tokens"
                if generation.completion_tokens
                else ""
            )
            t.detail = f"Read {read}{wrote}"
            t.attributes["llm.model_name"] = generation.model
            t.attributes["input.value"] = messages[-1]["content"]
            t.attributes["output.value"] = generation.text
            if generation.prompt_tokens is not None:
                t.attributes["llm.token_count.prompt"] = generation.prompt_tokens
            if generation.completion_tokens is not None:
                t.attributes["llm.token_count.completion"] = generation.completion_tokens
        step("verify", "Checking the answer")
        with tracer.step("answer checks") as t:
            text, out, calculation = _verify(generation.text, sources)
            t.ok = out.ok
            if not out.ok:
                t.detail = f"Failed: {_reason_words(out)}"
            elif calculation is not None:
                t.detail = (
                    f"Each figure found in its cited passage; result recomputed: "
                    f"{calculation.result}"
                    + (
                        ""
                        if calculation.model_was_right
                        else f" (the model wrote {calculation.model_answer}, corrected)"
                    )
                )
            elif out.reason is None and cited_sources(text):
                t.detail = "Every number found in the passage it cites"
            else:
                t.detail = "Passed"
        message = out.message
        verification: Verification | None = "in_source"
        sec_reached = True
        from_sec = False
        from finsight.sec.years import listed, other_years, years_left_out

        other = other_years(req.question, text) if out.ok else None
        if other is not None:
            with tracer.step("year check") as t:
                t.ok = False
                t.detail = "Failed: the answer is not about the years asked for"
            message, out = _years_message(*other), Verdict(False, Reason.OTHER_YEAR)
            if self._can_ask_sec(req):
                check = self._filed_value(req, tracer)
                sec_reached = check.sec_reached
                message, from_sec = check.message or message, check.message is not None
        elif out.ok and self._can_ask_sec(req):
            check = self._cross_check(req, text, tracer)
            sec_reached = check.sec_reached
            if check.message is not None:
                message, out = check.message, Verdict(False, Reason.XBRL_MISMATCH)
            elif check.verified:
                verification = "sec_verified"
        elif out.reason is Reason.MODEL_REFUSED and self._can_ask_sec(req):
            check = self._filed_value(req, tracer)
            sec_reached = check.sec_reached
            message, from_sec = check.message or message, check.message is not None
        if out.ok:
            text = in_asked_unit(req.question, text)
            left_out = [] if calculation else years_left_out(req.question, text)
            if left_out and self.enforce_output_checks:
                text += f"\n\nI found no figure for {listed(left_out)} in the reports I read."
        else:
            nothing_held_back = out.reason is Reason.MODEL_REFUSED or from_sec
            verification = None if nothing_held_back else "withheld"
        if not out.ok and self.enforce_output_checks:
            result = respond(message, passages, out, calculation, verification)
            result = result.model_copy(update={"from_sec": from_sec})
        else:
            # With checks off (evaluation), keep the raw answer but still report the reason.
            result = respond(text, passages, out, calculation, verification)
        # An answer the SEC data could not be compared with is checked again next time.
        if self.cache_size > 0 and sec_reached:
            with self._lock:
                self._cache[key] = result
                self._cache.move_to_end(key)
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
        return result

    def _from_sec_data(
        self, req: AskRequest, tracer: Tracer, step: Callable[[str, str], None]
    ) -> tuple[str, dict[str, Any]] | None:
        """The answer without the model, when the question asks for a standard item over
        several years or for a ratio of standard items: its text and the fields of the
        response that show it. None: read the report instead."""
        from finsight.sec.ratios import calculation_info, calculation_text, table_info
        from finsight.sec.series import series_text

        assert self.series is not None
        table = self.series.match(req.question)
        ticker = req.filters.ticker if req.filters else None
        formula = None if table else self.series.match_formula(req.question, ticker)
        query = table or formula
        if query is None:
            return None
        step("search", "Looking up the company's SEC filings")
        with tracer.step("SEC figures", kind="TOOL") as t:
            t.attributes["input.value"] = req.question
            try:
                if table is not None:
                    info = self.series.fetch(table)
                    label = table.metric.label
                else:
                    assert formula is not None
                    label = formula.label
                    result, cik, source_url = self.series.calculate(formula)
                    if result is None:
                        t.ok = False
                        t.detail = f"{query.ticker} files no figures for this; reading the reports"
                        return None
                    calculation = calculation_info(result, req.question, cik)
                    if calculation is not None:
                        t.ok = True
                        t.detail = (
                            f"{len(calculation.inputs)} figures {query.ticker} filed with the "
                            f"SEC (XBRL data); {label} calculated from them"
                        )
                        t.attributes["output.value"] = calculation.result
                        return calculation_text(result, calculation), {"calculation": calculation}
                    info = table_info(result, cik, source_url)
            except Exception as e:  # SEC unreachable: fall back to the normal path
                log.warning("SEC figures for %s failed: %s", query.ticker, e)
                t.ok = False
                t.detail = "The SEC figures could not be fetched; searching the reports"
                return None
            found = sum(p.known for p in info.points)
            t.ok = found > 0
            t.detail = (
                f"{label[0].upper()}{label[1:]} of {query.ticker} for "
                f"{found} of {len(info.points)} fiscal years, from the SEC's XBRL data"
            )
            t.attributes["output.value"] = info.source_url
        return (series_text(info), {"series": info}) if found else None

    def _from_tags(
        self, req: AskRequest, tracer: Tracer, step: Callable[[str, str], None]
    ) -> tuple[str, dict[str, Any]] | None:
        """The answer without the model, when the question asks for a figure of a segment,
        product or region that the report tags; or parts to choose from, when several fit.
        None: search the report instead."""
        from finsight.sec.parts import ITEMS, parts_info, read
        from finsight.sec.series import series_text

        if self.series is None or self.parts is None:
            return None
        company = self.series.company(req.question, req.filters.ticker if req.filters else None)
        if company is None:
            return None
        ticker, name = company
        reading = read(req.question, ticker, {ticker: name})
        if reading is None:
            return None
        if reading.year is None and req.filters and req.filters.year:
            reading = replace(reading, year=req.filters.year)
        step("search", "Looking up the figure in the report")
        with tracer.step("report tags", kind="TOOL") as t:
            t.attributes["input.value"] = req.question
            try:
                hit = self.parts.find(reading, {ticker: name})
            except Exception as e:  # SEC unreachable: fall back to the search
                log.warning("tagged figures of %s failed: %s", ticker, e)
                t.ok = False
                t.detail = "The report's tags could not be read; searching the report"
                return None
            if hit is None:
                t.ok = False
                t.detail = "No tagged figure has this name; searching the report"
                return None
            found, ref = hit
            item = ITEMS[found.item][0]
            if found.parts:
                t.ok = False
                t.detail = f"{len(found.parts)} parts of the company fit these words"
                choices = [f"{display_name(name)} {p} {item} {found.year}" for p in found.parts]
                return (
                    f"The report has no figure under exactly this name for fiscal {found.year}. "
                    "Did you mean one of these?",
                    {"suggestions": choices[:4]},
                )
            t.detail = f"{found.figures[0].part}: tagged in the 10-K for fiscal {found.year}"
            info = parts_info(found, name, ref)
            t.attributes["output.value"] = info.source_url
        return series_text(info), {"series": info}

    def _not_filed(self, req: AskRequest, tracer: Tracer) -> tuple[str, str] | None:
        """For a figure of a fiscal year after the company's last 10-K: a message that says so,
        and the question for the last year. Only when a figure is asked for: elsewhere a later
        year can be meant, as in "How much debt is due in 2028?"."""
        from finsight.sec.years import YEAR, years_in

        assert self.series is not None
        ticker = req.filters.ticker if req.filters else None
        years = years_in(req.question)
        query = self.series.match(req.question) or self.series.match_formula(req.question, ticker)
        if query is None or not years:
            return None
        held = self.series.years().get(query.ticker, set()) if self.series.years else set()
        if max(years) <= max(held, default=0):
            return None
        with tracer.step("SEC filings", kind="TOOL") as t:
            try:
                filed = self.series.latest_filed(query.ticker)
            except Exception as e:  # SEC unreachable: search the reports
                log.warning("SEC data for %s failed: %s", query.ticker, e)
                t.detail = SEC_UNREACHABLE
                return None
            latest = max(held | ({filed} if filed else set()), default=None)
            if latest is None or max(years) <= latest:
                t.detail = "The company has filed a report for this year"
                return None
            t.ok = False
            t.detail = f"The last 10-K of {query.ticker} is for fiscal {latest}"
        # The years move together, so that growth from 2025 to 2026 becomes 2024 to 2025.
        back = max(years) - latest
        choice = YEAR.sub(lambda m: str(max(years_in(m.group(0))) - back), req.question)
        return (
            f"I found no annual report (10-K) of {display_name(query.company)} for fiscal "
            f"{max(years)} yet. The latest one I found is for fiscal {latest}.",
            choice,
        )

    def _can_ask_sec(self, req: AskRequest) -> bool:
        return self.xbrl_check and self.series is not None and not req.context

    def _sec_data(self, req: AskRequest) -> SecData | str:
        """The company's SEC data and the item the question asks for, or why there is none."""
        from finsight.sec.asked import asked_item

        assert self.series is not None
        company = self.series.company(req.question, req.filters.ticker if req.filters else None)
        if company is None:
            return "Not checked: the question does not name one listed company"
        ticker, name = company
        try:
            _, facts = self.series.facts(ticker)
        except Exception as e:  # SEC unreachable: the earlier checks stand
            log.warning("SEC data for %s failed: %s", ticker, e)
            return SEC_UNREACHABLE
        asked = asked_item(req.question, ticker, {ticker: name})
        if asked is not None and asked.year is None and req.filters:
            asked = replace(asked, year=req.filters.year)
        return SecData(ticker, name.title() if name.isupper() else name, facts, asked)

    def _cross_check(self, req: AskRequest, text: str, tracer: Tracer) -> SecCheck:
        """Compare an answer that passed the other checks with the company's SEC data:
        first each figure it uses, then its result with the item asked for."""
        from finsight.sec.xbrl_check import check_asked, cross_check, explain, explain_asked

        with tracer.step("SEC cross-check", kind="TOOL") as t:
            sec = self._sec_data(req)
            if isinstance(sec, str):
                t.detail = sec
                return SecCheck(sec_reached=sec != SEC_UNREACHABLE)
            inputs = cross_check(text, sec.facts)
            if not inputs.ok:
                t.ok = False
                t.detail = (
                    f"Failed: {len(inputs.mismatches)} figure(s) differ from what "
                    f"{sec.ticker} reported to the SEC"
                )
                return SecCheck(message=explain(inputs, sec.company))
            result = check_asked(sec.asked, text, sec.facts)
            if result is not None:
                t.ok = result.ok
                t.detail = (
                    f"{result.stated} {'matches' if result.ok else 'is not'} the "
                    f"{result.asked.label} {sec.ticker} filed for fiscal {result.year}"
                )
                return (
                    SecCheck(verified=True)
                    if result.ok
                    else SecCheck(message=explain_asked(result, sec.company))
                )
            t.detail = (
                f"{len(inputs.checked)} figure(s) match {sec.ticker}'s SEC data, but the result "
                "was not compared with the item asked for"
                if inputs.checked
                else "Not checked: no standard line item to compare"
            )
        return SecCheck()

    def _filed_value(self, req: AskRequest, tracer: Tracer) -> SecCheck:
        """The model did not find the answer in the passages. When the question asks for a
        standard item of one year, give the value the company filed, named as such."""
        from finsight.sec.xbrl_check import filed_sentence, filed_values

        with tracer.step("SEC data", kind="TOOL") as t:
            sec = self._sec_data(req)
            if isinstance(sec, str):
                t.detail = sec
                return SecCheck(sec_reached=sec != SEC_UNREACHABLE)
            if sec.asked is not None and sec.asked.year is not None:
                filed = filed_values(sec.facts, sec.asked.key, sec.asked.year)
                if filed:
                    t.detail = f"{sec.asked.label} {sec.ticker} filed for fiscal {sec.asked.year}"
                    return SecCheck(
                        message=filed_sentence(sec.asked, sec.asked.year, filed, sec.company)
                    )
            t.detail = "No filed value for this question"
        return SecCheck()


SEC_UNREACHABLE = "Not checked: the SEC data could not be fetched"


@dataclass(frozen=True)
class SecData:
    ticker: str
    company: str
    facts: dict[str, Any]
    asked: Asked | None  # None: the question is not about one standard item


@dataclass(frozen=True)
class SecCheck:
    """Outcome of the comparison with SEC data."""

    verified: bool = False  # the result is the filed value of the item asked for
    message: str | None = None  # what to show instead of the answer
    sec_reached: bool = True


def _years_message(missing: Sequence[int], given: Sequence[int]) -> str:
    from finsight.sec.years import listed

    asked, found = (listed(years) for years in (missing, given))
    return (
        f"I found no figure for {asked} in the reports, only for {found}, "
        "so I won't show an answer. Please ask for one year at a time."
    )


def _reason_words(verdict: Verdict) -> str:
    return verdict.reason.value.replace("_", " ") if verdict.reason else "check failed"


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


_STATE_SUFFIX = re.compile(r"\s*/[A-Za-z]+/?$")  # EDGAR's "/DE/", "/NEW/"


def display_name(name: str) -> str:
    """EDGAR's all-caps company names in normal case ("3M CO" -> "3M Co").

    Names already in mixed case are kept. Words without a vowel (CVS, JPM) and words with a
    digit or "&" stay as they are, since they are usually abbreviations."""
    if name != name.upper():
        return name
    words = []
    for word in _STATE_SUFFIX.sub("", name).split(" "):
        letters = re.sub(r"[^A-Za-z]", "", word)
        keep = not letters or not re.search(r"[AEIOUY]", letters) or re.search(r"[0-9&]", word)
        words.append(word if keep else word.capitalize())
    return " ".join(words)


def library_contents(retriever: Retriever) -> list[dict[str, object]]:
    """Companies and fiscal years the retriever can answer about ([] without a library)."""
    index = getattr(retriever, "index", None)
    if index is None:
        return []
    catalog = getattr(index, "catalog", None)
    if catalog is not None:  # stores that track companies without holding every chunk
        return [
            {"ticker": t, "company": display_name(name), "fiscal_years": sorted(years)}
            for t, (name, years) in sorted(catalog().items())
        ]
    # One entry per ticker, even when an added year spells the name differently
    # ("WALMART INC." in the library, "Walmart Inc." from EDGAR's ticker list).
    names: dict[str, str] = {}
    years: dict[str, set[int]] = {}
    for c in index.chunks:
        names.setdefault(c.ticker, c.company)
        years.setdefault(c.ticker, set()).add(c.fiscal_year)
    return [
        {"ticker": t, "company": display_name(names[t]), "fiscal_years": sorted(years[t])}
        for t in sorted(years)
    ]
