"""Ask the app the development questions of A1 and find the cause of every failure.

    # The same model and prompt settings as the live site, on the GPU through Ollama.
    $env:FINSIGHT_OLLAMA_MODEL="finsight-e2b-sw-r16"
    $env:FINSIGHT_PROMPT_FORMAT="gemma4"; $env:FINSIGHT_ANSWER_FORMAT="show_work"
    $env:FINSIGHT_SEC_EDGAR_USER_AGENT="Your Name you@example.com"
    uv run python scripts/eval_breakdown.py --run-name a1-baseline

The questions (scripts/build_breakdown.py development) are answered from the reports they were
made from, with the search, the checks and the SEC data of the live site. The first run
builds a search index of the reports in data/library/breakdown/, which takes some minutes.
A run that stopped goes on where it was when it is started again with the same name.

Writes data/eval/<run>/predictions.jsonl, summary.json and failures.md, in which every failure
can be read with the passages the model was given.
"""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from finsight.api import build_retriever, build_series
from finsight.config import Settings, get_settings
from finsight.evals.breakdown import Question
from finsight.evals.diagnosis import Result, cause, names_printed, outcome, summarize
from finsight.evals.scoring import index_fingerprint
from finsight.llm import LLM, DecodingParams, Generation, build_llm
from finsight.paths import DATA_DIR, PROJECT_ROOT
from finsight.prompts import Message
from finsight.rag.filings import filing_chunks
from finsight.rag.index import Chunk, FastEmbedder, HybridIndex
from finsight.rag.parse import html_to_text
from finsight.schemas import AskRequest, Filters
from finsight.sec.edgar import EdgarError, FilingRef
from finsight.sec.parts import PartsLookup
from finsight.service import AnswerService, Passage, Retriever

QUESTIONS_DIR = DATA_DIR / "eval" / "breakdown"
REPORTS_DIR = DATA_DIR / "reports"
INDEX_DIR = DATA_DIR / "library" / "breakdown"


class RecordingLLM:
    """Keeps what the model wrote, before the checks."""

    def __init__(self, llm: LLM) -> None:
        self.llm, self.name, self.written = llm, llm.name, ""

    def generate(self, messages: Sequence[Message], params: DecodingParams) -> Generation:
        generation = self.llm.generate(messages, params)
        self.written = generation.text
        return generation


class RecordingRetriever:
    """Keeps the passages that were given to the model."""

    def __init__(self, retriever: Retriever) -> None:
        self.retriever = retriever
        self.index: Any = getattr(retriever, "index", None)
        self.passages: list[Passage] = []

    def retrieve(self, question: str, filters: Filters | None) -> list[Passage]:
        self.passages = self.retriever.retrieve(question, filters)
        return self.passages


class StoredReports:
    """The reports that the questions were made from, in place of the SEC's site."""

    def __init__(self) -> None:
        self.filings = json.loads((QUESTIONS_DIR / "filings.json").read_text("utf-8"))

    def find_10k(self, ticker: str, fiscal_year: int | None = None) -> FilingRef:
        f = self.filings.get(ticker)
        # A report also holds the year before its own.
        if f is None or fiscal_year not in (None, f["fiscal_year"], f["fiscal_year"] - 1):
            raise EdgarError(f"No 10-K found for {ticker} (fiscal year {fiscal_year})")
        return FilingRef(ticker, f["company"], 0, f["accession"], "", "", int(f["fiscal_year"]))

    def fetch_html(self, ref: FilingRef) -> str:
        return gzip.decompress((REPORTS_DIR / f"{ref.ticker}.htm.gz").read_bytes()).decode("utf-8")

    def fetch_labels(self, ref: FilingRef) -> dict[str, Any]:
        packed = (REPORTS_DIR / f"{ref.ticker}.labels.json.gz").read_bytes()
        words: dict[str, Any] = json.loads(gzip.decompress(packed))
        return words


def build_index() -> None:
    reports = StoredReports()
    chunks: list[Chunk] = []
    for ticker in reports.filings:
        ref = reports.find_10k(ticker)
        chunks += filing_chunks(ref, html_to_text(reports.fetch_html(ref)))
    print(f"building the search index: {len(chunks):,} passages of {len(reports.filings)} reports")
    HybridIndex.build(chunks, FastEmbedder()).save(INDEX_DIR)


def commit() -> str:
    run = subprocess.run(
        ["git", "describe", "--always", "--dirty"], cwd=PROJECT_ROOT, capture_output=True, text=True
    )
    return run.stdout.strip() or "unknown"


class Runner:
    def __init__(self, settings: Settings, llm: LLM) -> None:
        self.llm = RecordingLLM(llm)
        self.retriever = RecordingRetriever(build_retriever(settings))
        self.service = AnswerService(
            llm=self.llm,
            params=DecodingParams.from_settings(settings),
            retriever=self.retriever,
            answer_format=settings.answer_format,
        )
        self.service.series = build_series(settings, self.retriever)
        self.service.parts = PartsLookup(StoredReports)
        self.service.xbrl_check = settings.xbrl_check

    def ask(self, question: Question) -> dict[str, Any]:
        self.llm.written, self.retriever.passages = "", []
        answer = self.service.answer(AskRequest(question=question.question))
        calculation = answer.calculation
        result = Result(
            shown=answer.answer,
            reason=answer.reason,
            written=self.llm.written,
            passages=[p.text for p in self.retriever.passages],
            from_sec=answer.from_sec,
            model_result=calculation.model_answer if calculation else None,
        )
        became = outcome(result, question)
        why, detail = (None, "") if became == "right" else cause(result, question)
        return {
            **question.row(),
            "outcome": became,
            "cause": why,
            "detail": detail,
            "shown": result.shown,
            "written": result.written,
            "reason": result.reason,
            "from_sec": result.from_sec,
            "verification": answer.verification,
            "interpreted": answer.interpreted,
            "latency_ms": answer.latency_ms,
            "sources": [p.source for p in self.retriever.passages],
            "passages": list(result.passages),
        }


def failures(rows: Sequence[dict[str, Any]]) -> str:
    """Every failure with its passages, sorted by cause."""
    failed = sorted((r for r in rows if r["cause"]), key=lambda r: (r["cause"], r["detail"]))
    parts = [f"# {len(failed)} failures of {len(rows)} questions\n"]
    for r in failed:
        passages = "\n\n".join(
            f"<details><summary>{source}</summary>\n\n```\n{text}\n```\n</details>"
            for source, text in zip(r["sources"], r["passages"], strict=True)
        )
        parts.append(
            f"## {r['id']}\n\n**{r['cause']}** ({r['detail']}), {r['outcome']}\n\n"
            f"- Question: {r['question']}\n- Right: {r['answers']} {r['unit']}\n"
            f"- Shown: {r['shown']}\n- Model wrote: {r['written']!r}\n\n{passages}\n"
        )
    return "\n".join(parts)


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    args = parser.parse_args()

    settings = get_settings().model_copy(update={"library_dir": INDEX_DIR, "qdrant_url": ""})
    if "@" not in settings.sec_edgar_user_agent:
        sys.exit("Set FINSIGHT_SEC_EDGAR_USER_AGENT: the live site uses SEC data too.")
    if not (INDEX_DIR / "meta.json").exists():
        build_index()
    questions = [
        Question(**{**row, "answers": tuple(row["answers"])})
        for row in read_rows(QUESTIONS_DIR / "questions.jsonl")
    ]
    runner = Runner(settings, build_llm(settings))
    reports: dict[str, list[str]] = {}
    for chunk in runner.retriever.index.chunks:
        reports.setdefault(chunk.ticker, []).append(chunk.text)
    scored = names_printed(questions, {t: "\n".join(texts) for t, texts in reports.items()})
    left_out = len(questions) - len(scored)
    print(f"{left_out} questions are not scored: the report prints another name for the part")
    questions = scored[: args.limit]

    out_dir = DATA_DIR / "eval" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    setup = {
        "commit": commit(),
        "model": runner.llm.name,
        "prompt_format": settings.prompt_format,
        "answer_format": settings.answer_format,
        "decoding": DecodingParams.from_settings(settings).__dict__,
        "retrieval_k": settings.retrieval_k,
        "index": index_fingerprint(INDEX_DIR),
        "not_scored": left_out,
    }
    setup_file, predictions = out_dir / "setup.json", out_dir / "predictions.jsonl"
    if setup_file.exists() and json.loads(setup_file.read_text("utf-8")) != setup:
        sys.exit(f"{out_dir} holds a run with other settings. Choose another --run-name.")
    setup_file.write_text(json.dumps(setup, indent=2) + "\n", "utf-8")
    rows = read_rows(predictions)
    done = {row["id"] for row in rows}
    print(f"{len(questions)} questions, {len(done)} already answered, model {runner.llm.name}")

    with predictions.open("a", encoding="utf-8") as f:
        for i, question in enumerate(questions, start=1):
            if question.id in done:
                continue
            row = runner.ask(question)
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0:
                right = sum(r["outcome"] == "right" for r in rows)
                print(f"[{i}/{len(questions)}] {right} of {len(rows)} right", flush=True)

    summary = {"run_name": args.run_name, **setup, "results": summarize(rows)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    (out_dir / "failures.md").write_text(failures(rows), "utf-8")
    print(json.dumps(summary["results"], indent=2))
    print(f"saved in {out_dir}")


if __name__ == "__main__":
    main()
