"""Evaluate the answer pipeline on FinanceBench.

    uv run python scripts/evaluate.py --limit 10                 # quick check
    uv run python scripts/evaluate.py --run-name base-ollama     # full 10-K subset
    $env:FINSIGHT_OLLAMA_MODEL="fin-llama32"; uv run python scripts/evaluate.py --run-name finetuned

Mode "oracle" (default): the gold evidence passages are given as sources. This
isolates the model (can it answer and cite from the right text?) from retrieval.
Mode "rag": no sources are given; the 10-K library is searched exactly as in the
app (needs `scripts/build_library.py --financebench` first). This is the
end-to-end score a user would see.
The same AnswerService as the API is used, with output guardrails reporting
instead of blocking, so raw answers can be scored.

Writes data/eval/<run>/predictions.jsonl and summary.json.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from typing import Any

from finsight.api import build_retriever, build_series
from finsight.checks.calculator import final_answer
from finsight.config import get_settings
from finsight.data import FinanceBenchExample, load_financebench
from finsight.evals.scoring import (
    Scored,
    answer_kind,
    by_group,
    index_fingerprint,
    number_match,
    token_f1,
)
from finsight.llm import DecodingParams, build_llm
from finsight.paths import DATA_DIR, FINANCEBENCH_RAW
from finsight.schemas import AskRequest
from finsight.service import AnswerService, NoRetriever

# Companies that also appear in the training data (docs/data.md), for the leakage check.
TRAIN_OVERLAP = {
    "AMD", "Amazon", "American Express", "CVS Health", "Coca-Cola", "Costco",
    "General Mills", "JPMorgan", "Johnson & Johnson", "Microsoft", "Netflix", "Nike", "Walmart",
}  # fmt: skip


def evidence_context(ex: FinanceBenchExample) -> str:
    return "\n\n".join(ev.text for ev in ex.evidence)[:12_000]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--all-doc-types", action="store_true", help="include 10-Q, 8-K, ...")
    parser.add_argument("--mode", choices=["oracle", "rag"], default="oracle")
    parser.add_argument(
        "--sec-answers",
        action="store_true",
        help="as on the site: answer ratios and ranges of years from SEC data, and cross-check",
    )
    parser.add_argument(
        "--xbrl-check",
        action="store_true",
        help="cross-check answers against SEC XBRL data (needs FINSIGHT_SEC_EDGAR_USER_AGENT)",
    )
    args = parser.parse_args()

    settings = get_settings()
    llm = build_llm(settings)
    retriever = build_retriever(settings) if args.mode == "rag" else NoRetriever()
    if args.mode == "rag" and isinstance(retriever, NoRetriever):
        raise SystemExit("No 10-K library: run scripts/build_library.py --financebench first.")
    service = AnswerService(
        llm=llm,
        params=DecodingParams.from_settings(settings),
        retriever=retriever,
        enforce_output_checks=False,
        answer_format=settings.answer_format,
    )
    if args.xbrl_check or args.sec_answers:
        service.series = build_series(settings, retriever)
        if service.series is None:
            raise SystemExit("SEC data needs FINSIGHT_SEC_EDGAR_USER_AGENT with an email.")
        service.xbrl_check = True
        # Off: measure the cross-check alone.
        service.series_answers = args.sec_answers
    run_name = args.run_name or f"{args.mode}-{settings.backend}-{time.strftime('%Y%m%d-%H%M')}"
    out_dir = DATA_DIR / "eval" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    examples, _ = load_financebench(FINANCEBENCH_RAW)
    if not args.all_doc_types:
        examples = [e for e in examples if e.doc_type == "10k"]
    examples = examples[: args.limit] if args.limit else examples
    print(f"Evaluating {llm.name} ({args.mode}) on {len(examples)} questions -> {out_dir}")

    scored: list[Scored] = []
    errors: list[dict[str, str]] = []
    records: list[dict[str, Any]] = []
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for i, ex in enumerate(examples, start=1):
            try:
                res = service.answer(
                    AskRequest(
                        question=ex.question,
                        context=evidence_context(ex) if args.mode == "oracle" else None,
                    )
                )
            except Exception as e:  # one bad question must not lose a 10-minute run
                errors.append({"id": ex.id, "error": f"{type(e).__name__}: {e}"[:300]})
                print(f"[{i}/{len(examples)}] ERROR {type(e).__name__}: skipped")
                continue
            refused = res.reason in {"model_refused", "off_topic", "prompt_injection", "no_sources"}
            row = Scored(
                id=ex.id,
                group=ex.question_type,
                refused=refused,
                cited=res.reason != "missing_citation" and not refused,
                grounded=res.reason is None,
                number_match=number_match(final_answer(res.answer), ex.answer),
                token_f1=token_f1(res.answer, ex.answer),
            )
            scored.append(row)
            record = {
                "id": ex.id,
                "company": ex.company,
                "in_training_companies": ex.company in TRAIN_OVERLAP,
                "question_type": ex.question_type,
                "question": ex.question,
                "gold": ex.answer,
                "answer_kind": answer_kind(ex.answer),
                "prediction": res.answer,
                "reason": res.reason,
                "verification": res.verification,
                "latency_ms": res.latency_ms,
                **{k: v for k, v in row.__dict__.items() if k not in {"id", "group"}},
            }
            records.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(examples)}] {res.latency_ms / 1000:.1f}s reason={res.reason}")

    company = {e.id: e.company for e in examples}
    gold = {e.id: e.answer for e in examples}
    overlap = [s for s in scored if company[s.id] in TRAIN_OVERLAP]
    other = [s for s in scored if company[s.id] not in TRAIN_OVERLAP]
    latencies = sorted(r["latency_ms"] for r in records)
    summary = {
        "run_name": run_name,
        "model": llm.name,
        "mode": args.mode,
        "prompt_format": settings.prompt_format,
        "answer_format": settings.answer_format,
        "avg_latency_s": round(sum(latencies) / len(latencies) / 1000, 2) if latencies else None,
        "p90_latency_s": round(latencies[int(0.9 * (len(latencies) - 1))] / 1000, 2)
        if latencies
        else None,
        "decoding": DecodingParams.from_settings(settings).__dict__,
        "index": index_fingerprint(settings.library_dir) if args.mode == "rag" else None,
        # The gate: number_match on "number" answers (see finsight.evals.scoring).
        "by_answer_kind": by_group([replace(s, group=answer_kind(gold[s.id])) for s in scored]),
        "by_question_type": by_group(scored),
        "companies_in_training": by_group(overlap)["all"],
        "companies_not_in_training": by_group(other)["all"],
        "errors": errors,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
