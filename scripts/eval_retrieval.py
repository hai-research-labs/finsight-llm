"""Measure retrieval on FinanceBench: does the 10-K library return the evidence page?

    uv run python scripts/build_library.py --financebench      # once: adds the cited filings
    uv run python scripts/eval_retrieval.py --run-name bge-k8

For each 10-K question the retriever runs exactly as in the app (company and year
detected from the question, hybrid search), and we record the rank of the first
chunk that overlaps FinanceBench's evidence page. No model is involved, so this
takes about a minute.

Reported:
- coverage: the cited filing is in the library at all (else retrieval cannot win)
- company_detected: the question's company was recognised (filters the search)
- recall@k: evidence found in the top k chunks, for k = 1, 4 (the app's k) and max k
- mrr: mean reciprocal rank of the first hit

Writes data/eval/<run>/retrieval.jsonl and retrieval_summary.json.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Sequence

from finsight.config import get_settings
from finsight.data import FinanceBenchExample, load_financebench
from finsight.data.companies import FINANCEBENCH_TICKERS
from finsight.evaluation import first_hit_rank
from finsight.paths import DATA_DIR, FINANCEBENCH_RAW
from finsight.rag.index import FastEmbedder, HybridIndex
from finsight.rag.retriever import LibraryRetriever, apply_profile, detect_tickers, make_reranker
from finsight.rag.store import QdrantIndex, connect


def target_filing(ex: FinanceBenchExample) -> tuple[str, int] | None:
    m = re.search(r"_(\d{4})_10K$", ex.doc_name, re.IGNORECASE)
    ticker = FINANCEBENCH_TICKERS.get(ex.company)
    return (ticker, int(m.group(1))) if m and ticker else None


def summarize(rows: Sequence[dict[str, object]], ks: Sequence[int]) -> dict[str, float | int]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    ranks = [r["rank"] for r in rows]
    out: dict[str, float | int] = {
        "n": n,
        "coverage": sum(bool(r["in_library"]) for r in rows) / n,
        "company_detected": sum(bool(r["company_detected"]) for r in rows) / n,
    }
    for k in ks:
        out[f"recall@{k}"] = sum(isinstance(x, int) and x <= k for x in ranks) / n
    out["mrr"] = sum(1 / x for x in ranks if isinstance(x, int)) / n
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--max-k", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.3, help="shingle overlap for a hit")
    args = parser.parse_args()

    settings = get_settings()
    index: HybridIndex | QdrantIndex
    if settings.qdrant_url:  # FINSIGHT_QDRANT_URL: measure the Qdrant store instead
        index = QdrantIndex(
            connect(settings.qdrant_url), settings.qdrant_collection, FastEmbedder()
        )
        index.sync_library(settings.library_dir)
        library = {(t, y) for t, (_, years) in index.catalog().items() for y in years}
        n_chunks = index.count("library")
    else:
        index = HybridIndex.load(settings.library_dir, FastEmbedder())
        library = {(c.ticker, c.fiscal_year) for c in index.chunks}
        n_chunks = len(index.chunks)
    reranker = make_reranker(settings.rerank_model)  # FINSIGHT_RERANK_MODEL, off by default
    retriever = LibraryRetriever(
        index,  # type: ignore[arg-type]
        k=settings.retrieval_k,
        reranker=reranker,
        candidates=settings.rerank_candidates,
        rerank_mode=settings.rerank_mode,
    )
    apply_profile(retriever, settings.search_profile)  # FINSIGHT_SEARCH_PROFILE
    ks = sorted(k for k in {1, settings.retrieval_k, 8, args.max_k} if k <= args.max_k)

    examples, _ = load_financebench(FINANCEBENCH_RAW)
    examples = [e for e in examples if e.doc_type == "10k"]
    run_name = args.run_name or f"retrieval-{time.strftime('%Y%m%d-%H%M')}"
    out_dir = DATA_DIR / "eval" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{n_chunks} chunks, {len(library)} filings; {len(examples)} questions")

    rows: list[dict[str, object]] = []
    for ex in examples:
        target = target_filing(ex)
        ticker, year = target if target else ("", 0)
        # Retailers' fiscal years end in January, so FY2022 can be filed as 2023.
        in_library = target is not None and (
            (ticker, year) in library or (ticker, year + 1) in library
        )
        start = time.perf_counter()
        hits = retriever.search(ex.question, None, k=args.max_k)
        search_ms = (time.perf_counter() - start) * 1000
        rank = first_hit_rank(
            [h.chunk.text for h in hits], [ev.text for ev in ex.evidence], args.threshold
        )
        rows.append(
            {
                "id": ex.id,
                "company": ex.company,
                "question_type": ex.question_type,
                "question": ex.question,
                "target": f"{ticker} FY{year}" if target else None,
                "in_library": in_library,
                "company_detected": ticker in detect_tickers(ex.question, index.companies),
                "rank": rank,
                "search_ms": round(search_ms),
                "top_dense": round(max((h.dense for h in hits), default=0.0), 3),
                "retrieved": [h.chunk.label for h in hits],
            }
        )

    with (out_dir / "retrieval.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    covered = [r for r in rows if r["in_library"]]
    summary = {
        "run_name": run_name,
        "embedder": index.embedder.name,
        "chunks": n_chunks,
        "store": "qdrant" if settings.qdrant_url else "memory",
        "search_profile": settings.search_profile,
        "reranker": f"{reranker.name} ({settings.rerank_mode})" if reranker else None,
        "max_k": args.max_k,
        "avg_search_ms": round(sum(int(str(r["search_ms"])) for r in rows) / max(len(rows), 1)),
        "threshold": args.threshold,
        "all": summarize(rows, ks),
        "filing_in_library": summarize(covered, ks),
        "by_question_type": {
            t: summarize([r for r in covered if r["question_type"] == t], ks)
            for t in sorted({str(r["question_type"]) for r in covered})
        },
    }
    (out_dir / "retrieval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
