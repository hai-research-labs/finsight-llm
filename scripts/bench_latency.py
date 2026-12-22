"""CPU latency of the served model: time to first token (TTFT) and time per
output token (TPOT), on real library questions, the way the app builds prompts.

Run inside the production image, limited to the Space's 2 vCPUs, with the repo
mounted so results land in data/eval/latency/:

    docker run --rm --cpus=2 -v ${PWD}:/work -w /work finsight-llm:gemma \
        python scripts/bench_latency.py --name space-2cpu --threads 2 --batch 512

Each --threads / --batch / --k combination loads the model once and answers
every question. The first question warms up and is not counted; later ones
reuse the cached system prompt, as a running server does. TTFT is dominated by
reading the prompt (~2,000-3,000 tokens of 10-K passages), TPOT by the model
size, so they respond to different knobs.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import time
from pathlib import Path
from typing import Any

from finsight.api import build_retriever
from finsight.config import Settings
from finsight.prompts import RawFormat, build_messages, render_raw
from finsight.rag.retriever import LibraryRetriever

QUESTIONS = [
    "What was Apple's total revenue in fiscal 2026?",
    "What was Apple's gross margin in fiscal 2026?",
    "How much net income did Microsoft report in FY2026?",
    "What was NVIDIA's operating margin in fiscal 2026?",
    "What was Amazon's net income in FY2025?",
    "What was Meta's revenue growth from FY2024 to FY2025?",
    "What was Tesla's total revenue in 2025?",
    "What was JPMorgan's net income in FY2025?",
    "What was Alphabet's operating income in 2025?",
]


def run(llm: Any, prompt: str, stop: str, max_tokens: int) -> dict[str, float | int]:
    tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=True, special=True)
    start = time.perf_counter()
    first = None
    n = 0
    for _ in llm.create_completion(
        prompt=tokens, max_tokens=max_tokens, temperature=0.0, stop=[stop], stream=True
    ):
        n += 1
        if first is None:
            first = time.perf_counter()
    end = time.perf_counter()
    first = first or end
    return {
        "prompt_tokens": len(tokens),
        "output_tokens": n,
        "ttft_s": first - start,
        "tpot_s": (end - first) / max(n - 1, 1),
        "total_s": end - start,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="results file name")
    parser.add_argument("--threads", type=int, nargs="+", default=[2])
    parser.add_argument("--batch", type=int, nargs="+", default=[512])
    parser.add_argument("--k", type=int, nargs="+", default=[4], help="passages per prompt")
    parser.add_argument("--flash-attn", type=int, nargs="+", default=[0], choices=[0, 1])
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument(
        "--verbose", action="store_true", help="llama.cpp logs, e.g. 'prefix-match hit'"
    )
    args = parser.parse_args()

    from llama_cpp import Llama

    settings = Settings()
    retriever = build_retriever(settings)
    if not isinstance(retriever, LibraryRetriever):
        raise SystemExit("No 10-K library found: run inside the image (FINSIGHT_LIBRARY_DIR)")
    fmt: RawFormat = "gemma4" if settings.prompt_format == "gemma4" else "llama3"
    results = []
    grid = itertools.product(args.threads, args.batch, args.k, args.flash_attn)
    for threads, batch, k, fa in grid:
        # n_ubatch = n_batch: the prompt is processed in chunks of this many tokens.
        llm = Llama(
            model_path=str(settings.gguf_path),
            n_ctx=settings.n_ctx,
            n_threads=threads,
            n_batch=batch,
            n_ubatch=batch,
            flash_attn=bool(fa),
            verbose=args.verbose,
        )
        rows = []
        for i, q in enumerate(QUESTIONS):
            passages = [h.chunk.text for h in retriever.search(q, None, k=k)]
            messages = build_messages(q, passages, settings.answer_format)
            prompt, stop = render_raw(messages, fmt)
            row = run(llm, prompt, stop, args.max_tokens)
            print(f"t={threads} b={batch} k={k} fa={fa} q{i}: {row}", flush=True)
            if i:  # the first question warms up
                rows.append(row)
        summary = {
            "threads": threads,
            "batch": batch,
            "k": k,
            "flash_attn": bool(fa),
            **{
                f"median_{m}": round(statistics.median(float(r[m]) for r in rows), 3)
                for m in ("prompt_tokens", "output_tokens", "ttft_s", "tpot_s", "total_s")
            },
            "prompt_tok_per_s": round(
                statistics.median(float(r["prompt_tokens"]) / float(r["ttft_s"]) for r in rows), 1
            ),
            "output_tok_per_s": round(1 / statistics.median(float(r["tpot_s"]) for r in rows), 1),
        }
        print(json.dumps(summary), flush=True)
        results.append(summary)
        del llm

    out = Path("data/eval/latency") / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"model": settings.gguf_path.name, "results": results}, indent=2) + "\n"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
