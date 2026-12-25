"""Search-quality harness: answer-bearing recall@k and one-at-a-time ablations.

    $env:SEC_EDGAR_USER_AGENT="Your Name you@example.com"
    uv run python scripts/eval_search.py --download          # once: 10-Ks + XBRL facts
    uv run python scripts/eval_search.py                     # every configuration
    uv run python scripts/eval_search.py --configs baseline words-450 --limit 10

What is measured (finsight.evals.search): for each question built from a company's
XBRL data, the rank by which the search results show every number the answer
needs. recall@k = share of questions answered-bearing within the top k passages.
The app passes k = 4 passages to the model.

Companies: the held-out set's (data/heldout/filings.json, same filings, so no
model or earlier search tuning has seen them). No model runs; each configuration
re-splits and re-embeds the filings (about 1-3 minutes on CPU each).

Baseline question variants (robustness):
    plain       the held-out wording ("Using the income statement, how much ...")
    casual      "applied materials total revenue 2024"
    typo        the casual wording with the line item misspelt ("total revene")
    typo_fixed  the typo question after finsight.rag.normalize spelling correction
    everyday    plain words ("how much cash did applied materials generate ...")
    everyday2   other plain words, which the search vocabulary was not written for

Writes data/eval/search/<run>/rows.jsonl and summary.json, and prints a table.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from finsight.data.companies import HELDOUT_TICKERS
from finsight.data.corpus import load_facts
from finsight.evals.search import (
    BASELINE,
    DEFAULT_GRID,
    VARIANTS,
    CachedEmbedder,
    Filing,
    Question,
    compare,
    config_by_name,
    questions_for,
    run_config,
    summarize_rows,
)
from finsight.paths import DATA_DIR
from finsight.rag.index import FastEmbedder
from finsight.rag.parse import html_to_text
from finsight.sec.edgar import EdgarClient, EdgarError
from finsight.sec.facts import select_facts

WORK_DIR = DATA_DIR / "search_eval"
HELDOUT_FILINGS = DATA_DIR / "heldout" / "filings.json"


def download(work_dir: Path) -> None:
    """Fetch each held-out filing's text and the company's XBRL facts."""
    client = EdgarClient(os.environ.get("SEC_EDGAR_USER_AGENT", ""))
    wanted: dict[str, Any] = (
        json.loads(HELDOUT_FILINGS.read_text("utf-8"))
        if HELDOUT_FILINGS.exists()
        else {t: {} for t in HELDOUT_TICKERS}
    )
    (work_dir / "text").mkdir(parents=True, exist_ok=True)
    (work_dir / "facts").mkdir(parents=True, exist_ok=True)
    filings: dict[str, Any] = {}
    for ticker, f in wanted.items():
        try:
            ref = client.find_10k(ticker, f.get("fiscal_year"))
            (work_dir / "facts" / f"{ticker}.json").write_text(
                json.dumps(client.company_facts(ref.cik)), "utf-8"
            )
            text = html_to_text(client.fetch_html(ref))
        except EdgarError as e:
            print(f"skip {ticker}: {e}")
            continue
        (work_dir / "text" / f"{ticker}.txt").write_text(text, "utf-8")
        filings[ticker] = {
            "company": ref.company, "fiscal_year": ref.fiscal_year, "accession": ref.accession,
        }  # fmt: skip
        print(f"{ticker} FY{ref.fiscal_year}: {len(text.split()):,} words")
    (work_dir / "filings.json").write_text(json.dumps(filings, indent=2), "utf-8")


def load(work_dir: Path, limit: int | None) -> tuple[list[Filing], list[Question]]:
    meta: dict[str, Any] = json.loads((work_dir / "filings.json").read_text("utf-8"))
    filings, questions = [], []
    for ticker, f in list(meta.items())[:limit]:
        filing = Filing(
            ticker, f["company"], int(f["fiscal_year"]),
            (work_dir / "text" / f"{ticker}.txt").read_text("utf-8"),
        )  # fmt: skip
        filings.append(filing)
        questions += questions_for(
            filing, select_facts(load_facts(work_dir, ticker), f["accession"])
        )
    return filings, questions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--download", action="store_true", help="fetch filings and stop")
    parser.add_argument("--configs", nargs="*", default=[c.name for c in DEFAULT_GRID])
    parser.add_argument("--limit", type=int, default=None, help="first N companies only")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--k", type=int, default=4, help="k used for the comparison column")
    args = parser.parse_args()

    if args.download:
        download(WORK_DIR)
        return
    configs = config_by_name(args.configs)
    if configs[0].name != BASELINE.name:
        configs = [BASELINE, *[c for c in configs if c.name != BASELINE.name]]
    filings, questions = load(WORK_DIR, args.limit)
    print(f"{len(filings)} filings, {len(questions)} questions")

    run = args.run_name or f"search-{time.strftime('%Y%m%d-%H%M')}"
    out_dir = DATA_DIR / "eval" / "search" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    embedder = CachedEmbedder(FastEmbedder())

    all_rows: list[dict[str, object]] = []
    for cfg in configs:
        start = time.perf_counter()
        # The wording variants are asked in the baseline only.
        variants = VARIANTS if cfg.name == BASELINE.name else ("plain",)
        rows = run_config(cfg, filings, questions, embedder, variants)
        all_rows += rows
        print(f"{cfg.name}: {time.perf_counter() - start:.0f} s")

    with (out_dir / "rows.jsonl").open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Questions whose numbers some configuration's passages print with their label.
    # Every config is scored on this same set, so one that separates a number from
    # its label pays for it, and no config is favoured by the choice of questions.
    base_ids = {r["id"] for r in all_rows if r["variant"] == "plain" and r["in_filing"]}
    base = sorted(
        [r for r in all_rows if r["config"] == BASELINE.name and r["variant"] == "plain"
         and r["id"] in base_ids],
        key=lambda r: str(r["id"]),
    )  # fmt: skip
    summary: dict[str, Any] = {
        "run": run,
        "filings": len(filings),
        "questions": len(questions),
        "answerable_in_filing": len(base_ids),
        "k_compared": args.k,
        "configs": {},
        "variants": {},
        "by_kind": {},
    }
    for cfg in configs:
        rows = sorted(
            [r for r in all_rows if r["config"] == cfg.name and r["variant"] == "plain"
             and r["id"] in base_ids],
            key=lambda r: str(r["id"]),
        )  # fmt: skip
        entry: dict[str, Any] = {"settings": cfg.__dict__, **summarize_rows(rows)}
        if cfg.name != BASELINE.name:
            entry["vs_baseline"] = compare(
                [r["rank"] for r in base],  # type: ignore[misc]
                [r["rank"] for r in rows],  # type: ignore[misc]
                args.k,
            )
        summary["configs"][cfg.name] = entry
    # Wording variants, for each config that ran them, against the baseline's plain run.
    for cfg_name in dict.fromkeys(str(r["config"]) for r in all_rows if r["variant"] != "plain"):
        per: dict[str, Any] = {}
        for variant in VARIANTS:
            rows = sorted(
                [r for r in all_rows if r["config"] == cfg_name and r["variant"] == variant
                 and r["id"] in base_ids],
                key=lambda r: str(r["id"]),
            )  # fmt: skip
            entry = dict(summarize_rows(rows))
            asked = {r["id"] for r in rows}  # the everyday variants cover fewer items
            if not (cfg_name == BASELINE.name and variant == "plain"):
                entry["vs_baseline_plain"] = compare(
                    [r["rank"] for r in base if r["id"] in asked],  # type: ignore[misc]
                    [r["rank"] for r in rows],  # type: ignore[misc]
                    args.k,
                )
            per[variant] = entry
        summary["variants"][cfg_name] = per
    for kind in ("lookup", "calc", "multi"):
        summary["by_kind"][kind] = summarize_rows([r for r in base if r["kind"] == kind])
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")

    k = args.k
    print(f"\nAnswer-bearing recall on {len(base_ids)} answerable questions ({run})")
    print(
        f"{'config':<20} {'@1':>6} {'@2':>6} {'@4':>6} {'@8':>6}  {'words@4':>7}  vs baseline @{k}"
    )
    for name, e in summary["configs"].items():
        vs = e.get("vs_baseline")
        tail = f"+{vs['only_this']} / -{vs['only_baseline']}  p={vs['mcnemar_p']:.3f}" if vs else ""
        print(
            f"{name:<20} {e['recall@1']:>6.1%} {e['recall@2']:>6.1%} {e['recall@4']:>6.1%} "
            f"{e['recall@8']:>6.1%}  {e['avg_words_top4']:>7}  {tail}"
        )
    for cfg_name, per in summary["variants"].items():
        print(f"\n{cfg_name} by wording (vs baseline, formal wording)")
        for name, e in per.items():
            vs = e.get("vs_baseline_plain")
            tail = (
                f"+{vs['only_this']} / -{vs['only_baseline']}  p={vs['mcnemar_p']:.3f}"
                if vs
                else ""
            )
            found = f"company found {e['company_detected']:.0%}"
            print(f"{name:<20} @4 {e['recall@4']:>6.1%}  {found}  {tail}")
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()
