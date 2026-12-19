"""Download 10-K filings from SEC EDGAR and build the search index.

    $env:SEC_EDGAR_USER_AGENT="Your Name you@example.com"
    uv run python scripts/build_library.py                      # demo companies, latest 10-K
    uv run python scripts/build_library.py --financebench       # + filings FinanceBench cites
    uv run python scripts/build_library.py --tickers AAPL MSFT

Writes data/library/index/ (chunks.jsonl, embeddings.npy, meta.json) and the
extracted text per filing in data/library/text/ for inspection.
"""

from __future__ import annotations

import argparse
import os
import re

from finsight.data import load_financebench
from finsight.data.companies import FINANCEBENCH_TICKERS
from finsight.paths import DATA_DIR, FINANCEBENCH_RAW
from finsight.rag.edgar import EdgarClient, EdgarError, FilingRef
from finsight.rag.index import Chunk, FastEmbedder, HybridIndex
from finsight.rag.parse import chunk_text, html_to_text, split_sections

DEMO_TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM", "JNJ", "WMT", "KO"]
LIBRARY_DIR = DATA_DIR / "library"


def financebench_targets() -> list[tuple[str, int]]:
    examples, _ = load_financebench(FINANCEBENCH_RAW)
    targets = set()
    for ex in examples:
        m = re.search(r"_(\d{4})_10K$", ex.doc_name, re.IGNORECASE)
        ticker = FINANCEBENCH_TICKERS.get(ex.company)
        if m and ticker:
            targets.add((ticker, int(m.group(1))))
    return sorted(targets)


def filing_chunks(ref: FilingRef, html: str, max_words: int) -> list[Chunk]:
    text = html_to_text(html)
    (LIBRARY_DIR / "text").mkdir(parents=True, exist_ok=True)
    (LIBRARY_DIR / "text" / f"{ref.ticker}_{ref.fiscal_year}.txt").write_text(text, "utf-8")
    chunks = []
    for section in split_sections(text):
        label = f"Item {section.item}. {section.title}" if section.item else section.title
        for i, piece in enumerate(chunk_text(section.text, max_words=max_words)):
            chunks.append(
                Chunk(
                    id=f"{ref.ticker}-{ref.fiscal_year}-{section.item or 'doc'}-{i}",
                    ticker=ref.ticker,
                    company=ref.company,
                    fiscal_year=ref.fiscal_year,
                    section=label,
                    text=piece,
                )
            )
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tickers", nargs="*", default=None)
    parser.add_argument("--financebench", action="store_true")
    parser.add_argument("--max-words", type=int, default=300)
    args = parser.parse_args()

    client = EdgarClient(os.environ.get("SEC_EDGAR_USER_AGENT", ""))
    targets: list[tuple[str, int | None]] = [(t, None) for t in (args.tickers or DEMO_TICKERS)]
    if args.financebench:
        targets += financebench_targets()

    chunks: list[Chunk] = []
    seen: set[tuple[str, int]] = set()
    for ticker, year in targets:
        try:
            try:
                ref = client.find_10k(ticker, year)
            except EdgarError:
                if year is None:
                    raise
                # Retailers' fiscal years end in January: FY2022 can be reported as 2023.
                ref = client.find_10k(ticker, year + 1)
            if (ref.ticker, ref.fiscal_year) in seen:
                continue
            seen.add((ref.ticker, ref.fiscal_year))
            new = filing_chunks(ref, client.fetch_html(ref), args.max_words)
            chunks += new
            print(f"{ref.ticker} FY{ref.fiscal_year}: {len(new)} chunks  {ref.url}")
        except EdgarError as e:
            print(f"skip {ticker} {year or 'latest'}: {e}")

    print(f"Embedding {len(chunks)} chunks (first run downloads bge-small, ~130 MB)...")
    index = HybridIndex.build(chunks, FastEmbedder())
    index.save(LIBRARY_DIR / "index")
    print(f"Saved {LIBRARY_DIR / 'index'}")


if __name__ == "__main__":
    main()
