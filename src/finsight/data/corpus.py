"""Download 10-Ks + XBRL company facts for a list of tickers and index the chunks.

Used by the SFT data builder (scripts/build_sft_corpus.py) and the held-out test set
(scripts/build_heldout.py), each into its own work directory, so neither touches
the serving library. Layout of `work_dir`:

    filings.json        ticker -> company, fiscal_year, accession
    facts/<TICKER>.json  SEC company facts (XBRL)
    index/              hybrid search index over the filing chunks
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from finsight.rag.index import Chunk, FastEmbedder, HybridIndex
from finsight.rag.parse import chunk_text, html_to_text, split_sections
from finsight.sec.edgar import EdgarClient, EdgarError


def download_corpus(
    client: EdgarClient, tickers: list[str], max_words: int, work_dir: Path
) -> None:
    (work_dir / "facts").mkdir(parents=True, exist_ok=True)
    filings: dict[str, Any] = {}
    chunks: list[Chunk] = []
    for ticker in tickers:
        try:
            ref = client.find_10k(ticker)
            facts = client.company_facts(ref.cik)
            html = client.fetch_html(ref)
        except EdgarError as e:
            print(f"skip {ticker}: {e}")
            continue
        (work_dir / "facts" / f"{ticker}.json").write_text(json.dumps(facts), "utf-8")
        filings[ticker] = {
            "company": ref.company, "fiscal_year": ref.fiscal_year, "accession": ref.accession,
        }  # fmt: skip
        n = 0
        for section in split_sections(html_to_text(html)):
            label = f"Item {section.item}. {section.title}" if section.item else section.title
            for i, piece in enumerate(chunk_text(section.text, max_words=max_words)):
                chunks.append(
                    Chunk(
                        f"{ticker}-{ref.fiscal_year}-{section.item or 'doc'}-{i}",
                        ticker, ref.company, ref.fiscal_year, label, piece,
                    )
                )  # fmt: skip
                n += 1
        print(f"{ticker} FY{ref.fiscal_year}: {n} chunks")
    (work_dir / "filings.json").write_text(json.dumps(filings, indent=2), "utf-8")
    print(f"Embedding {len(chunks)} chunks...")
    HybridIndex.build(chunks, FastEmbedder()).save(work_dir / "index")


def load_facts(work_dir: Path, ticker: str) -> dict[str, Any]:
    facts: dict[str, Any] = json.loads((work_dir / "facts" / f"{ticker}.json").read_text("utf-8"))
    return facts
