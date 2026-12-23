"""Show what the model saw and said for one question (no guardrails).

Run inside the app image so it uses the same weights, index and threads:
    docker run --rm -v "${PWD}/scripts:/dbg" finsight-llm \
        python /dbg/debug_answer.py "What was Apple's total revenue in fiscal 2026?"

For a company that is not in the library, load it from SEC EDGAR first
(needs FINSIGHT_SEC_EDGAR_USER_AGENT); its text is saved to data/debug/:
    uv run python scripts/debug_answer.py --add TSLA "What were Tesla's total revenues in 2025?"

To test passage splitting on a company that is already in the library, --fresh
downloads its latest 10-K and searches only that new copy:
    uv run python scripts/debug_answer.py --add GOOGL --fresh "Alphabet total revenues 2025?"
"""

from __future__ import annotations

import argparse

from finsight.api import build_loader, build_retriever
from finsight.config import Settings, get_settings
from finsight.llm import DecodingParams, build_llm
from finsight.paths import DATA_DIR
from finsight.prompts import build_messages
from finsight.rag.index import Chunk
from finsight.service import Retriever


def save_chunks(ticker: str, chunks: list[Chunk]) -> None:
    path = DATA_DIR / "debug" / f"{ticker.upper()}_chunks.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(f"### {c.label}\n{c.text}" for c in chunks), encoding="utf-8")
    print(f"chunks saved to {path}")


def fresh_retriever(settings: Settings, retriever: Retriever, ticker: str) -> Retriever:
    """The ticker's latest 10-K, split with the current code, as the only document."""
    from finsight.rag.edgar import EdgarClient
    from finsight.rag.filings import filing_chunks
    from finsight.rag.index import HybridIndex
    from finsight.rag.live import _limit
    from finsight.rag.parse import html_to_text
    from finsight.rag.retriever import LibraryRetriever, apply_profile

    if "@" not in settings.sec_edgar_user_agent:
        raise SystemExit("set FINSIGHT_SEC_EDGAR_USER_AGENT (with an email) first")
    edgar = EdgarClient(settings.sec_edgar_user_agent)
    ref = edgar.find_10k(ticker)
    chunks = _limit(filing_chunks(ref, html_to_text(edgar.fetch_html(ref))), 1500)
    print(f"FRESH {ref.ticker}: {ref.company}, fiscal {ref.fiscal_year} ({len(chunks)} passages)")
    save_chunks(ticker, chunks)
    index = HybridIndex.build(chunks, retriever.index.embedder)  # type: ignore[attr-defined]
    fresh = LibraryRetriever(index, k=settings.retrieval_k, min_similarity=settings.min_similarity)
    return apply_profile(fresh, settings.search_profile)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("question", nargs="*")
    p.add_argument("--add", help="ticker to load from SEC EDGAR before asking")
    p.add_argument(
        "--fresh", action="store_true", help="with --add: search only a new download of it"
    )
    a = p.parse_args()
    question = " ".join(a.question) or "What was Apple's total revenue in fiscal 2026?"
    settings = get_settings()
    retriever = build_retriever(settings)

    if a.add and a.fresh:
        retriever = fresh_retriever(settings, retriever, a.add)
    elif a.add:
        loader = build_loader(settings, retriever)
        if loader is None:
            raise SystemExit("set FINSIGHT_SEC_EDGAR_USER_AGENT (and build the library) first")
        status = loader.run_now(a.add)
        print(f"LOAD {a.add}: {status.state}: {status.message} ({status.chunks} passages)")
        added_of = getattr(loader.index, "added", None)  # in-memory store only
        added = added_of().get(a.add.upper()) if added_of else None
        if added:
            save_chunks(a.add, added.chunks)

    hits = retriever.search(question, None) if hasattr(retriever, "search") else []
    for h in hits:
        print(f"  hit {h.chunk.label}  dense={h.dense:.3f}  fused={h.score:.4f}")
    passages = retriever.retrieve(question, None)
    print(f"QUESTION: {question}\nRETRIEVED {len(passages)} passages")
    for i, psg in enumerate(passages, start=1):
        text = " ".join(psg.text.split())
        print(f"\n--- [Source {i}] {psg.source} ({len(psg.text)} chars)\n{text[:600]}")
    params = DecodingParams.from_settings(settings)
    messages = build_messages(question, [psg.text for psg in passages], settings.answer_format)
    out = build_llm(settings).generate(messages, params)
    print(f"\n=== RAW MODEL OUTPUT\n{out.text}")


if __name__ == "__main__":
    main()
