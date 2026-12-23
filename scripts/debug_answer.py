"""Show what the model saw and said for one question (no guardrails).

Run inside the app image so it uses the same weights, index and threads:
    docker run --rm -v "${PWD}/scripts:/dbg" finsight-llm \
        python /dbg/debug_answer.py "What was Apple's total revenue in fiscal 2026?"

For a company that is not in the library, load it from SEC EDGAR first
(needs FINSIGHT_SEC_EDGAR_USER_AGENT); its text is saved to data/debug/:
    uv run python scripts/debug_answer.py --add TSLA "What were Tesla's total revenues in 2025?"
"""

from __future__ import annotations

import argparse

from finsight.api import build_loader, build_retriever
from finsight.config import get_settings
from finsight.llm import DecodingParams, build_llm
from finsight.paths import DATA_DIR
from finsight.prompts import build_messages


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("question", nargs="*")
    p.add_argument("--add", help="ticker to load from SEC EDGAR before asking")
    a = p.parse_args()
    question = " ".join(a.question) or "What was Apple's total revenue in fiscal 2026?"
    settings = get_settings()
    retriever = build_retriever(settings)

    if a.add:
        loader = build_loader(settings, retriever)
        if loader is None:
            raise SystemExit("set FINSIGHT_SEC_EDGAR_USER_AGENT (and build the library) first")
        status = loader.run_now(a.add)
        print(f"LOAD {a.add}: {status.state}: {status.message} ({status.chunks} passages)")
        added = loader.index.added().get(a.add.upper())
        if added:
            path = DATA_DIR / "debug" / f"{a.add.upper()}_chunks.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                "\n\n".join(f"### {c.label}\n{c.text}" for c in added.chunks), encoding="utf-8"
            )
            print(f"chunks saved to {path}")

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
