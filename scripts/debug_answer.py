"""Show what the model saw and said for one question (no guardrails).

Run inside the app image so it uses the same weights, index and threads:
    docker run --rm -v "${PWD}/scripts:/dbg" finsight-llm \
        python /dbg/debug_answer.py "What was Apple's total revenue in fiscal 2026?"
"""

from __future__ import annotations

import sys

from finsight.api import build_retriever
from finsight.config import get_settings
from finsight.llm import DecodingParams, build_llm
from finsight.prompts import build_messages


def main() -> None:
    question = " ".join(sys.argv[1:]) or "What was Apple's total revenue in fiscal 2026?"
    settings = get_settings()
    passages = build_retriever(settings).retrieve(question, None)
    print(f"QUESTION: {question}\nRETRIEVED {len(passages)} passages")
    for i, p in enumerate(passages, start=1):
        text = " ".join(p.text.split())
        print(f"\n--- [Source {i}] {p.source} ({len(p.text)} chars)\n{text[:600]}")
    params = DecodingParams.from_settings(settings)
    out = build_llm(settings).generate(build_messages(question, [p.text for p in passages]), params)
    print(f"\n=== RAW MODEL OUTPUT\n{out.text}")


if __name__ == "__main__":
    main()
