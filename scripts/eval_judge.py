"""Judge the descriptive answers of an evaluation run with Ragas and a local model.

    ollama pull qwen2.5:7b
    uv run --group judge python scripts/eval_judge.py rag-search-v2
    uv run --group judge python scripts/eval_judge.py rag-search-v2 --judge gemma4:e4b

Reads data/eval/<run>/predictions.jsonl (scripts/evaluate.py) and scores the
FinanceBench questions whose answer is text or a judgment (finsight.evals.judge):
faithfulness to the passages the model was given, and accuracy against the
reference answer. The passages are found again with the current search, so
run this on the same version of the code as the run; for an oracle run
they are FinanceBench's evidence pages, as in evaluate.py.

Writes data/eval/<run>/judge.jsonl and judge_summary.json. The judge is a
different model from the one answering (by default Qwen2.5 7B on Ollama), so
it does not grade its own answers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from typing import Any

from finsight.data import load_financebench
from finsight.evals.judge import Item, judge, record, select, summarize
from finsight.paths import DATA_DIR, FINANCEBENCH_RAW


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="run name under data/eval/")
    parser.add_argument("--judge", default="qwen2.5:7b", help="Ollama model that judges")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    # Ragas sends usage statistics to its developers unless told not to.
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    # Ragas is a separate dependency group (it pulls in LangChain): imported here.
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerAccuracy, Faithfulness

    run_dir = DATA_DIR / "eval" / args.run
    with (run_dir / "predictions.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    summary_in = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    items = select(rows)[: args.limit] if args.limit else select(rows)

    examples = {e.id: e for e in load_financebench(FINANCEBENCH_RAW)[0]}

    if summary_in.get("mode") == "oracle":

        def contexts(item: Item) -> list[str]:
            return [ev.text for ev in examples[item.id].evidence]

    else:
        from finsight.api import build_retriever
        from finsight.config import get_settings

        retriever = build_retriever(get_settings())

        def contexts(item: Item) -> list[str]:
            return [p.text for p in retriever.retrieve(item.question, None)]

    client = AsyncOpenAI(base_url=args.base_url, api_key="ollama")
    # Faithfulness lists every claim of the answer as JSON; the default output limit
    # cut one long list short (IncompleteOutputException), so allow more tokens.
    llm = llm_factory(args.judge, provider="openai", client=client, max_tokens=4096, temperature=0)
    faithfulness = Faithfulness(llm=llm)
    accuracy = AnswerAccuracy(llm=llm)

    async def score(item: Item, passages: list[str]) -> tuple[float, float]:
        f = await faithfulness.ascore(
            user_input=item.question, response=item.answer, retrieved_contexts=passages
        )
        a = await accuracy.ascore(
            user_input=item.question, response=item.answer, reference=item.reference
        )
        return float(f.value), float(a.value)

    shown = sum(i.shown for i in items)
    print(
        f"Judging {shown} shown answers of {len(items)} descriptive questions in {args.run} "
        f"with {args.judge}"
    )
    out = run_dir / "judge.jsonl"
    with out.open("w", encoding="utf-8") as f:
        done = 0

        def on_done(result: Any) -> None:
            nonlocal done
            done += 1
            f.write(json.dumps(record(result)) + "\n")
            if result.shown:
                print(
                    f"[{done}/{len(items)}] faithfulness={result.faithfulness} "
                    f"accuracy={result.accuracy}"
                    + (f" ERROR {result.error}" if result.error else "")
                )

        results = asyncio.run(judge(items, contexts, score, on_done))
    summary = {"run": args.run, "judge": args.judge, **summarize(results)}
    (run_dir / "judge_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
