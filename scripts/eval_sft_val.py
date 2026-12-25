"""Compare two Ollama models on the held-out SFT validation set (in-distribution).

    uv run python scripts/eval_sft_val.py --models llama3.2:3b finsight-ft --limit 300

Why this exists: on FinanceBench the fine-tune lost to base. This answers the
next question: did SFT learn its own task at all? The validation set has the
same shape as training (short paragraphs + distractors, 7 companies never seen
in training). If the fine-tune wins here but loses on FinanceBench, the method
works and the training data is the problem (distribution shift). If it loses
here too, the training setup itself is broken.

Metrics per model:
- answer examples: number_match / token_f1 against the gold answer, cited the
  right source, refused wrongly;
- refusal examples (answer not in the sources): refused correctly.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import httpx

from finsight.evals.scoring import number_match, token_f1
from finsight.paths import DATA_DIR

REFUSAL = "insufficient verified data"
_SOURCE = re.compile(r"\[Source (\d+)\]")


def load(path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    random.Random(0).shuffle(rows)  # mix companies and refusal examples, same sample every run
    return rows[:limit] if limit else rows


def ask(client: httpx.Client, model: str, messages: list[dict[str, str]]) -> str:
    resp = client.post(
        "/api/chat",
        json={
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "repeat_penalty": 1.1,
                "num_predict": 256,
                "num_ctx": 8192,
            },
        },
    )
    resp.raise_for_status()
    data: dict[str, Any] = resp.json()
    return str(data["message"]["content"]).strip()


def score(rows: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    ans = [(r, p) for r, p in zip(rows, preds, strict=True) if r["kind"] == "answer"]
    ref = [(r, p) for r, p in zip(rows, preds, strict=True) if r["kind"] == "refusal"]

    def refused(p: str) -> bool:
        return REFUSAL in p.lower()

    nm = [number_match(p, r["messages"][-1]["content"]) for r, p in ans]
    nm_known = [x for x in nm if x is not None]
    right_source = 0
    for r, p in ans:
        gold_src = set(_SOURCE.findall(r["messages"][-1]["content"]))
        right_source += bool(gold_src & set(_SOURCE.findall(p)))
    n_ans = max(len(ans), 1)
    return {
        "n_answer": len(ans),
        "n_refusal": len(ref),
        "number_match": round(sum(nm_known) / max(len(nm_known), 1), 3),
        "token_f1": round(
            sum(token_f1(p, r["messages"][-1]["content"]) for r, p in ans) / n_ans, 3
        ),
        "right_source": round(right_source / n_ans, 3),
        "wrong_refusal": round(sum(refused(p) for _, p in ans) / n_ans, 3),
        "correct_refusal": round(sum(refused(p) for _, p in ref) / max(len(ref), 1), 3),
        "avg_answer_chars": round(sum(len(p) for _, p in ans) / n_ans),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=["llama3.2:3b", "finsight-ft"])
    parser.add_argument("--val-file", type=Path, default=DATA_DIR / "processed/sft_val.jsonl")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--run-name", default="sft-val")
    args = parser.parse_args()

    rows = load(args.val_file, args.limit)
    out_dir = DATA_DIR / "eval" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(base_url=args.ollama_url, timeout=120.0)

    summary: dict[str, Any] = {}
    for model in args.models:
        preds = []
        with (out_dir / f"{model.replace(':', '_')}.jsonl").open("w", encoding="utf-8") as f:
            for i, r in enumerate(rows, 1):
                pred = ask(client, model, r["messages"][:-1])
                preds.append(pred)
                f.write(
                    json.dumps(
                        {
                            "kind": r["kind"],
                            "gold": r["messages"][-1]["content"],
                            "prediction": pred,
                        }
                    )
                    + "\n"
                )
                if i % 50 == 0:
                    print(f"{model}: {i}/{len(rows)}")
        summary[model] = score(rows, preds)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
