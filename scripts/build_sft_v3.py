"""SFT data v3: rejection-sampling self-distillation from the base model.

    ollama pull llama3.2:3b      # the base model, already used by the app
    uv run python scripts/build_sft_v3.py            # ~1.5 h on an RTX 2080, resumable
    uv run python scripts/build_sft_v3.py --limit 20 # quick look first

Why (docs/engineering-log.md, v2 entry): v2 taught short hand-written templates
and the model lost the step-by-step reasoning base already had. v3 keeps the
base model's own words: base answers every v1/v2 training prompt, and an answer
is kept only if it is verified correct (its numbers include the gold result),
cites a source, and was not cut off. Training on those adds consistency and
grounding without replacing how the model reasons. Refusal examples keep the
exact refusal sentence. Known as rejection sampling / STaR / RFT.

Output: data/processed/sft_v3_{train,val}.jsonl and sft_v3_stats.json. The raw
generations are cached in data/sft_v3/generations.jsonl, so a stopped run resumes.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from finsight.evaluation import normalize, number_match
from finsight.paths import DATA_DIR, PROCESSED_DIR
from finsight.prompts import REFUSAL

WORK = DATA_DIR / "sft_v3"
_SOURCE_TAG = re.compile(r"\[Source \d+\]")
_NUM = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?%?")


def gold_result(answer: str) -> str:
    """The final number of a gold answer: '... = 31.5%. [Source 2]' -> '31.5%'.
    Operands appear earlier in the answer, so only the last number counts."""
    nums = _NUM.findall(_SOURCE_TAG.sub("", answer))
    return nums[-1] if nums else answer


def generate(
    client: httpx.Client, model: str, messages: list[dict[str, str]], temperature: float
) -> tuple[str, int]:
    resp = client.post(
        "/api/chat",
        json={
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "repeat_penalty": 1.1,
                "num_predict": 384,
                "num_ctx": 8192,
                "seed": 7,
            },
        },
    )
    resp.raise_for_status()
    data: dict[str, Any] = resp.json()
    return str(data["message"]["content"]).strip(), int(data.get("eval_count") or 0)


def covers(answer: str, gold: str, min_recall: float = 0.6) -> bool:
    """For text answers: most gold words appear in the (longer) generated answer."""
    gold_words, answer_words = set(normalize(gold)), set(normalize(answer))
    return bool(gold_words) and len(gold_words & answer_words) / len(gold_words) >= min_recall


def accept(row: dict[str, Any], answer: str, tokens: int) -> str | None:
    """None if kept, else the reason it was rejected."""
    if tokens >= 380:
        return "cut_off"
    if REFUSAL.lower() in answer.lower():
        return "refused"
    if not _SOURCE_TAG.search(answer):
        return "no_citation"
    gold = row["messages"][-1]["content"]
    gold = _SOURCE_TAG.sub("", gold)
    target = gold_result(gold) if row.get("source") == "v2" else gold
    matched = number_match(answer, target)
    if matched is None:  # text answer (v1 prose questions)
        return None if covers(answer, gold) else "wrong_text"
    return None if matched else "wrong_number"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = load_jsonl(PROCESSED_DIR / "sft_v2_train.jsonl")
    val = load_jsonl(PROCESSED_DIR / "sft_v2_val.jsonl")
    for r in val:
        r.setdefault("source", "v2")
    rows = [{**r, "split": "train"} for r in train] + [{**r, "split": "val"} for r in val]
    for i, r in enumerate(rows):
        r["key"] = f"{r['split']}-{i}"
    if args.limit:
        rows = rows[: args.limit]

    WORK.mkdir(parents=True, exist_ok=True)
    cache_path = WORK / "generations.jsonl"
    cache = {g["key"]: g for g in load_jsonl(cache_path)} if cache_path.exists() else {}
    client = httpx.Client(base_url=args.ollama_url, timeout=300.0)

    with cache_path.open("a", encoding="utf-8") as cache_file:
        for n, r in enumerate(rows, 1):
            if r["kind"] == "refusal" or r["key"] in cache:
                continue
            prompt = r["messages"][:-1]
            # Greedy first; one sampled retry gives a second chance on hard questions.
            attempts = 0
            for temperature in (0.0, 0.7):
                attempts += 1
                answer, tokens = generate(client, args.model, prompt, temperature)
                reason = accept(r, answer, tokens)
                if reason is None:
                    break
            g = {"key": r["key"], "answer": answer, "reason": reason, "attempts": attempts}
            cache[r["key"]] = g
            cache_file.write(json.dumps(g, ensure_ascii=False) + "\n")
            cache_file.flush()
            if n % 25 == 0:
                n_kept = sum(1 for c in cache.values() if c["reason"] is None)
                print(f"{n}/{len(rows)}  kept so far {n_kept}/{len(cache)}")

    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    stats: Counter[str] = Counter()
    for r in rows:
        if r["kind"] == "refusal":
            example = r  # keep the exact refusal sentence
            stats[f"{r['split']}:refusal"] += 1
        else:
            g = cache[r["key"]]
            if g["reason"] is not None:
                stats[f"{r['split']}:rejected:{g['reason']}"] += 1
                continue
            stats[f"{r['split']}:{r['source']}:kept"] += 1
            example = {
                **r,
                "messages": [*r["messages"][:-1], {"role": "assistant", "content": g["answer"]}],
            }
        out[r["split"]].append(
            {k: example[k] for k in ("messages", "ticker", "kind", "source") if k in example}
        )

    rng = random.Random(args.seed)
    for split, data in out.items():
        # keep refusals at about 10% of the final set, as in v2
        answers = [x for x in data if x["kind"] == "answer"]
        refusals = [x for x in data if x["kind"] == "refusal"]
        data = answers + refusals[: max(1, len(answers) // 9)]
        rng.shuffle(data)
        with (PROCESSED_DIR / f"sft_v3_{split}.jsonl").open("w", encoding="utf-8") as f:
            for x in data:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        stats[f"{split}:written"] = len(data)
    summary = dict(sorted(stats.items()))
    kept = [
        cache[r["key"]]["answer"]
        for r in rows
        if r["kind"] == "answer" and cache[r["key"]]["reason"] is None
    ]
    summary["kept_answer_chars_median"] = (
        sorted(len(a) for a in kept)[len(kept) // 2] if kept else 0
    )
    (PROCESSED_DIR / "sft_v3_stats.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
