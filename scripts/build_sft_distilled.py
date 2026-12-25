"""Training data by rejection-sampling self-distillation from the base model.

    ollama pull llama3.2:3b      # the base model, already used by the app
    uv run python scripts/build_sft_distilled.py            # ~1.5 h on an RTX 2080, resumable
    uv run python scripts/build_sft_distilled.py --limit 20 # quick look first

Called v3 in docs/engineering-log.md. Why: v2 taught short hand-written templates
and the model lost the step-by-step reasoning base already had. v3 keeps the
base model's own words: base answers every v1/v2 training prompt, and an answer
is kept only if it is verified correct (its numbers include the gold result),
cites a source, and was not cut off. Training on those adds consistency and
grounding without replacing how the model reasons. Refusal examples keep the
exact refusal sentence. Known as rejection sampling / STaR / RFT.

Teacher (--teacher qwen2.5:7b): error analysis of base showed its main weakness
is multi-step calculation over tables (ratios, growth, margins), and
self-distillation keeps few of those because base rarely gets them right. For
v2 questions base fails, a stronger local teacher answers the same prompt; its
answer goes through the same checks (final number = XBRL-verified result,
cited, no hedges or dumps). This adds the missing skill, not just consistency.

    ollama pull qwen2.5:7b
    uv run python scripts/build_sft_distilled.py --teacher qwen2.5:7b

Output: data/processed/<out>_{train,val}.jsonl and <out>_stats.json (--out, default sft_v3). Raw
generations are cached in data/sft_v3/generations.jsonl (base) and
teacher.jsonl, so a stopped run resumes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from finsight.evals.scoring import _YEAR, normalize, number_match, parse_numbers
from finsight.paths import DATA_DIR, PROCESSED_DIR
from finsight.prompts import REFUSAL

WORK = DATA_DIR / "sft_v3"
_SOURCE_TAG = re.compile(r"\[Source \d+\]")
_NUM = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?%?")
# Phrases of an unsure or roundabout answer: correct-by-accident, not worth learning.
_LATEX = ("\\(", "\\[", "\\frac", "\\times")
_HEDGES = (
    "not directly stated",
    "not explicitly",
    "not provided",
    "not available",
    "cannot be determined",
    "unable to",
    "however",
    "assum",
    "estimate",
)
MAX_CHARS = 700  # a long answer that merely contains the number is a dump
MAX_NUMBERS = 8  # copying a whole table is not answering
# Multi-step metrics (DPO, 3-year averages) need room to show their operands.
MAX_CHARS_MULTI = 1100


def prompt_key(messages: list[dict[str, str]]) -> str:
    """Cache key from the prompt itself, so rebuilding v2 data (new questions,
    new order) keeps every answer already generated for an unchanged prompt."""
    blob = json.dumps(messages[:-1], ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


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


def final_number(answer: str) -> float | None:
    """The last number of an answer, years and citation tags ignored: its result."""
    nums = parse_numbers(_YEAR.sub(" ", _SOURCE_TAG.sub("", answer)))
    return nums[-1] if nums else None


def accept(row: dict[str, Any], answer: str, tokens: int) -> str | None:
    """None if kept, else the reason it was rejected.

    The first dry run (20 rows) showed that "the gold number appears somewhere"
    keeps bad answers: table dumps, hedged guesses and answers that list both
    years. So the gold number must be the answer's *final* number, and long,
    number-heavy or hedged answers are rejected."""
    if tokens >= 380:
        return "cut_off"
    lowered = answer.lower()
    if REFUSAL.lower() in lowered:
        return "refused"
    if not _SOURCE_TAG.search(answer):
        return "no_citation"
    gold = _SOURCE_TAG.sub("", row["messages"][-1]["content"])
    n_gold = len(parse_numbers(_YEAR.sub(" ", gold)))  # operands + result of a calculation
    if len(answer) > (MAX_CHARS if n_gold <= 3 else MAX_CHARS_MULTI):
        return "too_long"
    if any(h in lowered for h in _HEDGES):
        return "hedged"
    if any(m in answer for m in _LATEX):  # the chat page shows plain text, not LaTeX
        return "latex"
    max_numbers = max(MAX_NUMBERS, 2 * n_gold + 2)
    if len(parse_numbers(_YEAR.sub(" ", _SOURCE_TAG.sub("", answer)))) > max_numbers:
        return "number_dump"
    if row.get("source") == "v2":
        target = parse_numbers(gold_result(gold))
        last = final_number(answer)
        if not target or last is None:
            return "wrong_number"
        ok = abs(abs(last) - abs(target[0])) <= 0.01 * max(abs(target[0]), 1e-9)
        return None if ok else "wrong_number"
    matched = number_match(answer, gold)
    if matched is None:  # text answer (v1 prose questions)
        return None if covers(answer, gold) else "wrong_text"
    return None if matched else "wrong_number"


def run_teacher(
    client: httpx.Client, model: str, rows: list[dict[str, Any]], cache: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Teacher answers for v2 questions whose base answer is rejected (cached, resumable)."""
    path = WORK / "teacher.jsonl"
    done = {g["key"]: g for g in load_jsonl(path)} if path.exists() else {}
    todo = [
        r
        for r in rows
        if r["kind"] == "answer"
        and r.get("source") == "v2"
        and r["key"] not in done
        and accept(r, cache[r["key"]]["answer"], 0) is not None
    ]
    print(f"teacher {model}: {len(todo)} questions base failed")
    with path.open("a", encoding="utf-8") as f:
        for n, r in enumerate(todo, 1):
            attempts = 0
            for temperature in (0.0, 0.7):
                attempts += 1
                answer, tokens = generate(client, model, r["messages"][:-1], temperature)
                reason = accept(r, answer, tokens)
                if reason is None:
                    break
            g = {"key": r["key"], "answer": answer, "reason": reason, "attempts": attempts}
            done[r["key"]] = g
            f.write(json.dumps({**g, "model": model}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0:
                kept = sum(1 for x in done.values() if x["reason"] is None)
                print(f"teacher {n}/{len(todo)}  kept so far {kept}")
    for r in rows:  # re-check cached teacher answers with the current rule
        if r["key"] in done:
            done[r["key"]]["reason"] = accept(r, done[r["key"]]["answer"], 0)
    return done


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="sft_v3", help="output name in data/processed")
    parser.add_argument(
        "--teacher", default=None, help="Ollama model that retries v2 questions base fails"
    )
    args = parser.parse_args()

    train = load_jsonl(PROCESSED_DIR / "sft_v2_train.jsonl")
    val = load_jsonl(PROCESSED_DIR / "sft_v2_val.jsonl")
    for r in val:
        r.setdefault("source", "v2")
    rows = [{**r, "split": "train"} for r in train] + [{**r, "split": "val"} for r in val]
    for r in rows:
        r["key"] = prompt_key(r["messages"])
    if args.limit:
        rows = rows[: args.limit]

    WORK.mkdir(parents=True, exist_ok=True)
    cache_path = WORK / "generations.jsonl"
    cache = {g["key"]: g for g in load_jsonl(cache_path)} if cache_path.exists() else {}
    client = httpx.Client(base_url=args.ollama_url, timeout=300.0)

    with cache_path.open("a", encoding="utf-8") as cache_file:
        for n, r in enumerate(rows, 1):
            if r["kind"] == "refusal":
                continue
            cached = cache.get(r["key"])
            # Cached and still accepted by the current rule, or both attempts used: skip.
            if cached is not None and (
                cached.get("attempts", 1) >= 2 or accept(r, cached["answer"], 0) is None
            ):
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

    teacher: dict[str, dict[str, Any]] = {}
    if args.teacher:
        teacher = run_teacher(client, args.teacher, rows, cache)

    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    stats: Counter[str] = Counter()
    for r in rows:
        if r["kind"] == "refusal":
            example = r  # keep the exact refusal sentence
            stats[f"{r['split']}:refusal"] += 1
        else:
            g = cache[r["key"]]
            g["reason"] = accept(r, g["answer"], 0)  # current rule, also for cached answers
            t = teacher.get(r["key"])
            if g["reason"] is not None and t is not None and t["reason"] is None:
                g = t
                stats[f"{r['split']}:{r['source']}:teacher_kept"] += 1
            elif g["reason"] is not None:
                stats[f"{r['split']}:rejected:{g['reason']}"] += 1
                continue
            else:
                stats[f"{r['split']}:{r['source']}:kept"] += 1
            if "=" in r["messages"][-1]["content"]:  # gold shows a calculation
                stats[f"{r['split']}:calc_examples"] += 1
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
        with (PROCESSED_DIR / f"{args.out}_{split}.jsonl").open("w", encoding="utf-8") as f:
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
    (PROCESSED_DIR / f"{args.out}_stats.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
