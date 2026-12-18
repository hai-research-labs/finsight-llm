"""Turn financial-qa-10K rows into chat-format SFT examples.

Design (each choice is backed by docs/data.md):

1. Drop ungrounded rows: if the gold answer contains a number that does not
   appear in its context, the row teaches the model to invent numbers.
2. RAG-shaped prompts: the gold passage is mixed with distractor passages from
   the same company, in random order, so the model learns to find the right
   source and cite it, as it must at serving time.
3. Refusal examples: the same question with the gold passage removed, so the
   correct answer is REFUSAL. This teaches "don't guess".
4. Split by company: validation tickers never appear in training, so the
   validation score measures generalisation, not memorised companies.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from finsight.data.loaders import QAExample
from finsight.prompts import REFUSAL, SYSTEM_PROMPT, Message, build_user_prompt, cite

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class SFTConfig:
    n_distractors: int = 2
    refusal_fraction: float = 0.2
    val_fraction: float = 0.1
    seed: int = 42


@dataclass(frozen=True)
class SFTExample:
    messages: list[Message]
    ticker: str
    kind: str  # "answer" or "refusal"

    def to_json(self) -> dict[str, Any]:
        return {"messages": self.messages, "ticker": self.ticker, "kind": self.kind}


def numbers_in(text: str) -> list[str]:
    """Numbers as written, normalised: '1,234.50' -> '1234.50'."""
    return [n.replace(",", "") for n in _NUMBER.findall(text)]


def is_grounded(example: QAExample) -> bool:
    """True when every number in the answer also appears in the context."""
    context = example.context.replace(",", "")
    return all(n in context for n in numbers_in(example.answer))


def _might_answer(passage: str, example: QAExample) -> bool:
    """Conservative check: the passage contains the answer's numbers, or the answer text."""
    answer_numbers = numbers_in(example.answer)
    if answer_numbers:
        flat = passage.replace(",", "")
        return all(n in flat for n in answer_numbers)
    return example.answer.lower().rstrip(".") in passage.lower()


def split_by_company(
    examples: Sequence[QAExample], val_fraction: float, seed: int
) -> tuple[list[QAExample], list[QAExample]]:
    """Hold out whole tickers. At least one ticker goes to validation."""
    tickers = sorted({e.ticker for e in examples})
    rng = random.Random(seed)
    rng.shuffle(tickers)
    n_val = max(1, round(len(tickers) * val_fraction))
    val_tickers = set(tickers[:n_val])
    train = [e for e in examples if e.ticker not in val_tickers]
    val = [e for e in examples if e.ticker in val_tickers]
    return train, val


def _training_messages(question: str, passages: list[str], target: str) -> list[Message]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, passages)},
        {"role": "assistant", "content": target},
    ]


def build_sft_examples(examples: Sequence[QAExample], config: SFTConfig) -> list[SFTExample]:
    """Build answer + refusal examples. Deterministic for a given seed."""
    rng = random.Random(config.seed)

    contexts_by_ticker: dict[str, list[str]] = defaultdict(list)
    for e in examples:
        contexts_by_ticker[e.ticker].append(e.context)

    out: list[SFTExample] = []
    for e in examples:
        pool = [c for c in contexts_by_ticker[e.ticker] if c != e.context]
        distractors = rng.sample(pool, min(config.n_distractors, len(pool)))

        passages = [*distractors, e.context]
        rng.shuffle(passages)
        gold_index = passages.index(e.context) + 1
        out.append(
            SFTExample(
                messages=_training_messages(e.question, passages, cite(e.answer, gold_index)),
                ticker=e.ticker,
                kind="answer",
            )
        )

        # Refusal: same question, gold passage removed. Needs at least one distractor,
        # otherwise the prompt has no sources and the task is trivial. Skipped when a
        # distractor might itself answer the question, so we never teach a wrong refusal.
        if (
            distractors
            and rng.random() < config.refusal_fraction
            and not any(_might_answer(d, e) for d in distractors)
        ):
            out.append(
                SFTExample(
                    messages=_training_messages(e.question, list(distractors), REFUSAL),
                    ticker=e.ticker,
                    kind="refusal",
                )
            )

    rng.shuffle(out)
    return out
