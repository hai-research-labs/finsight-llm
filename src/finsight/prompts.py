"""The one prompt format shared by training, evaluation and serving.

Keeping it in a single module is deliberate: if training and serving
format prompts differently, the fine-tune silently loses most of its value.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, TypedDict

REFUSAL = "Insufficient verified data in the provided sources."

SYSTEM_PROMPT = (
    "You are a financial analyst assistant. Answer the question using only the "
    "numbered sources, which are excerpts from SEC 10-K filings. Be concise and "
    "keep numbers exactly as written in the sources. End the answer with the "
    "source you used, like [Source 2]. If the sources do not contain the answer, "
    f"reply exactly: {REFUSAL}"
)


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


def format_sources(passages: Sequence[str]) -> str:
    """Number passages as [Source 1], [Source 2], ... in the given order."""
    return "\n\n".join(f"[Source {i}]\n{p.strip()}" for i, p in enumerate(passages, start=1))


def build_user_prompt(question: str, passages: Sequence[str]) -> str:
    sources = format_sources(passages) if passages else "(no sources provided)"
    return f"SOURCES:\n{sources}\n\nQUESTION: {question.strip()}"


def build_messages(question: str, passages: Sequence[str]) -> list[Message]:
    """Messages for inference: system + user. The model writes the assistant turn."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, passages)},
    ]


def cite(answer: str, source_index: int) -> str:
    """Append a citation to a gold answer, e.g. 'Revenue was $5B. [Source 2]'."""
    return f"{answer.strip()} [Source {source_index}]"
