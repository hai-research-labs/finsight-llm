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


# "show_work": the model picks the inputs and the formula; finsight.checks.calculator
# does the arithmetic and checks each input against the source it cites.
SHOW_WORK_PROMPT = (
    "You are a financial analyst assistant. Answer the question using only the "
    "numbered sources, which are excerpts from SEC 10-K filings.\n"
    "If the answer is a figure stated in a source, give it exactly as written and "
    "end with the source you used, like [Source 2].\n"
    "If the answer needs a calculation, do not do the arithmetic yourself. Write:\n"
    "Inputs:\n"
    "A = <line item, fiscal year>: <figure exactly as written in the source> [Source n]\n"
    "B = <line item, fiscal year>: <figure exactly as written in the source> [Source n]\n"
    "Formula: <expression using A, B, ... with + - * / and brackets>\n"
    "Answer: <your estimate> [Source n]\n"
    "A calculator recomputes the answer from your formula. Multiply by 100 for a "
    "percentage. If the inputs use different units, convert in the formula "
    "(for example A * 1000).\n"
    "Every figure, and every input, must be the exact line item and fiscal year the "
    "question asks for. Never substitute a different line item or year. "
    f"If any of them is not in the sources, reply exactly: {REFUSAL}"
)

AnswerFormat = Literal["plain", "show_work"]
SYSTEM_PROMPTS: dict[str, str] = {"plain": SYSTEM_PROMPT, "show_work": SHOW_WORK_PROMPT}


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


def format_sources(passages: Sequence[str]) -> str:
    """Number passages as [Source 1], [Source 2], ... in the given order."""
    return "\n\n".join(f"[Source {i}]\n{p.strip()}" for i, p in enumerate(passages, start=1))


def build_user_prompt(question: str, passages: Sequence[str]) -> str:
    sources = format_sources(passages) if passages else "(no sources provided)"
    return f"SOURCES:\n{sources}\n\nQUESTION: {question.strip()}"


def build_messages(
    question: str, passages: Sequence[str], answer_format: AnswerFormat = "plain"
) -> list[Message]:
    """Messages for inference: system + user. The model writes the assistant turn."""
    return [
        {"role": "system", "content": SYSTEM_PROMPTS[answer_format]},
        {"role": "user", "content": build_user_prompt(question, passages)},
    ]


# Llama 3 chat format, rendered here once for every backend. Training renders it
# with unsloth's "llama-3.1" template, which writes this exact header (with a
# fixed date); training/train_sft.py refuses to start if the two ever differ.
# Ollama and llama.cpp receive the rendered string as a raw prompt, so their own
# templates (which differ from each other and from training) are never used.
SYSTEM_HEADER = "Cutting Knowledge Date: December 2023\nToday Date: 26 July 2024\n\n"
ASSISTANT_START = "<|start_header_id|>assistant<|end_header_id|>\n\n"


def _turn(role: str, content: str) -> str:
    return f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"


def render_chat(messages: Sequence[Message], add_generation_prompt: bool = True) -> str:
    """The exact text the model sees, without <|begin_of_text|> (tokenizers add it)."""
    msgs = list(messages)
    system = ""
    if msgs and msgs[0]["role"] == "system":
        system, msgs = msgs[0]["content"], msgs[1:]
    text = _turn("system", SYSTEM_HEADER + system)
    text += "".join(_turn(m["role"], m["content"]) for m in msgs)
    return text + (ASSISTANT_START if add_generation_prompt else "")


# Gemma 4 chat format, for the Gemma 4 E2B fine-tune. Training renders it with
# unsloth's "gemma-4" template (enable_thinking=False); this function writes the
# same text: training/train_gemma4.py saves a rendered row as template_sample.txt,
# and this rendering of that row is byte-identical. <bos> is added by the tokenizer.
GEMMA4_STOP = "<turn|>"


def render_gemma4(messages: Sequence[Message], add_generation_prompt: bool = True) -> str:
    """The exact Gemma 4 text the model sees, without <bos> (tokenizers add it)."""
    text = "".join(
        f"<|turn>{'model' if m['role'] == 'assistant' else m['role']}\n{m['content']}"
        f"{GEMMA4_STOP}\n"
        for m in messages
    )
    return text + ("<|turn>model\n" if add_generation_prompt else "")


RawFormat = Literal["llama3", "gemma4"]


def render_raw(messages: Sequence[Message], prompt_format: RawFormat) -> tuple[str, str]:
    """Rendered prompt and its end-of-turn stop string, for a raw-prompt backend."""
    if prompt_format == "gemma4":
        return render_gemma4(messages), GEMMA4_STOP
    return render_chat(messages), "<|eot_id|>"


def cite(answer: str, source_index: int) -> str:
    """Append a citation to a gold answer, e.g. 'Revenue was $5B. [Source 2]'."""
    return f"{answer.strip()} [Source {source_index}]"
