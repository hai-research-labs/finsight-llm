"""Model backends behind one small interface.

The API and the eval harness only know `LLM.generate(messages)`. That is what
lets CI test everything with `FakeLLM` (no 2 GB model download), lets you use
Ollama on your GPU locally, and lets the container run llama.cpp on CPU.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import httpx

from finsight.prompts import Message, render_chat

if TYPE_CHECKING:
    from finsight.config import Settings


@dataclass(frozen=True)
class Generation:
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True)
class DecodingParams:
    max_new_tokens: int = 256
    temperature: float = 0.0
    repeat_penalty: float = 1.1

    @classmethod
    def from_settings(cls, s: Settings) -> DecodingParams:
        return cls(s.max_new_tokens, s.temperature, s.repeat_penalty)


class LLM(Protocol):
    name: str

    def generate(self, messages: Sequence[Message], params: DecodingParams) -> Generation: ...


class FakeLLM:
    """Deterministic stand-in. By default echoes the first source with a citation."""

    def __init__(
        self,
        reply: str | Callable[[Sequence[Message]], str] | None = None,
        name: str = "fake",
    ) -> None:
        self.name = name
        self._reply = reply
        self.calls: list[Sequence[Message]] = []

    def generate(self, messages: Sequence[Message], params: DecodingParams) -> Generation:
        self.calls.append(messages)
        if callable(self._reply):
            text = self._reply(messages)
        elif self._reply is not None:
            text = self._reply
        else:
            text = _echo_first_source(messages[-1]["content"])
        return Generation(text=text, model=self.name)


def _echo_first_source(user_prompt: str) -> str:
    marker = "[Source 1]\n"
    if marker not in user_prompt:
        return "Insufficient verified data in the provided sources."
    first = user_prompt.split(marker, 1)[1].split("\n\n", 1)[0]
    return f"{first.strip()} [Source 1]"


class OllamaLLM:
    """Talks to a local Ollama server (`ollama serve`)."""

    def __init__(
        self, base_url: str, model: str, timeout_s: float = 120.0, n_ctx: int = 8192
    ) -> None:
        self.name = f"ollama:{model}"
        self._model = model
        # Ollama's default context is 2048 tokens and it silently cuts longer prompts,
        # which would drop sources. Ask for the same window llama.cpp uses.
        self._n_ctx = n_ctx
        self._client = httpx.Client(base_url=base_url, timeout=timeout_s)

    def generate(self, messages: Sequence[Message], params: DecodingParams) -> Generation:
        # raw=True: send our own rendering of the chat (finsight.prompts.render_chat),
        # not the model's Modelfile template, so eval sees what training saw.
        resp = self._client.post(
            "/api/generate",
            json={
                "model": self._model,
                "prompt": render_chat(messages),
                "raw": True,
                "stream": False,
                "options": {
                    "temperature": params.temperature,
                    "repeat_penalty": params.repeat_penalty,
                    "num_predict": params.max_new_tokens,
                    "num_ctx": self._n_ctx,
                },
            },
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        return Generation(
            text=str(data["response"]).strip(),
            model=self.name,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
        )


class LlamaCppLLM:
    """Runs a GGUF file in-process with llama-cpp-python (used in the container)."""

    def __init__(self, gguf_path: str, n_ctx: int, n_threads: int | None = None) -> None:
        from llama_cpp import Llama  # optional dependency: `uv sync --group llamacpp`

        self.name = f"llamacpp:{gguf_path.rsplit('/', 1)[-1]}"
        self._llm = Llama(model_path=gguf_path, n_ctx=n_ctx, n_threads=n_threads, verbose=False)

    def generate(self, messages: Sequence[Message], params: DecodingParams) -> Generation:
        # Same raw prompt as Ollama and training; llama.cpp's built-in "llama-3"
        # chat format leaves out the system header the model was trained with.
        tokens = self._llm.tokenize(
            render_chat(messages).encode("utf-8"), add_bos=True, special=True
        )
        out: Any = self._llm.create_completion(
            prompt=tokens,
            max_tokens=params.max_new_tokens,
            temperature=params.temperature,
            repeat_penalty=params.repeat_penalty,
            stop=["<|eot_id|>"],
        )
        usage = out.get("usage", {})
        return Generation(
            text=str(out["choices"][0]["text"]).strip(),
            model=self.name,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )


def build_llm(settings: Settings) -> LLM:
    if settings.backend == "fake":
        return FakeLLM()
    finetuned = settings.model_variant == "finetuned"
    if settings.backend == "ollama":
        model = settings.finetuned_ollama_model if finetuned else settings.ollama_model
        return OllamaLLM(settings.ollama_url, model, settings.request_timeout_s, settings.n_ctx)
    gguf = settings.finetuned_gguf_path if finetuned else settings.gguf_path
    return LlamaCppLLM(str(gguf), settings.n_ctx, settings.n_threads)
