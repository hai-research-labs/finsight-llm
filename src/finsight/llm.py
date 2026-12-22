"""Model backends behind one small interface.

The API and the eval harness only know `LLM.generate(messages)`. That is what
lets CI test everything with `FakeLLM` (no 2 GB model download), lets you use
Ollama on your GPU locally, and lets production call llama.cpp's own server on CPU.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import httpx

from finsight.prompts import Message, RawFormat, render_raw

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


_THINK = re.compile(r"<think>.*?(</think>|$)", re.DOTALL)


class OllamaLLM:
    """Talks to a local Ollama server (`ollama serve`)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float = 120.0,
        n_ctx: int = 8192,
        prompt_format: str = "llama3",
        think: bool | None = None,
        num_gpu: int | None = None,
        num_thread: int | None = None,
    ) -> None:
        self.name = f"ollama:{model}"
        self._model = model
        # Ollama's default context is 2048 tokens and it silently cuts longer prompts,
        # which would drop sources. Ask for the same window llama.cpp uses.
        self._n_ctx = n_ctx
        self._format = prompt_format
        self._think = think
        self._num_gpu = num_gpu
        self._num_thread = num_thread
        self._client = httpx.Client(base_url=base_url, timeout=timeout_s)

    def _options(self, params: DecodingParams) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": params.temperature,
            "repeat_penalty": params.repeat_penalty,
            "num_predict": params.max_new_tokens,
            "num_ctx": self._n_ctx,
        }
        if self._num_gpu is not None:
            options["num_gpu"] = self._num_gpu
        if self._num_thread is not None:
            options["num_thread"] = self._num_thread
        return options

    def generate(self, messages: Sequence[Message], params: DecodingParams) -> Generation:
        if self._format == "native":
            # The model's own chat template (other model families).
            body: dict[str, Any] = {
                "model": self._model,
                "messages": list(messages),
                "stream": False,
                "options": self._options(params),
            }
            if self._think is not None:
                body["think"] = self._think
            resp = self._client.post("/api/chat", json=body)
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
            text = _THINK.sub("", str(data["message"]["content"]))
        else:
            # raw=True: send our own rendering of the chat (finsight.prompts),
            # not the model's Modelfile template, so eval sees what training saw.
            raw: RawFormat = "gemma4" if self._format == "gemma4" else "llama3"
            prompt, _ = render_raw(messages, raw)
            resp = self._client.post(
                "/api/generate",
                json={
                    "model": self._model,
                    "prompt": prompt,
                    "raw": True,
                    "stream": False,
                    "options": self._options(params),
                },
            )
            resp.raise_for_status()
            data = resp.json()
            text = str(data["response"])
        return Generation(
            text=text.strip(),
            model=self.name,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
        )


class LlamaServerLLM:
    """Talks to llama.cpp's HTTP server (`llama-server`), sending the raw prompt."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float = 120.0,
        prompt_format: RawFormat = "gemma4",
    ) -> None:
        self.name = f"llamaserver:{model}"
        self._format: RawFormat = prompt_format
        self._client = httpx.Client(base_url=base_url, timeout=timeout_s)

    def generate(self, messages: Sequence[Message], params: DecodingParams) -> Generation:
        # Same raw rendering as training, Ollama and llama-cpp-python; the server
        # adds BOS and parses the special tokens in the text.
        prompt, stop = render_raw(messages, self._format)
        resp = self._client.post(
            "/completion",
            json={
                "prompt": prompt,
                "n_predict": params.max_new_tokens,
                "temperature": params.temperature,
                "repeat_penalty": params.repeat_penalty,
                "stop": [stop],
                # Reuse the KV cache of the longest common prefix with the last
                # request (system prompt, shared instructions).
                "cache_prompt": True,
            },
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        return Generation(
            text=str(data["content"]).strip(),
            model=self.name,
            prompt_tokens=data.get("tokens_evaluated"),
            completion_tokens=data.get("tokens_predicted"),
        )


class LlamaCppLLM:
    """Runs a GGUF file in-process with llama-cpp-python (used in the container)."""

    def __init__(
        self,
        gguf_path: str,
        n_ctx: int,
        n_threads: int | None = None,
        prompt_format: RawFormat = "llama3",
        n_batch: int = 512,
        flash_attn: bool = False,
    ) -> None:
        from llama_cpp import Llama  # optional dependency: `uv sync --group llamacpp`

        self.name = f"llamacpp:{gguf_path.rsplit('/', 1)[-1]}"
        self._format: RawFormat = prompt_format
        # n_ubatch = n_batch: the prompt is read in chunks of n_batch tokens.
        self._llm = Llama(
            model_path=gguf_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_batch=n_batch,
            n_ubatch=n_batch,
            flash_attn=flash_attn,
            verbose=False,
        )

    def generate(self, messages: Sequence[Message], params: DecodingParams) -> Generation:
        # Same raw prompt as Ollama and training; llama.cpp's built-in chat
        # formats differ from the training text (e.g. no Llama system header).
        prompt, stop = render_raw(messages, self._format)
        tokens = self._llm.tokenize(prompt.encode("utf-8"), add_bos=True, special=True)
        out: Any = self._llm.create_completion(
            prompt=tokens,
            max_tokens=params.max_new_tokens,
            temperature=params.temperature,
            repeat_penalty=params.repeat_penalty,
            stop=[stop],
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
        return OllamaLLM(
            settings.ollama_url,
            model,
            settings.request_timeout_s,
            settings.n_ctx,
            prompt_format=settings.prompt_format,
            think=settings.ollama_think,
            num_gpu=settings.ollama_num_gpu,
            num_thread=settings.n_threads,
        )
    if settings.prompt_format == "native":
        raise ValueError("llama.cpp needs a raw prompt_format: 'llama3' or 'gemma4'.")
    if settings.backend == "llamaserver":
        return LlamaServerLLM(
            settings.llama_server_url,
            settings.llama_server_model,
            settings.request_timeout_s,
            settings.prompt_format,
        )
    gguf = settings.finetuned_gguf_path if finetuned else settings.gguf_path
    return LlamaCppLLM(
        str(gguf),
        settings.n_ctx,
        settings.n_threads,
        settings.prompt_format,
        n_batch=settings.n_batch,
        flash_attn=settings.flash_attn,
    )
