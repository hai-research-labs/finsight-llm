import json
import sys
import types
from typing import Any

import httpx
import pytest

from finsight.config import Settings
from finsight.llm import (
    DecodingParams,
    FakeLLM,
    LlamaCppLLM,
    LlamaServerLLM,
    OllamaLLM,
    build_llm,
)
from finsight.prompts import build_messages, render_chat, render_gemma4


def test_fake_echoes_first_source() -> None:
    gen = FakeLLM().generate(build_messages("Q", ["alpha", "beta"]), DecodingParams())
    assert gen.text == "alpha [Source 1]"


def test_fake_without_sources_refuses() -> None:
    gen = FakeLLM().generate(build_messages("Q", []), DecodingParams())
    assert gen.text.startswith("Insufficient")


def test_decoding_from_settings() -> None:
    p = DecodingParams.from_settings(Settings(max_new_tokens=99, temperature=0.3))
    assert (p.max_new_tokens, p.temperature) == (99, 0.3)


def test_build_llm_fake_and_ollama() -> None:
    assert build_llm(Settings(backend="fake")).name == "fake"
    assert build_llm(Settings(backend="ollama", ollama_model="m")).name == "ollama:m"


def test_model_variant_switches_weights_without_code_changes() -> None:
    ft = Settings(backend="ollama", model_variant="finetuned", finetuned_ollama_model="ft")
    assert build_llm(ft).name == "ollama:ft"
    assert build_llm(Settings(backend="ollama", model_variant="base")).name == "ollama:llama3.2:3b"


def test_ollama_request_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = request.content.decode()
        return httpx.Response(
            200,
            json={"response": " hi ", "prompt_eval_count": 5, "eval_count": 2},
        )

    llm = OllamaLLM("http://test", "m")
    llm._client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
    gen = llm.generate(build_messages("Q", ["p"]), DecodingParams(max_new_tokens=7))
    assert gen.text == "hi" and gen.completion_tokens == 2
    assert seen["path"] == "/api/generate"
    body = json.loads(seen["body"])
    assert body["raw"] is True  # our template, not the Modelfile's
    assert body["prompt"] == render_chat(build_messages("Q", ["p"]))
    assert '"num_predict":7' in seen["body"]
    assert '"num_ctx":8192' in seen["body"]


def test_ollama_native_format_uses_the_model_template() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        reply = {"role": "assistant", "content": "<think>step</think> 42 [Source 1]"}
        return httpx.Response(200, json={"message": reply, "eval_count": 3})

    llm = OllamaLLM("http://test", "qwen", prompt_format="native", think=False, num_gpu=0)
    llm._client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
    msgs = build_messages("Q", ["p"])
    gen = llm.generate(msgs, DecodingParams(max_new_tokens=7))
    assert gen.text == "42 [Source 1]"  # reasoning trace removed
    assert seen["path"] == "/api/chat"
    assert seen["body"]["messages"] == list(msgs)
    assert seen["body"]["think"] is False
    assert seen["body"]["options"]["num_gpu"] == 0


def test_llamacpp_rejects_native_prompt_format() -> None:
    with pytest.raises(ValueError):
        build_llm(Settings(backend="llamacpp", prompt_format="native"))


def test_llamacpp_sends_the_same_raw_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class FakeLlama:
        def __init__(self, **kwargs: Any) -> None:
            seen["init"] = kwargs

        def tokenize(self, text: bytes, add_bos: bool = True, special: bool = False) -> list[int]:
            seen["text"], seen["add_bos"], seen["special"] = text.decode(), add_bos, special
            return [1, 2, 3]

        def create_completion(self, **kwargs: Any) -> dict[str, Any]:
            seen["completion"] = kwargs
            return {"choices": [{"text": " ok "}], "usage": {"completion_tokens": 1}}

    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=FakeLlama))
    msgs = build_messages("Q", ["p"])
    gen = LlamaCppLLM("/w/model.gguf", n_ctx=8192).generate(msgs, DecodingParams())
    assert gen.text == "ok" and gen.model == "llamacpp:model.gguf"
    assert "chat_format" not in seen["init"]  # llama.cpp's own template is not used
    assert seen["text"] == render_chat(msgs) and seen["add_bos"] and seen["special"]
    assert seen["completion"]["prompt"] == [1, 2, 3]


def test_llamacpp_gemma4_prompt_and_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class FakeLlama:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def tokenize(self, text: bytes, add_bos: bool = True, special: bool = False) -> list[int]:
            seen["text"] = text.decode()
            return [1]

        def create_completion(self, **kwargs: Any) -> dict[str, Any]:
            seen["stop"] = kwargs["stop"]
            return {"choices": [{"text": "ok"}], "usage": {}}

    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=FakeLlama))
    msgs = build_messages("Q", ["p"], "show_work")
    llm = build_llm(Settings(backend="llamacpp", prompt_format="gemma4"))
    assert isinstance(llm, LlamaCppLLM)
    llm.generate(msgs, DecodingParams())
    assert seen["text"] == render_gemma4(msgs) and seen["stop"] == ["<turn|>"]


def test_llamacpp_gets_batch_and_flash_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class FakeLlama:
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)

    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=FakeLlama))
    build_llm(Settings(backend="llamacpp", n_batch=1024, flash_attn=True))
    assert seen["n_batch"] == seen["n_ubatch"] == 1024 and seen["flash_attn"] is True


def test_llama_server_sends_the_raw_gemma4_prompt() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200, json={"content": " 42 [Source 1] ", "tokens_evaluated": 9, "tokens_predicted": 3}
        )

    llm = LlamaServerLLM("http://test", "m", prompt_format="gemma4")
    llm._client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
    messages = build_messages("Q", ["p"])
    gen = llm.generate(messages, DecodingParams(max_new_tokens=7, temperature=0.0))
    assert seen["path"] == "/completion"
    body = seen["body"]
    assert body["prompt"] == render_gemma4(messages)  # byte-identical to training
    assert body["stop"] == ["<turn|>"]
    assert (body["n_predict"], body["temperature"], body["cache_prompt"]) == (7, 0.0, True)
    assert gen.text == "42 [Source 1]"
    assert (gen.prompt_tokens, gen.completion_tokens) == (9, 3)
    assert gen.model == "llamaserver:m"


def test_llama_server_error_is_raised() -> None:
    llm = LlamaServerLLM("http://test", "m")
    llm._client = httpx.Client(
        base_url="http://test",
        transport=httpx.MockTransport(lambda r: httpx.Response(503, json={"error": "loading"})),
    )
    with pytest.raises(httpx.HTTPStatusError):
        llm.generate(build_messages("Q", ["p"]), DecodingParams())


def test_build_llm_llama_server() -> None:
    s = Settings(
        backend="llamaserver",
        prompt_format="gemma4",
        llama_server_url="http://llama:8080",
        llama_server_model="x",
    )
    assert build_llm(s).name == "llamaserver:x"
    with pytest.raises(ValueError):
        build_llm(Settings(backend="llamaserver", prompt_format="native"))
