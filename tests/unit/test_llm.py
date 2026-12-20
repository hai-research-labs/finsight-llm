import httpx
import pytest

from finsight.config import Settings
from finsight.llm import DecodingParams, FakeLLM, OllamaLLM, build_llm
from finsight.prompts import build_messages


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
            json={"message": {"content": " hi "}, "prompt_eval_count": 5, "eval_count": 2},
        )

    llm = OllamaLLM("http://test", "m")
    llm._client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
    gen = llm.generate(build_messages("Q", ["p"]), DecodingParams(max_new_tokens=7))
    assert gen.text == "hi" and gen.completion_tokens == 2
    assert seen["path"] == "/api/chat"
    assert '"num_predict":7' in seen["body"]
    assert '"num_ctx":8192' in seen["body"]
