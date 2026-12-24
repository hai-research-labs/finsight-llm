"""Runtime settings, read from environment variables (prefix FINSIGHT_) or .env.

One set of decoding settings is used by both evaluation and serving, so the
numbers in docs/results.md describe the model users actually talk to.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from finsight.paths import DATA_DIR, MODELS_DIR


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FINSIGHT_", env_file=".env", extra="ignore")

    # ---- product (finsight.brand) ---------------------------------------------
    # The name and addresses shown on the pages, in the API and by the MCP server.
    product_name: str = "finWren"
    site_url: str = "https://finsight.yogasuhas.com"
    repo_url: str = "https://github.com/hai-research-labs/finwren"

    # ---- model backend -------------------------------------------------------
    # "ollama" for local development (uses your GPU through Ollama),
    # "llamaserver" in production (llama.cpp's own server in a second container),
    # "llamacpp" in-process via llama-cpp-python, "fake" for tests and UI work.
    backend: Literal["ollama", "llamaserver", "llamacpp", "fake"] = "ollama"
    # Which weights to serve. "base" until a fine-tune beats it on the same eval
    # (docs/engineering-log.md); switching is this one setting, no code change.
    model_variant: Literal["base", "finetuned"] = "base"
    ollama_url: str = "http://localhost:11434"
    # llama.cpp server (deploy/hai-lab/compose.yml, service "llama"). Its official
    # image selects the fastest CPU kernels at start (AVX-512/AMX on the EC2 Xeon):
    # prompt reading 79 -> 151 tokens/s versus our generic llama-cpp-python build.
    llama_server_url: str = "http://localhost:8080"
    # Label only (shown in /health and answers); the server decides what it loads.
    llama_server_model: str = "finsight-e2b-sw-r16-Q4_K_M"
    ollama_model: str = "llama3.2:3b"
    # How the chat reaches Ollama. "llama3": our own Llama 3.1 rendering
    # (finsight.prompts, byte-identical to training) sent raw. "native": Ollama's
    # /api/chat with the model's own template, for comparing other base models
    # (Qwen, Gemma, ...). "gemma4": our own Gemma 4 rendering, byte-identical to
    # the Gemma 4 fine-tune's training text, sent raw. The llama.cpp backend
    # supports the raw formats ("llama3", "gemma4") only.
    prompt_format: Literal["llama3", "native", "gemma4"] = "llama3"
    # Thinking models (Qwen3.5, Gemma 4): False turns reasoning traces off. None
    # sends nothing, for models that do not support the flag.
    ollama_think: bool | None = None
    # 0 forces CPU-only generation, to compare latency the way the Space serves.
    ollama_num_gpu: int | None = None
    # "plain": the model writes the answer. "show_work": for calculations it
    # writes inputs + formula and finsight.calculator computes the result.
    answer_format: Literal["plain", "show_work"] = "plain"
    gguf_path: Path = MODELS_DIR / "Llama-3.2-3B-Instruct-Q4_K_M.gguf"
    finetuned_ollama_model: str = "finsight-qlora-r16-v3"
    finetuned_gguf_path: Path = MODELS_DIR / "qlora-r16-v3-Q4_K_M.gguf"
    # Fits a 12,000-character paste (table-heavy text can reach ~4k tokens) plus
    # the system prompt and 256 new tokens. Llama 3.2 supports far more.
    n_ctx: int = 8192
    n_threads: int | None = None
    # llama.cpp prompt reading, most of the CPU answer time (scripts/bench_latency.py,
    # 2 vCPUs): batch 2048 + flash attention cut time-to-first-token 30 s -> 22 s.
    n_batch: int = 2048
    flash_attn: bool = True
    # Commit the image was built from (Docker build arg). /health reports it so a
    # deploy can check that the new version, not the old one, is serving.
    git_sha: str = "dev"

    # OTLP/HTTP endpoint for OpenTelemetry traces, e.g. a self-hosted Arize Phoenix
    # at "http://phoenix:6006/v1/traces". Empty: traces only go in the responses.
    otel_endpoint: str = ""

    # ---- retrieval -------------------------------------------------------------
    library_dir: Path = DATA_DIR / "library" / "index"
    # Where passages are searched. Empty: in memory, from library_dir (tests, CI).
    # "http://qdrant:6333": a Qdrant server; a folder path: Qdrant's embedded mode.
    # With Qdrant, filings added by visitors persist across restarts.
    qdrant_url: str = ""
    qdrant_collection: str = "filings"
    retrieval_k: int = 4
    min_similarity: float = 0.5
    # How questions that ask for figures are searched (finsight.rag.retriever.apply_profile).
    # "v2" (2026-12-23 search-quality harness, docs/engineering-log.md): keyword search
    # alone, a wider list of figure words, and the statement's title added to the
    # keywords: answer-bearing recall@4 54.9% -> 63.4% (formal wording) and
    # 39.8% -> 64.3% (casual wording) on 1,420 held-out questions, same passage length.
    # "v1": equal fusion of keyword and meaning-based search, as before.
    search_profile: Literal["v1", "v2"] = "v2"
    # Cross-encoder reranking of the hybrid search (None = off), e.g.
    # "Xenova/ms-marco-MiniLM-L-6-v2" or "BAAI/bge-reranker-base".
    rerank_model: str | None = None
    rerank_candidates: int = 30
    rerank_mode: Literal["replace", "fuse"] = "fuse"
    # Visitors can add any US listed company by ticker (finsight.rag.live): the
    # server downloads its latest 10-K from SEC EDGAR. SEC requires a User-Agent
    # with a contact email; empty = feature off. Set it on the server, not in git.
    sec_edgar_user_agent: str = ""
    # Filings added by visitors (each ticker + year counts once). In memory they
    # are lost on restart; in Qdrant they persist, so the cap bounds disk use.
    max_added_companies: int = 20
    company_loads_per_hour: int = 3

    # ---- decoding (shared with evaluation) -----------------------------------
    max_new_tokens: int = 256
    temperature: float = 0.0
    repeat_penalty: float = 1.1
    request_timeout_s: float = 120.0

    # ---- limits / guardrails -------------------------------------------------
    max_question_chars: int = 1000
    max_context_chars: int = 12_000
    rate_limit_per_minute: int = 10
    max_concurrent_generations: int = 1
    max_queued_requests: int = 4
    # Answers kept in memory for repeated questions (0 = off). A CPU answer takes
    # ~20 s; decoding is greedy (temperature 0), so a repeat gets the same answer.
    answer_cache_size: int = 256
    # Check each standard figure of an answer against the company's SEC XBRL
    # data before showing it (finsight.xbrl_check; needs the SEC User-Agent).
    xbrl_check: bool = True
    # Public MCP endpoint at /mcp (finsight.mcp_http), same limits as /ask.
    mcp_http: bool = True
    # All-time question counts for the Performance page ("All visitors"), kept on
    # a volume so they survive releases. Empty: counted since start only.
    metrics_file: Path | None = None
    # Database of what belongs to visitors (finsight.storage): today, the meter of
    # each request. The secret that signs visitor ids is kept beside it. Empty: in
    # memory, so both are lost on restart.
    database_file: Path | None = None
    # What uses the server's disk, written hourly by deploy/hai-lab/release.sh, for /health.
    disk_report_file: Path | None = None
    # Meter rows older than this are deleted at start-up.
    usage_retention_days: int = 400


@lru_cache
def get_settings() -> Settings:
    return Settings()
