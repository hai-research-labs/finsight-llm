# syntax=docker/dockerfile:1.7
# finsight-llm: FastAPI + llama.cpp (CPU) + 10-K library, in one image.
#
#   docker build -t finsight-llm .
#   docker run -p 7860:7860 finsight-llm
#
# Model weights, embedding weights and the 10-K index are baked in at build
# time, so the container starts without network access and every instance
# serves identical data. The index is not in git (63 MB of derived data): it is
# a versioned Hugging Face dataset, pinned below (scripts/publish_index.py).

ARG PYTHON_VERSION=3.12

# ---------------------------------------------------------------- builder ----
FROM python:${PYTHON_VERSION}-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv

# llama-cpp-python compiles llama.cpp from source: needs a C/C++ toolchain.
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake git \
 && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
# Portable CPU build (no -march=native), so the image runs on any x86-64 host.
ENV CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_BLAS=OFF"
# Compile with 2 jobs, not one per core: the HF Spaces builder has little RAM and
# a fully parallel llama.cpp build was OOM-killed (exit 137) there.
ENV CMAKE_BUILD_PARALLEL_LEVEL=2
WORKDIR /app

# Dependencies first (cached layer), then the project itself.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --group llamacpp --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --group llamacpp --no-editable

# ---------------------------------------------------------------- weights ----
FROM python:${PYTHON_VERSION}-slim AS weights
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*
# The Gemma 4 E2B show-your-work fine-tune (docs/engineering-log.md, 2026-12-21),
# Q4_K_M, built by training/export_gemma4.py and uploaded to the Hub.
ARG MODEL_REPO=yogasuhas/finsight-gemma4-e2b-sw-GGUF
ARG MODEL_FILE=finsight-e2b-sw-r16-Q4_K_M.gguf
ARG DOWNLOAD_WEIGHTS=1
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" FASTEMBED_CACHE_PATH=/weights/fastembed
RUN mkdir -p /weights/models /weights/fastembed \
 && if [ "$DOWNLOAD_WEIGHTS" = "1" ]; then \
      python -c "from huggingface_hub import hf_hub_download as d; d('${MODEL_REPO}', '${MODEL_FILE}', local_dir='/weights/models')" \
   && python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')" ; \
    fi
# The 10-K index, in its own layer: a new index does not re-download the model.
ARG INDEX_REPO=yogasuhas/finsight-10k-index
# Pinned dataset commit (20,268 chunks), so the image is reproducible. Re-pin after
# scripts/publish_index.py uploads a rebuilt index.
ARG INDEX_REVISION=e30d6349deed146fcbafea552b01b0f4820d83f6
RUN python -c "from huggingface_hub import snapshot_download as s; s('${INDEX_REPO}', repo_type='dataset', revision='${INDEX_REVISION}', local_dir='/weights/index', allow_patterns=['*.json', '*.jsonl', '*.npy'])"

# ---------------------------------------------------------------- runtime ----
FROM python:${PYTHON_VERSION}-slim AS runtime
ARG MODEL_FILE=finsight-e2b-sw-r16-Q4_K_M.gguf

# libgomp: OpenMP runtime used by llama.cpp.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# Non-root user with uid 1000 (what Hugging Face Spaces expects).
RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --from=weights --chown=app:app /weights /weights

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    FASTEMBED_CACHE_PATH=/weights/fastembed \
    HF_HUB_OFFLINE=1 \
    FINSIGHT_BACKEND=llamacpp \
    FINSIGHT_GGUF_PATH=/weights/models/${MODEL_FILE} \
    FINSIGHT_PROMPT_FORMAT=gemma4 \
    FINSIGHT_ANSWER_FORMAT=show_work \
    FINSIGHT_LIBRARY_DIR=/weights/index \
    FINSIGHT_N_THREADS=2
# FINSIGHT_N_THREADS: the container sees every host core but may get only a few
# (HF cpu-basic: 2). Too many llama.cpp threads on 2 vCPUs made answers time out
# (>120 s -> 16 s). Override with -e FINSIGHT_N_THREADS=... on bigger machines.

# Last, so a new commit does not invalidate the cached layers above.
ARG GIT_SHA=dev
ENV FINSIGHT_GIT_SHA=${GIT_SHA}

USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

# --proxy-headers: behind a load balancer, rate limits apply to the real client IP.
CMD ["sh", "-c", "uvicorn finsight.api:create_app --factory --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*' --workers 1"]
