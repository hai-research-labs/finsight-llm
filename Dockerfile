# syntax=docker/dockerfile:1.7
# finsight-llm: FastAPI app + 10-K library (retrieval, guardrails, calculator).
#
#   docker build -t finsight-llm .
#   docker compose -f deploy/hai-lab/compose.yml up   (app + model server)
#
# The language model runs in a second container, llama.cpp's official server
# (FINSIGHT_LLAMA_SERVER_URL, default http://llama:8080): its image picks the
# fastest CPU kernels at start, which a portable build of our own cannot.
# Embedding weights and the 10-K index are baked in at build time, so every
# instance serves identical data. The index is not in git (63 MB of derived
# data): it is a versioned Hugging Face dataset, pinned below
# (scripts/publish_index.py).

ARG PYTHON_VERSION=3.12

# ---------------------------------------------------------------- builder ----
FROM python:${PYTHON_VERSION}-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Dependencies first (cached layer), then the project itself.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-editable

# ---------------------------------------------------------------- weights ----
FROM python:${PYTHON_VERSION}-slim AS weights
# libgomp: OpenMP runtime (some ONNX Runtime builds used by fastembed load it).
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*
ARG DOWNLOAD_WEIGHTS=1
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" FASTEMBED_CACHE_PATH=/weights/fastembed
RUN mkdir -p /weights/fastembed \
 && if [ "$DOWNLOAD_WEIGHTS" = "1" ]; then \
      python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')" ; \
    fi
# The 10-K index, in its own layer: a new index does not re-download the embedder.
ARG INDEX_REPO=yogasuhas/finsight-10k-index
# Pinned dataset commit (20,268 chunks), so the image is reproducible. Re-pin after
# scripts/publish_index.py uploads a rebuilt index.
ARG INDEX_REVISION=82b2c6a7bd8a2af7b76f2bfe507401dd243f67de
RUN python -c "from huggingface_hub import snapshot_download as s; s('${INDEX_REPO}', repo_type='dataset', revision='${INDEX_REVISION}', local_dir='/weights/index', allow_patterns=['*.json', '*.jsonl', '*.npy'])"

# ---------------------------------------------------------------- runtime ----
FROM python:${PYTHON_VERSION}-slim AS runtime
# libgomp: OpenMP runtime (some ONNX Runtime builds used by fastembed load it).
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# Non-root user with uid 1000 (what Hugging Face Spaces expects). /app/state is
# owned by that user, so a named volume mounted there is writable.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/state && chown app:app /app/state
WORKDIR /app

COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --from=weights --chown=app:app /weights /weights

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    FASTEMBED_CACHE_PATH=/weights/fastembed \
    HF_HUB_OFFLINE=1 \
    FINSIGHT_BACKEND=llamaserver \
    FINSIGHT_LLAMA_SERVER_URL=http://llama:8080 \
    FINSIGHT_LLAMA_SERVER_MODEL=finsight-e2b-sw-r16-Q4_K_M \
    FINSIGHT_PROMPT_FORMAT=gemma4 \
    FINSIGHT_ANSWER_FORMAT=show_work \
    FINSIGHT_LIBRARY_DIR=/weights/index \
    FINSIGHT_METRICS_FILE=/app/state/metrics.json \
    FINSIGHT_DATABASE_FILE=/app/state/finsight.db \
    FINSIGHT_DISK_REPORT_FILE=/app/state/disk.json

# Last, so a new commit does not invalidate the cached layers above.
ARG GIT_SHA=dev
ENV FINSIGHT_GIT_SHA=${GIT_SHA}

USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

# --proxy-headers: behind a load balancer, rate limits apply to the real client IP.
CMD ["sh", "-c", "uvicorn finsight.api:create_app --factory --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*' --workers 1"]
