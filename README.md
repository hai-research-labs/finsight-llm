# finWren

Answers to questions about US companies' SEC 10-K annual reports, with every number cited to
the filing and every calculation recomputed. A small language model, fine-tuned for this task,
reads passages found in the filings; deterministic checks decide whether its answer is shown.
It runs on a 2-core CPU server without a GPU.

- **Live:** <https://finwren.yogasuhas.com> (chat page; Architecture, Development and
  Performance pages describe the system and its measurements)
- **For AI assistants:** a public MCP server at `https://finwren.yogasuhas.com/mcp`
  ([Integrations](https://finwren.yogasuhas.com/integrations))

## What it does

1. **Finds the passages.** The question's company and fiscal year are detected (tickers,
   names, misspellings) and the company's 10-K is searched: keyword (BM25) search for
   questions about reported numbers, keyword and meaning-based (bge-small) search combined
   for questions about text, in a Qdrant vector database.
2. **Writes the answer.** Gemma 4 E2B, fine-tuned with LoRA, answers from four passages in a
   "show your work" format: each figure with its source passage, then a formula.
3. **Checks it before it is shown.**
   - Every figure must appear in the passage it cites.
   - A calculator recomputes the formula.
   - Each standard line item (revenue, net income, payables, ...) is compared with the
     value the company reported to the SEC in XBRL for that fiscal year.
   - The result is compared with the filed value of the item and year the question asks for.
   - A label shows the outcome: **SEC verified**, **Found in the filing, not SEC verified**, or
     **Withheld** with the reason. When the passages do not hold a standard figure, the filed
     value is given instead, named as SEC data. Requests for investment advice and attempts to change the
     instructions are refused.
4. **Answers ranges and ratios from filed data.** A question about several years of a standard item, or
   for a ratio, growth rate or average of standard items, is answered from the SEC's XBRL company
   facts, without the model. The page shows the inputs, the formula and a link to each 10-K. A
   definition in the question ("DPO is defined as ...") is followed as written.

| Component | Choice |
|---|---|
| Model | Gemma 4 E2B, LoRA fine-tune (r=16), GGUF Q4_K_M, served by the llama.cpp server |
| Search | BM25 + bge-small-en-v1.5 (fastembed, ONNX), reciprocal-rank fusion, Qdrant 1.21 |
| App | Python 3.12, FastAPI, uv |
| Interfaces | Chat page, JSON API (`/ask`, `/ask/stream`), MCP (stdio and Streamable HTTP) |
| Hosting | One AWS EC2 m7i-flex.large (2 vCPU, 8 GB), Docker Compose, Caddy (HTTPS) |
| Delivery | GitHub Actions builds and tests one image (GHCR). A merge goes to staging; a version tag goes to the live site. The server pulls each release, checks its health and rolls back by itself. |
| Observability | OpenTelemetry traces of every answer (Arize Phoenix, private), live counts on the Performance page |

## Results

All test companies are absent from the training data.

| Test | Result |
|---|---|
| 530 number questions on 40 companies, right passages given: correct | **429** (81%); before fine-tuning 365 as released, 308 built the same way; Gemma 4 E4B 432 |
| 93 questions whose passages lack the answer: a number invented | **13**; same model untrained 70; Gemma 4 E4B 39 |
| Multi-step calculations (83 of the 530): correct | **61**; untrained model 13 with a plain prompt, 48 with the show-your-work prompt and calculator |
| Search, 1,431 questions on 42 companies: all numbers of the answer in the 4 passages found | **71.4%** formal, **81.8%** casual wording (first search design 54.9% and 39.8%) |
| 87 facts, each asked in six wordings, end to end: correct of 522 | **364** (326 before the latest search change) |
| FinanceBench, 51 number questions, end to end with search: correct | **21** (24 before the latest search change, 18 with the first search design; 33 with the right page given) |
| Same: answers shown after every check that are correct | **19 of 24** (79%), with 27 of the 51 questions declined or withheld; 12 of the 24 are labelled SEC verified |
| FinanceBench, 61 descriptive questions: answers shown / supported by the passages (local judge) | **20** / 0.71; agreement with the reference answer 0.18 |
| Time per answer on the 2-vCPU server | about 21 s |

- The fine-tune's gain is significant against the released model with the same prompt (365, McNemar's
  exact test, p = 8×10⁻⁸) and against an untrained model built the same way (308, p = 2×10⁻¹⁹).
- Between the fine-tune and Gemma 4 E4B, a model twice its size, the test finds no significant
  difference (p = 0.85). That does not prove that they are equal.
- The latest search change helps the wording test and lost three FinanceBench questions
  (p = 0.25). It was kept because the larger search test improved.
- FinanceBench is scored strictly. Three of the five shown answers scored wrong differ from the
  reference mainly by rounding: $381.6 million against $382 million, $4,625 million against
  $4.60 billion, and a return on assets of 1.42% against 0.01.
- The first search design was measured on an earlier version of the search test with 1,420 questions.
  The two versions give similar scores: the second design reached 63.4% on 1,420 and 64.4% on 1,431.
- FinanceBench has 10,231 questions, but only 150 are public. The 112 on 10-K reports are used here: 51 have a
  plain number as the answer, 61 need text. The other 38 are on documents that the library does not hold.
- FinanceBench guided some of the fixes, so its scores are development results. The 530 number
  questions were used for no training data, but they also chose the base model and the answer format.
  Questions for which the passages hold only a part of the figures were left out of that test.
- The fine-tune took 2 h 14 min on one 8 GB laptop GPU (RTX 2080).
- How each result was reached, including the approaches that failed, is in
  [docs/engineering-log.md](docs/engineering-log.md).

## Run it

### With Docker (the released image, model and index included)

```bash
cd deploy/hai-lab
export FINSIGHT_IMAGE=ghcr.io/hai-research-labs/finsight-llm:live
docker compose -f compose.yml -f compose.ci.yml up -d llama qdrant finsight
# first start downloads the 3 GB model; then open http://localhost:7860
```

Optional settings go in `deploy/hai-lab/finsight.env`:
- `FINSIGHT_SEC_EDGAR_USER_AGENT="Your Name you@example.com"` turns on the XBRL answers,
  the XBRL check and adding companies by ticker. The SEC requires a contact address.
- `FINSIGHT_OTEL_ENDPOINT` sends traces.

### From source

Requirements: [uv](https://docs.astral.sh/uv/), Docker (for the model server), Python 3.12.

```bash
uv sync
# the fine-tuned model, served by llama.cpp as in production
docker run -d -p 8080:8080 ghcr.io/ggml-org/llama.cpp:server-b13597 \
  --hf-repo yogasuhas/finsight-gemma4-e2b-sw-GGUF --hf-file finsight-e2b-sw-r16-Q4_K_M.gguf \
  --alias finsight-e2b-sw-r16-Q4_K_M --host 0.0.0.0 --port 8080 --ctx-size 8192 \
  --batch-size 2048 --ubatch-size 2048 --flash-attn on
export SEC_EDGAR_USER_AGENT="Your Name you@example.com" FINSIGHT_SEC_EDGAR_USER_AGENT="$SEC_EDGAR_USER_AGENT"
uv run python scripts/download_data.py                  # FinanceBench and training data
uv run python scripts/build_library.py --financebench   # download 10-Ks, build the index
export FINSIGHT_BACKEND=llamaserver FINSIGHT_LLAMA_SERVER_MODEL=finsight-e2b-sw-r16-Q4_K_M \
       FINSIGHT_PROMPT_FORMAT=gemma4 FINSIGHT_ANSWER_FORMAT=show_work
uv run uvicorn finsight.api:create_app --factory --port 7860
```

Checks run before every commit and in CI: `uv run ruff check`, `uv run ruff format --check`,
`uv run mypy src scripts tests`, `uv run pytest`. CI also uses the pages in a browser:
`uv run --group browser pytest tests/browser`. [docs/testing.md](docs/testing.md) lists the tests of every feature.

### Use it from an AI assistant

```bash
claude mcp add --transport http finwren https://finwren.yogasuhas.com/mcp
```

The tools are `ask_10k`, `search_filings` and `list_library`. Other clients and a local (stdio)
setup are on the [Integrations](https://finwren.yogasuhas.com/integrations) page.

## Reproduce the measurements

```bash
uv run python scripts/build_heldout.py                       # held-out test set (40 companies)
uv run python scripts/eval_heldout.py --run-name heldout-sft # with the model settings above
uv run python scripts/eval_search.py --download              # search test data (42 companies)
uv run python scripts/eval_search.py --run-name search       # search ablations, no model
uv run python scripts/evaluate.py --mode rag --xbrl-check --run-name rag   # FinanceBench end to end
uv run python scripts/compare_runs.py <run-a> <run-b>        # paired comparison, McNemar's test
uv run --group judge python scripts/eval_judge.py <run>      # descriptive answers, local judge (Ragas)
```

The experiments behind these numbers, also the failed ones, are listed in [docs/experiments.toml](docs/experiments.toml).
Their answers, settings and training logs are [published](https://huggingface.co/datasets/yogasuhas/finwren-experiments);
`scripts/build_experiments.py` collects them.

The judge runs on a local Ollama server (default `qwen2.5:7b`); nothing is sent to a paid service.

## Train the model

Training is a separate uv project (`training/`, CUDA, unsloth), so GPU packages never enter the
serving environment.

```bash
uv run python scripts/build_sft_corpus.py             # training corpus: 10-Ks and XBRL of 51 companies
uv run python scripts/build_sft_show_work.py          # 1,375 show-your-work examples, each checked by the calculator
uv run --project training python training/train_gemma4.py --check-template   # train/serve prompt parity
uv run --project training python training/train_gemma4.py                    # LoRA r=16, 2 epochs
uv run --project training python training/export_gemma4.py                   # merge, then GGUF Q4_K_M
```

- Rows longer than the sequence limit are dropped, so 1,365 examples are trained on.
- Validation uses six companies held out whole.
- No held-out test company or FinanceBench company is used.

## Repository

The project was called finsight-llm until December 2026. The Python package, the `FINSIGHT_` settings, the container
image and the published model and index keep that name.

| Path | Contents |
|---|---|
| `src/finsight/` | the app: answer pipeline (`service.py`), API and pages (`api.py`, `static/`), MCP (`mcp_server.py`, `mcp_http.py`), settings (`config.py`) |
| `src/finsight/rag/` | search: splitting reports into passages, the index, and which passages a question gets |
| `src/finsight/sec/` | SEC data: downloads, reported totals, multi-year tables, ratios and the figure check |
| `src/finsight/checks/` | checks around an answer: guardrails, recomputed arithmetic, units |
| `src/finsight/ops/` | running the service: limits, metering, storage, traces |
| `src/finsight/evals/` | test sets, scoring and comparisons; not used by the running app |
| `src/finsight/data/` | training data |
| `tests/unit/` | one test file per module, in the same folders |
| `tests/integration/` | the whole app and the release script, with stand-ins for the SEC, the model and Docker |
| `tests/browser/` | the pages, used in a real browser on three screen sizes |
| `scripts/` | data, index, evaluation and release scripts |
| `training/` | fine-tuning and export |
| `deploy/hai-lab/` | Compose file, Caddy configuration and release script of the server |
| `docs/product.md` | the customer, the problem with its evidence, and the requirement each feature serves |
| `docs/engineering-log.md` | every problem found, its cause, the fix and the measurement |

## Limits

- Only US companies' annual reports (10-K) are covered. Quarterly (10-Q) and current (8-K)
  reports are not.
- Questions about text, such as risks or strategy, are often declined (41 of 61 in the
  FinanceBench test): the fine-tune was trained on questions about numbers.
- About 21 s per answer and one answer at a time on the 2-vCPU server; further questions wait
  in a short queue.
- It reports what filings state. It gives no investment advice.

## Licence

The code is under the MIT licence. The model weights follow the licence of Gemma 4 (see its model card). SEC filings are public records.
