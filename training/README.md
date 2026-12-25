# Training

Fine-tunes Gemma 4 E2B with LoRA so that it shows its work: each figure with its source passage, then a
formula. This is a separate uv project, so CUDA, unsloth and triton never enter the serving environment
or CI. The released model was trained on one 8 GB laptop GPU (RTX 2080) in 2 h 13 min.

Run everything from the root of the repository:

```powershell
# 1. Data: 10-Ks and XBRL of 51 companies -> 1,375 examples, each checked by the calculator
uv run python scripts/build_sft_corpus.py
uv run python scripts/build_sft_show_work.py

# 2. Training
uv sync --project training                                                  # once
uv run --project training python training/train_gemma4.py --check-template  # training and serving use the same text
uv run --project training python training/train_gemma4.py --smoke           # 20 steps
uv run --project training python training/train_gemma4.py                   # full run

# 3. Export: merge the adapter into the 16-bit model (needs about 12 GB of free memory)
uv run --project training python training/export_gemma4.py                  # then run the commands it prints
```

- **Before training,** close programs that use the GPU. `--check-template` needs Ollama with
  `gemma4:e2b`; quit Ollama again for the full run.
- **Settings** are in `configs/train_gemma4.yaml`.
- **Base models.** Training reads `models/hf/gemma-4-E2B-it-unsloth-bnb-4bit` and the export
  `models/hf/gemma-4-E2B-it`. If Python on Windows cannot reach huggingface.co, download them in a container:

  ```powershell
  docker run --rm -v "${PWD}/models/hf:/out" python:3.12-slim sh -c "pip install -q huggingface_hub && hf download unsloth/gemma-4-E2B-it --local-dir /out/gemma-4-E2B-it"
  ```

- **Outputs** go to `models/runs/<run_name>/` (not in git): the adapter, and `run_log.json` with the
  settings, losses and duration.
- **Export** converts and quantizes with llama.cpp to GGUF Q4_K_M, the format the server uses. The base model
  is built the same way, so a comparison measures only the training.
- **Evaluation:** `scripts/eval_heldout.py`, on 40 companies that are not in the training data.

`train_sft.py`, `export.py` and `configs/train_llama.yaml` are the earlier fine-tune of Llama 3.2 3B. It did not
beat its base model and is kept because the engineering log refers to it.
