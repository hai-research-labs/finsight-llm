# Training

GPU-only. A separate uv project so CUDA, unsloth and triton never enter the
serving environment or CI.

```powershell
# from the repo root
uv run python scripts/prepare_sft.py                         # build data/processed/*
uv sync --project training                                   # first time: creates training/.venv
uv run --project training python training/train_sft.py --smoke   # 20 steps, ~2 min
uv run --project training python training/train_sft.py           # full run
uv run --project training python training/export.py              # merge adapter -> 16-bit + Modelfile

# GGUF: llama.cpp converter (cloned once next to the repo) + prebuilt llama-quantize.exe
#   git clone --depth 1 https://github.com/ggml-org/llama.cpp ..\llama.cpp
#   unzip a llama.cpp Windows CPU release (bin-win-cpu-x64) into ..\llama-bin
uv run --project training --with sentencepiece python ..\llama.cpp\convert_hf_to_gguf.py models\runs\qlora-r16-v1\merged --outtype f16 --outfile models\finsight-ft-f16.gguf
..\llama-bin\llama-quantize.exe models\finsight-ft-f16.gguf models\finsight-ft-Q4_K_M.gguf Q4_K_M
ollama create finsight-ft -f models/runs/qlora-r16-v1/Modelfile
```

Outputs go to `models/runs/<run_name>/` (gitignored): the LoRA adapter and
`run_log.json` with the config, losses and duration. `export.py` adds
`merged/` (16-bit safetensors, ~6.5 GB) and a `Modelfile` that reuses the base
`llama3.2:3b` chat template, so base and fine-tune are prompted the same way.
`models/finsight-ft-Q4_K_M.gguf` (~2 GB) is the one file served by both Ollama
(eval) and llama-cpp-python (container).
