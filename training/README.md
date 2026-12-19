# Training

GPU-only. A separate uv project so CUDA, unsloth and triton never enter the
serving environment or CI.

```powershell
# from the repo root
uv run python scripts/prepare_sft.py                         # build data/processed/*
uv sync --project training                                   # first time: creates training/.venv
uv run --project training python training/train_sft.py --smoke   # 20 steps, ~2 min
uv run --project training python training/train_sft.py           # full run
```

Outputs go to `models/runs/<run_name>/` (gitignored): the LoRA adapter and
`run_log.json` with the config, losses and duration.
