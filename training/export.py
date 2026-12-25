"""Merge the LoRA adapter into the base model and prepare it for Ollama.

Run from the repo root, using the training environment (GPU machine only):

    uv run --project training python training/export.py      # merged/ + Modelfile
    # then convert + quantize with llama.cpp (see training/README.md)
    ollama create finsight-ft -f models/runs/qlora-r16-v1/Modelfile

Why this route (interview notes):
- The adapter was trained on a 4-bit base. Merging into the 4-bit weights would
  bake in quantization error twice, so unsloth merges into the original 16-bit
  weights (it downloads them once, ~6.5 GB) and saves 16-bit safetensors.
- The 16-bit model is converted to GGUF with llama.cpp's converter and quantized
  to Q4_K_M with its prebuilt `llama-quantize`. Newer Ollama no longer offers
  Q4_K_M in `ollama create -q`, and we want one GGUF file that both Ollama (eval)
  and llama-cpp-python (container) load, so both serve the exact same weights.
- The Modelfile reuses the chat template of the base `llama3.2:3b` model from
  Ollama, so base and fine-tune are prompted identically in the eval.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml
from unsloth import FastLanguageModel

ROOT = Path(__file__).resolve().parents[1]
BASE_OLLAMA_MODEL = "llama3.2:3b"
STOP_TOKENS = ["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)
    return config


def base_template() -> str:
    """Chat template of the base model as Ollama serves it."""
    if shutil.which("ollama") is None:
        raise SystemExit("ollama not found on PATH: install it and `ollama pull llama3.2:3b`")
    out = subprocess.run(
        ["ollama", "show", BASE_OLLAMA_MODEL, "--template"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return out.stdout.strip()


def write_modelfile(run_dir: Path, gguf: Path) -> Path:
    rel = Path(os.path.relpath(gguf, run_dir)).as_posix()
    lines = [f"FROM {rel}", f'TEMPLATE """{base_template()}"""']
    lines += [f'PARAMETER stop "{tok}"' for tok in STOP_TOKENS]
    path = run_dir / "Modelfile"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def rel(path: Path) -> str:
    """Repo-relative path with backslashes, ready to paste into PowerShell."""
    return str(path.relative_to(ROOT)).replace("/", "\\")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter for Ollama/GGUF")
    parser.add_argument("--config", type=Path, default=ROOT / "training/configs/train_llama.yaml")
    parser.add_argument("--run-name", help="defaults to run_name in the config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_name = args.run_name or cfg["run_name"]
    run_dir = ROOT / cfg["output_dir"] / run_name
    adapter_dir = run_dir / "adapter"
    merged_dir = run_dir / "merged"
    if not adapter_dir.exists():
        raise SystemExit(f"No adapter at {adapter_dir}: train first")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_dir),
        max_seq_length=cfg["max_seq_length"],
        dtype=None,
        load_in_4bit=True,
    )
    model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
    # v1 predates this naming and is models/finsight-ft-Q4_K_M.gguf
    gguf = ROOT / "models" / f"{run_name}-Q4_K_M.gguf"
    f16 = ROOT / "models" / f"{run_name}-f16.gguf"
    modelfile = write_modelfile(run_dir, gguf)

    print(f"Merged model: {merged_dir}")
    print(f"Modelfile:    {modelfile} (FROM {gguf.name})")
    print("Next (PowerShell, repo root):")
    print(
        "  uv run --project training --with sentencepiece python "
        f"..\\llama.cpp\\convert_hf_to_gguf.py {rel(merged_dir)} --outtype f16 --outfile {rel(f16)}"
    )
    print(f"  ..\\llama-bin\\llama-quantize.exe {rel(f16)} {rel(gguf)} Q4_K_M")
    print(f"  ollama create finsight-{run_name} -f {rel(modelfile)}")


if __name__ == "__main__":
    main()
