"""Merge the Gemma 4 LoRA adapter and register base + fine-tune in Ollama the same way.

Run from the repo root, after training (CPU is enough; needs ~12 GB free RAM):

    # once: unsloth/gemma-4-E2B-it -> models/hf/gemma-4-E2B-it (16-bit), with the
    # same docker `hf download` command as the 4-bit base (huggingface.co is
    # unreachable from Windows Python)
    uv run --project training python training/export_gemma4.py
    # then the llama.cpp convert/quantize and `ollama create` commands it prints

Why this route (interview notes):
- The adapter was trained on a 4-bit base. It is merged into the original
  16-bit weights (plain PEFT on the CPU), not into the 4-bit ones, so the
  quantization error is not baked in twice.
- Fair comparison: the base model is imported from the same 16-bit weights,
  with the same quantization and the same Ollama template as the fine-tune.
  So "SFT vs base" differs only in the LoRA weights, not in quantization or
  packaging (Ollama's own gemma4:e2b was quantized by someone else).
- The Modelfiles copy TEMPLATE and PARAMETER lines from Ollama's gemma4:e2b,
  which the template check proved is the exact text the model was trained on.
- Quantization goes through llama.cpp (convert_hf_to_gguf.py -> llama-quantize
  Q4_K_M): Ollama on Windows cannot quantize safetensors (its --quantize types
  need Apple's MLX runtime, and it no longer offers K-quants).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)
    return config


def ollama_settings(model: str) -> list[str]:
    """TEMPLATE / PARAMETER / SYSTEM blocks of an Ollama model's Modelfile."""
    if shutil.which("ollama") is None:
        raise SystemExit(f"ollama not found on PATH: start it and `ollama pull {model}`")
    text = subprocess.run(
        ["ollama", "show", model, "--modelfile"],
        capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout  # fmt: skip
    keep, block, inside = [], [], False
    for line in text.splitlines():
        starts = line.startswith(("TEMPLATE", "PARAMETER", "SYSTEM", "RENDERER", "PARSER"))
        if not inside and starts:
            block = [line]
            inside = line.count('"""') == 1  # a multi-line """...""" block opens here
            if not inside:
                keep.append(line)
        elif inside:
            block.append(line)
            if '"""' in line:
                keep.append("\n".join(block))
                inside = False
    return keep


def write_modelfile(path: Path, weights: Path, settings: list[str]) -> None:
    lines = [f"FROM {weights.resolve().as_posix()}", *settings]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Gemma 4 LoRA, write Ollama Modelfiles")
    parser.add_argument("--config", type=Path, default=ROOT / "training/configs/train_gemma4.yaml")
    parser.add_argument("--base-16bit", type=Path, default=ROOT / "models/hf/gemma-4-E2B-it")
    parser.add_argument("--quant", default="Q4_K_M")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_dir = ROOT / cfg["output_dir"] / cfg["run_name"]
    adapter, merged = run_dir / "adapter", run_dir / "merged"
    if not adapter.exists():
        raise SystemExit(f"No adapter at {adapter}: train first")
    if not args.base_16bit.exists():
        raise SystemExit(f"No 16-bit base at {args.base_16bit}: see the docker command above")

    print("Loading the 16-bit base on the CPU ...")
    base = AutoModelForImageTextToText.from_pretrained(
        args.base_16bit, torch_dtype=torch.bfloat16, device_map="cpu"
    )
    model = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    model.save_pretrained(merged, safe_serialization=True)
    AutoProcessor.from_pretrained(args.base_16bit).save_pretrained(merged)
    print(f"Merged model: {merged}")

    models = ROOT / "models"
    builds = {
        "Modelfile": (merged, models / cfg["run_name"], f"finsight-{cfg['run_name']}"),
        "Modelfile.base": (args.base_16bit, models / "e2b-base", "finsight-e2b-base"),
    }
    settings = ollama_settings(cfg["ollama_base_model"])
    print("Next (PowerShell, repo root; llama.cpp in ..\\llama.cpp, binaries in ..\\llama-bin):")
    for modelfile, (source, stem, name) in builds.items():
        gguf = Path(f"{stem}-{args.quant}.gguf")
        write_modelfile(run_dir / modelfile, gguf, settings)
        print(
            "  uv run --project training --with sentencepiece python "
            f"..\\llama.cpp\\convert_hf_to_gguf.py {source} --outtype f16 --outfile {stem}-f16.gguf"
        )
        print(f"  ..\\llama-bin\\llama-quantize.exe {stem}-f16.gguf {gguf} {args.quant}")
        print(f"  ollama create {name} -f {run_dir / modelfile}")


if __name__ == "__main__":
    main()
