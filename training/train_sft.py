"""QLoRA fine-tuning of Llama 3.2 3B Instruct on the RAG-shaped SFT data.

Run from the repo root, using the training environment (GPU machine only):

    uv run --project training python training/train_sft.py --smoke   # 20 steps, checks the pipeline
    uv run --project training python training/train_sft.py           # full run

Key choices (interview notes):
- 4-bit base + rank-16 LoRA on all 7 projection layers: fits an 8 GB GPU.
- Loss on the assistant answer only (train_on_responses_only): the model is not
  rewarded for reproducing the long sources, only for answering from them.
- Same prompt builder as serving (finsight.prompts), so there is no train/serve skew.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# unsloth must be imported before transformers/trl so its patches apply.
from unsloth import FastLanguageModel  # noqa: I001
from unsloth.chat_templates import get_chat_template, train_on_responses_only

import yaml
from datasets import Dataset, load_dataset
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # finsight.prompts is plain Python, no deps

from finsight.prompts import render_chat  # noqa: E402

USER_HEADER = "<|start_header_id|>user<|end_header_id|>\n\n"
ASSISTANT_HEADER = "<|start_header_id|>assistant<|end_header_id|>\n\n"


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)
    return config


def load_split(path: Path, limit: int | None, seed: int) -> Dataset:
    ds = load_dataset("json", data_files=str(path), split="train")
    if limit is not None and limit < len(ds):
        ds = ds.shuffle(seed=seed).select(range(limit))
    return ds


def check_template(tokenizer: Any, messages: list[dict[str, str]]) -> None:
    """Stop before training if the text the model trains on differs from what
    Ollama and llama.cpp are sent at inference (finsight.prompts.render_chat).
    A silent mismatch here made eval and serving run a different prompt."""
    trained = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    rendered = render_chat(messages, add_generation_prompt=False)  # type: ignore[arg-type]
    served = tokenizer.bos_token + rendered
    if trained != served:
        pairs = zip(trained, served, strict=False)
        at = next((i for i, (a, b) in enumerate(pairs) if a != b), min(len(trained), len(served)))
        lo = max(0, at - 80)
        raise SystemExit(
            f"Chat template mismatch at char {at}:\n"
            f"  train: {trained[lo : at + 80]!r}\n  serve: {served[lo : at + 80]!r}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA SFT for finsight-llm")
    parser.add_argument("--config", type=Path, default=ROOT / "training/configs/train_llama.yaml")
    parser.add_argument("--smoke", action="store_true", help="20 steps on 64 examples")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcfg, dcfg, lcfg = cfg["train"], cfg["data"], cfg["lora"]
    run_name = cfg["run_name"] + ("-smoke" if args.smoke else "")
    run_dir = ROOT / cfg["output_dir"] / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- model ---------------------------------------------------------------
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["base_model"],
        max_seq_length=cfg["max_seq_length"],
        dtype=None,
        load_in_4bit=True,
    )
    tokenizer = get_chat_template(tokenizer, chat_template=cfg["chat_template"])
    model = FastLanguageModel.get_peft_model(
        model,
        r=lcfg["r"],
        lora_alpha=lcfg["alpha"],
        lora_dropout=lcfg["dropout"],
        target_modules=lcfg["target_modules"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=tcfg["seed"],
    )

    # ---- data ----------------------------------------------------------------
    train_limit = 64 if args.smoke else dcfg["max_train_examples"]
    val_limit = 16 if args.smoke else dcfg["max_val_examples"]
    train_ds = load_split(ROOT / dcfg["train_file"], train_limit, tcfg["seed"])
    val_ds = load_split(ROOT / dcfg["val_file"], val_limit, tcfg["seed"])

    check_template(tokenizer, train_ds[0]["messages"])

    def to_text(batch: dict[str, list[Any]]) -> dict[str, list[str]]:
        return {
            "text": [
                tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
                for m in batch["messages"]
            ]
        }

    train_ds = train_ds.map(to_text, batched=True, remove_columns=train_ds.column_names)
    val_ds = val_ds.map(to_text, batched=True, remove_columns=val_ds.column_names)

    # ---- trainer -------------------------------------------------------------
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=cfg["max_seq_length"],
            dataset_num_proc=1,  # >1 breaks on Windows
            packing=False,
            num_train_epochs=tcfg["epochs"],
            max_steps=20 if args.smoke else tcfg["max_steps"],
            per_device_train_batch_size=tcfg["per_device_batch_size"],
            per_device_eval_batch_size=tcfg["per_device_batch_size"],
            gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
            learning_rate=tcfg["learning_rate"],
            warmup_ratio=tcfg["warmup_ratio"],
            lr_scheduler_type=tcfg["lr_scheduler"],
            weight_decay=tcfg["weight_decay"],
            optim=tcfg["optim"],
            fp16=tcfg["fp16"],
            bf16=not tcfg["fp16"],
            logging_steps=5 if args.smoke else tcfg["logging_steps"],
            eval_strategy="steps",
            eval_steps=10 if args.smoke else tcfg["eval_steps"],
            save_strategy="no",
            seed=tcfg["seed"],
            output_dir=str(run_dir / "checkpoints"),
            report_to="none",
        ),
    )
    trainer = train_on_responses_only(
        trainer, instruction_part=USER_HEADER, response_part=ASSISTANT_HEADER
    )

    start = time.time()
    result = trainer.train()
    metrics = trainer.evaluate()
    minutes = (time.time() - start) / 60

    # ---- save ----------------------------------------------------------------
    adapter_dir = run_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    log = {
        "run_name": run_name,
        "config": cfg,
        "smoke": args.smoke,
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "train_loss": result.training_loss,
        "eval_loss": metrics.get("eval_loss"),
        "minutes": round(minutes, 1),
        "log_history": trainer.state.log_history,
    }
    (run_dir / "run_log.json").write_text(json.dumps(log, indent=2, default=str) + "\n")
    print(f"Saved adapter to {adapter_dir}")
    print(f"train_loss={result.training_loss:.4f} eval_loss={metrics.get('eval_loss')}")


if __name__ == "__main__":
    main()
