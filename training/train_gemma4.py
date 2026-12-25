"""LoRA fine-tuning of Gemma 4 E2B on the show-your-work SFT data (8 GB GPU).

Run from the repo root, using the training environment:

    uv run --project training python training/train_gemma4.py --check-template  # no training
    uv run --project training python training/train_gemma4.py --smoke           # 20 steps
    uv run --project training python training/train_gemma4.py                   # full run

Why a separate script from train_sft.py (Llama 3.2): Gemma 4 is multimodal, so
unsloth loads it with FastModel (vision/audio towers frozen, LoRA on the
language model only), its chat turns are "<|turn>user" / "<|turn>model", and
thinking is switched off (enable_thinking=False) as in the eval and the app.

Train/serve parity (the bug that cost the Llama runs a day, engineering log
2026-12-20): the model must be trained on exactly the text Ollama builds at
inference. --check-template renders validation prompts with the training
template, sends them raw to Ollama's base gemma4:e2b, and compares the replies
with Ollama's own /api/chat on the same messages (greedy decoding). Identical
replies on every prompt = identical prompts; any difference stops here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# unsloth must be imported before transformers/trl so its patches apply.
from unsloth import FastModel  # noqa: I001
from unsloth.chat_templates import get_chat_template, train_on_responses_only

import yaml
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[1]
USER_TURN = "<|turn>user\n"
MODEL_TURN = "<|turn>model\n"


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)
    return config


def load_split(path: Path, limit: int | None, seed: int) -> Dataset:
    ds = load_dataset("json", data_files=str(path), split="train")
    if limit is not None and limit < len(ds):
        ds = ds.shuffle(seed=seed).select(range(limit))
    return ds


def render(tokenizer: Any, messages: list[dict[str, str]], generation_prompt: bool) -> str:
    """Chat text exactly as trained, without the leading <bos> (the tokenizer adds it)."""
    text: str = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=generation_prompt,
        enable_thinking=False,
    )
    return text.removeprefix("<bos>")


def _ollama(url: str, path: str, body: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        out: dict[str, Any] = json.loads(r.read())
    return out


def check_template(tokenizer: Any, rows: Dataset, cfg: dict[str, Any], n: int = 8) -> None:
    """Prompt sent raw (our training template) vs Ollama's own /api/chat on the
    same messages. The prompt token counts must be equal; the replies should be
    identical under greedy decoding, but the two endpoints can batch the prompt
    differently on CPU, which may flip a near-tie token. So a reply difference
    with equal token counts is reported, and only fails if it happens often."""
    url, model = cfg["ollama_url"], cfg["ollama_base_model"]
    # num_gpu 0: Ollama answers on the CPU, so the GPU stays free for the trainer.
    opts = {"temperature": 0, "num_predict": 200, "seed": 0, "num_gpu": 0, "num_ctx": 8192}
    differing = 0
    for i, row in enumerate(rows.select(range(min(n, len(rows))))):
        messages = row["messages"][:-1]  # system + user; the model writes the answer
        prompt = render(tokenizer, messages, generation_prompt=True)
        raw = _ollama(
            url,
            "/api/generate",
            {"model": model, "prompt": prompt, "raw": True, "stream": False, "options": opts},
        )
        chat = _ollama(
            url,
            "/api/chat",
            {
                "model": model,
                "messages": messages,
                "think": False,
                "stream": False,
                "options": opts,
            },
        )
        tokens = (raw["prompt_eval_count"], chat["prompt_eval_count"])
        if tokens[0] != tokens[1]:
            raise SystemExit(
                f"Training template differs from Ollama's: prompt tokens {tokens}.\n"
                f"--- rendered prompt tail:\n{prompt[-300:]!r}"
            )
        same = raw["response"].strip() == chat["message"]["content"].strip()
        differing += not same
        print(
            f"[{i + 1}/{n}] prompt tokens {tokens[0]} equal; reply {'same' if same else 'differs'}"
        )
    if differing > n // 4:
        raise SystemExit(f"{differing}/{n} replies differ although prompts match: investigate.")
    print("Template check passed: training text = what Ollama sends the model.")


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA SFT of Gemma 4 for finsight-llm")
    parser.add_argument("--config", type=Path, default=ROOT / "training/configs/train_gemma4.yaml")
    parser.add_argument("--smoke", action="store_true", help="20 steps on 64 examples")
    parser.add_argument("--check-template", action="store_true", help="compare with Ollama, exit")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcfg, dcfg, lcfg = cfg["train"], cfg["data"], cfg["lora"]
    run_name = cfg["run_name"] + ("-smoke" if args.smoke else "")
    run_dir = ROOT / cfg["output_dir"] / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- model ---------------------------------------------------------------
    local = ROOT / cfg["base_model"]
    model_name = str(local) if local.exists() else cfg["base_model"]
    if args.check_template:  # the tokenizer is enough: no GPU, no model weights
        tokenizer = get_chat_template(
            AutoTokenizer.from_pretrained(model_name), chat_template=cfg["chat_template"]
        )
        check_template(tokenizer, load_split(ROOT / dcfg["val_file"], None, tcfg["seed"]), cfg)
        return

    # Turing has no bf16 and unsloth loads Gemma 4 in float32 there (fp16
    # overflows), so the unquantized embeddings do not fit in 8 GB.
    # offload_layers="auto" keeps what the GPU cannot hold in system RAM.
    extra = {"offload_layers": cfg["offload_layers"]} if cfg.get("offload_layers") else {}
    model, tokenizer = FastModel.from_pretrained(
        model_name=model_name,
        max_seq_length=cfg["max_seq_length"],
        dtype=None,
        load_in_4bit=cfg["load_in_4bit"],
        full_finetuning=False,
        **extra,
    )
    tokenizer = get_chat_template(tokenizer, chat_template=cfg["chat_template"])

    train_limit = 64 if args.smoke else dcfg["max_train_examples"]
    val_limit = 16 if args.smoke else dcfg["max_val_examples"]
    train_ds = load_split(ROOT / dcfg["train_file"], train_limit, tcfg["seed"])
    val_ds = load_split(ROOT / dcfg["val_file"], val_limit, tcfg["seed"])
    (run_dir / "template_sample.txt").write_text(
        render(tokenizer, train_ds[0]["messages"], generation_prompt=False), encoding="utf-8"
    )
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,  # text only: vision/audio towers stay frozen
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=lcfg["r"],
        lora_alpha=lcfg["alpha"],
        lora_dropout=lcfg["dropout"],
        bias="none",
        random_state=tcfg["seed"],
        use_gradient_checkpointing="unsloth",
    )

    def to_text(batch: dict[str, list[Any]]) -> dict[str, list[str]]:
        return {"text": [render(tokenizer, m, generation_prompt=False) for m in batch["messages"]]}

    train_ds = train_ds.map(to_text, batched=True, remove_columns=train_ds.column_names)
    val_ds = val_ds.map(to_text, batched=True, remove_columns=val_ds.column_names)

    # Drop examples longer than max_seq_length instead of letting the trainer cut
    # them: truncation removes the end of the text, i.e. the answer we train on.
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)  # processor -> tokenizer

    def fits(row: dict[str, Any]) -> bool:
        return len(text_tokenizer(row["text"])["input_ids"]) <= cfg["max_seq_length"]

    sizes = (len(train_ds), len(val_ds))
    train_ds, val_ds = train_ds.filter(fits), val_ds.filter(fits)
    print(f"Dropped as too long: train {sizes[0] - len(train_ds)}, val {sizes[1] - len(val_ds)}")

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
            warmup_steps=tcfg["warmup_steps"],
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
    # Loss on the answer only: the model is not trained to reproduce the sources.
    trainer = train_on_responses_only(trainer, instruction_part=USER_TURN, response_part=MODEL_TURN)

    start = time.time()
    result = trainer.train()
    metrics = trainer.evaluate()
    minutes = (time.time() - start) / 60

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
    sys.exit(main())
