"""Check that Ollama's raw prompt path builds the same tokens as its chat template.

The app now sends `finsight.prompts.render_chat` as a raw prompt (one template
for training, eval and serving). This checks the one thing a unit test cannot:
that Ollama still adds <|begin_of_text|> in raw mode. It sends the base model
the same question twice, through Ollama's own chat template and as our raw
string with the "Today Date" line removed (Ollama's template has no such line),
and compares prompt token counts and greedy answers. Both must be equal.

    uv run python scripts/check_template.py            # needs `ollama serve`
"""

from __future__ import annotations

import argparse
from typing import Any

import httpx

from finsight.prompts import build_messages, render_chat

OPTIONS = {"temperature": 0.0, "num_predict": 40, "seed": 7}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    args = parser.parse_args()

    msgs = build_messages(
        "What was total revenue in FY2024?",
        ["Total net sales were $391,035 million in fiscal 2024."],
    )
    client = httpx.Client(base_url=args.ollama_url, timeout=300.0)
    # keep_alive=0 unloads the model after each call, so no cached prefix
    # makes prompt_eval_count smaller on the second request.
    chat: dict[str, Any] = client.post(
        "/api/chat",
        json={"model": args.model, "messages": msgs, "stream": False, "options": OPTIONS,
              "keep_alive": 0},
    ).json()  # fmt: skip
    ollama_style = render_chat(msgs).replace("Today Date: 26 July 2024\n", "")
    raw: dict[str, Any] = client.post(
        "/api/generate",
        json={"model": args.model, "prompt": ollama_style, "raw": True, "stream": False,
              "options": OPTIONS, "keep_alive": 0},
    ).json()  # fmt: skip

    same_tokens = chat["prompt_eval_count"] == raw["prompt_eval_count"]
    same_answer = chat["message"]["content"].strip() == raw["response"].strip()
    print(f"prompt tokens  chat={chat['prompt_eval_count']}  raw={raw['prompt_eval_count']}")
    print(f"answer chat: {chat['message']['content'].strip()!r}")
    print(f"answer raw:  {raw['response'].strip()!r}")
    print("OK: raw prompt == Ollama template" if same_tokens and same_answer else "MISMATCH")


if __name__ == "__main__":
    main()
