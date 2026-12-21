from finsight.prompts import (
    REFUSAL,
    SHOW_WORK_PROMPT,
    SYSTEM_PROMPT,
    build_messages,
    build_user_prompt,
    cite,
    format_sources,
    render_chat,
)


def test_sources_are_numbered_from_one() -> None:
    text = format_sources(["alpha ", " beta"])
    assert text == "[Source 1]\nalpha\n\n[Source 2]\nbeta"


def test_user_prompt_contains_sources_then_question() -> None:
    prompt = build_user_prompt(" What? ", ["p1"])
    assert prompt.startswith("SOURCES:\n[Source 1]\np1")
    assert prompt.endswith("QUESTION: What?")


def test_user_prompt_without_sources_says_so() -> None:
    assert "(no sources provided)" in build_user_prompt("Q", [])


def test_build_messages_roles() -> None:
    msgs = build_messages("Q", ["p"])
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT


def test_system_prompt_states_exact_refusal() -> None:
    assert REFUSAL in SYSTEM_PROMPT


def test_cite() -> None:
    assert cite(" Revenue was $5B. ", 2) == "Revenue was $5B. [Source 2]"


def test_render_chat_matches_the_training_template() -> None:
    # Byte-for-byte what unsloth's "llama-3.1" template renders (minus BOS);
    # training/train_sft.py checks the same thing against the real tokenizer.
    msgs = build_messages("Q", ["p"])
    text = render_chat(msgs)
    assert text == (
        "<|start_header_id|>system<|end_header_id|>\n\n"
        "Cutting Knowledge Date: December 2023\nToday Date: 26 July 2024\n\n"
        f"{SYSTEM_PROMPT}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{msgs[1]['content']}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    answer = {"role": "assistant", "content": "A [Source 1]"}
    full = render_chat([*msgs, answer], add_generation_prompt=False)  # type: ignore[list-item]
    assert full.endswith("<|start_header_id|>assistant<|end_header_id|>\n\nA [Source 1]<|eot_id|>")


def test_show_work_format_uses_its_own_system_prompt() -> None:
    msgs = build_messages("Q", ["p"], answer_format="show_work")
    assert msgs[0]["content"] == SHOW_WORK_PROMPT
    assert "Formula:" in SHOW_WORK_PROMPT and REFUSAL in SHOW_WORK_PROMPT
