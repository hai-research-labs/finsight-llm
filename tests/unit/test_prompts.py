from finsight.prompts import (
    REFUSAL,
    SYSTEM_PROMPT,
    build_messages,
    build_user_prompt,
    cite,
    format_sources,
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
