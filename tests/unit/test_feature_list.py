"""docs/testing.md names the tests of every feature. A feature without tests, or a test that was
removed, fails here."""

from __future__ import annotations

import re
from pathlib import Path

import anyio
import pytest
from fastapi.routing import APIRoute
from mcp import Client

from finsight import mcp_server
from finsight.api import create_app
from finsight.checks.guardrails import Reason
from finsight.config import Settings
from finsight.paths import PROJECT_ROOT
from tests.helpers import load_script

user_tests = load_script("user_tests")
TESTS = PROJECT_ROOT / "tests"
SOURCE = PROJECT_ROOT / "src" / "finsight"
STATIC = SOURCE / "static"


def _tables() -> list[list[list[str]]]:
    """The rows of each table of the page, without the heading."""
    text = (PROJECT_ROOT / "docs" / "testing.md").read_text("utf-8")
    blocks = re.findall(r"(?:^\|.*\n)+", text, re.MULTILINE)
    rows = [block.splitlines()[2:] for block in blocks]
    return [[[cell.strip() for cell in r.strip("|").split("|")] for r in table] for table in rows]


COMMANDS, FEATURES, TOOLS, ISSUES = _tables()
IN_CODE = re.compile(r"`([^`]+)`")
CODE = [row[2] for row in FEATURES] + [row[1] for row in TOOLS]
LISTED = {name for cell in CODE for name in IN_CODE.findall(cell)}
MARKED = {word for cell in CODE for word in cell.split() if ":" in word}
NAMES = {
    name
    for path in TESTS.rglob("test_*.py")
    for name in re.findall(r"^def (test_\w+)", path.read_text("utf-8"), re.MULTILINE)
}


def _missing(cell: str) -> list[str]:
    """The tests that a cell names and that do not exist."""
    named = IN_CODE.findall(cell)
    return [n for n in named if not ((TESTS / n).is_file() if n.endswith(".py") else n in NAMES)]


@pytest.mark.parametrize("row", FEATURES, ids=lambda row: row[0])
def test_every_feature_has_all_three_kinds_of_tests(row: list[str]) -> None:
    _, serves, _, edge, whole, visitor = row
    assert re.fullmatch(r"R[1-6](, R[1-6])*", serves)
    assert IN_CODE.search(edge) and _missing(edge) == []
    assert IN_CODE.search(whole) and _missing(whole) == []
    groups = {case.group for case in user_tests.CASES} | {"site"}
    named = {word.removeprefix("user:") for word in visitor.split()}
    assert named and named <= groups


@pytest.mark.parametrize("row", [*TOOLS, *ISSUES], ids=lambda row: row[0])
def test_every_tool_and_closed_issue_has_a_test(row: list[str]) -> None:
    assert _missing(row[2]) == []
    assert IN_CODE.search(row[2]) or row[2].startswith("none: ")


def test_every_module_belongs_to_a_feature() -> None:
    modules = {
        path.relative_to(SOURCE).as_posix()
        for path in SOURCE.rglob("*.py")
        if path.name != "__init__.py"
    }
    assert modules - LISTED == set()
    gone = {n for n in LISTED if n.endswith(".py") and n not in modules}
    assert {n for n in gone if not (PROJECT_ROOT / n).is_file()} == set()


def test_every_address_of_the_site_belongs_to_a_feature() -> None:
    app = create_app(Settings(backend="fake", library_dir=Path("none")))
    served = {
        f"{method} {route.path}"
        for route in app.routes
        if isinstance(route, APIRoute)
        for method in route.methods or ()
    } | {"/mcp"}
    named = {n for n in LISTED if re.match(r"(GET |POST |DELETE )?/", n)}
    assert named == served


def test_every_mcp_tool_belongs_to_a_feature() -> None:
    async def tools() -> set[str]:
        async with Client(mcp_server.server) as client:
            return {f"tool:{t.name}" for t in (await client.list_tools()).tools}

    assert anyio.run(tools) == {m for m in MARKED if m.startswith("tool:")}


def test_every_control_of_the_chat_page_belongs_to_a_feature() -> None:
    page = (STATIC / "index.html").read_text("utf-8")
    control = re.compile(r'<(?:button|input|textarea|select|form)\b[^>]*?\bid="([^"]+)"')
    controls = set(control.findall(page))
    listed = {m.removeprefix("control:") for m in MARKED if m.startswith("control:")}
    assert controls <= listed
    assert listed == set(user_tests.CONTROLS)
    assert [name for name in listed if f'id="{name}"' not in page] == []


def test_every_reason_is_reached_and_explained() -> None:
    whole_app = (TESTS / "integration" / "test_app.py").read_text("utf-8")
    assert [r.value for r in Reason if f'"{r.value}"' not in whole_app] == []
    for name in ("index", "status"):
        text = (STATIC / f"{name}.html").read_text("utf-8")
        table = re.search(r"const REASONS = \{(.*?)\n\s*\};", text, re.DOTALL)
        assert table is not None
        explained = set(re.findall(r"(\w+): \"", table[1]))
        assert {r.value for r in Reason} - explained == set(), name


def test_every_group_of_user_tests_belongs_to_a_feature() -> None:
    named = {word for row in FEATURES for word in row[5].split()}
    assert {f"user:{case.group}" for case in user_tests.CASES} - named == set()
