from importlib.resources import files

import pytest
from fastapi.testclient import TestClient

from finsight import __version__
from finsight.api import create_app
from finsight.brand import logo, product_id, render
from finsight.config import Settings
from finsight.llm import FakeLLM
from finsight.service import NoRetriever

PATHS = ("/", "/architecture", "/development", "/integrations", "/performance")


def test_one_setting_renames_every_page() -> None:
    settings = Settings(
        backend="fake",
        product_name="Other Name",
        site_url="https://other.example",
        repo_url="https://github.com/someone/other",
        experiments_url="https://data.example/experiments",
    )
    app = create_app(settings, llm=FakeLLM(), retriever=NoRetriever())
    with TestClient(app) as client:
        for path in PATHS:
            text = client.get(path).text
            assert "Other Name" in text, path
            assert "finwren" not in text.lower(), path
            assert "{{" not in text, path
        setup = client.get("/integrations").text
        assert "--transport http other-name https://other.example/mcp" in setup
        assert client.get("/openapi.json").json()["info"]["title"] == "Other Name"


def test_no_page_writes_the_name_or_address_itself() -> None:
    for page in files("finsight").joinpath("static").iterdir():
        text = page.read_text(encoding="utf-8")
        assert "finwren" not in text.lower(), page.name
        assert "yogasuhas.com" not in text, page.name


@pytest.mark.parametrize(
    ("name", "shown"),
    [
        ("finWren", "fin<span>Wren</span>"),
        ("FinWren", "Fin<span>Wren</span>"),
        ("Finwren", "Finwren"),
        ("A&B", "A&amp;<span>B</span>"),
    ],
)
def test_logo(name: str, shown: str) -> None:
    assert logo(name) == shown


def test_identifier_and_escaping() -> None:
    settings = Settings(product_name="finWren <2>")
    assert product_id(settings) == "finwren-2"
    assert render("<b>{{product}}</b>", settings) == "<b>finWren &lt;2&gt;</b>"


def test_only_staging_shows_a_label_with_its_version() -> None:
    assert render("{{logo}}", Settings(site_label="")) == "fin<span>Wren</span>"
    staging = render("{{logo}}", Settings(site_label="Staging"))
    assert staging.endswith(f'<span class="label">Staging {__version__}</span>')
