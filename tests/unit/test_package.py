import tomllib

import finsight
from finsight.paths import FINANCEBENCH_RAW, PROJECT_ROOT, QA10K_RAW


def test_version_comes_from_pyproject() -> None:
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert finsight.__version__ == project["project"]["version"]


def test_paths_point_inside_repo() -> None:
    assert (PROJECT_ROOT / "pyproject.toml").exists()
    assert QA10K_RAW.is_relative_to(PROJECT_ROOT / "data")
    assert FINANCEBENCH_RAW.is_relative_to(PROJECT_ROOT / "data")
