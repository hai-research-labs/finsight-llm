import finsight
from finsight.paths import FINANCEBENCH_RAW, PROJECT_ROOT, QA10K_RAW


def test_version_is_set() -> None:
    assert finsight.__version__


def test_paths_point_inside_repo() -> None:
    assert (PROJECT_ROOT / "pyproject.toml").exists()
    assert QA10K_RAW.is_relative_to(PROJECT_ROOT / "data")
    assert FINANCEBENCH_RAW.is_relative_to(PROJECT_ROOT / "data")
