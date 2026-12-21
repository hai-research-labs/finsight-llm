"""Test-wide fixtures."""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _isolate_finsight_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must not depend on the developer's shell: a FINSIGHT_* variable left
    over from an eval run (e.g. FINSIGHT_MODEL_VARIANT=finetuned) once made the
    pre-push hook fail. Each test starts with none of them set."""
    for name in list(os.environ):
        if name.startswith("FINSIGHT_"):
            monkeypatch.delenv(name)
