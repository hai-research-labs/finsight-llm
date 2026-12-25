"""One tenant's rows are never visible to, or deleted by, another."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from finsight.ops import storage
from finsight.ops.identity import Tenant
from finsight.ops.storage import RequestRow, Store

A, B = Tenant("a", "a"), Tenant("b", "b")
ROW = RequestRow(
    channel="web", action="question", outcome="answered", source="new", total_ms=21_000,
    release="dev", small_model="m", small_model_ms=20_000,
)  # fmt: skip


def test_tenants_are_separate() -> None:
    store = Store()
    store.add_request(A, ROW)
    store.add_request(A, ROW)
    store.add_request(B, ROW)
    assert store.usage(A)["requests"] == 2
    assert store.usage(B) == {
        "requests": 1, "answered": 1, "declined": 0, "small_model_ms": 20_000,
    }  # fmt: skip
    assert store.delete_tenant(A) == 2
    assert store.usage(A)["requests"] == 0
    assert store.usage(B)["requests"] == 1
    # The cost stays in the operator's totals, linked to nobody.
    [line] = store.cost_report()
    assert (line["requests"], line["small_model_s"]) == (3, 60.0)


def test_rows_survive_a_restart_and_old_ones_are_deleted(tmp_path: Path) -> None:
    path = tmp_path / "state" / "finsight.db"
    store = Store(path)
    store.add_request(A, ROW)
    store.add_request(A, ROW, at=0.0)
    store.close()
    store = Store(path)
    assert store.usage(A)["requests"] == 2
    assert store.delete_older_than(400) == 1
    assert store.usage(A)["requests"] == 1


def test_cost_report_has_no_ids() -> None:
    store = Store()
    store.add_request(A, ROW)
    store.add_request(B, ROW)
    [line] = store.cost_report()
    assert (line["requests"], line["tenants"], line["small_model_s"]) == (2, 2, 40.0)
    assert not {"tenant_id", "user_id"} & set(line)


def test_migration_copies_the_file_first_and_old_release_still_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "finsight.db"
    old = Store(path)
    old.add_request(A, ROW)
    old.close()

    with monkeypatch.context() as m:
        added = "ALTER TABLE requests ADD COLUMN note TEXT"
        m.setattr(storage, "MIGRATIONS", (*storage.MIGRATIONS, added))
        new = Store(path)
        assert new.usage(A)["requests"] == 1
        new.close()
    backup = sqlite3.connect(tmp_path / "finsight.db.v1.bak")
    assert backup.execute("SELECT COUNT(*) FROM requests").fetchone() == (1,)
    backup.close()

    rolled_back = Store(path)  # knows version 1 only
    rolled_back.add_request(A, ROW)
    assert rolled_back.usage(A)["requests"] == 2


def test_failed_migration_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "finsight.db"
    Store(path).close()
    broken = "CREATE TABLE extra (id INTEGER); CREATE TABLE requests (id INTEGER)"
    with monkeypatch.context() as m:
        m.setattr(storage, "MIGRATIONS", (*storage.MIGRATIONS, broken))
        with pytest.raises(sqlite3.OperationalError):
            Store(path)
    db = sqlite3.connect(path)
    assert db.execute("PRAGMA user_version").fetchone() == (1,)
    assert db.execute("SELECT name FROM sqlite_master WHERE name = 'extra'").fetchone() is None
