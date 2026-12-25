"""The one place that stores data belonging to visitors (SQLite).

Rules, so that adding accounts later changes no data layout:

- Every row carries `tenant_id` and `user_id`.
- Every method that reads or deletes a visitor's rows takes the `Tenant` and
  filters by it. No other module opens the database, so no query can forget
  the filter, and moving to another database later changes this module only.
- `MIGRATIONS` only grows, and a migration only adds (tables, columns,
  indexes). An older release can then still run on a newer database after a
  rollback. The file is copied before each migration.

The first table, `requests`, is the meter: one row for each accepted request,
with what it cost. It holds no question or answer text.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from finsight.ops.identity import Tenant

log = logging.getLogger(__name__)

MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE requests (
        id INTEGER PRIMARY KEY,
        at REAL NOT NULL,
        tenant_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        channel TEXT NOT NULL,
        action TEXT NOT NULL,
        outcome TEXT NOT NULL,
        reason TEXT,
        run_id TEXT,
        source TEXT NOT NULL,
        small_model TEXT,
        small_model_ms INTEGER NOT NULL,
        small_prompt_tokens INTEGER NOT NULL,
        small_output_tokens INTEGER NOT NULL,
        large_model TEXT,
        large_prompt_tokens INTEGER NOT NULL,
        large_output_tokens INTEGER NOT NULL,
        total_ms INTEGER NOT NULL,
        release TEXT NOT NULL
    );
    CREATE INDEX requests_by_tenant ON requests (tenant_id, at);
    CREATE INDEX requests_by_time ON requests (at);
    """,
)

Channel = Literal["web", "mcp", "check"]  # check: our own tests of a release
Action = Literal["question", "search", "add_company"]  # briefs and screens join these later
# running: not ended yet. interrupted: the server stopped while it was running, so
# what it had used by then is not known.
Outcome = Literal[
    "running",
    "answered",
    "declined",
    "failed",
    "busy",
    "rate_limited",
    "interrupted",
]
# new: this request ran the work. shared: it joined a run another request had
# started. stored: the answer came from the cache. none: no answer was made.
Source = Literal["new", "shared", "stored", "none"]


@dataclass(frozen=True)
class RequestRow:
    """One metered request. The cost fields are filled only on the request that
    caused the cost (source "new"), so a plain sum over rows is the true total."""

    channel: Channel
    action: Action
    outcome: Outcome
    source: Source
    total_ms: int
    release: str
    reason: str | None = None
    run_id: str | None = None  # links shared requests to the run that served them
    small_model: str | None = None
    small_model_ms: int = 0
    small_prompt_tokens: int = 0
    small_output_tokens: int = 0
    large_model: str | None = None  # the agent's model (Phase A5)
    large_prompt_tokens: int = 0
    large_output_tokens: int = 0


class Store:
    def __init__(self, path: Path | None = None) -> None:
        """`path` None: in memory, for tests and local runs without a state folder."""
        self._path = path
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        # One connection behind a lock: writes are short and one process serves the app.
        self._db = sqlite3.connect(
            str(path) if path else ":memory:", check_same_thread=False, isolation_level=None
        )
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA busy_timeout = 5000")
        self._migrate()

    def _migrate(self) -> None:
        version = int(self._db.execute("PRAGMA user_version").fetchone()[0])
        if version > len(MIGRATIONS):
            log.warning("database is newer (v%d) than this release; using it as is", version)
            return
        if 0 < version < len(MIGRATIONS) and self._path is not None:
            backup = self._path.with_name(f"{self._path.name}.v{version}.bak")
            backup.unlink(missing_ok=True)
            self._db.execute("VACUUM INTO ?", (str(backup),))
            log.info("database copied to %s before migration", backup)
        for number, script in enumerate(MIGRATIONS[version:], start=version + 1):
            # The schema change and its version number are committed together.
            self._db.executescript(f"BEGIN; {script}; PRAGMA user_version = {number}; COMMIT;")

    def wait_at_most(self, ms: int) -> None:
        """How long a call waits for another process that is using the database."""
        with self._lock:
            self._db.execute(f"PRAGMA busy_timeout = {int(ms)}")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def add_request(self, tenant: Tenant, row: RequestRow, at: float | None = None) -> int:
        """Write a request and return the id of its row."""
        values: dict[str, Any] = {
            "at": time.time() if at is None else at,
            "tenant_id": tenant.tenant_id,
            "user_id": tenant.user_id,
            **asdict(row),
        }
        columns = ", ".join(values)
        marks = ", ".join(f":{name}" for name in values)
        with self._lock:
            cursor = self._db.execute(f"INSERT INTO requests ({columns}) VALUES ({marks})", values)
        return int(cursor.lastrowid or 0)

    def update_request(self, row_id: int, row: RequestRow) -> None:
        """Complete a row. The ids are not touched, and a visitor who has deleted their
        data in the meantime stays deleted."""
        values = asdict(row)
        changes = ", ".join(f"{name} = :{name}" for name in values if name != "run_id")
        with self._lock:
            self._db.execute(
                f"UPDATE requests SET {changes},"
                " run_id = CASE tenant_id WHEN 'deleted' THEN NULL ELSE :run_id END"
                " WHERE id = :id",
                {**values, "id": row_id},
            )

    def close_interrupted(self) -> int:
        """Mark the requests that were running when the server last stopped."""
        with self._lock:
            cursor = self._db.execute(
                "UPDATE requests SET outcome = 'interrupted' WHERE outcome = 'running'"
            )
            return cursor.rowcount

    def usage(self, tenant: Tenant) -> dict[str, int]:
        """What one tenant has used."""
        with self._lock:
            row = self._db.execute(
                """
                SELECT COUNT(*) AS requests,
                       COALESCE(SUM(outcome = 'answered'), 0) AS answered,
                       COALESCE(SUM(outcome = 'declined'), 0) AS declined,
                       COALESCE(SUM(small_model_ms), 0) AS small_model_ms
                FROM requests WHERE tenant_id = ?
                """,
                (tenant.tenant_id,),
            ).fetchone()
        return dict(row)

    def delete_tenant(self, tenant: Tenant) -> int:
        """Remove one tenant from everything stored. Returns the number of rows.

        Meter rows hold no content, only cost, so they stay in the totals without
        the ids. Tables that hold a visitor's content must delete their rows here."""
        with self._lock:
            cursor = self._db.execute(
                "UPDATE requests SET tenant_id = 'deleted', user_id = 'deleted', run_id = NULL"
                " WHERE tenant_id = ?",
                (tenant.tenant_id,),
            )
            return cursor.rowcount

    def delete_older_than(self, days: int) -> int:
        with self._lock:
            cursor = self._db.execute(
                "DELETE FROM requests WHERE at < ?", (time.time() - days * 86_400,)
            )
            return cursor.rowcount

    def cost_report(self, days: int = 30) -> list[dict[str, Any]]:
        """Measured use per channel, action and source over all tenants, for the operator
        (finsight.ops.usage_report). Holds no tenant ids; not served by the API."""
        with self._lock:
            rows = self._db.execute(
                """
                SELECT channel, action, source,
                       COUNT(*) AS requests,
                       COUNT(DISTINCT tenant_id) AS tenants,
                       SUM(outcome = 'interrupted') AS interrupted,
                       SUM(small_model_ms) / 1000.0 AS small_model_s,
                       SUM(small_prompt_tokens) AS small_prompt_tokens,
                       SUM(small_output_tokens) AS small_output_tokens,
                       SUM(large_prompt_tokens) AS large_prompt_tokens,
                       SUM(large_output_tokens) AS large_output_tokens
                FROM requests WHERE at >= ?
                GROUP BY channel, action, source ORDER BY channel, action, source
                """,
                (time.time() - days * 86_400,),
            ).fetchall()
        return [dict(r) for r in rows]
