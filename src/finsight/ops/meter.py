"""Metering: one row per accepted request, whatever happened to it.

Rows are per request, not per model run: identical questions asked at the same
time share one run, and each of them is still a request by its own user. Only
the request that started the run carries its cost.

The row is written when the request arrives, as "running", and completed when it
ends. So a request that a restart cuts off is still counted, as "interrupted".

The cost is taken at the model itself (`MeteredLLM`), not from the finished
answer, so it is kept whatever fails afterwards.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TypedDict

from finsight.llm import LLM, DecodingParams, Generation
from finsight.ops.identity import Tenant
from finsight.ops.storage import Action, Channel, Outcome, RequestRow, Source, Store
from finsight.prompts import Message
from finsight.schemas import AskResponse

log = logging.getLogger("finsight")

_DAY_S = 86_400
_DELETED = Tenant("deleted", "deleted")  # as in Store.delete_tenant
_MAX_UNSAVED = 10_000  # rows kept in memory while the database cannot be written


class ModelCost(TypedDict, total=False):
    small_model: str | None
    small_model_ms: int
    small_prompt_tokens: int
    small_output_tokens: int


class ModelUse:
    """What one request has used of the model. The thread that runs the model writes it,
    and the event loop reads it, also while the model is still working."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model: str | None = None
        self._seconds = 0.0
        self._since: float | None = None  # set while the model works
        self._tokens_in = self._tokens_out = 0

    def begin(self, model: str) -> None:
        with self._lock:
            self._model, self._since = model, time.perf_counter()

    def end(self, generation: Generation | None) -> None:
        """`generation` None: the model failed, so only its time is known."""
        with self._lock:
            if self._since is not None:
                self._seconds += time.perf_counter() - self._since
                self._since = None
            if generation is not None:
                self._tokens_in += generation.prompt_tokens or 0
                self._tokens_out += generation.completion_tokens or 0

    def cost(self) -> ModelCost:
        with self._lock:
            running = time.perf_counter() - self._since if self._since is not None else 0.0
            return {
                "small_model": self._model,
                "small_model_ms": int((self._seconds + running) * 1000),
                "small_prompt_tokens": self._tokens_in,
                "small_output_tokens": self._tokens_out,
            }


# The request being served. Copied into the run it starts and into the run's thread.
_current: ContextVar[ModelUse | None] = ContextVar("model_use", default=None)


class MeteredLLM:
    """A model that charges its time and tokens to the request that called it."""

    def __init__(self, llm: LLM) -> None:
        self._llm = llm
        self.name = llm.name

    def generate(self, messages: Sequence[Message], params: DecodingParams) -> Generation:
        use = _current.get() or ModelUse()
        generation: Generation | None = None
        use.begin(self.name)
        try:
            generation = self._llm.generate(messages, params)
        finally:
            use.end(generation)
        if generation.prompt_tokens is None or generation.completion_tokens is None:
            log.warning("%s gave no token counts: metered as 0", self.name)
        return generation


@dataclass
class Meter:
    store: Store
    release: str
    keep_days: int
    _cleaned: float = field(default=0.0, init=False)
    _unsaved: dict[Entry, RequestRow] = field(default_factory=dict, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def __post_init__(self) -> None:
        self.store.close_interrupted()  # rows of the process before this one
        self._clean()
        # From here on a row can wait instead of the visitors (see `save`).
        self.store.wait_at_most(100)

    def start(self, tenant: Tenant, channel: Channel, action: Action = "question") -> Entry:
        if time.time() - self._cleaned > _DAY_S:
            self._clean()
        entry = Entry(self, tenant, channel, action)
        _current.set(entry.use)
        return entry

    def save(self, entry: Entry, row: RequestRow) -> None:
        """Write the row of `entry`. A row that cannot be written now is kept and written
        with the next one: a full or locked database must not turn a good answer into an
        error, nor lose what the answer cost. The app also calls save_waiting() every minute."""
        with self._lock:
            if len(self._unsaved) >= _MAX_UNSAVED and entry not in self._unsaved:
                log.error("too many meter rows wait for the database: one is lost")
                return
            self._unsaved[entry] = row  # replaces an earlier state of the same request
        self.save_waiting()

    def save_waiting(self) -> None:
        with self._lock:
            try:
                for entry, row in list(self._unsaved.items()):
                    if entry.row_id is None:
                        if entry.tenant == _DELETED:
                            row = replace(row, run_id=None)
                        entry.row_id = self.store.add_request(entry.tenant, row, entry.at)
                    else:
                        self.store.update_request(entry.row_id, row)
                    del self._unsaved[entry]
            except sqlite3.Error:
                log.exception("%d meter row(s) wait for the database", len(self._unsaved))

    def forget(self, tenant: Tenant) -> int:
        """Remove the ids of `tenant` from every row, also from rows not written yet.
        Returns the number of rows."""
        with self._lock:
            found = self.store.delete_tenant(tenant)
            for entry in self._unsaved:
                if entry.tenant == tenant:
                    found += entry.row_id is None  # else counted in the database
                    entry.tenant = _DELETED
            return found

    def _clean(self) -> None:
        self._cleaned = time.time()
        try:
            self.store.delete_older_than(self.keep_days)
        except sqlite3.Error:
            log.exception("could not delete old meter rows")


@dataclass(eq=False)  # each request is itself, also when two look the same
class Entry:
    """One request being served. Close it with answered() or ended()."""

    meter: Meter
    tenant: Tenant
    channel: Channel
    action: Action
    use: ModelUse = field(default_factory=ModelUse, init=False)
    at: float = field(default_factory=time.time, init=False)
    row_id: int | None = field(default=None, init=False)
    _started: float = field(default_factory=time.perf_counter, init=False)

    def __post_init__(self) -> None:
        self._write("running", "none")

    def answered(self, result: AskResponse, shared: bool = False) -> None:
        source: Source = "shared" if shared else "stored" if result.cached else "new"
        outcome: Outcome = "declined" if result.refused else "answered"
        self._write(outcome, source, reason=result.reason, run_id=result.request_id)

    def ended(self, outcome: Outcome, source: Source = "none") -> None:
        """A request with no AskResponse: refused at the door, failed, a search or an
        added company. Call it again when a run that was given up on has really stopped:
        by then it has cost more."""
        self._write(outcome, source)

    def _write(
        self,
        outcome: Outcome,
        source: Source,
        *,
        reason: str | None = None,
        run_id: str | None = None,
    ) -> None:
        row = RequestRow(
            channel=self.channel,
            action=self.action,
            outcome=outcome,
            source=source,
            total_ms=int((time.perf_counter() - self._started) * 1000),
            release=self.meter.release,
            reason=reason,
            run_id=run_id,
            **self.use.cost(),
        )
        self.meter.save(self, row)
