"""Metering: one row per request received, whatever happened to it.

Rows are per request, not per model run: identical questions asked at the same
time share one run, and each of them is still a request by its own user. Only
the request that started the run carries its cost.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import dataclass, field

from finsight.ops.identity import Tenant
from finsight.ops.storage import Action, Channel, Outcome, RequestRow, Source, Store
from finsight.schemas import AskResponse

log = logging.getLogger("finsight")


def _count(value: object) -> int:
    return value if isinstance(value, int) else 0


@dataclass
class Meter:
    store: Store
    release: str

    def start(self, tenant: Tenant, channel: Channel, action: Action = "question") -> Entry:
        return Entry(self, tenant, channel, action)


@dataclass
class Entry:
    """One request being served. Close it exactly once: answered() or ended()."""

    meter: Meter
    tenant: Tenant
    channel: Channel
    action: Action
    _started: float = field(default_factory=time.perf_counter)

    def answered(self, result: AskResponse, shared: bool = False) -> None:
        source: Source = "shared" if shared else "stored" if result.cached else "new"
        ms = prompt = output = 0
        model: str | None = None
        if source == "new" and result.trace is not None:
            for step in result.trace.steps:
                if step.name == "model":
                    ms += step.ms
                    prompt += _count(step.attributes.get("llm.token_count.prompt"))
                    output += _count(step.attributes.get("llm.token_count.completion"))
                    model = result.model
        self._write(
            "declined" if result.refused else "answered",
            source,
            reason=result.reason,
            run_id=result.request_id,
            small_model=model,
            small_model_ms=ms,
            small_prompt_tokens=prompt,
            small_output_tokens=output,
        )

    def ended(self, outcome: Outcome, source: Source = "none", model_ms: int = 0) -> None:
        """A request with no AskResponse: refused at the door, failed, a search or an
        added company. `model_ms`: how long a failed run held the model."""
        self._write(outcome, source, small_model_ms=model_ms)

    def _write(
        self,
        outcome: Outcome,
        source: Source,
        *,
        reason: str | None = None,
        run_id: str | None = None,
        small_model: str | None = None,
        small_model_ms: int = 0,
        small_prompt_tokens: int = 0,
        small_output_tokens: int = 0,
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
            small_model=small_model,
            small_model_ms=small_model_ms,
            small_prompt_tokens=small_prompt_tokens,
            small_output_tokens=small_output_tokens,
        )
        try:
            self.meter.store.add_request(self.tenant, row)
        except sqlite3.Error:
            # A full disk must not turn a good answer into an error.
            log.exception("could not write a meter row")
