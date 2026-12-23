"""Live service metrics: what happened to the questions this server received.

Counts (answered, declined by reason, failed, turned away) cover everything
since the server started. Latencies cover the most recent `window` answers,
so a slow hour shows up instead of being averaged away. Nothing about a
question's text is kept, only its outcome and timings, so the summary can be
shown publicly on the status page (GET /stats).

Per-request detail lives in the traces (finsight.tracing); this module is the
aggregate view of the same steps.
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from finsight.guardrails import Reason
from finsight.schemas import AskResponse

# Declines decided before the model runs, and answers blocked after it.
_OUTPUT_CHECKS = {
    Reason.UNGROUNDED_NUMBERS.value,
    Reason.MISSING_CITATION.value,
    Reason.UNGROUNDED_INPUTS.value,
    Reason.BAD_CALCULATION.value,
}
FAILURES = ("failed", "busy", "rate_limited")


@dataclass
class _Sample:
    cached: bool
    total_ms: int
    steps: dict[str, int]
    prompt_tokens_per_s: float | None


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100); None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = min(len(ordered), max(1, math.ceil(q / 100 * len(ordered))))
    return ordered[rank - 1]


@dataclass
class Metrics:
    window: int = 1000
    started: float = field(default_factory=time.time)
    _counts: Counter[str] = field(default_factory=Counter, init=False)
    _reasons: Counter[str] = field(default_factory=Counter, init=False)
    _samples: deque[_Sample] = field(init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        self._samples = deque(maxlen=self.window)

    def record(self, result: AskResponse) -> None:
        steps: dict[str, int] = {}
        tokens_per_s: float | None = None
        if result.trace is not None:
            for s in result.trace.steps:
                steps[s.name] = s.ms
                prompt = s.attributes.get("llm.token_count.prompt")
                if s.name == "model" and isinstance(prompt, int) and s.ms > 0:
                    tokens_per_s = prompt / (s.ms / 1000)
        sample = _Sample(result.cached, result.latency_ms, steps, tokens_per_s)
        with self._lock:
            self._counts["questions"] += 1
            self._counts["declined" if result.refused else "answered"] += 1
            if result.cached:
                self._counts["stored"] += 1
            if result.refused and result.reason:
                self._reasons[result.reason] += 1
                if result.reason in _OUTPUT_CHECKS:
                    self._counts["blocked_by_checks"] += 1
            if result.calculation is not None and not result.refused:
                self._counts["calculations"] += 1
                if not result.calculation.model_was_right:
                    self._counts["calculations_corrected"] += 1
            self._samples.append(sample)

    def record_failure(self, kind: str) -> None:
        """A question that got no answer: "failed" (model error or timeout),
        "busy" (queue full) or "rate_limited"."""
        if kind not in FAILURES:
            raise ValueError(kind)
        with self._lock:
            self._counts["questions"] += 1
            self._counts[kind] += 1

    def summary(self) -> dict[str, Any]:
        with self._lock:
            counts = dict(self._counts)
            reasons = dict(self._reasons.most_common())
            samples = list(self._samples)
        # Answers the model worked on; quick declines and stored answers are apart.
        new = [s for s in samples if not s.cached and "model" in s.steps]

        def stats(values: list[float]) -> dict[str, Any]:
            p50, p95 = percentile(values, 50), percentile(values, 95)
            return {
                "n": len(values),
                "p50": None if p50 is None else round(p50),
                "p95": None if p95 is None else round(p95),
            }

        def step(name: str) -> list[float]:
            return [s.steps[name] for s in new if name in s.steps]

        speeds = [s.prompt_tokens_per_s for s in new if s.prompt_tokens_per_s is not None]
        speed = percentile(speeds, 50)
        return {
            "since": datetime.fromtimestamp(self.started, UTC).isoformat(timespec="seconds"),
            "uptime_s": int(time.time() - self.started),
            "questions": counts.get("questions", 0),
            "answered": counts.get("answered", 0),
            "declined": counts.get("declined", 0),
            "failed": counts.get("failed", 0),
            "busy": counts.get("busy", 0),
            "rate_limited": counts.get("rate_limited", 0),
            "stored_answers": counts.get("stored", 0),
            "declined_by_reason": reasons,
            "blocked_by_checks": counts.get("blocked_by_checks", 0),
            "calculations": counts.get("calculations", 0),
            "calculations_corrected": counts.get("calculations_corrected", 0),
            "latency_window": self.window,
            "latency_ms": {
                "new_answer": stats([s.total_ms for s in new]),
                "stored_answer": stats([s.total_ms for s in samples if s.cached]),
                "search": stats(step("search")),
                "model": stats(step("model")),
            },
            "model_reading_tokens_per_s": None if speed is None else round(speed),
        }
