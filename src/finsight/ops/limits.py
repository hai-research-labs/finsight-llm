"""Abuse protection for a public, login-free demo.

- RateLimiter: per-client sliding window (e.g. 10 questions/minute per IP).
- GenerationGate: at most N answers generating at once, plus a short queue.
  Generation is CPU-heavy; without this, a burst of requests would make every
  request slow and could exhaust memory.

In-memory on purpose: the demo runs as a single instance.
"""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict, deque
from collections.abc import Callable


class RateLimiter:
    def __init__(
        self,
        limit: int,
        window_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit = limit
        self.window_s = window_s
        self._clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, client: str) -> bool:
        now = self._clock()
        hits = self._hits[client]
        while hits and now - hits[0] >= self.window_s:
            hits.popleft()
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        return True

    def retry_after(self, client: str) -> int:
        hits = self._hits.get(client)
        if not hits:
            return 0
        return max(1, int(self.window_s - (self._clock() - hits[0])) + 1)


class GenerationGate:
    """Concurrency cap with a bounded waiting line.

    try_enter()/leave() admit a request into the line (or refuse it when the
    line is full); acquire()/release() wrap the generation itself and report
    the request's place in the line while it waits."""

    def __init__(self, max_concurrent: int, max_queued: int, typical_s: float = 20.0) -> None:
        self._sem = asyncio.Semaphore(max_concurrent)
        self._capacity = max_concurrent + max_queued
        self._inside = 0
        self._waiting: list[object] = []
        self._running = 0
        self.typical_s = typical_s  # moving average of recent answer times

    def try_enter(self) -> bool:
        if self._inside >= self._capacity:
            return False
        self._inside += 1
        return True

    def leave(self) -> None:
        self._inside -= 1

    async def acquire(
        self, on_wait: Callable[[int, int], None] | None = None, poll_s: float = 1.0
    ) -> None:
        """Wait, first come first served, for a generation slot. While waiting,
        on_wait(ahead, eta_s) is called whenever the number of questions ahead
        changes (the ones being answered plus the ones waiting in front)."""
        ticket = object()
        self._waiting.append(ticket)
        last = -1
        try:
            while True:
                ahead = self._running + self._waiting.index(ticket)
                if on_wait is not None and ahead and ahead != last:
                    on_wait(ahead, round(ahead * self.typical_s))
                last = ahead
                try:
                    await asyncio.wait_for(self._sem.acquire(), timeout=poll_s)
                    break
                except TimeoutError:
                    continue
        finally:
            self._waiting.remove(ticket)
        self._running += 1

    def release(self, seconds: float | None = None) -> None:
        """Free the slot; `seconds` (a model answer's duration) updates the estimate."""
        self._running -= 1
        if seconds is not None:
            self.typical_s = 0.7 * self.typical_s + 0.3 * seconds
        self._sem.release()

    @property
    def semaphore(self) -> asyncio.Semaphore:
        return self._sem
