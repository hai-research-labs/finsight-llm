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
    """Concurrency cap with a bounded waiting line."""

    def __init__(self, max_concurrent: int, max_queued: int) -> None:
        self._sem = asyncio.Semaphore(max_concurrent)
        self._capacity = max_concurrent + max_queued
        self._inside = 0

    def try_enter(self) -> bool:
        if self._inside >= self._capacity:
            return False
        self._inside += 1
        return True

    def leave(self) -> None:
        self._inside -= 1

    @property
    def semaphore(self) -> asyncio.Semaphore:
        return self._sem
