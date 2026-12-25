import asyncio

from finsight.ops.limits import GenerationGate, RateLimiter


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_rate_limiter_window() -> None:
    clock = Clock()
    rl = RateLimiter(limit=2, window_s=60, clock=clock)
    assert rl.allow("a") and rl.allow("a")
    assert not rl.allow("a")
    assert rl.allow("b")  # per client
    assert rl.retry_after("a") == 61
    clock.t = 60.0
    assert rl.allow("a")


def test_retry_after_unknown_client() -> None:
    assert RateLimiter(1).retry_after("nobody") == 0


def test_gate_capacity() -> None:
    gate = GenerationGate(max_concurrent=1, max_queued=1)
    assert gate.try_enter() and gate.try_enter()
    assert not gate.try_enter()
    gate.leave()
    assert gate.try_enter()


def test_gate_reports_place_in_line_and_serves_first_come_first() -> None:
    async def scenario() -> tuple[list[tuple[int, int]], list[str]]:
        gate = GenerationGate(max_concurrent=1, max_queued=4, typical_s=10.0)
        seen: list[tuple[int, int]] = []
        order: list[str] = []
        await gate.acquire()  # first question is being answered

        async def second() -> None:
            await gate.acquire(lambda ahead, eta: seen.append((ahead, eta)), poll_s=0.01)
            order.append("second")
            gate.release()

        task = asyncio.ensure_future(second())
        await asyncio.sleep(0.05)
        gate.release(30.0)  # first answer took 30 s
        await task
        return seen, order

    seen, order = asyncio.run(scenario())
    assert seen == [(1, 10)]
    assert order == ["second"]


def test_gate_estimate_follows_answer_times() -> None:
    async def scenario() -> float:
        gate = GenerationGate(max_concurrent=1, max_queued=1, typical_s=20.0)
        await gate.acquire()
        gate.release(30.0)
        await gate.acquire()
        gate.release(None)  # a stored answer does not change the estimate
        return gate.typical_s

    assert asyncio.run(scenario()) == 23.0
