from finsight.limits import GenerationGate, RateLimiter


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
