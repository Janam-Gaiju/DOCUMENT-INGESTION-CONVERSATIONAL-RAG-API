from app.core.rate_limit import RateLimiter


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept = 0.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept += seconds
        self.now += seconds


def test_under_limit_does_not_wait() -> None:
    t = FakeTime()
    limiter = RateLimiter(100, 60, t.clock, t.sleep)
    limiter.acquire(60)
    limiter.acquire(40)
    assert t.slept == 0


def test_over_limit_waits_for_window_to_free_up() -> None:
    t = FakeTime()
    limiter = RateLimiter(100, 60, t.clock, t.sleep)
    limiter.acquire(64)
    limiter.acquire(64)  # would be 128 in one minute -> must wait for the first to expire
    assert 60 <= t.slept < 61


def test_throughput_for_a_large_document_is_paced() -> None:
    t = FakeTime()
    limiter = RateLimiter(90, 60, t.clock, t.sleep)
    for _ in range(5):  # 5 batches of 64 = 320 chunks
        limiter.acquire(64)
    assert t.slept >= 180  # about a minute per batch, never a 429


def test_zero_disables_limiter() -> None:
    t = FakeTime()
    limiter = RateLimiter(0, 60, t.clock, t.sleep)
    for _ in range(10):
        limiter.acquire(1000)
    assert t.slept == 0
