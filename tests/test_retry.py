import pytest

from app.core.retry import (
    describe_wait,
    is_rate_limited,
    is_transient,
    rate_limit_message,
    retry_transient,
    suggested_delay,
)


class ProviderError(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(f"error {code}")
        self.code = code


def test_retries_transient_then_succeeds() -> None:
    calls = {"n": 0}
    delays: list[float] = []

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise ProviderError(503)
        return "ok"

    assert retry_transient(flaky, attempts=3, base_delay=1.0, sleep=delays.append) == "ok"
    assert calls["n"] == 3
    assert delays[0] < delays[1]  # exponential backoff


def test_non_transient_error_is_not_retried() -> None:
    calls = {"n": 0}

    def bad_key() -> str:
        calls["n"] += 1
        raise ProviderError(400)

    with pytest.raises(ProviderError):
        retry_transient(bad_key, attempts=3, sleep=lambda _: None)
    assert calls["n"] == 1


def test_gives_up_after_max_attempts() -> None:
    calls = {"n": 0}

    def down() -> str:
        calls["n"] += 1
        raise ProviderError(503)

    with pytest.raises(ProviderError):
        retry_transient(down, attempts=3, sleep=lambda _: None)
    assert calls["n"] == 3


def test_is_transient_classification() -> None:
    assert is_transient(ProviderError(429)) and is_transient(TimeoutError())
    assert not is_transient(ProviderError(404)) and not is_transient(ValueError("x"))


class QuotaError(Exception):
    code = 429

    def __init__(self, text: str) -> None:
        super().__init__(text)


def test_suggested_delay_parsed_from_message_and_details() -> None:
    assert suggested_delay(QuotaError("Please retry in 50.83s.")) == pytest.approx(50.83)
    assert suggested_delay(QuotaError("{'retryDelay': '50s'}")) == 50.0
    assert suggested_delay(ValueError("nothing here")) is None


def test_honours_provider_retry_delay() -> None:
    calls = {"n": 0}
    delays: list[float] = []

    def limited() -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise QuotaError("Please retry in 20.0s.")
        return "ok"

    assert retry_transient(limited, attempts=3, sleep=delays.append) == "ok"
    assert delays == [21.0]


def test_does_not_block_longer_than_max_delay() -> None:
    def limited() -> str:
        raise QuotaError("Please retry in 300s.")

    delays: list[float] = []
    with pytest.raises(QuotaError):
        retry_transient(limited, attempts=3, max_delay=65, sleep=delays.append)
    assert delays == []


def test_is_rate_limited() -> None:
    assert is_rate_limited(QuotaError("x"))
    assert not is_rate_limited(ProviderError(503))


def test_describe_wait_and_daily_quota_message() -> None:
    assert describe_wait(30) == "about a minute"
    assert describe_wait(17736) == "about 4h 56m"
    exc = QuotaError("429 ... {'retryDelay': '17736s'}")
    assert "about 4h 56m" in rate_limit_message(exc, "embedding provider")


def test_long_daily_quota_wait_is_not_retried() -> None:
    delays: list[float] = []

    def daily() -> str:
        raise QuotaError("{'retryDelay': '17736s'}")

    with pytest.raises(QuotaError):
        retry_transient(daily, attempts=3, max_delay=65, sleep=delays.append)
    assert delays == []
