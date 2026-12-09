"""Retry with backoff for transient provider errors (429 / 5xx / timeouts).

If the provider says how long to wait (Gemini's "Please retry in 50s" / ``retryDelay``),
that hint is honoured instead of a short blind backoff, up to ``max_delay``.
"""

import logging
import random
import re
import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")
logger = logging.getLogger(__name__)

TRANSIENT_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_RETRY_IN = re.compile(r"retry in ([0-9.]+)\s*s", re.IGNORECASE)
_RETRY_DELAY = re.compile(r"retryDelay['\"]?\s*:\s*['\"]?([0-9.]+)s", re.IGNORECASE)


def _status_code(exc: Exception) -> int | None:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return code if isinstance(code, int) else None


def is_rate_limited(exc: Exception) -> bool:
    return _status_code(exc) == 429


def is_transient(exc: Exception) -> bool:
    code = _status_code(exc)
    if code is not None and code in TRANSIENT_STATUS_CODES:
        return True
    return isinstance(exc, TimeoutError | ConnectionError)


def suggested_delay(exc: Exception) -> float | None:
    """Seconds the provider asked us to wait, if it said so."""
    text = str(exc)
    for pattern in (_RETRY_IN, _RETRY_DELAY):
        match = pattern.search(text)
        if match:
            return float(match.group(1))
    return None


def describe_wait(seconds: float) -> str:
    """Human-friendly duration for error messages."""
    if seconds < 90:
        return "about a minute"
    if seconds < 5400:
        return f"about {round(seconds / 60)} minutes"
    hours, minutes = divmod(round(seconds / 60), 60)
    return f"about {hours}h {minutes:02d}m"


def rate_limit_message(exc: Exception, service: str) -> str:
    hint = suggested_delay(exc)
    when = describe_wait(hint) if hint is not None else "a little while"
    return f"The {service} quota is exhausted (free-tier limit). Please try again in {when}."


def retry_transient(
    func: Callable[[], T],
    *,
    attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 65.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call ``func``; on a transient error wait (provider hint, else 1s, 2s, 4s...) and retry."""
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except Exception as exc:
            if attempt == attempts or not is_transient(exc):
                raise
            hint = suggested_delay(exc)
            if hint is not None:
                if hint > max_delay:
                    raise  # waiting longer than we are willing to block a request
                delay = hint + 1.0
            else:
                delay = base_delay * 2 ** (attempt - 1) + random.uniform(0, 0.25)  # noqa: S311
            logger.warning(
                "Transient provider error (%s); retry %d/%d in %.1fs",
                type(exc).__name__,
                attempt,
                attempts - 1,
                delay,
            )
            sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover
