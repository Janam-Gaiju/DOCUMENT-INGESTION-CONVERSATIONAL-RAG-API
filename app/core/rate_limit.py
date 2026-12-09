"""Client-side sliding-window limiter so we pace ourselves under provider quotas."""

import threading
import time
from collections import deque
from collections.abc import Callable


class RateLimiter:
    """Allow at most ``max_per_window`` units per ``window`` seconds (0 disables it)."""

    def __init__(
        self,
        max_per_window: int,
        window: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._max = max_per_window
        self._window = window
        self._clock = clock
        self._sleep = sleep
        self._events: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()

    def acquire(self, units: int) -> None:
        """Block until ``units`` more requests fit inside the current window."""
        if self._max <= 0:
            return
        units = min(units, self._max)
        while True:
            with self._lock:
                now = self._clock()
                while self._events and self._events[0][0] <= now - self._window:
                    self._events.popleft()
                used = sum(count for _, count in self._events)
                if used + units <= self._max:
                    self._events.append((now, units))
                    return
                wait = self._events[0][0] + self._window - now
            self._sleep(max(wait, 0.05))
