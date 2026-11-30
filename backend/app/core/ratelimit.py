"""Small in-process throttle for failed logins (single API process)."""

from __future__ import annotations

import threading
import time


class LoginThrottle:
    """Blocks a key after `max_failures` failed attempts within `window_seconds`."""

    def __init__(self, max_failures: int, window_seconds: int) -> None:
        self.max_failures = max_failures
        self.window_seconds = window_seconds
        self._failures: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, key: str, now: float) -> list[float]:
        recent = [t for t in self._failures.get(key, []) if now - t < self.window_seconds]
        if recent:
            self._failures[key] = recent
        else:
            self._failures.pop(key, None)
        return recent

    def retry_after(self, key: str) -> int:
        """Seconds until `key` may try again (0 = allowed)."""
        now = time.monotonic()
        with self._lock:
            recent = self._recent(key, now)
            if len(recent) < self.max_failures:
                return 0
            return max(1, int(self.window_seconds - (now - recent[0])))

    def record_failure(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._recent(key, now)
            self._failures.setdefault(key, []).append(now)

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._failures.clear()
            else:
                self._failures.pop(key, None)


# 5 wrong passwords per account, 30 per client address, within 15 minutes.
email_throttle = LoginThrottle(max_failures=5, window_seconds=15 * 60)
ip_throttle = LoginThrottle(max_failures=30, window_seconds=15 * 60)


def reset_all() -> None:
    email_throttle.reset()
    ip_throttle.reset()
