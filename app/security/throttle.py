"""Lock out a client address after repeated failed authentication.

Counted per client address inside a sliding window; once `max_failed_attempts` wrong keys have been seen the address
gets HTTP 429 for `lockout_s`, whatever it sends (a valid key included: otherwise the lock would not stop guessing).
Per process and in memory on purpose: it costs no Redis round trip on the happy path and cannot be a failure point.
With several gateway instances each keeps its own count, so an attacker gets the limit once per instance.
"""
from __future__ import annotations

import time
from collections import OrderedDict
from typing import Callable

MAX_TRACKED = 10_000   # distinct addresses remembered; the oldest are forgotten first (bounds memory under a flood)


class AuthThrottle:
    def __init__(self, max_failures: int, window_s: float, lockout_s: float, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.max_failures, self.window_s, self.lockout_s, self.clock = max_failures, window_s, lockout_s, clock
        self._fails: OrderedDict[str, list[float]] = OrderedDict()
        self._locked_until: OrderedDict[str, float] = OrderedDict()

    def locked_for(self, ip: str) -> float | None:
        """Seconds left on the lock, or None when the address may try."""
        until = self._locked_until.get(ip)
        if until is None:
            return None
        left = until - self.clock()
        if left <= 0:
            del self._locked_until[ip]
            return None
        return left

    def record_failure(self, ip: str) -> bool:
        """Count one wrong key. Returns True when this failure locked the address."""
        now = self.clock()
        stamps = [t for t in self._fails.pop(ip, []) if now - t < self.window_s]
        stamps.append(now)
        if len(stamps) >= self.max_failures:
            self._locked_until[ip] = now + self.lockout_s
            self._locked_until.move_to_end(ip)
            while len(self._locked_until) > MAX_TRACKED:
                self._locked_until.popitem(last=False)
            return True
        self._fails[ip] = stamps
        while len(self._fails) > MAX_TRACKED:
            self._fails.popitem(last=False)
        return False
