"""Keep the routing statistics in Redis so the engine's history survives restarts.

One JSON blob under `<prefix>-routing:stats`, written at most once per `interval_s` and only when something changed.
Redis problems never fail a request: they are logged and skipped (the in-memory statistics keep working).
Several gateway processes sharing one Redis overwrite each other's snapshot (last writer wins); each process still
routes from its own live statistics.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Callable

from .stats import StatsRegistry

log = logging.getLogger("gateway.routing")


class StatsPersistence:
    def __init__(self, redis, key: str, interval_s: float = 10.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.redis, self.key, self.interval_s, self.clock = redis, key, interval_s, clock
        self._last_save = clock()
        self._failing = False

    async def load(self, stats: StatsRegistry) -> int:
        try:
            raw = await self.redis.get(self.key)
            if raw is None:
                return 0
            n = stats.restore(json.loads(raw))
            log.info("routing_stats_loaded", extra={"fields": {"series": n}})
            self._failing = False
            return n
        except Exception as exc:       # Redis down, corrupt or old-format snapshot: start fresh, loudly
            log.warning("routing_stats_load_failed", extra={"fields": {"error": f"{type(exc).__name__}: {exc}"[:200]}})
            return 0

    async def maybe_save(self, stats: StatsRegistry, force: bool = False) -> bool:
        if not stats.dirty or (not force and self.clock() - self._last_save < self.interval_s):
            return False
        self._last_save = self.clock()
        try:
            await self.redis.set(self.key, json.dumps(stats.snapshot()))
            stats.dirty = False
            self._failing = False
            return True
        except Exception as exc:
            if not self._failing:          # one log line per failure streak, not one per request
                log.warning("routing_stats_save_failed", extra={"fields": {"error": f"{type(exc).__name__}: {exc}"[:200]}})
            self._failing = True
            return False

    async def aclose(self) -> None:
        try:
            await self.redis.aclose()
        except Exception:
            pass
