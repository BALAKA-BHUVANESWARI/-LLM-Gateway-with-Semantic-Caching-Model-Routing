import asyncio
import json
import logging

from app.config import load_pricing
from app.routing.persistence import StatsPersistence
from app.routing.profiles import ProfileBook
from app.routing.stats import StatsRegistry

PRICING = load_pricing("config/pricing.yaml")
KEY = "test-routing:stats"


class FakeRedis:
    def __init__(self):
        self.data: dict[str, str] = {}
        self.down = False
        self.writes = 0
        self.closed = False

    async def get(self, key):
        if self.down:
            raise ConnectionError("redis is down")
        return self.data.get(key)

    async def set(self, key, value):
        if self.down:
            raise ConnectionError("redis is down")
        self.data[key] = value
        self.writes += 1

    async def aclose(self):
        self.closed = True
        raise RuntimeError("closing twice must not matter")


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


def stats_with_history():
    stats = StatsRegistry(ProfileBook(PRICING))
    for _ in range(6):
        stats.observe("gpt-4o-mini", "easy", latency_ms=800, prompt_tokens=10, completion_tokens=60, cost_usd=0.0)
    return stats


def run(coro):
    return asyncio.run(coro)


def test_saves_are_throttled_and_only_happen_when_something_changed():
    redis, clock = FakeRedis(), Clock()
    p, stats = StatsPersistence(redis, KEY, interval_s=10, clock=clock), stats_with_history()
    assert run(p.maybe_save(stats)) is False                  # too soon after start
    clock.now += 11
    assert run(p.maybe_save(stats)) is True and not stats.dirty and redis.writes == 1
    assert run(p.maybe_save(stats)) is False                  # nothing changed since the last save
    clock.now += 11
    assert run(p.maybe_save(stats)) is False                  # an elapsed interval alone is no reason to write
    stats.observe_failure("gpt-4o-mini", "easy", "timeout")
    assert run(p.maybe_save(stats)) is True and redis.writes == 2          # changed and the interval has passed
    stats.observe_failure("gpt-4o-mini", "easy", "timeout")
    assert run(p.maybe_save(stats)) is False                  # changed again, but inside the interval
    assert run(p.maybe_save(stats, force=True)) is True and redis.writes == 3


def test_history_survives_a_restart():
    redis, clock = FakeRedis(), Clock()
    first, stats = StatsPersistence(redis, KEY, clock=clock), stats_with_history()
    run(first.maybe_save(stats, force=True))
    fresh = StatsRegistry(ProfileBook(PRICING))
    assert run(StatsPersistence(redis, KEY, clock=clock).load(fresh)) == 2          # the "all" and "easy" series
    assert fresh.estimate("gpt-4o-mini", "easy").n == 6 and not fresh.dirty


def test_loading_with_nothing_stored_or_with_garbage_starts_fresh_without_raising(caplog):
    redis = FakeRedis()
    stats = StatsRegistry(ProfileBook(PRICING))
    p = StatsPersistence(redis, KEY)
    assert run(p.load(stats)) == 0
    for bad in ("not json", json.dumps({"version": 99, "series": {}}), json.dumps([1, 2])):
        redis.data[KEY] = bad
        with caplog.at_level(logging.WARNING, logger="gateway.routing"):
            assert run(p.load(stats)) == 0
    assert stats.summary() == {}
    assert sum(r.getMessage() == "routing_stats_load_failed" for r in caplog.records) == 3


def test_redis_failures_never_raise_and_are_logged_once_per_streak(caplog):
    redis, clock = FakeRedis(), Clock()
    p, stats = StatsPersistence(redis, KEY, interval_s=0, clock=clock), stats_with_history()
    redis.down = True
    with caplog.at_level(logging.WARNING, logger="gateway.routing"):
        assert run(p.maybe_save(stats)) is False and run(p.maybe_save(stats)) is False
        assert run(p.load(StatsRegistry(ProfileBook(PRICING)))) == 0
    assert stats.dirty                                             # kept, so the next attempt retries
    assert sum(r.getMessage() == "routing_stats_save_failed" for r in caplog.records) == 1
    redis.down = False
    assert run(p.maybe_save(stats)) is True and not stats.dirty and redis.writes == 1


def test_closing_ignores_errors():
    redis = FakeRedis()
    run(StatsPersistence(redis, KEY).aclose())
    assert redis.closed
