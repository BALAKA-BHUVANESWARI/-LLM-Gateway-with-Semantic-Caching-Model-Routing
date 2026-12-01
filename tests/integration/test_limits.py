"""Rate limits and budgets against a REAL Redis (docker compose up -d redis)."""
import asyncio
import calendar
import time
import uuid

import pytest
import redis as sync_redis
import redis.asyncio as aioredis

from app.config import LimitsConfig, TeamLimits
from app.errors import GatewayError
from app.services.limits import LimitService
from tests.conftest import BODY, REDIS_URL

URL = "/v1/chat/completions"


@pytest.fixture
async def make_service():
    try:
        sync_redis.from_url(REDIS_URL).ping()
    except Exception:
        pytest.skip("Redis Stack not reachable")
    created = []

    def _make(now=time.time, redis_url=REDIS_URL, **default):
        prefix = f"test-{uuid.uuid4().hex[:8]}-limits"
        cfg = LimitsConfig(default=TeamLimits(**{"requests_per_minute": 0, "tokens_per_minute": 0, "monthly_budget_usd": 0, **default}))
        svc = LimitService(aioredis.from_url(redis_url), cfg, prefix, now=now)
        created.append(svc)
        return svc

    yield _make
    r = sync_redis.from_url(REDIS_URL)
    for svc in created:
        for key in r.scan_iter(f"{svc.prefix}:*"):
            r.delete(key)
        await svc.aclose()


# ------------------------------------------------------------------ request rate limit (token bucket)
async def test_request_bucket_allows_burst_then_rejects_then_refills(make_service):
    svc = make_service(requests_per_minute=600, burst_requests=3)           # refill 10 per second
    for _ in range(3):
        await svc.check_request("a")
    with pytest.raises(GatewayError) as ei:
        await svc.check_request("a")
    assert ei.value.status_code == 429 and ei.value.code == "rate_limit_exceeded"
    assert 0 < ei.value.retry_after <= 0.11
    await asyncio.sleep(0.25)                                               # ~2.5 tokens refilled
    await svc.check_request("a")


async def test_buckets_are_per_team(make_service):
    svc = make_service(requests_per_minute=6, burst_requests=1)
    await svc.check_request("a")
    with pytest.raises(GatewayError):
        await svc.check_request("a")
    await svc.check_request("b")                                            # another team is unaffected


async def test_bucket_is_atomic_under_concurrency(make_service):
    svc = make_service(requests_per_minute=6, burst_requests=10)            # refill 0.1/s: negligible during the test
    results = await asyncio.gather(*[svc.check_request("a") for _ in range(40)], return_exceptions=True)
    allowed = [r for r in results if not isinstance(r, Exception)]
    assert len(allowed) == 10                                               # exactly the burst, never more


async def test_zero_means_unlimited(make_service):
    svc = make_service(requests_per_minute=0)
    for _ in range(50):
        await svc.check_request("a")


# ------------------------------------------------------------------ token limit
async def test_token_bucket_reserves_then_reconciles_with_actual_usage(make_service):
    svc = make_service(tokens_per_minute=60)                                # capacity 60, refill 1/s
    ticket = await svc.reserve_tokens("a", 50)
    with pytest.raises(GatewayError) as ei:
        await svc.reserve_tokens("a", 50)                                   # only ~10 left
    assert ei.value.status_code == 429 and ei.value.code == "token_rate_limit_exceeded" and ei.value.retry_after > 0
    await svc.settle_tokens(ticket, actual=5)                               # the call really used 5: 45 are refunded
    await svc.reserve_tokens("a", 50)                                       # now fits


async def test_failed_call_refunds_the_whole_token_reservation(make_service):
    svc = make_service(tokens_per_minute=60)
    ticket = await svc.reserve_tokens("a", 60)
    await svc.settle_tokens(ticket, actual=None)
    await svc.reserve_tokens("a", 60)


async def test_oversized_reservation_is_capped_at_bucket_capacity(make_service):
    svc = make_service(tokens_per_minute=60)
    assert (await svc.reserve_tokens("a", 10_000)).reserved == 60           # can still pass, using the whole bucket


# ------------------------------------------------------------------ budgets
async def test_budget_enforced_and_settled_to_actual_cost(make_service):
    svc = make_service(monthly_budget_usd=1.0)
    t1 = await svc.reserve_budget("a", 0.60)
    status = await svc.settle_budget("a", t1, actual_usd=0.10)             # cheaper than the worst case
    assert status.spent_usd == pytest.approx(0.10) and status.remaining_usd == pytest.approx(0.90)
    t2 = await svc.reserve_budget("a", 0.80)                                # fits only because t1 was settled down
    await svc.settle_budget("a", t2, 0.80)
    with pytest.raises(GatewayError) as ei:
        await svc.reserve_budget("a", 0.20)                                 # 0.90 + 0.20 > 1.00
    assert ei.value.status_code == 402 and ei.value.code == "budget_exceeded"
    from prometheus_client import REGISTRY
    ratio = REGISTRY.get_sample_value("gateway_team_budget_used_ratio", {"team": "other"})
    assert ratio == pytest.approx(0.9, abs=0.01)                      # a rejected team shows its true usage on the dashboard


async def test_released_reservation_costs_nothing(make_service):
    svc = make_service(monthly_budget_usd=1.0)
    t = await svc.reserve_budget("a", 0.9)
    await svc.release_budget(t)
    assert (await svc.usage("a"))["spent_usd"] == 0
    await svc.reserve_budget("a", 0.9)


async def test_concurrent_reservations_can_never_overspend(make_service):
    svc = make_service(monthly_budget_usd=10.0)
    results = await asyncio.gather(*[svc.reserve_budget("a", 1.0) for _ in range(40)], return_exceptions=True)
    ok = [r for r in results if not isinstance(r, Exception)]
    assert len(ok) == 10 and all(isinstance(r, GatewayError) and r.status_code == 402 for r in results if isinstance(r, Exception))
    assert (await svc.usage("a"))["spent_usd"] == pytest.approx(10.0)       # exactly the budget, not a cent more


async def test_concurrent_settlement_loses_no_updates(make_service):
    svc = make_service(monthly_budget_usd=100.0)
    tickets = await asyncio.gather(*[svc.reserve_budget("a", 1.0) for _ in range(30)])
    await asyncio.gather(*[svc.settle_budget("a", t, 0.25) for t in tickets])
    assert (await svc.usage("a"))["spent_usd"] == pytest.approx(7.5)        # 30 * 0.25, every update counted


async def test_warning_thresholds_fire_once_when_crossed(make_service):
    svc = make_service(monthly_budget_usd=1.0)
    warnings = []
    for amount in (0.3, 0.3, 0.2, 0.15):                                    # cumulative 0.3, 0.6, 0.8, 0.95
        t = await svc.reserve_budget("a", amount)
        warnings.append((await svc.settle_budget("a", t, amount)).warning)
    assert warnings == [None, 0.5, 0.8, 0.95]


async def test_budget_resets_each_utc_month(make_service):
    clock = {"now": calendar.timegm((2026, 1, 31, 23, 59, 0))}
    svc = make_service(now=lambda: clock["now"], monthly_budget_usd=1.0)
    t = await svc.reserve_budget("a", 1.0)
    await svc.settle_budget("a", t, 1.0)
    with pytest.raises(GatewayError):
        await svc.reserve_budget("a", 0.1)
    clock["now"] = calendar.timegm((2026, 2, 1, 0, 1, 0))
    await svc.reserve_budget("a", 0.1)                                      # new month, fresh budget


async def test_team_specific_limits_override_default(make_service):
    svc = make_service(monthly_budget_usd=1.0)
    svc.cfg.teams["vip"] = TeamLimits(monthly_budget_usd=100.0)
    await svc.reserve_budget("vip", 50.0)
    with pytest.raises(GatewayError):
        await svc.reserve_budget("other", 50.0)


async def test_strict_teams_rejects_unknown_team(make_service):
    svc = make_service()
    svc.cfg.strict_teams = True
    svc.cfg.teams["known"] = TeamLimits()
    svc.check_team("known")
    with pytest.raises(GatewayError) as ei:
        svc.check_team("stranger")
    assert ei.value.status_code == 403


async def test_limits_fail_open_when_redis_is_down(make_service):
    svc = make_service(redis_url="redis://localhost:1", requests_per_minute=1, burst_requests=1, monthly_budget_usd=1.0, tokens_per_minute=10)
    await svc.check_request("a")
    await svc.check_request("a")                                            # no exception, even past the limit
    assert (await svc.reserve_budget("a", 5.0)).reserved_nano == 0
    assert (await svc.reserve_tokens("a", 5)).reserved == 0


# ------------------------------------------------------------------ through the HTTP API
LIMITS = """
default: {requests_per_minute: 0, tokens_per_minute: 0, monthly_budget_usd: 0}
warn_at: [0.5]
teams:
  rate-team: {requests_per_minute: 6, burst_requests: 2}
  budget-team: {monthly_budget_usd: 0.00002}
  other-team: {requests_per_minute: 6, burst_requests: 2}
"""


def ask(c, team, **extra):
    return c.post(URL, json={**BODY, "max_tokens": 10, **extra}, headers={"X-Team-Id": team})


def test_http_429_with_retry_after_and_team_isolation(make_limits_client):
    c = make_limits_client(LIMITS)
    assert ask(c, "rate-team").status_code == 200 and ask(c, "rate-team").status_code == 200
    r = ask(c, "rate-team")
    assert r.status_code == 429 and r.json()["error"]["code"] == "rate_limit_exceeded"
    assert int(r.headers["retry-after"]) >= 1
    assert ask(c, "other-team").status_code == 200                           # separate bucket
    assert 'gateway_rate_limit_violations_total{kind="requests"}' in c.get("/metrics").text


def test_http_rate_limit_headers_show_remaining(make_limits_client):
    c = make_limits_client(LIMITS)
    r = ask(c, "rate-team")
    assert r.headers["x-ratelimit-remaining-requests"] == "1"


def test_http_budget_enforced_402_with_warning_header(make_limits_client):
    c = make_limits_client(LIMITS)
    seen = []
    for _ in range(10):
        r = ask(c, "budget-team", model="mock-cheap")
        seen.append(r)
        if r.status_code == 402:
            break
    assert seen[-1].status_code == 402 and seen[-1].json()["error"]["code"] == "budget_exceeded"
    assert 2 <= len(seen) <= 6                                              # tiny budget: a few requests fit
    assert any("x-budget-warning" in r.headers for r in seen[:-1])          # crossed 50% before running out
    assert all("x-budget-remaining-usd" in r.headers for r in seen[:-1])
    usage = c.get("/v1/usage", headers={"X-Team-Id": "budget-team"}).json()
    assert usage["spent_usd"] <= 0.00002 and usage["limits"]["monthly_budget_usd"] == 0.00002
    text = c.get("/metrics").text
    assert "gateway_budget_rejections_total" in text and 'gateway_team_budget_used_ratio{team="budget-team"}' in text


def test_http_failed_provider_call_does_not_consume_budget_or_tokens(make_limits_client):
    limits = "default: {requests_per_minute: 0, tokens_per_minute: 100, monthly_budget_usd: 1.0}\nteams: {t: {}}\n"
    c = make_limits_client(limits, MOCK_MODE="failure")
    for _ in range(5):
        assert ask(c, "t", model="mock-cheap").status_code == 502           # 5 failures would exhaust 100 tokens if leaked
    usage = c.get("/v1/usage", headers={"X-Team-Id": "t"}).json()
    assert usage["spent_usd"] == 0


def test_http_token_limit_returns_429(make_limits_client):
    limits = "default: {requests_per_minute: 0, tokens_per_minute: 60, monthly_budget_usd: 0}\n"
    c = make_limits_client(limits)
    assert ask(c, "t", max_tokens=50).status_code == 200      # reserves 8+50=58 of 60, then settles to ~16 actual
    r = ask(c, "t", max_tokens=50)                            # needs another worst-case 58; only ~44 left
    assert r.status_code == 429 and r.json()["error"]["code"] == "token_rate_limit_exceeded"
    assert int(r.headers["retry-after"]) >= 1
    assert ask(c, "t", max_tokens=10).status_code == 200      # a smaller worst case still fits
    assert 'gateway_rate_limit_violations_total{kind="tokens"}' in c.get("/metrics").text


def test_http_strict_teams(make_limits_client):
    c = make_limits_client("strict_teams: true\nteams: {known: {}}\n")
    assert ask(c, "known").status_code == 200
    assert ask(c, "stranger").status_code == 403


def test_limits_disabled_by_config(make_client):
    c = make_client()
    for _ in range(100):
        assert c.post(URL, json=BODY).status_code == 200
    assert c.get("/v1/usage").status_code == 409


def test_cache_hits_use_request_budget_but_no_tokens_or_money(make_limits_client, tmp_path):
    from app.cache.store import CacheService
    from tests.fakes import FakeEmbedder
    limits = "default: {requests_per_minute: 0, tokens_per_minute: 0, monthly_budget_usd: 1.0}\nteams: {t: {requests_per_minute: 100}}\n"
    c = make_limits_client(limits)
    cache = CacheService(aioredis.from_url(REDIS_URL), FakeEmbedder(), c.app.state.gateway.settings.cache)
    c.app.state.gateway.cache = cache
    miss = ask(c, "t", model="mock-cheap", temperature=0)
    spent_after_miss = c.get("/v1/usage", headers={"X-Team-Id": "t"}).json()["spent_usd"]
    hit = ask(c, "t", model="mock-cheap", temperature=0)
    assert (miss.headers["x-cache"], hit.headers["x-cache"]) == ("MISS", "HIT-EXACT")
    assert c.get("/v1/usage", headers={"X-Team-Id": "t"}).json()["spent_usd"] == spent_after_miss   # hit cost nothing
    assert int(hit.headers["x-ratelimit-remaining-requests"]) < int(miss.headers["x-ratelimit-remaining-requests"])   # but counted as a request
    prefix = c.app.state.gateway.settings.cache.prefix
    r = sync_redis.from_url(REDIS_URL)
    for key in r.scan_iter(f"{prefix}:*"):
        r.delete(key)
