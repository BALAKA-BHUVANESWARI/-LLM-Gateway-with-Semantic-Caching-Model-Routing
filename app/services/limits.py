"""Per-team rate limits (token buckets) and monthly cost budgets, in Redis.

Every read-modify-write runs inside a Lua script, so concurrent requests (and several gateway processes) cannot
race: Redis executes one script at a time. Redis errors fail open (logged + counted), like the cache.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable

import redis.asyncio as aioredis

from .. import metrics
from ..config import LimitsConfig, TeamLimits
from ..errors import GatewayError

log = logging.getLogger("gateway.limits")
NANO = 1_000_000_000  # budgets are stored as integer nano-USD: exact, and atomic with INCRBY

# KEYS[1]=bucket  ARGV: capacity, refill_per_s, cost.  Uses Redis' own clock (no app clock skew).
TAKE_LUA = """
local t = redis.call('TIME'); local now = tonumber(t[1]) + tonumber(t[2]) / 1e6
local capacity, rate, cost = tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3])
local d = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens, ts = tonumber(d[1]), tonumber(d[2])
if tokens == nil then tokens = capacity; ts = now end
tokens = math.min(capacity, tokens + math.max(0, now - ts) * rate)
local allowed, retry = 0, 0
if tokens >= cost then tokens = tokens - cost; allowed = 1 else retry = (cost - tokens) / rate end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(now))
redis.call('EXPIRE', KEYS[1], math.ceil(capacity / rate) + 60)
return {allowed, tostring(tokens), tostring(retry)}
"""
# Give tokens back (positive amount) or charge extra (negative), capped at capacity.
ADJUST_LUA = """
local t = redis.call('TIME'); local now = tonumber(t[1]) + tonumber(t[2]) / 1e6
local capacity, rate, amount = tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3])
local d = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens, ts = tonumber(d[1]), tonumber(d[2])
if tokens == nil then return 0 end
tokens = math.min(capacity, tokens + math.max(0, now - ts) * rate + amount)
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(now))
return 1
"""
# KEYS[1]=month counter ARGV: amount_nano, limit_nano, ttl_s.  Check-and-reserve in ONE atomic step.
RESERVE_LUA = """
local cur = tonumber(redis.call('GET', KEYS[1]) or '0')
local amount, limit = tonumber(ARGV[1]), tonumber(ARGV[2])
if limit > 0 and cur + amount > limit then return {0, cur} end
local new = redis.call('INCRBY', KEYS[1], amount)
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[3]))
return {1, new}
"""


@dataclass
class Effective:
    rpm: int
    burst: int
    tpm: int
    budget_usd: float   # 0 = unlimited


@dataclass
class RateInfo:
    remaining_requests: int | None = None


@dataclass
class TokenTicket:
    reserved: int = 0
    capacity: int = 0
    rate: float = 0.0
    key: str = ""


@dataclass
class BudgetTicket:
    key: str = ""
    reserved_nano: int = 0
    before_nano: int = 0   # month total before this reservation
    limit_nano: int = 0


@dataclass
class BudgetStatus:
    spent_usd: float
    budget_usd: float
    ratio: float
    warning: float | None   # highest warn threshold currently reached
    remaining_usd: float | None


def to_nano(usd: float) -> int:
    return int(round(usd * NANO))


class LimitService:
    def __init__(self, redis: aioredis.Redis, cfg: LimitsConfig, prefix: str, *, now: Callable[[], float] = time.time) -> None:
        self.redis, self.cfg, self.prefix, self.now = redis, cfg, prefix, now
        self._take = redis.register_script(TAKE_LUA)
        self._adjust = redis.register_script(ADJUST_LUA)
        self._reserve = redis.register_script(RESERVE_LUA)
        self._down_until = 0.0   # after a Redis error, skip limits for a while instead of timing out per request

    # ---- config ------------------------------------------------------------------
    def effective(self, team: str) -> Effective:
        d, t = self.cfg.default, self.cfg.teams.get(team, TeamLimits())

        def pick(name):
            v = getattr(t, name)
            return getattr(d, name) if v is None else v

        rpm = pick("requests_per_minute") or 0
        return Effective(rpm, (t.burst_requests or d.burst_requests or rpm), pick("tokens_per_minute") or 0,
                         pick("monthly_budget_usd") or 0.0)

    def metric_team(self, team: str) -> str:
        return team if team in self.cfg.teams else "other"   # keeps label cardinality bounded

    def check_team(self, team: str) -> None:
        if self.cfg.strict_teams and team not in self.cfg.teams:
            raise GatewayError(403, "unknown_team", "This team is not registered with the gateway",
                               error_type="invalid_request_error")

    def _key(self, kind: str, team: str) -> str:
        return f"{self.prefix}:{kind}:{team}" + (f":{time.strftime('%Y-%m', time.gmtime(self.now()))}" if kind == "budget" else "")

    async def _safe(self, op: str, fn, default):
        """Run `fn()` (an async callable). Fail open: a limits outage must not take the gateway down."""
        if time.monotonic() < self._down_until:
            return default
        try:
            return await fn()
        except GatewayError:
            raise
        except Exception as exc:
            self._down_until = time.monotonic() + 10
            metrics.LIMITS_ERRORS.labels(op).inc()
            log.warning("limits_error", extra={"fields": {"op": op, "error": type(exc).__name__}})
            return default

    # ---- rate limits ---------------------------------------------------------------
    async def _take_tokens(self, key: str, capacity: int, rate: float, cost: float):
        allowed, tokens, retry = await self._take(keys=[key], args=[capacity, rate, cost])
        return int(allowed) == 1, float(tokens), float(retry)

    async def check_request(self, team: str) -> RateInfo:
        e = self.effective(team)
        if not e.rpm:
            return RateInfo()

        async def run():
            ok, left, retry = await self._take_tokens(self._key("rl-req", team), e.burst, e.rpm / 60, 1)
            if not ok:
                metrics.RATE_LIMITED.labels("requests").inc()
                log.warning("rate_limited", extra={"fields": {"team": team, "kind": "requests", "retry_after_s": round(retry, 2)}})
                raise GatewayError(429, "rate_limit_exceeded", f"Request rate limit exceeded ({e.rpm}/minute)", retry_after=retry)
            return RateInfo(remaining_requests=int(left))

        return await self._safe("check_request", run, RateInfo())

    async def reserve_tokens(self, team: str, estimate: int) -> TokenTicket:
        e = self.effective(team)
        if not e.tpm:
            return TokenTicket()
        amount, rate, key = min(max(1, estimate), e.tpm), e.tpm / 60, self._key("rl-tok", team)

        async def run():
            ok, left, retry = await self._take_tokens(key, e.tpm, rate, amount)
            if not ok:
                metrics.RATE_LIMITED.labels("tokens").inc()
                log.warning("rate_limited", extra={"fields": {"team": team, "kind": "tokens", "retry_after_s": round(retry, 2)}})
                raise GatewayError(429, "token_rate_limit_exceeded", f"Token rate limit exceeded ({e.tpm}/minute)", retry_after=retry)
            return TokenTicket(amount, e.tpm, rate, key)

        return await self._safe("reserve_tokens", run, TokenTicket())

    async def settle_tokens(self, ticket: TokenTicket, actual: int | None) -> int | None:
        """Reconcile the reservation with real usage (actual=None: the call failed, refund everything)."""
        if not ticket.reserved:
            return None
        delta = ticket.reserved - (actual if actual is not None else 0)
        await self._safe("settle_tokens", lambda: self._adjust(keys=[ticket.key], args=[ticket.capacity, ticket.rate, delta]), None)
        return None

    # ---- budgets -------------------------------------------------------------------
    async def reserve_budget(self, team: str, worst_case_usd: float) -> BudgetTicket:
        e = self.effective(team)
        if not e.budget_usd:
            return BudgetTicket()
        key, amount, limit = self._key("budget", team), to_nano(worst_case_usd), to_nano(e.budget_usd)

        async def run():
            ok, total = await self._reserve(keys=[key], args=[amount, limit, 40 * 86400])
            if int(ok) != 1:
                metrics.BUDGET_REJECTIONS.inc()
                metrics.BUDGET_USED_RATIO.labels(self.metric_team(team)).set(min(1.0, int(total) / limit))
                log.warning("budget_rejected", extra={"fields": {
                    "team": team, "budget_usd": e.budget_usd, "spent_usd": int(total) / NANO}})
                raise GatewayError(402, "budget_exceeded",
                                   f"Monthly budget of ${e.budget_usd:.2f} is exhausted for this team",
                                   error_type="insufficient_budget")
            return BudgetTicket(key, amount, int(total) - amount, limit)

        return await self._safe("reserve_budget", run, BudgetTicket())

    async def release_budget(self, ticket: BudgetTicket) -> None:
        if ticket.reserved_nano:
            await self._safe("release_budget", lambda: self.redis.incrby(ticket.key, -ticket.reserved_nano), None)

    async def settle_budget(self, team: str, ticket: BudgetTicket, actual_usd: float) -> BudgetStatus | None:
        if not ticket.reserved_nano:
            return None
        actual = to_nano(actual_usd)

        async def run():
            after = int(await self.redis.incrby(ticket.key, actual - ticket.reserved_nano))
            limit = ticket.limit_nano
            ratio = after / limit
            reached = [w for w in self.cfg.warn_at if after >= w * limit]
            for w in self.cfg.warn_at:  # warn when THIS request carried the total across a threshold
                if ticket.before_nano < w * limit <= after:
                    metrics.BUDGET_WARNINGS.labels(f"{w:g}").inc()
                    log.warning("budget_warning", extra={"fields": {
                        "team": team, "threshold": w, "spent_usd": round(after / NANO, 6), "budget_usd": limit / NANO}})
            metrics.BUDGET_USED_RATIO.labels(self.metric_team(team)).set(ratio)
            return BudgetStatus(after / NANO, limit / NANO, ratio, max(reached) if reached else None,
                                max(0.0, (limit - after) / NANO))

        return await self._safe("settle_budget", run, None)

    # ---- introspection (GET /v1/usage) ------------------------------------------------
    async def usage(self, team: str) -> dict:
        e = self.effective(team)
        spent = int(await self.redis.get(self._key("budget", team)) or 0) / NANO
        return {
            "team": team, "month": time.strftime("%Y-%m", time.gmtime(self.now())),
            "limits": {"requests_per_minute": e.rpm or None, "tokens_per_minute": e.tpm or None,
                       "monthly_budget_usd": e.budget_usd or None},
            "spent_usd": round(spent, 9),
            "budget_used_ratio": round(spent / e.budget_usd, 6) if e.budget_usd else None,
            "note": "simulated (mock-model) costs count toward the budget",
        }

    async def aclose(self) -> None:
        await self.redis.aclose()


def estimate_worst_case_usd(info, est_input_tokens: int, max_output_tokens: int) -> float:
    return (est_input_tokens * info.input_per_1m + max_output_tokens * info.output_per_1m) / 1_000_000

