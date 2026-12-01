"""Sequential routing with fallback, cooldowns, Retry-After handling and health."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

from .config import RoutingSettings
from .errors import (
    RATE_LIMIT,
    AllProvidersFailed,
    ProviderError,
    RoutingError,
)
from .metrics import Metrics
from .providers.base import HealthStatus, LLMProvider
from .schemas import AttemptInfo, ChatCompletionRequest, ChatCompletionResponse

DEFAULT_ALIASES = {"", "default", "auto"}


@dataclass
class ProviderState:
    cooldown_until: float = 0.0
    consecutive_failures: int = 0
    last_error: ProviderError | None = None


class Router:
    """Calls ONE provider at a time. Falls back only on retryable errors."""

    def __init__(
        self,
        providers: dict[str, LLMProvider],
        routing: RoutingSettings,
        metrics: Metrics | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.providers = providers
        self.routing = routing
        self.metrics = metrics or Metrics()
        self._clock = clock
        self._sleep = sleep
        self._state = {name: ProviderState() for name in providers}
        self._health_cache: dict[str, tuple[float, HealthStatus]] = {}

    # ---- planning -------------------------------------------------------
    def _plan(self, request: ChatCompletionRequest) -> list[tuple[str, str]]:
        available = [n for n in self.routing.order if n in self.providers]
        model = (request.model or "").strip()

        if model.lower() in DEFAULT_ALIASES:
            return [(n, self.providers[n].default_model) for n in available]

        # "provider/model" pins the request to one provider (no fallback).
        prefix, _, rest = model.partition("/")
        if rest is not None and prefix.lower() in set(self.routing.order) | set(self.providers):
            prefix = prefix.lower()
            if prefix not in self.providers:
                raise RoutingError(f"Provider '{prefix}' is not configured (missing API key?)")
            return [(prefix, rest if rest and rest != "default" else self.providers[prefix].default_model)]

        # Plain model name: used with the primary provider; fallbacks use their defaults.
        if not available:
            return []
        return [(available[0], model)] + [(n, self.providers[n].default_model) for n in available[1:]]

    # ---- cooldown bookkeeping -------------------------------------------
    def _cooldown_for(self, err: ProviderError, failures: int) -> float:
        if err.retry_after is not None:
            return err.retry_after
        if err.kind == RATE_LIMIT:
            return self.routing.default_cooldown_s
        return min(self.routing.failure_cooldown_s * 2 ** max(0, failures - 1), 60.0)

    # ---- main entry -----------------------------------------------------
    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        plan = self._plan(request)
        attempts: list[AttemptInfo] = []
        errors: list[ProviderError] = []
        skipped: set[str] = set()

        for rnd in range(self.routing.retry_rounds + 1):
            for name, model in plan:
                state = self._state[name]
                if state.cooldown_until > self._clock():
                    if name not in skipped and state.last_error is not None:
                        skipped.add(name)
                        errors.append(state.last_error)
                        attempts.append(
                            AttemptInfo(
                                provider=name, model=model, ok=False, skipped=True,
                                error_kind=state.last_error.kind,
                                retry_after_s=round(state.cooldown_until - self._clock(), 2),
                            )
                        )
                    continue

                started = time.perf_counter()
                try:
                    response = await self.providers[name].chat(request, model)
                except ProviderError as exc:
                    elapsed = (time.perf_counter() - started) * 1000
                    self.metrics.record_failure(name, exc.kind, elapsed)
                    attempts.append(
                        AttemptInfo(
                            provider=name, model=model, ok=False, latency_ms=round(elapsed, 2),
                            error_kind=exc.kind, status_code=exc.status_code,
                            retry_after_s=exc.retry_after,
                        )
                    )
                    if not exc.retryable:
                        raise  # never retry / fall back on non-retryable errors
                    state.consecutive_failures += 1
                    state.last_error = exc
                    state.cooldown_until = self._clock() + self._cooldown_for(
                        exc, state.consecutive_failures
                    )
                    errors.append(exc)
                    skipped.discard(name)
                    continue

                state.consecutive_failures = 0
                state.cooldown_until = 0.0
                state.last_error = None
                gw = response.gateway
                assert gw is not None
                self.metrics.record_success(
                    name, gw.latency_ms, response.usage.prompt_tokens,
                    response.usage.completion_tokens, gw.estimated_cost_usd,
                )
                attempts.append(
                    AttemptInfo(provider=name, model=model, ok=True, latency_ms=gw.latency_ms)
                )
                gw.attempts = attempts
                gw.fallback_used = name != plan[0][0]
                return response

            # Whole pass failed. Wait out the shortest cooldown only if it is short.
            if rnd == self.routing.retry_rounds or not plan:
                break
            wait = max(0.0, min(self._state[n].cooldown_until for n, _ in plan) - self._clock())
            if wait > self.routing.max_retry_wait_s:
                break
            await self._sleep(wait)

        raise AllProvidersFailed(errors, attempts)

    # ---- health ---------------------------------------------------------
    async def health(self, force: bool = False) -> dict:
        now = self._clock()
        out: dict[str, dict] = {}
        for name, provider in self.providers.items():
            cached = self._health_cache.get(name)
            if force or cached is None or now - cached[0] > self.routing.health_cache_ttl_s:
                cached = (now, await provider.health_check())
                self._health_cache[name] = cached
            st = self._state[name]
            h = cached[1]
            out[name] = {
                "healthy": h.healthy,
                "detail": h.detail,
                "latency_ms": h.latency_ms,
                "checked_at": h.checked_at,
                "in_cooldown": st.cooldown_until > now,
                "cooldown_remaining_s": round(max(0.0, st.cooldown_until - now), 2),
                "consecutive_failures": st.consecutive_failures,
                "last_error": st.last_error.kind if st.last_error else None,
            }
        for name in self.routing.order:
            out.setdefault(name, {"healthy": False, "detail": "not configured (missing API key)"})
        return out
