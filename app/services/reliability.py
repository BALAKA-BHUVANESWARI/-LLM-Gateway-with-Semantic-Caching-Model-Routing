"""Retries with exponential backoff, a per-provider circuit breaker, and the retry/fallback policy."""
from __future__ import annotations

import asyncio
import logging
import random
import time
from typing import AsyncIterator, Awaitable, Callable

from .. import metrics
from ..config import ReliabilitySettings
from ..errors import CIRCUIT_OPEN, INVALID_RESPONSE, MODEL_UNAVAILABLE, RATE_LIMIT, ProviderError
from ..providers.base import Completion, LLMProvider, StreamChunk
from ..schemas.chat import ChatCompletionRequest

log = logging.getLogger("gateway.reliability")
STATE_VALUE = {"closed": 0, "half_open": 1, "open": 2}


class CircuitBreaker:
    """closed -> (N consecutive retryable failures) -> open -> (after open_s) -> half_open
    (one probe request) -> closed on success / open again on failure."""

    def __init__(self, threshold: int, open_s: float, clock: Callable[[], float]) -> None:
        self.threshold, self.open_s, self.clock = threshold, open_s, clock
        self.state = "closed"
        self.failures = 0
        self.opened_at = 0.0
        self._probing = False

    def remaining_open_s(self) -> float:
        return max(0.0, self.opened_at + self.open_s - self.clock()) if self.state == "open" else 0.0

    def would_allow(self) -> bool:
        """Read-only view used by routing: is this provider worth choosing right now?"""
        return self.state != "open" or self.remaining_open_s() == 0

    def allow(self) -> bool:
        if self.state == "closed":
            return True
        if self.state == "open":
            if self.remaining_open_s() > 0:
                return False
            self.state, self._probing = "half_open", False
        if self._probing:          # half_open: only one probe at a time
            return False
        self._probing = True
        return True

    def record_success(self) -> None:
        self.state, self.failures, self._probing = "closed", 0, False

    def record_neutral(self) -> None:
        """The provider answered but told us to slow down (429): not evidence of ill health, so no failure is counted
        (a half-open probe slot is released without closing or re-opening the circuit)."""
        self._probing = False

    def record_failure(self) -> None:
        self._probing = False
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.threshold:
            self.state, self.opened_at = "open", self.clock()


class Reliability:
    def __init__(
        self, cfg: ReliabilitySettings, *, clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep, rng: random.Random | None = None,
    ) -> None:
        self.cfg, self.clock, self.sleep = cfg, clock, sleep
        self.rng = rng or random.Random()
        self.breakers: dict[str, CircuitBreaker] = {}
        self._dead_models: dict[str, float] = {}   # model -> time until which routing avoids it

    def breaker(self, provider: str) -> CircuitBreaker:
        if provider not in self.breakers:
            self.breakers[provider] = CircuitBreaker(self.cfg.breaker_failure_threshold, self.cfg.breaker_open_s, self.clock)
            metrics.CIRCUIT_STATE.labels(provider).set(0)
        return self.breakers[provider]

    def available(self, provider: str) -> bool:
        return self.breaker(provider).would_allow()

    def is_retryable(self, exc: ProviderError) -> bool:
        """Retry and fallback are allowed only for these error kinds (and a locally open circuit).
        Everything else (bad request, auth, ...) is returned to the caller: never retried, never failed over."""
        return exc.kind in self.cfg.retryable_kinds or exc.kind == CIRCUIT_OPEN

    def can_fall_back(self, exc: ProviderError) -> bool:
        """Fallback to another model is allowed for retryable failures AND for 'this model is unavailable'
        (retrying the same model is pointless, but a different model may work). Never for bad requests or auth."""
        return self.is_retryable(exc) or exc.kind == MODEL_UNAVAILABLE

    def mark_model_unavailable(self, model: str, for_s: float = 600.0) -> None:
        self._dead_models[model] = self.clock() + for_s

    def model_available(self, model: str) -> bool:
        return self._dead_models.get(model, 0.0) <= self.clock()

    def _set_state(self, provider: str, br: CircuitBreaker) -> None:
        metrics.CIRCUIT_STATE.labels(provider).set(STATE_VALUE[br.state])

    def _delay(self, attempt: int, exc: ProviderError) -> float | None:
        c = self.cfg
        backoff = min(c.backoff_max_s, c.backoff_base_s * 2 ** (attempt - 1))
        backoff *= 1 + self.rng.uniform(-c.backoff_jitter, c.backoff_jitter)
        if exc.retry_after is not None:
            if exc.retry_after > c.max_retry_after_wait_s:
                return None                      # provider asks for a long pause: do not sit and wait, fail over
            return max(backoff, exc.retry_after)  # respect Retry-After
        return backoff

    async def call(
        self, provider: LLMProvider, request: ChatCompletionRequest, model: str, team: str = ""
    ) -> tuple[Completion, float, int]:
        """Returns (completion, latency_ms of the successful attempt, attempts used)."""
        return await self._run(provider, model, team, lambda: provider.complete(request, model))

    async def open_stream(
        self, provider: LLMProvider, request: ChatCompletionRequest, model: str, team: str = ""
    ) -> tuple[StreamChunk, AsyncIterator[StreamChunk], float, int]:
        """Open a stream and wait for its first chunk. Retries (with backoff and the circuit breaker) apply only up
        to this point: once the client has been sent bytes, a retry could duplicate or reorder text, so later
        failures are reported to the caller instead. Returns (first_chunk, rest_of_stream, ms_to_first_chunk, attempts)."""
        async def first():
            agen = provider.stream(request, model).__aiter__()
            try:
                chunk = await agen.__anext__()
            except StopAsyncIteration:
                raise ProviderError(provider.name, "stream produced no output", kind=INVALID_RESPONSE, retryable=True) from None
            except BaseException:
                await agen.aclose()
                raise
            return chunk, agen
        (chunk, agen), ms, attempts = await self._run(provider, model, team, first)
        return chunk, agen, ms, attempts

    def record_stream_failure(self, provider: str) -> None:
        """A stream that broke after it had started: count it against the provider's health (429s excluded)."""
        br = self.breaker(provider)
        br.record_failure()
        self._set_state(provider, br)

    async def _run(self, provider: LLMProvider, model: str, team: str, op: Callable[[], Awaitable]) -> tuple:
        br = self.breaker(provider.name)
        last: ProviderError | None = None
        for attempt in range(1, self.cfg.max_attempts + 1):
            if not br.allow():
                self._set_state(provider.name, br)
                raise ProviderError(provider.name, "circuit open: provider temporarily disabled", kind=CIRCUIT_OPEN,
                                    retryable=True, retry_after=br.remaining_open_s() or None)
            start = time.perf_counter()
            try:
                result = await op()
            except ProviderError as exc:
                metrics.PROVIDER_ERRORS.labels(provider.name, exc.kind).inc()
                if not self.is_retryable(exc):
                    br.record_success()          # the provider answered; the request was the problem
                    self._set_state(provider.name, br)
                    raise
                if exc.kind == RATE_LIMIT:
                    br.record_neutral()      # Retry-After already tells callers when to come back
                else:
                    br.record_failure()
                self._set_state(provider.name, br)
                last = exc
                log.warning("provider_failure", extra={"fields": {
                    "team": team, "provider": provider.name, "model": model, "error_kind": exc.kind,
                    "attempt": attempt, "max_attempts": self.cfg.max_attempts, "circuit": br.state,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 2)}})
                if attempt == self.cfg.max_attempts or br.state == "open":
                    break
                delay = self._delay(attempt, exc)
                if delay is None:
                    break
                metrics.RETRIES.labels(provider.name, exc.kind).inc()
                log.info("provider_retry", extra={"fields": {
                    "team": team, "provider": provider.name, "model": model, "error_kind": exc.kind,
                    "attempt": attempt, "wait_s": round(delay, 3)}})
                await self.sleep(delay)
                continue
            br.record_success()
            self._set_state(provider.name, br)
            return result, (time.perf_counter() - start) * 1000, attempt
        assert last is not None
        raise last
