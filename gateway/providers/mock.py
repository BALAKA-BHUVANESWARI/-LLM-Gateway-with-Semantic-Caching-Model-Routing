"""Mock provider: no network, no quota. Simulates success and failure modes."""
from __future__ import annotations

import asyncio
import random
import time

from ..config import MockSettings
from ..errors import BAD_REQUEST, RATE_LIMIT, TIMEOUT, UNAVAILABLE, ProviderError
from ..schemas import ChatCompletionRequest, text_of
from .base import Completion, HealthStatus, LLMProvider, estimate_tokens


class MockProvider(LLMProvider):
    name = "mock"

    def __init__(self, settings: MockSettings) -> None:
        super().__init__(model=settings.model, pricing=settings.pricing)
        self.settings = settings
        self._script = list(settings.script)
        self.calls = 0
        self._rng = random.Random(settings.seed)

    def _next_mode(self) -> str:
        if self._script:
            return self._script.pop(0)
        if self.settings.error_rate and self._rng.random() < self.settings.error_rate:
            return self.settings.error_mode
        return self.settings.mode

    async def _complete(self, request: ChatCompletionRequest, model: str) -> Completion:
        self.calls += 1
        s = self.settings
        mode = self._next_mode()
        delay = s.latency_ms + self._rng.uniform(0, s.latency_jitter_ms)
        if delay > 0:
            await asyncio.sleep(delay / 1000)

        if mode == "timeout":
            raise ProviderError(self.name, "simulated timeout", kind=TIMEOUT, retryable=True)
        if mode == "rate_limit":
            raise ProviderError(
                self.name,
                "simulated rate limit",
                kind=RATE_LIMIT,
                status_code=429,
                retryable=True,
                retry_after=s.retry_after_s,
            )
        if mode == "failure":
            raise ProviderError(
                self.name, "simulated provider failure", kind=UNAVAILABLE, status_code=503, retryable=True
            )
        if mode == "bad_request":
            raise ProviderError(
                self.name, "simulated bad request", kind=BAD_REQUEST, status_code=400, retryable=False
            )

        last = next((text_of(m.content) for m in reversed(request.messages) if m.role == "user"), "")
        content = f"Mock response to: {last[:200]}"
        prompt = sum(estimate_tokens(text_of(m.content)) for m in request.messages)
        completion = s.completion_tokens or estimate_tokens(content)
        if request.max_tokens and completion > request.max_tokens:
            completion = request.max_tokens
            return Completion(content, "length", prompt, completion)
        return Completion(content, "stop", prompt, completion)

    async def health_check(self) -> HealthStatus:
        start = time.perf_counter()
        bad = self.settings.mode in ("timeout", "failure", "rate_limit")
        return self._health(not bad, start, f"mode={self.settings.mode}")
