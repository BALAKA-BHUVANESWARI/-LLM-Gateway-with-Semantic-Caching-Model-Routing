"""Common provider interface plus shared HTTP plumbing."""
from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx

from ..config import Pricing
from ..errors import (
    INVALID_RESPONSE,
    TIMEOUT,
    UNAVAILABLE,
    ProviderError,
    error_from_http,
)
from ..schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    GatewayInfo,
    ResponseMessage,
    Usage,
)


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


@dataclass
class Completion:
    """Provider-neutral result produced by each adapter."""

    content: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int


@dataclass
class HealthStatus:
    provider: str
    healthy: bool
    latency_ms: float | None = None
    detail: str = ""
    checked_at: str = ""


class LLMProvider(ABC):
    name: str = "base"

    def __init__(self, *, model: str, pricing: dict[str, Pricing] | None = None) -> None:
        self.default_model = model
        self.pricing = pricing or {}

    @abstractmethod
    async def _complete(self, request: ChatCompletionRequest, model: str) -> Completion: ...

    @abstractmethod
    async def health_check(self) -> HealthStatus: ...

    async def aclose(self) -> None:  # pragma: no cover - default no-op
        return None

    def estimate_cost(self, model: str, prompt: int, completion: int) -> float | None:
        price = self.pricing.get(model)
        if price is None:
            return None
        return (prompt * price.input_per_1m + completion * price.output_per_1m) / 1_000_000

    async def chat(
        self, request: ChatCompletionRequest, model: str | None = None
    ) -> ChatCompletionResponse:
        model = model or self.default_model
        start = time.perf_counter()
        result = await self._complete(request, model)
        latency_ms = (time.perf_counter() - start) * 1000
        return ChatCompletionResponse(
            model=model,
            choices=[
                Choice(
                    message=ResponseMessage(content=result.content),
                    finish_reason=result.finish_reason,
                )
            ],
            usage=Usage(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.prompt_tokens + result.completion_tokens,
            ),
            gateway=GatewayInfo(
                provider=self.name,
                model=model,
                latency_ms=round(latency_ms, 2),
                estimated_cost_usd=self.estimate_cost(
                    model, result.prompt_tokens, result.completion_tokens
                ),
            ),
        )

    def _health(self, healthy: bool, started: float, detail: str = "") -> HealthStatus:
        return HealthStatus(
            provider=self.name,
            healthy=healthy,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            detail=detail,
            checked_at=datetime.now(timezone.utc).isoformat(),
        )


class HTTPProvider(LLMProvider):
    """Async httpx-based provider. API key is injected, never read from files."""

    health_path = "/models"

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None,
        timeout_s: float = 30.0,
        pricing: dict[str, Pricing] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(model=model, pricing=pricing)
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.timeout_s = timeout_s
        self._client = client or httpx.AsyncClient(timeout=timeout_s)

    @abstractmethod
    def _auth_headers(self) -> dict[str, str]: ...

    async def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        headers = {**self._auth_headers(), **kwargs.pop("headers", {})}
        try:
            resp = await self._client.request(
                method,
                self.base_url + path,
                headers=headers,
                timeout=self.timeout_s,
                **kwargs,
            )
        except httpx.TimeoutException as exc:
            raise ProviderError(
                self.name, f"request timed out ({type(exc).__name__})", kind=TIMEOUT, retryable=True
            ) from None
        except httpx.TransportError as exc:
            raise ProviderError(
                self.name, f"connection error ({type(exc).__name__})", kind=UNAVAILABLE, retryable=True
            ) from None
        if resp.status_code >= 400:
            raise error_from_http(self.name, resp.status_code, resp.headers, resp.text)
        return resp

    def _json(self, resp: httpx.Response) -> dict:
        try:
            data = resp.json()
        except ValueError:
            raise ProviderError(
                self.name, "non-JSON response", kind=INVALID_RESPONSE, retryable=True
            ) from None
        if not isinstance(data, dict):
            raise ProviderError(self.name, "unexpected response shape", kind=INVALID_RESPONSE, retryable=True)
        return data

    async def health_check(self) -> HealthStatus:
        start = time.perf_counter()
        try:
            await self._request("GET", self.health_path)
        except ProviderError as exc:
            return self._health(False, start, f"{exc.kind}: {exc.message}")
        return self._health(True, start, "ok")

    async def aclose(self) -> None:
        await self._client.aclose()
