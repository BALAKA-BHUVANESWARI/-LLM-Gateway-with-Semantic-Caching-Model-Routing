"""Common provider interface plus shared httpx plumbing.

Each provider converts the gateway's request to its own API format and converts the reply
back into a neutral `Completion`. The gateway never sees provider-specific payloads.
"""
from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx

from ..errors import INVALID_RESPONSE, TIMEOUT, UNAVAILABLE, ProviderError, error_from_http
from ..schemas.chat import ChatCompletionRequest


def estimate_tokens(text: str) -> int:
    """Rough fallback (~4 chars/token) used only when a provider omits usage."""
    return max(1, math.ceil(len(text) / 4))


@dataclass
class Completion:
    content: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int


@dataclass
class HealthStatus:
    provider: str
    healthy: bool
    latency_ms: float
    detail: str = ""
    checked_at: str = ""


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    async def complete(self, request: ChatCompletionRequest, model: str) -> Completion: ...

    @abstractmethod
    async def health_check(self) -> HealthStatus: ...

    async def aclose(self) -> None:
        return None

    def _health(self, healthy: bool, started: float, detail: str = "") -> HealthStatus:
        return HealthStatus(
            provider=self.name,
            healthy=healthy,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            detail=detail,
            checked_at=datetime.now(timezone.utc).isoformat(),
        )


class HTTPProvider(LLMProvider):
    """Async httpx provider. The API key is injected by the factory from the environment."""

    health_path = "/models"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout_s: float = 30.0,
        name: str | None = None,
        client: httpx.AsyncClient | None = None,
        extra_body: dict | None = None,
    ) -> None:
        self.extra_body = extra_body or {}
        if name:
            self.name = name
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
                method, self.base_url + path, headers=headers, timeout=self.timeout_s, **kwargs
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
            data = None
        if not isinstance(data, dict):
            raise ProviderError(
                self.name, "unexpected response body", kind=INVALID_RESPONSE, retryable=True
            )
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
