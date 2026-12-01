"""Provider error model and HTTP error classification."""
from __future__ import annotations

import email.utils
import json
import re
import time
from typing import Mapping

# kinds
RATE_LIMIT = "rate_limit"
TIMEOUT = "timeout"
UNAVAILABLE = "unavailable"
INVALID_RESPONSE = "invalid_response"
AUTH = "auth"
BAD_REQUEST = "bad_request"


class ProviderError(Exception):
    """An error from a provider. `retryable` decides whether fallback/retry is allowed."""

    def __init__(
        self,
        provider: str,
        message: str,
        *,
        kind: str = UNAVAILABLE,
        status_code: int | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.message = message
        self.kind = kind
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after = retry_after


class RoutingError(ValueError):
    """The request cannot be routed (e.g. pinned provider is not configured)."""


class AllProvidersFailed(Exception):
    def __init__(self, errors: list[ProviderError], attempts: list) -> None:
        super().__init__("all providers failed" if errors else "no providers available")
        self.errors = errors
        self.attempts = attempts

    @property
    def retry_after(self) -> float | None:
        values = [e.retry_after for e in self.errors if e.retry_after is not None]
        return min(values) if values else None

    @property
    def http_status(self) -> int:
        if not self.errors:
            return 503
        kinds = {e.kind for e in self.errors}
        if kinds == {RATE_LIMIT}:
            return 429
        if kinds == {TIMEOUT}:
            return 504
        return 502


def parse_retry_after(headers: Mapping[str, str], body_text: str = "") -> float | None:
    """Retry-After header (seconds or HTTP date), or Gemini's body `retryDelay`."""
    value = headers.get("retry-after")
    if value:
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                dt = email.utils.parsedate_to_datetime(value)
                return max(0.0, dt.timestamp() - time.time())
            except (TypeError, ValueError):
                pass
    match = re.search(r'"retryDelay"\s*:\s*"([\d.]+)s"', body_text or "")
    return float(match.group(1)) if match else None


def _extract_message(body_text: str) -> str | None:
    try:
        err = json.loads(body_text).get("error")
    except (ValueError, AttributeError):
        return None
    if isinstance(err, dict):
        return err.get("message")
    return err if isinstance(err, str) else None


def error_from_http(
    provider: str, status: int, headers: Mapping[str, str], body_text: str
) -> ProviderError:
    message = _extract_message(body_text) or f"HTTP {status}"
    retry_after = parse_retry_after(headers, body_text)
    common = dict(status_code=status, retry_after=retry_after)
    if status == 429:
        return ProviderError(provider, message, kind=RATE_LIMIT, retryable=True, **common)
    if status == 408:
        return ProviderError(provider, message, kind=TIMEOUT, retryable=True, **common)
    if status >= 500:
        return ProviderError(provider, message, kind=UNAVAILABLE, retryable=True, **common)
    if status in (401, 403):
        return ProviderError(provider, message, kind=AUTH, retryable=False, **common)
    return ProviderError(provider, message, kind=BAD_REQUEST, retryable=False, **common)
