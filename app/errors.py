"""Error types and HTTP error classification."""
from __future__ import annotations

import email.utils
import json
import re
import time
from typing import Mapping

from .security.redact import redact

# provider error kinds
RATE_LIMIT = "rate_limit"
TIMEOUT = "timeout"
UNAVAILABLE = "unavailable"
INVALID_RESPONSE = "invalid_response"
AUTH = "auth"
BAD_REQUEST = "bad_request"
MODEL_UNAVAILABLE = "model_unavailable"  # provider says the model does not exist / is closed to us
CIRCUIT_OPEN = "circuit_open"  # raised locally when a provider's breaker is open


class ProviderError(Exception):
    """Raised by providers. `retryable` is used by Phase 5 retry/fallback logic."""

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
        message = redact(message)   # upstream text may echo part of an API key; it reaches logs and sometimes clients
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.message = message
        self.kind = kind
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after = retry_after


class GatewayError(Exception):
    """An error returned to the client as an OpenAI-style JSON error."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        error_type: str = "gateway_error",
        retry_after: float | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.error_type = error_type
        self.retry_after = retry_after
        self.headers = dict(headers) if headers else None   # e.g. WWW-Authenticate on a 401


def parse_retry_after(headers: Mapping[str, str], body_text: str = "") -> float | None:
    """Retry-After header (seconds or HTTP date), or Gemini's body `retryDelay`."""
    value = headers.get("retry-after")
    if value:
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                return max(0.0, email.utils.parsedate_to_datetime(value).timestamp() - time.time())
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
    common = dict(status_code=status, retry_after=parse_retry_after(headers, body_text))
    if status == 429:
        return ProviderError(provider, message, kind=RATE_LIMIT, retryable=True, **common)
    if status == 408:
        return ProviderError(provider, message, kind=TIMEOUT, retryable=True, **common)
    if status >= 500:  # includes Anthropic's 529 "overloaded"
        return ProviderError(provider, message, kind=UNAVAILABLE, retryable=True, **common)
    if status == 404:  # unknown or withdrawn model: not retryable, but another model may work
        return ProviderError(provider, message, kind=MODEL_UNAVAILABLE, retryable=False, **common)
    if status in (401, 403):
        return ProviderError(provider, message, kind=AUTH, retryable=False, **common)
    return ProviderError(provider, message, kind=BAD_REQUEST, retryable=False, **common)
