"""Scrub secrets from anything about to be logged, audited or shown to a client.

Two layers: the secret VALUES this process knows about (provider keys, the admin key, the key pepper; registered at
startup) and anything SHAPED like a credential (provider key prefixes, bearer tokens, `api_key=...` pairs). The code
should not put secrets in logs in the first place; this makes a mistake, or an upstream error message that echoes part
of a key, harmless. It has no imports from the rest of the app so any module may use it.
"""
from __future__ import annotations

import re
import threading
from typing import Any

REDACTED = "[REDACTED]"
_MIN_LEN = 8        # a shorter "secret" would also scrub ordinary words
_known: set[str] = set()
_lock = threading.Lock()


def register(value: str | None) -> None:
    """Remember a secret value so that it is scrubbed wherever it shows up."""
    if value and len(value) >= _MIN_LEN:
        with _lock:
            _known.add(value)


def forget_all() -> None:
    """Tests only: drop every registered value."""
    with _lock:
        _known.clear()


# Dict keys whose value is replaced outright, whatever it contains.
SENSITIVE_KEYS = frozenset({
    "authorization", "proxy-authorization", "api_key", "apikey", "api-key", "x-api-key", "x-goog-api-key",
    "password", "passwd", "secret", "client_secret", "cookie", "set-cookie", "bearer",
})

_KV = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|secret|password|x-api-key|x-goog-api-key)\b"
    r"(\s*[=:]\s*\"?|\"\s*:\s*\")[^\s&\",;}]{4,}")
_PATTERNS: list[tuple[re.Pattern, Any]] = [
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{20,}"), "Bearer " + REDACTED),
    (re.compile(r"\bllmgw_[0-9a-f]{6,}_[A-Za-z0-9_-]{16,}"), "llmgw_" + REDACTED),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), "sk-" + REDACTED),             # OpenAI, and sk-ant-... (Anthropic)
    (re.compile(r"\bgsk_[A-Za-z0-9]{16,}"), "gsk_" + REDACTED),             # Groq
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"), "AIza" + REDACTED),           # Google / Gemini
    (_KV, lambda m: m.group(1) + m.group(2) + REDACTED),
]


def redact(text: str) -> str:
    if not text:
        return text
    with _lock:
        known = sorted(_known, key=len, reverse=True)
    for secret in known:
        if secret in text:
            text = text.replace(secret, REDACTED)
    for pattern, repl in _PATTERNS:
        text = pattern.sub(repl, text)
    return text


def redact_obj(obj: Any) -> Any:
    """`redact` applied to every string in a nested dict / list; sensitive dict keys lose their value entirely."""
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {k: (REDACTED if isinstance(k, str) and k.lower() in SENSITIVE_KEYS else redact_obj(v)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact_obj(v) for v in obj]
    return obj
