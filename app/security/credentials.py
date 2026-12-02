"""Reading secrets safely: from the environment or, preferably, from a file (Docker / Kubernetes secrets)."""
from __future__ import annotations

import secrets
from pathlib import Path
from typing import Mapping

from . import redact


class SecretError(RuntimeError):
    """A secret is missing, unreadable or too weak. The message never contains the secret itself."""


# Values people paste from tutorials. Refused for the admin key.
WEAK_VALUES = frozenset({"changeme", "change-me", "change_me", "password", "admin", "secret", "test", "example",
                         "your-admin-key", "your_admin_key", "replace-me", "replace_me", "default", "gateway"})
MIN_ADMIN_KEY_LENGTH = 32


def read_secret(env: Mapping[str, str], name: str) -> str | None:
    """`NAME_FILE` (a path) wins over `NAME`. A file is the better choice: it keeps the value out of `docker inspect`,
    `/proc/<pid>/environ` and shell history. Whitespace around the value is stripped (editors add a trailing newline).
    The value is registered so the logging layer scrubs it everywhere."""
    path = (env.get(f"{name}_FILE") or "").strip()
    if path:
        try:
            value = Path(path).read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise SecretError(f"{name}_FILE is set to {path!r} but that file cannot be read ({type(exc).__name__})") from None
    else:
        value = (env.get(name) or "").strip()
    if not value:
        return None
    redact.register(value)
    return value


def check_admin_key(value: str | None, name: str = "GATEWAY_ADMIN_KEY") -> str:
    """The admin key is the one credential that is not stored hashed in the key store, so it must be strong."""
    if not value:
        raise SecretError(f"{name} is required when AUTH_MODE=required. Generate one with:  "
                          f"python -c \"import secrets; print(secrets.token_urlsafe(32))\"")
    if value.lower() in WEAK_VALUES or len(set(value)) < 6:
        raise SecretError(f"{name} is a placeholder or too repetitive; use a random value")
    if len(value) < MIN_ADMIN_KEY_LENGTH:
        raise SecretError(f"{name} must be at least {MIN_ADMIN_KEY_LENGTH} characters (got {len(value)})")
    return value


def generate_secret(nbytes: int = 32) -> str:
    return secrets.token_urlsafe(nbytes)
