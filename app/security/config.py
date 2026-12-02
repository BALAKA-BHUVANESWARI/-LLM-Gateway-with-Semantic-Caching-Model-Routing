"""Security configuration: config/security.yaml plus a few environment overrides. Secrets are NOT configuration:
the admin key, the key pepper and the metrics token come from the environment or a *_FILE (see credentials.py)."""
from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


def _yaml_off(value, field: str, allowed: str):
    """YAML 1.1 reads an unquoted `off` as the boolean False (and `on` as True), and `mode: off` is exactly what people
    write. False means the word "off"; True is ambiguous, so it is refused with a message that says what to write."""
    if value is False:
        return "off"
    if value is True:
        raise ValueError(f"{field} must be {allowed} (quote the word if you meant a string)")
    return value


class AuthConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["off", "required"] = "off"          # off: X-Team-Id is trusted (local use). required: every /v1 call needs a key.
    max_failed_attempts: int = Field(default=10, ge=1)  # wrong keys from one address inside `failed_window_s` ...
    failed_window_s: float = Field(default=300, gt=0)
    lockout_s: float = Field(default=300, gt=0)         # ... lock that address out (HTTP 429) for this long
    trusted_proxies: list[str] = Field(default_factory=list)   # CIDRs whose X-Forwarded-For is believed; empty = never
    default_key_ttl_days: float | None = Field(default=None, gt=0)   # expiry given to new keys that ask for none

    @field_validator("mode", mode="before")
    @classmethod
    def _mode(cls, v):
        return _yaml_off(v, "auth.mode", "'off' or 'required'")

    @field_validator("trusted_proxies")
    @classmethod
    def _cidrs(cls, v: list[str]) -> list[str]:
        for item in v:
            ipaddress.ip_network(item, strict=False)   # raises ValueError -> a clear startup error
        return v


class RequestLimits(BaseModel):
    """Abuse protection that applies to every caller, authenticated or not."""
    model_config = ConfigDict(extra="forbid")
    max_body_bytes: int = Field(default=1_048_576, ge=1024)   # HTTP 413 above this (checked while the body streams in)
    max_messages: int = Field(default=200, ge=1)
    max_message_chars: int = Field(default=100_000, ge=1)
    max_total_chars: int = Field(default=400_000, ge=1)       # all message text together
    max_tool_schema_chars: int = Field(default=50_000, ge=0)  # all tool definitions together
    max_stop_sequences: int = Field(default=4, ge=0)
    max_tokens: int = Field(default=8192, ge=1)               # ceiling for a request's max_tokens (teams may lower it)


class TeamAccess(BaseModel):
    """What a team may do. A field left out inherits from `default`. Which MODELS a team may use is the `allowed_models`
    list in config/routing.yaml (it gates routing and explicit model requests alike)."""
    model_config = ConfigDict(extra="forbid")
    allow_streaming: bool | None = None
    allow_tools: bool | None = None
    max_tokens: int | None = Field(default=None, ge=1)


class AuditConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    requests: Literal["all", "denied", "off"] = "all"   # which API calls get an event: all, only refused/failed ones, or none (security events are always kept)
    path: str = ""                                      # append-only JSONL file with a hash chain; "" = no file
    max_file_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    max_files: int = Field(default=5, ge=0)             # rotated files kept next to the live one
    redis_stream: bool = False                          # keep events in Redis streams so they survive restarts and can be queried
    stream_maxlen: int = Field(default=10_000, ge=100)  # events kept per team stream (approximate)
    memory_events: int = Field(default=2000, ge=10)     # in-process ring used when Redis is off

    @field_validator("requests", mode="before")
    @classmethod
    def _requests(cls, v):
        return _yaml_off(v, "audit.requests", "'all', 'denied' or 'off'")


@dataclass(frozen=True)
class ResolvedAccess:
    allow_streaming: bool
    allow_tools: bool
    max_tokens: int


class SecurityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    auth: AuthConfig = Field(default_factory=AuthConfig)
    request: RequestLimits = Field(default_factory=RequestLimits)
    audit: AuditConfig = Field(default_factory=AuditConfig)
    default: TeamAccess = Field(default_factory=lambda: TeamAccess(allow_streaming=True, allow_tools=True))
    teams: dict[str, TeamAccess] = Field(default_factory=dict)

    def access_for(self, team: str) -> ResolvedAccess:
        d, t = self.default, self.teams.get(team, TeamAccess())

        def pick(name, fallback):
            v = getattr(t, name)
            if v is None:
                v = getattr(d, name)
            return fallback if v is None else v

        return ResolvedAccess(
            allow_streaming=pick("allow_streaming", True), allow_tools=pick("allow_tools", True),
            max_tokens=min(pick("max_tokens", self.request.max_tokens), self.request.max_tokens))

    def trusted_networks(self) -> list:
        return [ipaddress.ip_network(c, strict=False) for c in self.auth.trusted_proxies]


def _flag(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on")


def load_security(path: Path, env: Mapping[str, str] | None = None) -> SecurityConfig:
    env = os.environ if env is None else env
    p = Path(path)
    cfg = SecurityConfig.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.exists() else SecurityConfig()
    if env.get("AUTH_MODE"):
        mode = env["AUTH_MODE"].strip().lower()
        if mode not in ("off", "required"):
            raise ValueError(f"AUTH_MODE must be off or required, not {env['AUTH_MODE']!r}")
        cfg.auth.mode = mode  # type: ignore[assignment]
    if env.get("TRUSTED_PROXIES"):
        cfg.auth.trusted_proxies = AuthConfig(trusted_proxies=[c.strip() for c in env["TRUSTED_PROXIES"].split(",") if c.strip()]).trusted_proxies
    if env.get("AUDIT_ENABLED"):
        cfg.audit.enabled = _flag(env["AUDIT_ENABLED"])
    if env.get("AUDIT_LOG_PATH") is not None and env.get("AUDIT_LOG_PATH") != "":
        cfg.audit.path = env["AUDIT_LOG_PATH"]
    if env.get("AUDIT_REDIS_STREAM"):
        cfg.audit.redis_stream = _flag(env["AUDIT_REDIS_STREAM"])
    return cfg
