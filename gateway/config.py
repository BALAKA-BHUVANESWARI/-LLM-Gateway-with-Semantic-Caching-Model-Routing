"""Configuration: config.yaml + environment overrides. API keys never live here."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Mapping

import yaml
from pydantic import BaseModel, Field

KNOWN_PROVIDERS = ("groq", "gemini", "mock")


class Pricing(BaseModel):
    input_per_1m: float = 0.0
    output_per_1m: float = 0.0


class HTTPProviderSettings(BaseModel):
    model: str
    base_url: str
    api_key_env: str
    timeout_s: float = 30.0
    pricing: dict[str, Pricing] = Field(default_factory=dict)


class MockSettings(BaseModel):
    model: str = "mock-1"
    mode: Literal["success", "timeout", "rate_limit", "failure", "bad_request"] = "success"
    latency_ms: float = 0.0
    latency_jitter_ms: float = 0.0
    retry_after_s: float | None = 1.0
    completion_tokens: int | None = None  # fixed simulated output size; None = derive from text
    script: list[str] = Field(default_factory=list)  # per-call modes consumed in order
    error_rate: float = 0.0  # fraction of calls that fail with `error_mode` (bulk evaluation)
    error_mode: Literal["timeout", "rate_limit", "failure", "bad_request"] = "failure"
    seed: int | None = None
    pricing: dict[str, Pricing] = Field(default_factory=dict)


class RoutingSettings(BaseModel):
    order: list[str] = Field(default_factory=lambda: ["groq", "gemini"])
    max_retry_wait_s: float = 5.0
    retry_rounds: int = 1
    default_cooldown_s: float = 30.0
    failure_cooldown_s: float = 5.0
    health_cache_ttl_s: float = 30.0


class ProvidersSettings(BaseModel):
    groq: HTTPProviderSettings = HTTPProviderSettings(
        model="llama-3.3-70b-versatile",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
    )
    gemini: HTTPProviderSettings = HTTPProviderSettings(
        model="gemini-2.5-flash",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        api_key_env="GEMINI_API_KEY",
    )
    mock: MockSettings = MockSettings()


class Settings(BaseModel):
    routing: RoutingSettings = RoutingSettings()
    providers: ProvidersSettings = ProvidersSettings()


def load_settings(path: str | Path | None = None, env: Mapping[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env
    path = Path(path or env.get("GATEWAY_CONFIG") or "config.yaml")
    data: dict = {}
    if path.exists():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    settings = Settings.model_validate(data)

    r, p = settings.routing, settings.providers
    if env.get("GATEWAY_PROVIDERS"):
        r.order = [x.strip().lower() for x in env["GATEWAY_PROVIDERS"].split(",") if x.strip()]
    if env.get("GATEWAY_MAX_RETRY_WAIT_S"):
        r.max_retry_wait_s = float(env["GATEWAY_MAX_RETRY_WAIT_S"])
    if env.get("GROQ_MODEL"):
        p.groq.model = env["GROQ_MODEL"]
    if env.get("GEMINI_MODEL"):
        p.gemini.model = env["GEMINI_MODEL"]
    if env.get("MOCK_MODE"):
        p.mock.mode = env["MOCK_MODE"]  # type: ignore[assignment]
    if env.get("MOCK_LATENCY_MS"):
        p.mock.latency_ms = float(env["MOCK_LATENCY_MS"])

    unknown = [n for n in r.order if n not in KNOWN_PROVIDERS]
    if unknown:
        raise ValueError(f"Unknown provider(s) in routing order: {unknown}; known: {KNOWN_PROVIDERS}")
    return settings
