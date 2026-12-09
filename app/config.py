"""Settings (environment variables), model pricing (YAML) and logging setup."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Literal, Mapping

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .security.redact import redact_obj
from .workers import worker_count

# provider -> (API key env var, base URL env var, default base URL). Keys are read from the
# environment only and are never stored in Settings, logged, or returned to clients.
PROVIDER_ENDPOINTS = {
    "openai": ("OPENAI_API_KEY", "OPENAI_BASE_URL", "https://api.openai.com/v1"),
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1"),
    "groq": ("GROQ_API_KEY", "GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
    "gemini": ("GEMINI_API_KEY", "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
}


class MockSettings(BaseModel):
    mode: Literal["success", "timeout", "rate_limit", "failure", "bad_request"] = "success"
    latency_ms: float = 0.0
    latency_jitter_ms: float = 0.0
    error_rate: float = Field(default=0.0, ge=0, le=1)  # random failures on top of `mode`
    retry_after_s: float = 1.0
    seed: int | None = None
    stream_fail_after: int | None = Field(default=None, ge=0)  # fail a stream after N chunks (tests partial responses)
    latency_ms_by_model: dict[str, float] = Field(default_factory=dict)  # simulated per-model latency


class CacheSettings(BaseModel):
    enabled: bool = True
    semantic_enabled: bool = True
    redis_url: str = "redis://127.0.0.1:6379"
    redis_max_connections: int = Field(default=1000, ge=1)    # per Redis client (cache, limits, keys, routing stats); callers beyond it wait (app/redis_client.py)
    prefix: str = "llmgw"
    version: str = "v1"  # bump to invalidate every cached entry
    ttl_s: int = 3600
    semantic_threshold: float = Field(default=0.96, ge=0, le=1)  # raised from 0.92 after Phase 4 false-hit measurements
    max_temperature: float = 0.3  # requests above this (or without temperature) are not cached
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # The embedder encodes on ONE thread and encodes together the questions that arrive while it is busy (app/cache/embeddings.py).
    embedding_threads: int = Field(default=1, ge=0)    # torch intra-op threads for the whole process; 0 = torch's own default
    embedding_max_batch: int = Field(default=32, ge=1)    # most questions encoded in one call
    # Second check of semantic hits, off by default (app/cache/verifier.py). A cross-encoder reads the new and the cached question together;
    # the hit is served only if it says "same question" with at least `verifier_threshold`.
    verifier_enabled: bool = False
    verifier_model: str = "cross-encoder/quora-distilroberta-base"
    verifier_revision: str = "f62e7a4b20b97195c2868e53ec59126df5eac743"   # pinned: the commit that was evaluated; "" = newest
    verifier_threshold: float = Field(default=0.5, ge=0, le=1)             # 0.5 is the model's own decision boundary
    verifier_timeout_ms: int = Field(default=400, ge=1)                    # queue time counts; a slower answer is a miss
    verifier_concurrency: int = Field(default=2, ge=1)                     # predictions running at once


class TeamPolicy(BaseModel):
    allowed_models: list[str] | None = None
    objective: Literal["cost", "latency"] | None = None   # legacy name; the scored engine reads it as the preset of that name
    forced_tier: Literal["cheap", "strong"] | None = None
    policy: str | None = None                             # scored engine: a built-in preset or a name under `policies:`


class PolicyWeights(BaseModel):
    """How much each factor counts in a model's utility. None = inherit. 0 switches a factor off."""
    model_config = ConfigDict(extra="forbid")
    quality: float | None = Field(default=None, ge=0)
    cost: float | None = Field(default=None, ge=0)
    latency: float | None = Field(default=None, ge=0)
    availability: float | None = Field(default=None, ge=0)


class PolicySpec(BaseModel):
    """A named routing policy for the scored engine. Every field is optional: anything left out is inherited from
    `extends` (a built-in preset or another policy) or, at the end of the chain, from the built-in defaults."""
    model_config = ConfigDict(extra="forbid")
    extends: str | None = None
    weights: PolicyWeights = Field(default_factory=PolicyWeights)
    # hard constraints: a model that violates one is not chosen (unless nothing else remains and `strict` is false)
    min_quality: float | dict[Literal["easy", "hard"], float] | None = None   # one number, or per complexity
    max_latency_ms: float | None = Field(default=None, gt=0)
    max_cost_usd: float | None = Field(default=None, gt=0)                     # expected cost of ONE request
    max_error_rate: float | None = Field(default=None, ge=0, le=1)            # recent failure rate
    latency_stat: Literal["p50", "p95"] | None = None
    cost_scale_usd: float | None = Field(default=None, gt=0)                   # cost at which the cost penalty is half-saturated
    latency_scale_ms: float | None = Field(default=None, gt=0)
    strict: bool | None = None                                                 # true: 503 instead of relaxing constraints


class RoutingConfig(BaseModel):
    engine: Literal["tiered", "scored"] = "tiered"   # tiered = classify -> tier -> cheapest/fastest; scored = decision engine
    classifier: Literal["rules", "ml"] = "rules"
    ml_model_path: Path = Path("router/artifacts/router.joblib")
    ml_min_confidence: float = Field(default=0.0, ge=0, le=1)
    default: TeamPolicy = TeamPolicy(objective="cost")
    teams: dict[str, TeamPolicy] = Field(default_factory=dict)
    policies: dict[str, PolicySpec] = Field(default_factory=dict)
    profiles_path: Path = Path("config/model_profiles.yaml")
    # Tiered engine: an easy question goes to a cheap-tier model only if that model is expected to cost LESS per answer than the cheapest strong-tier
    # model (real prices x expected output length); otherwise the strong model answers. False = trust the tier labels. The scored engine ignores it.
    require_saving: bool = True


class ReliabilitySettings(BaseModel):
    max_attempts: int = Field(default=3, ge=1)               # total tries per model (1 = no retries)
    backoff_base_s: float = 0.5                              # delay = base * 2^(attempt-1), capped, +-jitter
    backoff_max_s: float = 8.0
    backoff_jitter: float = Field(default=0.2, ge=0, le=1)
    max_retry_after_wait_s: float = 10.0                     # a longer Retry-After => stop retrying, fail over
    retryable_kinds: list[str] = Field(default_factory=lambda: ["rate_limit", "timeout", "unavailable", "invalid_response"])
    breaker_failure_threshold: int = Field(default=5, ge=1)  # consecutive retryable failures that open the circuit
    breaker_open_s: float = 30.0
    fallback_cross_tier: bool = False                        # allow cheap<->strong fallback (changes cost/quality)


class TeamLimits(BaseModel):
    """None = inherit from `default`; 0 = unlimited."""
    requests_per_minute: int | None = None
    burst_requests: int | None = None
    tokens_per_minute: int | None = None
    monthly_budget_usd: float | None = None


class LimitsConfig(BaseModel):
    default: TeamLimits = TeamLimits(requests_per_minute=60, tokens_per_minute=100_000, monthly_budget_usd=10.0)
    warn_at: list[float] = Field(default_factory=lambda: [0.5, 0.8, 0.95])
    default_output_tokens: int = 1024      # assumed output size when a request sets no max_tokens (reservations only)
    strict_teams: bool = False             # True: only teams listed below may call the gateway
    teams: dict[str, TeamLimits] = Field(default_factory=dict)


class Settings(BaseModel):
    default_model: str = "mock-strong"
    pricing_file: Path = Path("config/pricing.yaml")
    provider_timeout_s: float = 30.0
    log_level: str = "INFO"
    mock: MockSettings = MockSettings()
    cache: CacheSettings = CacheSettings()
    routing_enabled: bool = True
    limits_enabled: bool = True
    eval_summary: Path = Path("eval/reports/threshold_0.96/summary.json")  # the run at the current default threshold
    limits_config: Path = Path("config/limits.yaml")
    reliability: ReliabilitySettings = ReliabilitySettings()
    debug_headers: bool = False  # EVAL_DEBUG_HEADERS: expose X-Cache-Source-Id (evaluation only)
    gc_freeze: bool = True       # GC_FREEZE: once the ML models are loaded, move the startup heap out of the garbage collector's reach
    workers: int = Field(default=1, ge=1)   # WEB_CONCURRENCY: worker processes in this container (python -m app.serve starts them; app/workers.py)
    routing_config: Path = Path("config/routing.yaml")
    routing_stats_persist: bool = False      # ROUTING_STATS_PERSIST: keep routing statistics in Redis across restarts
    routing_stats_flush_s: float = 10.0      # at most one Redis write per this many seconds
    security_config: Path = Path("config/security.yaml")   # SECURITY_CONFIG: auth mode, request limits, audit log, team access
    quality_config: Path = Path("config/quality.yaml")     # QUALITY_CONFIG: judge model, sampling rates, token budget (off by default)


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env
    s = Settings()
    s.default_model = env.get("DEFAULT_MODEL", s.default_model)
    s.pricing_file = Path(env.get("PRICING_FILE", s.pricing_file))
    s.provider_timeout_s = float(env.get("PROVIDER_TIMEOUT_S", s.provider_timeout_s))
    s.log_level = env.get("LOG_LEVEL", s.log_level).upper()
    s.mock = MockSettings(
        mode=env.get("MOCK_MODE", "success"),  # type: ignore[arg-type]
        latency_ms=float(env.get("MOCK_LATENCY_MS", 0)),
        latency_jitter_ms=float(env.get("MOCK_LATENCY_JITTER_MS", 0)),
        error_rate=float(env.get("MOCK_ERROR_RATE", 0)),
        seed=int(env["MOCK_SEED"]) if env.get("MOCK_SEED") else None,
        stream_fail_after=int(env["MOCK_STREAM_FAIL_AFTER"]) if env.get("MOCK_STREAM_FAIL_AFTER") else None,
    )
    s.routing_enabled = env.get("ROUTING_ENABLED", "true").lower() in ("1", "true", "yes")
    s.debug_headers = env.get("EVAL_DEBUG_HEADERS", "false").lower() in ("1", "true", "yes")
    s.gc_freeze = env.get("GC_FREEZE", "true").lower() in ("1", "true", "yes")
    s.workers = worker_count(env)
    s.limits_enabled = env.get("LIMITS_ENABLED", "true").lower() in ("1", "true", "yes")
    s.eval_summary = Path(env.get("EVAL_SUMMARY_PATH", s.eval_summary))
    s.limits_config = Path(env.get("LIMITS_CONFIG", s.limits_config))
    rel = s.reliability
    rel.max_attempts = int(env.get("RETRY_MAX_ATTEMPTS", rel.max_attempts))
    rel.backoff_base_s = float(env.get("RETRY_BACKOFF_BASE_S", rel.backoff_base_s))
    rel.backoff_max_s = float(env.get("RETRY_BACKOFF_MAX_S", rel.backoff_max_s))
    rel.max_retry_after_wait_s = float(env.get("RETRY_MAX_AFTER_WAIT_S", rel.max_retry_after_wait_s))
    if env.get("RETRYABLE_KINDS"):
        rel.retryable_kinds = [k.strip() for k in env["RETRYABLE_KINDS"].split(",") if k.strip()]
    rel.breaker_failure_threshold = int(env.get("BREAKER_FAILURE_THRESHOLD", rel.breaker_failure_threshold))
    rel.breaker_open_s = float(env.get("BREAKER_OPEN_S", rel.breaker_open_s))
    rel.fallback_cross_tier = env.get("FALLBACK_CROSS_TIER", "false").lower() in ("1", "true", "yes")
    s.routing_config = Path(env.get("ROUTING_CONFIG", s.routing_config))
    s.routing_stats_persist = env.get("ROUTING_STATS_PERSIST", "false").lower() in ("1", "true", "yes")
    s.routing_stats_flush_s = float(env.get("ROUTING_STATS_FLUSH_S", s.routing_stats_flush_s))
    s.security_config = Path(env.get("SECURITY_CONFIG", s.security_config))
    s.quality_config = Path(env.get("QUALITY_CONFIG", s.quality_config))
    c = s.cache
    c.enabled = env.get("CACHE_ENABLED", "true").lower() in ("1", "true", "yes")
    c.semantic_enabled = env.get("SEMANTIC_CACHE_ENABLED", "true").lower() in ("1", "true", "yes")
    c.redis_url = env.get("REDIS_URL", c.redis_url)
    c.redis_max_connections = int(env.get("REDIS_MAX_CONNECTIONS", c.redis_max_connections))
    c.prefix = env.get("CACHE_PREFIX", c.prefix)
    c.version = env.get("CACHE_VERSION", c.version)
    c.ttl_s = int(env.get("CACHE_TTL_S", c.ttl_s))
    c.semantic_threshold = float(env.get("SEMANTIC_THRESHOLD", c.semantic_threshold))
    c.max_temperature = float(env.get("CACHE_MAX_TEMPERATURE", c.max_temperature))
    c.embedding_model = env.get("EMBEDDING_MODEL", c.embedding_model)
    c.embedding_threads = int(env.get("EMBEDDING_THREADS", c.embedding_threads))
    c.embedding_max_batch = int(env.get("EMBEDDING_MAX_BATCH", c.embedding_max_batch))
    c.verifier_enabled = env.get("CACHE_VERIFIER_ENABLED", "false").lower() in ("1", "true", "yes")
    c.verifier_model = env.get("CACHE_VERIFIER_MODEL", c.verifier_model)
    c.verifier_revision = env.get("CACHE_VERIFIER_REVISION", c.verifier_revision)
    c.verifier_threshold = float(env.get("CACHE_VERIFIER_THRESHOLD", c.verifier_threshold))
    c.verifier_timeout_ms = int(env.get("CACHE_VERIFIER_TIMEOUT_MS", c.verifier_timeout_ms))
    c.verifier_concurrency = int(env.get("CACHE_VERIFIER_CONCURRENCY", c.verifier_concurrency))
    # Environment values bypass the field constraints above, and a threshold below 0 would accept every candidate without saying so.
    if not 0.0 <= c.verifier_threshold <= 1.0:
        raise ValueError(f"CACHE_VERIFIER_THRESHOLD must be between 0 and 1, not {c.verifier_threshold}")
    if c.embedding_threads < 0 or c.embedding_max_batch < 1:
        raise ValueError("EMBEDDING_THREADS must be 0 or more and EMBEDDING_MAX_BATCH at least 1")
    if c.redis_max_connections < 1:
        raise ValueError("REDIS_MAX_CONNECTIONS must be at least 1")
    if c.verifier_timeout_ms < 1 or c.verifier_concurrency < 1:
        raise ValueError("CACHE_VERIFIER_TIMEOUT_MS and CACHE_VERIFIER_CONCURRENCY must be at least 1")
    return s


class ModelInfo(BaseModel):
    provider: str
    tier: Literal["cheap", "strong"] = "strong"
    input_per_1m: float
    output_per_1m: float
    simulated: bool = False


class Pricing(BaseModel):
    snapshot_date: str
    models: dict[str, ModelInfo]


def load_pricing(path: Path) -> Pricing:
    return Pricing.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


class _JsonFormatter(logging.Formatter):
    """One JSON object per line. Callers pass structured data via `extra={"fields": {...}}`.
    Every line passes through the redactor: a secret that reaches a log call by mistake is scrubbed here."""

    def format(self, record: logging.LogRecord) -> str:
        out = {"ts": self.formatTime(record), "level": record.levelname, "event": record.getMessage()}
        out.update(getattr(record, "fields", {}))
        return json.dumps(redact_obj(out), default=str)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(_JsonFormatter())
    root = logging.getLogger("gateway")
    root.handlers = [handler]
    root.setLevel(level)
    root.propagate = False


def load_routing(path: Path, env: Mapping[str, str] | None = None) -> RoutingConfig:
    env = os.environ if env is None else env
    p = Path(path)
    cfg = RoutingConfig.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.exists() else RoutingConfig()
    if env.get("ROUTING_CLASSIFIER"):
        cfg.classifier = env["ROUTING_CLASSIFIER"]  # type: ignore[assignment]
    if env.get("ROUTING_ENGINE"):
        if env["ROUTING_ENGINE"] not in ("tiered", "scored"):
            raise ValueError(f"ROUTING_ENGINE must be tiered or scored, not {env['ROUTING_ENGINE']!r}")
        cfg.engine = env["ROUTING_ENGINE"]  # type: ignore[assignment]
    if env.get("ROUTING_REQUIRE_SAVING"):
        value = env["ROUTING_REQUIRE_SAVING"].strip().lower()
        if value not in ("true", "false", "1", "0", "yes", "no"):
            raise ValueError(f"ROUTING_REQUIRE_SAVING must be true or false, not {env['ROUTING_REQUIRE_SAVING']!r}")
        cfg.require_saving = value in ("true", "1", "yes")
    if env.get("ROUTING_PROFILES"):
        cfg.profiles_path = Path(env["ROUTING_PROFILES"])
    return cfg


def load_limits(path: Path) -> LimitsConfig:
    p = Path(path)
    return LimitsConfig.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.exists() else LimitsConfig()
