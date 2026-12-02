"""Replay a workload through the REAL gateway (in-process ASGI) in one of four modes.

    baseline      strong model, no cache, no routing
    cache_only    strong model + exact/semantic cache
    router_only   routing, no cache
    cache_router  routing + cache

Requests are sent sequentially in a fixed order, so cache behaviour is reproducible.
"""
from __future__ import annotations

import asyncio
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx
import redis.asyncio as aioredis

from app.cache.policy import request_fingerprint
from app.cache.store import CacheService
from app.config import load_pricing, load_settings
from app.main import create_app
from app.providers import build_providers
from app.schemas.chat import ChatCompletionRequest
from app.services.cost import calculate_cost

MODES = {  # mode -> (routing enabled, cache enabled)
    "baseline": (False, False),
    "cache_only": (False, True),
    "router_only": (True, False),
    "cache_router": (True, True),
}
MAX_RETRIES_429 = 8


@dataclass
class RunConfig:
    provider: str = "mock"                      # "mock" (simulated) or "real" (uses API keys from the environment)
    strong_model: str = "mock-strong"           # the baseline / cache-only model
    threshold: float = 0.96
    redis_url: str = "redis://127.0.0.1:6379"
    mock_latency_ms: dict[str, float] = field(default_factory=lambda: {"mock-cheap": 50.0, "mock-strong": 150.0})
    embedder: Any = None                        # shared across modes so the model loads once
    max_tokens: int = 512
    extra_env: dict[str, str] = field(default_factory=dict)


@dataclass
class Record:
    item_id: str
    kind: str
    group: str
    expect: str
    router_label: str | None
    mode: str
    phase: str                    # "cold" | "warm"
    status: int
    cache: str = ""               # MISS | HIT-EXACT | HIT-SEMANTIC
    model: str = ""
    routing: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0         # what this request cost (0 for cache hits)
    input_cost_usd: float = 0.0
    output_cost_usd: float = 0.0
    simulated: bool = False
    similarity: float | None = None
    source_group: str | None = None   # group of the request a cache hit was served from
    wrong_hit: bool = False           # cache hit served from a request in a DIFFERENT group (false hit)
    retries: int = 0
    answer: str = ""
    error: str = ""


def fingerprint_groups(items: list[dict]) -> dict[str, str]:
    """request fingerprint -> group, from ground truth. Identical conversations must share a group."""
    out: dict[str, str] = {}
    for it in items:
        fp = request_fingerprint(ChatCompletionRequest(messages=it["messages"]))
        if out.setdefault(fp, it["group"]) != it["group"]:
            raise ValueError(f"identical requests with different groups: {it['id']}")
    return out


def build_app(mode: str, cfg: RunConfig):
    routing, use_cache = MODES[mode]
    prefix = f"eval-{mode}-{uuid.uuid4().hex[:6]}"
    env = {
        "PRICING_FILE": "config/pricing.yaml", "ROUTING_ENABLED": str(routing).lower(),
        "DEFAULT_MODEL": cfg.strong_model, "CACHE_ENABLED": "false", "EVAL_DEBUG_HEADERS": "true",
        "CACHE_PREFIX": prefix, "SEMANTIC_THRESHOLD": str(cfg.threshold), "REDIS_URL": cfg.redis_url,
        "LOG_LEVEL": "WARNING", "LIMITS_ENABLED": "false",
        "AUTH_MODE": "off", "AUDIT_ENABLED": "false",    # an in-process harness nobody can reach: no keys to send, no audit file to pollute
        **cfg.extra_env,
    }
    for key in ("ROUTING_CONFIG", "PROVIDER_TIMEOUT_S", "RETRY_MAX_ATTEMPTS", "BREAKER_FAILURE_THRESHOLD"):
        if os.environ.get(key):            # honour your .env: personal model allow-list, timeouts, retries
            env.setdefault(key, os.environ[key])
    settings = load_settings(env)
    if cfg.provider == "mock":
        settings.mock.latency_ms_by_model = dict(cfg.mock_latency_ms)
        providers = build_providers(settings, {})                    # mock only
    else:
        providers = build_providers(settings, {**os.environ})        # real keys from the environment
    cache = None
    if use_cache:
        cache = CacheService(aioredis.from_url(cfg.redis_url), cfg.embedder, settings.cache)
    return create_app(settings=settings, providers=providers, cache=cache, env=env), cache, prefix


async def _send(client: httpx.AsyncClient, item: dict, cfg: RunConfig):
    body = {"messages": item["messages"], "temperature": 0, "max_tokens": cfg.max_tokens}
    retries = 0
    while True:
        t0 = time.perf_counter()
        r = await client.post("/v1/chat/completions", json=body, headers={"X-Team-Id": "eval"})
        latency_ms = (time.perf_counter() - t0) * 1000
        if r.status_code in (429, 503) and "retry-after" in r.headers and retries < MAX_RETRIES_429 and cfg.provider == "real":
            retries += 1                                            # client-side wait; excluded from latency
            wait = min(float(r.headers.get("retry-after", 2)), 900)
            if wait > 120:                                          # a long wait usually means a DAILY limit: say so, do not poll silently
                print(f"  provider asks to wait {wait / 60:.1f} min (likely a daily token/request limit); waiting...", flush=True)
            await asyncio.sleep(wait)
            continue
        return r, latency_ms, retries


async def run_mode(mode: str, items: list[dict], cfg: RunConfig, passes: tuple[str, ...] | None = None) -> dict[str, list[Record]]:
    routing, use_cache = MODES[mode]
    passes = passes or (("cold", "warm") if use_cache else ("cold",))
    app, cache, prefix = build_app(mode, cfg)
    pricing = load_pricing("config/pricing.yaml")
    fp_group = fingerprint_groups(items)
    results: dict[str, list[Record]] = {}
    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway", timeout=180) as client:
                for phase in passes:
                    recs = []
                    started = time.perf_counter()
                    for n, it in enumerate(items, 1):
                        if n % 10 == 0 or n == len(items):   # progress: real runs can take a long time
                            print(f"  [{mode}/{phase}] {n}/{len(items)} requests, {(time.perf_counter() - started) / 60:.1f} min", flush=True)
                        r, latency_ms, retries = await _send(client, it, cfg)
                        rec = Record(it["id"], it["kind"], it["group"], it["expect"], it["router_label"], mode, phase,
                                     r.status_code, latency_ms=round(latency_ms, 3), retries=retries)
                        if r.status_code == 200:
                            d, h = r.json(), r.headers
                            rec.cache, rec.model, rec.routing = h["x-cache"], h["x-model-used"], h.get("x-routing-decision", "")
                            rec.prompt_tokens, rec.completion_tokens = d["usage"]["prompt_tokens"], d["usage"]["completion_tokens"]
                            rec.cost_usd = float(h["x-estimated-cost-usd"])
                            rec.simulated = h["x-cost-type"] == "simulated"
                            rec.answer = d["choices"][0]["message"]["content"]
                            rec.similarity = float(h["x-cache-similarity"]) if "x-cache-similarity" in h else None
                            if rec.cache == "MISS":
                                c = calculate_cost(pricing.models[rec.model], rec.prompt_tokens, rec.completion_tokens)
                                rec.input_cost_usd, rec.output_cost_usd = c.input_usd, c.output_usd
                            else:
                                rec.source_group = fp_group.get(h.get("x-cache-source-id", ""))
                                rec.wrong_hit = rec.source_group != it["group"]
                        else:
                            rec.error = r.json().get("error", {}).get("code", str(r.status_code))
                        recs.append(rec)
                    results[phase] = recs
    finally:
        if cache is not None:
            r = aioredis.from_url(cfg.redis_url)
            async for key in r.scan_iter(match=f"{prefix}:*", count=500):
                await r.delete(key)
            try:
                await r.ft(f"{prefix}:idx").dropindex()
            except Exception:
                pass
            await r.aclose()
    return results


def to_dicts(records: list[Record]) -> list[dict]:
    return [asdict(r) for r in records]
