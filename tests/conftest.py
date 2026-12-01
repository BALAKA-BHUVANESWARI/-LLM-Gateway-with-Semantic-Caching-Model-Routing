import os
import uuid

import pytest
import redis as sync_redis
import redis.asyncio as aioredis
from fastapi.testclient import TestClient

from app.cache.store import CacheService
from app.config import load_settings
from app.main import create_app
from tests.fakes import FakeEmbedder

BODY = {
    "model": "mock-cheap",
    "temperature": 0,
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
}
REDIS_URL = os.environ.get("REDIS_TEST_URL", "redis://127.0.0.1:6379")


@pytest.fixture
def make_client():
    """TestClient with caching OFF (Phase 1 behaviour); the mock provider needs no API key."""

    def _make(**env):
        env = {"PRICING_FILE": "config/pricing.yaml", "CACHE_ENABLED": "false", "LIMITS_ENABLED": "false",
               "RETRY_MAX_ATTEMPTS": "1", **env}
        return TestClient(create_app(settings=load_settings(env), env=env))

    return _make


@pytest.fixture
def make_cached_client():
    """TestClient wired to the REAL Redis Stack (docker compose up -d redis) with an isolated
    key prefix per test. Skipped when Redis is unreachable. Uses the fake embedder unless one is given."""
    try:
        sync_redis.from_url(REDIS_URL).ping()
    except Exception:
        pytest.skip("Redis Stack not reachable; run `docker compose up -d redis`")
    prefixes, services, clients = [], [], []

    def _make(embedder=None, **env):
        prefix = f"test-{uuid.uuid4().hex[:8]}"
        prefixes.append(prefix)
        env = {"PRICING_FILE": "config/pricing.yaml", "CACHE_PREFIX": prefix, "REDIS_URL": REDIS_URL,
               "LIMITS_ENABLED": "false", "RETRY_MAX_ATTEMPTS": "1", **env}
        settings = load_settings(env)
        cache = CacheService(aioredis.from_url(REDIS_URL), embedder or FakeEmbedder(), settings.cache)
        services.append(cache)
        # `with` keeps ONE event loop alive for the whole test (async Redis connections are loop-bound)
        client = TestClient(create_app(settings=settings, cache=cache, env=env)).__enter__()
        clients.append(client)
        return client

    yield _make

    for client in clients:
        client.__exit__(None, None, None)

    r = sync_redis.from_url(REDIS_URL)
    for prefix in prefixes:
        for key in list(r.scan_iter(f"{prefix}:*")) + list(r.scan_iter(f"{prefix}-limits:*")):
            r.delete(key)
        try:
            r.ft(f"{prefix}:idx").dropindex()
        except Exception:
            pass


@pytest.fixture
def make_limits_client(tmp_path):
    """TestClient with usage limits ON (real Redis), cache OFF. `limits_yaml` is written to a temp file."""
    try:
        sync_redis.from_url(REDIS_URL).ping()
    except Exception:
        pytest.skip("Redis Stack not reachable; run `docker compose up -d redis`")
    prefixes, clients = [], []

    def _make(limits_yaml: str, **env):
        prefix = f"test-{uuid.uuid4().hex[:8]}"
        prefixes.append(prefix)
        path = tmp_path / f"limits-{prefix}.yaml"
        path.write_text(limits_yaml)
        env = {"PRICING_FILE": "config/pricing.yaml", "CACHE_ENABLED": "false", "CACHE_PREFIX": prefix,
               "REDIS_URL": REDIS_URL, "LIMITS_ENABLED": "true", "LIMITS_CONFIG": str(path),
               "RETRY_MAX_ATTEMPTS": "1", **env}
        client = TestClient(create_app(settings=load_settings(env), env=env)).__enter__()
        clients.append(client)
        return client

    yield _make
    for client in clients:
        client.__exit__(None, None, None)
    r = sync_redis.from_url(REDIS_URL)
    for prefix in prefixes:
        for key in r.scan_iter(f"{prefix}-limits:*"):
            r.delete(key)
