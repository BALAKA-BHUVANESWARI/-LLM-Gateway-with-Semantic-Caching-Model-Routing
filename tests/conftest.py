import os
import uuid

import pytest
import redis as sync_redis
import redis.asyncio as aioredis
from fastapi.testclient import TestClient

from app.cache.store import CacheService
from app.config import load_settings
from app.main import create_app
from app.security.keys import MemoryKeyStore
from tests.fakes import FakeEmbedder

BODY = {
    "model": "mock-cheap",
    "temperature": 0,
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
}
REDIS_URL = os.environ.get("REDIS_TEST_URL", "redis://127.0.0.1:6379")
ADMIN_KEY = "k9Zr2xLq8vTn4bWc7yHd1sPf6gJm3aEu0XoQ5iBt"   # a made-up value used only by tests (40 characters)


def bearer(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"}


def mint(client, team: str, role: str = "member", *, by: str = ADMIN_KEY, **extra) -> str:
    """Create an API key through the real endpoint and return the token."""
    r = client.post("/v1/keys", json={"team": team, "role": role, **extra}, headers=bearer(by))
    assert r.status_code == 201, r.text
    return r.json()["key"]


@pytest.fixture
def make_client():
    """TestClient with caching OFF (Phase 1 behaviour); the mock provider needs no API key."""

    def _make(**env):
        env = {"PRICING_FILE": "config/pricing.yaml", "CACHE_ENABLED": "false", "LIMITS_ENABLED": "false",
               "RETRY_MAX_ATTEMPTS": "1", **env}
        return TestClient(create_app(settings=load_settings(env), env=env))

    return _make


@pytest.fixture
def make_secure_client(tmp_path):
    """TestClient with AUTH_MODE=required, an in-memory key store and no Redis. `security_yaml` / `routing_yaml` are written
    to temp files. Returns the client; mint keys with `mint(client, team, role)` (the admin key is ADMIN_KEY)."""
    counter = [0]

    def _make(security_yaml: str | None = None, routing_yaml: str | None = None, store=None, audit=None, peer: str | None = None, **env):
        counter[0] += 1
        env = {"PRICING_FILE": "config/pricing.yaml", "CACHE_ENABLED": "false", "LIMITS_ENABLED": "false",
               "RETRY_MAX_ATTEMPTS": "1", "AUTH_MODE": "required", "GATEWAY_ADMIN_KEY": ADMIN_KEY, **env}
        if security_yaml is not None:
            path = tmp_path / f"security-{counter[0]}.yaml"
            path.write_text(security_yaml)
            env["SECURITY_CONFIG"] = str(path)
        if routing_yaml is not None:
            path = tmp_path / f"routing-{counter[0]}.yaml"
            path.write_text(routing_yaml)
            env["ROUTING_CONFIG"] = str(path)
        app = create_app(settings=load_settings(env), env=env, key_store=store or MemoryKeyStore(), audit=audit)
        return TestClient(app, client=(peer, 50000)) if peer else TestClient(app)      # `peer`: the TCP address the app sees

    return _make


@pytest.fixture
def make_secure_redis_client(tmp_path):
    """AUTH_MODE=required against the REAL Redis Stack: the key store, the audit streams, the cache and the usage limits all
    live under one isolated prefix per test. `prefix=` starts another gateway on the SAME Redis (a restart); stop the first
    with `make_secure_redis_client.stop(client)`. Skipped when Redis is unreachable."""
    try:
        sync_redis.from_url(REDIS_URL).ping()
    except Exception:
        pytest.skip("Redis Stack not reachable; run `docker compose up -d redis`")
    prefixes, clients = [], []

    def _make(*, prefix: str | None = None, security_yaml: str | None = None, limits_yaml: str | None = None, **env):
        prefix = prefix or f"test-{uuid.uuid4().hex[:8]}"
        if prefix not in prefixes:
            prefixes.append(prefix)
        env = {"PRICING_FILE": "config/pricing.yaml", "CACHE_PREFIX": prefix, "REDIS_URL": REDIS_URL, "RETRY_MAX_ATTEMPTS": "1",
               "AUTH_MODE": "required", "GATEWAY_ADMIN_KEY": ADMIN_KEY, "AUDIT_REDIS_STREAM": "true", "LIMITS_ENABLED": "false", **env}
        if security_yaml is not None:
            path = tmp_path / f"security-{prefix}.yaml"
            path.write_text(security_yaml)
            env["SECURITY_CONFIG"] = str(path)
        if limits_yaml is not None:
            path = tmp_path / f"limits-{prefix}.yaml"
            path.write_text(limits_yaml)
            env.update(LIMITS_ENABLED="true", LIMITS_CONFIG=str(path))
        settings = load_settings(env)
        cache = CacheService(aioredis.from_url(REDIS_URL), FakeEmbedder(), settings.cache)
        # `with` keeps ONE event loop alive for the whole test (async Redis connections are loop-bound)
        client = TestClient(create_app(settings=settings, cache=cache, env=env)).__enter__()
        client.prefix = prefix
        clients.append(client)
        return client

    _make.stop = lambda client: client.__exit__(None, None, None)      # closing twice is harmless
    yield _make

    for client in clients:
        client.__exit__(None, None, None)
    r = sync_redis.from_url(REDIS_URL)
    for prefix in prefixes:
        for pattern in (f"{prefix}:*", f"{prefix}-limits:*", f"{prefix}-auth:*", f"{prefix}-audit:*", f"{prefix}-routing:*"):
            for key in list(r.scan_iter(pattern)):
                r.delete(key)
        try:
            r.ft(f"{prefix}:idx").dropindex()
        except Exception:
            pass


@pytest.fixture
def make_cached_client():
    """TestClient wired to the REAL Redis Stack (docker compose up -d redis) with an isolated
    key prefix per test. Skipped when Redis is unreachable. Uses the fake embedder unless one is given."""
    try:
        sync_redis.from_url(REDIS_URL).ping()
    except Exception:
        pytest.skip("Redis Stack not reachable; run `docker compose up -d redis`")
    prefixes, services, clients = [], [], []

    def _make(embedder=None, verifier=None, **env):
        prefix = f"test-{uuid.uuid4().hex[:8]}"
        prefixes.append(prefix)
        env = {"PRICING_FILE": "config/pricing.yaml", "CACHE_PREFIX": prefix, "REDIS_URL": REDIS_URL,
               "LIMITS_ENABLED": "false", "RETRY_MAX_ATTEMPTS": "1", **env}
        settings = load_settings(env)
        cache = CacheService(aioredis.from_url(REDIS_URL), embedder or FakeEmbedder(), settings.cache, verifier)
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
