"""GC_FREEZE: once the models are loaded, the startup heap is collected one last time and frozen (its first full collection stopped the event loop for
about 450 ms under load), and the freeze is undone when the app stops. No Redis and no model: the embedder is a stub that only has to look loadable."""
import gc

import numpy as np
import pytest
import redis.asyncio as aioredis
from fastapi.testclient import TestClient

from app.cache.store import CacheService
from app.config import CacheSettings, Settings, load_settings
from app.main import create_app


class LoadableEmbedder:
    """What the startup code expects of the real embedder: not loaded until load() runs."""

    def __init__(self, loaded: bool = False) -> None:
        self.loaded, self.loads = loaded, 0

    def load(self) -> None:
        self.loads += 1
        self.loaded = True

    async def embed(self, text: str) -> np.ndarray:
        return np.zeros(4, dtype=np.float32)


class LoadableVerifier:
    def __init__(self, fail: bool = False) -> None:
        self.loaded, self.fail = False, fail

    def load(self) -> None:
        if self.fail:
            raise RuntimeError("model not available")
        self.loaded = True

    def close(self) -> None:
        pass


def make_app(embedder, verifier=None, **env):
    env = {"PRICING_FILE": "config/pricing.yaml", "LIMITS_ENABLED": "false", **env}
    redis = aioredis.from_url("redis://127.0.0.1:1", socket_connect_timeout=0.2, socket_timeout=0.2)       # nothing listens there: the cache fails open
    return create_app(settings=load_settings(env), cache=CacheService(redis, embedder, CacheSettings(), verifier), env=env)


@pytest.fixture
def recorded(monkeypatch):
    """Replace the three gc calls with recorders, so the test process's own heap is never really frozen."""
    calls: list[str] = []
    monkeypatch.setattr(gc, "collect", lambda *a, **k: calls.append("collect") or 0)
    monkeypatch.setattr(gc, "freeze", lambda: calls.append("freeze"))
    monkeypatch.setattr(gc, "unfreeze", lambda: calls.append("unfreeze"))
    return calls


def test_after_a_model_was_loaded_the_heap_is_collected_then_frozen_and_the_freeze_is_undone_at_shutdown(recorded):
    embedder = LoadableEmbedder()
    with TestClient(make_app(embedder)):
        assert embedder.loads == 1 and recorded == ["collect", "freeze"]           # before the first request is served
    assert recorded == ["collect", "freeze", "unfreeze"]


def test_nothing_is_frozen_when_it_is_switched_off(recorded):
    embedder = LoadableEmbedder()
    with TestClient(make_app(embedder, GC_FREEZE="false")):
        assert embedder.loads == 1
    assert recorded == []


def test_nothing_is_frozen_when_no_model_was_loaded_at_startup(recorded):
    with TestClient(make_app(LoadableEmbedder(loaded=True))):                     # already loaded (the evaluation, the other tests): no big heap to protect
        pass
    assert recorded == []


def test_a_verifier_model_loaded_at_startup_counts_too_and_one_that_failed_to_load_does_not(recorded):
    verifier = LoadableVerifier()
    with TestClient(make_app(LoadableEmbedder(loaded=True), verifier)):
        assert verifier.loaded and recorded == ["collect", "freeze"]
    assert recorded == ["collect", "freeze", "unfreeze"]
    recorded.clear()
    with TestClient(make_app(LoadableEmbedder(loaded=True), LoadableVerifier(fail=True))):        # the app stays up without it, and has loaded nothing
        pass
    assert recorded == []


def test_without_a_cache_there_is_nothing_to_freeze(recorded):
    env = {"PRICING_FILE": "config/pricing.yaml", "CACHE_ENABLED": "false", "LIMITS_ENABLED": "false"}
    with TestClient(create_app(settings=load_settings(env), env=env)):
        pass
    assert recorded == []


def test_the_freeze_is_real_and_gone_again_after_shutdown():
    before = gc.get_freeze_count()
    with TestClient(make_app(LoadableEmbedder())):
        assert gc.get_freeze_count() > before
    assert gc.get_freeze_count() == 0                  # gc.unfreeze() is global: the collector is back to normal, whoever froze what before


@pytest.mark.parametrize("value,expected", [(None, True), ("true", True), ("1", True), ("yes", True), ("false", False), ("0", False), ("no", False)])
def test_the_setting_is_on_by_default_and_read_from_the_environment(value, expected):
    assert load_settings({} if value is None else {"GC_FREEZE": value}).gc_freeze is expected
    assert Settings().gc_freeze is True                                         # also for code that builds the settings without the environment


def test_compose_turns_it_on_like_the_code_does_and_env_example_only_comments_it():
    from pathlib import Path

    import yaml

    env = yaml.safe_load(Path("docker-compose.yml").read_text())["services"]["app"]["environment"]
    assert env["GC_FREEZE"].endswith(":-true}") and load_settings({}).gc_freeze is True
    assert not [line for line in Path(".env.example").read_text().splitlines() if line.startswith("GC_FREEZE")]
