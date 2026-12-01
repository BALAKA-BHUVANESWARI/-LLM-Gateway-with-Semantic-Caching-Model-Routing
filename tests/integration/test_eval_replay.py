"""Replay harness through the real gateway + real Redis, with the fake embedder (fast, deterministic)."""
import asyncio

import pytest
import redis as sync_redis

from eval.replay import MODES, RunConfig, run_mode
from tests.conftest import REDIS_URL
from tests.fakes import FakeEmbedder


@pytest.fixture(autouse=True)
def _need_redis():
    try:
        sync_redis.from_url(REDIS_URL).ping()
    except Exception:
        pytest.skip("Redis Stack not reachable")


def user(text):
    return [{"role": "user", "content": text}]


def item(i, kind, group, text, expect="none", label="easy", phase="first"):
    return {"id": f"{kind}-{i}", "kind": kind, "group": group, "phase": phase, "messages": user(text),
            "router_label": label, "reference": None, "expect": expect}


ITEMS = [
    item(1, "simple", "france", "What is the capital of France?"),
    item(2, "simple", "design", "Design a distributed rate limiter and explain the trade-offs in detail.", label="hard"),
    item(3, "repeat", "france", "What is the capital of France?", "equivalent", phase="follow"),
    item(4, "similar", "france", "Tell me the capital of France", "equivalent", phase="follow"),              # fake sim ~0.67
    item(5, "near_miss", "germany", "What is the capital of Germany?", "different", phase="follow"),          # fake sim ~0.83: WRONG match if served
    item(6, "simple", "weather", "What is the weather in Paris today?"),                                      # ineligible: never cached
    item(7, "repeat", "weather", "What is the weather in Paris today?", "equivalent", phase="follow"),
]


def run(mode, threshold=0.6, passes=None):
    cfg = RunConfig(threshold=threshold, redis_url=REDIS_URL, embedder=FakeEmbedder(),
                    mock_latency_ms={"mock-cheap": 0, "mock-strong": 0})
    return asyncio.run(run_mode(mode, ITEMS, cfg, passes))


def test_baseline_never_hits_and_always_uses_strong_model():
    recs = run("baseline")["cold"]
    assert all(r.cache == "MISS" and r.model == "mock-strong" for r in recs)
    assert set(run("baseline")) == {"cold"}                                  # no warm pass without a cache


def test_cache_only_hits_and_detects_the_false_hit():
    recs = {r.item_id: r for r in run("cache_only")["cold"]}
    assert recs["repeat-3"].cache == "HIT-EXACT" and not recs["repeat-3"].wrong_hit and recs["repeat-3"].cost_usd == 0
    assert recs["similar-4"].cache == "HIT-SEMANTIC" and not recs["similar-4"].wrong_hit
    bad = recs["near_miss-5"]                                                  # threshold 0.6 is too low for this pair
    assert bad.cache == "HIT-SEMANTIC" and bad.wrong_hit and bad.source_group == "france"
    assert recs["repeat-7"].cache == "MISS" and recs["simple-6"].cache == "MISS"   # time-sensitive: never cached


def test_higher_threshold_removes_the_false_hit():
    recs = {r.item_id: r for r in run("cache_only", threshold=0.9)["cold"]}
    assert recs["near_miss-5"].cache == "MISS" and not recs["near_miss-5"].wrong_hit


def test_warm_pass_serves_eligible_requests_from_cache():
    out = run("cache_only", threshold=0.9)
    warm = out["warm"]
    assert all(r.cache == "HIT-EXACT" for r in warm if r.item_id not in ("simple-6", "repeat-7"))
    assert sum(r.cost_usd for r in warm) < sum(r.cost_usd for r in out["cold"])


def test_router_only_routes_by_complexity_and_costs_less():
    base = run("baseline")["cold"]
    routed = {r.item_id: r for r in run("router_only")["cold"]}
    assert routed["simple-1"].model == "mock-cheap" and routed["simple-2"].model == "mock-strong"
    assert routed["simple-1"].routing == "rules:easy:auto"
    assert sum(r.cost_usd for r in routed.values()) < sum(r.cost_usd for r in base)


def test_cache_router_combines_both_and_cleans_up_redis():
    out = run("cache_router", threshold=0.9)
    cold = {r.item_id: r for r in out["cold"]}
    assert cold["repeat-3"].cache == "HIT-EXACT" and cold["simple-2"].model == "mock-strong"
    r = sync_redis.from_url(REDIS_URL)
    assert not list(r.scan_iter("eval-cache_router-*"))                        # harness leaves no keys behind


def test_all_four_modes_defined():
    assert set(MODES) == {"baseline", "cache_only", "router_only", "cache_router"}


def test_source_id_header_only_with_debug_flag(make_cached_client):
    body = {"model": "mock-cheap", "temperature": 0, "messages": user("What is an API?")}
    c = make_cached_client()
    c.post("/v1/chat/completions", json=body)
    assert "x-cache-source-id" not in c.post("/v1/chat/completions", json=body).headers
    d = make_cached_client(EVAL_DEBUG_HEADERS="true")
    d.post("/v1/chat/completions", json=body)
    hit = d.post("/v1/chat/completions", json=body)
    assert hit.headers["x-cache"] == "HIT-EXACT" and len(hit.headers["x-cache-source-id"]) == 16


def test_benchmark_honours_a_personal_routing_config(tmp_path, monkeypatch):
    from eval.replay import build_app
    cfg_file = tmp_path / "routing.yaml"
    cfg_file.write_text("default:\n  allowed_models: [mock-cheap]\n")
    monkeypatch.setenv("ROUTING_CONFIG", str(cfg_file))
    app, _, _ = build_app("router_only", RunConfig(embedder=FakeEmbedder()))
    assert app.state.gateway.router.cfg.default.allowed_models == ["mock-cheap"]   # not silently the shared default


def test_client_waits_out_retry_after_on_429_and_on_open_circuit_503(monkeypatch):
    import httpx
    from eval import replay

    waits = []

    async def fake_sleep(s):
        waits.append(s)

    monkeypatch.setattr(replay.asyncio, "sleep", fake_sleep)
    answers = iter([httpx.Response(429, headers={"retry-after": "7"}), httpx.Response(503, headers={"retry-after": "3"}),
                    httpx.Response(503), httpx.Response(200, json={"ok": 1})])
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: next(answers)), base_url="http://x")
    cfg = RunConfig(provider="real")
    item = {"messages": [{"role": "user", "content": "hi"}]}
    r, _, retries = asyncio.run(replay._send(client, item, cfg))
    assert r.status_code == 503 and retries == 2 and waits == [7.0, 3.0]    # a 503 WITHOUT Retry-After (e.g. misconfiguration) is not retried
