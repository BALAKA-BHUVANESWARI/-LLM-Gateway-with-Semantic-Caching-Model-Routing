"""The scored routing engine through the HTTP API (mock provider; Redis only for the persistence tests)."""
import os
import uuid

import pytest
import redis as sync_redis
from prometheus_client import REGISTRY

URL = "/v1/chat/completions"
EASY = "What is the capital of France?"
HARD = "Design a distributed rate limiter and explain the trade-offs in detail."
REDIS_URL = os.environ.get("REDIS_TEST_URL", "redis://127.0.0.1:6379")


def post(c, content=EASY, team="team-a", **body):
    return c.post(URL, json={"messages": [{"role": "user", "content": content}], **body}, headers={"X-Team-Id": team})


def explain(c, content=EASY, team="team-a"):
    return c.post("/v1/routing/explain", json={"messages": [{"role": "user", "content": content}]}, headers={"X-Team-Id": team})


def sample(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture
def routing_yaml(tmp_path):
    def _write(text):
        p = tmp_path / "routing.yaml"
        p.write_text(text)
        return str(p)
    return _write


# ---- decisions and headers -----------------------------------------------------------------------------------
def test_the_scored_engine_names_the_policy_that_decided(make_client):
    c = make_client(ROUTING_ENGINE="scored")
    easy, hard = post(c, EASY), post(c, HARD)
    assert (easy.headers["x-model-used"], easy.headers["x-routing-policy"]) == ("mock-cheap", "balanced")
    assert (hard.headers["x-model-used"], hard.headers["x-routing-policy"]) == ("mock-strong", "balanced")
    assert hard.headers["x-routing-decision"] == "rules:hard:auto"
    chosen = post(c, EASY, model="mock-cheap")
    assert "x-routing-policy" not in chosen.headers                  # the client picked the model: no policy decided


def test_the_tiered_engine_is_still_available_and_names_no_policy(make_client):
    c = make_client(ROUTING_ENGINE="tiered")
    r = post(c, HARD)
    assert r.headers["x-model-used"] == "mock-strong" and "x-routing-policy" not in r.headers
    assert explain(c).json()["engine"] == "tiered"


def test_a_team_can_have_its_own_policy(make_client, routing_yaml):
    cfg = routing_yaml("engine: scored\ndefault:\n  policy: cost\nteams:\n  vip:\n    policy: quality\n")
    c = make_client(ROUTING_CONFIG=cfg)
    vip, other = post(c, EASY, team="vip"), post(c, EASY, team="someone-else")
    assert (vip.headers["x-model-used"], vip.headers["x-routing-policy"]) == ("mock-strong", "quality")
    assert (other.headers["x-model-used"], other.headers["x-routing-policy"]) == ("mock-cheap", "cost")


def test_custom_policies_are_loaded_from_the_routing_file(make_client, routing_yaml):
    cfg = routing_yaml("engine: scored\npolicies:\n  thrifty:\n    extends: cost\n    min_quality: 0.5\ndefault:\n  policy: thrifty\n")
    r = post(make_client(ROUTING_CONFIG=cfg), HARD)
    assert r.headers["x-model-used"] == "mock-cheap" and r.headers["x-routing-policy"] == "thrifty"   # the lowered floor allows it


def test_a_bad_policy_name_or_engine_stops_the_gateway_at_startup(make_client, routing_yaml):
    with pytest.raises(ValueError, match="turbo"):
        make_client(ROUTING_CONFIG=routing_yaml("engine: scored\ndefault:\n  policy: turbo\n"))
    with pytest.raises(ValueError, match="turbo"):
        make_client(ROUTING_CONFIG=routing_yaml("engine: scored\nteams:\n  vip:\n    policy: turbo\n"))
    with pytest.raises(ValueError, match="ROUTING_ENGINE"):
        make_client(ROUTING_ENGINE="bogus")


def test_streamed_responses_carry_the_policy_header_and_feed_the_statistics(make_client):
    c = make_client()
    r = post(c, EASY, stream=True)
    assert r.status_code == 200 and r.headers["x-routing-policy"] == "balanced" and r.text.rstrip().endswith("[DONE]")
    assert c.get("/v1/routing/stats").json()["measured"]["mock-cheap"]["all"]["requests_ok"] == 1


# ---- what the engine learns ----------------------------------------------------------------------------------
def test_successful_requests_are_recorded_per_model_and_complexity(make_client):
    c = make_client()
    for _ in range(3):
        post(c, EASY)
    post(c, HARD)
    body = c.get("/v1/routing/stats").json()
    assert body["engine"] == "scored" and {"balanced", "cost", "latency", "quality"} <= set(body["policies"])
    cheap, strong = body["measured"]["mock-cheap"], body["measured"]["mock-strong"]
    assert cheap["all"]["requests_ok"] == cheap["easy"]["requests_ok"] == 3 and "hard" not in cheap
    assert strong["hard"]["requests_ok"] == 1 and cheap["all"]["latency_ms"]["samples"] == 3
    expected = body["expected"]["mock-cheap"]["easy"]
    assert expected["measured_requests"] == 3 and expected["sources"]["latency"] == "blend"
    assert body["expected"]["mock-strong"]["hard"]["measured_requests"] == 1


def test_retryable_failures_are_counted_but_bad_requests_are_not(make_client):
    c = make_client(MOCK_MODE="timeout")
    assert post(c, EASY).status_code >= 500
    s = c.get("/v1/routing/stats").json()["measured"]["mock-cheap"]["all"]
    assert s["failures"] == 1 and s["recent_error_rate"] > 0
    c2 = make_client(MOCK_MODE="bad_request")
    assert post(c2, EASY).status_code == 400
    assert c2.get("/v1/routing/stats").json()["measured"] == {}           # the caller's mistake says nothing about the model


def test_a_client_chosen_model_that_fails_still_counts_against_that_model(make_client):
    c = make_client(MOCK_MODE="timeout")
    post(c, EASY, model="mock-strong")
    measured = c.get("/v1/routing/stats").json()["measured"]
    assert measured["mock-strong"]["all"]["failures"] == 1 and set(measured["mock-strong"]) == {"all"}   # no complexity known


def test_routing_metrics_follow_decisions_and_measurements(make_client):
    c = make_client()
    d0 = sample("gateway_routing_policy_decisions_total", policy="balanced", model="mock-strong")
    post(c, HARD)
    assert sample("gateway_routing_policy_decisions_total", policy="balanced", model="mock-strong") == d0 + 1
    assert sample("gateway_routing_model_latency_ms", model="mock-strong") >= 0
    text = c.get("/metrics").text
    assert "gateway_routing_model_error_rate" in text and "gateway_routing_policy_decisions_total" in text


# ---- explain -------------------------------------------------------------------------------------------------
def test_explain_shows_every_candidate_and_changes_nothing(make_client):
    c = make_client()
    r = explain(c, HARD)
    assert r.status_code == 200
    body = r.json()
    assert body["decision"]["model"] == body["candidates"][0]["model"] == "mock-strong"
    assert body["rejected"][0]["model"] == "mock-cheap" and "min_quality" in body["rejected"][0]["violations"]
    assert body["classification"]["complexity"] == "hard" and body["policy"]["name"] == "balanced"
    assert c.get("/v1/routing/stats").json()["measured"] == {}              # a dry run: nothing recorded, no provider called


def test_explain_honours_the_teams_policy(make_client, routing_yaml):
    c = make_client(ROUTING_CONFIG=routing_yaml("engine: scored\nteams:\n  vip:\n    policy: quality\n"))
    assert explain(c, EASY, team="vip").json()["decision"]["model"] == "mock-strong"
    assert explain(c, EASY, team="other").json()["decision"]["model"] == "mock-cheap"


def test_explain_validates_its_input(make_client):
    c = make_client()
    assert explain(c, team="not a valid team!").status_code == 400
    bad = c.post("/v1/routing/explain", json={"messages": []})
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_request"


def test_the_routing_endpoints_say_so_when_routing_is_disabled(make_client):
    c = make_client(ROUTING_ENABLED="false")
    for r in (c.get("/v1/routing/stats"), explain(c)):
        assert r.status_code == 409 and r.json()["error"]["code"] == "routing_disabled"


# ---- persistence (real Redis) ---------------------------------------------------------------------------------
@pytest.fixture
def redis_prefix():
    try:
        sync_redis.from_url(REDIS_URL).ping()
    except Exception:
        pytest.skip("Redis Stack not reachable; run `docker compose up -d redis`")
    prefix = f"test-{uuid.uuid4().hex[:8]}"
    yield prefix
    r = sync_redis.from_url(REDIS_URL)
    for key in r.scan_iter(f"{prefix}-routing:*"):
        r.delete(key)


def test_routing_history_survives_a_restart(make_client, redis_prefix):
    env = {"ROUTING_STATS_PERSIST": "true", "CACHE_PREFIX": redis_prefix, "REDIS_URL": REDIS_URL}
    with make_client(**env) as first:
        for _ in range(3):
            assert post(first, EASY).status_code == 200
    assert sync_redis.from_url(REDIS_URL).get(f"{redis_prefix}-routing:stats")       # written when the gateway shut down
    with make_client(**env) as second:
        measured = second.get("/v1/routing/stats").json()["measured"]
        assert measured["mock-cheap"]["all"]["requests_ok"] == 3                     # the new process starts with the old history


def test_without_the_flag_nothing_is_written_to_redis(make_client, redis_prefix):
    with make_client(CACHE_PREFIX=redis_prefix, REDIS_URL=REDIS_URL) as c:
        post(c, EASY)
    assert sync_redis.from_url(REDIS_URL).get(f"{redis_prefix}-routing:stats") is None


def test_an_unreachable_redis_never_breaks_routing(make_client):
    with make_client(ROUTING_STATS_PERSIST="true", REDIS_URL="redis://127.0.0.1:1") as c:    # nothing listens on port 1
        assert post(c, EASY).status_code == 200
        assert c.get("/v1/routing/stats").json()["measured"]["mock-cheap"]["all"]["requests_ok"] == 1
