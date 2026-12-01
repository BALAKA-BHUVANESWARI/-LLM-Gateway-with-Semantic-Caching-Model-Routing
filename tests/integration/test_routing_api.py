import logging

import pytest

URL = "/v1/chat/completions"
EASY = "What is the capital of France?"
HARD = "Design a distributed rate limiter and explain the trade-offs in detail."


def post(c, content=EASY, team="team-a", headers=None, **body):
    payload = {"messages": [{"role": "user", "content": content}], **body}
    return c.post(URL, json=payload, headers={"X-Team-Id": team, **(headers or {})})


@pytest.fixture
def routing_yaml(tmp_path):
    def _write(text):
        p = tmp_path / "routing.yaml"
        p.write_text(text)
        return str(p)
    return _write


@pytest.mark.parametrize("model_field", [{}, {"model": "auto"}, {"model": "default"}])
def test_auto_routing_by_complexity(make_client, model_field):
    c = make_client()
    easy, hard = post(c, EASY, **model_field), post(c, HARD, **model_field)
    assert easy.headers["x-model-used"] == "mock-cheap" and easy.headers["x-routing-decision"] == "rules:easy:auto"
    assert hard.headers["x-model-used"] == "mock-strong" and hard.headers["x-routing-decision"] == "rules:hard:auto"
    assert float(hard.headers["x-estimated-cost-usd"]) > float(easy.headers["x-estimated-cost-usd"])


def test_explicit_body_model_bypasses_classifier(make_client):
    r = post(make_client(), HARD, model="mock-cheap")
    assert r.headers["x-model-used"] == "mock-cheap" and r.headers["x-routing-decision"] == "none:n/a:request"


def test_override_header_beats_routing_and_body(make_client):
    c = make_client()
    r = post(c, EASY, headers={"X-Model-Override": "mock-strong"})
    assert r.headers["x-model-used"] == "mock-strong" and r.headers["x-routing-decision"] == "none:n/a:override"
    r = post(c, EASY, model="mock-cheap", headers={"X-Model-Override": "mock-strong"})
    assert r.headers["x-model-used"] == "mock-strong"


def test_override_must_be_a_configured_model(make_client):
    r = post(make_client(), headers={"X-Model-Override": "gpt-99"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "model_not_found"


def test_override_for_unconfigured_provider_is_503(make_client):
    r = post(make_client(), headers={"X-Model-Override": "gpt-4o"})
    assert r.status_code == 503 and "OPENAI_API_KEY" in r.json()["error"]["message"]


def test_team_policy_restricts_override_and_routing(make_client, routing_yaml):
    cfg = routing_yaml("teams:\n  frugal:\n    allowed_models: [mock-cheap]\n  boss:\n    forced_tier: strong\n")
    c = make_client(ROUTING_CONFIG=cfg)
    forbidden = post(c, team="frugal", headers={"X-Model-Override": "mock-strong"})
    assert forbidden.status_code == 403 and forbidden.json()["error"]["code"] == "model_not_allowed"
    assert post(c, team="frugal", model="mock-strong").status_code == 403         # body model is checked too
    degraded = post(c, HARD, team="frugal")
    assert degraded.headers["x-model-used"] == "mock-cheap"                         # hard query, only cheap allowed
    assert post(c, EASY, team="boss").headers["x-model-used"] == "mock-strong"      # forced tier
    assert post(c, EASY, team="other").headers["x-model-used"] == "mock-cheap"


def test_routing_disabled_uses_default_model(make_client):
    c = make_client(ROUTING_ENABLED="false", DEFAULT_MODEL="mock-strong")
    r = post(c, EASY)
    assert r.headers["x-model-used"] == "mock-strong" and r.headers["x-routing-decision"] == "none:n/a:request"


def test_ml_classifier_selected_by_config(make_client):
    c = make_client(ROUTING_CLASSIFIER="ml")
    r = post(c, "Explain in detail how to design a fault tolerant distributed database and justify the trade-offs.")
    assert r.headers["x-routing-decision"] == "ml:hard:auto" and r.headers["x-model-used"] == "mock-strong"
    assert post(c, "What is the capital of Spain?").headers["x-routing-decision"] == "ml:easy:auto"


def test_missing_ml_artifact_falls_back_to_rules_loudly(make_client, routing_yaml):
    cfg = routing_yaml("classifier: ml\nml_model_path: does/not/exist.joblib\n")
    r = post(make_client(ROUTING_CONFIG=cfg), EASY)
    assert r.status_code == 200 and r.headers["x-routing-decision"].startswith("rules:")


def test_routing_metrics_and_log_without_prompt(make_client):
    c = make_client()
    records = []

    class Grab(logging.Handler):
        def emit(self, record):
            records.append(record)

    log = logging.getLogger("gateway.requests")
    h = Grab()
    log.addHandler(h)
    try:
        post(c, "Design a secret-free distributed cache and explain the trade-offs in detail.")
    finally:
        log.removeHandler(h)
    f = next(r for r in records if r.getMessage() == "routing_decision").fields
    assert {"team", "model", "complexity", "classifier", "tier", "reason", "source"} <= set(f)
    assert "distributed cache" not in str(f)
    text = c.get("/metrics").text
    assert 'gateway_routing_decisions_total{classifier="rules",complexity="hard",source="auto",tier="strong"}' in text
    assert "gateway_classifier_latency_seconds_bucket" in text


def test_cache_keyed_by_request_not_routed_model(make_cached_client):
    c = make_cached_client()
    kw = dict(temperature=0)
    first = post(c, EASY, **kw)
    second = post(c, EASY, **kw)
    assert (first.headers["x-cache"], second.headers["x-cache"]) == ("MISS", "HIT-EXACT")
    assert second.headers["x-model-used"] == first.headers["x-model-used"] == "mock-cheap"
    assert second.headers["x-routing-decision"] == "cache"            # hit skipped classification entirely
    forced = post(c, EASY, headers={"X-Model-Override": "mock-strong"}, **kw)
    assert forced.headers["x-cache"] == "MISS" and forced.headers["x-model-used"] == "mock-strong"
    assert post(c, HARD, **kw).headers["x-cache"] == "MISS"             # different query, different entry
