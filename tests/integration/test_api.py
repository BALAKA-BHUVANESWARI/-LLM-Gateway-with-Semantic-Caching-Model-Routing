import logging

from tests.conftest import BODY

URL = "/v1/chat/completions"


def test_chat_success_shape_and_headers(make_client):
    r = make_client().post(URL, json=BODY, headers={"X-Team-Id": "team-a"})
    assert r.status_code == 200
    d = r.json()
    assert d["object"] == "chat.completion" and d["model"] == "mock-cheap"
    assert d["choices"][0]["message"] == {"role": "assistant", "content": "The capital of France is Paris."}
    u = d["usage"]
    assert u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"] > 0
    assert r.headers["x-cache"] == "MISS" and r.headers["x-model-used"] == "mock-cheap"
    assert float(r.headers["x-estimated-cost-usd"]) > 0 and r.headers["x-cost-type"] == "simulated"


def test_default_model_used_when_omitted_and_routing_disabled(make_client):
    r = make_client(ROUTING_ENABLED="false", DEFAULT_MODEL="mock-strong").post(URL, json={"messages": BODY["messages"]})
    assert r.json()["model"] == "mock-strong"


def test_unknown_model_400(make_client):
    r = make_client().post(URL, json={**BODY, "model": "gpt-99"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "model_not_found"


def test_unsupported_parameters_rejected_not_ignored(make_client):
    c = make_client()
    r = c.post(URL, json={**BODY, "logit_bias": {}})
    assert r.status_code == 400 and "unsupported parameter 'logit_bias'" in r.json()["error"]["message"]
    r = c.post(URL, json={**BODY, "tool_choice": "auto"})   # tools are supported now, but tool_choice needs tools
    assert r.status_code == 400 and "tool_choice requires tools" in r.json()["error"]["message"]
    assert c.post(URL, json={**BODY, "temperature": 5}).status_code == 400
    assert c.post(URL, json={"model": "mock-cheap", "messages": []}).status_code == 400


def test_team_id_validation(make_client):
    c = make_client()
    assert c.post(URL, json=BODY, headers={"X-Team-Id": "bad team!"}).status_code == 400
    assert c.post(URL, json=BODY, headers={"X-Team-Id": "team_1"}).status_code == 200


def test_provider_not_configured_503_names_env_var_only(make_client):
    r = make_client().post(URL, json={**BODY, "model": "gpt-4o-mini"})
    assert r.status_code == 503
    assert "OPENAI_API_KEY" in r.json()["error"]["message"]


def test_provider_errors_map_to_http_statuses(make_client):
    cases = {"rate_limit": 429, "timeout": 504, "failure": 502, "bad_request": 400}
    for mode, status in cases.items():
        r = make_client(MOCK_MODE=mode).post(URL, json=BODY)
        assert r.status_code == status, mode
        if mode == "rate_limit":
            assert r.headers["retry-after"] == "1"


def test_metrics_endpoint_counts_requests_and_cost(make_client):
    c = make_client()
    c.post(URL, json=BODY)
    text = c.get("/metrics").text
    assert 'gateway_requests_total{model="mock-cheap",provider="mock",status="success"}' in text
    assert "gateway_estimated_cost_usd_total" in text and "gateway_llm_latency_seconds_bucket" in text


def test_health_models_and_provider_health(make_client):
    c = make_client()
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/health/providers").json()["mock"]["healthy"]
    models = {m["id"]: m for m in c.get("/v1/models").json()["data"]}
    assert models["mock-cheap"]["available"] and not models["gpt-4o"]["available"]


def test_log_has_required_fields_but_no_prompt_text(make_client):
    c = make_client()
    records = []

    class Grab(logging.Handler):
        def emit(self, record):
            records.append(record)

    h = Grab()
    logging.getLogger("gateway.requests").addHandler(h)
    try:
        c.post(URL, json={**BODY, "messages": [{"role": "user", "content": "SECRET-PROMPT-TEXT"}]},
               headers={"X-Team-Id": "team-a"})
    finally:
        logging.getLogger("gateway.requests").removeHandler(h)
    f = next(r for r in records if r.getMessage() == "llm_request").fields
    assert {"team", "provider", "model", "input_tokens", "output_tokens", "cost_usd", "latency_ms"} <= set(f)
    assert f["team"] == "team-a" and "SECRET-PROMPT-TEXT" not in str(f)
