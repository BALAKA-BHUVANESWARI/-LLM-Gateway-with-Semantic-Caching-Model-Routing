from fastapi.testclient import TestClient

from gateway.app import create_app
from gateway.config import load_settings

BODY = {"model": "default", "messages": [{"role": "user", "content": "ping"}]}


def client(env):
    s = load_settings(path="does-not-exist.yaml", env=env)
    return TestClient(create_app(s, env=env))


def test_chat_endpoint_openai_shape_with_mock():
    c = client({"GATEWAY_PROVIDERS": "mock"})
    r = c.post("/v1/chat/completions", json=BODY)
    assert r.status_code == 200
    d = r.json()
    assert d["object"] == "chat.completion" and d["choices"][0]["message"]["role"] == "assistant"
    assert d["usage"]["total_tokens"] == d["usage"]["prompt_tokens"] + d["usage"]["completion_tokens"]
    assert d["gateway"]["provider"] == "mock"
    assert c.get("/metrics").json()["mock"]["successes"] == 1
    assert c.get("/health/providers").json()["mock"]["healthy"]
    assert c.get("/v1/models").json()["data"][0]["id"] == "mock/mock-1"


def test_rate_limit_maps_to_429_with_retry_after():
    c = client({"GATEWAY_PROVIDERS": "mock", "MOCK_MODE": "rate_limit", "GATEWAY_MAX_RETRY_WAIT_S": "0"})
    r = c.post("/v1/chat/completions", json=BODY)
    assert r.status_code == 429 and r.headers["retry-after"] == "1"


def test_bad_request_and_streaming_rejected():
    c = client({"GATEWAY_PROVIDERS": "mock", "MOCK_MODE": "bad_request"})
    assert c.post("/v1/chat/completions", json=BODY).status_code == 400
    assert c.post("/v1/chat/completions", json={**BODY, "stream": True}).status_code == 400


def test_missing_keys_skips_providers_and_returns_503():
    c = client({"GATEWAY_PROVIDERS": "groq,gemini"})
    assert c.post("/v1/chat/completions", json=BODY).status_code == 503
    h = c.get("/health/providers").json()
    assert not h["groq"]["healthy"] and "not configured" in h["groq"]["detail"]


def test_provider_and_model_chosen_by_env_only():
    s = load_settings(
        path="nope.yaml",
        env={"GATEWAY_PROVIDERS": "gemini,groq", "GROQ_MODEL": "g-model", "GEMINI_MODEL": "gem-model"},
    )
    assert s.routing.order == ["gemini", "groq"]
    assert s.providers.groq.model == "g-model" and s.providers.gemini.model == "gem-model"
