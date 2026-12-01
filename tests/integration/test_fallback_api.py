"""Retry / fallback / circuit breaker behaviour through the HTTP API (no Redis needed)."""
import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import load_settings
from app.errors import ProviderError
from app.main import create_app
from app.providers.base import Completion, HealthStatus, LLMProvider
from app.providers.openai import OpenAIProvider
from app.services.reliability import Reliability

URL = "/v1/chat/completions"
EASY = "What is the capital of France?"
HARD = "Design a distributed rate limiter and explain the trade-offs in detail."


class Stub(LLMProvider):
    def __init__(self, name, outcomes=None):
        self.name, self.outcomes, self.calls = name, list(outcomes or []), 0

    async def complete(self, request, model):
        self.calls += 1
        out = self.outcomes.pop(0) if self.outcomes else Completion(f"answer from {self.name}", "stop", 5, 5)
        if isinstance(out, Exception):
            raise out
        return out

    async def health_check(self):
        return HealthStatus(self.name, True, 1.0)


def fail(provider, kind="unavailable", retry_after=None, status=None):
    return ProviderError(provider, kind, kind=kind, retryable=kind not in ("bad_request", "auth"),
                         retry_after=retry_after, status_code=status)


class FakeSleep:
    def __init__(self):
        self.slept = []

    async def __call__(self, s):
        self.slept.append(s)


def client(providers, **env):
    env = {"PRICING_FILE": "config/pricing.yaml", "CACHE_ENABLED": "false", "LIMITS_ENABLED": "false",
           "RETRY_MAX_ATTEMPTS": "1", "RETRY_BACKOFF_BASE_S": "0.5", **env}
    settings = load_settings(env)
    settings.reliability.backoff_jitter = 0.0
    sleep = FakeSleep()
    rel = Reliability(settings.reliability, sleep=sleep)
    c = TestClient(create_app(settings=settings, providers=providers, reliability=rel, env=env))
    c.sleep = sleep
    return c


def post(c, text=EASY, **kw):
    return c.post(URL, json={"messages": [{"role": "user", "content": text}], **kw})


def test_auto_routed_request_falls_back_within_the_same_tier():
    openai, anthropic = Stub("openai", [fail("openai")]), Stub("anthropic")
    c = client({"openai": openai, "anthropic": anthropic})
    r = post(c)
    assert r.status_code == 200 and r.headers["x-model-used"] == "claude-haiku-4-5"       # cheap-tier alternative
    assert r.headers["x-fallback-from"] == "gpt-4o-mini"
    assert (openai.calls, anthropic.calls) == (1, 1)                                      # sequential, never both at once
    text = c.get("/metrics").text
    assert 'gateway_fallbacks_total{from_model="gpt-4o-mini",to_model="claude-haiku-4-5"}' in text
    assert 'gateway_provider_errors_total{kind="unavailable",provider="openai"}' in text


def test_client_chosen_model_is_never_replaced():
    openai, anthropic = Stub("openai", [fail("openai")]), Stub("anthropic")
    r = post(client({"openai": openai, "anthropic": anthropic}), model="gpt-4o-mini")
    assert r.status_code == 502 and anthropic.calls == 0                                   # failure is not hidden by a swap


def test_override_header_model_is_never_replaced():
    anthropic = Stub("anthropic")
    c = client({"openai": Stub("openai", [fail("openai", "timeout")]), "anthropic": anthropic})
    r = c.post(URL, json={"messages": [{"role": "user", "content": EASY}]}, headers={"X-Model-Override": "gpt-4o-mini"})
    assert r.status_code == 504 and anthropic.calls == 0


@pytest.mark.parametrize("kind,status", [("bad_request", 400), ("auth", 502)])
def test_non_retryable_errors_do_not_trigger_fallback_or_retry(kind, status):
    openai, anthropic = Stub("openai", [fail("openai", kind)] * 3), Stub("anthropic")
    c = client({"openai": openai, "anthropic": anthropic}, RETRY_MAX_ATTEMPTS="3")
    r = post(c)
    assert r.status_code == status and openai.calls == 1 and anthropic.calls == 0 and c.sleep.slept == []


def test_retries_happen_before_fallback():
    openai, anthropic = Stub("openai", [fail("openai"), fail("openai"), fail("openai")]), Stub("anthropic")
    c = client({"openai": openai, "anthropic": anthropic}, RETRY_MAX_ATTEMPTS="3")
    r = post(c)
    assert r.status_code == 200 and openai.calls == 3 and anthropic.calls == 1 and c.sleep.slept == [0.5, 1.0]
    assert "gateway_provider_retries_total" in c.get("/metrics").text


def test_retry_succeeds_without_fallback():
    openai = Stub("openai", [fail("openai", "timeout")])
    c = client({"openai": openai, "anthropic": Stub("anthropic")}, RETRY_MAX_ATTEMPTS="2")
    r = post(c)
    assert r.status_code == 200 and r.headers["x-model-used"] == "gpt-4o-mini" and "x-fallback-from" not in r.headers


def test_cross_tier_fallback_is_off_by_default_and_opt_in():
    only_openai = lambda: {"openai": Stub("openai", [fail("openai")])}   # noqa: E731
    r = post(client(only_openai()))
    assert r.status_code == 502                                                             # cheap tier exhausted: honest failure
    r = post(client(only_openai(), FALLBACK_CROSS_TIER="true"))
    assert r.status_code == 200 and r.headers["x-model-used"] == "gpt-4o" and r.headers["x-fallback-from"] == "gpt-4o-mini"


def test_all_candidates_failing_maps_to_the_right_status():
    both = lambda kind, **kw: {"openai": Stub("openai", [fail("openai", kind, **kw)]),   # noqa: E731
                               "anthropic": Stub("anthropic", [fail("anthropic", kind, **kw)])}
    assert post(client(both("timeout"))).status_code == 504
    r = post(client(both("rate_limit", retry_after=7.0)))
    assert r.status_code == 429 and r.headers["retry-after"] == "7"
    assert post(client(both("unavailable"))).status_code == 502


def test_circuit_breaker_reroutes_traffic_and_shows_in_health():
    openai, anthropic = Stub("openai", [fail("openai")] * 2), Stub("anthropic")
    c = client({"openai": openai, "anthropic": anthropic}, BREAKER_FAILURE_THRESHOLD="2", BREAKER_OPEN_S="60")
    assert post(c).headers["x-fallback-from"] == "gpt-4o-mini"
    assert post(c).headers["x-fallback-from"] == "gpt-4o-mini"            # second failure opens the circuit
    r = post(c)
    assert r.headers["x-model-used"] == "claude-haiku-4-5" and "x-fallback-from" not in r.headers
    assert openai.calls == 2                                               # routing skipped the open circuit entirely
    health = c.get("/health/providers").json()
    assert health["openai"]["circuit"] == "open" and health["anthropic"]["circuit"] == "closed"
    assert "gateway_circuit_breaker_state{provider=\"openai\"} 2.0" in c.get("/metrics").text


def test_open_circuit_with_no_alternative_returns_503_with_retry_after():
    c = client({"openai": Stub("openai", [fail("openai")])}, BREAKER_FAILURE_THRESHOLD="1", BREAKER_OPEN_S="60")
    assert post(c, model="gpt-4o-mini").status_code == 502
    r = post(c, model="gpt-4o-mini")
    assert r.status_code == 503 and r.json()["error"]["code"] == "provider_circuit_open" and int(r.headers["retry-after"]) > 0


# ---- real provider code against failing HTTP transports (network failure, timeout, 429, 5xx) --------------
def http_provider(handler):
    return OpenAIProvider(base_url="https://x.test/v1", api_key="k", name="openai",
                          client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


@pytest.mark.parametrize("make_exc,status,kind", [
    (lambda r: (_ for _ in ()).throw(httpx.ConnectError("down")), 502, "unavailable"),      # network failure
    (lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("slow")), 504, "timeout"),           # timeout
    (lambda r: httpx.Response(503, json={"error": {"message": "overloaded"}}), 502, "unavailable"),   # provider unavailable
    (lambda r: httpx.Response(429, headers={"retry-after": "2"}, json={"error": {"message": "slow down"}}), 429, "rate_limit"),
])
def test_http_failures_are_retried_then_reported(make_exc, status, kind):
    calls = []

    def handler(req):
        calls.append(1)
        return make_exc(req)

    c = client({"openai": http_provider(handler)}, RETRY_MAX_ATTEMPTS="3")
    r = post(c, model="gpt-4o-mini")
    assert r.status_code == status and len(calls) == 3                                       # 3 attempts, then stop
    assert len(c.sleep.slept) == 2
    if kind == "rate_limit":
        assert c.sleep.slept == [2.0, 2.0] and r.headers["retry-after"] == "2"               # Retry-After honoured


def test_http_401_and_400_are_not_retried():
    for status, expect in ((401, 502), (400, 400)):
        calls = []

        def handler(req, status=status):
            calls.append(1)
            return httpx.Response(status, json={"error": {"message": "no"}})

        r = post(client({"openai": http_provider(handler)}, RETRY_MAX_ATTEMPTS="3"), model="gpt-4o-mini")
        assert r.status_code == expect and len(calls) == 1


def test_http_recovers_after_transient_failure():
    state = {"n": 0}

    def handler(req):
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(503, json={})
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 4, "completion_tokens": 1}})

    r = post(client({"openai": http_provider(handler)}, RETRY_MAX_ATTEMPTS="3"), model="gpt-4o-mini")
    assert r.status_code == 200 and state["n"] == 2


def gone(provider):
    return ProviderError(provider, "model no longer available", kind="model_unavailable", status_code=404)


def test_auto_routed_request_falls_back_when_the_model_is_unavailable_and_remembers_it():
    openai, anthropic = Stub("openai", [gone("openai")]), Stub("anthropic")
    c = client({"openai": openai, "anthropic": anthropic})
    r = post(c)
    assert r.status_code == 200 and r.headers["x-model-used"] == "claude-haiku-4-5" and r.headers["x-fallback-from"] == "gpt-4o-mini"
    assert openai.calls == 1
    r2 = post(c, "What does HTTP stand for?")                           # routing now skips the model that was refused
    assert r2.headers["x-model-used"] == "claude-haiku-4-5" and "x-fallback-from" not in r2.headers
    assert openai.calls == 1                                            # no second wasted call to the dead model


def test_named_model_that_is_unavailable_gets_a_clear_502_not_a_400_or_a_swap():
    anthropic = Stub("anthropic")
    c = client({"openai": Stub("openai", [gone("openai")]), "anthropic": anthropic})
    r = post(c, model="gpt-4o-mini")
    assert r.status_code == 502 and r.json()["error"]["code"] == "model_unavailable"
    assert "list_models" in r.json()["error"]["message"] and anthropic.calls == 0


def test_real_provider_404_flows_through_as_model_unavailable_with_fallback():
    def handler(req):
        return httpx.Response(404, json={"error": {"message": "This model is no longer available to new users."}})

    anthropic = Stub("anthropic")
    c = client({"openai": http_provider(handler), "anthropic": anthropic}, RETRY_MAX_ATTEMPTS="3")
    r = post(c)
    assert r.status_code == 200 and r.headers["x-fallback-from"] == "gpt-4o-mini" and c.sleep.slept == []   # not retried
