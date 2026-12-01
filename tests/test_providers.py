import json

import httpx
import pytest

from gateway.config import MockSettings, Pricing
from gateway.errors import ProviderError
from gateway.providers.gemini import GeminiProvider
from gateway.providers.groq import GroqProvider
from gateway.providers.mock import MockProvider
from gateway.schemas import ChatCompletionRequest

REQ = ChatCompletionRequest(
    messages=[
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Bye"},
    ],
    temperature=0.2,
    max_tokens=50,
)


def make(cls, handler, **kw):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return cls(model="m1", base_url="https://x.test/v1", api_key="secret", client=client, **kw)


async def test_groq_normalizes_and_costs():
    seen = {}

    def handler(req: httpx.Request):
        seen["auth"] = req.headers["authorization"]
        seen["url"] = str(req.url)
        seen["body"] = json.loads(req.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
            },
        )

    p = make(GroqProvider, handler, pricing={"m1": Pricing(input_per_1m=1.0, output_per_1m=2.0)})
    resp = await p.chat(REQ)
    assert seen["auth"] == "Bearer secret"
    assert seen["url"] == "https://x.test/v1/chat/completions"
    assert seen["body"]["max_tokens"] == 50 and seen["body"]["messages"][0]["role"] == "system"
    assert resp.choices[0].message.content == "ok"
    assert resp.usage.total_tokens == 1500
    assert resp.gateway.provider == "groq"
    assert resp.gateway.estimated_cost_usd == pytest.approx(0.002)


async def test_groq_429_is_retryable_with_retry_after():
    p = make(GroqProvider, lambda r: httpx.Response(429, headers={"retry-after": "7"}, json={"error": {"message": "slow"}}))
    with pytest.raises(ProviderError) as ei:
        await p.chat(REQ)
    e = ei.value
    assert e.retryable and e.kind == "rate_limit" and e.retry_after == 7.0


@pytest.mark.parametrize("status", [400, 401, 404, 422])
async def test_groq_client_errors_not_retryable(status):
    p = make(GroqProvider, lambda r: httpx.Response(status, json={"error": {"message": "no"}}))
    with pytest.raises(ProviderError) as ei:
        await p.chat(REQ)
    assert not ei.value.retryable


async def test_timeout_is_retryable():
    def handler(req):
        raise httpx.ReadTimeout("t")

    with pytest.raises(ProviderError) as ei:
        await make(GroqProvider, handler).chat(REQ)
    assert ei.value.kind == "timeout" and ei.value.retryable


async def test_gemini_request_and_response_conversion():
    seen = {}

    def handler(req: httpx.Request):
        seen["url"] = str(req.url)
        seen["key"] = req.headers["x-goog-api-key"]
        seen["body"] = json.loads(req.content)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "a"}, {"text": "b"}]}, "finishReason": "MAX_TOKENS"}
                ],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 4, "thoughtsTokenCount": 6},
            },
        )

    resp = await make(GeminiProvider, handler).chat(REQ)
    body = seen["body"]
    assert seen["url"] == "https://x.test/v1/models/m1:generateContent"
    assert "secret" not in seen["url"] and seen["key"] == "secret"
    assert body["systemInstruction"]["parts"][0]["text"] == "Be brief."
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["generationConfig"] == {"temperature": 0.2, "maxOutputTokens": 50}
    assert resp.choices[0].message.content == "ab"
    assert resp.choices[0].finish_reason == "length"
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens, resp.usage.total_tokens) == (10, 10, 20)


async def test_gemini_prompt_block_is_non_retryable():
    p = make(GeminiProvider, lambda r: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}))
    with pytest.raises(ProviderError) as ei:
        await p.chat(REQ)
    assert not ei.value.retryable


async def test_gemini_429_reads_retry_delay_from_body():
    body = {"error": {"message": "quota", "details": [{"retryDelay": "21s"}]}}
    p = make(GeminiProvider, lambda r: httpx.Response(429, json=body))
    with pytest.raises(ProviderError) as ei:
        await p.chat(REQ)
    assert ei.value.retry_after == 21.0


async def test_health_checks():
    ok = make(GroqProvider, lambda r: httpx.Response(200, json={"data": []}))
    bad = make(GeminiProvider, lambda r: httpx.Response(503, json={}))
    assert (await ok.health_check()).healthy
    assert not (await bad.health_check()).healthy


@pytest.mark.parametrize(
    "mode,kind,retryable",
    [("timeout", "timeout", True), ("rate_limit", "rate_limit", True),
     ("failure", "unavailable", True), ("bad_request", "bad_request", False)],
)
async def test_mock_failure_modes(mode, kind, retryable):
    p = MockProvider(MockSettings(mode=mode))
    with pytest.raises(ProviderError) as ei:
        await p.chat(REQ)
    assert ei.value.kind == kind and ei.value.retryable is retryable


async def test_mock_success_usage_and_script():
    p = MockProvider(MockSettings(script=["failure"], completion_tokens=42, latency_ms=1))
    with pytest.raises(ProviderError):
        await p.chat(REQ)
    resp = await p.chat(REQ)  # script exhausted -> default mode (success)
    assert resp.usage.completion_tokens == 42 and resp.usage.prompt_tokens > 0
    assert resp.gateway.latency_ms >= 1
