import json

import httpx
import pytest

from app.config import MockSettings
from app.errors import ProviderError
from app.providers.anthropic import AnthropicProvider
from app.providers.gemini import GeminiProvider
from app.providers.mock import MockProvider
from app.providers.openai import OpenAIProvider
from app.schemas.chat import ChatCompletionRequest

REQ = ChatCompletionRequest(
    messages=[
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Bye"},
    ],
    temperature=0.2,
    max_tokens=50,
    stop="END",
)


def make(cls, handler, **kw):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return cls(base_url="https://x.test/v1", api_key="secret", client=client, **kw)


async def test_openai_request_and_response():
    seen = {}

    def handler(req: httpx.Request):
        seen.update(auth=req.headers["authorization"], url=str(req.url), body=json.loads(req.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        })

    c = await make(OpenAIProvider, handler).complete(REQ, "gpt-4o-mini")
    assert seen["auth"] == "Bearer secret" and seen["url"] == "https://x.test/v1/chat/completions"
    assert seen["body"]["model"] == "gpt-4o-mini" and seen["body"]["max_tokens"] == 50
    assert (c.content, c.prompt_tokens, c.completion_tokens) == ("ok", 12, 3)


async def test_groq_is_openai_compatible_with_own_name():
    p = make(OpenAIProvider, lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]}), name="groq")
    assert p.name == "groq"
    c = await p.complete(REQ, "llama")
    assert c.prompt_tokens > 0  # usage missing -> estimated


async def test_anthropic_conversion():
    seen = {}

    def handler(req: httpx.Request):
        seen.update(headers=req.headers, url=str(req.url), body=json.loads(req.content))
        return httpx.Response(200, json={
            "content": [{"type": "text", "text": "he"}, {"type": "text", "text": "llo"}],
            "stop_reason": "max_tokens",
            "usage": {"input_tokens": 9, "output_tokens": 4},
        })

    c = await make(AnthropicProvider, handler).complete(REQ, "claude-haiku-4-5")
    b = seen["body"]
    assert seen["url"] == "https://x.test/v1/messages"
    assert seen["headers"]["x-api-key"] == "secret" and seen["headers"]["anthropic-version"]
    assert b["system"] == "Be brief." and [m["role"] for m in b["messages"]] == ["user", "assistant", "user"]
    assert b["max_tokens"] == 50 and b["stop_sequences"] == ["END"]
    assert (c.content, c.finish_reason, c.prompt_tokens, c.completion_tokens) == ("hello", "length", 9, 4)


async def test_anthropic_default_max_tokens_and_temperature_guard():
    seen = {}

    def handler(req):
        seen.update(body=json.loads(req.content))
        return httpx.Response(200, json={"content": [], "usage": {"input_tokens": 1, "output_tokens": 0}})

    p = make(AnthropicProvider, handler)
    await p.complete(ChatCompletionRequest(messages=[{"role": "user", "content": "x"}]), "m")
    assert seen["body"]["max_tokens"] == 1024
    hot = ChatCompletionRequest(messages=[{"role": "user", "content": "x"}], temperature=1.5)
    with pytest.raises(ProviderError) as ei:
        await p.complete(hot, "m")
    assert not ei.value.retryable


async def test_gemini_conversion():
    seen = {}

    def handler(req: httpx.Request):
        seen.update(url=str(req.url), key=req.headers["x-goog-api-key"], body=json.loads(req.content))
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "a"}, {"text": "b"}]}, "finishReason": "MAX_TOKENS"}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 4, "thoughtsTokenCount": 6},
        })

    c = await make(GeminiProvider, handler).complete(REQ, "gemini-3.5-flash-lite")
    assert seen["url"].endswith("/models/gemini-3.5-flash-lite:generateContent") and "secret" not in seen["url"]
    assert seen["body"]["systemInstruction"]["parts"][0]["text"] == "Be brief."
    assert [x["role"] for x in seen["body"]["contents"]] == ["user", "model", "user"]
    assert (c.content, c.finish_reason, c.completion_tokens) == ("ab", "length", 10)


async def test_http_error_classification():
    def err(status, **kw):
        return make(OpenAIProvider, lambda r: httpx.Response(status, json={"error": {"message": "m"}}, **kw))

    with pytest.raises(ProviderError) as ei:
        await err(429, headers={"retry-after": "7"}).complete(REQ, "m")
    assert ei.value.kind == "rate_limit" and ei.value.retryable and ei.value.retry_after == 7.0
    for status, retryable in [(500, True), (503, True), (400, False), (401, False), (404, False)]:
        with pytest.raises(ProviderError) as ei:
            await err(status).complete(REQ, "m")
        assert ei.value.retryable is retryable, status


async def test_timeout_and_network_errors():
    def boom(exc):
        def handler(req):
            raise exc
        return handler

    with pytest.raises(ProviderError) as ei:
        await make(OpenAIProvider, boom(httpx.ReadTimeout("t"))).complete(REQ, "m")
    assert ei.value.kind == "timeout"
    with pytest.raises(ProviderError) as ei:
        await make(OpenAIProvider, boom(httpx.ConnectError("c"))).complete(REQ, "m")
    assert ei.value.kind == "unavailable" and ei.value.retryable


async def test_invalid_provider_response():
    p = make(OpenAIProvider, lambda r: httpx.Response(200, json={"nope": 1}))
    with pytest.raises(ProviderError) as ei:
        await p.complete(REQ, "m")
    assert ei.value.kind == "invalid_response"


async def test_health_check():
    ok = make(OpenAIProvider, lambda r: httpx.Response(200, json={"data": []}))
    bad = make(GeminiProvider, lambda r: httpx.Response(503, json={}))
    assert (await ok.health_check()).healthy and not (await bad.health_check()).healthy


@pytest.mark.parametrize("mode,kind,retryable", [
    ("timeout", "timeout", True), ("rate_limit", "rate_limit", True),
    ("failure", "unavailable", True), ("bad_request", "bad_request", False)])
async def test_mock_errors(mode, kind, retryable):
    with pytest.raises(ProviderError) as ei:
        await MockProvider(MockSettings(mode=mode)).complete(REQ, "mock-cheap")
    assert ei.value.kind == kind and ei.value.retryable is retryable


async def test_mock_predefined_answer_and_usage():
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "What is the capital of France?"}])
    c = await MockProvider(MockSettings(latency_ms=5)).complete(req, "mock-cheap")
    assert c.content == "The capital of France is Paris." and c.prompt_tokens > 0 and c.completion_tokens > 0


async def test_mock_random_error_rate_is_seeded():
    p = MockProvider(MockSettings(error_rate=0.5, seed=1))
    outcomes = []
    for _ in range(20):
        try:
            await p.complete(REQ, "m")
            outcomes.append(True)
        except ProviderError:
            outcomes.append(False)
    assert 0 < sum(outcomes) < 20
