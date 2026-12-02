"""Provider streaming + tool-call translation, against canned HTTP responses (no network)."""
import json

import httpx
import pytest

from app.config import ReliabilitySettings
from app.errors import ProviderError
from app.providers.anthropic import AnthropicProvider
from app.providers.base import StreamChunk
from app.providers.gemini import GeminiProvider
from app.providers.openai import OpenAIProvider
from app.schemas.chat import ChatCompletionRequest
from app.services.reliability import Reliability

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"], "additionalProperties": False}}}]
ASK = ChatCompletionRequest(messages=[{"role": "user", "content": "Weather in Paris?"}], tools=TOOLS, stream=True)


def sse(*events, done=False):
    body = "".join(f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n" for e in events)
    return body + ("data: [DONE]\n\n" if done else "")


def make(cls, handler, **kw):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return cls(base_url="https://x.test/v1", api_key="secret", client=client, **kw)


async def collect(agen):
    return [c async for c in agen]


def text_of(chunks):
    return "".join(c.content for c in chunks)


def calls_of(chunks):
    """Rebuild tool calls from deltas, like an OpenAI client."""
    out = {}
    for c in chunks:
        for tc in c.tool_calls:
            slot = out.setdefault(tc["index"], {"id": None, "name": "", "arguments": ""})
            slot["id"] = tc.get("id") or slot["id"]
            slot["name"] += tc["function"].get("name", "")
            slot["arguments"] += tc["function"].get("arguments", "")
    return out


# ------------------------------------------------------------------ OpenAI / Groq
async def test_openai_stream_text_usage_and_request_flags():
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, text=sse(
            {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
            {"choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}, done=True))

    chunks = await collect(make(OpenAIProvider, handler).stream(ASK, "gpt-4o-mini"))
    assert seen["body"]["stream"] is True and seen["body"]["stream_options"] == {"include_usage": True}
    assert seen["body"]["tools"][0]["function"]["name"] == "get_weather"
    assert text_of(chunks) == "Hello"
    assert chunks[-1].finish_reason == "stop" and chunks[-1].usage == (7, 2)


async def test_openai_stream_tool_call_deltas_pass_through():
    chunks = await collect(make(OpenAIProvider, lambda r: httpx.Response(200, text=sse(
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                                "function": {"name": "get_weather", "arguments": ""}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"city":'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]},
                      "finish_reason": "tool_calls"}]}, done=True))).stream(ASK, "m"))
    call = calls_of(chunks)[0]
    assert call["id"] == "c1" and call["name"] == "get_weather" and json.loads(call["arguments"]) == {"city": "Paris"}
    assert chunks[-1].finish_reason == "tool_calls" and chunks[-1].usage[0] > 0     # usage estimated when not reported


async def test_groq_style_usage_in_x_groq_is_read():
    chunks = await collect(make(OpenAIProvider, lambda r: httpx.Response(200, text=sse(
        {"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}], "x_groq": {"usage": {"prompt_tokens": 9, "completion_tokens": 4}}},
        done=True))).stream(ASK, "m"))
    assert chunks[-1].usage == (9, 4)


async def test_http_error_before_stream_is_a_classified_provider_error():
    p = make(OpenAIProvider, lambda r: httpx.Response(429, headers={"retry-after": "3"}, json={"error": {"message": "slow down"}}))
    with pytest.raises(ProviderError) as e:
        await collect(p.stream(ASK, "m"))
    assert e.value.kind == "rate_limit" and e.value.retry_after == 3


async def test_stream_cut_before_finish_is_a_retryable_error_not_a_silent_success():
    p = make(OpenAIProvider, lambda r: httpx.Response(200, text=sse({"choices": [{"delta": {"content": "par"}}]})))
    got = []
    with pytest.raises(ProviderError) as e:
        async for c in p.stream(ASK, "m"):
            got.append(c)
    assert text_of(got) == "par" and e.value.kind == "invalid_response" and e.value.retryable


async def test_error_event_inside_stream_and_malformed_event():
    p = make(OpenAIProvider, lambda r: httpx.Response(200, text=sse({"error": {"message": "overloaded"}})))
    with pytest.raises(ProviderError) as e:
        await collect(p.stream(ASK, "m"))
    assert "overloaded" in e.value.message
    p = make(OpenAIProvider, lambda r: httpx.Response(200, text=sse("{not json")))
    with pytest.raises(ProviderError):
        await collect(p.stream(ASK, "m"))


async def test_openai_request_carries_tool_messages():
    seen = {}
    req = ChatCompletionRequest(messages=[
        {"role": "user", "content": "w?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
                                                              "function": {"name": "get_weather", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"}], tools=TOOLS, tool_choice="auto")

    def handler(r):
        seen["body"] = json.loads(r.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "It is sunny"}, "finish_reason": "stop"}]})

    c = await make(OpenAIProvider, handler).complete(req, "m")
    m = seen["body"]["messages"]
    assert m[1]["content"] is None and m[1]["tool_calls"][0]["id"] == "c1"
    assert m[2] == {"role": "tool", "content": "sunny", "tool_call_id": "c1"} and seen["body"]["tool_choice"] == "auto"
    assert c.content == "It is sunny" and c.tool_calls is None


async def test_openai_complete_returns_tool_calls():
    tc = [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}]
    c = await make(OpenAIProvider, lambda r: httpx.Response(200, json={
        "choices": [{"message": {"content": None, "tool_calls": tc}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3}})).complete(ASK, "m")
    assert c.tool_calls == tc and c.finish_reason == "tool_calls" and c.content == ""


# ------------------------------------------------------------------ Gemini
async def test_gemini_stream_text_tool_call_and_usage():
    seen = {}

    def handler(r):
        seen.update(url=str(r.url), body=json.loads(r.content))
        return httpx.Response(200, text=sse(
            {"candidates": [{"content": {"parts": [{"text": "Checking. "}]}}]},
            {"candidates": [{"content": {"parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Paris"}},
                                                    "thoughtSignature": "SIG123"}]}, "finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 5, "thoughtsTokenCount": 2}}))

    chunks = await collect(make(GeminiProvider, handler).stream(ASK, "gemini-3.6-flash"))
    assert seen["url"].endswith("/models/gemini-3.6-flash:streamGenerateContent?alt=sse")
    decl = seen["body"]["tools"][0]["functionDeclarations"][0]
    assert decl["name"] == "get_weather" and "additionalProperties" not in decl["parameters"]   # unsupported key stripped
    assert text_of(chunks) == "Checking. "
    call = calls_of(chunks)[0]
    assert call["name"] == "get_weather" and json.loads(call["arguments"]) == {"city": "Paris"}
    assert call["id"].endswith(".SIG123")                       # thought signature rides in the call id
    assert chunks[-1].finish_reason == "tool_calls" and chunks[-1].usage == (11, 7)


async def test_gemini_translates_tool_round_trip_and_restores_thought_signature():
    seen = {}
    req = ChatCompletionRequest(messages=[
        {"role": "user", "content": "w?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_abc.SIG123", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
        {"role": "tool", "tool_call_id": "call_abc.SIG123", "content": '{"temp_c": 21}'},
        {"role": "tool", "tool_call_id": "call_abc.SIG123", "content": "plain text result"}],
        tools=TOOLS, tool_choice={"type": "function", "function": {"name": "get_weather"}})

    def handler(r):
        seen["body"] = json.loads(r.content)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "21C"}]}, "finishReason": "STOP"}],
                                         "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1}})

    c = await make(GeminiProvider, handler).complete(req, "gemini-3.6-flash")
    contents = seen["body"]["contents"]
    assert contents[1] == {"role": "model", "parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Paris"}},
                                                       "thoughtSignature": "SIG123"}]}
    assert contents[2]["role"] == "user" and len(contents[2]["parts"]) == 2          # consecutive results share one turn
    assert contents[2]["parts"][0]["functionResponse"] == {"name": "get_weather", "response": {"temp_c": 21}}
    assert contents[2]["parts"][1]["functionResponse"]["response"] == {"result": "plain text result"}
    assert seen["body"]["toolConfig"] == {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["get_weather"]}}
    assert c.content == "21C" and c.tool_calls is None


async def test_gemini_complete_maps_function_call_to_tool_calls_finish():
    c = await make(GeminiProvider, lambda r: httpx.Response(200, json={
        "candidates": [{"content": {"parts": [{"functionCall": {"name": "get_weather", "args": {}}}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1}})).complete(ASK, "g")
    assert c.finish_reason == "tool_calls" and c.tool_calls[0]["function"]["name"] == "get_weather"


async def test_gemini_blocked_prompt_in_stream_is_a_bad_request():
    p = make(GeminiProvider, lambda r: httpx.Response(200, text=sse({"promptFeedback": {"blockReason": "SAFETY"}})))
    with pytest.raises(ProviderError) as e:
        await collect(p.stream(ASK, "g"))
    assert e.value.kind == "bad_request"


# ------------------------------------------------------------------ Anthropic
async def test_anthropic_stream_text_and_tool_use():
    seen = {}

    def handler(r):
        seen["body"] = json.loads(r.content)
        return httpx.Response(200, text=sse(
            {"type": "message_start", "message": {"usage": {"input_tokens": 15, "output_tokens": 1}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Let me check."}},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "tu_1", "name": "get_weather", "input": {}}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"city":'}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '"Paris"}'}},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 20}},
            {"type": "message_stop"}))

    chunks = await collect(make(AnthropicProvider, handler).stream(ASK, "claude-haiku-4-5"))
    assert seen["body"]["stream"] is True and seen["body"]["tools"][0]["input_schema"]["required"] == ["city"]
    assert text_of(chunks) == "Let me check."
    call = calls_of(chunks)[0]
    assert call["id"] == "tu_1" and call["name"] == "get_weather" and json.loads(call["arguments"]) == {"city": "Paris"}
    assert chunks[-1].finish_reason == "tool_calls" and chunks[-1].usage == (15, 20)


async def test_anthropic_error_event_overloaded_is_retryable():
    p = make(AnthropicProvider, lambda r: httpx.Response(200, text=sse({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})))
    with pytest.raises(ProviderError) as e:
        await collect(p.stream(ASK, "c"))
    assert e.value.retryable


async def test_anthropic_translates_tool_round_trip():
    seen = {}
    req = ChatCompletionRequest(messages=[
        {"role": "user", "content": "w?"},
        {"role": "assistant", "content": "checking", "tool_calls": [
            {"id": "tu_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
        {"role": "tool", "tool_call_id": "tu_1", "content": "sunny"}], tools=TOOLS, tool_choice="required")

    def handler(r):
        seen["body"] = json.loads(r.content)
        return httpx.Response(200, json={"content": [{"type": "text", "text": "Sunny!"}], "stop_reason": "end_turn",
                                         "usage": {"input_tokens": 4, "output_tokens": 2}})

    c = await make(AnthropicProvider, handler).complete(req, "claude-haiku-4-5")
    msgs = seen["body"]["messages"]
    assert msgs[1]["content"] == [{"type": "text", "text": "checking"},
                                  {"type": "tool_use", "id": "tu_1", "name": "get_weather", "input": {"city": "Paris"}}]
    assert msgs[2] == {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "sunny"}]}
    assert seen["body"]["tool_choice"] == {"type": "any"} and c.content == "Sunny!"


async def test_anthropic_complete_tool_use_block():
    c = await make(AnthropicProvider, lambda r: httpx.Response(200, json={
        "content": [{"type": "tool_use", "id": "tu_1", "name": "get_weather", "input": {"city": "Paris"}}],
        "stop_reason": "tool_use", "usage": {"input_tokens": 4, "output_tokens": 2}})).complete(ASK, "c")
    assert c.finish_reason == "tool_calls" and json.loads(c.tool_calls[0]["function"]["arguments"]) == {"city": "Paris"}


# ------------------------------------------------------------------ retries apply only before the first chunk
class Flaky:
    name = "flaky"

    def __init__(self, fail_first=0, die_after=None):
        self.fail_first, self.die_after, self.opened = fail_first, die_after, 0

    async def stream(self, request, model):
        self.opened += 1
        if self.opened <= self.fail_first:
            raise ProviderError("flaky", "boom", kind="unavailable", retryable=True)
        yield StreamChunk(content="a")
        if self.die_after is not None:
            raise ProviderError("flaky", "mid-stream", kind="unavailable", retryable=True)
        yield StreamChunk(finish_reason="stop", usage=(1, 1))


def reliability():
    async def nosleep(_):
        return None
    return Reliability(ReliabilitySettings(max_attempts=3), sleep=nosleep)


async def test_open_stream_retries_until_first_chunk():
    prov = Flaky(fail_first=2)
    first, rest, _, attempts = await reliability().open_stream(prov, ASK, "m")
    assert attempts == 3 and prov.opened == 3 and first.content == "a"
    assert [c.finish_reason async for c in rest] == ["stop"]


async def test_open_stream_gives_up_after_max_attempts():
    prov = Flaky(fail_first=99)
    with pytest.raises(ProviderError):
        await reliability().open_stream(prov, ASK, "m")
    assert prov.opened == 3


async def test_no_retry_once_stream_has_started():
    prov = Flaky(die_after=1)
    first, rest, _, attempts = await reliability().open_stream(prov, ASK, "m")
    assert attempts == 1
    with pytest.raises(ProviderError):
        async for _ in rest:
            pass
    assert prov.opened == 1                                      # the broken stream was NOT silently restarted


async def test_empty_stream_counts_as_failure():
    class Empty:
        name = "empty"

        async def stream(self, request, model):
            return
            yield  # pragma: no cover

    with pytest.raises(ProviderError) as e:
        await reliability().open_stream(Empty(), ASK, "m")
    assert e.value.kind == "invalid_response"
