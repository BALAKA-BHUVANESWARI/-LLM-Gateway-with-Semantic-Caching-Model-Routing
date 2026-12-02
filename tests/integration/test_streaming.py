"""Streaming (SSE) and tool-calling through the HTTP API, using the mock provider (no network, no cost)."""
import json

URL = "/v1/chat/completions"
BODY = {"model": "mock-cheap", "temperature": 0,
        "messages": [{"role": "user", "content": "What is the capital of France?"}]}
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


def sse_events(resp):
    """Parse a text/event-stream body into a list of JSON objects (the literal [DONE] is kept as a string)."""
    events = []
    for block in resp.text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        assert block.startswith("data: "), block
        payload = block[6:]
        events.append(payload if payload == "[DONE]" else json.loads(payload))
    return events


def assemble(events):
    """Rebuild text and tool calls from chunk deltas, the way an OpenAI client does."""
    text, calls, finish = "", {}, None
    for e in events:
        if e == "[DONE]" or "choices" not in e or not e["choices"]:
            continue
        ch = e["choices"][0]
        text += ch["delta"].get("content") or ""
        for tc in ch["delta"].get("tool_calls") or []:
            slot = calls.setdefault(tc["index"], {"id": None, "name": "", "arguments": ""})
            slot["id"] = tc.get("id") or slot["id"]
            slot["name"] += (tc.get("function") or {}).get("name", "")
            slot["arguments"] += (tc.get("function") or {}).get("arguments", "")
        finish = ch["finish_reason"] or finish
    return text, calls, finish


# ---------------------------------------------------------------- streaming
def test_stream_is_openai_compatible_sse(make_client):
    r = make_client().post(URL, json={**BODY, "stream": True})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    ev = sse_events(r)
    assert ev[-1] == "[DONE]"
    assert ev[0]["object"] == "chat.completion.chunk" and ev[0]["choices"][0]["delta"]["role"] == "assistant"
    assert len({e["id"] for e in ev if e != "[DONE]"}) == 1                      # one id for the whole stream
    text, calls, finish = assemble(ev)
    assert text == "The capital of France is Paris." and finish == "stop" and not calls
    assert sum(1 for e in ev if e != "[DONE]" and e["choices"] and e["choices"][0]["delta"].get("content")) > 1  # several chunks
    assert r.headers["X-Cache"] == "BYPASS" and r.headers["X-Model-Used"] == "mock-cheap"
    assert "usage" not in json.dumps(ev[:-1])                                     # no usage unless asked for


def test_stream_options_include_usage_adds_final_usage_chunk(make_client):
    ev = sse_events(make_client().post(URL, json={**BODY, "stream": True, "stream_options": {"include_usage": True}}))
    usage_chunk = ev[-2]
    assert usage_chunk["choices"] == [] and usage_chunk["usage"]["total_tokens"] > 0
    assert ev[-1] == "[DONE]"


def test_stream_options_requires_stream(make_client):
    r = make_client().post(URL, json={**BODY, "stream_options": {"include_usage": True}})
    assert r.status_code == 400 and "stream_options requires stream" in r.json()["error"]["message"]


def test_stream_errors_before_first_chunk_are_normal_http_errors(make_client):
    r = make_client(MOCK_MODE="bad_request").post(URL, json={**BODY, "stream": True})
    assert r.status_code == 400 and r.json()["error"]["code"] == "provider_rejected_request"
    r = make_client(MOCK_MODE="failure").post(URL, json={**BODY, "stream": True})
    assert r.status_code == 502 and "text/event-stream" not in r.headers["content-type"]
    r = make_client().post(URL, json={**BODY, "model": "gpt-99", "stream": True})
    assert r.status_code == 400 and r.json()["error"]["code"] == "model_not_found"


def test_provider_failure_mid_stream_is_reported_in_band_and_partial_text_is_kept(make_client):
    r = make_client(MOCK_STREAM_FAIL_AFTER="2").post(URL, json={**BODY, "stream": True})
    assert r.status_code == 200                                   # headers were already sent
    ev = sse_events(r)
    assert ev[-1] == "[DONE]" and "error" in ev[-2] and ev[-2]["error"]["code"] == "unavailable"
    text, _, finish = assemble(ev[:-2])
    assert text == "The capital " and finish is None             # two words arrived; no fake "stop" was invented


def test_stream_with_no_failure_after_threshold_is_unaffected(make_client):
    ev = sse_events(make_client(MOCK_STREAM_FAIL_AFTER="50").post(URL, json={**BODY, "stream": True}))
    assert assemble(ev)[0] == "The capital of France is Paris." and "error" not in json.dumps(ev)


def test_streaming_requests_bypass_the_cache(make_cached_client):
    c = make_cached_client()
    assert c.post(URL, json={**BODY, "stream": True}).headers["X-Cache"] == "BYPASS"
    assert c.post(URL, json={**BODY, "stream": True}).headers["X-Cache"] == "BYPASS"   # nothing was stored
    assert c.post(URL, json=BODY).headers["X-Cache"] == "MISS"                          # so a normal call still misses
    assert c.post(URL, json=BODY).headers["X-Cache"] == "HIT-EXACT"                     # and does cache itself
    assert c.post(URL, json={**BODY, "stream": True}).headers["X-Cache"] == "BYPASS"   # but a stream never reads it


def test_auto_routed_stream_picks_a_model_and_reports_it(make_client):
    r = make_client().post(URL, json={"messages": BODY["messages"], "stream": True})
    assert r.status_code == 200 and r.headers["X-Model-Used"] and r.headers["X-Routing-Decision"]
    assert assemble(sse_events(r))[2] == "stop"


# ---------------------------------------------------------------- tool calling
def test_tool_call_response_shape(make_client):
    r = make_client().post(URL, json={**BODY, "tools": [WEATHER]})
    assert r.status_code == 200
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls" and choice["message"]["content"] is None
    call = choice["message"]["tool_calls"][0]
    assert call["type"] == "function" and call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "mock"}


def test_tool_result_round_trip_returns_a_normal_answer(make_client):
    c = make_client()
    first = c.post(URL, json={**BODY, "tools": [WEATHER]}).json()["choices"][0]["message"]
    msgs = [*BODY["messages"], first,
            {"role": "tool", "tool_call_id": first["tool_calls"][0]["id"], "content": '{"temp_c": 21}'}]
    r = c.post(URL, json={**BODY, "tools": [WEATHER], "messages": msgs})
    assert r.status_code == 200
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "stop" and "21" in choice["message"]["content"]
    assert "tool_calls" not in choice["message"]


def test_tool_choice_none_and_forced_function(make_client):
    c = make_client()
    other = {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}
    none = c.post(URL, json={**BODY, "tools": [WEATHER], "tool_choice": "none"}).json()["choices"][0]
    assert none["finish_reason"] == "stop"
    forced = c.post(URL, json={**BODY, "tools": [WEATHER, other],
                               "tool_choice": {"type": "function", "function": {"name": "get_time"}}}).json()
    assert forced["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_time"


def test_streamed_tool_call_deltas_assemble_into_valid_json(make_client):
    r = make_client().post(URL, json={**BODY, "tools": [WEATHER], "stream": True})
    ev = sse_events(r)
    text, calls, finish = assemble(ev)
    assert finish == "tool_calls" and text == ""
    assert calls[0]["name"] == "get_weather" and calls[0]["id"]
    assert json.loads(calls[0]["arguments"]) == {"city": "mock"}
    first_call_delta = next(e["choices"][0]["delta"]["tool_calls"][0] for e in ev
                            if e != "[DONE]" and e["choices"] and e["choices"][0]["delta"].get("tool_calls"))
    assert first_call_delta["type"] == "function" and first_call_delta["index"] == 0


def test_tool_requests_are_never_cached(make_cached_client):
    c = make_cached_client()
    body = {**BODY, "tools": [WEATHER]}
    assert c.post(URL, json=body).headers["X-Cache"] == "MISS"
    assert c.post(URL, json=body).headers["X-Cache"] == "MISS"            # identical request, still not served from cache
    with_result = {**BODY, "messages": [*BODY["messages"],
                   {"role": "assistant", "content": None, "tool_calls": [
                       {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]},
                   {"role": "tool", "tool_call_id": "c1", "content": "sunny"}]}
    assert c.post(URL, json=with_result).headers["X-Cache"] == "MISS"
    assert c.post(URL, json=with_result).headers["X-Cache"] == "MISS"


def test_tool_validation_errors(make_client):
    c = make_client()
    r = c.post(URL, json={**BODY, "tools": [WEATHER], "tool_choice": {"type": "function", "function": {"name": "nope"}}})
    assert r.status_code == 400 and "not in tools" in r.json()["error"]["message"]
    r = c.post(URL, json={**BODY, "tools": [WEATHER], "tool_choice": "sometimes"})
    assert r.status_code == 400
    r = c.post(URL, json={**BODY, "tools": [{"type": "function", "function": {"name": "bad name!"}}]})
    assert r.status_code == 400
    r = c.post(URL, json={**BODY, "messages": [{"role": "tool", "content": "x"}]})        # tool message without a call id
    assert r.status_code == 400 and "tool_call_id" in r.json()["error"]["message"]
    r = c.post(URL, json={**BODY, "messages": [{"role": "user", "content": "hi", "tool_calls": []}]})
    assert r.status_code in (200, 400)                                                    # empty list is harmless; must not crash


def test_stream_settles_usage_for_limits(make_limits_client):
    c = make_limits_client("default: {requests_per_minute: 100, tokens_per_minute: 100000, monthly_budget_usd: 10}\n")
    h = {"X-Team-Id": "stream-team"}
    assert c.get("/v1/usage", headers=h).json()["spent_usd"] == 0
    assert c.post(URL, json={**BODY, "stream": True}, headers=h).status_code == 200
    spent = c.get("/v1/usage", headers=h).json()["spent_usd"]
    assert 0 < spent < 0.001           # billed for what ran (a few mock tokens), not left holding the worst-case reservation
