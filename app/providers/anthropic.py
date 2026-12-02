"""Anthropic Messages API adapter."""
from __future__ import annotations

import json
from typing import AsyncIterator

from ..errors import BAD_REQUEST, INVALID_RESPONSE, ProviderError
from ..schemas.chat import ChatCompletionRequest
from .base import Completion, HTTPProvider, StreamChunk, estimate_tokens

DEFAULT_MAX_TOKENS = 1024  # Anthropic requires max_tokens; used when the client omits it
_FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "tool_use": "tool_calls"}


class AnthropicProvider(HTTPProvider):
    name = "anthropic"

    def _auth_headers(self) -> dict[str, str]:
        return {"x-api-key": self._api_key, "anthropic-version": "2023-06-01"}

    def _build_body(self, request: ChatCompletionRequest, model: str) -> dict:
        system = [m.content for m in request.messages if m.role == "system"]
        messages: list[dict] = []
        for m in request.messages:
            if m.role == "system":
                continue
            if m.role == "tool":     # tool results are user-turn blocks; consecutive ones share one turn
                block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
                if messages and messages[-1]["role"] == "user" and isinstance(messages[-1]["content"], list):
                    messages[-1]["content"].append(block)
                else:
                    messages.append({"role": "user", "content": [block]})
            elif m.role == "assistant" and m.tool_calls:
                blocks = [{"type": "text", "text": m.content}] if m.content else []
                for tc in m.tool_calls:
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except ValueError:
                        raise ProviderError(self.name, "tool call arguments are not valid JSON", kind=BAD_REQUEST) from None
                    blocks.append({"type": "tool_use", "id": tc.id, "name": tc.function.name, "input": args})
                messages.append({"role": "assistant", "content": blocks})
            else:
                messages.append({"role": m.role, "content": m.content})
        if not messages:
            raise ProviderError(self.name, "at least one user message is required", kind=BAD_REQUEST)
        if request.temperature is not None and request.temperature > 1:
            # OpenAI allows 0-2, Anthropic 0-1; fail loudly rather than silently clamp.
            raise ProviderError(self.name, "temperature must be <= 1 for Anthropic models", kind=BAD_REQUEST)
        body: dict = {
            "model": model,
            "max_tokens": request.max_tokens or DEFAULT_MAX_TOKENS,
            "messages": messages,
        }
        if request.tools and request.tool_choice != "none":     # Anthropic has no portable "none": just omit the tools
            body["tools"] = [{"name": t.function.name, "description": t.function.description or "",
                              "input_schema": t.function.parameters or {"type": "object", "properties": {}}}
                             for t in request.tools]
            tc = request.tool_choice
            if tc == "required":
                body["tool_choice"] = {"type": "any"}
            elif request.forced_tool():
                body["tool_choice"] = {"type": "tool", "name": request.forced_tool()}
            elif tc == "auto":
                body["tool_choice"] = {"type": "auto"}
        if system:
            body["system"] = "\n\n".join(system)
        for key, value in (
            ("temperature", request.temperature),
            ("top_p", request.top_p),
            ("stop_sequences", request.stop_list()),
        ):
            if value is not None:
                body[key] = value
        return body

    async def complete(self, request: ChatCompletionRequest, model: str) -> Completion:
        resp = await self._request("POST", "/messages", json=self._build_body(request, model))
        data = self._json(resp)
        try:
            blocks = data["content"]
            content = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            tool_calls = [{"id": b["id"], "type": "function",
                           "function": {"name": b["name"], "arguments": json.dumps(b.get("input") or {})}}
                          for b in blocks if b.get("type") == "tool_use"] or None
            usage = data["usage"]
            prompt, completion = int(usage["input_tokens"]), int(usage["output_tokens"])
        except (KeyError, TypeError, AttributeError, ValueError):
            raise ProviderError(
                self.name, "malformed message payload", kind=INVALID_RESPONSE, retryable=True
            ) from None
        return Completion(content, _FINISH.get(data.get("stop_reason"), "stop"), prompt, completion, tool_calls)

    async def stream(self, request: ChatCompletionRequest, model: str) -> AsyncIterator[StreamChunk]:
        body = self._build_body(request, model)
        body["stream"] = True
        prompt = out = 0
        finish = None
        emitted = ""
        slots: dict[int, int] = {}        # Anthropic content-block index -> OpenAI tool_call index
        async for data in self._sse("POST", "/messages", json=body):
            try:
                evt = json.loads(data)
            except ValueError:
                raise ProviderError(self.name, "malformed stream event", kind=INVALID_RESPONSE, retryable=True) from None
            kind = evt.get("type")
            if kind == "error":
                err = evt.get("error") or {}
                raise ProviderError(self.name, str(err.get("message", "stream error"))[:300],
                                    kind=INVALID_RESPONSE, retryable=err.get("type") in ("overloaded_error", "api_error"))
            if kind == "message_start":
                prompt = int(((evt.get("message") or {}).get("usage") or {}).get("input_tokens", 0))
            elif kind == "content_block_start":
                block = evt.get("content_block") or {}
                if block.get("type") == "tool_use":
                    slots[evt["index"]] = len(slots)
                    yield StreamChunk(tool_calls=[{"index": slots[evt["index"]], "id": block["id"], "type": "function",
                                                   "function": {"name": block["name"], "arguments": ""}}])
            elif kind == "content_block_delta":
                delta = evt.get("delta") or {}
                if delta.get("type") == "text_delta":
                    emitted += delta.get("text", "")
                    yield StreamChunk(content=delta.get("text", ""))
                elif delta.get("type") == "input_json_delta" and evt.get("index") in slots:
                    yield StreamChunk(tool_calls=[{"index": slots[evt["index"]],
                                                   "function": {"arguments": delta.get("partial_json", "")}}])
            elif kind == "message_delta":
                finish = _FINISH.get((evt.get("delta") or {}).get("stop_reason"), "stop")
                out = int((evt.get("usage") or {}).get("output_tokens", out))
        if finish is None:
            raise ProviderError(self.name, "stream ended before completion", kind=INVALID_RESPONSE, retryable=True)
        yield StreamChunk(finish_reason=finish, usage=(prompt, out or estimate_tokens(emitted)))
