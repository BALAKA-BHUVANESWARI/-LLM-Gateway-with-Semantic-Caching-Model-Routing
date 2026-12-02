"""OpenAI adapter. Also used for Groq, which exposes an OpenAI-compatible API."""
from __future__ import annotations

import json
from typing import AsyncIterator

from ..errors import INVALID_RESPONSE, ProviderError
from ..schemas.chat import ChatCompletionRequest
from .base import Completion, HTTPProvider, StreamChunk, estimate_tokens


class OpenAIProvider(HTTPProvider):
    name = "openai"

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    @staticmethod
    def _message(m) -> dict:
        out: dict = {"role": m.role, "content": m.content if (m.content or m.role != "assistant") else None}
        if m.tool_calls:
            out["tool_calls"] = [tc.model_dump() for tc in m.tool_calls]
        if m.tool_call_id:
            out["tool_call_id"] = m.tool_call_id
        if m.name:
            out["name"] = m.name
        return out

    def _build_body(self, request: ChatCompletionRequest, model: str) -> dict:
        body: dict = {"model": model, "messages": [self._message(m) for m in request.messages]}
        if request.tools:
            body["tools"] = [t.model_dump(exclude_none=True) for t in request.tools]
            if request.tool_choice is not None:
                body["tool_choice"] = request.tool_choice
        for key, value in (
            ("temperature", request.temperature),
            ("top_p", request.top_p),
            ("max_tokens", request.max_tokens),
            ("stop", request.stop),
        ):
            if value is not None:
                body[key] = value
        if self.extra_body and model.startswith("openai/gpt-oss"):   # e.g. reasoning_effort for Groq's gpt-oss models
            body.update(self.extra_body)
        return body

    async def complete(self, request: ChatCompletionRequest, model: str) -> Completion:
        resp = await self._request("POST", "/chat/completions", json=self._build_body(request, model))
        data = self._json(resp)
        try:
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
            finish = choice.get("finish_reason") or "stop"
            tool_calls = choice["message"].get("tool_calls") or None
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ProviderError(
                self.name, "malformed completion payload", kind=INVALID_RESPONSE, retryable=True
            ) from None
        usage = data.get("usage") or {}
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        if prompt is None:
            prompt = sum(estimate_tokens(m.content) for m in request.messages)
        if completion is None:
            completion = estimate_tokens(content)
        return Completion(content, finish, int(prompt), int(completion), tool_calls)

    async def stream(self, request: ChatCompletionRequest, model: str) -> AsyncIterator[StreamChunk]:
        body = self._build_body(request, model)
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
        usage: tuple[int, int] | None = None
        finish: str | None = None
        emitted = ""
        async for data in self._sse("POST", "/chat/completions", json=body):
            if data == "[DONE]":
                break
            try:
                evt = json.loads(data)
            except ValueError:
                raise ProviderError(self.name, "malformed stream event", kind=INVALID_RESPONSE, retryable=True) from None
            if isinstance(evt.get("error"), dict):      # error reported inside the stream
                raise ProviderError(self.name, str(evt["error"].get("message", "stream error"))[:300],
                                    kind=INVALID_RESPONSE, retryable=True)
            u = evt.get("usage") or (evt.get("x_groq") or {}).get("usage")
            if u and u.get("prompt_tokens") is not None:
                usage = (int(u["prompt_tokens"]), int(u.get("completion_tokens") or 0))
            for choice in evt.get("choices") or []:
                delta = choice.get("delta") or {}
                text = delta.get("content") or ""
                calls = delta.get("tool_calls") or []
                finish = choice.get("finish_reason") or finish
                emitted += text
                if text or calls:
                    yield StreamChunk(content=text, tool_calls=calls)
        if finish is None:
            raise ProviderError(self.name, "stream ended before completion", kind=INVALID_RESPONSE, retryable=True)
        if usage is None:
            usage = (sum(estimate_tokens(m.content) for m in request.messages), estimate_tokens(emitted))
        yield StreamChunk(finish_reason=finish, usage=usage)
