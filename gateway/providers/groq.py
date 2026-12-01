"""Groq adapter (OpenAI-compatible API)."""
from __future__ import annotations

from ..errors import INVALID_RESPONSE, ProviderError
from ..schemas import ChatCompletionRequest, text_of
from .base import Completion, HTTPProvider, estimate_tokens


class GroqProvider(HTTPProvider):
    name = "groq"

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    def _build_body(self, request: ChatCompletionRequest, model: str) -> dict:
        body: dict = {
            "model": model,
            "messages": [{"role": m.role, "content": text_of(m.content)} for m in request.messages],
        }
        for key, value in (
            ("temperature", request.temperature),
            ("top_p", request.top_p),
            ("max_tokens", request.max_tokens),
            ("stop", request.stop),
        ):
            if value is not None:
                body[key] = value
        return body

    async def _complete(self, request: ChatCompletionRequest, model: str) -> Completion:
        resp = await self._request(
            "POST", "/chat/completions", json=self._build_body(request, model)
        )
        data = self._json(resp)
        try:
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
            finish = choice.get("finish_reason") or "stop"
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ProviderError(
                self.name, "malformed completion payload", kind=INVALID_RESPONSE, retryable=True
            ) from None
        usage = data.get("usage") or {}
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        if prompt is None:
            prompt = sum(estimate_tokens(text_of(m.content)) for m in request.messages)
        if completion is None:
            completion = estimate_tokens(content)
        return Completion(content, finish, int(prompt), int(completion))
