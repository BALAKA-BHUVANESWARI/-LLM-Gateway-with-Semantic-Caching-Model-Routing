"""OpenAI adapter. Also used for Groq, which exposes an OpenAI-compatible API."""
from __future__ import annotations

from ..errors import INVALID_RESPONSE, ProviderError
from ..schemas.chat import ChatCompletionRequest
from .base import Completion, HTTPProvider, estimate_tokens


class OpenAIProvider(HTTPProvider):
    name = "openai"

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    def _build_body(self, request: ChatCompletionRequest, model: str) -> dict:
        body: dict = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
        }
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
        return Completion(content, finish, int(prompt), int(completion))
