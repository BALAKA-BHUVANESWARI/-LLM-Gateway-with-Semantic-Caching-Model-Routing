"""Anthropic Messages API adapter."""
from __future__ import annotations

from ..errors import BAD_REQUEST, INVALID_RESPONSE, ProviderError
from ..schemas.chat import ChatCompletionRequest
from .base import Completion, HTTPProvider

DEFAULT_MAX_TOKENS = 1024  # Anthropic requires max_tokens; used when the client omits it
_FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}


class AnthropicProvider(HTTPProvider):
    name = "anthropic"

    def _auth_headers(self) -> dict[str, str]:
        return {"x-api-key": self._api_key, "anthropic-version": "2023-06-01"}

    def _build_body(self, request: ChatCompletionRequest, model: str) -> dict:
        system = [m.content for m in request.messages if m.role == "system"]
        messages = [{"role": m.role, "content": m.content} for m in request.messages if m.role != "system"]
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
            usage = data["usage"]
            prompt, completion = int(usage["input_tokens"]), int(usage["output_tokens"])
        except (KeyError, TypeError, AttributeError, ValueError):
            raise ProviderError(
                self.name, "malformed message payload", kind=INVALID_RESPONSE, retryable=True
            ) from None
        return Completion(content, _FINISH.get(data.get("stop_reason"), "stop"), prompt, completion)
