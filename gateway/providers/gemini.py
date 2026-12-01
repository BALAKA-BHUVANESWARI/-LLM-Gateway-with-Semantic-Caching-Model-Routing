"""Google AI Studio Gemini adapter (generateContent API -> common format)."""
from __future__ import annotations

from ..errors import BAD_REQUEST, INVALID_RESPONSE, ProviderError
from ..schemas import ChatCompletionRequest, text_of
from .base import Completion, HTTPProvider, estimate_tokens

_FINISH = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
}


def _strip_models_prefix(model: str) -> str:
    return model.removeprefix("models/")


class GeminiProvider(HTTPProvider):
    name = "gemini"
    health_path = "/models?pageSize=1"

    def _auth_headers(self) -> dict[str, str]:
        # Header instead of ?key= so the key never lands in URLs or logs.
        return {"x-goog-api-key": self._api_key or ""}

    def _build_body(self, request: ChatCompletionRequest) -> dict:
        system = [text_of(m.content) for m in request.messages if m.role == "system"]
        contents = [
            {
                "role": "model" if m.role == "assistant" else "user",
                "parts": [{"text": text_of(m.content)}],
            }
            for m in request.messages
            if m.role != "system"
        ]
        if not contents:
            raise ProviderError(
                self.name, "at least one user/assistant message is required", kind=BAD_REQUEST
            )
        body: dict = {"contents": contents}
        if system:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system)}]}
        gen = {
            k: v
            for k, v in (
                ("temperature", request.temperature),
                ("topP", request.top_p),
                ("maxOutputTokens", request.max_tokens),
                ("stopSequences", request.stop_list()),
            )
            if v is not None
        }
        if gen:
            body["generationConfig"] = gen
        return body

    async def _complete(self, request: ChatCompletionRequest, model: str) -> Completion:
        body = self._build_body(request)
        resp = await self._request(
            "POST", f"/models/{_strip_models_prefix(model)}:generateContent", json=body
        )
        data = self._json(resp)

        candidates = data.get("candidates") or []
        if not candidates:
            reason = (data.get("promptFeedback") or {}).get("blockReason")
            if reason:
                raise ProviderError(self.name, f"prompt blocked: {reason}", kind=BAD_REQUEST)
            raise ProviderError(
                self.name, "response contained no candidates", kind=INVALID_RESPONSE, retryable=True
            )
        cand = candidates[0]
        parts = (cand.get("content") or {}).get("parts") or []
        content = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        finish = _FINISH.get(cand.get("finishReason", "STOP"), "stop")

        usage = data.get("usageMetadata") or {}
        prompt = usage.get("promptTokenCount")
        # Thinking tokens are billed as output tokens.
        completion = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
        if prompt is None:
            prompt = sum(estimate_tokens(text_of(m.content)) for m in request.messages)
        if not usage:
            completion = estimate_tokens(content)
        return Completion(content, finish, int(prompt), int(completion))
