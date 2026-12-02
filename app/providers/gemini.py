"""Google AI Studio Gemini adapter (generateContent API -> neutral Completion)."""
from __future__ import annotations

import json
import uuid
from typing import AsyncIterator

from ..errors import BAD_REQUEST, INVALID_RESPONSE, ProviderError
from ..schemas.chat import ChatCompletionRequest
from .base import Completion, HTTPProvider, StreamChunk, estimate_tokens

_FINISH = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
}


_DROP_SCHEMA_KEYS = {"additionalProperties", "$schema", "strict", "default"}   # not accepted by Gemini's schema subset


def _clean_schema(node):
    if isinstance(node, dict):
        return {k: _clean_schema(v) for k, v in node.items() if k not in _DROP_SCHEMA_KEYS}
    if isinstance(node, list):
        return [_clean_schema(v) for v in node]
    return node


def _call_id(signature):
    """Gemini 3 needs the thought signature of a function call echoed back. OpenAI clients return tool-call ids
    unchanged, so the signature rides inside the id: call_<random>.<signature>."""
    base = f"call_{uuid.uuid4().hex[:12]}"
    return f"{base}.{signature}" if signature else base


class GeminiProvider(HTTPProvider):
    name = "gemini"
    health_path = "/models?pageSize=1"

    def _auth_headers(self) -> dict[str, str]:
        # Header instead of ?key= so the key never lands in URLs or logs.
        return {"x-goog-api-key": self._api_key}

    def _build_body(self, request: ChatCompletionRequest) -> dict:
        system = [m.content for m in request.messages if m.role == "system"]
        contents: list[dict] = []
        names: dict[str, str] = {}      # tool_call_id -> function name, to label tool results

        def add(role, parts):
            if contents and contents[-1]["role"] == role and role == "user":   # merge consecutive user turns (tool results)
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": role, "parts": parts})

        for m in request.messages:
            if m.role == "system":
                continue
            if m.role == "tool":
                name = m.name or names.get(m.tool_call_id or "", "tool")
                try:
                    payload = json.loads(m.content)
                except ValueError:
                    payload = m.content
                add("user", [{"functionResponse": {"name": name, "response": payload if isinstance(payload, dict) else {"result": payload}}}])
            elif m.role == "assistant" and m.tool_calls:
                parts = [{"text": m.content}] if m.content else []
                for tc in m.tool_calls:
                    names[tc.id] = tc.function.name
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except ValueError:
                        raise ProviderError(self.name, "tool call arguments are not valid JSON", kind=BAD_REQUEST) from None
                    part = {"functionCall": {"name": tc.function.name, "args": args}}
                    if "." in tc.id:
                        part["thoughtSignature"] = tc.id.split(".", 1)[1]
                    parts.append(part)
                add("model", parts)
            else:
                add("model" if m.role == "assistant" else "user", [{"text": m.content}])
        if not contents:
            raise ProviderError(self.name, "at least one user message is required", kind=BAD_REQUEST)
        body: dict = {"contents": contents}
        if system:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system)}]}
        if request.tools:
            decls = []
            for t in request.tools:
                d = {"name": t.function.name}
                if t.function.description:
                    d["description"] = t.function.description
                if t.function.parameters and t.function.parameters.get("properties"):
                    d["parameters"] = _clean_schema(t.function.parameters)
                decls.append(d)
            body["tools"] = [{"functionDeclarations": decls}]
            tc = request.tool_choice
            if tc is not None:
                mode = {"none": "NONE", "auto": "AUTO", "required": "ANY"}.get(tc) if isinstance(tc, str) else "ANY"
                cfg = {"mode": mode}
                if request.forced_tool():
                    cfg["allowedFunctionNames"] = [request.forced_tool()]
                body["toolConfig"] = {"functionCallingConfig": cfg}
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

    @staticmethod
    def _tool_call(part):
        fc = part["functionCall"]
        return {"id": _call_id(part.get("thoughtSignature")), "type": "function",
                "function": {"name": fc.get("name", ""), "arguments": json.dumps(fc.get("args") or {})}}

    async def complete(self, request: ChatCompletionRequest, model: str) -> Completion:
        path = f"/models/{model.removeprefix('models/')}:generateContent"
        data = self._json(await self._request("POST", path, json=self._build_body(request)))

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
        content = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought"))
        finish = _FINISH.get(cand.get("finishReason", "STOP"), "stop")
        tool_calls = [self._tool_call(p) for p in parts if isinstance(p, dict) and "functionCall" in p] or None
        if tool_calls and finish == "stop":
            finish = "tool_calls"

        usage = data.get("usageMetadata") or {}
        prompt = usage.get("promptTokenCount")
        # Thinking tokens are billed as output tokens.
        completion = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
        if prompt is None:
            prompt = sum(estimate_tokens(m.content) for m in request.messages)
        if not usage:
            completion = estimate_tokens(content)
        return Completion(content, finish, int(prompt), int(completion), tool_calls)

    async def stream(self, request: ChatCompletionRequest, model: str) -> AsyncIterator[StreamChunk]:
        path = f"/models/{model.removeprefix('models/')}:streamGenerateContent?alt=sse"
        finish = None
        usage = None
        emitted, n_calls = "", 0
        async for data in self._sse("POST", path, json=self._build_body(request)):
            try:
                evt = json.loads(data)
            except ValueError:
                raise ProviderError(self.name, "malformed stream event", kind=INVALID_RESPONSE, retryable=True) from None
            if isinstance(evt.get("error"), dict):
                raise ProviderError(self.name, str(evt["error"].get("message", "stream error"))[:300],
                                    kind=INVALID_RESPONSE, retryable=True)
            meta = evt.get("usageMetadata")
            if meta and meta.get("promptTokenCount") is not None:
                usage = (int(meta["promptTokenCount"]),
                         int(meta.get("candidatesTokenCount", 0)) + int(meta.get("thoughtsTokenCount", 0)))
            cands = evt.get("candidates") or []
            if not cands:
                reason = (evt.get("promptFeedback") or {}).get("blockReason")
                if reason:
                    raise ProviderError(self.name, f"prompt blocked: {reason}", kind=BAD_REQUEST)
                continue
            cand = cands[0]
            text, calls = "", []
            for part in (cand.get("content") or {}).get("parts") or []:
                if not isinstance(part, dict) or part.get("thought"):
                    continue
                if "text" in part:
                    text += part["text"]
                elif "functionCall" in part:
                    calls.append({"index": n_calls, **self._tool_call(part)})
                    n_calls += 1
            if cand.get("finishReason"):
                finish = _FINISH.get(cand["finishReason"], "stop")
            emitted += text
            if text or calls:
                yield StreamChunk(content=text, tool_calls=calls)
        if finish is None:
            raise ProviderError(self.name, "stream ended before completion", kind=INVALID_RESPONSE, retryable=True)
        if n_calls and finish == "stop":
            finish = "tool_calls"
        if usage is None:
            usage = (sum(estimate_tokens(m.content) for m in request.messages), estimate_tokens(emitted))
        yield StreamChunk(finish_reason=finish, usage=usage)
