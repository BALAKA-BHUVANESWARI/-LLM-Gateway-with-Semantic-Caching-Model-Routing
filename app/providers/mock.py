"""Mock provider: no network, no cost. Predefined answers, simulated latency/usage/errors."""
from __future__ import annotations

import asyncio
import json
import random
import time
from typing import AsyncIterator

from ..config import MockSettings
from ..errors import BAD_REQUEST, RATE_LIMIT, TIMEOUT, UNAVAILABLE, ProviderError
from ..schemas.chat import ChatCompletionRequest
from .base import Completion, HealthStatus, LLMProvider, StreamChunk, estimate_tokens

# (keywords that must all appear in the last user message, answer)
PREDEFINED = [
    (("capital", "france"), "The capital of France is Paris."),
    (("2", "+", "2"), "2 + 2 = 4."),
    (("python", "list", "tuple"), "Lists are mutable; tuples are immutable."),
    (("reverse", "string", "python"), "Use slicing: `s[::-1]`."),
]


class MockProvider(LLMProvider):
    name = "mock"

    def __init__(self, settings: MockSettings) -> None:
        self.settings = settings
        self.calls = 0
        self._rng = random.Random(settings.seed)

    def _answer(self, request: ChatCompletionRequest) -> str:
        last = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        lowered = last.lower()
        for keywords, answer in PREDEFINED:
            if all(k in lowered for k in keywords):
                return answer
        return f"Mock response to: {last[:200]}"

    def _mode(self) -> str:
        s = self.settings
        if s.error_rate and self._rng.random() < s.error_rate and s.mode == "success":
            return "failure"
        return s.mode

    def _tool_call(self, request: ChatCompletionRequest) -> list[dict] | None:
        """Deterministic tool use for tests: with tools offered and no tool result yet, call the forced
        tool (or the first one) with a placeholder value for every required string parameter."""
        if not request.tools or request.tool_choice == "none" or request.messages[-1].role == "tool":
            return None
        tool = next((t for t in request.tools if t.function.name == request.forced_tool()), request.tools[0]).function
        params = tool.parameters or {}
        args = {k: "mock" for k in params.get("required", [])}
        return [{"id": f"call_mock_{self.calls}", "type": "function",
                 "function": {"name": tool.name, "arguments": json.dumps(args)}}]

    def _answer_for(self, request: ChatCompletionRequest) -> str:
        if request.messages[-1].role == "tool":
            return f"Tool result received: {request.messages[-1].content[:200]}"
        return self._answer(request)

    async def stream(self, request: ChatCompletionRequest, model: str) -> AsyncIterator[StreamChunk]:
        c = await self.complete(request, model)     # same latency / error injection as a normal call
        fail_after = self.settings.stream_fail_after
        words = c.content.split(" ") if c.content else []
        pieces = [w + (" " if i < len(words) - 1 else "") for i, w in enumerate(words)]
        for i, text in enumerate(pieces):
            if fail_after is not None and i >= fail_after:
                raise ProviderError(self.name, "simulated mid-stream failure", kind=UNAVAILABLE, retryable=True)
            yield StreamChunk(content=text)
        for tc in c.tool_calls or []:
            args = tc["function"]["arguments"]
            half = max(1, len(args) // 2)   # split arguments to exercise client-side delta assembly
            yield StreamChunk(tool_calls=[{"index": 0, "id": tc["id"], "type": "function",
                                           "function": {"name": tc["function"]["name"], "arguments": args[:half]}}])
            yield StreamChunk(tool_calls=[{"index": 0, "function": {"arguments": args[half:]}}])
        yield StreamChunk(finish_reason=c.finish_reason, usage=(c.prompt_tokens, c.completion_tokens))

    async def complete(self, request: ChatCompletionRequest, model: str) -> Completion:
        self.calls += 1
        s = self.settings
        delay = s.latency_ms_by_model.get(model, s.latency_ms) + self._rng.uniform(0, s.latency_jitter_ms)
        if delay > 0:
            await asyncio.sleep(delay / 1000)

        mode = self._mode()
        if mode == "timeout":
            raise ProviderError(self.name, "simulated timeout", kind=TIMEOUT, retryable=True)
        if mode == "rate_limit":
            raise ProviderError(
                self.name, "simulated rate limit", kind=RATE_LIMIT, status_code=429,
                retryable=True, retry_after=s.retry_after_s,
            )
        if mode == "failure":
            raise ProviderError(
                self.name, "simulated provider failure", kind=UNAVAILABLE, status_code=503, retryable=True
            )
        if mode == "bad_request":
            raise ProviderError(
                self.name, "simulated bad request", kind=BAD_REQUEST, status_code=400, retryable=False
            )

        calls = self._tool_call(request)
        prompt = sum(estimate_tokens(m.content) for m in request.messages)
        if calls:
            return Completion("", "tool_calls", prompt, estimate_tokens(calls[0]["function"]["arguments"]), calls)
        content = self._answer_for(request)
        completion = estimate_tokens(content)
        if request.max_tokens and completion > request.max_tokens:
            return Completion(content, "length", prompt, request.max_tokens)
        return Completion(content, "stop", prompt, completion)

    async def health_check(self) -> HealthStatus:
        start = time.perf_counter()
        ok = self.settings.mode in ("success", "bad_request")
        return self._health(ok, start, f"mode={self.settings.mode}")
