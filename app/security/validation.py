"""Limits on what one chat request may contain, and what a team may ask for. Everything here is refused BEFORE a provider
is called or a token is reserved. (The body-size limit lives in the middleware: it must act while the body streams in.)"""
from __future__ import annotations

import json

from fastapi import Request

from ..schemas.chat import ChatCompletionRequest
from .config import SecurityConfig
from .deps import deny


def check_request(request: Request, body: ChatCompletionRequest, cfg: SecurityConfig, team: str) -> None:
    lim, access = cfg.request, cfg.access_for(team)

    def too_big(message: str, reason: str):
        deny(request, 400, "request_limit_exceeded", message, reason=reason, metric="request_limit",
             error_type="invalid_request_error", audit_type="request.rejected")

    if len(body.messages) > lim.max_messages:
        too_big(f"messages: at most {lim.max_messages} per request (got {len(body.messages)})", "max_messages")
    total = 0
    for i, m in enumerate(body.messages):
        size = len(m.content) + sum(len(tc.function.name) + len(tc.function.arguments) for tc in (m.tool_calls or []))
        if size > lim.max_message_chars:
            too_big(f"messages[{i}]: at most {lim.max_message_chars} characters per message (got {size})", "max_message_chars")
        total += size
    if total > lim.max_total_chars:
        too_big(f"messages: at most {lim.max_total_chars} characters in total (got {total})", "max_total_chars")

    if body.tools:
        if not access.allow_tools:
            deny(request, 403, "feature_not_allowed", "Tool calling is not enabled for this team", reason="tools", metric="tools")
        schema_chars = len(json.dumps([t.model_dump(exclude_none=True) for t in body.tools]))
        if schema_chars > lim.max_tool_schema_chars:
            too_big(f"tools: at most {lim.max_tool_schema_chars} characters of tool definitions (got {schema_chars})", "max_tool_schema_chars")
    if body.stream and not access.allow_streaming:
        deny(request, 403, "feature_not_allowed", "Streaming is not enabled for this team", reason="streaming", metric="streaming")
    if len(body.stop_list() or []) > lim.max_stop_sequences:
        too_big(f"stop: at most {lim.max_stop_sequences} sequences", "max_stop_sequences")
    if body.max_tokens is not None and body.max_tokens > access.max_tokens:
        deny(request, 400, "max_tokens_too_large", f"max_tokens: at most {access.max_tokens} for this team (got {body.max_tokens})",
             reason="max_tokens", metric="max_tokens", error_type="invalid_request_error", audit_type="request.rejected")
