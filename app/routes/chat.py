import json
import time
import uuid

from fastapi import APIRouter, Depends, Header, Request, Response
from fastapi.responses import StreamingResponse

from ..errors import GatewayError
from ..schemas.chat import ChatCompletionRequest, ChatCompletionResponse
from ..security.deps import authorize, security_of
from ..security.rbac import Principal, acting_team, validate_team_id  # noqa: F401  (validate_team_id: kept importable from here)
from ..security.validation import check_request

router = APIRouter()


def parse_bypass(value: str | None) -> bool:
    if value is None:
        return False
    v = value.strip().lower()
    if v in ("1", "true", "yes"):
        return True
    if v in ("0", "false", "no", ""):
        return False
    raise GatewayError(400, "invalid_cache_bypass", "X-Cache-Bypass must be true or false",
                       error_type="invalid_request_error")


def _sse(payload) -> bytes:
    return b"data: " + (payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()) + b"\n\n"


async def _stream_response(request: Request, body: ChatCompletionRequest, team_id: str, override: str | None):
    """OpenAI-compatible Server-Sent Events. Everything that can fail before the first chunk (validation, routing,
    limits, retries, fallback) is still a normal JSON HTTP error. After the first chunk the status is already 200, so
    a provider failure is delivered in-band as an error event followed by [DONE] (the partial text already sent stays)."""
    gw = request.app.state.gateway
    session, finisher = await gw.start_stream(body, team_id, override)
    cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())
    include_usage = bool(body.stream_options and body.stream_options.include_usage)

    def frame(delta: dict, finish=None, usage=None, choices=True) -> bytes:
        obj = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": session.model,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}] if choices else []}
        if usage is not None:
            obj["usage"] = {"prompt_tokens": usage[0], "completion_tokens": usage[1], "total_tokens": usage[0] + usage[1]}
        return _sse(obj)

    async def body_iter():
        yield frame({"role": "assistant", "content": ""})
        usage, finish = None, "stop"
        async for ev in finisher.events():
            if "chunk" in ev:
                c = ev["chunk"]
                delta: dict = {}
                if c.content:
                    delta["content"] = c.content
                if c.tool_calls:
                    delta["tool_calls"] = [{**tc, **({"type": "function"} if "id" in tc and "type" not in tc else {})}
                                           for tc in c.tool_calls]
                if delta:
                    yield frame(delta)
                if c.usage:
                    usage = c.usage
                if c.finish_reason:
                    finish = c.finish_reason
            elif "error" in ev:
                e = ev["error"]
                yield _sse({"error": {"message": e.message, "type": e.error_type, "code": e.code, "param": None}})
                yield _sse(b"[DONE]")
                return
            else:
                yield frame({}, finish=finish)
                if include_usage and usage is not None:
                    yield frame({}, usage=usage, choices=False)
                yield _sse(b"[DONE]")

    headers = {"X-Cache": session.cache, "X-Model-Used": session.model, "X-Routing-Decision": session.routing,
               "Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    if session.fallback_from:
        headers["X-Fallback-From"] = session.fallback_from
    if session.policy:
        headers["X-Routing-Policy"] = session.policy
    if session.rate and session.rate.remaining_requests is not None:
        headers["X-RateLimit-Remaining-Requests"] = str(session.rate.remaining_requests)
    return StreamingResponse(body_iter(), media_type="text/event-stream", headers=headers)


@router.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    response: Response,
    principal: Principal = Depends(authorize("chat")),
    x_team_id: str | None = Header(default=None),
    x_cache_bypass: str | None = Header(default=None),
    x_model_override: str | None = Header(default=None),
):
    team_id = acting_team(principal, x_team_id)          # with AUTH_MODE=required: the key's team; a different X-Team-Id is refused
    check_request(request, body, security_of(request).cfg, team_id)
    bypass = parse_bypass(x_cache_bypass)
    if body.stream:
        return await _stream_response(request, body, team_id, (x_model_override or "").strip() or None)
    result = await request.app.state.gateway.chat(body, team_id, bypass_cache=bypass,
                                                   model_override=(x_model_override or "").strip() or None)
    response.headers["X-Cache"] = result.cache
    if result.cache == "HIT-SEMANTIC" and result.similarity is not None:
        response.headers["X-Cache-Similarity"] = f"{result.similarity:.4f}"
    if result.cache == "HIT-SEMANTIC" and result.verifier_score is not None:
        response.headers["X-Cache-Verifier-Score"] = f"{result.verifier_score:.4f}"
    if result.source_id and request.app.state.gateway.settings.debug_headers:  # evaluation only
        response.headers["X-Cache-Source-Id"] = result.source_id
    response.headers["X-Model-Used"] = result.model
    response.headers["X-Routing-Decision"] = result.routing
    if result.policy:
        response.headers["X-Routing-Policy"] = result.policy
    if result.fallback_from:
        response.headers["X-Fallback-From"] = result.fallback_from
    if result.rate and result.rate.remaining_requests is not None:
        response.headers["X-RateLimit-Remaining-Requests"] = str(result.rate.remaining_requests)
    if result.budget:
        response.headers["X-Budget-Remaining-USD"] = f"{result.budget.remaining_usd:.6f}"
        if result.budget.warning is not None:
            response.headers["X-Budget-Warning"] = f"{100 * result.budget.warning:g}% of monthly budget used"
    response.headers["X-Estimated-Cost-USD"] = f"{result.cost.total_usd:.8f}"
    response.headers["X-Cost-Type"] = "simulated" if result.cost.simulated else "estimated"
    return result.response
