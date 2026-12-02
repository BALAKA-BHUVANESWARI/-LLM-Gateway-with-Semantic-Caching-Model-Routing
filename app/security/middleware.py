"""One pure-ASGI middleware for the things that must wrap the whole request:

  - a request id on every response (a sane client-supplied X-Request-ID is kept; anything else is replaced)
  - the request body size limit, enforced WHILE the body streams in (a chunked upload without Content-Length is cut off too)
  - security headers
  - one audit event per /v1 call, written when the response has been fully sent (so a stream is audited when it ends,
    with its real duration, and a client that disconnects mid-stream is still audited)
"""
from __future__ import annotations

import re
import time
import uuid

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers, MutableHeaders

from .. import metrics
from .audit import outcome_for_status
from .auth import client_ip
from .runtime import Security

REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{8,64}$")
SECURITY_HEADERS = {"X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY"}
UI_CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; "
          "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
# Response headers worth keeping in the audit event: they say what the gateway DID, never what was said.
AUDITED_RESPONSE_HEADERS = {"x-model-used": "model", "x-cache": "cache", "x-routing-decision": "routing",
                            "x-routing-policy": "policy", "x-estimated-cost-usd": "cost_usd", "x-fallback-from": "fallback_from"}


class RequestTooLarge(HTTPException):
    def __init__(self, limit: int, seen: int | None = None) -> None:
        super().__init__(status_code=413, detail=f"request body exceeds {limit} bytes")
        self.limit, self.seen = limit, seen


def too_large_response(request: Request, exc: RequestTooLarge) -> JSONResponse:
    metrics.ACCESS_DENIED.labels("too_large").inc()
    request.state.audit_type = "request.rejected"
    request.state.audit_detail = {"reason": "body_too_large", "limit_bytes": exc.limit, **({"bytes": exc.seen} if exc.seen else {})}
    return JSONResponse({"error": {"message": f"Request body is larger than the {exc.limit} byte limit", "type": "invalid_request_error",
                                   "code": "request_too_large", "param": None}}, status_code=413)


class SecurityMiddleware:
    def __init__(self, app, security: Security) -> None:
        self.app, self.sec = app, security
        self.limit = security.cfg.request.max_body_bytes
        self.trusted = security.cfg.trusted_networks()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        state = scope.setdefault("state", {})
        headers = Headers(scope=scope)
        rid = headers.get("x-request-id", "")
        if not REQUEST_ID_RE.match(rid):
            rid = uuid.uuid4().hex
        state["request_id"] = rid
        started = time.perf_counter()
        info: dict = {"status": 500, "headers": {}}
        path = scope.get("path", "")

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                info["status"] = message["status"]
                out = MutableHeaders(scope=message)
                out["X-Request-ID"] = rid
                for name, value in SECURITY_HEADERS.items():
                    out.setdefault(name, value)
                if path.startswith("/v1/"):
                    out.setdefault("Cache-Control", "no-store")
                if path == "/ui":
                    out.setdefault("Content-Security-Policy", UI_CSP)
                for header, label in AUDITED_RESPONSE_HEADERS.items():
                    if header in out:
                        info["headers"][label] = out[header]
            await send(message)

        received = 0

        async def receive_wrapper():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.limit:
                    raise RequestTooLarge(self.limit, received)
            return message

        try:
            declared = headers.get("content-length", "")
            if declared.isdigit() and int(declared) > self.limit:        # refuse without reading a byte of it
                exc = RequestTooLarge(self.limit, int(declared))
                await too_large_response(Request(scope), exc)(scope, receive, send_wrapper)
            else:
                await self.app(scope, receive_wrapper, send_wrapper)
        finally:
            self._audit(scope, state, info, rid, started)

    def _audit(self, scope, state: dict, info: dict, rid: str, started: float) -> None:
        path = scope.get("path", "")
        if not path.startswith("/v1/"):                                  # health, metrics, /ui and /docs are not audited
            return
        cfg = self.sec.cfg.audit
        status = info["status"]
        outcome = outcome_for_status(status)
        kind = state.get("audit_type")
        if kind is None:
            if cfg.requests == "off" or (cfg.requests == "denied" and outcome == "success"):
                return
            kind = "request"
        principal = state.get("principal")
        route = scope.get("route")
        ip = client_ip(Request(scope), self.trusted)
        detail = {**info["headers"], **(state.get("audit_detail") or {})}
        key_id = principal.key_id if principal is not None else state.get("audit_key_id")
        # An event belongs to the team it CONCERNS, so a team admin can see what a platform admin did to their team
        # (key_id/role identify the actor; actor_team says which team the actor belongs to).
        target = detail.get("target_team")
        team = target if target and target != "*" else (principal.team if principal is not None else None)
        if principal is not None and team != principal.team:
            detail.setdefault("actor_team", principal.team)
        self.sec.audit.emit(
            kind, outcome=outcome, team=team, key_id=key_id,
            role=principal.role if principal is not None else None, auth=principal.auth if principal is not None else None,
            ip=ip, request_id=rid, method=scope.get("method"), path=getattr(route, "path", None) or path[:200], status=status,
            latency_ms=(time.perf_counter() - started) * 1000, detail=detail, flood_key=key_id or ip)
