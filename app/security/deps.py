"""FastAPI glue: `Depends(authorize("chat"))` gives a route the authenticated Principal, or refuses the call."""
from __future__ import annotations

from fastapi import Depends, Header, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .. import metrics
from ..errors import GatewayError
from .rbac import Principal

# auto_error=False: we write our own 401 (OpenAI-style body). Declaring the scheme gives /docs its "Authorize" button.
_bearer = HTTPBearer(auto_error=False, description="A gateway API key (llmgw_<id>_<secret>). Only checked when AUTH_MODE=required.")


def deny(request: Request, status: int, code: str, message: str, *, reason: str, metric: str,
         error_type: str = "permission_error", audit_type: str = "access.denied"):
    """Refuse a request: metric + audit event (typed, with the reason) + the client-facing error. Never returns."""
    metrics.ACCESS_DENIED.labels(metric).inc()
    request.state.audit_type, request.state.audit_detail = audit_type, {"reason": reason}
    raise GatewayError(status, code, message, error_type=error_type)


# Refusals raised below the route layer (rbac, the router, the limits service) are plain GatewayErrors. The error handler
# maps their codes here so EVERY permission refusal is typed `access.denied` in the audit log and counted in the metric.
ACCESS_CODES = {"model_not_allowed": "model", "team_mismatch": "team_mismatch", "unknown_team": "unknown_team"}


def classify_refusal(request: Request, exc: GatewayError) -> None:
    """Called for every GatewayError. A permission refusal that nobody typed yet is typed now."""
    reason = ACCESS_CODES.get(exc.code)
    if reason is None or getattr(request.state, "audit_type", None) is not None:
        return
    metrics.ACCESS_DENIED.labels(reason).inc()
    request.state.audit_type, request.state.audit_detail = "access.denied", {"reason": reason}


def security_of(request: Request):
    return request.app.state.security


def authorize(*scopes: str):
    """Dependency factory. The principal is stored on the request first, so a refusal is audited with who was refused."""

    async def dependency(request: Request, creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
                         x_team_id: str | None = Header(default=None)) -> Principal:
        principal = await security_of(request).auth.authenticate(request, creds.credentials if creds else None, x_team_id)
        request.state.principal = principal
        for scope in scopes:
            if not principal.can(scope):
                deny(request, 403, "insufficient_scope", f"This API key does not have the '{scope}' permission",
                     reason=f"scope:{scope}", metric="scope")
        return principal

    return dependency


def require_auth_enabled(request: Request) -> None:
    """Key management and the audit API only make sense when keys are checked. With AUTH_MODE=off anybody could mint a key
    that would become valid the day auth is switched on, so these endpoints refuse to exist until then."""
    if not security_of(request).auth.required:
        deny(request, 409, "auth_disabled", "This endpoint needs AUTH_MODE=required (API keys are not checked right now)",
             reason="auth_off", metric="auth_disabled", error_type="invalid_request_error")
