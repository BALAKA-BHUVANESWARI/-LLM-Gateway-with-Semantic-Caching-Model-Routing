from dataclasses import asdict

from fastapi import APIRouter, Depends, Header, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST
from starlette.concurrency import run_in_threadpool

from .. import metrics
from ..errors import GatewayError
from ..security.deps import authorize, deny, security_of
from ..security.rbac import Principal, acting_team

router = APIRouter()


@router.get("/health")
async def health():
    """Liveness: the process is up. Public (the Docker healthcheck uses it)."""
    return {"status": "ok"}


@router.get("/health/providers")
async def provider_health(request: Request, _: Principal = Depends(authorize("health"))):
    """Runs each provider's health check (cheap model-list calls; no tokens are spent). Admin only: it makes outbound calls."""
    gw = request.app.state.gateway
    out = {}
    for name, p in gw.providers.items():
        br = gw.reliability.breaker(name)
        out[name] = {**asdict(await p.health_check()), "circuit": br.state, "consecutive_failures": br.failures,
                     "circuit_reopens_in_s": round(br.remaining_open_s(), 1)}
    return out


@router.get("/v1/models")
async def list_models(request: Request, principal: Principal = Depends(authorize("models")),
                      x_team_id: str | None = Header(default=None)):
    """The models configured on this gateway. With AUTH_MODE=required, only the ones the caller's team may use."""
    gw = request.app.state.gateway
    allowed = None
    if principal.auth != "off" and gw.router is not None:
        allowed = gw.router.policy_for(acting_team(principal, x_team_id)).allowed_models
    return {
        "object": "list",
        "data": [
            {"id": name, "object": "model", "owned_by": info.provider, "available": info.provider in gw.providers}
            for name, info in gw.pricing.models.items() if allowed is None or name in allowed
        ],
    }


@router.get("/metrics")
async def metrics_endpoint(request: Request):
    """Public unless METRICS_TOKEN is set (then Bearer <token>; give Prometheus the same token). With several workers this is the sum of
    all of them, whichever one answers the scrape (metrics.render)."""
    if not security_of(request).metrics_allowed(request.headers.get("authorization")):
        raise GatewayError(401, "invalid_metrics_token", "A metrics token is required", error_type="authentication_error",
                           headers={"WWW-Authenticate": "Bearer"})
    return Response(await run_in_threadpool(metrics.render), media_type=CONTENT_TYPE_LATEST)       # reads files with several workers: not on the event loop


@router.get("/health/cache")
async def cache_health(request: Request, _: Principal = Depends(authorize("health"))):
    cache = request.app.state.gateway.cache
    return await cache.health() if cache else {"enabled": False}


@router.delete("/v1/cache")
async def invalidate_cache(
    request: Request, all: bool = False, team: str | None = None, x_team_id: str | None = Header(default=None),
    principal: Principal = Depends(authorize("cache")),
):
    """Invalidate cached entries for one team, or everything with ?all=true.
    With AUTH_MODE=required a team admin clears their own team's cache; clearing another team's, or everything, needs `any_team` (admin)."""
    cache = request.app.state.gateway.cache
    if cache is None:
        raise GatewayError(409, "cache_disabled", "caching is disabled")
    if all and not principal.can("any_team"):
        deny(request, 403, "insufficient_scope", "Clearing every team's cache needs the 'any_team' permission",
             reason="scope:any_team", metric="scope")
    if not all and principal.auth == "off" and x_team_id is None and team is None:
        raise GatewayError(400, "team_required", "send X-Team-Id, or use ?all=true", error_type="invalid_request_error")
    target = None if all else acting_team(principal, team or x_team_id, allow_cross_team=True)
    deleted = await cache.invalidate(target)
    request.state.audit_type = "cache.invalidated"
    request.state.audit_detail = {"target_team": target or "*", "deleted": deleted}
    return {"deleted": deleted, "scope": "all" if all else target}


@router.get("/v1/usage")
async def team_usage(request: Request, team: str | None = None, x_team_id: str | None = Header(default=None),
                     principal: Principal = Depends(authorize("usage"))):
    """This month's spend and the limits that apply to a team: your own, or (admin) any team with ?team=."""
    limits = request.app.state.gateway.limits
    if limits is None:
        raise GatewayError(409, "limits_disabled", "usage limits are disabled")
    return await limits.usage(acting_team(principal, team or x_team_id, allow_cross_team=True))


@router.get("/v1/whoami")
async def whoami(request: Request, principal: Principal = Depends(authorize())):
    """Who the gateway thinks you are. Handy to check a key (and what the playground uses to know whether a key is needed)."""
    sec = security_of(request)
    if principal.auth == "off":
        return {"auth": "off", "team": principal.team, "note": "API keys are not checked (AUTH_MODE=off); X-Team-Id is trusted"}
    return {"auth": "required", "team": principal.team, "role": principal.role, "scopes": sorted(principal.scopes),
            "key_id": principal.key_id, "auth_method": principal.auth, "access": asdict(sec.cfg.access_for(principal.team))}
