from dataclasses import asdict

from fastapi import APIRouter, Header, Request, Response

from ..errors import GatewayError
from .chat import validate_team_id
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

router = APIRouter()


@router.get("/health")
async def health():
    """Liveness: the process is up."""
    return {"status": "ok"}


@router.get("/health/providers")
async def provider_health(request: Request):
    """Runs each provider's health check (cheap model-list calls; no tokens are spent)."""
    gw = request.app.state.gateway
    out = {}
    for name, p in gw.providers.items():
        br = gw.reliability.breaker(name)
        out[name] = {**asdict(await p.health_check()), "circuit": br.state, "consecutive_failures": br.failures,
                     "circuit_reopens_in_s": round(br.remaining_open_s(), 1)}
    return out


@router.get("/v1/models")
async def list_models(request: Request):
    gw = request.app.state.gateway
    return {
        "object": "list",
        "data": [
            {"id": name, "object": "model", "owned_by": info.provider,
             "available": info.provider in gw.providers}
            for name, info in gw.pricing.models.items()
        ],
    }


@router.get("/metrics")
async def metrics_endpoint():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.get("/health/cache")
async def cache_health(request: Request):
    cache = request.app.state.gateway.cache
    return await cache.health() if cache else {"enabled": False}


@router.delete("/v1/cache")
async def invalidate_cache(
    request: Request, all: bool = False, x_team_id: str | None = Header(default=None)
):
    """Invalidate cached entries for the team in X-Team-Id, or everything with ?all=true.
    (Auth for this admin action is out of scope for the local-first build.)"""
    cache = request.app.state.gateway.cache
    if cache is None:
        raise GatewayError(409, "cache_disabled", "caching is disabled")
    if not all and x_team_id is None:
        raise GatewayError(400, "team_required", "send X-Team-Id, or use ?all=true",
                           error_type="invalid_request_error")
    team = None if all else validate_team_id(x_team_id)
    return {"deleted": await cache.invalidate(team), "scope": "all" if all else team}


@router.get("/v1/usage")
async def team_usage(request: Request, x_team_id: str | None = Header(default=None)):
    """This month's spend and the limits that apply to the team in X-Team-Id."""
    limits = request.app.state.gateway.limits
    if limits is None:
        raise GatewayError(409, "limits_disabled", "usage limits are disabled")
    return await limits.usage(validate_team_id(x_team_id))
