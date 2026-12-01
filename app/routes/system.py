from dataclasses import asdict

from fastapi import APIRouter, Request, Response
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
    return {name: asdict(await p.health_check()) for name, p in gw.providers.items()}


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
