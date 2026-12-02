"""Inspect the routing engine: what it has measured, and why it would route a request the way it would."""
from fastapi import APIRouter, Header, Request

from ..errors import GatewayError
from ..schemas.chat import ChatCompletionRequest
from .chat import validate_team_id

router = APIRouter()


def _routing(request: Request):
    r = request.app.state.gateway.router
    if r is None:
        raise GatewayError(409, "routing_disabled", "model routing is disabled (ROUTING_ENABLED=false)")
    return r


@router.get("/v1/routing/stats")
async def routing_stats(request: Request):
    """Measured history per model and bucket, plus what the engine would currently expect for each configured model."""
    r = _routing(request)
    expected: dict[str, dict] = {}
    for name, info in r.pricing.models.items():
        if info.provider not in r.available_providers:
            continue
        expected[name] = {}
        for complexity in ("easy", "hard"):
            e = r.stats.estimate(name, complexity)
            expected[name][complexity] = {
                "quality": round(e.quality, 3), "latency_p50_ms": round(e.latency_p50_ms, 1),
                "latency_p95_ms": round(e.latency_p95_ms, 1), "output_tokens": round(e.out_tokens, 1),
                "error_rate": round(e.error_rate, 4), "measured_requests": e.n, "sources": e.sources}
    return {"engine": r.cfg.engine, "policies": r.catalog.names, "measured": r.stats.summary(), "expected": expected}


@router.post("/v1/routing/explain")
async def routing_explain(body: ChatCompletionRequest, request: Request, x_team_id: str | None = Header(default=None)):
    """Dry run: classify the request and score every candidate model. No provider is called and nothing is recorded."""
    return _routing(request).explain(body, validate_team_id(x_team_id))
