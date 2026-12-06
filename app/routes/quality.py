"""What the live quality sampler has measured: judged answer quality per model, and the semantic cache's judged precision."""
from fastapi import APIRouter, Depends, Request

from ..security.deps import authorize
from ..security.rbac import Principal

router = APIRouter()


@router.get("/v1/quality/stats")
async def quality_stats(request: Request, _: Principal = Depends(authorize("stats"))):
    """Admin only: the numbers are gateway-wide, so they describe every tenant's traffic (never its content)."""
    quality = request.app.state.gateway.quality
    if quality is None:
        return {"enabled": False,
                "note": "Quality sampling is off. Set quality.enabled and quality.judge_model in config/quality.yaml (or QUALITY_ENABLED / "
                        "QUALITY_JUDGE_MODEL) and a sample rate; see the README section 'Advanced evaluation (Phase 11)'."}
    return quality.snapshot()
