import re

from fastapi import APIRouter, Header, Request, Response

from ..errors import GatewayError
from ..schemas.chat import ChatCompletionRequest, ChatCompletionResponse

router = APIRouter()
TEAM_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_team_id(value: str | None) -> str:
    if value is None:
        return "default"
    if not TEAM_ID_PATTERN.match(value):
        raise GatewayError(
            400, "invalid_team_id", "X-Team-Id must be 1-64 characters: letters, digits, '_' or '-'",
            error_type="invalid_request_error",
        )
    return value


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


@router.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    response: Response,
    x_team_id: str | None = Header(default=None),
    x_cache_bypass: str | None = Header(default=None),
    x_model_override: str | None = Header(default=None),
):
    team_id = validate_team_id(x_team_id)
    bypass = parse_bypass(x_cache_bypass)
    result = await request.app.state.gateway.chat(body, team_id, bypass_cache=bypass,
                                                   model_override=(x_model_override or "").strip() or None)
    response.headers["X-Cache"] = result.cache
    if result.cache == "HIT-SEMANTIC" and result.similarity is not None:
        response.headers["X-Cache-Similarity"] = f"{result.similarity:.4f}"
    if result.source_id and request.app.state.gateway.settings.debug_headers:  # evaluation only
        response.headers["X-Cache-Source-Id"] = result.source_id
    response.headers["X-Model-Used"] = result.model
    response.headers["X-Routing-Decision"] = result.routing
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
