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


@router.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    response: Response,
    x_team_id: str | None = Header(default=None),
):
    team_id = validate_team_id(x_team_id)
    result = await request.app.state.gateway.chat(body, team_id)
    response.headers["X-Cache"] = "MISS"  # caching arrives in Phase 2
    response.headers["X-Model-Used"] = result.model
    response.headers["X-Estimated-Cost-USD"] = f"{result.cost.total_usd:.8f}"
    response.headers["X-Cost-Type"] = "simulated" if result.cost.simulated else "estimated"
    return result.response
