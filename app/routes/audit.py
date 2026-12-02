"""Read the audit trail. A team admin sees their own team's events; an admin sees every team's."""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Query, Request

from ..errors import GatewayError
from ..security.audit import TYPES
from ..security.deps import authorize, require_auth_enabled, security_of
from ..security.rbac import Principal, acting_team, validate_team_id

router = APIRouter()


def _parse_since(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return float(value)                                              # epoch seconds
    except ValueError:
        pass
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return (parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)).timestamp()
    except ValueError:
        raise GatewayError(400, "invalid_since", "since must be an ISO 8601 time (2026-12-02T10:00:00Z) or epoch seconds",
                           error_type="invalid_request_error") from None


@router.get("/v1/audit")
async def read_audit(request: Request, team: str | None = None, type: str | None = None, since: str | None = None,
                     limit: int = Query(default=100, ge=1, le=500), principal: Principal = Depends(authorize("audit"))):
    """Newest first. Events describe what happened (who, which endpoint, which model, status, cost): never prompts or answers."""
    require_auth_enabled(request)
    if type is not None and type not in TYPES:
        raise GatewayError(400, "invalid_type", f"type must be one of: {', '.join(TYPES)}", error_type="invalid_request_error")
    target = (validate_team_id(team) if team else None) if principal.can("any_team") else acting_team(principal, team)
    events, source = await security_of(request).audit.query(target, limit=limit, type=type, since=_parse_since(since))
    request.state.audit_type = "audit.read"
    request.state.audit_detail = {"target_team": target or "*", "returned": len(events), "source": source}
    return {"events": events, "count": len(events), "source": source, "team": target}
