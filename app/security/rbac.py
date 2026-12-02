"""Who someone is (a Principal), what a role may do, and which team a request acts for."""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Iterable

from ..errors import GatewayError

TEAM_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# Every permission the gateway checks. A key's scopes are always a subset of its role's.
SCOPES = ("chat", "models", "usage", "explain", "cache", "keys", "audit", "stats", "health", "any_team")
ROLES = ("member", "team_admin", "admin")
_MEMBER = ("chat", "models", "usage", "explain")
ROLE_SCOPES: dict[str, tuple[str, ...]] = {
    "member": _MEMBER,                                                       # use the gateway as the team
    "team_admin": _MEMBER + ("cache", "keys", "audit"),                      # + run the team: its keys, cache and audit trail
    "admin": SCOPES,                                                         # + the whole gateway: every team, stats, health
}
_RANK = {role: i for i, role in enumerate(ROLES)}


def validate_team_id(value: str | None) -> str:
    if value is None:
        return "default"
    if not TEAM_ID_PATTERN.match(value):
        raise GatewayError(
            400, "invalid_team_id", "X-Team-Id must be 1-64 characters: letters, digits, '_' or '-'",
            error_type="invalid_request_error",
        )
    return value


def scopes_for(role: str, requested: Iterable[str] | None = None) -> tuple[str, ...]:
    """The scopes a key with this role gets: all of the role's, or the requested subset of them."""
    if role not in ROLE_SCOPES:
        raise ValueError(f"unknown role {role!r}; roles are {', '.join(ROLES)}")
    allowed = ROLE_SCOPES[role]
    if requested is None:
        return allowed
    wanted = list(dict.fromkeys(requested))
    unknown = [s for s in wanted if s not in SCOPES]
    if unknown:
        raise ValueError(f"unknown scope(s) {unknown}; scopes are {', '.join(SCOPES)}")
    beyond = [s for s in wanted if s not in allowed]
    if beyond:
        raise ValueError(f"role {role!r} does not include scope(s) {beyond}")
    if not wanted:
        raise ValueError("a key needs at least one scope")
    return tuple(s for s in allowed if s in wanted)


@dataclass(frozen=True)
class Principal:
    """The authenticated caller. `auth` is "key", "bootstrap" (the admin key from the environment) or "off"
    (no authentication: the team came from X-Team-Id and nobody was checked)."""
    team: str
    role: str
    scopes: frozenset[str] = field(default_factory=frozenset)
    key_id: str | None = None
    auth: str = "key"

    def can(self, scope: str) -> bool:
        return scope in self.scopes

    def acting_for(self, team: str) -> "Principal":
        return replace(self, team=team)

    @property
    def actor(self) -> str:
        return {"off": "anonymous", "bootstrap": "bootstrap-admin"}.get(self.auth) or f"key:{self.key_id}"


def acting_team(principal: Principal, header_team: str | None, *, allow_cross_team: bool = False) -> str:
    """The team a request acts for. With authentication OFF, the validated X-Team-Id (as always). With a key, the key's
    team: an X-Team-Id naming another team is refused, except for management calls by a key with `any_team` (admin)."""
    if principal.auth == "off":
        return validate_team_id(header_team) if header_team is not None else principal.team
    if header_team is None:
        return principal.team
    claimed = validate_team_id(header_team)
    if claimed == principal.team:
        return claimed
    if allow_cross_team and principal.can("any_team"):
        return claimed
    raise GatewayError(403, "team_mismatch", f"This API key belongs to team '{principal.team}', not '{claimed}'",
                       error_type="permission_error")


def can_grant(principal: Principal, role: str, team: str) -> bool:
    """May this principal create a key with `role` for `team`? An admin may mint anything; a team admin may mint
    member / team_admin keys for their own team only (so nobody can raise their own privilege or reach another tenant)."""
    if principal.can("any_team") and principal.role == "admin":
        return True
    return principal.can("keys") and team == principal.team and _RANK.get(role, 99) <= _RANK["team_admin"]


def can_manage_team(principal: Principal, team: str) -> bool:
    return principal.can("any_team") or team == principal.team


def can_modify_key(principal: Principal, key_team: str, key_role: str) -> bool:
    """Revoke / rotate: the key must be in a team the caller manages and must not outrank the caller, so a team admin
    can neither disable nor re-issue a platform admin's key that happens to be filed under their team."""
    if principal.role == "admin" and principal.can("any_team"):
        return True
    return can_manage_team(principal, key_team) and _RANK.get(key_role, 99) <= _RANK.get(principal.role, -1)
