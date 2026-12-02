"""API key management: create, list, revoke, rotate. The secret is returned once, at creation, and never again."""
from __future__ import annotations

import time
from typing import Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from ..errors import GatewayError
from ..security.deps import authorize, deny, require_auth_enabled, security_of
from ..security.keys import KeyRecord, StoreUnavailable, hash_secret, new_key
from ..security.rbac import Principal, acting_team, can_grant, can_modify_key, scopes_for, validate_team_id

router = APIRouter()


class KeyCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    team: str | None = None                                   # default: the caller's own team
    role: Literal["member", "team_admin", "admin"] = "member"
    name: str = Field(default="", max_length=80)              # a label for humans: "ci-bot", "alice laptop"
    scopes: list[str] | None = None                           # narrow the role's permissions (least privilege); default: all of the role's
    expires_in_days: float | None = Field(default=None, gt=0, le=3650)


class KeyRotate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    grace_s: float = Field(default=0, ge=0, le=7 * 86400)    # keep the OLD key working this long, so clients can switch over


def _store(request: Request):
    store = security_of(request).store
    if store is None:
        raise GatewayError(503, "auth_unavailable", "The key store is not available")
    return store


async def _mint(request: Request, principal: Principal, *, team: str, role: str, scopes: tuple[str, ...], name: str,
                expires_at: float | None) -> tuple[KeyRecord, str]:
    sec = security_of(request)
    key_id, secret, token = new_key()
    rec = KeyRecord(id=key_id, hash=hash_secret(key_id, secret, sec.auth.pepper), team=team, role=role, scopes=scopes, name=name,
                    created_at=time.time(), created_by=principal.actor, expires_at=expires_at)
    try:
        await _store(request).create(rec)
    except StoreUnavailable:
        raise GatewayError(503, "auth_unavailable", "The key store is not available", retry_after=5) from None
    return rec, token


async def _load(request: Request, principal: Principal, key_id: str, *, for_change: bool) -> KeyRecord:
    try:
        rec = await _store(request).get(key_id)
    except StoreUnavailable:
        raise GatewayError(503, "auth_unavailable", "The key store is not available", retry_after=5) from None
    # a key in another team looks exactly like a key that does not exist
    if rec is None or not (principal.can("any_team") or rec.team == principal.team):
        raise GatewayError(404, "key_not_found", "No such API key", error_type="invalid_request_error")
    if for_change and not can_modify_key(principal, rec.team, rec.role):
        deny(request, 403, "forbidden_role", "You cannot change a key with a higher role than your own", reason="role_rank", metric="scope")
    return rec


@router.post("/v1/keys", status_code=201)
async def create_key(body: KeyCreate, request: Request, principal: Principal = Depends(authorize("keys"))):
    require_auth_enabled(request)
    team = validate_team_id(body.team) if body.team else principal.team
    if not can_grant(principal, body.role, team):
        deny(request, 403, "forbidden_role", f"You may not create a '{body.role}' key for team '{team}'", reason="grant", metric="scope")
    try:
        scopes = scopes_for(body.role, body.scopes)
    except ValueError as exc:
        raise GatewayError(400, "invalid_scopes", str(exc), error_type="invalid_request_error") from None
    ttl_days = body.expires_in_days if body.expires_in_days is not None else security_of(request).cfg.auth.default_key_ttl_days
    rec, token = await _mint(request, principal, team=team, role=body.role, scopes=scopes, name=body.name,
                             expires_at=time.time() + ttl_days * 86400 if ttl_days else None)
    request.state.audit_type = "key.created"
    request.state.audit_detail = {"target_team": team, "key_id": rec.id, "role": rec.role, "scopes": list(rec.scopes),
                                  "expires_at": rec.expires_at, "name": rec.name}
    return {"key": token, **rec.public(), "warning": "Store this key now: it is shown once and cannot be recovered. Only a hash is kept."}


@router.get("/v1/keys")
async def list_keys(request: Request, team: str | None = None, principal: Principal = Depends(authorize("keys"))):
    """Keys with their status; never secrets or hashes. A team admin sees their own team; an admin sees every team (or ?team=)."""
    require_auth_enabled(request)
    target = (validate_team_id(team) if team else None) if principal.can("any_team") else acting_team(principal, team)
    try:
        rows = await _store(request).list(target)
    except StoreUnavailable:
        raise GatewayError(503, "auth_unavailable", "The key store is not available", retry_after=5) from None
    now = time.time()
    return {"keys": [r.public(now) for r in rows], "count": len(rows), "team": target}


@router.delete("/v1/keys/{key_id}")
async def revoke_key(key_id: str, request: Request, principal: Principal = Depends(authorize("keys"))):
    require_auth_enabled(request)
    rec = await _load(request, principal, key_id, for_change=True)
    now = time.time()
    try:
        await _store(request).revoke(rec.id, now)
    except StoreUnavailable:
        raise GatewayError(503, "auth_unavailable", "The key store is not available", retry_after=5) from None
    request.state.audit_type = "key.revoked"
    request.state.audit_detail = {"target_team": rec.team, "key_id": rec.id, "role": rec.role}
    return {"id": rec.id, "status": "revoked", "revoked_at": rec.revoked_at or now}


@router.post("/v1/keys/{key_id}/rotate", status_code=201)
async def rotate_key(key_id: str, request: Request, body: KeyRotate | None = None, principal: Principal = Depends(authorize("keys"))):
    """Issue a replacement with the same team, role, scopes and expiry. The old key is revoked now, or after `grace_s`."""
    require_auth_enabled(request)
    grace = (body or KeyRotate()).grace_s
    old = await _load(request, principal, key_id, for_change=True)
    if old.status() != "active":
        raise GatewayError(409, "key_not_active", f"This key is {old.status()}; create a new one instead", error_type="invalid_request_error")
    new, token = await _mint(request, principal, team=old.team, role=old.role, scopes=old.scopes, name=old.name, expires_at=old.expires_at)
    now = time.time()
    try:
        if grace > 0:
            await _store(request).set_expiry(old.id, now + grace)
        else:
            await _store(request).revoke(old.id, now)
    except StoreUnavailable:
        raise GatewayError(503, "auth_unavailable", "The key store is not available", retry_after=5) from None
    request.state.audit_type = "key.rotated"
    request.state.audit_detail = {"target_team": old.team, "old_key_id": old.id, "new_key_id": new.id, "grace_s": grace}
    return {"key": token, **new.public(), "replaces": old.id, "old_key_valid_for_s": grace,
            "warning": "Store this key now: it is shown once and cannot be recovered. Only a hash is kept."}
