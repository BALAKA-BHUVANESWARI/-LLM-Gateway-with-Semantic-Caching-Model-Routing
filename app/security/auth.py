"""Authentication: turn an `Authorization: Bearer <key>` header into a Principal, or refuse.

Failure policy:
  - a key that does not verify  -> 401 `invalid_api_key` (the same answer for unknown id, wrong secret and malformed keys)
  - a key that verifies but was revoked / has expired -> 401 `api_key_revoked` / `api_key_expired` (the caller already
    holds the secret, so telling them why teaches an attacker nothing)
  - the key store cannot be reached -> 503, never "let them in": authentication fails CLOSED
  - a locked-out address -> 429 with Retry-After
Only keys that do not verify count towards a lockout; a missing header, or a stale revoked key, does not.
"""
from __future__ import annotations

import hmac
import ipaddress
import time
from typing import Callable

from fastapi import Request

from .. import metrics
from ..errors import GatewayError
from .config import AuthConfig
from .keys import KeyStore, StoreUnavailable, hash_secret, parse_key
from .rbac import SCOPES, Principal, validate_team_id
from .throttle import AuthThrottle

TOUCH_INTERVAL_S = 60.0     # "last used" is written at most once a minute per key
BOOTSTRAP_KEY_ID = "bootstrap"
BOOTSTRAP_TEAM = "platform"


def _parse_ip(text: str):
    try:
        ip = ipaddress.ip_address(text.strip())
    except ValueError:
        return None
    return getattr(ip, "ipv4_mapped", None) or ip          # ::ffff:10.0.0.5 is 10.0.0.5


def client_ip(request: Request, trusted: list) -> str:
    """The caller's address. X-Forwarded-For is believed only when the TCP peer is a configured trusted proxy, and
    then the right-most entry that is not itself a trusted proxy wins (anything to its left is client-supplied).
    Only real IP addresses are accepted, and they are normalised, so a caller cannot dodge the lockout by writing the
    same address differently (or by sending junk) in the header."""
    peer = request.client.host if request.client else "unknown"
    if not trusted:
        return peer
    peer_ip = _parse_ip(peer)
    if peer_ip is None or not any(peer_ip in net for net in trusted):
        return peer
    for hop in reversed([p for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]):
        ip = _parse_ip(hop)
        if ip is None:
            return peer                 # a trusted proxy only ever appends real addresses: this header cannot be believed
        if not any(ip in net for net in trusted):
            return str(ip)
    return peer


class AuthService:
    def __init__(self, cfg: AuthConfig, store: KeyStore | None, *, admin_key: str | None = None, pepper: str | None = None,
                 trusted: list | None = None, throttle: AuthThrottle | None = None, clock: Callable[[], float] = time.time) -> None:
        self.cfg, self.store, self.clock = cfg, store, clock
        self.pepper = (pepper or "").encode()
        self.trusted = trusted or []
        self.throttle = throttle or AuthThrottle(cfg.max_failed_attempts, cfg.failed_window_s, cfg.lockout_s)
        # Only a digest of the admin key is kept in memory, so repr()/debuggers/tracebacks of this object cannot leak it.
        self._admin_digest = hash_secret(BOOTSTRAP_KEY_ID, admin_key, self.pepper) if admin_key else None
        self._dummy = hash_secret("0" * 10, "x" * 43, self.pepper)   # compared against when the key id is unknown: same work either way
        self._touched: dict[str, float] = {}

    @property
    def required(self) -> bool:
        return self.cfg.mode == "required"

    # ------------------------------------------------------------------------------------------------------
    async def authenticate(self, request: Request, token: str | None, header_team: str | None = None) -> Principal:
        if not self.required:
            return Principal(team=validate_team_id(header_team), role="admin", scopes=frozenset(SCOPES), key_id=None, auth="off")

        ip = client_ip(request, self.trusted)
        left = self.throttle.locked_for(ip)
        if left is not None:
            self._fail(request, ip, status=429, code="too_many_failed_attempts", result="locked", reason="locked_out",
                       message="Too many failed authentication attempts from this address; try again later",
                       audit_type="auth.locked", retry_after=left)
        if not token:
            self._fail(request, ip, status=401, code="missing_api_key", result="missing", reason="missing",
                       message="Missing API key: send  Authorization: Bearer <key>")
        # the bootstrap admin key from the environment
        if self._admin_digest is not None and hmac.compare_digest(hash_secret(BOOTSTRAP_KEY_ID, token, self.pepper), self._admin_digest):
            metrics.AUTH_REQUESTS.labels("ok").inc()
            return Principal(team=BOOTSTRAP_TEAM, role="admin", scopes=frozenset(SCOPES), key_id=BOOTSTRAP_KEY_ID, auth="bootstrap")

        parsed = parse_key(token)
        if parsed is None:
            self._fail(request, ip, status=401, code="invalid_api_key", result="invalid", reason="malformed", count=True,
                       message="Invalid API key")
        if self.store is None:
            self._fail(request, ip, status=503, code="auth_unavailable", result="unavailable", reason="no_key_store",
                       message="Authentication is temporarily unavailable", retry_after=5)
        try:
            rec = await self.store.get(parsed.key_id)
        except StoreUnavailable:
            self._fail(request, ip, status=503, code="auth_unavailable", result="unavailable", reason="store_unavailable",
                       message="Authentication is temporarily unavailable", retry_after=5)
        candidate = hash_secret(parsed.key_id, parsed.secret, self.pepper)
        if not (hmac.compare_digest(candidate, rec.hash if rec else self._dummy) and rec is not None):
            self._fail(request, ip, status=401, code="invalid_api_key", result="invalid", reason="unknown_or_wrong_secret",
                       count=True, message="Invalid API key")
        now = self.clock()
        state = rec.status(now)
        if state != "active":
            self._fail(request, ip, status=401, code=f"api_key_{state}", result=state, reason=state, key_id=rec.id,
                       message=f"This API key has {'been revoked' if state == 'revoked' else 'expired'}")
        await self._touch(rec.id, now)
        metrics.AUTH_REQUESTS.labels("ok").inc()
        return Principal(team=rec.team, role=rec.role, scopes=frozenset(rec.scopes), key_id=rec.id, auth="key")

    async def _touch(self, key_id: str, now: float) -> None:
        if now - self._touched.get(key_id, 0.0) < TOUCH_INTERVAL_S:
            return
        self._touched[key_id] = now
        try:
            await self.store.touch(key_id, now)
        except StoreUnavailable:
            pass                                    # "last used" is informational; never fail a valid request over it

    def _fail(self, request: Request, ip: str, *, status: int, code: str, message: str, result: str, reason: str,
              audit_type: str = "auth.failure", count: bool = False, retry_after: float | None = None,
              key_id: str | None = None):
        metrics.AUTH_REQUESTS.labels(result).inc()
        detail = {"reason": reason}
        if count and self.throttle.record_failure(ip):
            metrics.AUTH_LOCKOUTS.inc()
            audit_type, detail["locked_out_for_s"] = "auth.lockout", self.cfg.lockout_s
        request.state.audit_type, request.state.audit_detail = audit_type, detail
        if key_id:
            request.state.audit_key_id = key_id
        headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
        raise GatewayError(status, code, message, error_type="authentication_error", retry_after=retry_after, headers=headers)
