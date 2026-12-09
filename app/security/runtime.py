"""Builds the security services for an app and keeps them together in `app.state.security`."""
from __future__ import annotations

import hmac
import logging
from dataclasses import dataclass
from typing import Mapping

from ..config import Settings
from ..redis_client import connect_redis
from ..workers import share
from .audit import AuditLog
from .auth import AuthService
from .config import SecurityConfig, load_security
from .credentials import check_admin_key, read_secret
from .keys import KeyStore, RedisKeyStore, hash_secret
from .throttle import AuthThrottle

log = logging.getLogger("gateway.security")


@dataclass
class Security:
    cfg: SecurityConfig
    auth: AuthService
    audit: AuditLog
    store: KeyStore | None
    metrics_token_digest: str | None = None
    redis_clients: tuple = ()          # closed with the app

    def metrics_allowed(self, authorization: str | None) -> bool:
        """/metrics is public unless METRICS_TOKEN is set (Prometheus: `authorization: credentials_file:`)."""
        if self.metrics_token_digest is None:
            return True
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            return False
        return hmac.compare_digest(hash_secret("metrics", token.strip()), self.metrics_token_digest)

    async def aclose(self) -> None:
        await self.audit.flush()
        if self.store is not None:
            await self.store.aclose()
        for client in self.redis_clients:
            await client.aclose()


def build_security(settings: Settings, env: Mapping[str, str], *, store: KeyStore | None = None,
                   audit: AuditLog | None = None, cfg: SecurityConfig | None = None) -> Security:
    cfg = cfg or load_security(settings.security_config, env)
    admin_key = read_secret(env, "GATEWAY_ADMIN_KEY")
    pepper = read_secret(env, "GATEWAY_KEY_PEPPER")
    metrics_token = read_secret(env, "METRICS_TOKEN")
    required = cfg.auth.mode == "required"
    if required:
        check_admin_key(admin_key)                       # refuse to start with a missing or weak admin key
    elif admin_key:
        log.warning("admin_key_ignored", extra={"fields": {"reason": "AUTH_MODE is off, so no key is ever checked"}})

    def new_redis():
        return connect_redis(settings.cache.redis_url, settings.cache.redis_max_connections)

    if store is None and required:
        store = RedisKeyStore(new_redis(), f"{settings.cache.prefix}-auth")        # its own prefix: a cache wipe never touches keys
    clients: tuple = ()
    if audit is None:
        audit_redis = new_redis() if (cfg.audit.enabled and cfg.audit.redis_stream) else None
        audit = AuditLog(cfg.audit, redis=audit_redis, prefix=f"{settings.cache.prefix}-audit")
        clients = (audit_redis,) if audit_redis is not None else ()
    # Each worker counts the wrong keys it sees itself, so the limit is divided between them: the container as a whole then allows about
    # max_failed_attempts per address, not that many per worker (README "Several workers"). One worker: unchanged.
    throttle = AuthThrottle(share(cfg.auth.max_failed_attempts, settings.workers), cfg.auth.failed_window_s, cfg.auth.lockout_s)
    auth = AuthService(cfg.auth, store, admin_key=admin_key, pepper=pepper, trusted=cfg.trusted_networks(), throttle=throttle)

    if required:
        log.info("auth_required", extra={"fields": {"key_store": type(store).__name__, "admin_key": "configured", "pepper": bool(pepper),
                                                    "audit_file": cfg.audit.path or None, "audit_redis": cfg.audit.redis_stream}})
        if not pepper:
            log.warning("no_key_pepper", extra={"fields": {"advice": "set GATEWAY_KEY_PEPPER: without it a stolen copy of the key store can be used to check guesses offline"}})
        if metrics_token is None:
            log.warning("metrics_public", extra={"fields": {"advice": "set METRICS_TOKEN (and give Prometheus the same token): /metrics lists team names and budget use"}})
        if not cfg.audit.path and not cfg.audit.redis_stream:
            log.warning("audit_not_durable", extra={"fields": {"advice": "set AUDIT_LOG_PATH and/or AUDIT_REDIS_STREAM=true: audit events are only in memory and the log stream"}})
    else:
        log.warning("auth_disabled", extra={"fields": {
            "warning": "X-Team-Id is trusted: anyone who can reach this port can use any team's budget, read its usage and clear its cache",
            "enable": "AUTH_MODE=required and GATEWAY_ADMIN_KEY=<random 32+ characters>"}})
    return Security(cfg=cfg, auth=auth, audit=audit, store=store,
                    metrics_token_digest=hash_secret("metrics", metrics_token) if metrics_token else None,
                    redis_clients=clients)
