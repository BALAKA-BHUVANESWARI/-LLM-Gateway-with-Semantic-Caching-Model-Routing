"""Gateway API keys: format, hashing and storage.

A key looks like  llmgw_<id>_<secret>.  The id (10 hex chars) is public and picks the record; the secret is 256 random
bits. Only HMAC-SHA256(pepper, id:secret) is stored, so a copy of the key store cannot be used to call the gateway, and
with a pepper kept outside Redis it cannot even be used to check guesses. A slow password hash (bcrypt, argon2) would add
latency to every request and buys nothing for a 256-bit random secret.
"""
from __future__ import annotations

import asyncio
import hmac
import re
import secrets
import time
from dataclasses import dataclass, field
from typing import Protocol

import redis.asyncio as aioredis
from redis.exceptions import RedisError

KEY_PREFIX = "llmgw"
_ID_RE = re.compile(r"[0-9a-f]{10}")
_SECRET_RE = re.compile(r"[A-Za-z0-9_-]{20,128}")


class StoreUnavailable(Exception):
    """The key store cannot be reached. Authentication then fails CLOSED (HTTP 503), unlike the cache and the limits."""


@dataclass(frozen=True)
class ParsedKey:
    key_id: str
    secret: str


def new_key() -> tuple[str, str, str]:
    """(key_id, secret, token). The token is shown to its owner once and never stored."""
    key_id, secret = secrets.token_hex(5), secrets.token_urlsafe(32)
    return key_id, secret, f"{KEY_PREFIX}_{key_id}_{secret}"


def parse_key(token: str) -> ParsedKey | None:
    parts = token.split("_", 2)           # the secret may itself contain "_"
    if len(parts) != 3 or parts[0] != KEY_PREFIX or not _ID_RE.fullmatch(parts[1]) or not _SECRET_RE.fullmatch(parts[2]):
        return None
    return ParsedKey(parts[1], parts[2])


def hash_secret(key_id: str, secret: str, pepper: bytes = b"") -> str:
    return hmac.new(pepper, f"{key_id}:{secret}".encode(), "sha256").hexdigest()


@dataclass
class KeyRecord:
    id: str
    hash: str
    team: str
    role: str
    scopes: tuple[str, ...]
    name: str = ""
    created_at: float = 0.0
    created_by: str = ""
    expires_at: float | None = None
    revoked_at: float | None = None
    last_used_at: float | None = None

    def status(self, now: float | None = None) -> str:
        now = time.time() if now is None else now
        if self.revoked_at is not None:
            return "revoked"
        if self.expires_at is not None and self.expires_at <= now:
            return "expired"
        return "active"

    def public(self, now: float | None = None) -> dict:
        """Everything that may be shown to a person: never the hash, never the secret."""
        return {"id": self.id, "team": self.team, "role": self.role, "scopes": list(self.scopes), "name": self.name,
                "status": self.status(now), "created_at": self.created_at, "created_by": self.created_by,
                "expires_at": self.expires_at, "revoked_at": self.revoked_at, "last_used_at": self.last_used_at}


class KeyStore(Protocol):
    async def create(self, rec: KeyRecord) -> None: ...
    async def get(self, key_id: str) -> KeyRecord | None: ...
    async def list(self, team: str | None = None) -> list[KeyRecord]: ...
    async def revoke(self, key_id: str, at: float) -> bool: ...
    async def set_expiry(self, key_id: str, at: float) -> bool: ...
    async def touch(self, key_id: str, at: float) -> None: ...
    async def aclose(self) -> None: ...


class MemoryKeyStore:
    """For tests and single-process experiments. Keys are lost on restart."""

    def __init__(self) -> None:
        self._rows: dict[str, KeyRecord] = {}

    async def create(self, rec: KeyRecord) -> None:
        if rec.id in self._rows:
            raise ValueError("duplicate key id")
        self._rows[rec.id] = rec

    async def get(self, key_id: str) -> KeyRecord | None:
        rec = self._rows.get(key_id)
        return None if rec is None else KeyRecord(**{**rec.__dict__})

    async def list(self, team: str | None = None) -> list[KeyRecord]:
        return sorted((KeyRecord(**{**r.__dict__}) for r in self._rows.values() if team is None or r.team == team),
                      key=lambda r: r.created_at)

    async def revoke(self, key_id: str, at: float) -> bool:
        rec = self._rows.get(key_id)
        if rec is None:
            return False
        rec.revoked_at = rec.revoked_at or at
        return True

    async def set_expiry(self, key_id: str, at: float) -> bool:
        rec = self._rows.get(key_id)
        if rec is None:
            return False
        rec.expires_at = at if rec.expires_at is None else min(rec.expires_at, at)
        return True

    async def touch(self, key_id: str, at: float) -> None:
        if key_id in self._rows:
            self._rows[key_id].last_used_at = at

    async def aclose(self) -> None:
        return None


_FIELDS = ("hash", "team", "role", "scopes", "name", "created_at", "created_by", "expires_at", "revoked_at", "last_used_at")


class RedisKeyStore:
    """One Redis HASH per key, so "mark revoked" and "update last used" are independent field writes and can never
    overwrite each other (a read-modify-write of one JSON blob could resurrect a revoked key). Lives under its own
    prefix (<cache prefix>-auth): clearing the cache never touches keys."""

    def __init__(self, redis: aioredis.Redis, prefix: str) -> None:
        self.redis, self.prefix = redis, prefix

    def _key(self, key_id: str) -> str:
        return f"{self.prefix}:key:{key_id}"

    @property
    def _index(self) -> str:
        return f"{self.prefix}:keys"

    async def _run(self, coro):
        try:
            return await coro
        except (RedisError, OSError, asyncio.TimeoutError) as exc:
            raise StoreUnavailable(type(exc).__name__) from None

    @staticmethod
    def _decode(key_id: str, raw: dict) -> KeyRecord | None:
        if not raw:
            return None
        d = {(k.decode() if isinstance(k, bytes) else k): (v.decode() if isinstance(v, bytes) else v) for k, v in raw.items()}
        if not all(d.get(f) for f in ("hash", "team", "role")):
            return None          # half-written or foreign data: treat as "no such key", never as a valid one

        def num(name):
            return float(d[name]) if d.get(name) not in (None, "") else None

        return KeyRecord(id=key_id, hash=d["hash"], team=d["team"], role=d["role"],
                         scopes=tuple(s for s in d.get("scopes", "").split(",") if s), name=d.get("name", ""),
                         created_at=num("created_at") or 0.0, created_by=d.get("created_by", ""),
                         expires_at=num("expires_at"), revoked_at=num("revoked_at"), last_used_at=num("last_used_at"))

    async def create(self, rec: KeyRecord) -> None:
        mapping = {"hash": rec.hash, "team": rec.team, "role": rec.role, "scopes": ",".join(rec.scopes), "name": rec.name,
                   "created_at": repr(rec.created_at), "created_by": rec.created_by}
        if rec.expires_at is not None:
            mapping["expires_at"] = repr(rec.expires_at)

        async def run():
            if await self.redis.exists(self._key(rec.id)):
                raise ValueError("duplicate key id")
            await self.redis.hset(self._key(rec.id), mapping=mapping)      # one write: the record is never half-created
            await self.redis.sadd(self._index, rec.id)

        await self._run(run())

    async def get(self, key_id: str) -> KeyRecord | None:
        return self._decode(key_id, await self._run(self.redis.hgetall(self._key(key_id))))

    async def list(self, team: str | None = None) -> list[KeyRecord]:
        async def run():
            ids = sorted((i.decode() if isinstance(i, bytes) else i) for i in await self.redis.smembers(self._index))
            out = []
            for key_id in ids:
                rec = self._decode(key_id, await self.redis.hgetall(self._key(key_id)))
                if rec is not None and (team is None or rec.team == team):
                    out.append(rec)
            return sorted(out, key=lambda r: r.created_at)

        return await self._run(run())

    async def revoke(self, key_id: str, at: float) -> bool:
        async def run():
            if not await self.redis.exists(self._key(key_id)):
                return False
            await self.redis.hsetnx(self._key(key_id), "revoked_at", repr(at))   # the first revocation time stays
            return True

        return await self._run(run())

    async def set_expiry(self, key_id: str, at: float) -> bool:
        async def run():
            if not await self.redis.exists(self._key(key_id)):
                return False
            raw = await self.redis.hget(self._key(key_id), "expires_at")
            current = float(raw) if raw not in (None, b"", "") else None
            await self.redis.hset(self._key(key_id), "expires_at", repr(at if current is None else min(current, at)))
            return True

        return await self._run(run())

    async def touch(self, key_id: str, at: float) -> None:
        async def run():
            if await self.redis.exists(self._key(key_id)):                 # never create a ghost record
                await self.redis.hset(self._key(key_id), "last_used_at", repr(at))

        await self._run(run())

    async def aclose(self) -> None:
        await self.redis.aclose()
