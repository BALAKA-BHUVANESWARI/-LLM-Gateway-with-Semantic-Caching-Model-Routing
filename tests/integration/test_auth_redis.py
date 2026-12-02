"""Authentication, tenant isolation and the audit trail against a REAL Redis Stack (docker compose up -d redis).
Each test gets its own key prefix, so nothing here touches data the gateway is using (see make_secure_redis_client)."""
import asyncio
import json
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
import redis as sync_redis
import redis.asyncio as aioredis
from fastapi.testclient import TestClient

from app.config import load_settings
from app.main import create_app
from app.security.keys import KeyRecord, RedisKeyStore, hash_secret, parse_key
from tests.conftest import ADMIN_KEY, BODY, REDIS_URL, bearer, mint

URL = "/v1/chat/completions"
FRANCE = "What is the capital of France?"
FRANCE_PARAPHRASE = "Tell me the capital of France"          # fake-embedder cosine ~0.67 (same as tests/integration/test_cache.py)
GHOST_KEY = "llmgw_0123456789_" + "x" * 43
PEPPER = "pepper-for-tests-0123456789-abcdef"
REPO = Path(__file__).resolve().parents[2]


def ask(c, key, content=FRANCE, headers=None, **overrides):
    body = {**BODY, "messages": [{"role": "user", "content": content}], **overrides}
    return c.post(URL, json=body, headers={**bearer(key), **(headers or {})})


def key_id(token):
    return token.split("_")[1]


def code(r):
    return r.json()["error"]["code"]


def everything_in_redis_under(prefix) -> bytes:
    """Every value of every key the gateway wrote with this prefix (cache, keys, audit, limits), as one blob of bytes."""
    r = sync_redis.from_url(REDIS_URL)
    blob = b""
    for pattern in (f"{prefix}:*", f"{prefix}-*"):
        for key in r.scan_iter(pattern):
            blob += key
            kind = r.type(key).decode()
            if kind == "string":
                blob += r.get(key) or b""
            elif kind == "hash":
                for field, value in r.hgetall(key).items():
                    blob += field + value
            elif kind == "set":
                blob += b"".join(r.smembers(key))
            elif kind == "list":
                blob += b"".join(r.lrange(key, 0, -1))
            elif kind == "zset":
                blob += b"".join(m for m, _ in r.zrange(key, 0, -1, withscores=True))
            elif kind == "stream":
                for _, fields in r.xrange(key):
                    blob += b"".join(k + v for k, v in fields.items())
    return blob


# ------------------------------------------------------------------------------------------------ keys
def test_keys_survive_a_restart_and_a_revoked_key_stays_revoked(make_secure_redis_client):
    first = make_secure_redis_client()
    keep, drop = mint(first, "team-a"), mint(first, "team-a")
    assert first.delete(f"/v1/keys/{key_id(drop)}", headers=bearer(ADMIN_KEY)).status_code == 200
    assert ask(first, keep).status_code == 200
    make_secure_redis_client.stop(first)

    second = make_secure_redis_client(prefix=first.prefix)                                  # a new process on the same Redis
    assert ask(second, keep).status_code == 200
    gone = ask(second, drop)
    assert gone.status_code == 401 and code(gone) == "api_key_revoked"
    rows = second.get("/v1/keys?team=team-a", headers=bearer(ADMIN_KEY)).json()["keys"]
    assert sorted(k["status"] for k in rows) == ["active", "revoked"]
    assert any(k["last_used_at"] for k in rows)                                             # "last used" was recorded before the restart


def test_redis_holds_a_hash_of_each_key_and_never_the_key_the_pepper_or_the_admin_key(make_secure_redis_client):
    c = make_secure_redis_client(GATEWAY_KEY_PEPPER=PEPPER)
    token = mint(c, "team-a")
    parsed = parse_key(token)
    ask(c, token, "a prompt the gateway sends upstream")
    stored = {k.decode(): v.decode() for k, v in sync_redis.from_url(REDIS_URL).hgetall(f"{c.prefix}-auth:key:{parsed.key_id}").items()}
    assert stored["hash"] == hash_secret(parsed.key_id, parsed.secret, PEPPER.encode()) and stored["team"] == "team-a"
    blob = everything_in_redis_under(c.prefix)
    assert len(blob) > 500                                                                   # we really looked at the keys, audit and cache
    for secret in (parsed.secret, token, PEPPER, ADMIN_KEY):
        assert secret.encode() not in blob, secret[:6]


def test_changing_the_pepper_invalidates_every_stored_key(make_secure_redis_client):
    first = make_secure_redis_client(GATEWAY_KEY_PEPPER=PEPPER)
    token = mint(first, "team-a")
    assert ask(first, token).status_code == 200
    make_secure_redis_client.stop(first)
    same = make_secure_redis_client(prefix=first.prefix, GATEWAY_KEY_PEPPER=PEPPER)
    assert ask(same, token).status_code == 200
    other = make_secure_redis_client(prefix=first.prefix, GATEWAY_KEY_PEPPER=PEPPER + "-changed")
    assert ask(other, token).status_code == 401                                              # the pepper is part of every stored hash
    assert other.get("/v1/whoami", headers=bearer(ADMIN_KEY)).json()["key_id"] == "bootstrap"   # the environment admin key still works


async def test_marking_a_key_revoked_cannot_be_undone_by_concurrent_last_used_updates():
    redis = aioredis.from_url(REDIS_URL)
    try:
        await redis.ping()
    except Exception:
        pytest.skip("Redis Stack not reachable; run `docker compose up -d redis`")
    prefix = f"test-{uuid.uuid4().hex[:8]}-auth"
    store = RedisKeyStore(redis, prefix)
    try:
        rec = KeyRecord(id="a1b2c3d4e5", hash="h" * 64, team="t", role="member", scopes=("chat",), created_at=1.0)
        await store.create(rec)
        with pytest.raises(ValueError):
            await store.create(rec)                                                          # ids are never reused
        await asyncio.gather(*[store.touch(rec.id, 100.0 + i) for i in range(40)], store.revoke(rec.id, 50.0),
                             *[store.touch(rec.id, 200.0 + i) for i in range(40)])
        got = await store.get(rec.id)
        assert got.revoked_at == 50.0 and got.status() == "revoked" and got.last_used_at is not None
        assert await store.revoke(rec.id, 99.0) is True and (await store.get(rec.id)).revoked_at == 50.0   # the first time stays
        assert await store.revoke("ffffffffff", 1.0) is False and await store.get("ffffffffff") is None
        await store.touch("ffffffffff", 5.0)
        assert await redis.exists(f"{prefix}:key:ffffffffff") == 0                           # touching a missing key never creates a ghost
    finally:
        r = sync_redis.from_url(REDIS_URL)
        for key in list(r.scan_iter(f"{prefix}:*")):
            r.delete(key)
        await store.aclose()


def test_a_dead_key_store_fails_closed_but_the_environment_admin_key_still_works():
    env = {"PRICING_FILE": "config/pricing.yaml", "CACHE_ENABLED": "false", "LIMITS_ENABLED": "false", "RETRY_MAX_ATTEMPTS": "1",
           "AUTH_MODE": "required", "GATEWAY_ADMIN_KEY": ADMIN_KEY, "REDIS_URL": "redis://127.0.0.1:1"}   # nothing listens on port 1
    with TestClient(create_app(settings=load_settings(env), env=env)) as c:
        down = c.post(URL, json=BODY, headers=bearer(GHOST_KEY))
        assert down.status_code == 503 and code(down) == "auth_unavailable" and int(down.headers["retry-after"]) >= 1   # never "let them in"
        assert c.get("/v1/whoami", headers=bearer(ADMIN_KEY)).json()["key_id"] == "bootstrap"             # break-glass access
        assert c.post(URL, json=BODY, headers=bearer(ADMIN_KEY)).status_code == 200
        assert c.get("/v1/keys", headers=bearer(ADMIN_KEY)).status_code == 503                              # managing keys needs the store
        assert c.post("/v1/keys", json={"team": "t"}, headers=bearer(ADMIN_KEY)).status_code == 503
        assert c.get("/health").status_code == 200


# ------------------------------------------------------------------------------------------------ tenant isolation
def test_each_teams_cache_is_private_and_a_borrowed_team_header_cannot_reach_it(make_secure_redis_client):
    c = make_secure_redis_client(SEMANTIC_THRESHOLD="0.6")
    a, b, c_key, b_admin = mint(c, "team-a"), mint(c, "team-b"), mint(c, "team-c"), mint(c, "team-b", "team_admin")
    calls = lambda: c.app.state.gateway.providers["mock"].calls                              # noqa: E731

    assert ask(c, a).headers["x-cache"] == "MISS" and ask(c, a).headers["x-cache"] == "HIT-EXACT"
    assert ask(c, b).headers["x-cache"] == "MISS"                                            # same prompt, other team: nothing shared ...
    assert ask(c, c_key, FRANCE_PARAPHRASE).headers["x-cache"] == "MISS"                     # ... not even by meaning ...
    assert ask(c, a, FRANCE_PARAPHRASE).headers["x-cache"] == "HIT-SEMANTIC"                 # (which WOULD have hit inside team-a)

    before = calls()
    spoof = ask(c, b, headers={"X-Team-Id": "team-a"})                                       # team-b's key, asking to be team-a
    assert spoof.status_code == 403 and code(spoof) == "team_mismatch" and "x-cache" not in spoof.headers
    assert calls() == before                                                                 # no cache read, no provider call, no answer

    assert c.delete("/v1/cache", headers=bearer(a)).status_code == 403                       # a member may not clear anything
    assert c.delete("/v1/cache?all=true", headers=bearer(b_admin)).status_code == 403        # a team admin may not clear everyone's
    assert c.delete("/v1/cache?team=team-a", headers=bearer(b_admin)).status_code == 403     # nor another team's
    assert c.delete("/v1/cache", headers={**bearer(b_admin), "X-Team-Id": "team-a"}).status_code == 403
    assert ask(c, a).headers["x-cache"] == "HIT-EXACT"                                       # team-a lost nothing
    cleared = c.delete("/v1/cache", headers=bearer(b_admin))
    assert cleared.status_code == 200 and cleared.json()["scope"] == "team-b" and cleared.json()["deleted"] >= 1
    assert ask(c, b).headers["x-cache"] == "MISS" and ask(c, a).headers["x-cache"] == "HIT-EXACT"


def test_clearing_the_cache_never_touches_keys_or_the_audit_trail(make_secure_redis_client):
    c = make_secure_redis_client()
    key = mint(c, "team-a", "team_admin")
    assert ask(c, key).headers["x-cache"] == "MISS" and ask(c, key).headers["x-cache"] == "HIT-EXACT"
    assert c.delete("/v1/cache?all=true", headers=bearer(ADMIN_KEY)).json()["deleted"] >= 1
    assert ask(c, key).headers["x-cache"] == "MISS"                                          # the cache really was emptied ...
    r = sync_redis.from_url(REDIS_URL)
    for cache_key in list(r.scan_iter(f"{c.prefix}:*")):                                     # ... and even deleting the whole cache namespace ...
        r.delete(cache_key)
    assert ask(c, key).status_code == 200                                                    # ... leaves the key valid
    trail = c.get("/v1/audit?team=team-a&limit=500", headers=bearer(ADMIN_KEY)).json()
    assert trail["source"] == "redis" and {"key.created", "request"} <= {e["type"] for e in trail["events"]}
    assert r.exists(f"{c.prefix}-auth:key:{key_id(key)}") == 1 and r.exists(f"{c.prefix}-audit:all") == 1


LIMITS = """
default: {requests_per_minute: 0, tokens_per_minute: 0, monthly_budget_usd: 0}
strict_teams: true
teams:
  rate-team: {requests_per_minute: 6, burst_requests: 2}
  other-team: {requests_per_minute: 6, burst_requests: 2, monthly_budget_usd: 1.0}
"""


def test_rate_limits_and_usage_belong_to_the_keys_team_not_to_a_header(make_secure_redis_client):
    c = make_secure_redis_client(limits_yaml=LIMITS)
    rate, other, stranger = mint(c, "rate-team"), mint(c, "other-team"), mint(c, "unregistered")
    assert ask(c, rate).status_code == 200 and ask(c, rate).status_code == 200
    limited = ask(c, rate)
    assert limited.status_code == 429 and code(limited) == "rate_limit_exceeded"
    borrow = ask(c, rate, headers={"X-Team-Id": "other-team"})                               # an exhausted team cannot spend another's allowance
    assert borrow.status_code == 403 and code(borrow) == "team_mismatch"
    assert ask(c, other).status_code == 200                                                  # ... which the first team's exhaustion never touched
    refused = ask(c, stranger)
    assert refused.status_code == 403 and code(refused) == "unknown_team"                    # a valid key for a team the gateway has no limits for

    mine = c.get("/v1/usage", headers=bearer(other)).json()
    assert mine["team"] == "other-team" and mine["spent_usd"] > 0
    peek = c.get("/v1/usage?team=rate-team", headers=bearer(other))
    assert peek.status_code == 403 and code(peek) == "team_mismatch"                         # you read your own usage, not your neighbour's
    assert c.get("/v1/usage?team=rate-team", headers=bearer(ADMIN_KEY)).json()["team"] == "rate-team"

    denied = {(e["detail"]["reason"], e["team"]) for e in c.get("/v1/audit?type=access.denied&limit=500", headers=bearer(ADMIN_KEY)).json()["events"]}
    assert {("team_mismatch", "rate-team"), ("team_mismatch", "other-team"), ("unknown_team", "unregistered")} <= denied


# ------------------------------------------------------------------------------------------------ the audit trail
def test_the_audit_trail_is_kept_per_team_in_redis_and_survives_a_restart(make_secure_redis_client):
    first = make_secure_redis_client()
    ta, tb = mint(first, "team-a", "team_admin"), mint(first, "team-b", "team_admin")
    ask(first, ta, "private marker 4c1d-a"), ask(first, tb, "private marker 4c1d-b")
    ask(first, GHOST_KEY)                                                                    # a failed login: it belongs to no team
    make_secure_redis_client.stop(first)                                                     # shutting down flushes pending audit writes

    second = make_secure_redis_client(prefix=first.prefix)
    everyone = second.get("/v1/audit?limit=500", headers=bearer(ADMIN_KEY)).json()
    assert everyone["source"] == "redis" and {"key.created", "request", "auth.failure"} <= {e["type"] for e in everyone["events"]}
    mine = second.get("/v1/audit?limit=500", headers=bearer(ta)).json()["events"]
    assert mine and {e["team"] for e in mine} == {"team-a"}                                  # written before the restart, readable after it
    assert second.get("/v1/audit?team=team-b", headers=bearer(ta)).status_code == 403

    r = sync_redis.from_url(REDIS_URL)
    streams = {k.decode() for k in r.scan_iter(f"{first.prefix}-audit:*")}
    assert {f"{first.prefix}-audit:all", f"{first.prefix}-audit:t:team-a", f"{first.prefix}-audit:t:team-b"} <= streams
    for team in ("team-a", "team-b"):
        entries = r.xrange(f"{first.prefix}-audit:t:{team}")
        assert entries and {json.loads(fields[b"e"])["team"] for _, fields in entries} == {team}      # a team's stream holds only that team
    streamed = b"".join(fields[b"e"] for s in streams for _, fields in r.xrange(s))
    assert b"private marker" not in streamed and b"capital" not in streamed                  # who, what, how much: never the conversation


def test_the_audit_file_chain_verifies_after_real_traffic_and_the_cli_catches_an_edit(make_secure_redis_client, tmp_path):
    path = tmp_path / "audit" / "audit.jsonl"
    c = make_secure_redis_client(AUDIT_LOG_PATH=str(path))
    key = mint(c, "team-a")
    for _ in range(3):
        ask(c, key)
    ask(c, GHOST_KEY)
    make_secure_redis_client.stop(c)

    def verify():
        return subprocess.run([sys.executable, "-m", "app.security", "audit-verify", str(path)], cwd=REPO, capture_output=True, text=True, timeout=60)

    ok = verify()
    assert ok.returncode == 0 and "chain intact" in ok.stdout, ok.stdout + ok.stderr
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 5
    forged = json.loads(lines[2])
    forged["team"] = "team-z"                                                                # rewrite history: pretend another team did it
    lines[2] = json.dumps(forged)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    bad = verify()
    assert bad.returncode == 1 and "TAMPERED" in bad.stdout and "line 3" in bad.stdout, bad.stdout
