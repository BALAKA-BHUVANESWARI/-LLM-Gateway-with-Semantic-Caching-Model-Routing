"""The audit trail, the request middleware (ids, headers, body limit) and secret hygiene, over HTTP. No Redis needed."""
import json
import logging
import re

import pytest

from app.config import _JsonFormatter, load_settings
from app.errors import ProviderError
from app.providers.base import Completion, HealthStatus, LLMProvider
from app.providers.mock import MockProvider
from app.security import redact
from app.security.keys import MemoryKeyStore
from app.security.middleware import RequestTooLarge, SecurityMiddleware
from app.security.runtime import build_security
from tests.conftest import ADMIN_KEY, BODY, bearer, mint

URL = "/v1/chat/completions"
GHOST_KEY = "llmgw_0123456789_" + "x" * 43


def events(c, key=ADMIN_KEY, **params):
    r = c.get("/v1/audit", params={"limit": 500, **params}, headers=bearer(key))
    assert r.status_code == 200, r.text
    return r.json()["events"]


def chat(c, key, **extra):
    return c.post(URL, json={**BODY, **extra}, headers=bearer(key))


# ------------------------------------------------------------------------------------------------ what an event holds
def test_a_chat_call_leaves_one_event_with_the_facts_and_none_of_the_conversation(make_secure_client):
    c = make_secure_client()
    key = mint(c, "team-a")
    prompt = "What is the capital of France? marker-7f3a-private"
    r = c.post(URL, json={"model": "mock-cheap", "temperature": 0, "messages": [{"role": "user", "content": prompt}]}, headers=bearer(key))
    answer = r.json()["choices"][0]["message"]["content"]
    mine = [e for e in events(c, team="team-a", type="request") if e["path"] == URL]
    assert len(mine) == 1
    e = mine[0]
    assert (e["team"], e["role"], e["auth"], e["method"], e["status"], e["outcome"]) == ("team-a", "member", "key", "POST", 200, "success")
    assert e["key_id"] == key.split("_")[1] and e["request_id"] == r.headers["x-request-id"] and e["ip"]
    assert e["detail"]["model"] == "mock-cheap" and float(e["detail"]["cost_usd"]) > 0 and e["latency_ms"] > 0
    blob = json.dumps(events(c))
    assert "marker-7f3a-private" not in blob and answer not in blob                       # who, what, how much: never what was said


def test_failed_logins_are_recorded_without_the_key_that_failed(make_secure_client):
    c = make_secure_client()
    c.post(URL, json=BODY)
    chat(c, GHOST_KEY)
    rows = events(c, type="auth.failure")
    assert {r["detail"]["reason"] for r in rows} == {"missing", "unknown_or_wrong_secret"}
    assert all(r["outcome"] == "denied" and r["status"] == 401 and "team" not in r and "key_id" not in r for r in rows)
    assert "x" * 43 not in json.dumps(rows)                                                  # the presented secret is not in the trail


def sample(c, name_and_labels):
    """One Prometheus sample read from /metrics. Counters are process-wide, so a test compares before and after."""
    for line in c.get("/metrics").text.splitlines():
        if line.startswith(name_and_labels + " "):
            return float(line.rsplit(" ", 1)[1])
    return 0.0


def test_a_refusal_names_who_was_refused_and_why(make_secure_client):
    c = make_secure_client(routing_yaml="teams:\n  frugal:\n    allowed_models: [mock-cheap]\n")
    member, frugal = mint(c, "team-a"), mint(c, "frugal")
    counters = {r: f'gateway_access_denied_total{{reason="{r}"}}' for r in ("scope", "team_mismatch", "model")}
    before = {r: sample(c, name) for r, name in counters.items()}
    c.get("/v1/keys", headers=bearer(member))                                                # no `keys` permission
    c.post(URL, json=BODY, headers={**bearer(member), "X-Team-Id": "team-b"})                # somebody else's team
    chat(c, frugal, model="mock-strong")                                                     # a model this team may not use
    denied = {(e["detail"]["reason"], e["team"]): e for e in events(c, type="access.denied")}
    assert {("scope:keys", "team-a"), ("team_mismatch", "team-a"), ("model", "frugal")} <= set(denied)
    mine = denied[("scope:keys", "team-a")]
    assert mine["key_id"] == member.split("_")[1] and mine["status"] == 403 and mine["outcome"] == "denied"
    assert denied[("team_mismatch", "team-a")]["path"] == URL and denied[("model", "frugal")]["status"] == 403
    for reason, name in counters.items():                                                    # every refusal is also a metric, one each
        assert sample(c, name) - before[reason] == 1, reason


def test_key_changes_and_audit_reads_are_audited_and_never_contain_the_secret(make_secure_client):
    c = make_secure_client()
    created = c.post("/v1/keys", json={"team": "team-a", "role": "member", "name": "bot"}, headers=bearer(ADMIN_KEY)).json()
    rotated = c.post(f"/v1/keys/{created['id']}/rotate", headers=bearer(ADMIN_KEY)).json()
    c.delete(f"/v1/keys/{rotated['id']}", headers=bearer(ADMIN_KEY))
    rows = events(c, team="team-a")
    by_type = {r["type"]: r for r in rows}
    assert {"key.created", "key.rotated", "key.revoked"} <= set(by_type)
    assert by_type["key.created"]["detail"]["key_id"] == created["id"] and by_type["key.created"]["detail"]["role"] == "member"
    assert by_type["key.rotated"]["detail"]["old_key_id"] == created["id"] and by_type["key.rotated"]["detail"]["new_key_id"] == rotated["id"]
    assert by_type["key.created"]["key_id"] == "bootstrap" and by_type["key.created"]["detail"]["actor_team"] == "platform"
    dumped = json.dumps(events(c))
    for secret in (created["key"].split("_", 2)[2], rotated["key"].split("_", 2)[2], ADMIN_KEY):
        assert secret not in dumped
    assert any(e["type"] == "audit.read" for e in events(c)) is True                          # looking at the trail is itself on the trail


# ------------------------------------------------------------------------------------------------ who may read the trail
def test_each_team_admin_reads_only_their_own_teams_trail(make_secure_client):
    c = make_secure_client()
    ta, tb = mint(c, "team-a", "team_admin"), mint(c, "team-b", "team_admin")
    member_a = mint(c, "team-a")
    chat(c, member_a), chat(c, tb), chat(c, GHOST_KEY)
    seen_a, seen_b = events(c, ta), events(c, tb)
    assert seen_a and {e["team"] for e in seen_a} == {"team-a"} and seen_b and {e["team"] for e in seen_b} == {"team-b"}
    assert not any(e["type"].startswith("auth.") for e in seen_a + seen_b)                    # login failures have no team: admin-only
    assert c.get("/v1/audit?team=team-b", headers=bearer(ta)).status_code == 403
    assert c.get("/v1/audit", headers=bearer(member_a)).status_code == 403                    # a member reads nothing
    assert c.get("/v1/audit?team=team-a", headers=bearer(ta)).status_code == 200
    everyone = events(c)
    assert {"team-a", "team-b"} <= {e.get("team") for e in everyone} and any(e["type"] == "auth.failure" for e in everyone)
    assert {e["team"] for e in events(c, team="team-b")} == {"team-b"}


def test_what_an_admin_does_to_a_team_is_visible_to_that_team(make_secure_client):
    c = make_secure_client()
    ta = mint(c, "team-a", "team_admin")
    c.post("/v1/keys", json={"team": "team-a", "role": "member", "name": "added-by-platform"}, headers=bearer(ADMIN_KEY))
    mine = [e for e in events(c, ta) if e["type"] == "key.created" and e["detail"].get("name") == "added-by-platform"]
    assert len(mine) == 1 and mine[0]["key_id"] == "bootstrap" and mine[0]["detail"]["actor_team"] == "platform"


def test_audit_query_parameters_are_validated(make_secure_client):
    c = make_secure_client()
    h = bearer(ADMIN_KEY)
    assert c.get("/v1/audit?type=bogus", headers=h).status_code == 400
    assert c.get("/v1/audit?since=yesterday", headers=h).status_code == 400
    assert c.get("/v1/audit?limit=0", headers=h).status_code == 400 and c.get("/v1/audit?limit=501", headers=h).status_code == 400
    assert c.get("/v1/audit?team=bad%20team", headers=h).status_code == 400
    assert c.get("/v1/audit?since=2999-01-01T00:00:00Z", headers=h).json()["count"] == 0
    assert c.get("/v1/audit?since=0", headers=h).json()["count"] >= 1
    assert c.get("/v1/audit", headers=h).json()["source"] == "memory"


def test_which_calls_are_recorded_is_configurable_but_security_events_are_always_kept(make_secure_client):
    for mode, expect_ok_call in (("denied", False), ("off", False), ("all", True)):
        c = make_secure_client(security_yaml=f"audit:\n  requests: {mode}\n")
        key = mint(c, "team-a")
        chat(c, key)                                                                         # a successful call
        c.post(URL, json=BODY, headers={**bearer(key), "X-Team-Id": "team-b"})                # a refused call
        chat(c, GHOST_KEY)                                                                   # a failed login
        rows = events(c)
        ok_calls = [e for e in rows if e["type"] == "request" and e["path"] == URL and e["status"] == 200]
        assert bool(ok_calls) is expect_ok_call, mode
        assert any(e["type"] == "key.created" for e in rows), mode
        assert any(e["type"] == "access.denied" for e in rows), mode
        assert any(e["type"] == "auth.failure" for e in rows), mode


def test_a_stream_is_audited_when_it_ends(make_secure_client):
    c = make_secure_client()
    key = mint(c, "team-a")
    r = c.post(URL, json={**BODY, "stream": True}, headers=bearer(key))
    assert r.status_code == 200 and "[DONE]" in r.text
    e = [e for e in events(c, team="team-a", type="request") if e["path"] == URL][0]
    assert e["status"] == 200 and e["latency_ms"] > 0 and e["detail"]["model"] == "mock-cheap"


class Clock:
    def __init__(self):
        self.t = 9000.0

    def __call__(self):
        return self.t


def test_a_flood_of_bad_keys_becomes_a_handful_of_events_and_is_counted(make_secure_client):
    c = make_secure_client()
    clock = Clock()
    c.app.state.security.auth.throttle.clock = clock
    for _ in range(80):
        chat(c, GHOST_KEY)
    clock.t += 301                                                                           # let the lockout lapse so we can read the trail
    auth_events = [e for e in events(c) if e["type"].startswith("auth.")]
    assert 2 <= len(auth_events) <= 6                                                        # first failure, the lockout, the first refusal: not 80
    assert {"auth.failure", "auth.lockout", "auth.locked"} <= {e["type"] for e in auth_events}
    assert 'gateway_audit_suppressed_total{type="auth.failure"}' in c.get("/metrics").text    # ... and nothing is silently lost: it is counted


# ------------------------------------------------------------------------------------------------ the middleware
def test_a_sane_request_id_is_kept_and_anything_else_is_replaced(make_secure_client):
    c = make_secure_client()
    assert c.get("/health", headers={"X-Request-ID": "trace-0123456789"}).headers["x-request-id"] == "trace-0123456789"
    for bad in ("short", "has spaces in it 12345", "x" * 65, "semi;colon=0123456789", "quote\"0123456789", "<script>0123456789"):
        got = c.get("/health", headers={"X-Request-ID": bad}).headers["x-request-id"]
        assert got != bad and re.fullmatch(r"[0-9a-f]{32}", got), bad


def test_security_headers_are_on_every_response_including_errors(make_secure_client):
    c = make_secure_client()
    key = mint(c, "team-a")
    for r in (c.get("/health"), c.post(URL, json=BODY), c.get("/nope"), chat(c, key), c.get("/ui")):
        assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "DENY"
        assert r.headers["referrer-policy"] == "no-referrer"
    assert c.get("/v1/models", headers=bearer(key)).headers["cache-control"] == "no-store"      # API answers are never cached by a browser or proxy
    assert "frame-ancestors 'none'" in c.get("/ui").headers["content-security-policy"]
    assert "cache-control" not in c.get("/health").headers


def test_an_oversized_body_is_refused_and_audited(make_secure_client):
    c = make_secure_client(security_yaml="request:\n  max_body_bytes: 2048\n")
    r = c.post(URL, json={**BODY, "messages": [{"role": "user", "content": "x" * 4000}]}, headers=bearer(mint(c, "team-a")))
    assert r.status_code == 413
    e = [e for e in events(c, type="request.rejected")][0]
    assert e["detail"]["reason"] == "body_too_large" and e["detail"]["limit_bytes"] == 2048 and e["status"] == 413 and e["outcome"] == "denied"


def test_a_body_without_content_length_is_still_cut_off(make_secure_client):
    c = make_secure_client(security_yaml="request:\n  max_body_bytes: 2048\n")

    def chunks():
        yield b'{"messages": [{"role": "user", "content": "'
        yield b"x" * 4000
        yield b'"}]}'

    r = c.post(URL, content=chunks(), headers={**bearer(mint(c, "team-a")), "Content-Type": "application/json"})
    assert r.status_code == 413


async def test_the_limit_applies_while_the_body_streams_in_not_after(tmp_path):
    """Raw ASGI: five 400-byte chunks against a 1000-byte limit. The application must never be handed the fourth."""
    cfg = tmp_path / "s.yaml"
    cfg.write_text("request:\n  max_body_bytes: 1024\n")
    env = {"SECURITY_CONFIG": str(cfg)}
    sec = build_security(load_settings(env), env, store=MemoryKeyStore())
    served = []

    async def downstream(scope, receive, send):
        while True:
            msg = await receive()
            served.append(len(msg.get("body", b"")))
            if not msg.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    queue = [{"type": "http.request", "body": b"a" * 400, "more_body": True} for _ in range(4)] + [{"type": "http.request", "body": b"a"}]

    async def receive():
        return queue.pop(0)

    sent = []

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": [], "client": ("1.2.3.4", 5), "state": {}}
    with pytest.raises(RequestTooLarge):
        await SecurityMiddleware(downstream, sec)(scope, receive, send)
    assert served == [400, 400] and sum(served) <= 1024                                         # stopped at the third chunk (1200 > 1024)


# ------------------------------------------------------------------------------------------------ secrets never leave
GROQ_SENTINEL = "gsk_" + "ZzTopSecretSentinelValue0123456789"
OPENAI_SENTINEL = "sk-proj-" + "AnotherSentinelValue0123456789abc"
PEPPER = "pepper-sentinel-0123456789-abcdef"
METRICS = "metrics-sentinel-0123456789-abcdef"


class EchoingProvider(LLMProvider):
    """An upstream that echoes the API key it was given in its error messages, as some real providers do."""
    name = "groq"

    def __init__(self, kind):
        self.kind = kind

    async def complete(self, request, model):
        raise ProviderError("groq", f"Incorrect API key provided: {GROQ_SENTINEL}. See https://x/?api_key={OPENAI_SENTINEL}",
                            kind=self.kind, status_code=401 if self.kind == "auth" else 400)

    async def health_check(self):
        return HealthStatus("groq", True, 1.0)


@pytest.mark.parametrize("kind", ["bad_request", "unavailable", "auth"])
def test_no_secret_reaches_a_response_header_or_log_line_even_when_an_upstream_echoes_one(make_secure_client, kind):
    from fastapi.testclient import TestClient

    from app.main import create_app

    lines = []
    handler = logging.Handler()
    handler.emit = lambda rec: lines.append(_JsonFormatter().format(rec))
    gateway_logger = logging.getLogger("gateway")
    env = {"PRICING_FILE": "config/pricing.yaml", "CACHE_ENABLED": "false", "LIMITS_ENABLED": "false", "RETRY_MAX_ATTEMPTS": "1",
           "AUTH_MODE": "required", "GATEWAY_ADMIN_KEY": ADMIN_KEY, "GATEWAY_KEY_PEPPER": PEPPER, "METRICS_TOKEN": METRICS,
           "GROQ_API_KEY": GROQ_SENTINEL, "OPENAI_API_KEY": OPENAI_SENTINEL}
    settings = load_settings(env)
    try:
        app = create_app(settings=settings, env=env, key_store=MemoryKeyStore(),
                         providers={"mock": MockProvider(settings.mock), "groq": EchoingProvider(kind)})
        gateway_logger.addHandler(handler)        # after create_app: setup_logging() replaces the logger's handlers
        c = TestClient(app)
        key = mint(c, "team-a")
        responses = [
            c.post(URL, json={**BODY, "model": "openai/gpt-oss-20b"}, headers=bearer(key)),     # the echoing upstream
            chat(c, key), chat(c, GHOST_KEY), c.post(URL, json=BODY),
            c.get("/v1/models", headers=bearer(key)), c.get("/v1/whoami", headers=bearer(key)),
            c.get("/v1/keys", headers=bearer(ADMIN_KEY)), c.get("/v1/audit?limit=500", headers=bearer(ADMIN_KEY)),
            c.get("/v1/routing/stats", headers=bearer(ADMIN_KEY)), c.get("/metrics", headers=bearer(METRICS)),
            c.get("/openapi.json"), c.get("/health"),
        ]
    finally:
        gateway_logger.removeHandler(handler)
    wire = "\n".join(f"{r.status_code} {dict(r.headers)} {r.text}" for r in responses)
    everything = wire + "\n".join(lines)
    secret_part_of_key = key.split("_", 2)[2]
    for secret in (GROQ_SENTINEL, OPENAI_SENTINEL, PEPPER, METRICS, ADMIN_KEY, secret_part_of_key):
        # the key itself is returned once, by POST /v1/keys; that response is excluded above (mint() reads it directly)
        assert secret not in everything, f"{secret[:8]}... leaked"
    assert responses[0].status_code in (400, 502), responses[0].text                                   # the upstream error did reach the client ...
    assert "REDACTED" in responses[0].text or kind == "auth"                                           # ... scrubbed (auth errors say nothing at all)
    assert lines                                                                                       # and we really did capture log output
    redact.forget_all()
