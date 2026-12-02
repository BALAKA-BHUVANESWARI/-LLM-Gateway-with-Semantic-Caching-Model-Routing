"""AUTH_MODE=required over HTTP: who gets in, what each role may do, and that one tenant cannot reach another.
Uses an in-memory key store (no Redis); tests/integration/test_auth_redis.py repeats the important parts against real Redis."""
import asyncio
import time

import pytest

from app.security.keys import MemoryKeyStore, StoreUnavailable
from tests.conftest import ADMIN_KEY, BODY, bearer, mint

URL = "/v1/chat/completions"
GHOST_KEY = "llmgw_0123456789_" + "x" * 43                       # well-formed, but no such key
EXPLAIN = {"messages": [{"role": "user", "content": "What is the capital of France?"}]}


def chat(c, key, team=None, **extra):
    headers = {**bearer(key), **({"X-Team-Id": team} if team else {})}
    return c.post(URL, json={**BODY, **extra}, headers=headers)


def code(r):
    return r.json()["error"]["code"]


# ------------------------------------------------------------------------------------------------ auth off = nothing changes
def test_with_auth_off_no_key_is_needed_and_x_team_id_is_trusted(make_client):
    c = make_client()
    assert c.post(URL, json=BODY, headers={"X-Team-Id": "anyone"}).status_code == 200
    assert c.post(URL, json=BODY).status_code == 200
    who = c.get("/v1/whoami", headers={"X-Team-Id": "t1"}).json()
    assert who["auth"] == "off" and who["team"] == "t1"
    assert c.get("/v1/routing/stats").status_code == 200 and c.get("/v1/models").status_code == 200


def test_with_auth_off_key_management_and_the_audit_api_refuse_to_exist(make_client):
    """Otherwise anyone could mint keys that become valid the day AUTH_MODE is switched to required."""
    c = make_client()
    for method, path in (("GET", "/v1/keys"), ("POST", "/v1/keys"), ("DELETE", "/v1/keys/0123456789"), ("GET", "/v1/audit")):
        r = c.request(method, path, **({"json": {}} if method == "POST" else {}))
        assert r.status_code == 409 and code(r) == "auth_disabled", (method, path)


# ------------------------------------------------------------------------------------------------ authentication
def test_requests_without_credentials_are_refused_in_the_openai_error_shape(make_secure_client):
    c = make_secure_client()
    r = c.post(URL, json=BODY)
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    assert r.json() == {"error": {"message": "Missing API key: send  Authorization: Bearer <key>", "type": "authentication_error",
                                  "code": "missing_api_key", "param": None}}
    assert c.post(URL, json=BODY, headers={"Authorization": "Basic dXNlcjpwYXNz"}).status_code == 401      # only Bearer counts
    assert c.post(URL, json=BODY, headers={"X-Team-Id": "team-a"}).status_code == 401                       # a team name is not a credential


def test_unknown_wrong_and_malformed_keys_all_get_the_same_answer(make_secure_client):
    c = make_secure_client()
    real = mint(c, "team-a")
    key_id = real.split("_")[1]
    wrong_secret = f"llmgw_{key_id}_" + "y" * 43                 # a real id with the wrong secret
    answers = {chat(c, k).text for k in (GHOST_KEY, wrong_secret, "not-a-key", "llmgw_garbage", real[:-1] + "!")}
    assert len(answers) == 1                                      # nothing tells an attacker which part was wrong
    r = chat(c, wrong_secret)
    assert r.status_code == 401 and code(r) == "invalid_api_key" and r.headers["www-authenticate"] == "Bearer"


def test_a_valid_key_works_and_every_response_carries_a_request_id(make_secure_client):
    c = make_secure_client()
    r = chat(c, mint(c, "team-a"))
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"]
    assert len(r.headers["x-request-id"]) >= 8


def test_revoked_and_expired_keys_say_so_only_after_the_secret_verified(make_secure_client):
    store = MemoryKeyStore()
    c = make_secure_client(store=store)
    key = mint(c, "team-a")
    key_id = key.split("_")[1]
    assert chat(c, key).status_code == 200
    asyncio.run(store.set_expiry(key_id, time.time() - 1))
    r = chat(c, key)
    assert r.status_code == 401 and code(r) == "api_key_expired"
    key2 = mint(c, "team-a")
    assert chat(c, key2).status_code == 200
    assert c.delete(f"/v1/keys/{key2.split('_')[1]}", headers=bearer(ADMIN_KEY)).status_code == 200
    r = chat(c, key2)
    assert r.status_code == 401 and code(r) == "api_key_revoked"
    assert code(chat(c, f"llmgw_{key2.split('_')[1]}_" + "q" * 43)) == "invalid_api_key"        # without the secret: no hint at all


def test_authentication_fails_closed_when_the_key_store_is_down(make_secure_client):
    class DownStore(MemoryKeyStore):
        async def get(self, key_id):
            raise StoreUnavailable("ConnectionError")

    c = make_secure_client(store=DownStore())
    r = chat(c, GHOST_KEY)
    assert r.status_code == 503 and code(r) == "auth_unavailable" and "retry-after" in r.headers      # never "let it through"
    assert chat(c, ADMIN_KEY).status_code == 200                                                        # the break-glass admin key still works


def test_the_environment_admin_key_is_a_working_but_unrevocable_principal(make_secure_client):
    c = make_secure_client()
    who = c.get("/v1/whoami", headers=bearer(ADMIN_KEY)).json()
    assert who["role"] == "admin" and who["key_id"] == "bootstrap" and who["auth_method"] == "bootstrap" and "any_team" in who["scopes"]
    assert c.delete("/v1/keys/bootstrap", headers=bearer(ADMIN_KEY)).status_code == 404
    assert chat(c, ADMIN_KEY + "x").status_code == 401 and chat(c, ADMIN_KEY[:-1]).status_code == 401


def test_public_endpoints_stay_public_and_the_docs_offer_an_authorize_button(make_secure_client):
    c = make_secure_client()
    for path in ("/health", "/ui", "/docs", "/openapi.json", "/metrics"):
        assert c.get(path).status_code == 200, path
    schemes = c.get("/openapi.json").json()["components"]["securitySchemes"]
    assert any(s.get("type") == "http" and s.get("scheme") == "bearer" for s in schemes.values())


# ------------------------------------------------------------------------------------------------ roles: which endpoint needs what
ENDPOINTS = [   # (method, path, lowest role allowed, extra kwargs)
    ("post", URL, "member", {"json": BODY}),
    ("get", "/v1/models", "member", {}),
    ("get", "/v1/whoami", "member", {}),
    ("post", "/v1/routing/explain", "member", {"json": EXPLAIN}),
    ("get", "/v1/usage", "member", {}),
    ("delete", "/v1/cache", "team_admin", {}),
    ("get", "/v1/keys", "team_admin", {}),
    ("get", "/v1/audit", "team_admin", {}),
    ("get", "/v1/routing/stats", "admin", {}),
    ("get", "/health/providers", "admin", {}),
    ("get", "/health/cache", "admin", {}),
]
RANK = {"member": 0, "team_admin": 1, "admin": 2}


@pytest.mark.parametrize("method, path, lowest, kwargs", ENDPOINTS, ids=[f"{m} {p}" for m, p, _, _ in ENDPOINTS])
def test_every_endpoint_enforces_its_role(make_secure_client, method, path, lowest, kwargs):
    c = make_secure_client()
    assert c.request(method, path, **kwargs).status_code == 401                                          # no key: never reachable
    for role in RANK:
        key = ADMIN_KEY if role == "admin" else mint(c, "team-a", role)
        r = c.request(method, path, headers=bearer(key), **kwargs)
        if RANK[role] >= RANK[lowest]:
            assert r.status_code not in (401, 403), (role, r.status_code, r.text)
        else:
            assert r.status_code == 403 and code(r) == "insufficient_scope", (role, r.status_code, r.text)


def test_a_key_can_be_narrowed_to_fewer_permissions_than_its_role(make_secure_client):
    c = make_secure_client()
    chat_only = mint(c, "team-a", "member", scopes=["chat"])
    assert chat(c, chat_only).status_code == 200
    for path in ("/v1/models", "/v1/usage", "/v1/whoami"):
        r = c.get(path, headers=bearer(chat_only))
        assert path == "/v1/whoami" and r.status_code == 200 or r.status_code == 403, path        # whoami needs no scope
    r = c.post("/v1/keys", json={"role": "member", "scopes": ["keys"]}, headers=bearer(ADMIN_KEY))
    assert r.status_code == 400 and code(r) == "invalid_scopes"                                      # a role cannot be widened


# ------------------------------------------------------------------------------------------------ tenant boundaries
def test_the_team_comes_from_the_key_and_cannot_be_claimed_with_a_header(make_secure_client):
    c = make_secure_client()
    a, b = mint(c, "team-a"), mint(c, "team-b")
    assert chat(c, a, team="team-a").status_code == 200                                                # naming your own team is fine
    spoof = chat(c, a, team="team-b")
    assert spoof.status_code == 403 and code(spoof) == "team_mismatch"
    assert c.post("/v1/routing/explain", json=EXPLAIN, headers={**bearer(a), "X-Team-Id": "team-b"}).status_code == 403
    assert chat(c, a, team="bad team!").status_code == 400
    assert chat(c, ADMIN_KEY, team="team-b").status_code == 403                                         # not even an admin acts as another team on the data plane
    events = c.get("/v1/audit?type=request&limit=50", headers=bearer(ADMIN_KEY)).json()["events"]
    teams = {e["team"] for e in events if e["path"] == URL and e["status"] == 200}
    assert teams == {"team-a"}                                                                          # the successful call was billed to the key's team
    assert b                                                                                            # (b exists, and was never used)


def test_a_team_admin_sees_and_manages_only_their_own_team(make_secure_client):
    c = make_secure_client()
    ta, tb = mint(c, "team-a", "team_admin"), mint(c, "team-b", "team_admin")
    member_a = mint(c, "team-a", "member", name="a-member")
    mint(c, "team-b", "member", name="b-member")
    mine = c.get("/v1/keys", headers=bearer(ta)).json()
    assert mine["team"] == "team-a" and {k["team"] for k in mine["keys"]} == {"team-a"} and mine["count"] == 2
    assert c.get("/v1/keys?team=team-b", headers=bearer(ta)).status_code == 403                         # asking for another team is refused ...
    assert c.get("/v1/keys?team=team-a", headers=bearer(ta)).status_code == 200                         # ... asking for your own is fine
    b_id = c.get("/v1/keys", headers=bearer(tb)).json()["keys"][0]["id"]
    for r in (c.delete(f"/v1/keys/{b_id}", headers=bearer(ta)), c.post(f"/v1/keys/{b_id}/rotate", headers=bearer(ta))):
        assert r.status_code == 404 and code(r) == "key_not_found"                                       # another team's key looks like no key
    assert c.delete("/v1/keys/ffffffffff", headers=bearer(ta)).json() == c.delete(f"/v1/keys/{b_id}", headers=bearer(ta)).json()
    assert chat(c, member_a).status_code == 200 and chat(c, tb).status_code == 200                      # and nothing was revoked
    assert len(c.get("/v1/keys", headers=bearer(ADMIN_KEY)).json()["keys"]) == 4                        # the admin sees every team
    assert c.get("/v1/keys?team=team-b", headers=bearer(ADMIN_KEY)).json()["count"] == 2


def test_nobody_can_raise_their_own_privilege_or_reach_a_higher_key(make_secure_client):
    c = make_secure_client()
    ta = mint(c, "team-a", "team_admin")
    for body in ({"role": "admin"}, {"team": "team-b", "role": "member"}, {"team": "team-b", "role": "team_admin"}):
        r = c.post("/v1/keys", json=body, headers=bearer(ta))
        assert r.status_code == 403 and code(r) == "forbidden_role", body
    ok = c.post("/v1/keys", json={"role": "team_admin", "name": "deputy"}, headers=bearer(ta))
    assert ok.status_code == 201 and ok.json()["team"] == "team-a"                                      # may create a peer, for their own team
    platform_key = c.post("/v1/keys", json={"team": "team-a", "role": "admin"}, headers=bearer(ADMIN_KEY)).json()
    r = c.delete(f"/v1/keys/{platform_key['id']}", headers=bearer(ta))
    assert r.status_code == 403 and code(r) == "forbidden_role"                                         # an admin key filed under their team stays untouchable
    assert c.post(f"/v1/keys/{platform_key['id']}/rotate", headers=bearer(ta)).status_code == 403
    member = mint(c, "team-a", "member")
    assert c.post("/v1/keys", json={}, headers=bearer(member)).status_code == 403                       # a member manages nothing


def test_key_lifecycle_create_list_rotate_revoke(make_secure_client):
    c = make_secure_client()
    created = c.post("/v1/keys", json={"team": "team-a", "name": "ci-bot", "expires_in_days": 30}, headers=bearer(ADMIN_KEY))
    body = created.json()
    assert created.status_code == 201 and body["key"].startswith("llmgw_") and body["warning"]
    assert body["name"] == "ci-bot" and body["status"] == "active" and body["created_by"] == "bootstrap-admin"
    assert 29 * 86400 < body["expires_at"] - time.time() <= 30 * 86400
    listed = c.get("/v1/keys?team=team-a", headers=bearer(ADMIN_KEY)).text
    assert body["key"] not in listed and body["key"].split("_", 2)[2] not in listed and "hash" not in listed     # the secret is shown once, ever

    rotated = c.post(f"/v1/keys/{body['id']}/rotate", json={"grace_s": 3600}, headers=bearer(ADMIN_KEY)).json()
    assert rotated["replaces"] == body["id"] and rotated["team"] == "team-a" and rotated["expires_at"] == body["expires_at"]
    assert chat(c, body["key"]).status_code == 200 and chat(c, rotated["key"]).status_code == 200        # both work during the grace period
    keys = {k["id"]: k for k in c.get("/v1/keys", headers=bearer(ADMIN_KEY)).json()["keys"]}
    assert 3500 < keys[body["id"]]["expires_at"] - time.time() <= 3600                                   # the old one now expires soon

    again = c.post(f"/v1/keys/{rotated['id']}/rotate", headers=bearer(ADMIN_KEY)).json()                 # grace 0: the old key dies at once
    assert code(chat(c, rotated["key"])) == "api_key_revoked" and chat(c, again["key"]).status_code == 200
    assert c.post(f"/v1/keys/{rotated['id']}/rotate", headers=bearer(ADMIN_KEY)).status_code == 409      # a revoked key cannot be rotated

    r = c.delete(f"/v1/keys/{again['id']}", headers=bearer(ADMIN_KEY))
    assert r.status_code == 200 and r.json()["status"] == "revoked"
    assert c.delete(f"/v1/keys/{again['id']}", headers=bearer(ADMIN_KEY)).status_code == 200            # idempotent
    assert code(chat(c, again["key"])) == "api_key_revoked"


def test_the_key_store_never_holds_a_secret(make_secure_client):
    store = MemoryKeyStore()
    c = make_secure_client(store=store, GATEWAY_KEY_PEPPER="pepper-0123456789abcdef-pepper")
    token = mint(c, "team-a")
    secret = token.split("_", 2)[2]
    assert chat(c, token).status_code == 200                                                             # the pepper changes the hash, not the behaviour
    stored = repr(list(store._rows.values()))
    assert secret not in stored and token not in stored and ADMIN_KEY not in stored


def test_invalid_key_requests_are_validated(make_secure_client):
    c = make_secure_client()
    h = bearer(ADMIN_KEY)
    for body in ({"role": "root"}, {"team": "bad team"}, {"name": "x" * 81}, {"expires_in_days": 0}, {"expires_in_days": 99999}, {"extra": 1}):
        assert c.post("/v1/keys", json=body, headers=h).status_code in (400, 422), body


# ------------------------------------------------------------------------------------------------ lockout
class Clock:
    def __init__(self):
        self.t = 5000.0

    def __call__(self):
        return self.t


def test_repeated_wrong_keys_lock_the_address_out_even_for_a_valid_key(make_secure_client):
    c = make_secure_client()
    good = mint(c, "team-a")
    clock = Clock()
    c.app.state.security.auth.throttle.clock = clock
    statuses = [chat(c, GHOST_KEY).status_code for _ in range(12)]
    assert statuses == [401] * 10 + [429] * 2                                                            # the 10th failure sets the lock
    locked = chat(c, good)
    assert locked.status_code == 429 and code(locked) == "too_many_failed_attempts" and int(locked.headers["retry-after"]) > 0
    assert c.get("/health").status_code == 200                                                           # only authentication is affected
    clock.t += 301
    assert chat(c, good).status_code == 200                                                              # released


def test_only_wrong_keys_count_not_missing_headers_or_stale_revoked_keys(make_secure_client):
    c = make_secure_client()
    good, stale = mint(c, "team-a"), mint(c, "team-a")
    c.delete(f"/v1/keys/{stale.split('_')[1]}", headers=bearer(ADMIN_KEY))
    for _ in range(30):
        assert c.post(URL, json=BODY).status_code == 401                                                 # no header at all
        assert code(chat(c, stale)) == "api_key_revoked"                                                  # a stale client retrying
    assert chat(c, good).status_code == 200                                                              # nobody was locked out by that


def test_lockout_thresholds_are_configurable(make_secure_client):
    c = make_secure_client(security_yaml="auth:\n  max_failed_attempts: 2\n  lockout_s: 60\n")
    assert [chat(c, GHOST_KEY).status_code for _ in range(4)] == [401, 401, 429, 429]


def test_forging_x_forwarded_for_does_not_dodge_the_lockout_when_no_proxy_is_trusted(make_secure_client):
    c = make_secure_client(security_yaml="auth:\n  max_failed_attempts: 3\n  lockout_s: 60\n", peer="203.0.113.50")
    statuses = [c.post(URL, json=BODY, headers={**bearer(GHOST_KEY), "X-Forwarded-For": f"198.51.100.{i}"}).status_code for i in range(6)]
    assert statuses == [401, 401, 401, 429, 429, 429]                                                   # a new "address" every time changed nothing


def test_behind_a_trusted_proxy_each_client_is_locked_out_on_its_own(make_secure_client):
    c = make_secure_client(security_yaml="auth:\n  max_failed_attempts: 3\n  lockout_s: 60\n  trusted_proxies: [10.0.0.0/8]\n", peer="10.1.2.3")
    good = mint(c, "team-a")

    def as_client(ip, key=GHOST_KEY):
        return c.post(URL, json=BODY, headers={**bearer(key), "X-Forwarded-For": f"9.9.9.9, {ip}"})

    assert [as_client("198.51.100.1").status_code for _ in range(4)] == [401, 401, 401, 429]            # this client is locked out ...
    assert as_client("198.51.100.1", good).status_code == 429
    assert as_client("198.51.100.2", good).status_code == 200                                           # ... the others behind the same proxy are not
    assert as_client("198.51.100.1", good).status_code == 429                                           # and "9.9.9.9" (forged) never mattered


# ------------------------------------------------------------------------------------------------ abuse protection
def test_requests_bigger_than_the_body_limit_are_refused_before_they_are_read(make_secure_client):
    c = make_secure_client(security_yaml="request:\n  max_body_bytes: 2048\n")
    key = mint(c, "team-a")
    big = {**BODY, "messages": [{"role": "user", "content": "x" * 5000}]}
    r = c.post(URL, json=big, headers=bearer(key))
    assert r.status_code == 413 and code(r) == "request_too_large" and "x-request-id" in r.headers
    assert c.post(URL, json=big).status_code == 413                                                      # size is checked even before authentication
    assert chat(c, key).status_code == 200


def test_chat_requests_are_checked_against_the_configured_limits(make_secure_client):
    c = make_secure_client(security_yaml=(
        "request:\n  max_messages: 3\n  max_message_chars: 50\n  max_total_chars: 80\n  max_stop_sequences: 2\n"
        "  max_tool_schema_chars: 300\n  max_tokens: 1000\ndefault:\n  max_tokens: 500\n"))
    key = mint(c, "team-a")

    def ask(**body):
        return c.post(URL, json={"model": "mock-cheap", "messages": [{"role": "user", "content": "hi"}], **body}, headers=bearer(key))

    assert ask().status_code == 200
    many = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}] * 2
    for body, reason in ((dict(messages=many), "max_messages"), (dict(messages=[{"role": "user", "content": "z" * 51}]), "max_message_chars"),
                         (dict(messages=[{"role": "user", "content": "q" * 45}, {"role": "assistant", "content": "w" * 45}]), "max_total_chars"),
                         (dict(stop=["a", "b", "c"]), "max_stop_sequences")):
        r = ask(**body)
        assert r.status_code == 400 and code(r) == "request_limit_exceeded", reason
    big_tool = {"type": "function", "function": {"name": "f", "description": "d" * 400}}
    assert ask(tools=[big_tool]).status_code == 400
    assert ask(max_tokens=500).status_code == 200
    r = ask(max_tokens=501)
    assert r.status_code == 400 and code(r) == "max_tokens_too_large" and "at most 500" in r.json()["error"]["message"]


def test_a_team_can_be_denied_tools_or_streaming_and_given_a_lower_token_cap(make_secure_client):
    c = make_secure_client(security_yaml=(
        "teams:\n  chat-bot:\n    allow_tools: false\n    max_tokens: 64\n  batch:\n    allow_streaming: false\n"))
    bot, batch, other = mint(c, "chat-bot"), mint(c, "batch"), mint(c, "other")
    tool = {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}

    def ask(key, **body):
        return c.post(URL, json={"model": "mock-cheap", "messages": [{"role": "user", "content": "hi"}], **body}, headers=bearer(key))

    r = ask(bot, tools=[tool])
    assert r.status_code == 403 and code(r) == "feature_not_allowed" and ask(other, tools=[tool]).status_code == 200
    assert ask(bot, max_tokens=65).status_code == 400 and ask(bot, max_tokens=64).status_code == 200
    r = ask(batch, stream=True)
    assert r.status_code == 403 and code(r) == "feature_not_allowed"
    assert ask(other, stream=True).status_code == 200 and ask(batch).status_code == 200


# ------------------------------------------------------------------------------------------------ model access per team
ROUTING = "teams:\n  frugal:\n    allowed_models: [mock-cheap]\n"


def test_a_teams_model_allow_list_applies_to_explicit_requests_overrides_and_the_model_list(make_secure_client):
    c = make_secure_client(routing_yaml=ROUTING)
    frugal, other = mint(c, "frugal"), mint(c, "other")
    r = chat(c, frugal, model="mock-strong")
    assert r.status_code == 403 and code(r) == "model_not_allowed"
    r = c.post(URL, json=BODY, headers={**bearer(frugal), "X-Model-Override": "mock-strong"})
    assert r.status_code == 403 and code(r) == "model_not_allowed"                                       # the override header is not a back door
    assert chat(c, frugal, model="mock-cheap").status_code == 200
    assert chat(c, other, model="mock-strong").status_code == 200
    assert {m["id"] for m in c.get("/v1/models", headers=bearer(frugal)).json()["data"]} == {"mock-cheap"}
    assert {"mock-cheap", "mock-strong"} <= {m["id"] for m in c.get("/v1/models", headers=bearer(other)).json()["data"]}


# ------------------------------------------------------------------------------------------------ /metrics token
def test_metrics_can_be_protected_with_a_token(make_secure_client):
    c = make_secure_client(METRICS_TOKEN="metrics-token-0123456789abcdef")
    assert c.get("/metrics").status_code == 401 and c.get("/metrics", headers=bearer("wrong")).status_code == 401
    assert c.get("/metrics", headers=bearer(ADMIN_KEY)).status_code == 401                               # an API key is not the metrics token
    ok = c.get("/metrics", headers=bearer("metrics-token-0123456789abcdef"))
    assert ok.status_code == 200 and "gateway_auth_requests_total" in ok.text
    assert c.get("/health").status_code == 200                                                           # the Docker healthcheck needs no token


def test_security_metrics_have_bounded_labels_and_count_what_happened(make_secure_client):
    c = make_secure_client()
    mint(c, "team-a")
    chat(c, GHOST_KEY)
    c.post(URL, json=BODY)
    text = c.get("/metrics").text
    assert 'gateway_auth_requests_total{result="invalid"}' in text and 'gateway_auth_requests_total{result="missing"}' in text
    assert "gateway_audit_events_total" in text
    assert "team-a" not in text and GHOST_KEY not in text                                                # no tenant, key or secret becomes a label
