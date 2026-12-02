"""API key format, hashing, the in-memory store, role/scope rules, and the failed-login throttle."""
import pytest

from app.errors import GatewayError
from app.security.keys import KEY_PREFIX, KeyRecord, MemoryKeyStore, hash_secret, new_key, parse_key
from app.security.rbac import (ROLE_SCOPES, SCOPES, Principal, acting_team, can_grant, can_manage_team, can_modify_key,
                               scopes_for, validate_team_id)
from app.security.throttle import AuthThrottle


# ------------------------------------------------------------------------------------------------ format and hashing
def test_a_new_key_round_trips_through_parse():
    key_id, secret, token = new_key()
    assert token == f"{KEY_PREFIX}_{key_id}_{secret}" and len(key_id) == 10 and len(secret) >= 43
    parsed = parse_key(token)
    assert parsed is not None and (parsed.key_id, parsed.secret) == (key_id, secret)


def test_secrets_containing_underscores_still_parse():
    assert parse_key("llmgw_0123456789_" + "ab_cd-ef" * 4).secret == "ab_cd-ef" * 4


@pytest.mark.parametrize("bad", [
    "", "llmgw", "llmgw_0123456789", "sk-" + "a" * 40, "llmgw_0123456789_short", "llmgw_01234567_" + "a" * 43,
    "llmgw_0123456789_" + "a" * 43 + "!", "LLMGW_0123456789_" + "a" * 43, "llmgw_0123456XYZ_" + "a" * 43, "llmgw_0123456789_" + "a" * 200,
])
def test_malformed_keys_do_not_parse(bad):
    assert parse_key(bad) is None


def test_keys_are_unique_and_hashes_depend_on_id_secret_and_pepper():
    a, b = new_key(), new_key()
    assert a[2] != b[2] and a[0] != b[0]
    h = hash_secret(a[0], a[1], b"pepper")
    assert h == hash_secret(a[0], a[1], b"pepper") and len(h) == 64
    assert h != hash_secret(a[0], a[1], b"other-pepper") and h != hash_secret(b[0], a[1], b"pepper") and h != hash_secret(a[0], b[1], b"pepper")
    assert a[1] not in h


def test_a_record_shows_status_and_never_its_hash():
    rec = KeyRecord(id="0123456789", hash="deadbeef" * 8, team="t", role="member", scopes=("chat",), created_at=100.0)
    assert rec.status(200.0) == "active"
    rec.expires_at = 150.0
    assert rec.status(200.0) == "expired" and rec.status(120.0) == "active"
    rec.revoked_at = 130.0
    assert rec.status(120.0) == "revoked"                       # revocation wins over everything
    assert "hash" not in rec.public() and "deadbeef" not in str(rec.public())


# ------------------------------------------------------------------------------------------------ memory store
async def test_memory_store_lifecycle_and_isolation_of_returned_copies():
    store = MemoryKeyStore()
    await store.create(KeyRecord(id="aaaaaaaaaa", hash="h1", team="a", role="member", scopes=("chat",), created_at=1))
    await store.create(KeyRecord(id="bbbbbbbbbb", hash="h2", team="b", role="member", scopes=("chat",), created_at=2))
    with pytest.raises(ValueError):
        await store.create(KeyRecord(id="aaaaaaaaaa", hash="x", team="a", role="member", scopes=("chat",)))
    assert [r.id for r in await store.list()] == ["aaaaaaaaaa", "bbbbbbbbbb"]
    assert [r.id for r in await store.list("b")] == ["bbbbbbbbbb"]
    assert await store.get("zzzzzzzzzz") is None
    got = await store.get("aaaaaaaaaa")
    got.team = "tampered"                                       # a returned record is a copy
    assert (await store.get("aaaaaaaaaa")).team == "a"
    assert await store.revoke("aaaaaaaaaa", 50.0) and not await store.revoke("nope", 50.0)
    await store.revoke("aaaaaaaaaa", 99.0)
    assert (await store.get("aaaaaaaaaa")).revoked_at == 50.0   # the first revocation time stays
    await store.set_expiry("bbbbbbbbbb", 500.0)
    await store.set_expiry("bbbbbbbbbb", 900.0)                 # an expiry can only be brought forward
    assert (await store.get("bbbbbbbbbb")).expires_at == 500.0
    await store.touch("bbbbbbbbbb", 77.0)
    await store.touch("missing", 77.0)                          # no ghost record
    assert (await store.get("bbbbbbbbbb")).last_used_at == 77.0 and await store.get("missing") is None


# ------------------------------------------------------------------------------------------------ roles and scopes
def test_each_role_is_a_strict_superset_of_the_one_below():
    assert set(ROLE_SCOPES["member"]) < set(ROLE_SCOPES["team_admin"]) < set(ROLE_SCOPES["admin"]) == set(SCOPES)
    assert "chat" in ROLE_SCOPES["member"] and "keys" not in ROLE_SCOPES["member"] and "any_team" not in ROLE_SCOPES["team_admin"]


def test_scopes_can_be_narrowed_but_never_widened():
    assert scopes_for("member") == ROLE_SCOPES["member"]
    assert scopes_for("member", ["usage", "chat"]) == ("chat", "usage")          # role order, no duplicates
    assert scopes_for("team_admin", ["chat", "chat"]) == ("chat",)
    for bad in (["keys"], ["nonsense"], []):
        with pytest.raises(ValueError):
            scopes_for("member", bad)
    with pytest.raises(ValueError):
        scopes_for("root")


def make(team="a", role="member", scopes=None, auth="key", key_id="k"):
    return Principal(team=team, role=role, scopes=frozenset(scopes if scopes is not None else ROLE_SCOPES[role]), key_id=key_id, auth=auth)


def test_who_may_grant_which_role():
    admin, tadmin, member = make("platform", "admin"), make("a", "team_admin"), make("a", "member")
    assert all(can_grant(admin, role, team) for role in ("member", "team_admin", "admin") for team in ("a", "zzz"))
    assert can_grant(tadmin, "member", "a") and can_grant(tadmin, "team_admin", "a")
    assert not can_grant(tadmin, "admin", "a")                  # no raising anyone to admin
    assert not can_grant(tadmin, "member", "b")                 # nor reaching another tenant
    assert not can_grant(member, "member", "a")                 # a member has no `keys` permission at all
    narrowed = make("a", "team_admin", scopes=["chat"])
    assert not can_grant(narrowed, "member", "a")               # scopes narrow powers too


def test_who_may_change_which_key():
    admin, tadmin = make("platform", "admin"), make("a", "team_admin")
    assert can_modify_key(admin, "anything", "admin")
    assert can_modify_key(tadmin, "a", "member") and can_modify_key(tadmin, "a", "team_admin")
    assert not can_modify_key(tadmin, "a", "admin")             # a platform admin's key filed under team a stays out of reach
    assert not can_modify_key(tadmin, "b", "member")
    assert can_manage_team(admin, "b") and not can_manage_team(tadmin, "b")


def test_acting_team_rules():
    member, admin = make("a"), make("platform", "admin")
    off = Principal(team="ignored", role="admin", scopes=frozenset(SCOPES), auth="off")
    assert acting_team(member, None) == "a" and acting_team(member, "a") == "a"
    with pytest.raises(GatewayError) as ei:
        acting_team(member, "b")
    assert ei.value.status_code == 403 and ei.value.code == "team_mismatch"
    with pytest.raises(GatewayError):
        acting_team(member, "b", allow_cross_team=True)         # only `any_team` may act for another team
    assert acting_team(admin, "b", allow_cross_team=True) == "b"
    with pytest.raises(GatewayError):
        acting_team(admin, "b")                                 # ... and never on the data plane (chat, explain)
    assert acting_team(off, "whoever") == "whoever" and acting_team(off, None) == "ignored"
    with pytest.raises(GatewayError):
        acting_team(member, "bad team!", allow_cross_team=True)


def test_team_ids_are_validated():
    assert validate_team_id(None) == "default" and validate_team_id("Team_1-x") == "Team_1-x"
    for bad in ("", "a b", "a/b", "x" * 65, "a*", "a:b"):
        with pytest.raises(GatewayError):
            validate_team_id(bad)


# ------------------------------------------------------------------------------------------------ throttle
class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_an_address_is_locked_after_too_many_failures_and_released_after_the_lockout():
    clock = Clock()
    th = AuthThrottle(3, window_s=60, lockout_s=120, clock=clock)
    assert th.locked_for("1.1.1.1") is None
    assert [th.record_failure("1.1.1.1") for _ in range(3)] == [False, False, True]
    assert 119 <= th.locked_for("1.1.1.1") <= 120
    assert th.locked_for("2.2.2.2") is None                     # other addresses are unaffected
    clock.t += 121
    assert th.locked_for("1.1.1.1") is None


def test_failures_outside_the_window_do_not_add_up():
    clock = Clock()
    th = AuthThrottle(3, window_s=60, lockout_s=120, clock=clock)
    th.record_failure("x")
    th.record_failure("x")
    clock.t += 61
    assert th.record_failure("x") is False and th.locked_for("x") is None


def test_the_throttle_remembers_a_bounded_number_of_addresses(monkeypatch):
    import app.security.throttle as t
    monkeypatch.setattr(t, "MAX_TRACKED", 50)
    th = AuthThrottle(5, 60, 60, clock=Clock())
    for i in range(500):
        th.record_failure(f"10.0.{i // 256}.{i % 256}")
    assert len(th._fails) <= 50
