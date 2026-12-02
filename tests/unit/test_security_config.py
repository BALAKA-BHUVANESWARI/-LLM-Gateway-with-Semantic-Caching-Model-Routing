"""Security configuration, and the checks that stop the gateway from starting in an unsafe 'required' setup."""
import logging
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from app.config import load_settings
from app.security.config import SecurityConfig, load_security
from app.security.credentials import SecretError
from app.security.keys import MemoryKeyStore
from app.security.runtime import build_security
from tests.conftest import ADMIN_KEY


def load(text="", env=None, tmp_path=None):
    p = tmp_path / "s.yaml"
    p.write_text(text)
    return load_security(p, env or {})


def test_defaults_are_safe_to_run_locally_and_have_no_side_effects(tmp_path):
    cfg = load_security(tmp_path / "does-not-exist.yaml", {})
    assert cfg.auth.mode == "off" and cfg.audit.path == "" and cfg.audit.redis_stream is False       # no files, no Redis, by default
    assert cfg.request.max_body_bytes == 1_048_576 and cfg.access_for("any").allow_streaming is True


def test_the_shipped_file_parses_and_matches_the_documented_defaults():
    cfg = load_security(Path("config/security.yaml"), {})
    assert cfg.auth.mode == "off" and cfg.audit.path == "" and cfg.request.max_tokens == 8192
    assert cfg == SecurityConfig()                                                                   # the YAML only documents the defaults


def test_an_unquoted_off_in_yaml_means_off_not_false(tmp_path):
    assert yaml.safe_load("mode: off") == {"mode": False}                                            # the YAML 1.1 trap
    assert load("auth:\n  mode: off\n", tmp_path=tmp_path).auth.mode == "off"
    assert load("auth:\n  mode: required\n", tmp_path=tmp_path).auth.mode == "required"
    with pytest.raises(ValidationError):
        load("auth:\n  mode: on\n", tmp_path=tmp_path)                                               # `on` is YAML for True


def test_the_same_trap_in_the_audit_section_is_handled_too(tmp_path):
    assert load("audit:\n  requests: off\n", tmp_path=tmp_path).audit.requests == "off"
    assert load("audit:\n  requests: denied\n", tmp_path=tmp_path).audit.requests == "denied"
    assert load("audit:\n  requests: all\n", tmp_path=tmp_path).audit.requests == "all"
    with pytest.raises(ValidationError, match="all"):
        load("audit:\n  requests: on\n", tmp_path=tmp_path)                                           # ambiguous: name the mode


def test_typos_and_nonsense_fail_at_startup_instead_of_being_ignored(tmp_path):
    for bad in ("auth:\n  mod: required\n", "request:\n  max_body: 5\n", "audit:\n  requests: some\n", "extra: 1\n",
                "request:\n  max_messages: 0\n", "auth:\n  trusted_proxies: [not-a-cidr]\n", "teams:\n  a:\n    allow_tool: false\n"):
        with pytest.raises((ValidationError, ValueError)):
            load(bad, tmp_path=tmp_path)


def test_environment_overrides(tmp_path):
    cfg = load("", {"AUTH_MODE": "REQUIRED", "AUDIT_LOG_PATH": "/data/a.jsonl", "AUDIT_REDIS_STREAM": "true", "AUDIT_ENABLED": "no",
                   "TRUSTED_PROXIES": "10.0.0.0/8, 192.168.0.0/16"}, tmp_path)
    assert cfg.auth.mode == "required" and cfg.audit.path == "/data/a.jsonl" and cfg.audit.redis_stream is True
    assert cfg.audit.enabled is False and cfg.auth.trusted_proxies == ["10.0.0.0/8", "192.168.0.0/16"]
    assert len(cfg.trusted_networks()) == 2
    with pytest.raises(ValueError):
        load("", {"AUTH_MODE": "maybe"}, tmp_path)
    with pytest.raises(ValueError):
        load("", {"TRUSTED_PROXIES": "nonsense"}, tmp_path)


def test_team_access_inherits_from_default_and_is_capped_by_the_global_ceiling(tmp_path):
    cfg = load("request:\n  max_tokens: 4000\ndefault:\n  allow_tools: false\n  max_tokens: 2000\n"
               "teams:\n  bot:\n    allow_tools: true\n    max_tokens: 100\n  greedy:\n    max_tokens: 99999\n", tmp_path=tmp_path)
    plain, bot, greedy = cfg.access_for("plain"), cfg.access_for("bot"), cfg.access_for("greedy")
    assert (plain.allow_tools, plain.allow_streaming, plain.max_tokens) == (False, True, 2000)      # inherits default
    assert (bot.allow_tools, bot.max_tokens) == (True, 100)                                          # its own values win
    assert greedy.max_tokens == 4000                                                                  # a team cannot exceed the ceiling


# ------------------------------------------------------------------------------------------------ build_security / startup
def settings_for(tmp_path, **env):
    return load_settings({"PRICING_FILE": "config/pricing.yaml", "SECURITY_CONFIG": str(tmp_path / "none.yaml"), **env})


def test_required_mode_refuses_to_start_without_a_strong_admin_key(tmp_path):
    env = {"AUTH_MODE": "required"}
    for bad in (None, "", "changeme", "x" * 10, "a" * 40):
        with pytest.raises(SecretError):
            build_security(settings_for(tmp_path, **env), {**env, **({"GATEWAY_ADMIN_KEY": bad} if bad is not None else {})}, store=MemoryKeyStore())


def test_required_mode_starts_with_a_strong_key_and_a_file_works_too(tmp_path):
    env = {"AUTH_MODE": "required", "GATEWAY_ADMIN_KEY": ADMIN_KEY}
    sec = build_security(settings_for(tmp_path, **env), env, store=MemoryKeyStore())
    assert sec.auth.required
    f = tmp_path / "admin.key"
    f.write_text(ADMIN_KEY + "\n")
    env2 = {"AUTH_MODE": "required", "GATEWAY_ADMIN_KEY_FILE": str(f)}
    assert build_security(settings_for(tmp_path, **env2), env2, store=MemoryKeyStore()).auth.required


def test_off_mode_ignores_and_warns_about_an_admin_key(tmp_path, caplog):
    logger = logging.getLogger("gateway.security")
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)
    try:
        env = {"GATEWAY_ADMIN_KEY": ADMIN_KEY}
        sec = build_security(settings_for(tmp_path, **env), env)
    finally:
        logger.removeHandler(handler)
    assert not sec.auth.required
    events = {r.getMessage() for r in records}
    assert "auth_disabled" in events and "admin_key_ignored" in events                                # loud about running open


def test_the_startup_warnings_name_what_is_missing_without_printing_secrets(tmp_path):
    logger = logging.getLogger("gateway.security")
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)
    try:
        env = {"AUTH_MODE": "required", "GATEWAY_ADMIN_KEY": ADMIN_KEY}
        build_security(settings_for(tmp_path, **env), env, store=MemoryKeyStore())
    finally:
        logger.removeHandler(handler)
    events = {r.getMessage() for r in records}
    assert {"no_key_pepper", "metrics_public", "audit_not_durable"} <= events
    assert ADMIN_KEY not in " ".join(str(r.__dict__) for r in records)


def test_metrics_token_is_checked_in_constant_time_form(tmp_path):
    env = {"METRICS_TOKEN": "metrics-token-0123456789abcdef"}
    sec = build_security(settings_for(tmp_path, **env), env)
    assert sec.metrics_allowed("Bearer metrics-token-0123456789abcdef")
    assert not sec.metrics_allowed(None) and not sec.metrics_allowed("Bearer wrong") and not sec.metrics_allowed("Basic metrics-token-0123456789abcdef")
    assert build_security(settings_for(tmp_path), {}).metrics_allowed(None)                           # no token configured: public
