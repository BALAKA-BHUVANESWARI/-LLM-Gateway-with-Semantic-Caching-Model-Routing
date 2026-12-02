"""Secret handling: reading from env / file, strength checks, and scrubbing from logs and error messages."""
import io
import json
import logging

import pytest

from app.config import _JsonFormatter
from app.errors import ProviderError, error_from_http
from app.security import redact
from app.security.credentials import SecretError, check_admin_key, generate_secret, read_secret

FAKE_GROQ = "gsk_" + "Ab3dEf6hIj9kLm2nOp5qRs8tUv1wXy4z"
FAKE_OPENAI = "sk-proj-" + "Qw3rTy6uIo9pAs2dFg5hJk8lZx1cVb4n"
FAKE_ANTHROPIC = "sk-ant-api03-" + "Zx1cVb4nMq7wEr0tYu3iOp6aSd9fGh2j"
FAKE_GOOGLE = "AIza" + "SyD3f6h9jK2mN5pQ8sU1wY4zB7cE0gIl3nO"


@pytest.fixture(autouse=True)
def _clean_registry():
    redact.forget_all()
    yield
    redact.forget_all()


# ------------------------------------------------------------------------------------------------ redaction
@pytest.mark.parametrize("secret", [FAKE_GROQ, FAKE_OPENAI, FAKE_ANTHROPIC, FAKE_GOOGLE])
def test_provider_key_shapes_are_scrubbed_without_being_registered(secret):
    out = redact.redact(f"upstream said: Incorrect API key provided: {secret} (check your account)")
    assert secret not in out and redact.REDACTED in out


def test_bearer_tokens_gateway_keys_and_key_value_pairs_are_scrubbed():
    gateway_key = "llmgw_0123456789_" + "A" * 43
    assert gateway_key not in redact.redact(f"key {gateway_key} failed")
    assert "abcdefghij0123456789klmnopqrstuv" not in redact.redact("Authorization: Bearer abcdefghij0123456789klmnopqrstuv")
    assert "hunter2hunter2" not in redact.redact("GET /v1/x?api_key=hunter2hunter2&other=1")
    assert "hunter2hunter2" not in redact.redact('{"password": "hunter2hunter2"}')
    assert "other=1" in redact.redact("GET /v1/x?api_key=hunter2hunter2&other=1")           # only the value goes


@pytest.mark.parametrize("text", [
    "max_tokens: 900", '"input_tokens": 12', "the task-force met", "basic understanding of the Bearer scheme",
    "Missing API key: send  Authorization: Bearer <key>", "model mock-cheap answered in 12 ms", "token budget exceeded",
])
def test_ordinary_text_is_left_alone(text):
    assert redact.redact(text) == text


def test_registered_values_are_scrubbed_wherever_they_appear_even_if_oddly_shaped():
    odd = "correct-horse-battery-staple-1234"
    redact.register(odd)
    assert odd not in redact.redact(f"value={odd}!") and odd not in redact.redact(f"[{odd}]")
    redact.register("short")                                   # too short to register: it would scrub ordinary words
    assert redact.redact("a short sentence") == "a short sentence"


def test_redact_obj_walks_nested_data_and_blanks_sensitive_keys():
    out = redact.redact_obj({"a": [f"x {FAKE_GROQ}", {"b": f"y {FAKE_OPENAI}"}], "Authorization": "Bearer whatever-this-is", "n": 3,
                             "api_key": "short"})
    text = json.dumps(out)
    assert FAKE_GROQ not in text and FAKE_OPENAI not in text and "whatever-this-is" not in text and '"short"' not in text
    assert out["n"] == 3


def test_every_log_line_is_scrubbed_by_the_formatter():
    handler = logging.StreamHandler(io.StringIO())
    handler.setFormatter(_JsonFormatter())
    logger = logging.getLogger("gateway.test_scrub")
    logger.handlers, logger.propagate = [handler], False
    logger.warning("provider failed: %s", FAKE_GROQ, extra={"fields": {"detail": f"echoed {FAKE_OPENAI}", "authorization": "Bearer abc"}})
    line = handler.stream.getvalue()
    assert FAKE_GROQ not in line and FAKE_OPENAI not in line and "Bearer abc" not in line
    assert json.loads(line)["event"].startswith("provider failed")           # still valid JSON


def test_provider_error_messages_are_scrubbed_at_construction():
    exc = ProviderError("groq", f"Invalid API Key: {FAKE_GROQ}", kind="auth")
    assert FAKE_GROQ not in exc.message and FAKE_GROQ not in str(exc)
    via_http = error_from_http("openai", 401, {}, json.dumps({"error": {"message": f"Incorrect API key provided: {FAKE_OPENAI}."}}))
    assert FAKE_OPENAI not in via_http.message and FAKE_OPENAI not in str(via_http)


# ------------------------------------------------------------------------------------------------ read_secret
def test_env_value_is_returned_stripped_and_registered_for_scrubbing():
    value = "plain-env-secret-value-0123456789"
    assert read_secret({"MY_KEY": f"  {value}\n"}, "MY_KEY") == value
    assert value not in redact.redact(f"leaked {value}")


def test_a_file_wins_over_the_environment_and_a_trailing_newline_is_dropped(tmp_path):
    f = tmp_path / "secret.txt"
    f.write_text("from-the-file-0123456789abcdef\r\n")
    assert read_secret({"MY_KEY": "from-env", "MY_KEY_FILE": str(f)}, "MY_KEY") == "from-the-file-0123456789abcdef"


def test_missing_or_empty_secrets_are_none(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("\n")
    assert read_secret({}, "MY_KEY") is None
    assert read_secret({"MY_KEY": "  "}, "MY_KEY") is None
    assert read_secret({"MY_KEY_FILE": str(empty)}, "MY_KEY") is None


def test_an_unreadable_file_is_a_loud_error_that_does_not_echo_contents(tmp_path):
    with pytest.raises(SecretError) as ei:
        read_secret({"MY_KEY_FILE": str(tmp_path / "nope.txt")}, "MY_KEY")
    assert "MY_KEY_FILE" in str(ei.value) and "cannot be read" in str(ei.value)


# ------------------------------------------------------------------------------------------------ strength
@pytest.mark.parametrize("bad, why", [
    (None, "required"), ("", "required"), ("changeme", "placeholder"), ("ADMIN", "placeholder"), ("a" * 40, "repetitive"),
    ("short-but-random-Xq9", "at least 32"),
])
def test_weak_admin_keys_are_refused(bad, why):
    with pytest.raises(SecretError, match=why):
        check_admin_key(bad)


def test_a_random_admin_key_passes_and_generated_keys_are_strong():
    key = generate_secret(32)
    assert check_admin_key(key) == key and len(key) >= 43 and generate_secret() != key


# ------------------------------------------------------------------------------------------------ provider keys
def test_provider_keys_can_come_from_docker_secret_files_and_are_then_scrubbed_from_logs(tmp_path):
    from app.config import load_settings
    from app.providers import build_providers

    f = tmp_path / "groq_api_key"
    f.write_text(FAKE_GROQ + "\n")
    env = {"PRICING_FILE": "config/pricing.yaml", "GROQ_API_KEY_FILE": str(f)}
    providers = build_providers(load_settings(env), env)
    assert "groq" in providers and "openai" not in providers                                   # only the provider whose secret exists
    assert providers["groq"]._api_key == FAKE_GROQ                                             # the key reached the provider ...
    assert FAKE_GROQ not in redact.redact(f"upstream echoed {FAKE_GROQ} back")                 # ... and was registered for scrubbing when read
    assert FAKE_GROQ not in repr(providers["groq"]) and FAKE_GROQ not in str(providers["groq"])


def test_a_broken_provider_secret_file_stops_the_gateway_instead_of_running_without_a_provider(tmp_path):
    from app.config import load_settings
    from app.providers import build_providers

    env = {"PRICING_FILE": "config/pricing.yaml", "GEMINI_API_KEY_FILE": str(tmp_path / "missing")}
    with pytest.raises(SecretError, match="GEMINI_API_KEY_FILE"):
        build_providers(load_settings(env), env)
