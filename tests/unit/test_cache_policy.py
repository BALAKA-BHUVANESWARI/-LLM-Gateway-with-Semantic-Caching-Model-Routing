import pytest

from app.cache.policy import (
    check_eligibility, exact_hash, guard_signature, normalize_text, semantic_scope,
)
from app.config import CacheSettings
from app.schemas.chat import ChatCompletionRequest

CFG = CacheSettings()


def req(content="What is a list?", temperature=0.0, **kw):
    messages = kw.pop("messages", [{"role": "user", "content": content}])
    return ChatCompletionRequest(messages=messages, temperature=temperature, **kw)


def test_normalization_only_trims_and_nfc():
    assert normalize_text("  hi \n") == "hi"
    assert normalize_text("é") == "é"
    assert normalize_text("a  b") == "a  b"  # inner whitespace is meaningful (code!)


def test_exact_hash_is_deterministic_and_whitespace_trim_safe():
    a = exact_hash(req("hello"), "t1", "m", "v1")
    assert a == exact_hash(req("  hello  "), "t1", "m", "v1")


@pytest.mark.parametrize("changed", [
    dict(team="t2"), dict(model="m2"), dict(version="v2"),
])
def test_exact_hash_changes_with_scope(changed):
    base = dict(team="t1", model="m", version="v1")
    assert exact_hash(req(), **base) != exact_hash(req(), **{**base, **changed})


def test_exact_hash_changes_with_request_content():
    h = lambda r: exact_hash(r, "t", "m", "v1")  # noqa: E731
    base = h(req())
    assert base != h(req("What is a tuple?"))
    assert base != h(req(temperature=0.2))
    assert base != h(req(max_tokens=10))
    assert base != h(req(top_p=0.5))
    sys_msg = [{"role": "system", "content": "Be terse"}, {"role": "user", "content": "What is a list?"}]
    assert base != h(req(messages=sys_msg))


def test_semantic_scope_isolates_team_model_system_and_params():
    s = lambda r, team="t", model="m": semantic_scope(r, team, model, "v1")  # noqa: E731
    base = s(req())
    assert base == s(req("A totally different question"))  # question text is NOT part of the scope
    assert base != s(req(), team="other")
    assert base != s(req(), model="other")
    assert base != s(req(temperature=0.1))
    pirate = [{"role": "system", "content": "Talk like a pirate"}, {"role": "user", "content": "x"}]
    assert base != s(req(messages=pirate))


@pytest.mark.parametrize("kwargs,reason", [
    (dict(temperature=None), "temperature_not_low"),
    (dict(temperature=0.9), "temperature_not_low"),
    (dict(content="Email me at bob@example.com"), "sensitive"),
    (dict(content="My password is hunter2, is it strong?"), "sensitive"),
    (dict(content="Call 415-555-0199 about my order"), "sensitive"),
    (dict(content="here is my key sk-abcdefghijklmnop"), "sensitive"),
    (dict(content="What is the weather in Paris?"), "time_sensitive"),
    (dict(content="Who is the latest president?"), "time_sensitive"),
    (dict(content="what happened yesterday"), "time_sensitive"),
])
def test_ineligible_requests(kwargs, reason):
    e = check_eligibility(req(**kwargs), CFG)
    assert (e.exact, e.semantic, e.reason) == (False, False, reason)


def test_eligible_single_turn_allows_semantic():
    e = check_eligibility(req(), CFG)
    assert (e.exact, e.semantic) == (True, True)


def test_multi_turn_is_exact_only():
    msgs = [{"role": "user", "content": "Name a fruit"}, {"role": "assistant", "content": "Apple"},
            {"role": "user", "content": "And another?"}]
    e = check_eligibility(req(messages=msgs), CFG)
    assert (e.exact, e.semantic, e.reason) == (True, False, "multi_turn_exact_only")


def test_semantic_can_be_disabled():
    e = check_eligibility(req(), CacheSettings(semantic_enabled=False))
    assert (e.exact, e.semantic) == (True, False)


def test_guard_distinguishes_numbers_negation_and_code():
    g = guard_signature
    assert g("Give me 5 examples") != g("Give me 50 examples")
    assert g("Is it safe?") != g("Is it not safe?")
    assert g("fix ```a=1```") != g("fix ```a=2```")
    assert g("Explain lists") == g("Explain   lists please".replace(" please", ""))


def test_a_hyphenated_non_counts_as_negation():
    """Found by the cache audit: 'non-leap year' was served the 'leap year' answer (cosine 0.94), because 'non-' is not a separate word."""
    g = guard_signature
    assert g("How many days are in a non-leap year?") != g("How many days are in a leap year?")
    assert g("Which Non-fiction books should I read?") != g("Which fiction books should I read?")
    assert g("What is a non" + chr(0x2011) + "profit?") != g("What is a profit?")         # U+2011, a non-breaking hyphen, as pasted from formatted text
    assert g("What is a non" + chr(0x2010) + "profit?") != g("What is a profit?")         # U+2010, the Unicode hyphen
    assert g("Is a non-leap year shorter?") == g("Is a non-leap year longer?")            # both negated: the guard does not block this pair
    for text in ("What is a nonce in a block?", "Why is nonsense funny?", "Which none-of-the-above answer is best?", "What is non?"):
        assert g(text) == g("Plain question"), text                                       # 'non' inside a word, or alone, is not a prefix
