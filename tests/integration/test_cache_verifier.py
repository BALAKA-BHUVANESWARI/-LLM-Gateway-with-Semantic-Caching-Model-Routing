"""Verification of semantic cache hits against a REAL Redis Stack (docker compose up -d redis), with the fake embedder and a fake verifier.
The safety rule under test: a semantic hit is served only on a clear yes. Anything else (a no, an error, a timeout, a nonsense score,
a cached entry without its question text) is a miss, and a miss never becomes an error for the client."""
import pytest
import redis as sync_redis
from prometheus_client import REGISTRY

from app.cache.verifier import MAX_CHARS, VerifierError, VerifierTimeout
from tests.conftest import BODY, REDIS_URL
from tests.fakes import FakeVerifier

URL = "/v1/chat/completions"
FRANCE = "What is the capital of France?"
PARAPHRASE = "Tell me the capital of France"      # fake-embedder cosine ~0.67 with FRANCE: a candidate at SEMANTIC_THRESHOLD=0.6


def ask(client, content=FRANCE, team="team-a"):
    body = {**BODY, "messages": [{"role": "user", "content": content}]}
    return client.post(URL, json=body, headers={"X-Team-Id": team})


def provider_calls(client):
    return client.app.state.gateway.providers["mock"].calls


def checks(result: str) -> float:
    return REGISTRY.get_sample_value("gateway_cache_verifier_checks_total", {"result": result}) or 0.0


def stored_questions(client) -> list:
    """The `question` field of every semantic entry of this test's cache (None where the field is missing)."""
    r = sync_redis.from_url(REDIS_URL)
    return [r.hget(key, "question") for key in r.scan_iter(f"{client.app.state.gateway.cache.cfg.prefix}:sem:*")]


# ------------------------------------------------------------------------------------------------ yes and no
def test_a_verified_hit_is_served_with_the_score_in_a_header(make_cached_client):
    v = FakeVerifier(0.93)
    c = make_cached_client(verifier=v, SEMANTIC_THRESHOLD="0.6")
    ask(c)
    r = ask(c, PARAPHRASE)
    assert r.headers["x-cache"] == "HIT-SEMANTIC" and r.headers["x-cache-verifier-score"] == "0.9300"
    assert float(r.headers["x-cache-similarity"]) > 0.6 and provider_calls(c) == 1
    assert v.calls == [(PARAPHRASE, FRANCE)]                       # the new question first, the cached one second


def test_without_the_verifier_nothing_changes_for_semantic_hits(make_cached_client):
    c = make_cached_client(SEMANTIC_THRESHOLD="0.6")
    ask(c)
    r = ask(c, PARAPHRASE)
    assert r.headers["x-cache"] == "HIT-SEMANTIC" and "x-cache-verifier-score" not in r.headers


def test_a_rejected_candidate_is_a_miss_and_the_new_question_gets_its_own_entry(make_cached_client):
    v = FakeVerifier(0.2)
    c = make_cached_client(verifier=v, SEMANTIC_THRESHOLD="0.6")
    ask(c)
    r = ask(c, PARAPHRASE)
    assert r.headers["x-cache"] == "MISS" and "x-cache-verifier-score" not in r.headers and provider_calls(c) == 2
    assert ask(c, PARAPHRASE).headers["x-cache"] == "HIT-EXACT"     # stored under its own key
    assert len(v.calls) == 1                                        # the exact hit never asks the verifier


@pytest.mark.parametrize("score,expected", [(0.7, "HIT-SEMANTIC"), (0.9, "HIT-SEMANTIC"), (0.6999, "MISS"), (0.0, "MISS")])
def test_the_hit_needs_a_score_of_at_least_the_threshold(make_cached_client, score, expected):
    c = make_cached_client(verifier=FakeVerifier(score), SEMANTIC_THRESHOLD="0.6", CACHE_VERIFIER_THRESHOLD="0.7")
    ask(c)
    assert ask(c, PARAPHRASE).headers["x-cache"] == expected


# ------------------------------------------------------------------------------------------------ everything else is a miss
@pytest.mark.parametrize("fake,label", [
    (dict(fail=VerifierError("down")), "error"),
    (dict(fail=RuntimeError("boom")), "error"),
    (dict(fail=VerifierTimeout("slow")), "timeout"),
    (dict(score=float("nan")), "error"),
    (dict(score=1.5), "error"),
    (dict(score=-0.1), "error"),
    (dict(score="0.9"), "error"),
    (dict(score=None), "error"),
    (dict(score=True), "error"),
], ids=["verifier error", "unexpected exception", "timeout", "nan", "above one", "below zero", "a string", "none", "a bool"])
def test_every_way_the_verifier_can_fail_is_a_miss_and_never_an_error_for_the_client(make_cached_client, fake, label):
    before = checks(label)
    c = make_cached_client(verifier=FakeVerifier(**fake), SEMANTIC_THRESHOLD="0.6")
    ask(c)
    r = ask(c, PARAPHRASE)
    assert r.status_code == 200 and r.headers["x-cache"] == "MISS" and provider_calls(c) == 2
    assert checks(label) == before + 1


def test_an_entry_stored_without_its_question_text_is_never_served_once_the_verifier_is_on(make_cached_client):
    c = make_cached_client(SEMANTIC_THRESHOLD="0.6")               # verifier off: the entry is written without the text
    ask(c)
    v = FakeVerifier(0.99)
    c.app.state.gateway.cache.verifier = v                         # switched on later, as after changing the setting and restarting
    before = checks("unverifiable")
    assert ask(c, PARAPHRASE).headers["x-cache"] == "MISS"
    assert v.calls == [] and checks("unverifiable") == before + 1


def test_the_verifier_is_only_asked_after_similarity_and_the_lexical_guards_already_agree(make_cached_client):
    v = FakeVerifier(0.99)
    c = make_cached_client(verifier=v, SEMANTIC_THRESHOLD="0.6")
    ask(c, "Give me 5 examples of Python lists")
    ask(c, "Give me 50 examples of Python lists")                  # the numbers differ: the guard says no first
    ask(c, "What is the weather like on Mars today")               # unrelated: below the similarity threshold
    ask(c, "Give me 5 examples of Python lists")                   # an exact repeat
    assert v.calls == []


# ------------------------------------------------------------------------------------------------ what is written to Redis
def test_question_text_is_written_to_redis_only_while_the_verifier_is_on(make_cached_client):
    off, on = make_cached_client(), make_cached_client(verifier=FakeVerifier())
    ask(off)
    ask(on)
    assert stored_questions(off) == [None]
    assert stored_questions(on) == [FRANCE.encode()]


def test_a_long_question_is_stored_cut_to_max_chars(make_cached_client):
    c = make_cached_client(verifier=FakeVerifier())
    long_question = "Explain " + "very " * 600 + "briefly"
    ask(c, long_question)
    (stored,) = stored_questions(c)
    assert len(stored) == MAX_CHARS and long_question.startswith(stored.decode())


# ------------------------------------------------------------------------------------------------ health and startup
def test_health_reports_whether_the_verifier_is_loaded_and_the_threshold_in_force(make_cached_client):
    c = make_cached_client(verifier=FakeVerifier(), CACHE_VERIFIER_THRESHOLD="0.8")
    assert c.get("/health/cache").json()["verifier"] == {
        "enabled": True, "loaded": True, "model": "cross-encoder/quora-distilroberta-base", "threshold": 0.8}
    assert "verifier" not in make_cached_client().get("/health/cache").json()


class LazyVerifier(FakeVerifier):
    loaded = False

    def load(self) -> None:
        self.loaded = True


class BrokenVerifier(FakeVerifier):
    loaded = False

    def load(self) -> None:
        raise RuntimeError("no network to fetch the model")

    async def score(self, question, cached_question):
        raise VerifierError("the verifier model is not loaded")


def test_the_startup_hook_loads_the_verifier(make_cached_client):
    v = LazyVerifier()
    c = make_cached_client(verifier=v)
    assert v.loaded and c.get("/health/cache").json()["verifier"]["loaded"] is True


def test_a_verifier_that_cannot_load_leaves_the_gateway_up_with_semantic_hits_declined(make_cached_client):
    c = make_cached_client(verifier=BrokenVerifier(), SEMANTIC_THRESHOLD="0.6")
    assert c.get("/health/cache").json()["verifier"]["loaded"] is False
    assert ask(c).headers["x-cache"] == "MISS"
    assert ask(c, PARAPHRASE).headers["x-cache"] == "MISS"
    assert ask(c).headers["x-cache"] == "HIT-EXACT"                # exact hits never needed the verifier
