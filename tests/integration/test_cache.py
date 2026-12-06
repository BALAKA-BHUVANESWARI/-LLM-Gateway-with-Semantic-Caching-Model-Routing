"""Cache tests against a REAL Redis Stack (docker compose up -d redis)."""
import time

import pytest
import redis.asyncio as aioredis
from fastapi.testclient import TestClient

from app.cache.store import CacheService
from app.config import load_settings
from app.main import create_app
from tests.conftest import BODY
from tests.fakes import FakeEmbedder

URL = "/v1/chat/completions"
FRANCE = "What is the capital of France?"
FRANCE_PARAPHRASE = "Tell me the capital of France"      # fake-embedder cosine ~0.67
GERMANY = "What is the capital of Germany?"              # fake-embedder cosine ~0.83 (a WRONG match)


def ask(client, content=FRANCE, team="team-a", headers=None, **overrides):
    body = {**BODY, "messages": [{"role": "user", "content": content}], **overrides}
    return client.post(URL, json=body, headers={"X-Team-Id": team, **(headers or {})})


def provider_calls(client):
    return client.app.state.gateway.providers["mock"].calls


def test_exact_hit_after_miss(make_cached_client):
    c = make_cached_client()
    first, second = ask(c), ask(c)
    assert first.headers["x-cache"] == "MISS" and second.headers["x-cache"] == "HIT-EXACT"
    assert first.json()["choices"] == second.json()["choices"]
    assert float(first.headers["x-estimated-cost-usd"]) > 0
    assert float(second.headers["x-estimated-cost-usd"]) == 0
    assert provider_calls(c) == 1


def test_exact_hit_ignores_edge_whitespace_only(make_cached_client):
    c = make_cached_client()
    ask(c)
    assert ask(c, "  " + FRANCE + " \n").headers["x-cache"] == "HIT-EXACT"


def test_semantic_hit_reports_similarity(make_cached_client):
    c = make_cached_client(SEMANTIC_THRESHOLD="0.6")
    ask(c)
    r = ask(c, FRANCE_PARAPHRASE)
    assert r.headers["x-cache"] == "HIT-SEMANTIC"
    assert 0.6 <= float(r.headers["x-cache-similarity"]) < 1.0
    assert provider_calls(c) == 1
    assert "gateway_cache_requests_total{result=\"hit_semantic\"}" in c.get("/metrics").text


def test_similar_but_different_question_is_not_served_below_threshold(make_cached_client):
    c = make_cached_client(SEMANTIC_THRESHOLD="0.9")
    ask(c)
    r = ask(c, GERMANY)
    assert r.headers["x-cache"] == "MISS"
    assert "Germany" in r.json()["choices"][0]["message"]["content"]  # fresh answer, not Paris


def test_guard_blocks_high_similarity_with_different_numbers(make_cached_client):
    c = make_cached_client(SEMANTIC_THRESHOLD="0.6")
    ask(c, "Give me 5 examples of Python lists")
    assert ask(c, "Give me 50 examples of Python lists").headers["x-cache"] == "MISS"
    assert ask(c, "Is a Python list safe to use").headers["x-cache"] == "MISS"
    assert ask(c, "Is a Python list not safe to use").headers["x-cache"] == "MISS"  # negation differs


def test_guard_blocks_a_hyphenated_non_prefix_in_both_directions(make_cached_client):
    """Found by the quality audit with the real model: 'non-leap year' was answered from the 'leap year' entry (cosine 0.94)."""
    c = make_cached_client(SEMANTIC_THRESHOLD="0.6")
    ask(c, "How many days are in a leap year?")
    assert ask(c, "How many days are in a non-leap year?").headers["x-cache"] == "MISS"        # stored without 'non-', asked with it
    assert ask(c, "How many days are in a non-leap year?").headers["x-cache"] == "HIT-EXACT"   # and now it has its own entry
    ask(c, "What is a non-profit board?", team="team-b")
    assert ask(c, "What is a profit board?", team="team-b").headers["x-cache"] == "MISS"       # stored with 'non-', asked without it


def test_team_isolation_for_exact_and_semantic(make_cached_client):
    c = make_cached_client(SEMANTIC_THRESHOLD="0.6")
    ask(c, team="team-a")
    assert ask(c, team="team-b").headers["x-cache"] == "MISS"
    assert ask(c, FRANCE_PARAPHRASE, team="team-c").headers["x-cache"] == "MISS"
    assert ask(c, team="team-a").headers["x-cache"] == "HIT-EXACT"


def test_system_prompt_and_params_are_part_of_the_key(make_cached_client):
    c = make_cached_client(SEMANTIC_THRESHOLD="0.6")
    ask(c)
    pirate = {"messages": [{"role": "system", "content": "Answer like a pirate"},
                           {"role": "user", "content": FRANCE}]}
    assert c.post(URL, json={**BODY, **pirate}, headers={"X-Team-Id": "team-a"}).headers["x-cache"] == "MISS"
    assert ask(c, temperature=0.2).headers["x-cache"] == "MISS"
    assert ask(c, FRANCE_PARAPHRASE, temperature=0.3).headers["x-cache"] == "MISS"  # no entry at 0.3
    assert ask(c, max_tokens=500).headers["x-cache"] == "MISS"


def test_model_is_part_of_the_key(make_cached_client):
    c = make_cached_client()
    ask(c, model="mock-cheap")
    assert ask(c, model="mock-strong").headers["x-cache"] == "MISS"


def test_bypass_skips_lookup_and_store(make_cached_client):
    c = make_cached_client()
    ask(c)
    r = ask(c, headers={"X-Cache-Bypass": "true"})
    assert r.headers["x-cache"] == "MISS" and provider_calls(c) == 2
    assert ask(c, headers={"X-Cache-Bypass": "maybe"}).status_code == 400
    fresh = make_cached_client()
    ask(fresh, headers={"X-Cache-Bypass": "true"})
    assert ask(fresh).headers["x-cache"] == "MISS"  # bypassed response was not stored


@pytest.mark.parametrize("content", [
    "What is the weather in Paris?",
    "Who is the latest UK prime minister?",
    "My password is hunter2 - is that strong?",
    "Email bob@example.com about this",
])
def test_sensitive_and_time_sensitive_never_cached(make_cached_client, content):
    c = make_cached_client()
    assert ask(c, content).headers["x-cache"] == "MISS"
    assert ask(c, content).headers["x-cache"] == "MISS"
    assert provider_calls(c) == 2


def test_requests_without_low_temperature_are_not_cached(make_cached_client):
    c = make_cached_client()
    body = {"model": "mock-cheap", "messages": BODY["messages"]}  # no temperature
    assert c.post(URL, json=body).headers["x-cache"] == "MISS"
    assert c.post(URL, json=body).headers["x-cache"] == "MISS"
    assert ask(c, temperature=1.0).headers["x-cache"] == "MISS"
    assert ask(c, temperature=1.0).headers["x-cache"] == "MISS"


def test_multi_turn_context_exact_only(make_cached_client):
    c = make_cached_client(SEMANTIC_THRESHOLD="0.5")
    turns = lambda last: {**BODY, "messages": [  # noqa: E731
        {"role": "user", "content": "Name a European country"},
        {"role": "assistant", "content": "France"},
        {"role": "user", "content": last}]}
    assert c.post(URL, json=turns("What is its capital city?")).headers["x-cache"] == "MISS"
    assert c.post(URL, json=turns("What is its capital city?")).headers["x-cache"] == "HIT-EXACT"
    assert c.post(URL, json=turns("What is the capital city of it?")).headers["x-cache"] == "MISS"


def test_truncated_responses_are_not_cached(make_cached_client):
    c = make_cached_client()
    assert ask(c, max_tokens=1).json()["choices"][0]["finish_reason"] == "length"
    assert ask(c, max_tokens=1).headers["x-cache"] == "MISS"


def test_ttl_expiry(make_cached_client):
    c = make_cached_client(CACHE_TTL_S="1", SEMANTIC_THRESHOLD="0.6")
    ask(c)
    assert ask(c).headers["x-cache"] == "HIT-EXACT"
    time.sleep(1.3)
    assert ask(c).headers["x-cache"] == "MISS"
    assert ask(c, FRANCE_PARAPHRASE).headers["x-cache"] in ("HIT-SEMANTIC", "MISS")  # re-stored by the miss above
    time.sleep(1.3)
    assert ask(c, FRANCE_PARAPHRASE).headers["x-cache"] == "MISS"  # nothing live after expiry


def test_invalidation_by_team_and_all(make_cached_client):
    c = make_cached_client()
    ask(c, team="team-a")
    ask(c, team="team-b")
    r = c.delete("/v1/cache", headers={"X-Team-Id": "team-a"})
    assert r.status_code == 200 and r.json()["deleted"] >= 2  # exact key + semantic entry
    assert ask(c, team="team-a").headers["x-cache"] == "MISS"
    assert ask(c, team="team-b").headers["x-cache"] == "HIT-EXACT"
    assert c.delete("/v1/cache").status_code == 400  # must name a team or ask for all
    assert c.delete("/v1/cache?all=true").json()["deleted"] >= 1
    assert ask(c, team="team-b").headers["x-cache"] == "MISS"


def test_cache_version_bump_invalidates(make_cached_client):
    c = make_cached_client()
    ask(c)
    c.app.state.gateway.settings.cache.version = "v2"
    assert ask(c).headers["x-cache"] == "MISS"


def test_cache_health_endpoint(make_cached_client):
    assert make_cached_client().get("/health/cache").json()["redis"] is True


def test_redis_down_fails_open():
    env = {"PRICING_FILE": "config/pricing.yaml"}
    settings = load_settings(env)
    cache = CacheService(aioredis.from_url("redis://localhost:1"), FakeEmbedder(), settings.cache)
    with TestClient(create_app(settings=settings, cache=cache, env=env)) as c:
        r = ask(c)
        assert r.status_code == 200 and r.headers["x-cache"] == "MISS"  # request still served
        assert "gateway_cache_errors_total" in c.get("/metrics").text


def _real_embedder():
    from app.cache.embeddings import SentenceTransformerEmbedder
    e = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    try:
        e.load()
    except Exception:
        pytest.skip("all-MiniLM-L6-v2 not available locally")
    return e


def test_real_model_paraphrase_hit_and_wrong_match_rejected(make_cached_client):
    c = make_cached_client(embedder=_real_embedder(), SEMANTIC_THRESHOLD="0.85")
    ask(c, "What is a Python list?")
    hit = ask(c, "Explain Python lists")
    assert hit.headers["x-cache"] == "HIT-SEMANTIC" and float(hit.headers["x-cache-similarity"]) >= 0.85
    # measured cosine for list vs tuple with MiniLM is ~0.64: must not be served the list answer
    assert ask(c, "What is a Python tuple?").headers["x-cache"] == "MISS"
    assert ask(c, "What is the capital of France?").headers["x-cache"] == "MISS"
