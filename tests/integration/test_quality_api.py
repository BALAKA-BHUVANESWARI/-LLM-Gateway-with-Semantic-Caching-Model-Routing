"""Live quality measurement through the HTTP API: judging happens in the background, never changes or fails a request,
the numbers are admin-only, and the verdicts reach the routing engine and the semantic cache audit."""
import time
import uuid

import pytest
import redis as sync_redis
import redis.asyncio as aioredis
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from app.cache.store import CacheService
from app.config import load_settings
from app.errors import ProviderError
from app.main import create_app
from app.providers.base import Completion
from app.providers.mock import MockProvider
from app.quality import judge as J
from app.security.keys import MemoryKeyStore
from tests.conftest import ADMIN_KEY, BODY, REDIS_URL, bearer, mint
from tests.fakes import FakeEmbedder
from tests.integration.test_streaming import assemble, sse_events

URL = "/v1/chat/completions"
STATS = "/v1/quality/stats"
ADEQUATE = '{"correctness":5,"relevance":5,"completeness":5,"instruction_following":5}'
INADEQUATE = '{"correctness":2,"relevance":5,"completeness":4,"instruction_following":5}'
ON = "enabled: true\njudge_model: mock-strong\nsample_rate: 1.0\ncache_audit_rate: 1.0\nmin_interval_s: 0\n"
FRANCE = "What is the capital of France?"
FRANCE_PARAPHRASE = "Tell me the capital of France"      # fake-embedder cosine ~0.67 to FRANCE: a RIGHT semantic match
GERMANY = "What is the capital of Germany?"              # fake-embedder cosine ~0.83 to FRANCE: a WRONG semantic match


class JudgingMock(MockProvider):
    """The mock provider that also grades: a judge prompt (recognised by the judge's system message) gets a verdict.
    `verdict` is a JSON string, a callable(prompt) -> JSON string, or an exception to raise."""

    def __init__(self, settings, verdict=None):
        super().__init__(settings)
        self.verdict, self.judge_prompts = verdict, []

    async def complete(self, request, model):
        if request.messages[0].content != J.SYSTEM:
            return await super().complete(request, model)
        prompt = request.messages[-1].content
        self.judge_prompts.append(prompt)
        if isinstance(self.verdict, Exception):
            raise self.verdict
        out = self.verdict(prompt) if callable(self.verdict) else (self.verdict or ADEQUATE)
        return Completion(out, "stop", 100, 20)


@pytest.fixture
def make_quality_client(tmp_path):
    """An app whose mock provider also acts as the judge. `yaml_text` is the quality config; `redis=True` adds the real semantic
    cache (skipped when Redis is down); `secure=True` requires API keys. The client has `.judge_provider`."""
    clients, prefixes = [], []

    def _make(yaml_text=None, *, judge=None, secure=False, redis=False, **env):
        env = {"PRICING_FILE": "config/pricing.yaml", "CACHE_ENABLED": "false", "LIMITS_ENABLED": "false",
               "RETRY_MAX_ATTEMPTS": "1", **env}
        if yaml_text is not None:
            path = tmp_path / f"quality-{len(clients)}.yaml"
            path.write_text(yaml_text)
            env["QUALITY_CONFIG"] = str(path)
        if secure:
            env.update(AUTH_MODE="required", GATEWAY_ADMIN_KEY=ADMIN_KEY)
        if redis:
            try:
                sync_redis.from_url(REDIS_URL).ping()
            except Exception:
                pytest.skip("Redis Stack not reachable; run `docker compose up -d redis`")
            prefixes.append(f"test-{uuid.uuid4().hex[:8]}")
            env.update(CACHE_ENABLED="true", CACHE_PREFIX=prefixes[-1], REDIS_URL=REDIS_URL)
        settings = load_settings(env)
        cache = CacheService(aioredis.from_url(REDIS_URL), FakeEmbedder(), settings.cache) if redis else None
        provider = JudgingMock(settings.mock, judge)
        app = create_app(settings=settings, providers={"mock": provider}, cache=cache, env=env,
                         key_store=MemoryKeyStore() if secure else None)
        client = TestClient(app).__enter__()          # `with` keeps the app's event loop (and the judge worker) alive
        client.judge_provider = provider
        clients.append(client)
        return client

    yield _make
    for client in clients:
        client.__exit__(None, None, None)
    if prefixes:
        r = sync_redis.from_url(REDIS_URL)
        for prefix in prefixes:
            for key in list(r.scan_iter(f"{prefix}:*")):
                r.delete(key)
            try:
                r.ft(f"{prefix}:idx").dropindex()
            except Exception:
                pass


def sample(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def ask(c, content=FRANCE, team="team-a", headers=None, **body):
    return c.post(URL, json={**BODY, "messages": [{"role": "user", "content": content}], **body},
                  headers={"X-Team-Id": team, **(headers or {})})


def wait_for(c, predicate, headers=None, timeout=8.0):
    """Poll the stats endpoint until the background worker has caught up (it runs concurrently with the test)."""
    deadline, snap = time.time() + timeout, None
    while time.time() < deadline:
        snap = c.get(STATS, headers=headers).json()
        if predicate(snap):
            return snap
        time.sleep(0.05)
    raise AssertionError(f"the quality worker did not get there in {timeout}s; last snapshot: {snap}")


def scored(kind="response", n=1):
    return lambda snap: snap["judgements"][kind].get("scored", 0) >= n


# ------------------------------------------------------------------------------------------------ off, and who may look
def test_quality_is_off_by_default_and_changes_nothing(make_client):
    c = make_client()
    before = sample("gateway_quality_judgements_total", kind="response", outcome="scored")
    assert ask(c).status_code == 200
    body = c.get(STATS).json()
    assert body["enabled"] is False and "Advanced evaluation" in body["note"]
    assert c.app.state.gateway.quality is None and sample("gateway_quality_judgements_total", kind="response", outcome="scored") == before


def test_the_stats_endpoint_is_for_admins_only(make_quality_client):
    c = make_quality_client(ON, secure=True)
    member = mint(c, "team-a")
    assert c.get(STATS).status_code == 401
    assert c.get(STATS, headers=bearer(member)).status_code == 403            # the numbers are gateway-wide: every tenant's traffic
    r = c.get(STATS, headers=bearer(ADMIN_KEY))
    assert r.status_code == 200 and r.json()["enabled"] is True and r.json()["judge_model"] == "mock-strong"


def test_a_bad_quality_configuration_stops_the_gateway_at_startup(make_quality_client):
    with pytest.raises(ValueError, match="not in the pricing file"):
        make_quality_client("enabled: true\njudge_model: nope\nsample_rate: 0.5\n")
    with pytest.raises(ValueError, match="judge_model"):
        make_quality_client("enabled: true\n")


# ------------------------------------------------------------------------------------------------ routed answers
def test_a_routed_answer_is_judged_in_the_background_without_changing_the_response(make_quality_client, make_client):
    plain = ask(make_client(), model="auto")
    c = make_quality_client(ON)
    before = {k: sample(*k[:1], **dict(k[1:])) for k in [
        ("gateway_quality_judgements_total", ("kind", "response"), ("outcome", "scored")),
        ("gateway_quality_adequate_total", ("model", "mock-cheap"), ("complexity", "easy"), ("adequate", "true"))]}
    r = ask(c, model="auto")
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "The capital of France is Paris."
    assert r.json()["choices"] == plain.json()["choices"] and set(r.headers) == set(plain.headers)     # sampling leaves no trace on the call
    snap = wait_for(c, scored())
    row = snap["responses"][0]
    assert (row["model"], row["complexity"], row["judged"], row["adequate"]) == ("mock-cheap", "easy", 1, 1)
    prompt = c.judge_provider.judge_prompts[0]
    assert FRANCE in prompt and "The capital of France is Paris." in prompt              # the judge saw the question and the answer
    assert sample("gateway_quality_judgements_total", kind="response", outcome="scored") - before[
        ("gateway_quality_judgements_total", ("kind", "response"), ("outcome", "scored"))] == 1
    assert sample("gateway_quality_adequate_total", model="mock-cheap", complexity="easy", adequate="true") - before[
        ("gateway_quality_adequate_total", ("model", "mock-cheap"), ("complexity", "easy"), ("adequate", "true"))] == 1
    assert snap["budget"]["used"] == 120 and "France" not in str(snap) and "Paris" not in str(snap)    # numbers only, never text


def test_a_streamed_answer_is_judged_after_it_completes_and_the_stream_itself_is_unchanged(make_quality_client, make_client):
    plain = ask(make_client(), model="auto", stream=True)
    c = make_quality_client(ON)
    r = ask(c, model="auto", stream=True)
    text, _, finish = assemble(sse_events(r))
    assert r.status_code == 200 and (text, finish) == assemble(sse_events(plain))[::2] and "Paris" in text
    snap = wait_for(c, scored())
    assert (snap["responses"][0]["model"], snap["responses"][0]["adequate"]) == ("mock-cheap", 1)
    assert FRANCE in c.judge_provider.judge_prompts[0] and "The capital of France is Paris." in c.judge_provider.judge_prompts[0]   # the whole text


def test_streams_that_fail_or_are_cut_short_are_never_judged(make_quality_client):
    c = make_quality_client(ON, MOCK_STREAM_FAIL_AFTER="2")                   # the provider dies after two chunks
    ask(c, model="auto", stream=True)
    cut = make_quality_client(ON)
    ask(cut, model="auto", stream=True, max_tokens=3)                          # the answer is truncated: finish_reason "length"
    time.sleep(0.3)
    for client in (c, cut):
        snap = client.get(STATS).json()
        assert client.judge_provider.judge_prompts == [] and snap["judgements"]["response"].get("scored", 0) == 0     # half an answer is not graded


def test_a_failing_judge_never_affects_a_request(make_quality_client):
    c = make_quality_client(ON, judge=ProviderError("mock", "judge key rejected", kind="auth", status_code=401))
    for _ in range(3):
        r = ask(c, model="auto")
        assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "The capital of France is Paris."
    snap = wait_for(c, lambda s: s["judgements"]["response"].get("failed", 0) >= 3)
    assert snap["responses"] == [] and snap["running"] is True                             # unscored is reported as unscored, never as a score


def test_a_sensitive_prompt_is_answered_normally_but_never_sent_to_the_judge(make_quality_client):
    c = make_quality_client(ON)
    r = ask(c, "My email is jane.doe@example.com, what is the capital of France?")
    assert r.status_code == 200
    snap = wait_for(c, lambda s: s["judgements"]["response"].get("skipped", 0) >= 1)
    assert c.judge_provider.judge_prompts == [] and "scored" not in snap["judgements"]["response"]


def test_only_listed_teams_are_judged(make_quality_client):
    c = make_quality_client(ON + "teams: [vip]\n")
    ask(c, "Question from an unlisted team?", team="someone-else")
    ask(c, "Question from the listed team?", team="vip")
    wait_for(c, scored())
    time.sleep(0.2)                                                                      # long enough for a wrongly queued job to be judged
    assert len(c.judge_provider.judge_prompts) == 1 and "listed team" in c.judge_provider.judge_prompts[0]
    assert "unlisted" not in " ".join(c.judge_provider.judge_prompts)


def test_judged_answers_move_the_routing_engines_estimate_but_only_for_routed_traffic(make_quality_client):
    c = make_quality_client(ON, judge=INADEQUATE)
    stats = c.app.state.gateway.router.stats
    prior_easy, prior_hard = stats.estimate("mock-cheap", "easy").quality, stats.estimate("mock-cheap", "hard").quality
    for i in range(8):
        assert ask(c, f"What is the capital of France? variant {i}", model="auto").status_code == 200
    wait_for(c, scored(n=8))
    after = stats.estimate("mock-cheap", "easy").quality
    assert after < prior_easy - 0.05                                                      # "not good enough" verdicts lowered the estimate
    assert sample("gateway_routing_model_quality", model="mock-cheap", complexity="easy") == pytest.approx(after)
    assert stats.estimate("mock-cheap", "hard").quality == prior_hard                    # per complexity: the hard bucket never moved

    frozen = {m: stats.estimate(m, "easy").quality for m in ("mock-cheap", "mock-strong")}
    assert ask(c, "A question sent to a named model?", model="mock-cheap").status_code == 200
    snap = wait_for(c, scored(n=9))
    assert any(r["model"] == "mock-cheap" and r["complexity"] == "n/a" for r in snap["responses"])    # measured, but...
    assert {m: stats.estimate(m, "easy").quality for m in frozen} == frozen              # ...not fed to the router: no complexity to file it under


def test_feeding_the_router_can_be_switched_off(make_quality_client):
    c = make_quality_client(ON + "feed_router: false\n", judge=INADEQUATE)
    stats = c.app.state.gateway.router.stats
    prior = stats.estimate("mock-cheap", "easy").quality
    for i in range(3):
        ask(c, f"What is the capital of France? variant {i}", model="auto")
    snap = wait_for(c, scored(n=3))
    assert snap["responses"][0]["judged"] == 3 and stats.estimate("mock-cheap", "easy").quality == prior


# ------------------------------------------------------------------------------------------------ cache audit
def test_a_wrong_semantic_hit_is_caught_by_the_audit_and_a_right_one_is_not(make_quality_client):
    wrong_hit = lambda p: INADEQUATE if ("Germany" in p and "Paris" in p) else ADEQUATE        # noqa: E731  the judge's opinion
    c = make_quality_client(ON, redis=True, judge=wrong_hit, SEMANTIC_THRESHOLD="0.6")
    first = ask(c, FRANCE)
    right, wrong = ask(c, FRANCE_PARAPHRASE), ask(c, GERMANY)
    assert (first.headers["x-cache"], right.headers["x-cache"], wrong.headers["x-cache"]) == ("MISS", "HIT-SEMANTIC", "HIT-SEMANTIC")
    assert "Paris" in wrong.json()["choices"][0]["message"]["content"]                       # the cache really did serve the wrong answer
    snap = wait_for(c, lambda s: s["judgements"]["cache_hit"].get("scored", 0) >= 2)
    audit = snap["cache_audit"]
    assert (audit["audited"], audit["adequate"], audit["precision"]) == (2, 1, 0.5)
    assert [b["band"] for b in audit["by_band"]] == ["<0.92"] and audit["ci95"][0] < 0.5 < audit["ci95"][1]
    new_vs_cached = [p for p in c.judge_provider.judge_prompts if GERMANY in p]
    assert new_vs_cached and "Paris" in new_vs_cached[0]                                      # judged: the NEW question vs the CACHED answer
    assert c.app.state.gateway.providers["mock"].calls == 1                                  # both hits were served without a provider call
