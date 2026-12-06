"""The live sampler: what it samples, what it refuses to send, what it feeds the router, and that it can never hurt a request."""
import asyncio
import json
import logging
import random
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from prometheus_client import REGISTRY
from pydantic import ValidationError

from app.config import load_pricing
from app.providers.base import Completion
from app.quality import judge as J
from app.quality.config import QualityConfig, load_quality
from app.quality.service import QualityService, build_quality, single_turn_question
from app.quality.stats import wilson_interval
from app.routing.profiles import ProfileBook
from app.routing.stats import StatsRegistry
from app.schemas.chat import ChatCompletionRequest

PRICING = load_pricing("config/pricing.yaml")
M = "gpt-4o-mini"        # cheap tier: routing prior for easy questions is quality 0.92
ADEQUATE = '{"correctness":5,"relevance":5,"completeness":5,"instruction_following":5}'
INADEQUATE = '{"correctness":2,"relevance":5,"completeness":4,"instruction_following":5}'
BAD = "WRONGANSWER"      # a candidate answer containing this word is graded inadequate by the fake judge
TOOL = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}


def run(coro):
    return asyncio.run(coro)


def req(content="What is the capital of France?", **extra):
    return ChatCompletionRequest.model_validate({"messages": [{"role": "user", "content": content}], **extra})


def sample(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


class FakeJudgeProvider:
    """Stands in for the judge's provider: grades by looking for BAD in the prompt, records every prompt it was sent."""

    def __init__(self, verdict=None, error=None):
        self.prompts, self.verdict, self.error = [], verdict, error

    async def complete(self, request, model):
        self.prompts.append(request.messages[-1].content)
        if self.error is not None:
            raise self.error
        out = self.verdict(self.prompts[-1]) if callable(self.verdict) else (self.verdict or (INADEQUATE if BAD in self.prompts[-1] else ADEQUATE))
        return Completion(out, "stop", 100, 20)


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@dataclass
class Rig:
    svc: QualityService
    provider: FakeJudgeProvider
    sleeps: list
    clock: Clock


def make(*, provider=None, stats=None, after_observe=None, rng=None, budget=None, **cfg) -> Rig:
    cfg = {"enabled": True, "judge_model": "mock-strong", "sample_rate": 1.0, "cache_audit_rate": 1.0, "min_interval_s": 0, **cfg}
    clock, sleeps = Clock(), []

    async def sleep(seconds):                 # nothing really waits: the fake clock jumps instead
        sleeps.append(round(seconds, 3))
        clock.now += seconds

    provider = provider or FakeJudgeProvider()
    judge = J.Judge(provider, "mock-strong", PRICING, budget=budget, sleep=sleep, max_chars=QualityConfig(**cfg).max_chars)
    svc = QualityService(QualityConfig(**cfg), judge, stats, rng=rng or random.Random(0), sleep=sleep, clock=clock,
                         after_observe=after_observe)
    return Rig(svc, provider, sleeps, clock)


async def judged(rig: Rig, *offers):
    """Start the worker, make the offers (each a callable taking the service), wait until everything queued is judged, stop."""
    await rig.svc.start()
    for offer in offers:
        offer(rig.svc)
    await rig.svc.drain()
    await rig.svc.stop()
    return rig


def answer_offer(question="What is the capital of France?", answer="Paris.", model=M, complexity="easy", team="t", **extra):
    return lambda svc: svc.offer_response(req(question, **extra), answer, model=model, complexity=complexity, team=team)


def hit_offer(question="What is the capital of France?", answer="Paris.", similarity=0.95, team="t"):
    return lambda svc: svc.offer_cache_hit(req(question), answer, similarity=similarity, team=team)


@pytest.fixture
def quality_log():
    """The records written by the sampler's logger (the gateway's own loggers do not propagate, so caplog would miss them)."""
    class Capture(logging.Handler):
        def __init__(self):
            super().__init__(logging.DEBUG)
            self.records = []

        def emit(self, record):
            self.records.append(record)

        @property
        def text(self):
            return " ".join(f"{r.getMessage()} {getattr(r, 'fields', '')}" for r in self.records)

    handler, logger = Capture(), logging.getLogger("gateway.quality")
    old = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    yield handler
    logger.removeHandler(handler)
    logger.setLevel(old)


# ------------------------------------------------------------------------------------------------ configuration
def test_everything_is_off_by_default_and_the_shipped_file_keeps_it_off():
    for cfg in (QualityConfig(), load_quality("config/quality.yaml", {})):
        assert cfg.enabled is False and cfg.judge_model is None
        assert cfg.sample_rate == 0 and cfg.cache_audit_rate == 0 and cfg.teams == []
        assert cfg.max_judge_tokens_per_day == 50_000          # a cap exists even before anyone opts in
    assert load_quality("config/does-not-exist.yaml", {}) == QualityConfig()


def test_environment_overrides_the_file():
    env = {"QUALITY_ENABLED": "yes", "QUALITY_JUDGE_MODEL": " gemini-3.5-flash-lite ", "QUALITY_SAMPLE_RATE": "0.05",
           "QUALITY_CACHE_AUDIT_RATE": "0.5", "QUALITY_MAX_JUDGE_TOKENS_PER_DAY": "120000", "QUALITY_TEAMS": "a, b ,,c"}
    cfg = load_quality("config/quality.yaml", env)
    assert (cfg.enabled, cfg.judge_model, cfg.sample_rate, cfg.cache_audit_rate) == (True, "gemini-3.5-flash-lite", 0.05, 0.5)
    assert cfg.max_judge_tokens_per_day == 120_000 and cfg.teams == ["a", "b", "c"]
    assert load_quality("config/quality.yaml", {"QUALITY_MAX_JUDGE_TOKENS_PER_DAY": "Unlimited"}).max_judge_tokens_per_day is None
    assert load_quality("config/quality.yaml", {"QUALITY_ENABLED": "false"}).enabled is False
    assert load_quality("config/quality.yaml", {"QUALITY_ENABLED": ""}).enabled is False       # an empty variable changes nothing


@pytest.mark.parametrize("bad", [{"sample_rate": 1.5}, {"sample_rate": -0.1}, {"cache_audit_rate": 2}, {"adequate_at": 0.5},
                                 {"adequate_at": 6}, {"max_queue": 0}, {"max_chars": 50}, {"max_judge_tokens_per_day": 0},
                                 {"min_interval_s": -1}, {"smaple_rate": 0.1}])
def test_nonsense_settings_are_refused_instead_of_silently_ignored(bad):
    with pytest.raises(ValidationError):
        QualityConfig(**bad)


def test_a_malformed_environment_value_stops_startup():
    with pytest.raises(ValueError):
        load_quality("config/quality.yaml", {"QUALITY_SAMPLE_RATE": "lots"})
    with pytest.raises(ValidationError):
        load_quality("config/quality.yaml", {"QUALITY_SAMPLE_RATE": "7"})


def test_build_quality_refuses_a_misconfiguration_at_startup_not_at_the_first_request(quality_log):
    providers = {"mock": FakeJudgeProvider()}
    assert build_quality(QualityConfig(), PRICING, providers, None) is None                   # off: nothing is built at all
    with pytest.raises(ValueError, match="judge_model"):
        build_quality(QualityConfig(enabled=True), PRICING, providers, None)
    with pytest.raises(ValueError, match="not in the pricing file"):
        build_quality(QualityConfig(enabled=True, judge_model="no-such-model"), PRICING, providers, None)
    with pytest.raises(ValueError, match="no API key"):
        build_quality(QualityConfig(enabled=True, judge_model=M), PRICING, providers, None)   # openai is not configured here
    svc = build_quality(QualityConfig(enabled=True, judge_model="mock-strong", sample_rate=0.1), PRICING, providers, None)
    assert svc.judge.model == "mock-strong" and svc.judge.budget.max_tokens == 50_000 and svc.judge.cache is not None
    assert svc.judge.give_up_over_s is not None                      # a daily limit on the judge must not stall the worker for minutes
    unlimited = build_quality(QualityConfig(enabled=True, judge_model="mock-strong", sample_rate=0.1,
                                            max_judge_tokens_per_day=None), PRICING, providers, None)
    assert unlimited.judge.budget.max_tokens is None
    quality_log.records.clear()
    build_quality(QualityConfig(enabled=True, judge_model="mock-strong"), PRICING, providers, None)
    assert "quality_enabled_but_idle" in quality_log.text             # on, but both rates are 0: say so


# ------------------------------------------------------------------------------------------------ what is eligible
def test_only_a_lone_plain_user_message_is_judged():
    assert single_turn_question(req("What is 2+2?")) == "What is 2+2?"
    user = {"role": "user", "content": "q"}
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}

    def many(*messages, **extra):
        return ChatCompletionRequest.model_validate({"messages": list(messages), **extra})

    assert single_turn_question(many({"role": "system", "content": "Answer only in French."}, user)) is None   # the judge could not see it
    assert single_turn_question(many(user, {"role": "assistant", "content": "a"}, user)) is None
    assert single_turn_question(many(user, user)) is None
    assert single_turn_question(many({"role": "assistant", "content": "", "tool_calls": [call]})) is None
    assert single_turn_question(many({"role": "tool", "content": "42", "tool_call_id": "c1"})) is None
    assert single_turn_question(many(user, tools=[TOOL])) is None
    blank = SimpleNamespace(tools=None, messages=[SimpleNamespace(role="user", content="", tool_calls=None)])
    assert single_turn_question(blank) is None


# ------------------------------------------------------------------------------------------------ sampling
def test_nothing_is_judged_unless_enabled_started_and_given_a_rate():
    async def scenario():
        off = make(enabled=False)
        await off.svc.start()
        assert off.svc._task is None                                  # disabled: no worker is even created
        off.svc.offer_response(req(), "Paris.", model=M, complexity="easy", team="t")
        zero = make(sample_rate=0.0, cache_audit_rate=0.0)
        await judged(zero, answer_offer(), hit_offer())
        not_started = make()
        not_started.svc.offer_response(req(), "Paris.", model=M, complexity="easy", team="t")      # no queue yet: ignored, not an error
        await not_started.svc.drain()
        return off, zero, not_started

    for rig in run(scenario()):
        assert rig.provider.prompts == [] and not rig.svc.counts


def test_an_answer_is_judged_in_the_background_never_inline():
    async def scenario():
        rig = make()
        await rig.svc.start()
        rig.svc.offer_response(req(), "Paris.", model=M, complexity="easy", team="t")
        assert rig.provider.prompts == []                             # the offer only queued the job; the request path did no judging
        assert rig.svc.snapshot()["queue"]["depth"] == 1
        await rig.svc.drain()
        await rig.svc.stop()
        return rig

    rig = run(scenario())
    assert len(rig.provider.prompts) == 1 and rig.svc.counts == {("response", "scored"): 1}


def test_the_sample_rate_decides_which_requests_are_judged():
    class Draws:
        def __init__(self, *values):
            self.values = list(values)

        def random(self):
            return self.values.pop(0)

    rig = run(judged(make(sample_rate=0.5, rng=Draws(0.1, 0.9, 0.49, 0.5)),
                     *[answer_offer(f"Question {i}?") for i in range(4)]))
    assert len(rig.provider.prompts) == 2                             # draws below the rate are judged, at or above are not
    assert [("Question 0?" in p, "Question 2?" in p) for p in rig.provider.prompts] == [(True, False), (False, True)]


def test_only_listed_teams_are_judged_and_the_others_are_invisible():
    rig = run(judged(make(teams=["trusted"]), answer_offer("From trusted?", team="trusted"), answer_offer("From other?", team="other"),
                     hit_offer("hit from other?", team="other")))
    assert len(rig.provider.prompts) == 1 and "From trusted?" in rig.provider.prompts[0]
    assert rig.svc.counts == {("response", "scored"): 1}               # the other team's traffic is not even counted as skipped


def test_sensitive_text_never_reaches_the_judge():
    offers = [answer_offer("My email is jane.doe@example.com, can you help?"),
              answer_offer("Is 4111 1111 1111 1111 a valid number?"),
              answer_offer("How strong is my password hunter2?"),
              answer_offer("Explain bearer tokens", answer="Use the header Authorization: Bearer abcdefghijklmnop"),
              hit_offer("What is the capital of France?", answer="Write to paris@example.org"),
              answer_offer("What is the capital of France?")]
    rig = run(judged(make(), *offers))
    assert len(rig.provider.prompts) == 1                            # only the last, harmless one
    assert rig.svc.counts == {("response", "skipped"): 4, ("cache_hit", "skipped"): 1, ("response", "scored"): 1}
    sent = " ".join(rig.provider.prompts)
    for secret in ("jane.doe", "4111", "hunter2", "abcdefghijklmnop", "paris@example"):
        assert secret not in sent


def test_requests_the_judge_cannot_judge_fairly_are_skipped():
    system = {"role": "system", "content": "Always answer in French."}
    user = {"role": "user", "content": "What is the capital of France?"}
    rig = make()

    async def scenario():
        await rig.svc.start()
        rig.svc.offer_response(ChatCompletionRequest.model_validate({"messages": [system, user]}), "Paris.", model=M, complexity="easy", team="t")
        rig.svc.offer_response(ChatCompletionRequest.model_validate({"messages": [user], "tools": [TOOL]}), "x", model=M, complexity="easy", team="t")
        rig.svc.offer_response(req(), "", model=M, complexity="easy", team="t")          # an empty answer has nothing to grade
        await rig.svc.drain()
        await rig.svc.stop()

    run(scenario())
    assert rig.provider.prompts == [] and rig.svc.counts == {("response", "skipped"): 3}


def test_a_full_queue_drops_new_samples_instead_of_blocking_or_growing():
    async def scenario():
        rig = make(max_queue=2)
        await rig.svc.start()
        for i in range(5):                                            # nothing awaits in between, so the worker cannot drain yet
            rig.svc.offer_response(req(f"Question {i}?"), "Paris.", model=M, complexity="easy", team="t")
        await rig.svc.drain()
        await rig.svc.stop()
        return rig

    rig = run(scenario())
    assert rig.svc.counts == {("response", "dropped"): 3, ("response", "scored"): 2} and len(rig.provider.prompts) == 2


def test_the_judge_sees_a_bounded_amount_of_text_and_is_told_the_rest_was_cut():
    rig = run(judged(make(max_chars=200), answer_offer("Explain it.", answer="x" * 300 + "TAILMARK")))
    prompt = rig.provider.prompts[0]
    assert "TAILMARK" not in prompt and "more characters not shown" in prompt     # a cut answer must not look like a broken one


def test_judge_calls_are_spaced_out_to_leave_room_for_user_traffic():
    rig = run(judged(make(min_interval_s=2.0), *[answer_offer(f"Question {i}?") for i in range(3)]))
    assert rig.sleeps == [2.0, 2.0]                                   # the first call goes at once, each later one waits its turn


# ------------------------------------------------------------------------------------------------ verdicts and the router
def test_measured_adequacy_moves_the_routing_estimate_as_one_or_zero_not_as_a_score():
    stats = StatsRegistry(ProfileBook(PRICING))
    assert stats.estimate(M, "easy").quality == 0.92
    run(judged(make(stats=stats), *[answer_offer(f"Bad question {i}?", answer=BAD) for i in range(10)]))
    after_bad = stats.estimate(M, "easy")
    assert after_bad.quality == pytest.approx((10 * 0.92 + 10 * 0.0) / 20)         # ten "not good enough" verdicts, blended with the prior
    assert after_bad.sources["quality"] == "blend"
    assert stats.estimate(M, "hard").quality == 0.60                               # the other complexity is untouched
    assert sample("gateway_routing_model_quality", model=M, complexity="easy") == pytest.approx(0.46)
    run(judged(make(stats=stats), *[answer_offer(f"Good question {i}?") for i in range(10)]))
    assert stats.estimate(M, "easy").quality == pytest.approx((10 * 0.92 + 20 * 0.5) / 30)    # 10 bad + 10 good: 20 samples, mean 0.5


def test_feeding_the_router_can_be_switched_off_and_never_happens_without_a_complexity():
    stats = StatsRegistry(ProfileBook(PRICING))
    rig = run(judged(make(stats=stats, feed_router=False), *[answer_offer(f"Q{i}?", answer=BAD) for i in range(5)]))
    assert stats.estimate(M, "easy").quality == 0.92 and rig.svc.snapshot()["responses"][0]["judged"] == 5   # still measured, not acted on
    run(judged(make(stats=stats), answer_offer("Q?", answer=BAD, complexity="n/a")))
    assert stats.estimate(M, "easy").quality == 0.92 and stats.estimate(M, "hard").quality == 0.60
    run(judged(make(stats=None), answer_offer("Q?", answer=BAD)))                    # routing disabled: nothing to feed, nothing crashes


def test_the_routing_history_is_saved_after_each_update_and_a_failing_save_is_survivable(quality_log):
    saves = []

    async def save():
        saves.append(1)

    stats = StatsRegistry(ProfileBook(PRICING))
    run(judged(make(stats=stats, after_observe=save), *[answer_offer(f"Q{i}?") for i in range(3)], hit_offer("Q?")))
    assert len(saves) == 3                                            # once per measured answer; a cache audit does not touch routing

    async def broken():
        raise ConnectionError("redis is down")

    rig = run(judged(make(stats=StatsRegistry(ProfileBook(PRICING)), after_observe=broken), answer_offer("Q?")))
    assert rig.svc.counts == {("response", "scored"): 1}               # the verdict still counts; only the save failed
    assert "quality_persist_failed" in quality_log.text and "ConnectionError" in quality_log.text


def test_unscorable_and_failed_judgements_are_counted_and_never_reach_the_router():
    stats = StatsRegistry(ProfileBook(PRICING))
    garbage = run(judged(make(stats=stats, provider=FakeJudgeProvider(verdict="I cannot grade this.")), answer_offer()))
    assert garbage.svc.counts == {("response", "failed"): 1}
    from app.errors import ProviderError
    down = ProviderError("groq", "boom", kind="auth", status_code=401)
    refused = run(judged(make(stats=stats, provider=FakeJudgeProvider(error=down)), answer_offer()))
    assert refused.svc.counts == {("response", "failed"): 1}
    assert stats.estimate(M, "easy").quality == 0.92 and garbage.svc.snapshot()["responses"] == []


def test_the_token_budget_stops_judging_and_the_gap_is_visible():
    budget = J.JudgeBudget(max_tokens=100)
    before = sample("gateway_quality_judgements_total", kind="response", outcome="budget")
    rig = run(judged(make(budget=budget), *[answer_offer(f"Q{i}?") for i in range(3)]))
    assert len(rig.provider.prompts) == 1                              # one call used 120 tokens, over the cap of 100
    assert rig.svc.counts == {("response", "scored"): 1, ("response", "budget"): 2}
    assert sample("gateway_quality_judgements_total", kind="response", outcome="budget") - before == 2
    assert sample("gateway_quality_budget_used_ratio") == 1.0
    assert rig.svc.snapshot()["budget"] == {"max_tokens_per_day": 50_000, "used": 120, "ratio": 1.0}


def test_a_judge_crash_is_counted_logged_by_type_only_and_does_not_stop_the_worker(quality_log):
    class Flaky(FakeJudgeProvider):
        async def complete(self, request, model):
            if not self.prompts:
                self.prompts.append("")
                raise RuntimeError("boom while grading: unique-question-text")
            return await super().complete(request, model)

    rig = run(judged(make(provider=Flaky()), answer_offer("first unique-question-text?"), answer_offer("second?")))
    assert rig.svc.counts == {("response", "failed"): 1, ("response", "scored"): 1}
    assert "RuntimeError" in quality_log.text and "unique-question-text" not in quality_log.text      # the message may hold user text


# ------------------------------------------------------------------------------------------------ cache audit
def test_semantic_hits_are_audited_per_similarity_band_against_the_new_question():
    before = sample("gateway_cache_audit_total", band="0.92-0.94", verdict="inadequate")
    rig = run(judged(make(),
                     hit_offer("new wording one", "cached answer", similarity=0.95),
                     hit_offer("new wording two", "cached answer", similarity=0.951),
                     hit_offer("new wording three", BAD, similarity=0.93),
                     hit_offer("new wording four", "cached answer", similarity=0.99),
                     hit_offer("new wording five", "cached answer", similarity=None)))        # unknown similarity -> lowest band, not lost
    assert "new wording one" in rig.provider.prompts[0] and "cached answer" in rig.provider.prompts[0]   # NEW question vs CACHED answer
    audit = rig.svc.snapshot()["cache_audit"]
    assert (audit["audited"], audit["adequate"], audit["precision"]) == (5, 4, 0.8)
    assert [b["band"] for b in audit["by_band"]] == ["<0.92", "0.92-0.94", "0.94-0.96", ">=0.98"]     # bands with no audits are omitted
    by = {b["band"]: b for b in audit["by_band"]}
    assert (by["0.92-0.94"]["audited"], by["0.92-0.94"]["adequate"], by["0.92-0.94"]["precision"]) == (1, 0, 0.0)
    assert by["0.94-0.96"]["precision"] == 1.0 and by["0.94-0.96"]["audited"] == 2
    assert by["0.94-0.96"]["ci95"] == [round(x, 4) for x in wilson_interval(2, 2)]                  # 2/2 is not "100% for sure"
    assert sample("gateway_cache_audit_total", band="0.92-0.94", verdict="inadequate") - before == 1
    assert rig.svc.snapshot()["responses"] == []                       # an audit says nothing about a model's answers


# ------------------------------------------------------------------------------------------------ reporting
def test_the_snapshot_reports_rates_with_intervals_and_never_any_text():
    rig = run(judged(make(), *[answer_offer(f"Distinctive geography question {i}?", answer=BAD if i == 0 else "fine") for i in range(4)]))
    snap = rig.svc.snapshot()
    (row,) = snap["responses"]
    assert (row["model"], row["complexity"], row["judged"], row["adequate"], row["adequate_rate"]) == (M, "easy", 4, 3, 0.75)
    assert row["ci95"] == [round(x, 4) for x in wilson_interval(3, 4)] and row["ci95"][0] < 0.75 < row["ci95"][1]
    assert snap["judgements"] == {"response": {"scored": 4}, "cache_hit": {}}
    assert snap["enabled"] and snap["judge_model"] == "mock-strong" and snap["teams"] == "all" and "note" in snap
    dumped = json.dumps(snap)
    assert "Distinctive" not in dumped and BAD not in dumped and "fine" not in dumped


def test_an_unstarted_service_reports_an_empty_but_valid_snapshot():
    snap = make().svc.snapshot()
    assert snap["running"] is False and snap["queue"] == {"depth": 0, "max": 50} and snap["responses"] == []
    assert snap["cache_audit"]["audited"] == 0 and snap["cache_audit"]["precision"] is None
    assert snap["cache_audit"]["ci95"] == [0.0, 1.0]                  # no data is the whole range, not a number
    assert snap["budget"] == {"max_tokens_per_day": 50_000, "used": 0, "ratio": None}


def test_start_is_idempotent_and_stop_is_clean_and_final():
    async def scenario():
        rig = make()
        await rig.svc.start()
        task = rig.svc._task
        await rig.svc.start()
        assert rig.svc._task is task and rig.svc.snapshot()["running"] is True
        await rig.svc.stop()
        await rig.svc.stop()                                           # twice is harmless
        assert task.cancelled() or task.done()
        rig.svc.offer_response(req(), "Paris.", model=M, complexity="easy", team="t")          # after stop: ignored
        return rig

    rig = run(scenario())
    assert rig.svc.snapshot()["running"] is False and not rig.svc.counts and rig.provider.prompts == []
