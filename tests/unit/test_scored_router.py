import pytest

from app.config import PolicySpec, RoutingConfig, TeamPolicy, load_pricing
from app.errors import GatewayError
from app.routing.profiles import load_profiles
from app.routing.router import ModelRouter
from app.routing.rules import Classification
from app.schemas.chat import ChatCompletionRequest

PRICING = load_pricing("config/pricing.yaml")
EASY = "What is the capital of France?"
HARD = "Design a distributed rate limiter and explain the trade-offs in detail."


def req(text, **kw):
    return ChatCompletionRequest(messages=[{"role": "user", "content": text}], **kw)


def make(providers, engine="scored", ml=None, **cfg):
    return ModelRouter(RoutingConfig(engine=engine, **cfg), PRICING, set(providers), ml=ml)


class StubML:
    def __init__(self, p_hard):
        self.p_hard = p_hard

    def predict(self, text):
        p = self.p_hard
        return Classification("hard" if p >= 0.5 else "easy", "ml", p, [f"p_hard={p:.2f}"], confidence=max(p, 1 - p))


def test_scored_routing_follows_complexity_and_reports_its_policy():
    r = make({"mock"}, default=TeamPolicy(policy="balanced"))
    easy, hard = r.route(req(EASY), "t"), r.route(req(HARD), "t")
    assert (easy.model, easy.policy, easy.p_hard) == ("mock-cheap", "balanced", 0.0)
    assert (hard.model, hard.tier, hard.p_hard) == ("mock-strong", "strong", 1.0)
    assert "policy=balanced" in hard.reason and hard.ranking is not None and hard.ranking.best.model == "mock-strong"


def test_without_a_policy_name_the_default_objective_cost_means_the_cost_preset():
    d = make({"mock"}).route(req(EASY), "t")           # RoutingConfig's own default is objective: cost, as before Phase 9
    assert d.policy == "cost" and d.model == "mock-cheap"


ALL_PROVIDERS = {"mock", "openai", "anthropic", "groq", "gemini"}
SHIPPED = load_profiles("config/model_profiles.yaml", PRICING)


def shipped_scored(providers):
    return ModelRouter(RoutingConfig(engine="scored"), PRICING, set(providers), profiles=SHIPPED)


@pytest.mark.parametrize("providers", [{"mock"}, {"openai", "anthropic"}, {"groq"}, {"groq", "gemini"}, ALL_PROVIDERS])
def test_with_the_shipped_priors_the_scored_engine_picks_the_same_tier_as_the_tiered_engine(providers):
    scored, tiered = shipped_scored(providers), make(providers, engine="tiered")
    for text in (EASY, HARD):
        assert scored.route(req(text), "t").tier == tiered.route(req(text), "t").tier


@pytest.mark.parametrize("providers", [{"mock"}, {"openai", "anthropic"}, {"groq"}, {"groq", "gemini"}])
def test_and_usually_the_same_model(providers):
    scored, tiered = shipped_scored(providers), make(providers, engine="tiered")
    for text in (EASY, HARD):
        assert scored.route(req(text), "t").model == tiered.route(req(text), "t").model


def test_expected_cost_per_answer_can_change_the_cheap_choice():
    """gpt-oss-20b has the lowest price per token, but it is a reasoning model whose hidden tokens are billed (the shipped
    prior is ~900 output tokens vs ~350 for gpt-4o-mini), so with every provider configured an easy answer is expected to
    cost less on gpt-4o-mini. The tiered engine only sees list prices."""
    scored, tiered = shipped_scored(ALL_PROVIDERS), make(ALL_PROVIDERS, engine="tiered")
    assert tiered.route(req(EASY), "t").model == "openai/gpt-oss-20b"
    d = scored.route(req(EASY), "t")
    assert d.model == "gpt-4o-mini"
    costs = {c.model: c.cost_usd for c in d.ranking.ranked}
    assert costs["gpt-4o-mini"] < costs["openai/gpt-oss-20b"]
    assert scored.route(req(HARD), "t").model == tiered.route(req(HARD), "t").model == "openai/gpt-oss-120b"


def test_rules_give_a_hard_yes_no_but_ml_gives_a_probability():
    assert make({"mock"}).route(req(HARD), "t").p_hard == 1.0
    r = make({"mock"}, ml=StubML(0.62), classifier="ml")
    assert r.route(req(EASY), "t").p_hard == pytest.approx(0.62)


def test_a_teams_policy_overrides_the_default():
    r = make({"mock"}, default=TeamPolicy(policy="cost"), teams={"vip": TeamPolicy(policy="quality")})
    assert (r.route(req(EASY), "anyone").model, r.route(req(EASY), "anyone").policy) == ("mock-cheap", "cost")
    vip = r.route(req(EASY), "vip")
    assert (vip.model, vip.policy) == ("mock-strong", "quality")


def test_the_legacy_objective_names_the_preset_of_that_name():
    assert make({"mock"}, default=TeamPolicy(objective="latency")).route(req(EASY), "t").policy == "latency"
    assert make({"mock"}, default=TeamPolicy(objective="latency", policy="cost")).route(req(EASY), "t").policy == "cost"


def test_custom_policies_work_and_unknown_ones_fail_at_startup():
    custom = {"thrifty": PolicySpec(extends="cost", min_quality=0.5)}
    r = make({"mock"}, policies=custom, default=TeamPolicy(policy="thrifty"))
    assert r.route(req(HARD), "t").model == "mock-cheap"          # the lowered floor lets a cheap model take hard queries
    with pytest.raises(ValueError, match="turbo"):
        make({"mock"}, default=TeamPolicy(policy="turbo"))
    with pytest.raises(ValueError, match="turbo"):
        make({"mock"}, teams={"x": TeamPolicy(policy="turbo")})
    make({"mock"}, engine="tiered", default=TeamPolicy(policy="turbo"))   # the tiered engine never reads policy names


def test_forced_tier_still_applies_and_is_ignored_when_that_tier_is_absent():
    r = make({"mock"}, teams={"vip": TeamPolicy(forced_tier="strong")})
    d = r.route(req(EASY), "vip")
    assert d.model == "mock-strong" and "forces tier=strong" in d.reason
    only_cheap = make({"openai"}, teams={"t": TeamPolicy(forced_tier="strong", allowed_models=["gpt-4o-mini"])})
    assert "forced tier ignored" in only_cheap.route(req(EASY), "t").reason


def test_a_team_allowlist_restricts_the_pool_and_a_relaxed_floor_is_reported():
    r = make({"mock", "openai"}, teams={"small": TeamPolicy(allowed_models=["gpt-4o-mini"])})
    d = r.route(req(HARD), "small")
    assert d.model == "gpt-4o-mini" and "min_quality" in d.reason and "relaxed" in d.reason
    assert r.route(req(HARD), "other").model == "gpt-4o"


def test_fallbacks_stay_in_the_tier_unless_cross_tier_fallback_is_allowed():
    same = make({"openai", "anthropic"})
    assert same.route(req(HARD), "t").alternatives == ("claude-sonnet-4-5",)
    cross = ModelRouter(RoutingConfig(engine="scored"), PRICING, {"openai", "anthropic"}, cross_tier_fallback=True)
    alternatives = cross.route(req(HARD), "t").alternatives
    assert alternatives[0] == "claude-sonnet-4-5"                                  # the policy's own order comes first
    assert set(alternatives[1:]) == {"gpt-4o-mini", "claude-haiku-4-5"}            # cheap models are a last resort for a hard query
    easy = cross.route(req(EASY), "t")
    assert {"gpt-4o", "claude-sonnet-4-5"} <= set(easy.alternatives)               # and strong ones for an easy query


def test_no_routable_model_is_503():
    r = make({"mock"}, teams={"locked": TeamPolicy(allowed_models=["gpt-4o"])})        # gpt-4o's provider is absent
    with pytest.raises(GatewayError) as e:
        r.route(req(EASY), "locked")
    assert e.value.status_code == 503


def test_strict_policy_turns_an_unmet_constraint_into_503():
    r = make({"openai"}, policies={"careful": PolicySpec(extends="balanced", strict=True)},
             default=TeamPolicy(policy="careful", allowed_models=["gpt-4o-mini"]))
    with pytest.raises(GatewayError) as e:
        r.route(req(HARD), "t")
    assert e.value.code == "no_model_meets_policy"


def test_observed_latency_and_failures_change_later_decisions():
    r = make({"openai", "anthropic"}, default=TeamPolicy(policy="latency"))
    assert r.route(req(EASY), "t").model == "gpt-4o-mini"
    for _ in range(20):
        r.observe("claude-haiku-4-5", "easy", latency_ms=150, prompt_tokens=20, completion_tokens=100, cost_usd=0.0)
        r.observe("gpt-4o-mini", "easy", latency_ms=7000, prompt_tokens=20, completion_tokens=100, cost_usd=0.0)
    assert r.route(req(EASY), "t").model == "claude-haiku-4-5"

    cost = make({"openai", "anthropic"}, default=TeamPolicy(policy="cost"))
    assert cost.route(req(EASY), "t").model == "gpt-4o-mini"
    for _ in range(8):
        cost.observe_failure("gpt-4o-mini", "easy", "unavailable")
    d = cost.route(req(EASY), "t")
    assert d.model == "claude-haiku-4-5" and d.alternatives == ()        # the failing model is out of the pool, not a fallback


def test_observe_also_feeds_the_tiered_engines_latency_average():
    r = make({"openai", "anthropic"}, engine="tiered", default=TeamPolicy(objective="latency"))
    r.observe("claude-haiku-4-5", "easy", latency_ms=100, prompt_tokens=1, completion_tokens=1, cost_usd=0.0)
    r.observe("gpt-4o-mini", "easy", latency_ms=900, prompt_tokens=1, completion_tokens=1, cost_usd=0.0)
    assert r.route(req(EASY), "t").model == "claude-haiku-4-5"


def test_explain_scores_every_candidate_without_changing_anything():
    r = make({"openai", "anthropic"}, default=TeamPolicy(policy="balanced"))
    before = r.stats.summary()
    out = r.explain(req(HARD), "t")
    assert r.stats.summary() == before == {}
    assert out["engine"] == "scored" and out["classification"]["complexity"] == "hard"
    assert out["decision"]["model"] == out["candidates"][0]["model"] == "gpt-4o"
    assert {c["model"] for c in out["rejected"]} == {"gpt-4o-mini", "claude-haiku-4-5"}
    assert out["rejected"][0]["violations"]["min_quality"]
    assert out["policy"]["name"] == "balanced" and out["relaxed_constraints"] == []


def test_explain_for_the_tiered_engine_has_a_decision_but_no_scores():
    out = make({"mock"}, engine="tiered").explain(req(EASY), "t")
    assert out["engine"] == "tiered" and out["decision"]["model"] == "mock-cheap" and "candidates" not in out


def test_explicit_models_bypass_the_engine():
    d = make({"mock"}).explicit("mock-strong", "request")
    assert (d.model, d.classifier, d.policy) == ("mock-strong", "none", "")
