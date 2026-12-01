import pytest

from app.config import RoutingConfig, TeamPolicy, load_pricing
from app.errors import GatewayError
from app.routing.router import ModelRouter
from app.routing.rules import Classification
from app.schemas.chat import ChatCompletionRequest

PRICING = load_pricing("config/pricing.yaml")
EASY = "What is the capital of France?"
HARD = "Design a distributed rate limiter and explain the trade-offs in detail."


def req(text):
    return ChatCompletionRequest(messages=[{"role": "user", "content": text}])


def make(providers, **cfg):
    return ModelRouter(RoutingConfig(**cfg), PRICING, set(providers))


def test_tier_follows_complexity_with_mock_only_pool():
    r = make({"mock"})
    assert r.route(req(EASY), "t").model == "mock-cheap"
    d = r.route(req(HARD), "t")
    assert (d.model, d.tier, d.complexity, d.source) == ("mock-strong", "strong", "hard", "auto")
    assert "reasoning_keywords" in d.reason and d.classify_ms >= 0


def test_real_models_preferred_over_mock_when_available():
    r = make({"mock", "openai", "anthropic"})
    assert r.route(req(EASY), "t").model == "gpt-4o-mini"      # cheapest cheap-tier
    assert r.route(req(HARD), "t").model == "gpt-4o"           # cheapest strong-tier


def test_provider_availability_changes_choice():
    assert make({"mock", "anthropic"}).route(req(EASY), "t").model == "claude-haiku-4-5"
    assert make({"mock", "anthropic"}).route(req(HARD), "t").model == "claude-sonnet-4-5"


def test_latency_objective_uses_measured_latency_then_cost():
    r = make({"mock", "openai", "anthropic"}, default=TeamPolicy(objective="latency"))
    assert r.route(req(EASY), "t").model == "gpt-4o-mini"      # nothing measured yet: falls back to cost
    r.record_latency("claude-haiku-4-5", 120)
    r.record_latency("gpt-4o-mini", 400)
    assert r.route(req(EASY), "t").model == "claude-haiku-4-5"  # measured faster


def test_latency_ewma_smooths():
    r = make({"mock"})
    r.record_latency("mock-cheap", 100)
    r.record_latency("mock-cheap", 200)
    assert r._latency_ewma["mock-cheap"] == pytest.approx(120)  # 100 + 0.2 * (200 - 100)


def test_team_allowlist_restricts_candidates_and_degrades_tier():
    cfg = dict(teams={"small": TeamPolicy(allowed_models=["gpt-4o-mini"])})
    r = make({"mock", "openai"}, **cfg)
    d = r.route(req(HARD), "small")
    assert d.model == "gpt-4o-mini" and "degraded to cheap" in d.reason
    assert r.route(req(HARD), "other").model == "gpt-4o"  # other teams unaffected


def test_forced_tier_policy():
    r = make({"mock"}, teams={"vip": TeamPolicy(forced_tier="strong")})
    d = r.route(req(EASY), "vip")
    assert d.model == "mock-strong" and "forces tier=strong" in d.reason


def test_team_policy_inherits_defaults():
    r = make({"mock"}, default=TeamPolicy(objective="latency"), teams={"x": TeamPolicy(forced_tier="cheap")})
    p = r.policy_for("x")
    assert (p.objective, p.forced_tier) == ("latency", "cheap")


def test_no_routable_model_is_503():
    r = make({"mock"}, teams={"locked": TeamPolicy(allowed_models=["gpt-4o"])})  # gpt-4o's provider is absent
    with pytest.raises(GatewayError) as ei:
        r.route(req(EASY), "locked")
    assert ei.value.status_code == 503


def test_check_allowed_distinguishes_unknown_and_forbidden():
    r = make({"mock"}, teams={"t": TeamPolicy(allowed_models=["mock-cheap"])})
    r.check_allowed("mock-cheap", "t")
    with pytest.raises(GatewayError) as ei:
        r.check_allowed("nope", "t")
    assert ei.value.status_code == 400
    with pytest.raises(GatewayError) as ei:
        r.check_allowed("mock-strong", "t")
    assert ei.value.status_code == 403


class FakeML:
    def __init__(self, label, confidence):
        self.result = Classification(label, "ml", 0.9, ["fake"], confidence=confidence)

    def predict(self, text):
        return self.result


def test_ml_classifier_used_when_configured():
    r = ModelRouter(RoutingConfig(classifier="ml"), PRICING, {"mock"}, FakeML("hard", 0.95))
    d = r.route(req(EASY), "t")  # rules would say easy; the ML stub says hard
    assert (d.classifier, d.complexity, d.model) == ("ml", "hard", "mock-strong")


def test_low_confidence_ml_falls_back_to_rules():
    cfg = RoutingConfig(classifier="ml", ml_min_confidence=0.8)
    d = ModelRouter(cfg, PRICING, {"mock"}, FakeML("hard", 0.6)).route(req(EASY), "t")
    assert d.classifier == "rules" and d.complexity == "easy" and "used rules" in d.reason


def test_ml_ignored_unless_configured():
    r = ModelRouter(RoutingConfig(classifier="rules"), PRICING, {"mock"}, FakeML("hard", 0.99))
    assert r.route(req(EASY), "t").classifier == "rules"
