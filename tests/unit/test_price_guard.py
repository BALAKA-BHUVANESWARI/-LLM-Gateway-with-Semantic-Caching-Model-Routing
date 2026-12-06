"""Price-aware tiered routing. A tier is a label, not a price: a model called "cheap" can cost more per answer than one called "strong".
The saved 40-question trial routed 20 easy questions to gemini-3.5-flash-lite ("cheap", $2.50 per 1M output tokens) instead of openai/gpt-oss-120b
("strong", $0.71) and paid 72% more for them. These tests pin the rule that stops that: a cheap-tier pick must be expected to cost LESS per
answer (real prices x expected output length) than the strong model it replaces."""
import pytest

from app.config import ModelInfo, Pricing, RoutingConfig, TeamPolicy, load_pricing, load_routing
from app.routing.engine import expected_cost_usd
from app.routing.profiles import load_profiles
from app.routing.router import ModelRouter
from app.schemas.chat import ChatCompletionRequest

PRICING = load_pricing("config/pricing.yaml")
SHIPPED = load_profiles("config/model_profiles.yaml", PRICING)
EASY = "What is the capital of France?"
HARD = "Design a distributed rate limiter and explain the trade-offs in detail."
FLASH_LITE, OSS_120B, OSS_20B, FLASH = "gemini-3.5-flash-lite", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "gemini-3.6-flash"
TRIAL = [OSS_120B, FLASH_LITE, FLASH]        # the models the saved trial's router could choose from


def req(text=EASY, system=None, **kw):
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
    return ChatCompletionRequest(messages=messages, **kw)


def trial_router(models=TRIAL, engine="tiered", policy=None, objective="cost", **cfg):
    default = TeamPolicy(allowed_models=models, objective=objective, policy=policy)
    return ModelRouter(RoutingConfig(engine=engine, default=default, **cfg), PRICING, {"groq", "gemini"}, profiles=SHIPPED)


def priced(**models):
    """A pricing table of invented models: name=(tier, input $/1M, output $/1M)."""
    return Pricing(snapshot_date="test", models={n: ModelInfo(provider="mock", tier=t, input_per_1m=i, output_per_1m=o) for n, (t, i, o) in models.items()})


def router_for(pricing, **cfg):
    return ModelRouter(RoutingConfig(**cfg), pricing, {"mock"})


# ------------------------------------------------------------------------------------------------ the trial that went wrong
def test_an_easy_question_is_not_sent_to_a_cheap_model_that_costs_more_than_the_strong_one_it_replaces():
    d = trial_router().route(req(EASY), "t")
    assert (d.model, d.tier, d.complexity) == (OSS_120B, "strong", "easy")
    g = d.price_guard
    assert (g["replaced"], g["by"]) == (FLASH_LITE, OSS_120B) and g["by_cost_usd"] < g["replaced_cost_usd"]
    assert "price guard" in d.reason and FLASH_LITE in d.reason and OSS_120B in d.reason


def test_the_old_behaviour_is_one_switch_away():
    d = trial_router(require_saving=False).route(req(EASY), "t")
    assert (d.model, d.tier, d.price_guard) == (FLASH_LITE, "cheap", None)


def test_the_saved_trials_numbers_come_straight_out_of_the_price_table():
    """Token totals of the 21 questions the trial's router sent elsewhere (the raw answers are git-ignored; these are the sums)."""
    cost = lambda model, tokens_in, tokens_out: expected_cost_usd(PRICING.models[model], tokens_in, tokens_out)    # noqa: E731
    baseline = cost(OSS_120B, 1826, 30477)                                               # gpt-oss-120b on all 21
    routed = cost(FLASH_LITE, 264, 13344) + cost(FLASH, 83, 616)                         # 20 on gemini-3.5-flash-lite, 1 on gemini-3.6-flash
    assert baseline == pytest.approx(0.022241, abs=1e-6) and routed == pytest.approx(0.038184, abs=1e-6)
    assert routed / baseline - 1 == pytest.approx(0.717, abs=0.001)
    # fewer tokens did not help: the "cheap" model writes about half as much but charges 3.5 times as much for each token it writes
    assert PRICING.models[FLASH_LITE].output_per_1m / PRICING.models[OSS_120B].output_per_1m > 3.5


def test_hard_questions_are_unaffected():
    d = trial_router().route(req(HARD), "t")
    assert (d.model, d.tier, d.price_guard) == (OSS_120B, "strong", None)       # the cheapest strong model per answer, as before


def test_a_cheap_model_that_really_is_cheaper_still_wins_the_easy_question():
    d = trial_router([OSS_20B, FLASH_LITE, OSS_120B, FLASH]).route(req(EASY), "t")
    assert (d.model, d.tier, d.price_guard) == (OSS_20B, "cheap", None)


def test_the_cheap_tier_is_ordered_by_cost_per_answer_not_by_list_price_alone():
    # b has the lower list price but writes ten times as much, so a is the cheaper model per answer
    pricing = priced(a=("cheap", 1.0, 2.0), b=("cheap", 0.5, 1.0), s=("strong", 5.0, 50.0))
    r = ModelRouter(RoutingConfig(), pricing, {"mock"}, profiles=None)
    for _ in range(30):
        r.observe("b", "easy", latency_ms=100, prompt_tokens=10, completion_tokens=3000, cost_usd=0.0)
        r.observe("a", "easy", latency_ms=100, prompt_tokens=10, completion_tokens=100, cost_usd=0.0)
    assert r.route(req(EASY), "t").model == "a"


# ------------------------------------------------------------------------------------------------ what the comparison is made of
def test_equal_cost_is_not_a_saving():
    r = router_for(priced(c=("cheap", 1.0, 1.0), s=("strong", 1.0, 1.0)))
    d = r.route(req(EASY, max_tokens=1), "t")                  # one output token on each: the same cost
    assert (d.model, d.tier) == ("s", "strong") and d.price_guard["replaced_cost_usd"] == d.price_guard["by_cost_usd"]


def test_measured_output_length_decides_not_only_the_list_price():
    r = router_for(priced(c=("cheap", 0.1, 1.0), s=("strong", 0.5, 2.0)))
    assert r.route(req(EASY), "t").model == "c"                # priors: 350 tokens at $1 against 450 tokens at $2
    for _ in range(30):                                        # then the cheap model turns out to write 3,000 tokens per answer
        r.observe("c", "easy", latency_ms=100, prompt_tokens=10, completion_tokens=3000, cost_usd=0.003)
    d = r.route(req(EASY), "t")
    assert (d.model, d.price_guard["replaced"]) == ("s", "c")


def test_a_long_prompt_can_turn_a_saving_into_a_loss_because_input_tokens_are_billed_too():
    r = router_for(priced(c=("cheap", 5.0, 0.5), s=("strong", 1.0, 2.0)))
    assert r.route(req(EASY), "t").model == "c"                                    # a short prompt: the cheap model's output price wins
    d = r.route(req(EASY, system="context " * 1000), "t")                          # about 2,000 tokens of context: its input price loses
    assert (d.model, d.price_guard["replaced"]) == ("s", "c")


def test_max_tokens_caps_the_expected_answer_so_it_can_change_the_outcome():
    r = router_for(priced(c=("cheap", 0.1, 2.0), s=("strong", 1.0, 0.5)))
    assert r.route(req(EASY), "t").model == "s"                                    # a full-length answer: the output price dominates
    assert r.route(req(EASY, max_tokens=1), "t").model == "c"                      # one token: almost only the input price is left


def test_the_expected_cost_uses_the_complexity_the_classifier_gave():
    from app.routing.profiles import ProfileBook, ProfileFile

    pricing = priced(c=("cheap", 1.0, 1.0), s1=("strong", 1.0, 1.0), s2=("strong", 1.0, 1.0))
    profiles = ProfileBook(pricing, ProfileFile.model_validate({"models": {
        "s1": {"output_tokens": {"easy": 100, "hard": 2000}}, "s2": {"output_tokens": {"easy": 1000, "hard": 200}},
        "c": {"output_tokens": {"easy": 5000}}}}))
    r = ModelRouter(RoutingConfig(), pricing, {"mock"}, profiles=profiles)
    assert r.route(req(HARD), "t").model == "s2"                  # a hard answer: s2 is the strong model that writes less
    d = r.route(req(EASY), "t")                                   # an easy one: the cheap model writes 5,000 tokens, and s1 is the strong model that writes less
    assert (d.model, d.price_guard["replaced"]) == ("s1", "c")


# ------------------------------------------------------------------------------------------------ what is deliberately left alone
def test_a_team_that_forces_the_cheap_tier_or_wants_speed_is_not_second_guessed():
    forced = trial_router(teams={"eco": TeamPolicy(forced_tier="cheap")})
    assert forced.route(req(EASY), "eco").model == FLASH_LITE and forced.route(req(EASY), "eco").price_guard is None
    d = trial_router(objective="latency").route(req(EASY), "t")
    assert (d.model, d.price_guard) == (FLASH_LITE, None)


def test_with_no_strong_model_to_compare_with_the_cheap_model_stays():
    d = trial_router([FLASH_LITE]).route(req(EASY), "t")
    assert (d.model, d.tier, d.price_guard) == (FLASH_LITE, "cheap", None)


def test_the_fallbacks_after_a_guard_switch_are_strong_models_and_the_cheap_one_only_when_cross_tier_fallback_is_on():
    assert trial_router().route(req(EASY), "t").alternatives == (FLASH,)
    r = ModelRouter(RoutingConfig(engine="tiered", default=TeamPolicy(allowed_models=TRIAL)), PRICING, {"groq", "gemini"},
                    profiles=SHIPPED, cross_tier_fallback=True)
    assert r.route(req(EASY), "t").alternatives == (FLASH, FLASH_LITE)


def test_a_client_that_names_its_model_is_never_redirected():
    r = trial_router()
    assert r.explicit(FLASH_LITE, "request").model == FLASH_LITE and r.explicit(FLASH_LITE, "request").price_guard is None


# ------------------------------------------------------------------------------------------------ the scored engine
@pytest.mark.parametrize("policy", ["balanced", "cost", "quality"])
def test_the_scored_engine_already_weighs_the_expected_cost_and_picks_the_cheaper_answer_here(policy):
    for require in (True, False):                                                  # the setting is the tiered engine's: it changes nothing here
        d = trial_router(engine="scored", policy=policy, require_saving=require).route(req(EASY), "t")
        assert d.model == OSS_120B and d.price_guard is None


# ------------------------------------------------------------------------------------------------ saying so
def test_price_inversions_names_every_cheap_model_that_is_not_cheaper_than_a_strong_one():
    inv = trial_router().price_inversions()
    assert [(i["cheap_model"], i["strong_model"]) for i in inv] == [(FLASH_LITE, OSS_120B)]
    assert inv[0]["cheap_cost_usd"] > inv[0]["strong_cost_usd"] > 0
    assert trial_router([OSS_20B, OSS_120B]).price_inversions() == []                # a cheap model that is cheap
    assert ModelRouter(RoutingConfig(), PRICING, {"mock"}).price_inversions() == []   # the mock pool


def test_the_dry_run_shows_the_guard_and_the_inversions():
    out = trial_router().explain(req(EASY), "t")
    assert out["decision"]["model"] == OSS_120B and out["decision"]["price_guard"]["replaced"] == FLASH_LITE
    assert out["price_inversions"][0]["cheap_model"] == FLASH_LITE


# ------------------------------------------------------------------------------------------------ the setting
def test_the_saving_rule_is_on_by_default_and_the_committed_routing_file_keeps_it_on():
    assert RoutingConfig().require_saving is True
    assert load_routing("config/routing.yaml", {}).require_saving is True
    assert load_routing("does-not-exist.yaml", {}).require_saving is True


def test_it_can_be_switched_off_in_the_file_or_with_an_environment_variable(tmp_path):
    path = tmp_path / "routing.yaml"
    path.write_text("require_saving: false\n")
    assert load_routing(path, {}).require_saving is False
    assert load_routing(path, {"ROUTING_REQUIRE_SAVING": "true"}).require_saving is True
    assert load_routing("config/routing.yaml", {"ROUTING_REQUIRE_SAVING": "No"}).require_saving is False
    assert load_routing("config/routing.yaml", {"ROUTING_REQUIRE_SAVING": ""}).require_saving is True       # empty (docker compose) = what the file says


def test_compose_passes_the_setting_through_empty_so_the_routing_file_decides_and_env_example_only_comments_it():
    from pathlib import Path

    import yaml

    env = yaml.safe_load(Path("docker-compose.yml").read_text())["services"]["app"]["environment"]
    assert env["ROUTING_REQUIRE_SAVING"].startswith("${ROUTING_REQUIRE_SAVING:-}")
    assert not [line for line in Path(".env.example").read_text().splitlines() if line.startswith("ROUTING_REQUIRE_SAVING")]


@pytest.mark.parametrize("value", ["maybe", "2", "off"])
def test_a_nonsense_value_stops_startup_instead_of_silently_choosing(value):
    with pytest.raises(ValueError, match="ROUTING_REQUIRE_SAVING"):
        load_routing("config/routing.yaml", {"ROUTING_REQUIRE_SAVING": value})
