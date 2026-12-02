import pytest

from app.config import PolicySpec, load_pricing
from app.errors import GatewayError
from app.routing.engine import DecisionEngine
from app.routing.policy import PolicyCatalog
from app.routing.profiles import ProfileBook
from app.routing.stats import StatsRegistry

PRICING = load_pricing("config/pricing.yaml")
CHEAP, STRONG = "gpt-4o-mini", "gpt-4o"
OTHER_CHEAP = "claude-haiku-4-5"


def pool(*names):
    return [(n, PRICING.models[n]) for n in names]


def setup(custom=None):
    stats = StatsRegistry(ProfileBook(PRICING))
    return stats, DecisionEngine(stats), PolicyCatalog(custom or {})


def rank(engine, catalog, models, complexity="easy", policy="balanced", p_hard=None, input_tokens=50, max_tokens=None):
    if p_hard is None:
        p_hard = 1.0 if complexity == "hard" else 0.0
    return engine.rank(pool(*models), complexity=complexity, p_hard=p_hard, input_tokens=input_tokens,
                       max_tokens=max_tokens, policy=catalog.get(policy))


def observe(stats, model, complexity="easy", latency=1000.0, out=150, n=20):
    for _ in range(n):
        stats.observe(model, complexity, latency_ms=latency, prompt_tokens=50, completion_tokens=out, cost_usd=0.0)


def test_with_the_default_priors_easy_goes_cheap_and_hard_goes_strong():
    _, engine, cat = setup()
    assert rank(engine, cat, (CHEAP, STRONG), "easy").best.model == CHEAP
    assert rank(engine, cat, (CHEAP, STRONG), "hard").best.model == STRONG


def test_the_quality_policy_wants_strong_models_even_for_easy_queries():
    _, engine, cat = setup()
    r = rank(engine, cat, (CHEAP, STRONG), "easy", policy="quality")
    assert r.best.model == STRONG
    assert "min_quality" in r.rejected[0].violations and r.rejected[0].model == CHEAP     # and says why the cheap one lost


def test_a_model_below_the_quality_floor_is_rejected_with_a_reason():
    _, engine, cat = setup()
    r = rank(engine, cat, (CHEAP, STRONG), "hard")
    assert [c.model for c in r.ranked] == [STRONG] and [c.model for c in r.rejected] == [CHEAP]
    assert "expected quality 0.60 < floor 0.80" in r.rejected[0].violations["min_quality"]
    assert r.relaxed == []


def test_when_nothing_qualifies_the_constraint_is_relaxed_and_reported():
    _, engine, cat = setup()
    r = rank(engine, cat, (CHEAP,), "hard")                  # only a cheap model, and it is below the hard floor
    assert r.best.model == CHEAP and r.relaxed == ["min_quality"]


def test_strict_policies_refuse_instead_of_relaxing():
    _, engine, cat = setup({"careful": PolicySpec(extends="balanced", strict=True)})
    with pytest.raises(GatewayError) as e:
        rank(engine, cat, (CHEAP,), "hard", policy="careful")
    assert (e.value.status_code, e.value.code) == (503, "no_model_meets_policy")
    assert CHEAP in e.value.message


def test_soft_caps_are_relaxed_before_the_quality_floor():
    _, engine, cat = setup({"impossible-latency": PolicySpec(extends="balanced", max_latency_ms=1)})
    r = rank(engine, cat, (CHEAP, STRONG), "hard", policy="impossible-latency")
    assert r.best.model == STRONG                            # the cap is dropped, the floor still excludes the cheap model
    assert r.relaxed == ["max_latency_ms"]


def test_a_cost_cap_excludes_expensive_models_when_a_cheap_one_qualifies():
    _, engine, cat = setup({"capped": PolicySpec(extends="quality", max_cost_usd=0.001, min_quality=0.5)})   # cheap ~$0.0005, strong ~$0.012
    r = rank(engine, cat, (CHEAP, STRONG), "hard", policy="capped")
    assert r.best.model == CHEAP and "max_cost_usd" in r.rejected[0].violations and r.relaxed == []


def test_measured_latency_changes_the_choice_under_the_latency_policy():
    stats, engine, cat = setup()
    assert rank(engine, cat, (CHEAP, OTHER_CHEAP), policy="latency").best.model == CHEAP        # cold start: the cheaper one
    observe(stats, OTHER_CHEAP, latency=200)
    observe(stats, CHEAP, latency=6000)
    assert rank(engine, cat, (CHEAP, OTHER_CHEAP), policy="latency").best.model == OTHER_CHEAP


def test_measured_output_length_changes_expected_cost():
    stats, engine, cat = setup()
    cold = {c.model: c.cost_usd for c in rank(engine, cat, (CHEAP, OTHER_CHEAP), policy="cost").ranked}
    assert cold[CHEAP] < cold[OTHER_CHEAP]                   # list prices say gpt-4o-mini is cheaper
    observe(stats, CHEAP, out=30_000)                        # ...until it turns out to write a novel per answer
    warm = rank(engine, cat, (CHEAP, OTHER_CHEAP), policy="cost")
    assert warm.best.model == OTHER_CHEAP
    assert {c.model: c.cost_usd for c in warm.ranked}[CHEAP] > cold[CHEAP] * 10


def test_max_tokens_caps_the_expected_output_and_so_the_cost():
    _, engine, cat = setup()
    free = rank(engine, cat, (CHEAP,), "easy").best
    capped = rank(engine, cat, (CHEAP,), "easy", max_tokens=20).best
    assert free.out_tokens == 350 and capped.out_tokens == 20 and capped.cost_usd < free.cost_usd


def test_recent_failures_steer_traffic_away_and_a_failing_model_is_rejected():
    stats, engine, cat = setup()
    assert rank(engine, cat, (CHEAP, OTHER_CHEAP), policy="cost").best.model == CHEAP
    for _ in range(8):
        stats.observe_failure(CHEAP, "easy", "unavailable")
    r = rank(engine, cat, (CHEAP, OTHER_CHEAP), policy="cost")
    assert r.best.model == OTHER_CHEAP
    assert "max_error_rate" in r.rejected[0].violations and r.rejected[0].model == CHEAP


def test_the_availability_weight_penalises_a_flaky_model_before_it_is_rejected():
    stats, engine, cat = setup()
    stats.observe_failure(CHEAP, "easy", "unavailable")      # error rate 0.15: below the 0.5 rejection threshold
    flaky = {c.model: c for c in rank(engine, cat, (CHEAP, OTHER_CHEAP), policy="balanced").ranked}[CHEAP]
    assert flaky.terms["availability"] < 0 and not flaky.violations


def test_an_uncertain_classifier_blends_the_quality_of_both_kinds_of_query():
    _, engine, cat = setup()
    sure = {c.model: c.quality for c in rank(engine, cat, (CHEAP, STRONG), "easy", p_hard=0.0).ranked}
    unsure = {c.model: c.quality for c in rank(engine, cat, (CHEAP, STRONG), "easy", p_hard=0.5).ranked}
    assert sure[CHEAP] == pytest.approx(0.92)
    assert unsure[CHEAP] == pytest.approx(0.5 * 0.92 + 0.5 * 0.60)
    assert unsure[STRONG] == pytest.approx(0.5 * 0.95 + 0.5 * 0.88)
    assert sure[STRONG] - sure[CHEAP] < unsure[STRONG] - unsure[CHEAP]        # doubt widens the case for the strong model


def test_utility_is_the_sum_of_signed_terms_and_candidates_are_ranked_by_it():
    _, engine, cat = setup()
    r = rank(engine, cat, (CHEAP, STRONG, OTHER_CHEAP, "claude-sonnet-4-5"), "easy")
    for c in r.ranked + r.rejected:
        assert c.utility == pytest.approx(sum(c.terms.values()))
        assert c.terms["quality"] > 0 and all(c.terms[k] <= 0 for k in ("cost", "latency", "availability"))
    utilities = [c.utility for c in r.ranked]
    assert utilities == sorted(utilities, reverse=True)


def test_an_empty_pool_is_a_503():
    _, engine, cat = setup()
    with pytest.raises(GatewayError) as e:
        engine.rank([], complexity="easy", p_hard=0.0, input_tokens=10, max_tokens=None, policy=cat.get("balanced"))
    assert (e.value.status_code, e.value.code) == (503, "no_routable_model")


def test_candidate_rows_are_json_ready_and_show_their_evidence():
    stats, engine, cat = setup()
    observe(stats, CHEAP, n=6)
    r = rank(engine, cat, (CHEAP,), "easy")
    row = r.best.row(r.policy)
    assert row["model"] == CHEAP and row["evidence"]["measured_requests"] == 6 and row["evidence"]["latency"] == "blend"
    assert set(row["expected"]) == {"quality", "cost_usd", "latency_ms", "output_tokens", "error_rate"}
