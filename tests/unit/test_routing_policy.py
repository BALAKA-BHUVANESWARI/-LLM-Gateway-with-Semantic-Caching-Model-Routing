import pytest
from pydantic import ValidationError

from app.config import PolicySpec, PolicyWeights
from app.routing.policy import PRESETS, PolicyCatalog, objective_to_policy_name


def test_the_four_presets_exist_and_differ_in_what_they_value():
    cat = PolicyCatalog()
    assert cat.names == ["balanced", "cost", "latency", "quality"]
    cost, latency, quality = cat.get("cost"), cat.get("latency"), cat.get("quality")
    assert cost.w_cost > cost.w_latency and latency.w_latency > latency.w_cost
    assert quality.w_quality > cost.w_quality
    assert quality.min_quality["easy"] > cat.get("balanced").min_quality["easy"]     # quality demands the strong models even for easy queries


def test_a_custom_policy_extends_a_preset_and_overrides_only_what_it_names():
    cat = PolicyCatalog({"fast-and-cheap": PolicySpec(extends="cost", max_latency_ms=4000, latency_stat="p95")})
    p = cat.get("fast-and-cheap")
    assert p.w_cost == PRESETS["cost"].weights.cost                  # inherited
    assert (p.max_latency_ms, p.latency_stat) == (4000, "p95")       # overridden
    assert p.name == "fast-and-cheap"


def test_policies_can_extend_each_other():
    cat = PolicyCatalog({"a": PolicySpec(extends="b", strict=True), "b": PolicySpec(extends="quality", max_cost_usd=0.01)})
    a = cat.get("a")
    assert a.strict and a.max_cost_usd == 0.01 and a.w_quality == PRESETS["quality"].weights.quality


def test_a_custom_policy_may_redefine_a_preset_and_extend_the_builtin_of_the_same_name():
    cat = PolicyCatalog({"cost": PolicySpec(extends="cost", strict=True)})
    p = cat.get("cost")
    assert p.strict and p.w_cost == PRESETS["cost"].weights.cost     # not an endless loop: it extends the built-in
    assert not PolicyCatalog().get("cost").strict                    # the built-in itself is unchanged


def test_extension_loops_fail_at_construction():
    with pytest.raises(ValueError, match="loop"):
        PolicyCatalog({"a": PolicySpec(extends="b"), "b": PolicySpec(extends="a")})


def test_unknown_names_fail_with_the_available_ones_listed():
    with pytest.raises(ValueError, match="balanced"):
        PolicyCatalog().get("turbo")
    with pytest.raises(ValueError, match="unknown routing policy"):
        PolicyCatalog({"x": PolicySpec(extends="turbo")})


def test_min_quality_accepts_one_number_or_a_partial_mapping():
    cat = PolicyCatalog({"flat": PolicySpec(min_quality=0.5), "hard-only": PolicySpec(min_quality={"hard": 0.9})})
    assert cat.get("flat").min_quality == {"easy": 0.5, "hard": 0.5}
    p = cat.get("hard-only")
    assert p.min_quality == {"easy": PolicyCatalog().get("balanced").min_quality["easy"], "hard": 0.9}   # easy keeps the default


def test_min_quality_outside_0_to_1_is_rejected():
    with pytest.raises(ValueError, match="between 0 and 1"):
        PolicyCatalog({"bad": PolicySpec(min_quality=1.5)})


@pytest.mark.parametrize("spec", [
    {"weights": {"cost": -1}},          # negative weight
    {"latency_stat": "p99"},            # only p50 / p95
    {"max_cost_usd": 0},                # must be positive
    {"max_error_rate": 2},              # a rate
    {"typo_field": 1},                  # unknown fields are errors, not silently ignored
])
def test_policy_specs_are_validated(spec):
    with pytest.raises(ValidationError):
        PolicySpec.model_validate(spec)


def test_legacy_objective_names_the_preset_and_policy_wins():
    assert objective_to_policy_name(None, "latency") == "latency"
    assert objective_to_policy_name("quality", "cost") == "quality"
    assert objective_to_policy_name(None, None) == "balanced"


def test_describe_lists_weights_constraints_and_scales():
    d = PolicyCatalog().get("balanced").describe()
    assert d["weights"] == {"quality": 0.5, "cost": 0.5, "latency": 0.5, "availability": 1.0}
    assert d["constraints"]["min_quality"] == {"easy": 0.7, "hard": 0.8}
    assert {"latency_stat", "scales", "strict"} <= set(d)
    assert PolicyWeights().quality is None                           # unset weights inherit rather than default to zero
