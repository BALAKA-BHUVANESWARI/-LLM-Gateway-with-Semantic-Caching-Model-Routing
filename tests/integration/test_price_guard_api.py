"""The price guard through the HTTP API. Mock provider only: the pricing file below prices the "cheap" mock model ABOVE the "strong" one, which is
the shape of the trial that cost 72% more (a model labelled cheap that is not)."""
import logging

import pytest
from prometheus_client import REGISTRY

URL = "/v1/chat/completions"
EASY = "What is the capital of France?"
HARD = "Design a distributed rate limiter and explain the trade-offs in detail."
INVERTED = """snapshot_date: test
models:
  mock-cheap:  {tier: cheap,  provider: mock, input_per_1m: 5.0, output_per_1m: 20.0, simulated: true}
  mock-strong: {tier: strong, provider: mock, input_per_1m: 1.0, output_per_1m: 2.0,  simulated: true}
"""


@pytest.fixture
def inverted(tmp_path):
    """The env settings that put the inverted pricing in force (the shipped model profiles name real models, so an empty profiles file replaces them)."""
    (tmp_path / "pricing.yaml").write_text(INVERTED)
    (tmp_path / "profiles.yaml").write_text("{}")
    return {"PRICING_FILE": str(tmp_path / "pricing.yaml"), "ROUTING_PROFILES": str(tmp_path / "profiles.yaml")}


def post(c, content=EASY, **body):
    return c.post(URL, json={"messages": [{"role": "user", "content": content}], **body}, headers={"X-Team-Id": "team-a"})


def guard_count() -> float:
    return REGISTRY.get_sample_value("gateway_routing_price_guard_total", {"from_model": "mock-cheap", "to_model": "mock-strong"}) or 0.0


def test_an_easy_question_goes_to_the_strong_model_when_the_cheap_one_costs_more(make_client, inverted):
    c = make_client(**inverted, ROUTING_ENGINE="tiered")
    before = guard_count()
    r = post(c)
    assert r.status_code == 200 and r.headers["x-model-used"] == "mock-strong" and r.headers["x-routing-decision"] == "rules:easy:auto"
    assert guard_count() == before + 1
    assert post(c, HARD).headers["x-model-used"] == "mock-strong" and guard_count() == before + 1        # a hard question never counts as a redirect


def test_the_old_behaviour_comes_back_with_the_environment_switch(make_client, inverted):
    c = make_client(**inverted, ROUTING_ENGINE="tiered", ROUTING_REQUIRE_SAVING="false")
    before = guard_count()
    assert post(c).headers["x-model-used"] == "mock-cheap" and guard_count() == before


def test_the_shipped_prices_are_untouched_the_cheap_mock_model_really_is_cheaper(make_client):
    c = make_client(ROUTING_ENGINE="tiered")
    before = guard_count()
    assert post(c).headers["x-model-used"] == "mock-cheap" and guard_count() == before


def test_a_client_that_names_the_model_gets_that_model(make_client, inverted):
    c = make_client(**inverted, ROUTING_ENGINE="tiered")
    assert post(c, model="mock-cheap").headers["x-model-used"] == "mock-cheap"


def test_the_scored_engine_reaches_the_same_answer_by_its_own_utility(make_client, inverted):
    c = make_client(**inverted, ROUTING_ENGINE="scored")
    before = guard_count()
    assert post(c).headers["x-model-used"] == "mock-strong" and guard_count() == before                 # not the guard: the cost term of the utility


def test_the_dry_run_explains_the_redirect_and_lists_the_price_inversions(make_client, inverted):
    c = make_client(**inverted, ROUTING_ENGINE="tiered")
    out = c.post("/v1/routing/explain", json={"messages": [{"role": "user", "content": EASY}]}, headers={"X-Team-Id": "team-a"}).json()
    assert out["decision"]["model"] == "mock-strong" and out["decision"]["price_guard"]["replaced"] == "mock-cheap"
    assert "price guard" in out["decision"]["reason"]
    assert [(i["cheap_model"], i["strong_model"]) for i in out["price_inversions"]] == [("mock-cheap", "mock-strong")]


def test_startup_says_so_when_a_cheap_model_is_not_cheaper_and_stays_quiet_otherwise(make_client, inverted):
    seen = []

    class Grab(logging.Handler):
        def emit(self, record):
            seen.append(record)

    logger, handler = logging.getLogger("gateway.routing"), Grab()
    logger.addHandler(handler)
    try:
        make_client(**inverted, ROUTING_ENGINE="tiered")
        warned = [r for r in seen if r.getMessage() == "routing_price_inversion"]
        assert len(warned) == 1 and warned[0].levelno == logging.WARNING
        fields = warned[0].fields
        assert (fields["cheap_model"], fields["strong_model"], fields["engine"], fields["require_saving"]) == ("mock-cheap", "mock-strong", "tiered", True)
        seen.clear()
        make_client(**inverted, ROUTING_ENGINE="tiered", ROUTING_REQUIRE_SAVING="false")
        (unguarded,) = [r for r in seen if r.getMessage() == "routing_price_inversion"]
        assert unguarded.fields["require_saving"] is False             # the warning also says whether the guard is protecting the requests
        seen.clear()
        make_client(ROUTING_ENGINE="tiered")
        assert not [r for r in seen if r.getMessage() == "routing_price_inversion"]
    finally:
        logger.removeHandler(handler)
