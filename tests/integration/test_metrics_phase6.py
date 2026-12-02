import json

import pytest
from prometheus_client import REGISTRY

from app import metrics
from tests.conftest import BODY

URL = "/v1/chat/completions"


def sample(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_http_metrics_count_every_status_and_use_route_templates(make_client):
    c = make_client()
    ok0 = sample("gateway_http_requests_total", route=URL, status="200")
    bad0 = sample("gateway_http_requests_total", route=URL, status="400")
    c.post(URL, json=BODY)
    c.post(URL, json={**BODY, "logit_bias": {}})                           # rejected request is counted too
    c.get("/health")
    c.get("/does/not/exist/123")                                         # arbitrary paths must not become label values
    assert sample("gateway_http_requests_total", route=URL, status="200") == ok0 + 1
    assert sample("gateway_http_requests_total", route=URL, status="400") == bad0 + 1
    assert sample("gateway_http_requests_total", route="unmatched", status="404") >= 1
    assert "/does/not/exist" not in c.get("/metrics").text
    assert sample("gateway_http_request_duration_seconds_count", route=URL) >= 2


def test_scraping_metrics_does_not_count_itself(make_client):
    c = make_client()
    before = c.get("/metrics").text
    c.get("/metrics")
    assert 'route="/metrics"' not in before and 'route="/metrics"' not in c.get("/metrics").text


def test_routing_savings_are_counterfactual_versus_default_model(make_client):
    c = make_client(DEFAULT_MODEL="mock-strong")
    before = sample("gateway_routing_savings_usd_total", simulated="true")
    r = c.post(URL, json={"messages": BODY["messages"]})                   # auto-routed easy -> mock-cheap
    assert r.headers["x-model-used"] == "mock-cheap"
    assert sample("gateway_routing_savings_usd_total", simulated="true") > before
    mid = sample("gateway_routing_savings_usd_total", simulated="true")
    c.post(URL, json={**BODY, "model": "mock-cheap"})                      # client-chosen model: no routing saving claimed
    assert sample("gateway_routing_savings_usd_total", simulated="true") == mid


def test_eval_gauges_load_from_summary_and_missing_file_is_fine(tmp_path):
    assert metrics.load_eval_gauges(tmp_path / "nope.json") is False
    summary = {"simulated": True, "cold": {
        "baseline": {"cost_usd": 10.0, "hit_rate": None},
        "cache_only": {"cost_usd": 8.0, "hit_rate": 0.25, "false_hit_rate": 0.1},
        "router_only": {"cost_usd": 5.0, "hit_rate": 0.0, "false_hit_rate": None},
        "cache_router": {"cost_usd": 4.0, "hit_rate": 0.25, "false_hit_rate": None}}}
    p = tmp_path / "summary.json"
    p.write_text(json.dumps(summary))
    assert metrics.load_eval_gauges(p) is True
    assert sample("gateway_eval_cost_saved_percent", mode="cache_only", simulated="true") == pytest.approx(20.0)
    assert sample("gateway_eval_cost_saved_percent", mode="cache_router", simulated="true") == pytest.approx(60.0)
    assert sample("gateway_eval_false_hit_rate", mode="cache_only", simulated="true") == pytest.approx(0.1)
    assert sample("gateway_eval_cache_hit_rate", mode="cache_router", simulated="true") == pytest.approx(0.25)


def test_the_committed_evaluation_summary_loads():
    assert metrics.load_eval_gauges("eval/reports/summary.json") is True
