"""Checks the RUNNING docker compose stack.  Start it first:  docker compose up --build -d
Skipped automatically when the stack is not reachable."""
import json
import os
import re
from pathlib import Path

import httpx
import pytest

APP = os.environ.get("STACK_APP_URL", "http://127.0.0.1:8010")
PROM = os.environ.get("STACK_PROM_URL", "http://127.0.0.1:9090")
GRAFANA = os.environ.get("STACK_GRAFANA_URL", "http://127.0.0.1:3000")
AUTH = ("admin", os.environ.get("GRAFANA_ADMIN_PASSWORD", "admin"))
API_KEY = os.environ.get("GATEWAY_API_KEY")          # a gateway key, needed only when the stack runs with AUTH_MODE=required
METRICS_TOKEN = os.environ.get("METRICS_TOKEN")      # needed only when the stack sets METRICS_TOKEN


def app_headers() -> dict:
    """With a key the team comes from the key; without one (AUTH_MODE=off) it comes from X-Team-Id."""
    return {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {"X-Team-Id": "e2e"}


@pytest.fixture(scope="module", autouse=True)
def _stack_up():
    try:
        for url in (f"{APP}/health", f"{PROM}/-/healthy", f"{GRAFANA}/api/health"):
            httpx.get(url, timeout=3).raise_for_status()
    except Exception:
        pytest.skip("docker compose stack is not running")


def test_prometheus_is_scraping_the_gateway():
    targets = httpx.get(f"{PROM}/api/v1/targets", timeout=10).json()["data"]["activeTargets"]
    gw = [t for t in targets if t["labels"]["job"] == "llm-gateway"]
    assert gw and all(t["health"] == "up" for t in gw), gw


def test_grafana_datasource_and_dashboard_are_provisioned():
    ds = httpx.get(f"{GRAFANA}/api/datasources", auth=AUTH, timeout=10).json()
    assert any(d["uid"] == "prometheus" and d["type"] == "prometheus" for d in ds)
    health = httpx.get(f"{GRAFANA}/api/datasources/uid/prometheus/health", auth=AUTH, timeout=15).json()
    assert health["status"] == "OK", health
    found = httpx.get(f"{GRAFANA}/api/search", params={"query": "LLM Gateway"}, auth=AUTH, timeout=10).json()
    assert any(d["uid"] == "llm-gateway" for d in found)


def test_every_dashboard_query_is_valid_promql():
    dash = json.loads(Path("dashboards/grafana/dashboards/llm-gateway.json").read_text())
    bad = []
    for panel in dash["panels"]:
        for t in panel.get("targets", []):
            expr = t["expr"].replace("$__rate_interval", "1m").replace("$__range", "10m")
            r = httpx.get(f"{PROM}/api/v1/query", params={"query": expr}, timeout=15).json()
            if r["status"] != "success":
                bad.append((panel["title"], r.get("error")))
    assert not bad, bad


def test_gateway_metrics_reach_prometheus_after_traffic():
    for i in range(3):
        httpx.post(f"{APP}/v1/chat/completions", json={"model": "mock-cheap", "temperature": 0, "messages": [{"role": "user", "content": f"What is {i} plus {i}?"}]},
                   headers=app_headers(), timeout=10).raise_for_status()
    import time
    time.sleep(7)                                                      # > one 5 s scrape interval
    r = httpx.get(f"{PROM}/api/v1/query", params={"query": 'sum(gateway_http_requests_total{route="/v1/chat/completions",status="200"})'}, timeout=10).json()
    assert r["status"] == "success" and r["data"]["result"] and float(r["data"]["result"][0]["value"][1]) >= 3


def test_app_metrics_endpoint_has_the_documented_families():
    text = httpx.get(f"{APP}/metrics", headers={"Authorization": f"Bearer {METRICS_TOKEN}"} if METRICS_TOKEN else {}, timeout=10).text
    for fam in ("gateway_cache_requests_total", "gateway_routing_decisions_total", "gateway_circuit_breaker_state",
                "gateway_rate_limit_violations_total", "gateway_http_request_duration_seconds",
                "gateway_auth_requests_total", "gateway_access_denied_total", "gateway_audit_events_total"):
        assert re.search(rf"^# TYPE {fam}", text, re.M), fam


def test_security_headers_and_a_request_id_are_on_every_response():
    r = httpx.get(f"{APP}/health", headers={"X-Request-ID": "e2e-trace-0123456789"}, timeout=10)
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "DENY"
    assert r.headers["x-request-id"] == "e2e-trace-0123456789"
    assert httpx.get(f"{APP}/health", timeout=10).headers["x-request-id"]                       # one is made up when the caller sends none


def test_a_stack_that_requires_keys_refuses_anonymous_calls():
    anonymous = httpx.get(f"{APP}/v1/whoami", timeout=10)
    if anonymous.status_code == 200 and anonymous.json().get("auth") == "off":
        pytest.skip("the stack runs with AUTH_MODE=off (the default); set AUTH_MODE=required to check this")
    assert anonymous.status_code == 401 and anonymous.headers["www-authenticate"] == "Bearer"
    assert anonymous.json()["error"]["code"] == "missing_api_key"
    assert httpx.post(f"{APP}/v1/chat/completions", json={"model": "mock-cheap", "messages": [{"role": "user", "content": "hi"}]},
                      headers={"X-Team-Id": "anyone"}, timeout=10).status_code == 401           # naming a team is not credentials
    assert httpx.get(f"{APP}/v1/keys", timeout=10).status_code == 401
    assert httpx.delete(f"{APP}/v1/cache?all=true", timeout=10).status_code == 401
    assert httpx.get(f"{APP}/health", timeout=10).status_code == 200                             # liveness stays public for the healthcheck
    if API_KEY:
        assert httpx.get(f"{APP}/v1/whoami", headers=app_headers(), timeout=10).json()["auth"] == "required"
