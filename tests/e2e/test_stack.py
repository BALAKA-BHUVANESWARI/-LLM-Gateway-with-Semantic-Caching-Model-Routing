"""Checks the RUNNING docker compose stack.  Start it first:  docker compose up --build -d
Skipped automatically when the stack is not reachable."""
import json
import os
import re
from pathlib import Path

import httpx
import pytest

APP = os.environ.get("STACK_APP_URL", "http://127.0.0.1:8000")
PROM = os.environ.get("STACK_PROM_URL", "http://127.0.0.1:9090")
GRAFANA = os.environ.get("STACK_GRAFANA_URL", "http://127.0.0.1:3000")
AUTH = ("admin", os.environ.get("GRAFANA_ADMIN_PASSWORD", "admin"))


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
                   headers={"X-Team-Id": "e2e"}, timeout=10).raise_for_status()
    import time
    time.sleep(7)                                                      # > one 5 s scrape interval
    r = httpx.get(f"{PROM}/api/v1/query", params={"query": 'sum(gateway_http_requests_total{route="/v1/chat/completions",status="200"})'}, timeout=10).json()
    assert r["status"] == "success" and r["data"]["result"] and float(r["data"]["result"][0]["value"][1]) >= 3


def test_app_metrics_endpoint_has_the_documented_families():
    text = httpx.get(f"{APP}/metrics", timeout=10).text
    for fam in ("gateway_cache_requests_total", "gateway_routing_decisions_total", "gateway_circuit_breaker_state",
                "gateway_rate_limit_violations_total", "gateway_http_request_duration_seconds"):
        assert re.search(rf"^# TYPE {fam}", text, re.M), fam
