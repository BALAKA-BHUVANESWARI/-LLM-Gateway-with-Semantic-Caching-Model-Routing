"""Offline checks of the monitoring configuration: the dashboard cannot reference metrics that do not exist."""
import json
import re
from pathlib import Path

import yaml
from prometheus_client import REGISTRY, generate_latest

import app.metrics  # noqa: F401  (registers every metric)

DASHBOARD = Path("dashboards/grafana/dashboards/llm-gateway.json")


def dashboard():
    return json.loads(DASHBOARD.read_text(encoding="utf-8"))


def exprs():
    return [t["expr"] for p in dashboard()["panels"] for t in p.get("targets", [])]


def registered_names():
    names = set()
    for line in generate_latest(REGISTRY).decode().splitlines():
        if line.startswith("# TYPE "):
            _, _, name, kind = line.split()
            names.add(name)
            if kind == "histogram":
                names |= {f"{name}_bucket", f"{name}_sum", f"{name}_count"}
            if kind == "counter":
                names.add(name.removesuffix("_total"))
    return names


def test_every_gateway_metric_in_the_dashboard_exists():
    referenced = {m for e in exprs() for m in re.findall(r"\bgateway_[a-z0-9_]+", e)}
    assert referenced, "dashboard references no gateway metrics?"
    missing = referenced - registered_names()
    assert not missing, f"dashboard queries unknown metrics: {sorted(missing)}"


def test_dashboard_covers_the_required_panels():
    titles = " | ".join(p["title"].lower() for p in dashboard()["panels"] if p["type"] != "row")
    for needle in ["total chat requests", "cache hit rate", "cache misses", "savings", "estimated provider cost", "model distribution",
                   "routing decisions", "latency", "p95", "provider failures", "retries", "circuit breaker", "budget", "rate-limit violations",
                   "false-hit"]:
        assert needle in titles, f"no panel mentioning '{needle}'"


def test_dashboard_is_provisionable():
    d = dashboard()
    assert d["uid"] == "llm-gateway" and d["title"]
    ids = [p["id"] for p in d["panels"]]
    assert len(ids) == len(set(ids))
    for p in d["panels"]:
        if p["type"] != "row":
            assert p["datasource"]["uid"] == "prometheus" and p["targets"], p["title"]
            assert all(t["datasource"]["uid"] == "prometheus" for t in p["targets"])
    ds = yaml.safe_load(Path("dashboards/grafana/provisioning/datasources/prometheus.yml").read_text())
    assert ds["datasources"][0]["uid"] == "prometheus" and ds["datasources"][0]["url"] == "http://prometheus:9090"
    prov = yaml.safe_load(Path("dashboards/grafana/provisioning/dashboards/dashboards.yml").read_text())
    assert prov["providers"][0]["options"]["path"] == "/var/lib/grafana/dashboards"


def test_no_high_cardinality_labels_in_metrics():
    text = generate_latest(REGISTRY).decode()
    for forbidden in ("prompt", "user_id", "request_id"):
        assert forbidden not in " ".join(l for l in text.splitlines() if l.startswith("# TYPE"))
    # team appears ONLY on the bounded budget gauge (configured teams, else "other")
    assert re.findall(r'^gateway_\w+\{[^}]*team=', text, re.M) == [] or all(
        l.startswith("gateway_team_budget_used_ratio") for l in re.findall(r'^gateway_\w+\{[^}]*team=.*$', text, re.M))


def test_prometheus_scrapes_the_gateway():
    cfg = yaml.safe_load(Path("dashboards/prometheus/prometheus.yml").read_text())
    jobs = {j["job_name"]: j for j in cfg["scrape_configs"]}
    assert jobs["llm-gateway"]["static_configs"][0]["targets"] == ["app:8000"] and jobs["llm-gateway"]["metrics_path"] == "/metrics"


def test_compose_services_volumes_and_health():
    c = yaml.safe_load(Path("docker-compose.yml").read_text())
    assert {"app", "redis", "prometheus", "grafana"} <= set(c["services"])
    for name, svc in c["services"].items():
        assert svc["restart"] == "unless-stopped", name
        assert all(p.startswith("127.0.0.1:") for p in svc.get("ports", [])), f"{name} publishes a port beyond localhost"
        if name != "app":                                   # the app's healthcheck lives in the Dockerfile
            assert "healthcheck" in svc, name
    assert "HEALTHCHECK" in Path("Dockerfile").read_text()
    assert {"redis-data", "prometheus-data", "grafana-data"} <= set(c["volumes"])
    assert "--appendonly yes" in c["services"]["redis"]["environment"]["REDIS_ARGS"]    # budgets must survive restarts
    assert c["services"]["grafana"]["depends_on"]["prometheus"]["condition"] == "service_healthy"
    assert c["services"]["app"]["depends_on"]["redis"]["condition"] == "service_healthy"
    for svc in ("prometheus", "grafana", "redis"):
        assert ":" in c["services"][svc]["image"] and not c["services"][svc]["image"].endswith(":latest")   # pinned


def test_no_secrets_in_compose_or_env_example():
    for f in ("docker-compose.yml", ".env.example"):
        text = Path(f).read_text()
        assert not re.search(r"(sk-[A-Za-z0-9]{10,}|gsk_[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_-]{10,})", text)
    for line in Path(".env.example").read_text().splitlines():
        if line.startswith(("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY")):
            assert line.split("=", 1)[1].strip() == ""
