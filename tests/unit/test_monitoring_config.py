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


# ---- Phase 11: answer quality and cache precision --------------------------------------------------------------------
def metric_labels():
    """Metric name -> the label names it really has, read from the registered collectors."""
    out = {}
    for obj in vars(app.metrics).values():
        name, labels, kind = getattr(obj, "_name", None), getattr(obj, "_labelnames", None), getattr(obj, "_type", None)
        if name is None or labels is None:
            continue
        names = {name} | ({name + "_total"} if kind == "counter" else set()) | ({name + s for s in ("_bucket", "_sum", "_count")} if kind == "histogram" else set())
        for n in names:
            out[n] = set(labels) | ({"le"} if kind == "histogram" else set())
    return out


def test_dashboard_queries_only_use_labels_the_metrics_really_have():
    labels = metric_labels()
    for panel in dashboard()["panels"]:
        for t in panel.get("targets", []):
            expr = t["expr"]
            known = set().union(*(labels.get(m, set()) for m in re.findall(r"\bgateway_[a-z0-9_]+", expr)))
            for group in re.findall(r"\b(?:by|without)\s*\(([^)]*)\)", expr):
                wanted = {g.strip() for g in group.split(",") if g.strip()}
                assert wanted <= known, f"{panel['title']!r}: groups by {sorted(wanted - known)}, which no metric in the query has"
            for metric, matchers in re.findall(r"\b(gateway_[a-z0-9_]+)\{([^}]*)\}", expr):
                used = set(re.findall(r"([a-z_]+)\s*(?:=~|!~|!=|=)", matchers))
                assert used <= labels.get(metric, set()), f"{panel['title']!r}: {metric} has no label {sorted(used - labels.get(metric, set()))}"


def test_the_quality_row_is_there_and_covers_judging_cache_precision_and_the_budget():
    d = dashboard()
    row = next(p for p in d["panels"] if p["type"] == "row" and "Phase 11" in p["title"])
    titles = " | ".join(p["title"].lower() for p in d["panels"] if p["type"] != "row" and p["gridPos"]["y"] > row["gridPos"]["y"])
    for needle in ("answers judged", "judged adequate", "cache hits audited", "cache precision", "judge tokens", "judge budget",
                   "adequate share by model", "similarity band", "routing engine's quality", "judge jobs", "average judge score"):
        assert needle in titles, f"no quality panel mentioning '{needle}'"
    quality_exprs = " ".join(t["expr"] for p in d["panels"] if p["type"] != "row" and p["gridPos"]["y"] > row["gridPos"]["y"] for t in p["targets"])
    for metric in ("gateway_quality_judgements_total", "gateway_quality_adequate_total", "gateway_cache_audit_total",
                   "gateway_quality_judge_tokens_total", "gateway_quality_budget_used_ratio", "gateway_routing_model_quality"):
        assert metric in quality_exprs


def test_the_quality_metrics_never_carry_text_teams_or_keys_as_labels():
    labels = metric_labels()
    for name, names in labels.items():
        if "quality" in name or "cache_audit" in name:
            assert names <= {"kind", "outcome", "model", "complexity", "adequate", "band", "verdict", "simulated", "le"}, (name, names)


def test_compose_passes_the_quality_settings_through_but_never_switches_them_on():
    env = yaml.safe_load(Path("docker-compose.yml").read_text())["services"]["app"]["environment"]
    names = {k for k in env if k.startswith("QUALITY_")}
    assert {"QUALITY_ENABLED", "QUALITY_JUDGE_MODEL", "QUALITY_SAMPLE_RATE", "QUALITY_CACHE_AUDIT_RATE",
            "QUALITY_MAX_JUDGE_TOKENS_PER_DAY", "QUALITY_TEAMS"} <= names
    assert all(env[k].endswith(":-}") for k in names), "an unset quality variable must stay empty so config/quality.yaml (off) decides"
    assert not [l for l in Path(".env.example").read_text().splitlines() if l.startswith("QUALITY_")]   # only commented examples


# ---- the cache-hit verifier row ---------------------------------------------------------------------------------------
def test_the_verifier_row_is_there_and_reads_the_verifier_metrics():
    d = dashboard()
    row = next(p for p in d["panels"] if p["type"] == "row" and "verifier" in p["title"].lower())
    below = [p for p in d["panels"] if p["type"] != "row" and p["gridPos"]["y"] > row["gridPos"]["y"]]
    titles = " | ".join(p["title"].lower() for p in below)
    for needle in ("candidates checked", "turned away", "failed or timed out", "without question text", "verifier results", "time per check"):
        assert needle in titles, f"no verifier panel mentioning '{needle}'"
    text = " ".join(t["expr"] for p in below for t in p["targets"])
    for metric in ("gateway_cache_verifier_checks_total", "gateway_cache_verifier_seconds_bucket"):
        assert metric in text


def test_the_verifier_metrics_have_only_bounded_labels_and_never_carry_text():
    labels = {name: names for name, names in metric_labels().items() if "cache_verifier" in name}
    assert set(labels) >= {"gateway_cache_verifier_checks_total", "gateway_cache_verifier_seconds_bucket", "gateway_cache_verifier_score_bucket"}
    for name, names in labels.items():
        assert names <= {"result", "le"}, (name, names)
