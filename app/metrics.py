"""Prometheus metrics. Labels are bounded (provider/model come from pricing.yaml);
team IDs and prompts are deliberately NOT used as labels.

Several workers (python -m app.serve): the launcher sets PROMETHEUS_MULTIPROC_DIR before the first worker imports prometheus_client, which
then keeps every worker's numbers in files, and `render()` below adds them up for /metrics. Counters and histograms are totals and simply
add up. A gauge is one worker's view, so each one says how the views are combined: `livemax` is the largest value among the workers that
are still running (what the dashboard's `max by (...)` queries took across instances anyway), `livesum` is their sum. No gauge may
leave it out: the default would report one series per worker, each with a `pid` label that changes whenever a worker is replaced."""
import os
from pathlib import Path

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest, multiprocess

REQUESTS = Counter(
    "gateway_requests_total", "Chat requests that reached a provider", ["provider", "model", "status"]
)
LLM_LATENCY = Histogram(
    "gateway_llm_latency_seconds", "Provider call latency", ["provider", "model"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
)
TOKENS = Counter("gateway_tokens_total", "Tokens used", ["model", "direction"])
COST_USD = Counter(
    "gateway_estimated_cost_usd_total", "Estimated cost in USD (not actual billing)", ["model", "simulated"]
)
PROVIDER_ERRORS = Counter("gateway_provider_errors_total", "Provider failures", ["provider", "kind"])

# ---- caching (Phase 2) ----
CACHE_RESULTS = Counter(
    "gateway_cache_requests_total", "Requests by cache outcome", ["result"]
)  # hit_exact | hit_semantic | miss | bypass | ineligible
CACHE_INELIGIBLE = Counter("gateway_cache_ineligible_total", "Why requests skipped the cache", ["reason"])
CACHE_LATENCY = Histogram(
    "gateway_cache_latency_seconds", "Cache lookup latency", ["layer"],
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1),
)
CACHE_SAVINGS_USD = Counter(
    "gateway_cache_savings_usd_total", "Estimated cost avoided by cache hits", ["simulated"]
)
CACHE_TOKENS_SAVED = Counter("gateway_cache_tokens_saved_total", "Tokens not re-generated", ["direction"])
SEMANTIC_SIMILARITY = Histogram(
    "gateway_semantic_similarity", "Cosine similarity of the nearest cached neighbour",
    buckets=(0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.92, 0.95, 0.97, 0.99, 1.0),
)
SEMANTIC_REJECTED = Counter(
    "gateway_semantic_rejected_total", "Nearest neighbours rejected", ["reason"]
)  # below_threshold | guard_mismatch | expired | verifier_rejected | verifier_unavailable
CACHE_ERRORS = Counter("gateway_cache_errors_total", "Cache backend errors (fail-open)", ["op"])

# ---- verification of semantic hits (second stage; only while CACHE_VERIFIER_ENABLED=true) ----
VERIFIER_CHECKS = Counter(
    "gateway_cache_verifier_checks_total", "Semantic cache candidates the verifier looked at", ["result"]
)  # accepted | rejected | error | timeout | unverifiable (cached entry without its question text)
VERIFIER_SECONDS = Histogram(
    "gateway_cache_verifier_seconds", "Time spent verifying one candidate (queue time included)",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 1.0),
)
VERIFIER_SCORE = Histogram(
    "gateway_cache_verifier_score", "The verifier's probability that a candidate asks the same question",
    buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0),
)

# ---- routing (Phase 3) ----
ROUTING_DECISIONS = Counter(
    "gateway_routing_decisions_total", "Routing decisions", ["source", "classifier", "complexity", "tier"]
)
CLASSIFIER_LATENCY = Histogram(
    "gateway_classifier_latency_seconds", "Query classification overhead", ["classifier"],
    buckets=(0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.005, 0.01, 0.05),
)

# ---- advanced routing (Phase 9): what the decision engine currently believes about each model ----
ROUTING_POLICY_DECISIONS = Counter(
    "gateway_routing_policy_decisions_total", "Scored-engine routing decisions", ["policy", "model"]
)
ROUTING_PRICE_GUARD = Counter(
    "gateway_routing_price_guard_total",
    "Easy questions answered by a strong-tier model because the cheap-tier pick was not expected to cost less", ["from_model", "to_model"],
)
ROUTING_MODEL_LATENCY_MS = Gauge(
    "gateway_routing_model_latency_ms", "Median latency of recent requests per model, as seen by the routing engine", ["model"],
    multiprocess_mode="livemax",
)
ROUTING_MODEL_ERROR_RATE = Gauge(
    "gateway_routing_model_error_rate", "Recent, time-decayed failure rate per model, as seen by the routing engine", ["model"],
    multiprocess_mode="livemax",
)


ROUTING_MODEL_QUALITY = Gauge(
    "gateway_routing_model_quality",
    "Share of good-enough answers the routing engine expects per model and complexity (prior blended with judge measurements)",
    ["model", "complexity"],
    multiprocess_mode="livemax",
)


def record_model_stats(model: str, stats) -> None:
    """Publish the routing engine's current view of one model (labels are bounded: models come from pricing.yaml)."""
    latency = stats.median_latency(model)
    if latency is not None:
        ROUTING_MODEL_LATENCY_MS.labels(model).set(latency)
    ROUTING_MODEL_ERROR_RATE.labels(model).set(stats.error_rate(model))
    for complexity in ("easy", "hard"):
        ROUTING_MODEL_QUALITY.labels(model, complexity).set(stats.estimate(model, complexity).quality)


# ---- reliability & usage controls (Phase 5) ----
RETRIES = Counter("gateway_provider_retries_total", "Provider retries", ["provider", "kind"])
FALLBACKS = Counter("gateway_fallbacks_total", "Fallbacks to another model after a provider failure", ["from_model", "to_model"])
CIRCUIT_STATE = Gauge("gateway_circuit_breaker_state", "0=closed 1=half_open 2=open", ["provider"], multiprocess_mode="livemax")
RATE_LIMITED = Counter("gateway_rate_limit_violations_total", "Requests rejected by team rate limits", ["kind"])  # requests | tokens
BUDGET_REJECTIONS = Counter("gateway_budget_rejections_total", "Requests rejected because the team budget is exhausted")
BUDGET_WARNINGS = Counter("gateway_budget_warnings_total", "Budget warning thresholds crossed", ["threshold"])
BUDGET_USED_RATIO = Gauge("gateway_team_budget_used_ratio", "Monthly budget used (configured teams only)", ["team"], multiprocess_mode="livemax")
LIMITS_ERRORS = Counter("gateway_limits_errors_total", "Limits backend errors (fail-open)", ["op"])

# ---- security (Phase 10). Labels are fixed vocabularies: no team, key or address ever becomes a label. ----
AUTH_REQUESTS = Counter(
    "gateway_auth_requests_total", "Authentication outcomes (only while AUTH_MODE=required)", ["result"]
)  # ok | missing | invalid | revoked | expired | locked | unavailable
AUTH_LOCKOUTS = Counter("gateway_auth_lockouts_total", "Client addresses locked out after repeated failed authentication")
ACCESS_DENIED = Counter(
    "gateway_access_denied_total", "Authenticated requests refused by access control or request limits", ["reason"]
)  # scope | team_mismatch | model | unknown_team | streaming | tools | max_tokens | request_limit | too_large | auth_disabled
AUDIT_EVENTS = Counter("gateway_audit_events_total", "Audit events recorded", ["type", "outcome"])
AUDIT_FAILURES = Counter("gateway_audit_write_failures_total", "Audit events a sink failed to store (fail-open)", ["sink"])
AUDIT_SUPPRESSED = Counter(
    "gateway_audit_suppressed_total", "Repeated failure events folded into one (audit flood protection)", ["type"]
)

# ---- answer quality (Phase 11). Labels are fixed vocabularies or model names from pricing.yaml: never text, teams or keys. ----
QUALITY_JUDGEMENTS = Counter(
    "gateway_quality_judgements_total", "Judge jobs by purpose and outcome", ["kind", "outcome"]
)  # kind: response | cache_hit ; outcome: scored | failed | budget | skipped | dropped
QUALITY_SCORE = Histogram(
    "gateway_quality_judge_score", "The judge's mean 1-5 score of sampled routed answers", ["model", "complexity"],
    buckets=(1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5),
)
QUALITY_ADEQUATE = Counter(
    "gateway_quality_adequate_total", "Sampled routed answers by the judge's verdict (correct and relevant, or not)",
    ["model", "complexity", "adequate"],
)
CACHE_AUDIT = Counter(
    "gateway_cache_audit_total", "Audited semantic cache hits: was the cached answer adequate for the new question?", ["band", "verdict"]
)  # band: similarity band (<0.92 ... >=0.98) ; verdict: adequate | inadequate
JUDGE_TOKENS = Counter("gateway_quality_judge_tokens_total", "Tokens spent on judge calls")
JUDGE_COST_USD = Counter("gateway_quality_judge_cost_usd_total", "Estimated cost of judge calls (not actual billing)", ["simulated"])
QUALITY_QUEUE_DEPTH = Gauge("gateway_quality_queue_depth", "Judge jobs waiting", multiprocess_mode="livesum")
QUALITY_BUDGET_USED = Gauge("gateway_quality_budget_used_ratio", "Share of the rolling judge-token budget used", multiprocess_mode="livemax")

# ---- HTTP level, routing savings, last evaluation (Phase 6) ----
HTTP_REQUESTS = Counter("gateway_http_requests_total", "HTTP requests handled", ["route", "status"])
HTTP_LATENCY = Histogram(
    "gateway_http_request_duration_seconds", "End-to-end request latency (cache + routing + provider + limits)", ["route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)
ROUTING_SAVINGS_USD = Counter(
    "gateway_routing_savings_usd_total",
    "Counterfactual saving of routing: cost of DEFAULT_MODEL for the same tokens minus the cost of the routed model", ["simulated"],
)
# Static gauges describing the most recent offline evaluation run (eval/reports/summary.json), not live traffic.
EVAL_FALSE_HIT_RATE = Gauge("gateway_eval_false_hit_rate", "False semantic hits / semantic hits in the last evaluation run", ["mode", "simulated"],
                            multiprocess_mode="livemax")
EVAL_CACHE_HIT_RATE = Gauge("gateway_eval_cache_hit_rate", "Cache hit rate in the last evaluation run (cold pass)", ["mode", "simulated"],
                            multiprocess_mode="livemax")
EVAL_COST_SAVED_PCT = Gauge("gateway_eval_cost_saved_percent", "Cost saved vs baseline in the last evaluation run (cold pass)", ["mode", "simulated"],
                            multiprocess_mode="livemax")


def load_eval_gauges(path) -> bool:
    """Expose the last evaluation run's headline numbers so a dashboard can show them. Returns False if no run exists."""
    import json
    from pathlib import Path

    p = Path(path)
    if not p.exists():
        return False
    s = json.loads(p.read_text(encoding="utf-8"))
    sim = str(bool(s.get("simulated"))).lower()
    base = s["cold"]["baseline"]["cost_usd"]
    for mode, c in s["cold"].items():
        if c.get("hit_rate") is not None and mode in ("cache_only", "cache_router"):
            EVAL_CACHE_HIT_RATE.labels(mode, sim).set(c["hit_rate"])
            if c.get("false_hit_rate") is not None:
                EVAL_FALSE_HIT_RATE.labels(mode, sim).set(c["false_hit_rate"])
        if mode != "baseline" and base > 0:
            EVAL_COST_SAVED_PCT.labels(mode, sim).set(100 * (base - c["cost_usd"]) / base)
    return True


# ---- the text /metrics serves ---------------------------------------------------------------------------------------
def multiprocess_dir() -> str | None:
    """The directory of prometheus_client's multiprocess mode, or None in the normal mode (one process, metrics in memory). The library
    reads these variables once, when it is first imported: the launcher sets one before it starts the first worker."""
    return os.environ.get("PROMETHEUS_MULTIPROC_DIR") or os.environ.get("prometheus_multiproc_dir") or None


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)                       # signal 0 sends nothing, it only checks that the process exists (POSIX; on Windows it is a different signal)
    except ProcessLookupError:
        return False
    except PermissionError:                   # it exists, and belongs to somebody else
        return True
    return True


def forget_dead_workers(directory: str, is_running=_is_running) -> list[int]:
    """Delete the 'live' gauge files of workers that no longer exist; returns their process ids.

    prometheus_client keeps a gauge file per worker and drops it only when told that the worker died (`mark_process_dead`), which uvicorn's
    supervisor never does: the values of a worker that was killed would be reported as current for as long as the container runs (an
    open circuit breaker that nobody still sees, for one). Counters and histograms stay, they are totals."""
    gone: set[int] = set()
    for path in Path(directory).glob("gauge_live*_*.db"):
        try:
            pid = int(path.stem.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if not is_running(pid):
            multiprocess.mark_process_dead(pid, directory)
            gone.add(pid)
    return sorted(gone)


def render() -> bytes:
    """What Prometheus scrapes. One process: its own registry. Several workers: all of them added up."""
    directory = multiprocess_dir()
    if directory is None:
        return generate_latest()
    if os.name == "posix":
        forget_dead_workers(directory)
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry, path=directory)
    return generate_latest(registry)
