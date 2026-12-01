"""Prometheus metrics. Labels are bounded (provider/model come from pricing.yaml);
team IDs and prompts are deliberately NOT used as labels."""
from prometheus_client import Counter, Gauge, Histogram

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
)  # below_threshold | guard_mismatch | expired
CACHE_ERRORS = Counter("gateway_cache_errors_total", "Cache backend errors (fail-open)", ["op"])

# ---- routing (Phase 3) ----
ROUTING_DECISIONS = Counter(
    "gateway_routing_decisions_total", "Routing decisions", ["source", "classifier", "complexity", "tier"]
)
CLASSIFIER_LATENCY = Histogram(
    "gateway_classifier_latency_seconds", "Query classification overhead", ["classifier"],
    buckets=(0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.005, 0.01, 0.05),
)

# ---- reliability & usage controls (Phase 5) ----
RETRIES = Counter("gateway_provider_retries_total", "Provider retries", ["provider", "kind"])
FALLBACKS = Counter("gateway_fallbacks_total", "Fallbacks to another model after a provider failure", ["from_model", "to_model"])
CIRCUIT_STATE = Gauge("gateway_circuit_breaker_state", "0=closed 1=half_open 2=open", ["provider"])
RATE_LIMITED = Counter("gateway_rate_limit_violations_total", "Requests rejected by team rate limits", ["kind"])  # requests | tokens
BUDGET_REJECTIONS = Counter("gateway_budget_rejections_total", "Requests rejected because the team budget is exhausted")
BUDGET_WARNINGS = Counter("gateway_budget_warnings_total", "Budget warning thresholds crossed", ["threshold"])
BUDGET_USED_RATIO = Gauge("gateway_team_budget_used_ratio", "Monthly budget used (configured teams only)", ["team"])
LIMITS_ERRORS = Counter("gateway_limits_errors_total", "Limits backend errors (fail-open)", ["op"])
