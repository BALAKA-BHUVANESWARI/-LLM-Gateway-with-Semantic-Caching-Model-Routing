"""Prometheus metrics. Labels are bounded (provider/model come from pricing.yaml);
team IDs and prompts are deliberately NOT used as labels."""
from prometheus_client import Counter, Histogram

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
