"""The scored routing decision engine.

For one request it takes the models that are allowed, configured and healthy, estimates for each (from prior beliefs
blended with measured history, see stats.py) the quality, cost, latency and failure rate to expect, drops those that
violate the policy's hard constraints, and ranks the rest by utility:

    utility = w_quality * quality
            - w_cost * s(cost / cost_scale)
            - w_latency * s(latency / latency_scale)
            - w_availability * min(1, (recent_error_rate / 0.5)^2)          with s(x) = x / (1 + x)

s() squashes any positive value into 0..1, so one expensive or slow outlier cannot dominate and no normalisation across
candidates is needed (a single candidate still gets a sensible score). Expected cost uses the model's *measured* average
output length, not just its list price: a reasoning model that burns 1,500 hidden tokens per answer is not as cheap as its
price per token suggests.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..config import ModelInfo
from ..errors import GatewayError
from .policy import ResolvedPolicy
from .stats import Estimate, StatsRegistry

ERROR_SATURATION = 0.5     # a recent failure rate at or above this gets the full availability penalty
CONSTRAINT_ORDER = (("max_latency_ms", "max_cost_usd"), ("max_error_rate",), ("min_quality",))   # relaxed in this order


def saturate(x: float) -> float:
    return x / (1.0 + x) if x > 0 else 0.0


def expected_output_tokens(est: Estimate, max_tokens: int | None) -> float:
    """The answer length to expect: the profile's prior blended with measured history, never more than the request allows."""
    return min(est.out_tokens, float(max_tokens)) if max_tokens else est.out_tokens


def expected_cost_usd(info: ModelInfo, input_tokens: int, out_tokens: float) -> float:
    """What one request is expected to cost on a model: its real prices times the tokens in and the tokens expected out. Both engines use
    this, so "cheaper" means the same thing everywhere."""
    return (input_tokens * info.input_per_1m + out_tokens * info.output_per_1m) / 1_000_000


@dataclass
class Candidate:
    model: str
    tier: str
    provider: str
    estimate: Estimate           # for the request's complexity
    out_tokens: float            # expected output tokens, capped by the request's max_tokens
    cost_usd: float              # expected cost of this request
    quality: float               # expected quality used in the utility (blended by P(hard))
    terms: dict[str, float]      # signed contribution of each factor to the utility
    utility: float
    violations: dict[str, str] = field(default_factory=dict)   # constraint -> why it failed

    def row(self, policy: ResolvedPolicy) -> dict:
        e = self.estimate
        return {
            "model": self.model, "tier": self.tier, "provider": self.provider,
            "utility": round(self.utility, 4), "terms": {k: round(v, 4) for k, v in self.terms.items()},
            "expected": {"quality": round(self.quality, 3), "cost_usd": round(self.cost_usd, 8),
                         "latency_ms": round(e.latency(policy.latency_stat), 1), "output_tokens": round(self.out_tokens, 1),
                         "error_rate": round(e.error_rate, 4)},
            "evidence": {"measured_requests": e.n, **e.sources},
            "violations": self.violations,
        }


@dataclass
class Ranking:
    policy: ResolvedPolicy
    complexity: str
    p_hard: float
    ranked: list[Candidate]          # models that may be chosen, best first
    rejected: list[Candidate]        # models that violate a constraint
    relaxed: list[str]               # constraints that had to be ignored because nothing satisfied them

    @property
    def best(self) -> Candidate:
        return self.ranked[0]


class DecisionEngine:
    def __init__(self, stats: StatsRegistry) -> None:
        self.stats = stats

    def rank(
        self, pool: list[tuple[str, ModelInfo]], *, complexity: str, p_hard: float, input_tokens: int,
        max_tokens: int | None, policy: ResolvedPolicy,
    ) -> Ranking:
        if not pool:
            raise GatewayError(503, "no_routable_model", "No configured model is available for this team")
        scored = [self._score(name, info, complexity, p_hard, input_tokens, max_tokens, policy) for name, info in pool]
        eligible = [c for c in scored if not c.violations]
        relaxed: list[str] = []
        if not eligible:
            if policy.strict:
                why = "; ".join(f"{c.model}: {', '.join(c.violations.values())}" for c in scored)
                raise GatewayError(503, "no_model_meets_policy",
                                   f"No model satisfies routing policy '{policy.name}' ({why})")
            for group in CONSTRAINT_ORDER:     # drop soft caps first, the quality floor last
                relaxed += group
                eligible = [c for c in scored if set(c.violations) <= set(relaxed)]
                if eligible:
                    break
        eligible.sort(key=lambda c: (-c.utility, c.cost_usd, c.model))
        chosen = {c.model for c in eligible}
        rejected = sorted((c for c in scored if c.model not in chosen), key=lambda c: (-c.utility, c.model))
        return Ranking(policy, complexity, p_hard, eligible, rejected, [r for r in relaxed if any(r in c.violations for c in scored)])

    def _score(self, name: str, info: ModelInfo, complexity: str, p_hard: float, input_tokens: int,
               max_tokens: int | None, policy: ResolvedPolicy) -> Candidate:
        est = self.stats.estimate(name, complexity)
        if 0.0 < p_hard < 1.0:      # an uncertain classifier: weigh the quality for both kinds of query
            quality = (1 - p_hard) * self.stats.estimate(name, "easy").quality + p_hard * self.stats.estimate(name, "hard").quality
        else:
            quality = est.quality
        out_tokens = expected_output_tokens(est, max_tokens)
        cost = expected_cost_usd(info, input_tokens, out_tokens)
        latency = est.latency(policy.latency_stat)
        terms = {
            "quality": policy.w_quality * quality,
            "cost": -policy.w_cost * saturate(cost / policy.cost_scale_usd),
            "latency": -policy.w_latency * saturate(latency / policy.latency_scale_ms),
            "availability": -policy.w_availability * min(1.0, (est.error_rate / ERROR_SATURATION) ** 2),
        }
        violations: dict[str, str] = {}
        floor = policy.min_quality.get(complexity)
        if floor is not None and est.quality < floor:
            violations["min_quality"] = f"expected quality {est.quality:.2f} < floor {floor:.2f} for {complexity} queries"
        if policy.max_latency_ms is not None and latency > policy.max_latency_ms:
            violations["max_latency_ms"] = f"expected latency {latency:.0f} ms > {policy.max_latency_ms:.0f} ms"
        if policy.max_cost_usd is not None and cost > policy.max_cost_usd:
            violations["max_cost_usd"] = f"expected cost ${cost:.6f} > ${policy.max_cost_usd:.6f}"
        if est.error_rate >= policy.max_error_rate:
            violations["max_error_rate"] = f"recent error rate {est.error_rate:.0%} >= {policy.max_error_rate:.0%}"
        return Candidate(name, info.tier, info.provider, est, out_tokens, cost, quality, terms, sum(terms.values()), violations)
