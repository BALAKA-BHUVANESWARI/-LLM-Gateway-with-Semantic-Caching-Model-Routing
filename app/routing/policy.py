"""Routing policies for the scored engine: built-in presets, custom policies, and inheritance between them.

A policy answers "what do we want from a model?" in two parts:
  * hard constraints (min quality, max latency, max cost, max recent error rate): a model that violates one is not chosen;
  * weights: among the models that pass, utility = w_quality*quality - w_cost*cost_term - w_latency*latency_term
    - w_availability*failure_term, and the highest utility wins.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from ..config import PolicySpec, PolicyWeights, RoutingConfig


@dataclass(frozen=True)
class ResolvedPolicy:
    name: str
    w_quality: float = 0.5
    w_cost: float = 0.5
    w_latency: float = 0.5
    w_availability: float = 1.0
    min_quality: dict = field(default_factory=lambda: {"easy": 0.7, "hard": 0.8})
    max_latency_ms: float | None = None
    max_cost_usd: float | None = None
    max_error_rate: float = 0.5
    latency_stat: str = "p50"
    cost_scale_usd: float = 0.001        # a request costing this much gets half the maximum cost penalty
    latency_scale_ms: float = 3000.0
    strict: bool = False

    def describe(self) -> dict:
        return {"name": self.name,
                "weights": {"quality": self.w_quality, "cost": self.w_cost, "latency": self.w_latency,
                            "availability": self.w_availability},
                "constraints": {"min_quality": self.min_quality, "max_latency_ms": self.max_latency_ms,
                                "max_cost_usd": self.max_cost_usd, "max_error_rate": self.max_error_rate},
                "latency_stat": self.latency_stat,
                "scales": {"cost_usd": self.cost_scale_usd, "latency_ms": self.latency_scale_ms},
                "strict": self.strict}


# Presets are plain PolicySpecs so users can read them as examples and extend them: `extends: cost`.
PRESETS: dict[str, PolicySpec] = {
    "balanced": PolicySpec(weights=PolicyWeights(quality=0.5, cost=0.5, latency=0.5, availability=1.0)),
    "cost": PolicySpec(weights=PolicyWeights(quality=0.2, cost=1.0, latency=0.15, availability=1.0)),
    "latency": PolicySpec(weights=PolicyWeights(quality=0.2, cost=0.15, latency=1.0, availability=1.0)),
    # always the best models: the easy floor is above what cheap-tier priors reach
    "quality": PolicySpec(weights=PolicyWeights(quality=1.0, cost=0.15, latency=0.1, availability=1.0),
                          min_quality={"easy": 0.94, "hard": 0.85}),
}


def _apply(base: ResolvedPolicy, spec: PolicySpec) -> ResolvedPolicy:
    w = spec.weights
    changes: dict = {}
    for attr, value in (("w_quality", w.quality), ("w_cost", w.cost), ("w_latency", w.latency),
                        ("w_availability", w.availability), ("max_latency_ms", spec.max_latency_ms),
                        ("max_cost_usd", spec.max_cost_usd), ("max_error_rate", spec.max_error_rate),
                        ("latency_stat", spec.latency_stat), ("cost_scale_usd", spec.cost_scale_usd),
                        ("latency_scale_ms", spec.latency_scale_ms), ("strict", spec.strict)):
        if value is not None:
            changes[attr] = value
    if spec.min_quality is not None:
        mq = spec.min_quality
        changes["min_quality"] = ({"easy": mq, "hard": mq} if isinstance(mq, (int, float))
                                  else {**base.min_quality, **mq})
        for k, v in changes["min_quality"].items():
            if not 0 <= v <= 1:
                raise ValueError(f"min_quality.{k}={v} must be between 0 and 1")
    return replace(base, **changes)


class PolicyCatalog:
    """Resolves policy names. Built-in presets (balanced, cost, latency, quality) can be redefined under `policies:`;
    inside a redefinition, `extends: <its own name>` means the built-in version. Bad references fail at startup."""

    def __init__(self, custom: dict[str, PolicySpec] | None = None) -> None:
        self.custom = dict(custom or {})
        self._cache: dict[str, ResolvedPolicy] = {}
        for name in {**PRESETS, **self.custom}:
            self.get(name)      # validate everything now, not on the first request

    @property
    def names(self) -> list[str]:
        return sorted({**PRESETS, **self.custom})

    def get(self, name: str) -> ResolvedPolicy:
        if name not in self._cache:
            self._cache[name] = self._resolve(name, name in self.custom, ())
        return self._cache[name]

    def _resolve(self, name: str, use_custom: bool, trail: tuple[tuple[str, bool], ...]) -> ResolvedPolicy:
        spec = self.custom.get(name) if use_custom else PRESETS.get(name)
        if spec is None:
            raise ValueError(f"unknown routing policy {name!r}; available: {self.names}")
        if (name, use_custom) in trail:
            chain = " -> ".join([n for n, _ in trail] + [name])
            raise ValueError(f"routing policies extend each other in a loop: {chain}")
        if spec.extends is None:
            parent = ResolvedPolicy(name)
        else:
            # `extends: X` inside custom X means the built-in X; otherwise a custom policy wins over a preset of that name
            parent_custom = spec.extends in self.custom and not (use_custom and spec.extends == name)
            parent = self._resolve(spec.extends, parent_custom, (*trail, (name, use_custom)))
        return replace(_apply(parent, spec), name=name)


def objective_to_policy_name(policy: str | None, objective: str | None) -> str:
    """`policy` wins; the legacy `objective` (cost | latency) names the preset of the same name."""
    return policy or objective or "balanced"
