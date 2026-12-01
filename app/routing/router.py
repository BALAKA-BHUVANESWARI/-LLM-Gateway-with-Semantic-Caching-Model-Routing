"""Model selection: classify -> pick a tier -> pick the best allowed, available model in it."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Protocol

from ..config import ModelInfo, Pricing, RoutingConfig, TeamPolicy
from ..errors import GatewayError
from ..schemas.chat import ChatCompletionRequest
from .rules import Classification, classify_rules

AUTO_ALIASES = {"", "default", "auto"}
EWMA_ALPHA = 0.2


class QueryClassifier(Protocol):
    def predict(self, text: str) -> Classification: ...


@dataclass
class RoutingDecision:
    model: str
    source: str            # "auto" | "request" (model in body) | "override" (X-Model-Override)
    classifier: str        # "rules" | "ml" | "none"
    complexity: str        # "easy" | "hard" | "n/a"
    tier: str
    reason: str
    classify_ms: float = 0.0
    alternatives: tuple[str, ...] = ()   # fallback models, best first (auto-routed requests only)

    @property
    def label(self) -> str:
        return f"{self.classifier}:{self.complexity}:{self.source}"


class ModelRouter:
    def __init__(
        self, cfg: RoutingConfig, pricing: Pricing, available_providers: set[str],
        ml: QueryClassifier | None = None, provider_ok: Callable[[str], bool] | None = None,
        cross_tier_fallback: bool = False, model_ok: Callable[[str], bool] | None = None,
    ) -> None:
        self.provider_ok = provider_ok
        self.model_ok = model_ok
        self.cross_tier_fallback = cross_tier_fallback
        self.cfg = cfg
        self.pricing = pricing
        self.available_providers = available_providers
        self.ml = ml if cfg.classifier == "ml" else None
        self._latency_ewma: dict[str, float] = {}  # measured provider latency per model (ms)

    # ---- policy -------------------------------------------------------------------
    def policy_for(self, team: str) -> TeamPolicy:
        d, t = self.cfg.default, self.cfg.teams.get(team)
        return TeamPolicy(
            allowed_models=(t.allowed_models if t and t.allowed_models is not None else d.allowed_models),
            objective=(t.objective if t and t.objective else d.objective or "cost"),
            forced_tier=(t.forced_tier if t and t.forced_tier else d.forced_tier),
        )

    def check_allowed(self, model: str, team: str) -> None:
        if model not in self.pricing.models:
            raise GatewayError(
                400, "model_not_found",
                f"Model '{model}' is not configured. Available: {sorted(self.pricing.models)}",
                error_type="invalid_request_error",
            )
        allowed = self.policy_for(team).allowed_models
        if allowed is not None and model not in allowed:
            raise GatewayError(
                403, "model_not_allowed", f"Model '{model}' is not allowed for this team",
                error_type="invalid_request_error",
            )

    def record_latency(self, model: str, latency_ms: float) -> None:
        old = self._latency_ewma.get(model)
        self._latency_ewma[model] = latency_ms if old is None else old + EWMA_ALPHA * (latency_ms - old)

    # ---- classification -----------------------------------------------------------
    def classify(self, request: ChatCompletionRequest) -> tuple[Classification, str]:
        """Classify the last user message. Returns (classification, note)."""
        text = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        if self.ml is not None:
            result = self.ml.predict(text)
            floor = self.cfg.ml_min_confidence
            if result.confidence is not None and result.confidence < floor:
                rules = classify_rules(text)
                return rules, f"ml_confidence_{result.confidence:.2f}<{floor}: used rules"
            return result, ",".join(result.reasons)
        result = classify_rules(text)
        return result, ",".join(result.reasons)

    # ---- selection ----------------------------------------------------------------
    def _pool(self, team: str) -> list[tuple[str, ModelInfo]]:
        allowed = self.policy_for(team).allowed_models
        usable = [
            (name, info) for name, info in self.pricing.models.items()
            if info.provider in self.available_providers and (allowed is None or name in allowed)
        ]
        if self.provider_ok is not None:  # skip providers whose circuit is open (unless that leaves nothing)
            usable = [(n, i) for n, i in usable if self.provider_ok(i.provider)] or usable
        if self.model_ok is not None:     # skip models the provider recently refused as unavailable
            usable = [(n, i) for n, i in usable if self.model_ok(n)] or usable
        real = [(n, i) for n, i in usable if not i.simulated]
        # mock models only take part in auto-routing when no real provider can serve the team
        return real or usable

    def _order(self, candidates: list[tuple[str, ModelInfo]], objective: str) -> list[str]:
        def cost(item):  # blended list price per 1M tokens
            return item[1].input_per_1m + item[1].output_per_1m

        if objective == "latency":
            # models with measured latency first (fastest first); unmeasured ones by price
            key = lambda it: (it[0] not in self._latency_ewma,  # noqa: E731
                              self._latency_ewma.get(it[0], 0.0), cost(it))
        else:
            key = cost
        return [name for name, _ in sorted(candidates, key=key)]

    def route(self, request: ChatCompletionRequest, team: str) -> RoutingDecision:
        t0 = time.perf_counter()
        classification, note = self.classify(request)
        classify_ms = (time.perf_counter() - t0) * 1000
        policy = self.policy_for(team)
        pool = self._pool(team)

        wanted = "strong" if classification.label == "hard" else "cheap"
        reason = note
        if policy.forced_tier:
            wanted = policy.forced_tier
            reason = f"team policy forces tier={wanted}; {note}"
        for tier in (wanted, "cheap" if wanted == "strong" else "strong"):
            names = self._order([(n, i) for n, i in pool if i.tier == tier], policy.objective or "cost")
            if names:
                if tier != wanted:
                    reason += f"; no {wanted} model available, degraded to {tier}"
                alternatives = names[1:]
                if self.cross_tier_fallback and tier == wanted:
                    other = "cheap" if tier == "strong" else "strong"
                    alternatives += self._order([(n, i) for n, i in pool if i.tier == other], policy.objective or "cost")
                return RoutingDecision(
                    names[0], "auto", classification.classifier, classification.label, tier,
                    f"{reason}; objective={policy.objective}", classify_ms, tuple(alternatives),
                )
        raise GatewayError(503, "no_routable_model", "No configured model is available for this team")

    def explicit(self, model: str, source: str) -> RoutingDecision:
        return RoutingDecision(
            model, source, "none", "n/a", self.pricing.models[model].tier,
            "model chosen by client" if source == "request" else "X-Model-Override",
        )
