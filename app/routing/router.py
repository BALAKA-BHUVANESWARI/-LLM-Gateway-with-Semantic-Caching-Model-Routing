"""Model selection: classify -> pick a tier -> pick the best allowed, available model in it."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

from ..config import ModelInfo, Pricing, RoutingConfig, TeamPolicy
from ..errors import GatewayError
from ..providers.base import estimate_tokens
from ..schemas.chat import ChatCompletionRequest
from .engine import DecisionEngine, Ranking, expected_cost_usd, expected_output_tokens
from .policy import PolicyCatalog, objective_to_policy_name
from .profiles import ProfileBook
from .rules import Classification, classify_rules
from .stats import StatsRegistry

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
    policy: str = ""                     # scored engine: the routing policy that decided
    p_hard: float | None = None          # classifier's probability that the query is hard (None when it gives no probability)
    ranking: Ranking | None = field(default=None, repr=False)   # scored engine: every candidate with its score
    price_guard: dict | None = None      # tiered engine: set when the cheap-tier pick was replaced because it was not expected to cost less

    @property
    def label(self) -> str:
        return f"{self.classifier}:{self.complexity}:{self.source}"


class ModelRouter:
    def __init__(
        self, cfg: RoutingConfig, pricing: Pricing, available_providers: set[str],
        ml: QueryClassifier | None = None, provider_ok: Callable[[str], bool] | None = None,
        cross_tier_fallback: bool = False, model_ok: Callable[[str], bool] | None = None,
        stats: StatsRegistry | None = None, profiles: ProfileBook | None = None,
    ) -> None:
        self.provider_ok = provider_ok
        self.model_ok = model_ok
        self.cross_tier_fallback = cross_tier_fallback
        self.cfg = cfg
        self.pricing = pricing
        self.available_providers = available_providers
        self.ml = ml if cfg.classifier == "ml" else None
        self._latency_ewma: dict[str, float] = {}  # measured provider latency per model (ms), used by the tiered engine
        self.profiles = profiles or ProfileBook(pricing)
        self.stats = stats or StatsRegistry(self.profiles)
        self.engine = DecisionEngine(self.stats)
        self.catalog = PolicyCatalog(cfg.policies)
        if cfg.engine == "scored":      # fail at startup, not on the first request, when a team names a policy that does not exist
            for p in [cfg.default, *cfg.teams.values()]:
                self.catalog.get(objective_to_policy_name(p.policy, p.objective))

    # ---- policy -------------------------------------------------------------------
    def policy_for(self, team: str) -> TeamPolicy:
        d, t = self.cfg.default, self.cfg.teams.get(team)
        return TeamPolicy(
            allowed_models=(t.allowed_models if t and t.allowed_models is not None else d.allowed_models),
            objective=(t.objective if t and t.objective else d.objective or "cost"),
            forced_tier=(t.forced_tier if t and t.forced_tier else d.forced_tier),
            policy=(t.policy if t and t.policy else d.policy),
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

    def observe(self, model: str, complexity: str, *, latency_ms: float, prompt_tokens: int, completion_tokens: int,
                cost_usd: float, finish_reason: str = "stop") -> None:
        """Record a successful request: feeds the tiered engine's latency average and the scored engine's history."""
        self.record_latency(model, latency_ms)
        self.stats.observe(model, complexity, latency_ms=latency_ms, prompt_tokens=prompt_tokens,
                           completion_tokens=completion_tokens, cost_usd=cost_usd, finish_reason=finish_reason)

    def observe_failure(self, model: str, complexity: str, kind: str) -> None:
        self.stats.observe_failure(model, complexity, kind)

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

    def _expected_cost(self, name: str, info: ModelInfo, complexity: str, input_tokens: int, max_tokens: int | None) -> float:
        """What this request is expected to cost on this model: its real prices times the expected output length (the profile's prior, blended
        with measured history). Reasoning models bill hidden tokens, so how much a model writes matters as much as its price per token."""
        return expected_cost_usd(info, input_tokens, expected_output_tokens(self.stats.estimate(name, complexity), max_tokens))

    def _order(self, candidates: list[tuple[str, ModelInfo]], objective: str, expected=None) -> list[str]:
        def blended(item):  # blended list price per 1M tokens
            return item[1].input_per_1m + item[1].output_per_1m

        if objective == "latency":
            # models with measured latency first (fastest first); unmeasured ones by price
            key = lambda it: (it[0] not in self._latency_ewma,  # noqa: E731
                              self._latency_ewma.get(it[0], 0.0), blended(it))
        elif expected is not None:
            key = lambda it: (expected(it), blended(it))  # noqa: E731  cheapest per answer; the list price only breaks ties
        else:
            key = blended
        return [name for name, _ in sorted(candidates, key=key)]

    def route(self, request: ChatCompletionRequest, team: str) -> RoutingDecision:
        t0 = time.perf_counter()
        classification, note = self.classify(request)
        classify_ms = (time.perf_counter() - t0) * 1000
        policy = self.policy_for(team)
        pool = self._pool(team)
        if self.cfg.engine == "scored":
            return self._route_scored(request, team, classification, note, classify_ms, policy, pool)

        wanted = "strong" if classification.label == "hard" else "cheap"
        reason = note
        if policy.forced_tier:
            wanted = policy.forced_tier
            reason = f"team policy forces tier={wanted}; {note}"
        objective = policy.objective or "cost"
        input_tokens = self._input_tokens(request)
        info = dict(pool)

        def expected(item: tuple[str, ModelInfo]) -> float:
            return self._expected_cost(item[0], item[1], classification.label, input_tokens, request.max_tokens)

        def tier_models(tier: str) -> list[tuple[str, ModelInfo]]:
            return [(n, i) for n, i in pool if i.tier == tier]

        for tier in (wanted, "cheap" if wanted == "strong" else "strong"):
            names = self._order(tier_models(tier), objective, expected)
            if names:
                if tier != wanted:
                    reason += f"; no {wanted} model available, degraded to {tier}"
                guard = None
                if tier == "cheap" and objective == "cost" and not policy.forced_tier and self.cfg.require_saving:
                    # A tier is a label, not a price. The cheap pick must be expected to cost LESS per answer than the strong model it replaces,
                    # otherwise it only lowers quality (a team that wants speed or a fixed tier is not second-guessed).
                    strong = self._order(tier_models("strong"), "cost", expected)
                    if strong:
                        cheap_usd, strong_usd = expected((names[0], info[names[0]])), expected((strong[0], info[strong[0]]))
                        if cheap_usd >= strong_usd:
                            guard = {"replaced": names[0], "by": strong[0], "replaced_cost_usd": round(cheap_usd, 8),
                                     "by_cost_usd": round(strong_usd, 8)}
                            reason += (f"; price guard: {names[0]} (cheap tier) is expected to cost ${cheap_usd:.6f} per answer, not less than "
                                       f"{strong[0]} (strong tier, ${strong_usd:.6f}), so {strong[0]} answers")
                            names, tier = strong, "strong"
                alternatives = names[1:]
                if self.cross_tier_fallback and (tier == wanted or guard):
                    other = "cheap" if tier == "strong" else "strong"
                    alternatives += self._order(tier_models(other), objective, expected)
                return RoutingDecision(
                    names[0], "auto", classification.classifier, classification.label, tier,
                    f"{reason}; objective={policy.objective}", classify_ms, tuple(alternatives), price_guard=guard,
                )
        raise GatewayError(503, "no_routable_model", "No configured model is available for this team")

    def price_inversions(self, team: str = "", complexity: str = "easy", input_tokens: int = 100) -> list[dict]:
        """Cheap-tier models that are expected to cost at least as much per answer as some strong-tier model of the same pool: a "cheap"
        label that does not save money. Priced like a routing decision (real prices x expected output length) for a typical short prompt."""
        priced = [(n, i, self._expected_cost(n, i, complexity, input_tokens, None)) for n, i in self._pool(team)]
        out = []
        for name, info, cost in priced:
            if info.tier != "cheap":
                continue
            no_dearer = sorted((c, n) for n, i, c in priced if i.tier == "strong" and c <= cost)
            if no_dearer:
                out.append({"cheap_model": name, "cheap_cost_usd": round(cost, 8),
                            "strong_model": no_dearer[0][1], "strong_cost_usd": round(no_dearer[0][0], 8)})
        return out

    # ---- scored engine ------------------------------------------------------------
    @staticmethod
    def _input_tokens(request: ChatCompletionRequest) -> int:
        n = sum(estimate_tokens(m.content) for m in request.messages)
        if request.tools:
            n += estimate_tokens(json.dumps([t.model_dump(exclude_none=True) for t in request.tools]))
        return n

    def _route_scored(self, request, team: str, classification: Classification, note: str, classify_ms: float,
                      team_policy: TeamPolicy, pool: list[tuple[str, ModelInfo]]) -> RoutingDecision:
        policy = self.catalog.get(objective_to_policy_name(team_policy.policy, team_policy.objective))
        reason = note
        if team_policy.forced_tier:
            forced = [(n, i) for n, i in pool if i.tier == team_policy.forced_tier]
            if forced:
                pool, reason = forced, f"team policy forces tier={team_policy.forced_tier}; {note}"
            else:
                reason += f"; no {team_policy.forced_tier} model available, forced tier ignored"
        # a probabilistic classifier (ml) gives P(hard); the rules give a hard yes/no, which is not dressed up as a probability
        p_hard = classification.score if classification.classifier == "ml" else (1.0 if classification.label == "hard" else 0.0)
        ranking = self.engine.rank(pool, complexity=classification.label, p_hard=p_hard,
                                   input_tokens=self._input_tokens(request), max_tokens=request.max_tokens, policy=policy)
        best = ranking.best
        # same-tier fallback only, unless the operator allowed cheap<->strong fallback (it silently changes cost or quality)
        alternatives = [c.model for c in ranking.ranked[1:] if self.cross_tier_fallback or c.tier == best.tier]
        if self.cross_tier_fallback:    # models of the other tier that failed a constraint (usually the quality floor): a last resort
            alternatives += [c.model for c in ranking.rejected if c.tier != best.tier]
        reason += (f"; policy={policy.name} best={best.model} utility={best.utility:.3f} "
                   f"(q={best.quality:.2f} cost=${best.cost_usd:.6f} lat={best.estimate.latency(policy.latency_stat):.0f}ms)")
        if ranking.relaxed:
            reason += f"; no model met {'/'.join(ranking.relaxed)}, constraint relaxed"
        return RoutingDecision(best.model, "auto", classification.classifier, classification.label, best.tier, reason,
                               classify_ms, tuple(alternatives), policy.name, p_hard, ranking)

    def explain(self, request: ChatCompletionRequest, team: str) -> dict:
        """A dry run of auto-routing: the decision plus every candidate's score. Calls no provider."""
        d = self.route(request, team)
        out: dict = {"engine": self.cfg.engine, "team": team,
                     "classification": {"classifier": d.classifier, "complexity": d.complexity, "p_hard": d.p_hard,
                                        "classify_ms": round(d.classify_ms, 3)},
                     "decision": {"model": d.model, "tier": d.tier, "policy": d.policy or None,
                                  "reason": d.reason, "fallbacks": list(d.alternatives), "price_guard": d.price_guard},
                     "price_inversions": self.price_inversions(team)}
        if d.ranking is not None:
            r = d.ranking
            out["policy"] = r.policy.describe()
            out["relaxed_constraints"] = r.relaxed
            out["candidates"] = [c.row(r.policy) for c in r.ranked]
            out["rejected"] = [c.row(r.policy) for c in r.rejected]
        return out

    def explicit(self, model: str, source: str) -> RoutingDecision:
        return RoutingDecision(
            model, source, "none", "n/a", self.pricing.models[model].tier,
            "model chosen by client" if source == "request" else "X-Model-Override",
        )
