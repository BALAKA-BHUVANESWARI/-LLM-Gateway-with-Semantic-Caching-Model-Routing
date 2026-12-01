"""Core gateway logic.

Request flow:  validate model -> team request rate limit -> cache lookup -> routing decision ->
token reservation -> for each candidate model: budget reservation -> provider call (retries, circuit breaker)
-> on a retryable failure fall back to the next model (auto-routed requests only) -> settle usage -> cache store.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from .. import metrics
from ..cache.policy import check_eligibility, request_fingerprint
from ..cache.store import CacheService, Lookup
from ..config import PROVIDER_ENDPOINTS, Pricing, Settings
from ..errors import (
    AUTH,
    BAD_REQUEST,
    CIRCUIT_OPEN,
    MODEL_UNAVAILABLE,
    RATE_LIMIT,
    TIMEOUT,
    GatewayError,
    ProviderError,
)
from ..providers import LLMProvider
from ..providers.base import Completion, estimate_tokens
from ..routing.router import AUTO_ALIASES, ModelRouter, RoutingDecision
from ..schemas.chat import ChatCompletionRequest, ChatCompletionResponse, Choice, ResponseMessage, Usage
from .cost import Cost, calculate_cost
from .limits import BudgetStatus, LimitService, RateInfo, estimate_worst_case_usd
from .reliability import Reliability

log = logging.getLogger("gateway.requests")


@dataclass
class GatewayResult:
    response: ChatCompletionResponse
    provider: str
    model: str
    cost: Cost                 # what THIS request cost (zero on a cache hit)
    latency_ms: float
    cache: str = "MISS"        # MISS | HIT-EXACT | HIT-SEMANTIC
    routing: str = "n/a"       # classifier:complexity:source, or "cache"
    similarity: float | None = None
    saved_usd: float = 0.0
    source_id: str = ""        # cache hits: fingerprint of the request the entry came from
    rate: RateInfo | None = None
    budget: BudgetStatus | None = None
    fallback_from: str | None = None   # model that failed before this one answered
    attempts: int = 1


def _to_gateway_error(exc: ProviderError) -> GatewayError:
    if exc.kind == RATE_LIMIT:
        return GatewayError(429, "provider_rate_limited", exc.message, retry_after=exc.retry_after)
    if exc.kind == TIMEOUT:
        return GatewayError(504, "provider_timeout", exc.message)
    if exc.kind == CIRCUIT_OPEN:
        return GatewayError(503, "provider_circuit_open", exc.message, retry_after=exc.retry_after)
    if exc.kind == MODEL_UNAVAILABLE:  # our configuration is stale, not the caller's fault
        return GatewayError(502, "model_unavailable",
                            f"The provider reports this model is unavailable (HTTP {exc.status_code}). "
                            "Update config/pricing.yaml; `python scripts/list_models.py` shows current model IDs")
    if exc.kind == AUTH:  # our upstream credentials are wrong; don't blame the caller
        # The status code is safe to show (never the provider's message: some providers echo part of the key).
        # 401 usually = bad/missing key; 403 can also mean this key's organisation is not allowed to use this model.
        return GatewayError(502, "upstream_auth",
                            f"upstream authentication failed (provider returned HTTP {exc.status_code}); "
                            "check the API key and that its organisation may use this model")
    if exc.kind == BAD_REQUEST:
        return GatewayError(400, "provider_rejected_request", exc.message, error_type="invalid_request_error")
    return GatewayError(502, exc.kind, exc.message)


class GatewayService:
    def __init__(
        self, settings: Settings, pricing: Pricing, providers: dict[str, LLMProvider],
        cache: CacheService | None = None, router: ModelRouter | None = None,
        reliability: Reliability | None = None, limits: LimitService | None = None,
    ) -> None:
        self.settings = settings
        self.pricing = pricing
        self.providers = providers
        self.cache = cache
        self.router = router
        self.reliability = reliability or Reliability(settings.reliability)
        self.limits = limits

    def _explicit_model(self, request: ChatCompletionRequest, override: str | None) -> tuple[str, str] | None:
        """(model, source) when the client chose a model; None when routing should decide."""
        if override:
            return override, "override"
        requested = (request.model or "").strip()
        if requested.lower() not in AUTO_ALIASES:
            return requested, "request"
        if self.router is None:  # routing disabled: fixed default model
            return self.settings.default_model, "request"
        return None

    # ------------------------------------------------------------------------------------------
    async def chat(
        self, request: ChatCompletionRequest, team_id: str, bypass_cache: bool = False,
        model_override: str | None = None,
    ) -> GatewayResult:
        explicit = self._explicit_model(request, model_override)
        if explicit:
            model, source = explicit
            if self.router is not None:
                self.router.check_allowed(model, team_id)
            elif model not in self.pricing.models:
                raise GatewayError(
                    400, "model_not_found",
                    f"Model '{model}' is not configured. Available: {sorted(self.pricing.models)}",
                    error_type="invalid_request_error",
                )

        rate: RateInfo | None = None
        if self.limits is not None:
            self.limits.check_team(team_id)
            rate = await self.limits.check_request(team_id)       # 429 when the team is over its request rate

        # The cache is keyed by what the client asked for ("auto" or a model), not by the model routing
        # picks, so a hit also skips classification. Each entry remembers the model that answered.
        lookup: Lookup | None = None
        if self.cache is None or bypass_cache:
            if self.cache is not None:
                metrics.CACHE_RESULTS.labels("bypass").inc()
        else:
            elig = check_eligibility(request, self.settings.cache)
            if not elig.exact:
                metrics.CACHE_RESULTS.labels("ineligible").inc()
                metrics.CACHE_INELIGIBLE.labels(elig.reason).inc()
            else:
                lookup = await self.cache.lookup(request, team_id, explicit[0] if explicit else "auto", elig)
                for layer, secs in lookup.layer_latency_s.items():
                    metrics.CACHE_LATENCY.labels(layer).observe(secs)
                if lookup.entry is not None:
                    result = self._serve_hit(lookup, team_id)    # free: no token/budget/provider involved
                    result.rate = rate
                    return result
                metrics.CACHE_RESULTS.labels("miss").inc()

        decision = self._decide(request, team_id, explicit)
        # Only auto-routed requests may fall back; a client that named a model gets that model or an error.
        candidates = [decision.model] + (list(decision.alternatives) if decision.source == "auto" else [])

        est_in = sum(estimate_tokens(m.content) for m in request.messages)
        est_out = request.max_tokens or (self.limits.cfg.default_output_tokens if self.limits else 1024)
        token_ticket = await self.limits.reserve_tokens(team_id, est_in + est_out) if self.limits else None
        try:
            completion, model, attempts, latency_ms, fallback_from, budget_ticket = await self._call_candidates(
                request, team_id, candidates, est_in, est_out)
        except BaseException:
            if self.limits and token_ticket:
                await self.limits.settle_tokens(token_ticket, None)   # refund the reservation
            raise

        info = self.pricing.models[model]
        cost = calculate_cost(info, completion.prompt_tokens, completion.completion_tokens)
        budget = None
        if self.limits:
            await self.limits.settle_tokens(token_ticket, completion.prompt_tokens + completion.completion_tokens)
            budget = await self.limits.settle_budget(team_id, budget_ticket, cost.total_usd)

        if self.router is not None:
            self.router.record_latency(model, latency_ms)
        metrics.REQUESTS.labels(info.provider, model, "success").inc()
        metrics.LLM_LATENCY.labels(info.provider, model).observe(latency_ms / 1000)
        metrics.TOKENS.labels(model, "input").inc(completion.prompt_tokens)
        metrics.TOKENS.labels(model, "output").inc(completion.completion_tokens)
        metrics.COST_USD.labels(model, str(cost.simulated).lower()).inc(cost.total_usd)
        baseline = self.pricing.models.get(self.settings.default_model)
        if decision.source == "auto" and baseline is not None:   # what the default (strong) model would have cost
            counterfactual = calculate_cost(baseline, completion.prompt_tokens, completion.completion_tokens).total_usd
            metrics.ROUTING_SAVINGS_USD.labels(str(cost.simulated).lower()).inc(max(0.0, counterfactual - cost.total_usd))
        # Prompt/response text is intentionally never logged.
        log.info("llm_request", extra={"fields": {
            "team": team_id, "provider": info.provider, "model": model, "attempts": attempts,
            "fallback_from": fallback_from, "input_tokens": completion.prompt_tokens,
            "output_tokens": completion.completion_tokens, "cost_usd": round(cost.total_usd, 8),
            "cost_simulated": cost.simulated, "latency_ms": round(latency_ms, 2)}})

        if lookup is not None and completion.finish_reason == "stop" and completion.content:
            await self.cache.store(lookup, {   # never cache truncated / filtered / empty answers
                "content": completion.content, "finish_reason": completion.finish_reason,
                "prompt_tokens": completion.prompt_tokens, "completion_tokens": completion.completion_tokens,
                "model": model, "provider": info.provider, "cost_usd": cost.total_usd,
                "cost_simulated": cost.simulated, "source_id": request_fingerprint(request),
            })

        response = ChatCompletionResponse(
            model=model,
            choices=[Choice(message=ResponseMessage(content=completion.content), finish_reason=completion.finish_reason)],
            usage=Usage(prompt_tokens=completion.prompt_tokens, completion_tokens=completion.completion_tokens,
                        total_tokens=completion.prompt_tokens + completion.completion_tokens),
        )
        return GatewayResult(response, info.provider, model, cost, latency_ms, routing=decision.label,
                             rate=rate, budget=budget, fallback_from=fallback_from, attempts=attempts)

    # ------------------------------------------------------------------------------------------
    def _decide(self, request, team_id: str, explicit) -> RoutingDecision:
        if explicit:
            model, source = explicit
            decision = (self.router.explicit(model, source) if self.router else
                        RoutingDecision(model, source, "none", "n/a", self.pricing.models[model].tier, "routing disabled"))
        else:
            decision = self.router.route(request, team_id)
            metrics.CLASSIFIER_LATENCY.labels(decision.classifier).observe(decision.classify_ms / 1000)
        info = self.pricing.models[decision.model]
        metrics.ROUTING_DECISIONS.labels(decision.source, decision.classifier, decision.complexity, decision.tier).inc()
        log.info("routing_decision", extra={"fields": {
            "team": team_id, "model": decision.model, "provider": info.provider, "source": decision.source,
            "classifier": decision.classifier, "complexity": decision.complexity, "tier": decision.tier,
            "reason": decision.reason, "classify_ms": round(decision.classify_ms, 3),
            "alternatives": list(decision.alternatives)}})
        return decision

    async def _call_candidates(self, request, team_id: str, candidates: list[str], est_in: int, est_out: int):
        """Try each candidate model in order. Retries happen inside Reliability.call; here we decide whether a
        failure justifies falling back. Non-retryable errors (bad request, auth...) are returned immediately."""
        last_exc: ProviderError | None = None
        failed_model: str | None = None
        for idx, model in enumerate(candidates):
            info = self.pricing.models[model]
            provider = self.providers.get(info.provider)
            if provider is None:
                raise GatewayError(503, "provider_not_configured",
                                   f"Provider '{info.provider}' is not configured: set {PROVIDER_ENDPOINTS[info.provider][0]}")
            ticket = await self.limits.reserve_budget(team_id, estimate_worst_case_usd(info, est_in, est_out)) if self.limits else None
            try:
                completion, latency_ms, attempts = await self.reliability.call(provider, request, model, team_id)
            except ProviderError as exc:
                if self.limits and ticket:
                    await self.limits.release_budget(ticket)
                metrics.REQUESTS.labels(info.provider, model, "error").inc()
                if exc.kind == MODEL_UNAVAILABLE:
                    self.reliability.mark_model_unavailable(model)   # routing avoids it for a while
                    log.warning("model_unavailable", extra={"fields": {
                        "team": team_id, "provider": info.provider, "model": model, "status": exc.status_code,
                        "detail": exc.message[:200]}})
                if not self.reliability.can_fall_back(exc):
                    # Retryable failures are logged by Reliability; log the rest too so they are never silent.
                    # The provider's message is logged only for bad requests (it describes the request, e.g. an
                    # unknown model) and never for auth errors (some providers echo part of the key).
                    log.warning("provider_rejected", extra={"fields": {
                        "team": team_id, "provider": info.provider, "model": model, "error_kind": exc.kind,
                        "status": exc.status_code,
                        "detail": exc.message[:200] if exc.kind == "bad_request" else None}})
                    raise _to_gateway_error(exc) from None
                last_exc, failed_model = exc, failed_model or model
                if idx + 1 < len(candidates):
                    metrics.FALLBACKS.labels(model, candidates[idx + 1]).inc()
                    log.warning("fallback", extra={"fields": {
                        "team": team_id, "from_model": model, "to_model": candidates[idx + 1], "error_kind": exc.kind}})
                continue
            return completion, model, attempts, latency_ms, failed_model, ticket
        assert last_exc is not None
        raise _to_gateway_error(last_exc) from None

    def _serve_hit(self, lookup: Lookup, team_id: str) -> GatewayResult:
        e = lookup.entry
        kind = lookup.kind
        latency_ms = sum(lookup.layer_latency_s.values()) * 1000
        metrics.CACHE_RESULTS.labels(f"hit_{kind}").inc()
        metrics.CACHE_SAVINGS_USD.labels(str(e.cost_simulated).lower()).inc(e.cost_usd)
        metrics.CACHE_TOKENS_SAVED.labels("input").inc(e.prompt_tokens)
        metrics.CACHE_TOKENS_SAVED.labels("output").inc(e.completion_tokens)
        log.info("cache_hit", extra={"fields": {
            "team": team_id, "cache": kind, "model": e.model, "provider": e.provider,
            "similarity": round(lookup.similarity, 4) if lookup.similarity is not None else None,
            "saved_usd": round(e.cost_usd, 8), "cost_simulated": e.cost_simulated,
            "latency_ms": round(latency_ms, 2)}})
        response = ChatCompletionResponse(
            model=e.model,
            choices=[Choice(message=ResponseMessage(content=e.content), finish_reason=e.finish_reason)],
            usage=Usage(prompt_tokens=e.prompt_tokens, completion_tokens=e.completion_tokens,
                        total_tokens=e.prompt_tokens + e.completion_tokens),
        )
        return GatewayResult(
            response, e.provider, e.model, Cost(0.0, 0.0, 0.0, e.cost_simulated), latency_ms,
            cache=f"HIT-{kind.upper()}", routing="cache", similarity=lookup.similarity, saved_usd=e.cost_usd,
            source_id=e.source_id,
        )
