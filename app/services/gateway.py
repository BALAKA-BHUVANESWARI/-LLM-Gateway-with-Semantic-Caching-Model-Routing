"""Core gateway logic: resolve model -> call provider -> build response, cost, logs, metrics."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from .. import metrics
from ..config import Pricing, Settings
from ..errors import (
    AUTH,
    BAD_REQUEST,
    RATE_LIMIT,
    TIMEOUT,
    GatewayError,
    ProviderError,
)
from ..cache.policy import check_eligibility, request_fingerprint
from ..cache.store import CacheService, Lookup
from ..config import PROVIDER_ENDPOINTS
from ..providers import LLMProvider
from ..routing.router import AUTO_ALIASES, ModelRouter, RoutingDecision
from ..schemas.chat import ChatCompletionRequest, ChatCompletionResponse, Choice, ResponseMessage, Usage
from .cost import Cost, calculate_cost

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


def _to_gateway_error(exc: ProviderError) -> GatewayError:
    if exc.kind == RATE_LIMIT:
        return GatewayError(429, "provider_rate_limited", exc.message, retry_after=exc.retry_after)
    if exc.kind == TIMEOUT:
        return GatewayError(504, "provider_timeout", exc.message)
    if exc.kind == AUTH:  # our upstream credentials are wrong; don't blame the caller
        return GatewayError(502, "upstream_auth", "upstream authentication failed")
    if exc.kind == BAD_REQUEST:
        return GatewayError(400, "provider_rejected_request", exc.message, error_type="invalid_request_error")
    return GatewayError(502, exc.kind, exc.message)


class GatewayService:
    def __init__(
        self, settings: Settings, pricing: Pricing, providers: dict[str, LLMProvider],
        cache: CacheService | None = None, router: ModelRouter | None = None,
    ) -> None:
        self.settings = settings
        self.pricing = pricing
        self.providers = providers
        self.cache = cache
        self.router = router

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
        # The cache is keyed by what the client asked for ("auto" or a model), not by the model routing
        # picks, so a hit also skips classification. Each entry remembers the model that answered.
        cache_model_key = explicit[0] if explicit else "auto"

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
                lookup = await self.cache.lookup(request, team_id, cache_model_key, elig)
                for layer, secs in lookup.layer_latency_s.items():
                    metrics.CACHE_LATENCY.labels(layer).observe(secs)
                if lookup.entry is not None:
                    return self._serve_hit(lookup, team_id)
                metrics.CACHE_RESULTS.labels("miss").inc()

        if explicit:
            decision = (self.router.explicit(model, source) if self.router
                        else RoutingDecision(model, source, "none", "n/a", self.pricing.models[model].tier, "routing disabled"))
        else:
            decision = self.router.route(request, team_id)
            metrics.CLASSIFIER_LATENCY.labels(decision.classifier).observe(decision.classify_ms / 1000)
        model = decision.model
        info = self.pricing.models[model]
        metrics.ROUTING_DECISIONS.labels(decision.source, decision.classifier, decision.complexity, decision.tier).inc()
        log.info(
            "routing_decision",
            extra={"fields": {"team": team_id, "model": model, "provider": info.provider, "source": decision.source,
                              "classifier": decision.classifier, "complexity": decision.complexity,
                              "tier": decision.tier, "reason": decision.reason,
                              "classify_ms": round(decision.classify_ms, 3)}},
        )
        provider = self.providers.get(info.provider)
        if provider is None:
            key_var = PROVIDER_ENDPOINTS[info.provider][0]
            raise GatewayError(
                503, "provider_not_configured",
                f"Provider '{info.provider}' is not configured: set {key_var}",
            )

        start = time.perf_counter()
        try:
            completion = await provider.complete(request, model)
        except ProviderError as exc:
            latency_ms = (time.perf_counter() - start) * 1000
            metrics.PROVIDER_ERRORS.labels(info.provider, exc.kind).inc()
            metrics.REQUESTS.labels(info.provider, model, "error").inc()
            log.warning(
                "provider_error",
                extra={"fields": {"team": team_id, "provider": info.provider, "model": model,
                                  "error_kind": exc.kind, "status": exc.status_code,
                                  "latency_ms": round(latency_ms, 2)}},
            )
            raise _to_gateway_error(exc) from None
        latency_ms = (time.perf_counter() - start) * 1000

        if self.router is not None:
            self.router.record_latency(model, latency_ms)
        cost = calculate_cost(info, completion.prompt_tokens, completion.completion_tokens)
        metrics.REQUESTS.labels(info.provider, model, "success").inc()
        metrics.LLM_LATENCY.labels(info.provider, model).observe(latency_ms / 1000)
        metrics.TOKENS.labels(model, "input").inc(completion.prompt_tokens)
        metrics.TOKENS.labels(model, "output").inc(completion.completion_tokens)
        metrics.COST_USD.labels(model, str(cost.simulated).lower()).inc(cost.total_usd)
        # Prompt/response text is intentionally never logged.
        log.info(
            "llm_request",
            extra={"fields": {
                "team": team_id, "provider": info.provider, "model": model,
                "input_tokens": completion.prompt_tokens, "output_tokens": completion.completion_tokens,
                "cost_usd": round(cost.total_usd, 8), "cost_simulated": cost.simulated,
                "latency_ms": round(latency_ms, 2),
            }},
        )

        if lookup is not None and completion.finish_reason == "stop" and completion.content:
            # never cache truncated / filtered / empty answers
            await self.cache.store(lookup, {
                "content": completion.content, "finish_reason": completion.finish_reason,
                "prompt_tokens": completion.prompt_tokens, "completion_tokens": completion.completion_tokens,
                "model": model, "provider": info.provider,
                "cost_usd": cost.total_usd, "cost_simulated": cost.simulated,
                "source_id": request_fingerprint(request),
            })

        response = ChatCompletionResponse(
            model=model,
            choices=[Choice(message=ResponseMessage(content=completion.content),
                            finish_reason=completion.finish_reason)],
            usage=Usage(
                prompt_tokens=completion.prompt_tokens,
                completion_tokens=completion.completion_tokens,
                total_tokens=completion.prompt_tokens + completion.completion_tokens,
            ),
        )
        return GatewayResult(response, info.provider, model, cost, latency_ms, routing=decision.label)

    def _serve_hit(self, lookup: Lookup, team_id: str) -> GatewayResult:
        e = lookup.entry
        kind = lookup.kind
        latency_ms = sum(lookup.layer_latency_s.values()) * 1000
        metrics.CACHE_RESULTS.labels(f"hit_{kind}").inc()
        metrics.CACHE_SAVINGS_USD.labels(str(e.cost_simulated).lower()).inc(e.cost_usd)
        metrics.CACHE_TOKENS_SAVED.labels("input").inc(e.prompt_tokens)
        metrics.CACHE_TOKENS_SAVED.labels("output").inc(e.completion_tokens)
        log.info(
            "cache_hit",
            extra={"fields": {
                "team": team_id, "cache": kind, "model": e.model, "provider": e.provider,
                "similarity": round(lookup.similarity, 4) if lookup.similarity is not None else None,
                "saved_usd": round(e.cost_usd, 8), "cost_simulated": e.cost_simulated,
                "latency_ms": round(latency_ms, 2),
            }},
        )
        response = ChatCompletionResponse(
            model=e.model,
            choices=[Choice(message=ResponseMessage(content=e.content), finish_reason=e.finish_reason)],
            usage=Usage(
                prompt_tokens=e.prompt_tokens, completion_tokens=e.completion_tokens,
                total_tokens=e.prompt_tokens + e.completion_tokens,
            ),
        )
        return GatewayResult(
            response, e.provider, e.model, Cost(0.0, 0.0, 0.0, e.cost_simulated), latency_ms,
            cache=f"HIT-{kind.upper()}", routing="cache", similarity=lookup.similarity, saved_usd=e.cost_usd,
            source_id=e.source_id,
        )
