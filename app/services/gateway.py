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
from ..cache.policy import check_eligibility
from ..cache.store import CacheService, Lookup
from ..config import PROVIDER_ENDPOINTS
from ..providers import LLMProvider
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
    similarity: float | None = None
    saved_usd: float = 0.0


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
        cache: CacheService | None = None,
    ) -> None:
        self.settings = settings
        self.pricing = pricing
        self.providers = providers
        self.cache = cache

    def resolve_model(self, requested: str | None) -> str:
        model = requested if requested and requested != "default" else self.settings.default_model
        if model not in self.pricing.models:
            raise GatewayError(
                400, "model_not_found",
                f"Model '{model}' is not configured. Available: {sorted(self.pricing.models)}",
                error_type="invalid_request_error",
            )
        return model

    async def chat(
        self, request: ChatCompletionRequest, team_id: str, bypass_cache: bool = False
    ) -> GatewayResult:
        model = self.resolve_model(request.model)
        info = self.pricing.models[model]
        provider = self.providers.get(info.provider)
        if provider is None:
            key_var = PROVIDER_ENDPOINTS[info.provider][0]
            raise GatewayError(
                503, "provider_not_configured",
                f"Provider '{info.provider}' is not configured: set {key_var}",
            )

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
                lookup = await self.cache.lookup(request, team_id, model, elig)
                for layer, secs in lookup.layer_latency_s.items():
                    metrics.CACHE_LATENCY.labels(layer).observe(secs)
                if lookup.entry is not None:
                    return self._serve_hit(lookup, team_id)
                metrics.CACHE_RESULTS.labels("miss").inc()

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
        return GatewayResult(response, info.provider, model, cost, latency_ms)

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
            cache=f"HIT-{kind.upper()}", similarity=lookup.similarity, saved_usd=e.cost_usd,
        )
