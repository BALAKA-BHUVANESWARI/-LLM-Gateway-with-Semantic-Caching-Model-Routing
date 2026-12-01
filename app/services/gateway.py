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
from ..providers import LLMProvider
from ..config import PROVIDER_ENDPOINTS
from ..schemas.chat import ChatCompletionRequest, ChatCompletionResponse, Choice, ResponseMessage, Usage
from .cost import Cost, calculate_cost

log = logging.getLogger("gateway.requests")


@dataclass
class GatewayResult:
    response: ChatCompletionResponse
    provider: str
    model: str
    cost: Cost
    latency_ms: float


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
    def __init__(self, settings: Settings, pricing: Pricing, providers: dict[str, LLMProvider]) -> None:
        self.settings = settings
        self.pricing = pricing
        self.providers = providers

    def resolve_model(self, requested: str | None) -> str:
        model = requested if requested and requested != "default" else self.settings.default_model
        if model not in self.pricing.models:
            raise GatewayError(
                400, "model_not_found",
                f"Model '{model}' is not configured. Available: {sorted(self.pricing.models)}",
                error_type="invalid_request_error",
            )
        return model

    async def chat(self, request: ChatCompletionRequest, team_id: str) -> GatewayResult:
        model = self.resolve_model(request.model)
        info = self.pricing.models[model]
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
