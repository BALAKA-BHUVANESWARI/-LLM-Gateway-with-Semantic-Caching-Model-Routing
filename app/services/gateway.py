"""Core gateway logic.

Request flow:  validate model -> team request rate limit -> cache lookup -> routing decision ->
token reservation -> for each candidate model: budget reservation -> provider call (retries, circuit breaker)
-> on a retryable failure fall back to the next model (auto-routed requests only) -> settle usage -> cache store.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import AsyncIterator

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
from ..providers.base import Completion, StreamChunk, estimate_tokens
from ..routing.router import AUTO_ALIASES, ModelRouter, RoutingDecision
from ..schemas.chat import ChatCompletionRequest, ChatCompletionResponse, Choice, ResponseMessage, ToolCall, Usage
from ..routing.persistence import StatsPersistence
from ..quality.service import HOLD_CHARS, QualityService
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
    verifier_score: float | None = None   # semantic hits while the verifier is on: its probability that the question is the same
    saved_usd: float = 0.0
    source_id: str = ""        # cache hits: fingerprint of the request the entry came from
    rate: RateInfo | None = None
    budget: BudgetStatus | None = None
    fallback_from: str | None = None   # model that failed before this one answered
    attempts: int = 1
    policy: str = ""                   # scored routing engine: the policy that decided


def _estimate_input(request: ChatCompletionRequest) -> int:
    n = sum(estimate_tokens(m.content) + sum(estimate_tokens(tc.function.arguments) for tc in (m.tool_calls or []))
            for m in request.messages)
    if request.tools:   # tool definitions are sent to the model, so they count as input
        n += estimate_tokens(json.dumps([t.model_dump(exclude_none=True) for t in request.tools]))
    return n


def _response_message(completion: Completion) -> ResponseMessage:
    calls = [ToolCall.model_validate(tc) for tc in completion.tool_calls] if completion.tool_calls else None
    return ResponseMessage(content=completion.content or (None if calls else ""), tool_calls=calls)


@dataclass
class StreamSession:
    """A stream that has produced its first chunk. Headers are known now; cost and usage only at the end."""
    model: str
    provider: str
    routing: str
    cache: str
    first: StreamChunk
    rest: AsyncIterator[StreamChunk]
    rate: RateInfo | None = None
    fallback_from: str | None = None
    attempts: int = 1
    complexity: str = "n/a"
    policy: str = ""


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
        stats_persistence: StatsPersistence | None = None, quality: QualityService | None = None,
    ) -> None:
        self.settings = settings
        self.pricing = pricing
        self.providers = providers
        self.cache = cache
        self.router = router
        self.reliability = reliability or Reliability(settings.reliability)
        self.limits = limits
        self.stats_persistence = stats_persistence
        self.quality = quality

    async def _persist_stats(self) -> None:
        if self.stats_persistence is not None and self.router is not None:
            await self.stats_persistence.maybe_save(self.router.stats)

    def _sample_response(self, request, completion: Completion, model: str, complexity: str, team_id: str) -> None:
        """Offer a finished answer to the quality sampler (a no-op unless sampling is on). Never raises, never waits."""
        if self.quality is None or completion.finish_reason != "stop" or completion.tool_calls:
            return
        try:
            self.quality.offer_response(request, completion.content, model=model, complexity=complexity, team=team_id)
        except Exception as exc:
            log.warning("quality_offer_failed", extra={"fields": {"error": type(exc).__name__}})

    def _sample_hit(self, request, lookup: Lookup, team_id: str) -> None:
        """Offer a semantic cache hit to the quality sampler, which will judge the cached answer against THIS question."""
        if self.quality is None or lookup.kind != "semantic" or lookup.entry is None:
            return
        try:
            self.quality.offer_cache_hit(request, lookup.entry.content, similarity=lookup.similarity, team=team_id)
        except Exception as exc:
            log.warning("quality_offer_failed", extra={"fields": {"error": type(exc).__name__}})

    def _wants_sample(self, request, team_id: str) -> bool:
        """For streams: decide up front whether this answer will be judged, so only those keep a copy of the text. Never raises."""
        if self.quality is None:
            return False
        try:
            return self.quality.wants_response(request, team_id)
        except Exception as exc:
            log.warning("quality_offer_failed", extra={"fields": {"error": type(exc).__name__}})
            return False

    def _sample_stream(self, request, text: str, model: str, complexity: str, team_id: str) -> None:
        """Offer a completed streamed answer (the sampling decision was already made by _wants_sample). Never raises."""
        if self.quality is None:
            return
        try:
            self.quality.offer_response(request, text, model=model, complexity=complexity, team=team_id, chosen=True)
        except Exception as exc:
            log.warning("quality_offer_failed", extra={"fields": {"error": type(exc).__name__}})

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
                    self._sample_hit(request, lookup, team_id)
                    return result
                metrics.CACHE_RESULTS.labels("miss").inc()

        decision = self._decide(request, team_id, explicit)
        # Only auto-routed requests may fall back; a client that named a model gets that model or an error.
        candidates = [decision.model] + (list(decision.alternatives) if decision.source == "auto" else [])

        est_in = _estimate_input(request)
        est_out = request.max_tokens or (self.limits.cfg.default_output_tokens if self.limits else 1024)
        token_ticket = await self.limits.reserve_tokens(team_id, est_in + est_out) if self.limits else None
        try:
            completion, model, attempts, latency_ms, fallback_from, budget_ticket = await self._call_candidates(
                request, team_id, candidates, est_in, est_out, decision.complexity)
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
            self.router.observe(model, decision.complexity, latency_ms=latency_ms, prompt_tokens=completion.prompt_tokens,
                                completion_tokens=completion.completion_tokens, cost_usd=cost.total_usd,
                                finish_reason=completion.finish_reason)
            metrics.record_model_stats(model, self.router.stats)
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
            choices=[Choice(message=_response_message(completion), finish_reason=completion.finish_reason)],
            usage=Usage(prompt_tokens=completion.prompt_tokens, completion_tokens=completion.completion_tokens,
                        total_tokens=completion.prompt_tokens + completion.completion_tokens),
        )
        await self._persist_stats()
        self._sample_response(request, completion, model, decision.complexity, team_id)
        return GatewayResult(response, info.provider, model, cost, latency_ms, routing=decision.label,
                             rate=rate, budget=budget, fallback_from=fallback_from, attempts=attempts, policy=decision.policy)

    # ------------------------------------------------------------------------------------------
    async def start_stream(self, request: ChatCompletionRequest, team_id: str,
                           model_override: str | None = None) -> tuple[StreamSession, "StreamFinisher"]:
        """Same checks, routing, limits, retries and fallback as chat(), but returns once the provider has sent
        its first chunk, so every failure up to then is still a normal HTTP error. Streams never touch the cache."""
        explicit = self._explicit_model(request, model_override)
        if explicit:
            model, _ = explicit
            if self.router is not None:
                self.router.check_allowed(model, team_id)
            elif model not in self.pricing.models:
                raise GatewayError(400, "model_not_found",
                                   f"Model '{model}' is not configured. Available: {sorted(self.pricing.models)}",
                                   error_type="invalid_request_error")
        rate = None
        if self.limits is not None:
            self.limits.check_team(team_id)
            rate = await self.limits.check_request(team_id)
        if self.cache is not None:
            metrics.CACHE_RESULTS.labels("ineligible").inc()
            metrics.CACHE_INELIGIBLE.labels("streaming").inc()

        decision = self._decide(request, team_id, explicit)
        candidates = [decision.model] + (list(decision.alternatives) if decision.source == "auto" else [])
        est_in = _estimate_input(request)
        est_out = request.max_tokens or (self.limits.cfg.default_output_tokens if self.limits else 1024)
        token_ticket = await self.limits.reserve_tokens(team_id, est_in + est_out) if self.limits else None
        try:
            first, rest, model, attempts, ms, fallback_from, budget_ticket = await self._open_candidates(
                request, team_id, candidates, est_in, est_out, decision.complexity)
        except BaseException:
            if self.limits and token_ticket:
                await self.limits.settle_tokens(token_ticket, None)
            raise
        info = self.pricing.models[model]
        session = StreamSession(model, info.provider, decision.label, "BYPASS", first, rest, rate, fallback_from, attempts,
                                decision.complexity, decision.policy)
        return session, StreamFinisher(self, request, team_id, session, token_ticket, budget_ticket, est_in, ms)

    async def _open_candidates(self, request, team_id: str, candidates: list[str], est_in: int, est_out: int,
                               complexity: str = "n/a"):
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
                first, rest, ms, attempts = await self.reliability.open_stream(provider, request, model, team_id)
            except ProviderError as exc:
                if self.limits and ticket:
                    await self.limits.release_budget(ticket)
                metrics.REQUESTS.labels(info.provider, model, "error").inc()
                self._record_failure(model, complexity, exc)
                if exc.kind == MODEL_UNAVAILABLE:
                    self.reliability.mark_model_unavailable(model)
                if not self.reliability.can_fall_back(exc):
                    raise _to_gateway_error(exc) from None
                last_exc, failed_model = exc, failed_model or model
                if idx + 1 < len(candidates):
                    metrics.FALLBACKS.labels(model, candidates[idx + 1]).inc()
                continue
            return first, rest, model, attempts, ms, failed_model, ticket
        assert last_exc is not None
        raise _to_gateway_error(last_exc) from None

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
        if decision.policy:
            metrics.ROUTING_POLICY_DECISIONS.labels(decision.policy, decision.model).inc()
        if decision.price_guard:
            metrics.ROUTING_PRICE_GUARD.labels(decision.price_guard["replaced"], decision.model).inc()
        log.info("routing_decision", extra={"fields": {
            "team": team_id, "model": decision.model, "provider": info.provider, "source": decision.source,
            "classifier": decision.classifier, "complexity": decision.complexity, "tier": decision.tier,
            "policy": decision.policy or None,
            "reason": decision.reason, "classify_ms": round(decision.classify_ms, 3),
            "alternatives": list(decision.alternatives)}})
        return decision

    async def _call_candidates(self, request, team_id: str, candidates: list[str], est_in: int, est_out: int,
                               complexity: str = "n/a"):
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
                self._record_failure(model, complexity, exc)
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

    def _record_failure(self, model: str, complexity: str, exc: ProviderError) -> None:
        """Only failures that say something about the model's health count: not bad requests, not our own credentials, not our own open circuit."""
        if self.router is not None and exc.kind != CIRCUIT_OPEN and self.reliability.is_retryable(exc):
            self.router.observe_failure(model, complexity, exc.kind)
            metrics.record_model_stats(model, self.router.stats)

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
            **({"verifier_score": round(lookup.verifier_score, 4)} if lookup.verifier_score is not None else {}),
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
            source_id=e.source_id, verifier_score=lookup.verifier_score,
        )


class StreamFinisher:
    """Drives an open stream to the end and settles it. `events()` yields neutral dicts:
    {"chunk": StreamChunk} for each increment, then exactly one of {"done": usage-info} or {"error": ProviderError}.
    Reservations are settled in `finally`, so a client that disconnects mid-stream is still billed for what ran."""

    def __init__(self, gw: GatewayService, request, team_id, session: StreamSession, token_ticket, budget_ticket,
                 est_in: int, first_ms: float) -> None:
        self.gw, self.request, self.team, self.s = gw, request, team_id, session
        self.token_ticket, self.budget_ticket, self.est_in, self.first_ms = token_ticket, budget_ticket, est_in, first_ms
        self.started = time.perf_counter()
        self.keep = gw._wants_sample(request, team_id)       # judged? then keep a copy of the streamed text (and only then)
        self.text: list[str] = []

    async def events(self):
        gw, s = self.gw, self.s
        text_len, usage, finish, err, n_chunks = 0, None, None, None, 0
        t0 = time.perf_counter()
        try:
            chunk = s.first
            while True:
                n_chunks += 1
                text_len += len(chunk.content)
                if self.keep and text_len <= HOLD_CHARS:
                    self.text.append(chunk.content)
                if chunk.usage:
                    usage = chunk.usage
                finish = chunk.finish_reason or finish
                yield {"chunk": chunk}
                try:
                    chunk = await s.rest.__anext__()
                except StopAsyncIteration:
                    break
        except ProviderError as exc:
            err = exc
            if exc.kind != RATE_LIMIT:
                gw.reliability.record_stream_failure(s.provider)
            log.warning("stream_failed", extra={"fields": {
                "team": self.team, "provider": s.provider, "model": s.model, "error_kind": exc.kind, "chunks_sent": n_chunks}})
            yield {"error": _to_gateway_error(exc)}
        finally:
            await s.rest.aclose()
            await self._settle(usage, text_len, finish, err, (time.perf_counter() - t0) * 1000 + self.first_ms)
        if err is None:
            yield {"done": usage}

    async def _settle(self, usage, text_len: int, finish, err, latency_ms: float) -> None:
        gw, s = self.gw, self.s
        info = gw.pricing.models[s.model]
        prompt, out = usage if usage else (self.est_in, max(1, text_len // 4) if text_len else 0)
        cost = calculate_cost(info, prompt, out)
        if gw.limits:
            await gw.limits.settle_tokens(self.token_ticket, prompt + out)
            await gw.limits.settle_budget(self.team, self.budget_ticket, cost.total_usd)
        status = "success" if err is None and finish else "error"
        metrics.REQUESTS.labels(info.provider, s.model, status).inc()
        if gw.router is not None:
            if status == "success":
                gw.router.observe(s.model, s.complexity, latency_ms=latency_ms, prompt_tokens=prompt, completion_tokens=out,
                                  cost_usd=cost.total_usd, finish_reason=finish or "stop")
            elif err is not None:
                gw._record_failure(s.model, s.complexity, err)
            metrics.record_model_stats(s.model, gw.router.stats)
        await gw._persist_stats()
        if status == "success" and self.keep and finish == "stop" and text_len <= HOLD_CHARS:     # complete, not cut, not failed
            gw._sample_stream(self.request, "".join(self.text), s.model, s.complexity, self.team)
        metrics.LLM_LATENCY.labels(info.provider, s.model).observe(latency_ms / 1000)
        metrics.TOKENS.labels(s.model, "input").inc(prompt)
        metrics.TOKENS.labels(s.model, "output").inc(out)
        metrics.COST_USD.labels(s.model, str(cost.simulated).lower()).inc(cost.total_usd)
        log.info("llm_stream", extra={"fields": {
            "team": self.team, "provider": info.provider, "model": s.model, "attempts": s.attempts,
            "fallback_from": s.fallback_from, "input_tokens": prompt, "output_tokens": out,
            "usage_reported": usage is not None, "finish": finish, "completed": status == "success",
            "cost_usd": round(cost.total_usd, 8), "latency_ms": round(latency_ms, 2)}})
