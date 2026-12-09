"""FastAPI entry point.  Run:  uvicorn app.main:create_app --factory --reload   (several workers: python -m app.serve)"""
from __future__ import annotations

import gc
import os
import time
from contextlib import asynccontextmanager
from typing import Mapping

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from pathlib import Path

from fastapi.responses import FileResponse, JSONResponse

import asyncio
import logging

from .cache.embeddings import SentenceTransformerEmbedder
from .cache.store import CacheService
from .cache.verifier import CrossEncoderVerifier
from . import metrics
from .config import Pricing, Settings, load_limits, load_pricing, load_routing, load_settings, setup_logging
from .services.limits import LimitService
from .services.reliability import Reliability
from .routing.persistence import StatsPersistence
from .routing.profiles import load_profiles
from .routing.router import ModelRouter
from .routing.stats import StatsRegistry
from .errors import GatewayError
from .providers import LLMProvider, build_providers
from .redis_client import connect_redis
from .quality.config import load_quality
from .quality.service import build_quality
from .routes import audit as audit_routes, chat, keys, quality as quality_routes, routing, system
from .security.audit import AuditLog
from .security.deps import classify_refusal
from .security.keys import KeyStore
from .security.middleware import RequestTooLarge, SecurityMiddleware, too_large_response
from .security.runtime import build_security
from .services.gateway import GatewayService


def _error_response(status: int, message: str, code: str, error_type: str, retry_after=None, param=None, headers=None):
    out = dict(headers or {})
    if retry_after is not None:
        out["Retry-After"] = str(int(-(-retry_after // 1)))
    body = {"error": {"message": message, "type": error_type, "code": code, "param": param}}
    return JSONResponse(body, status_code=status, headers=out or None)


def _freeze_startup_heap() -> None:
    """Loading torch and the models leaves a large heap. The first full garbage collection after startup walks all of it and stopped the event
    loop for ~450 ms (README "Load test"). Collect once now, while nothing is served, and keep what survives out of the collector's reach."""
    t0 = time.perf_counter()
    gc.collect()
    gc.freeze()
    logging.getLogger("gateway").info("gc_frozen", extra={"fields": {"objects": gc.get_freeze_count(), "seconds": round(time.perf_counter() - t0, 3)}})


def _log_workers(settings: Settings, security) -> None:
    """With several workers, say so at startup and warn about the settings that make one worker's view differ from the next one's.
    What is shared and what is not: README "Several workers"."""
    if settings.workers <= 1:
        return
    log = logging.getLogger("gateway")
    log.info("workers", extra={"fields": {"workers": settings.workers}})
    if metrics.multiprocess_dir() is None:
        log.warning("metrics_per_worker", extra={"fields": {
            "advice": "start the gateway with python -m app.serve: otherwise /metrics shows only the worker that happens to answer the scrape"}})
    audit = security.cfg.audit
    if audit.enabled and not audit.redis_stream:
        log.warning("audit_query_per_worker", extra={"fields": {
            "advice": "set AUDIT_REDIS_STREAM=true: otherwise GET /v1/audit shows only the events of the worker that answers it"}})


def create_app(
    settings: Settings | None = None,
    providers: dict[str, LLMProvider] | None = None,
    pricing: Pricing | None = None,
    cache: CacheService | None = None,
    limits: LimitService | None = None,
    reliability: Reliability | None = None,
    env: Mapping[str, str] | None = None,
    key_store: KeyStore | None = None,
    audit: AuditLog | None = None,
) -> FastAPI:
    if env is None:
        load_dotenv()
        env = os.environ
    settings = settings or load_settings(env)
    setup_logging(settings.log_level)
    security = build_security(settings, env, store=key_store, audit=audit)    # first: a missing/weak admin key stops startup here
    _log_workers(settings, security)
    pricing = pricing or load_pricing(settings.pricing_file)
    providers = providers if providers is not None else build_providers(settings, env)

    if cache is None and settings.cache.enabled:
        cc = settings.cache
        verifier = (CrossEncoderVerifier(cc.verifier_model, cc.verifier_revision, cc.verifier_timeout_ms / 1000, cc.verifier_concurrency)
                    if cc.verifier_enabled and cc.semantic_enabled else None)       # no semantic cache, nothing to verify
        cache = CacheService(
            connect_redis(cc.redis_url, cc.redis_max_connections),
            SentenceTransformerEmbedder(cc.embedding_model, cc.embedding_threads, cc.embedding_max_batch),
            cc,
            verifier,
        )

    router: ModelRouter | None = None            # assigned below; the lifespan reads them when the app starts
    stats_persistence: StatsPersistence | None = None
    quality = None                               # the live quality sampler (off unless config/quality.yaml enables it)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        loaded_models = False
        if cache is not None:
            if hasattr(cache.embedder, "load") and not getattr(cache.embedder, "loaded", True):
                await asyncio.to_thread(cache.embedder.load)  # load the model before serving traffic
                loaded_models = True
            verifier = getattr(cache, "verifier", None)
            if verifier is not None and hasattr(verifier, "load") and not getattr(verifier, "loaded", True):
                try:
                    await asyncio.to_thread(verifier.load)
                    loaded_models = True
                except Exception as exc:  # stay available: without a verifier every semantic candidate is declined, exact hits still work
                    logging.getLogger("gateway.cache").error(
                        "cache_verifier_unavailable_at_startup", extra={"fields": {"error": f"{type(exc).__name__}: {exc}"[:200]}})
            try:
                await cache.ensure_index()
            except Exception as exc:  # Redis not up yet: stay available, retry lazily
                logging.getLogger("gateway.cache").warning(
                    "cache_unavailable_at_startup", extra={"fields": {"error": type(exc).__name__}})
        if stats_persistence is not None and router is not None:
            await stats_persistence.load(router.stats)    # resume the routing engine's history
        if quality is not None:
            await quality.start()
        frozen = loaded_models and settings.gc_freeze
        if frozen:
            _freeze_startup_heap()
        yield
        if frozen:
            gc.unfreeze()                                 # the next app in this process (tests, the evaluation) starts from a normal collector
        if quality is not None:
            await quality.stop()                          # before the providers close: the judge uses them
        if stats_persistence is not None and router is not None:
            await stats_persistence.maybe_save(router.stats, force=True)
            await stats_persistence.aclose()
        for p in providers.values():
            await p.aclose()
        if cache is not None:
            await cache.aclose()
        if limits is not None:
            await limits.aclose()
        await security.aclose()

    app = FastAPI(title="Intelligent LLM Gateway", version="0.1.0", lifespan=lifespan)
    app.state.security = security
    reliability = reliability or Reliability(settings.reliability)
    if limits is None and settings.limits_enabled:
        limits = LimitService(connect_redis(settings.cache.redis_url, settings.cache.redis_max_connections), load_limits(settings.limits_config),
                              f"{settings.cache.prefix}-limits")  # separate prefix: cache invalidation never touches it
    if settings.routing_enabled:
        routing_cfg = load_routing(settings.routing_config, env)
        profiles = load_profiles(routing_cfg.profiles_path, pricing)
        ml = None
        if routing_cfg.classifier == "ml":
            try:
                from router.predict import MLClassifier
                ml = MLClassifier(routing_cfg.ml_model_path)
            except Exception as exc:  # explicit, loud fallback: never silently pretend ML is active
                logging.getLogger("gateway.routing").error(
                    "ml_classifier_unavailable_using_rules",
                    extra={"fields": {"error": f"{type(exc).__name__}: {exc}"[:200]}})
                routing_cfg.classifier = "rules"
        router = ModelRouter(routing_cfg, pricing, set(providers), ml, provider_ok=reliability.available, model_ok=reliability.model_available,
                             cross_tier_fallback=settings.reliability.fallback_cross_tier,
                             stats=StatsRegistry(profiles), profiles=profiles)
        for inversion in router.price_inversions():     # a "cheap" model that is not cheaper than a "strong" one: say so at startup
            logging.getLogger("gateway.routing").warning("routing_price_inversion", extra={"fields": {
                **inversion, "engine": routing_cfg.engine, "require_saving": routing_cfg.require_saving}})
        if settings.routing_stats_persist:
            stats_persistence = StatsPersistence(
                connect_redis(settings.cache.redis_url, settings.cache.redis_max_connections),
                f"{settings.cache.prefix}-routing:stats", settings.routing_stats_flush_s)
    quality = build_quality(load_quality(settings.quality_config, env), pricing, providers, router.stats if router else None,
                            workers=settings.workers)
    app.state.gateway = GatewayService(settings, pricing, providers, cache, router, reliability, limits, stats_persistence, quality)
    if quality is not None:
        quality.after_observe = app.state.gateway._persist_stats      # measured quality survives restarts with the rest of the routing history
    app.include_router(chat.router)
    app.include_router(system.router)
    app.include_router(routing.router)
    app.include_router(keys.router)
    app.include_router(audit_routes.router)
    app.include_router(quality_routes.router)
    app.add_middleware(SecurityMiddleware, security=security)   # inside the metrics middleware below, so refusals are counted too

    _ui = Path(__file__).parent / "static" / "index.html"

    @app.get("/ui", include_in_schema=False)
    async def playground():
        return FileResponse(_ui, media_type="text/html")

    if metrics.load_eval_gauges(settings.eval_summary):
        logging.getLogger("gateway").info("loaded last evaluation summary into eval gauges")

    @app.middleware("http")
    async def http_metrics(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            path = route.path if route is not None else "unmatched"   # route TEMPLATE: bounded label cardinality
            if path != "/metrics":
                metrics.HTTP_REQUESTS.labels(path, str(status)).inc()
                metrics.HTTP_LATENCY.labels(path).observe(time.perf_counter() - start)

    @app.exception_handler(GatewayError)
    async def _gateway_error(request: Request, exc: GatewayError):
        classify_refusal(request, exc)
        return _error_response(exc.status_code, exc.message, exc.code, exc.error_type, exc.retry_after, headers=exc.headers)

    @app.exception_handler(RequestTooLarge)
    async def _too_large(request: Request, exc: RequestTooLarge):
        return too_large_response(request, exc)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        problems, first_param = [], None
        for e in exc.errors():
            loc = ".".join(str(x) for x in e["loc"] if x != "body")
            first_param = first_param or loc
            if e["type"] == "extra_forbidden":
                problems.append(f"unsupported parameter '{loc}'")
            else:
                problems.append(f"{loc}: {e['msg']}")
        return _error_response(
            400, "; ".join(problems), "invalid_request", "invalid_request_error", param=first_param
        )

    return app
