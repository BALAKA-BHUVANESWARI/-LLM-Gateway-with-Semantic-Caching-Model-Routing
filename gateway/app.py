"""FastAPI app exposing an OpenAI-compatible endpoint.

Run:  uvicorn gateway.app:create_app --factory
"""
from __future__ import annotations

import math
import os
from contextlib import asynccontextmanager
from typing import Mapping

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .config import Settings, load_settings
from .errors import (
    AUTH,
    BAD_REQUEST,
    AllProvidersFailed,
    ProviderError,
    RoutingError,
)
from .metrics import Metrics
from .providers import LLMProvider, build_providers
from .router import Router
from .schemas import ChatCompletionRequest, ChatCompletionResponse


def _error(status: int, message: str, code: str, retry_after: float | None = None, **extra):
    headers = {"Retry-After": str(math.ceil(retry_after))} if retry_after is not None else None
    body = {"error": {"message": message, "type": "gateway_error", "code": code, **extra}}
    return JSONResponse(body, status_code=status, headers=headers)


def create_app(
    settings: Settings | None = None,
    providers: dict[str, LLMProvider] | None = None,
    env: Mapping[str, str] | None = None,
) -> FastAPI:
    if settings is None:
        load_dotenv()
    env = os.environ if env is None else env
    settings = settings or load_settings(env=env)
    providers = providers if providers is not None else build_providers(settings, env)
    metrics = Metrics()
    router = Router(providers, settings.routing, metrics)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        for p in providers.values():
            await p.aclose()

    app = FastAPI(title="LLM Gateway", lifespan=lifespan)
    app.state.router = router

    @app.exception_handler(AllProvidersFailed)
    async def _all_failed(_: Request, exc: AllProvidersFailed):
        msg = (
            "; ".join(e.message for e in exc.errors)
            if exc.errors
            else "no configured providers available"
        )
        return _error(
            exc.http_status, msg, "providers_unavailable", exc.retry_after,
            attempts=[a.model_dump(exclude_none=True) for a in exc.attempts],
        )

    @app.exception_handler(ProviderError)
    async def _provider_error(_: Request, exc: ProviderError):
        if exc.kind == BAD_REQUEST:
            return _error(400, exc.message, "bad_request", provider=exc.provider)
        if exc.kind == AUTH:  # our upstream credentials are wrong: don't blame the caller
            return _error(502, "upstream authentication failed", "upstream_auth", provider=exc.provider)
        return _error(502, exc.message, exc.kind, provider=exc.provider)

    @app.exception_handler(RoutingError)
    async def _routing_error(_: Request, exc: RoutingError):
        return _error(400, str(exc), "invalid_model")

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse, response_model_exclude_none=True)
    async def chat_completions(body: ChatCompletionRequest):
        if body.stream:
            return _error(400, "streaming is not supported by this gateway yet", "stream_unsupported")
        return await router.chat(body)

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [
                {"id": f"{n}/{p.default_model}", "object": "model", "owned_by": n}
                for n, p in providers.items()
            ],
        }

    @app.get("/health")
    async def health():
        return {"status": "ok" if providers else "no_providers", "providers": list(providers)}

    @app.get("/health/providers")
    async def provider_health(refresh: bool = False):
        return await router.health(force=refresh)

    @app.get("/metrics")
    async def get_metrics():
        return metrics.snapshot()

    return app
