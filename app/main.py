"""FastAPI entry point.  Run:  uvicorn app.main:create_app --factory --reload"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Mapping

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .config import Pricing, Settings, load_pricing, load_settings, setup_logging
from .errors import GatewayError
from .providers import LLMProvider, build_providers
from .routes import chat, system
from .services.gateway import GatewayService


def _error_response(status: int, message: str, code: str, error_type: str, retry_after=None, param=None):
    headers = {"Retry-After": str(int(-(-retry_after // 1)))} if retry_after is not None else None
    body = {"error": {"message": message, "type": error_type, "code": code, "param": param}}
    return JSONResponse(body, status_code=status, headers=headers)


def create_app(
    settings: Settings | None = None,
    providers: dict[str, LLMProvider] | None = None,
    pricing: Pricing | None = None,
    env: Mapping[str, str] | None = None,
) -> FastAPI:
    if env is None:
        load_dotenv()
        env = os.environ
    settings = settings or load_settings(env)
    setup_logging(settings.log_level)
    pricing = pricing or load_pricing(settings.pricing_file)
    providers = providers if providers is not None else build_providers(settings, env)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        for p in providers.values():
            await p.aclose()

    app = FastAPI(title="Intelligent LLM Gateway", version="0.1.0", lifespan=lifespan)
    app.state.gateway = GatewayService(settings, pricing, providers)
    app.include_router(chat.router)
    app.include_router(system.router)

    @app.exception_handler(GatewayError)
    async def _gateway_error(_: Request, exc: GatewayError):
        return _error_response(exc.status_code, exc.message, exc.code, exc.error_type, exc.retry_after)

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
