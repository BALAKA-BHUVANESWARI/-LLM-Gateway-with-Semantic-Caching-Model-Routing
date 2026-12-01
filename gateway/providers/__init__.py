"""Provider factory."""
from __future__ import annotations

import logging
from typing import Mapping

from ..config import Settings
from .base import LLMProvider
from .gemini import GeminiProvider
from .groq import GroqProvider
from .mock import MockProvider

log = logging.getLogger("gateway.providers")

__all__ = ["LLMProvider", "build_providers"]


def build_providers(settings: Settings, env: Mapping[str, str]) -> dict[str, LLMProvider]:
    """Instantiate providers listed in the routing order. Keys come from env only.
    Providers whose API key is missing are skipped (with a warning)."""
    providers: dict[str, LLMProvider] = {}
    for name in settings.routing.order:
        if name in providers:
            continue
        if name == "mock":
            providers[name] = MockProvider(settings.providers.mock)
            continue
        cfg = getattr(settings.providers, name)
        key = env.get(cfg.api_key_env)
        if not key:
            log.warning("%s skipped: environment variable %s is not set", name, cfg.api_key_env)
            continue
        cls = GroqProvider if name == "groq" else GeminiProvider
        providers[name] = cls(
            model=cfg.model,
            base_url=cfg.base_url,
            api_key=key,
            timeout_s=cfg.timeout_s,
            pricing=cfg.pricing,
        )
    return providers
