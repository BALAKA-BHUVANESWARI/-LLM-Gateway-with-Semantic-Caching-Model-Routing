"""Provider factory."""
from __future__ import annotations

import logging
from typing import Mapping

from ..config import PROVIDER_ENDPOINTS, Settings
from ..security.credentials import read_secret
from .anthropic import AnthropicProvider
from .base import LLMProvider
from .gemini import GeminiProvider
from .mock import MockProvider
from .openai import OpenAIProvider

log = logging.getLogger("gateway.providers")

__all__ = ["LLMProvider", "build_providers"]

_CLASSES = {
    "openai": OpenAIProvider,
    "groq": OpenAIProvider,  # OpenAI-compatible API, different base URL and key
    "anthropic": AnthropicProvider,
    "gemini": GeminiProvider,
}


def build_providers(settings: Settings, env: Mapping[str, str]) -> dict[str, LLMProvider]:
    """The mock provider is always available; real providers only when their key is set."""
    providers: dict[str, LLMProvider] = {"mock": MockProvider(settings.mock)}
    for name, (key_var, url_var, default_url) in PROVIDER_ENDPOINTS.items():
        key = read_secret(env, key_var)   # KEY or KEY_FILE (Docker/Kubernetes secrets); the value is registered for log scrubbing
        if not key:
            log.info("provider disabled (env var not set)", extra={"fields": {"provider": name, "env_var": key_var}})
            continue
        extra = {}
        if name == "groq" and env.get("GROQ_REASONING_EFFORT"):   # low | medium | high: fewer hidden reasoning tokens
            extra["reasoning_effort"] = env["GROQ_REASONING_EFFORT"]
        providers[name] = _CLASSES[name](
            base_url=env.get(url_var) or default_url,
            api_key=key,
            timeout_s=settings.provider_timeout_s,
            name=name,
            **({"extra_body": extra} if extra else {}),
        )
    return providers
