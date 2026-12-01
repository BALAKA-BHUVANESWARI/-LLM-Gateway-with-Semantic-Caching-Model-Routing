"""Bulk evaluation against mock providers only (no real API quota used).

    python scripts/bulk_eval.py --n 500 --primary-error-rate 0.3
"""
import argparse
import asyncio

from gateway.config import MockSettings, RoutingSettings
from gateway.errors import AllProvidersFailed
from gateway.providers.mock import MockProvider
from gateway.router import Router
from gateway.schemas import ChatCompletionRequest


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--primary-error-rate", type=float, default=0.3)
    ap.add_argument("--error-mode", default="failure")
    ap.add_argument("--latency-ms", type=float, default=0)
    a = ap.parse_args()

    groq = MockProvider(MockSettings(error_rate=a.primary_error_rate, error_mode=a.error_mode,
                                     latency_ms=a.latency_ms, seed=1, retry_after_s=0))
    gemini = MockProvider(MockSettings(latency_ms=a.latency_ms, seed=2))
    groq.name, gemini.name = "groq", "gemini"
    router = Router({"groq": groq, "gemini": gemini},
                    RoutingSettings(failure_cooldown_s=0, default_cooldown_s=0, max_retry_wait_s=0))
    ok = failed = fallbacks = 0
    for i in range(a.n):
        try:
            r = await router.chat(ChatCompletionRequest(messages=[{"role": "user", "content": f"q{i}"}]))
            ok += 1
            fallbacks += r.gateway.fallback_used
        except AllProvidersFailed:
            failed += 1
    print(f"requests={a.n} ok={ok} failed={failed} fallbacks={fallbacks}")
    for name, s in router.metrics.snapshot().items():
        print(name, s)


asyncio.run(main())
