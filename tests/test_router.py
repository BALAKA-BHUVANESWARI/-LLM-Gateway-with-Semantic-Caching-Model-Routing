import pytest

from gateway.config import MockSettings, RoutingSettings
from gateway.errors import AllProvidersFailed, ProviderError, RoutingError
from gateway.providers.mock import MockProvider
from gateway.router import Router
from gateway.schemas import ChatCompletionRequest


class Clock:
    def __init__(self):
        self.t = 100.0
        self.slept = []

    def __call__(self):
        return self.t

    async def sleep(self, s):
        self.slept.append(s)
        self.t += s


def mk(primary: dict, secondary: dict | None = None, **routing):
    """Two mock providers registered under groq/gemini names."""
    a, b = MockProvider(MockSettings(**primary)), MockProvider(MockSettings(**(secondary or {})))
    a.name, b.name = "groq", "gemini"
    clock = Clock()
    r = Router({"groq": a, "gemini": b}, RoutingSettings(**routing), clock=clock, sleep=clock.sleep)
    return r, a, b, clock


def req(model=None):
    return ChatCompletionRequest(model=model, messages=[{"role": "user", "content": "hello"}])


async def test_success_uses_only_primary():
    r, a, b, _ = mk({})
    resp = await r.chat(req())
    assert resp.gateway.provider == "groq" and not resp.gateway.fallback_used
    assert (a.calls, b.calls) == (1, 0)  # no parallel / unnecessary second call


@pytest.mark.parametrize("mode", ["timeout", "rate_limit", "failure"])
async def test_falls_back_on_retryable(mode):
    r, a, b, _ = mk({"mode": mode})
    resp = await r.chat(req())
    assert resp.gateway.provider == "gemini" and resp.gateway.fallback_used
    assert [x.ok for x in resp.gateway.attempts] == [False, True]
    assert (a.calls, b.calls) == (1, 1)


async def test_no_fallback_on_non_retryable():
    r, a, b, _ = mk({"mode": "bad_request"})
    with pytest.raises(ProviderError):
        await r.chat(req())
    assert (a.calls, b.calls) == (1, 0)


async def test_rate_limited_provider_is_skipped_during_cooldown():
    r, a, b, clock = mk({"mode": "rate_limit", "retry_after_s": 10})
    await r.chat(req())
    await r.chat(req())  # groq still cooling down -> not called again
    assert (a.calls, b.calls) == (1, 2)
    clock.t += 11
    await r.chat(req())
    assert a.calls == 2


async def test_waits_for_short_retry_after_when_nothing_else_available():
    a = MockProvider(MockSettings(script=["rate_limit"], retry_after_s=2))
    a.name = "groq"
    clock = Clock()
    r = Router({"groq": a}, RoutingSettings(order=["groq"]), clock=clock, sleep=clock.sleep)
    resp = await r.chat(req())
    assert clock.slept == [2]  # honoured Retry-After exactly
    assert resp.gateway.provider == "groq" and a.calls == 2


async def test_does_not_wait_for_long_retry_after():
    r, a, b, clock = mk(
        {"mode": "rate_limit", "retry_after_s": 120}, {"mode": "rate_limit", "retry_after_s": 90}
    )
    with pytest.raises(AllProvidersFailed) as ei:
        await r.chat(req())
    assert clock.slept == []
    assert ei.value.http_status == 429 and ei.value.retry_after == 90


async def test_all_failed_status_codes():
    r, *_ = mk({"mode": "timeout"}, {"mode": "timeout"}, retry_rounds=0)
    with pytest.raises(AllProvidersFailed) as ei:
        await r.chat(req())
    assert ei.value.http_status == 504
    r, *_ = mk({"mode": "failure"}, {"mode": "timeout"}, retry_rounds=0)
    with pytest.raises(AllProvidersFailed) as ei:
        await r.chat(req())
    assert ei.value.http_status == 502


async def test_model_pinning_and_overrides():
    r, a, b, _ = mk({"mode": "failure"})
    with pytest.raises(AllProvidersFailed):  # pinned: no fallback to gemini
        await r.chat(req("groq/some-model"))
    assert b.calls == 0
    resp = await r.chat(req("gemini/custom"))
    assert resp.model == "custom"
    with pytest.raises(RoutingError):
        await Router({"groq": a}, RoutingSettings()).chat(req("gemini/x"))


async def test_metrics_and_health():
    r, a, b, _ = mk({"mode": "failure"})
    await r.chat(req())
    snap = r.metrics.snapshot()
    assert snap["groq"]["failures"] == 1 and snap["groq"]["errors"] == {"unavailable": 1}
    assert snap["gemini"]["successes"] == 1 and snap["gemini"]["prompt_tokens"] > 0
    assert snap["gemini"]["estimated_cost_usd"] == 0.0 or snap["gemini"]["estimated_cost_usd"] > 0
    h = await r.health()
    assert h["groq"]["in_cooldown"] and not h["groq"]["healthy"]
    assert h["gemini"]["healthy"]
