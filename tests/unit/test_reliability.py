import pytest

from app.config import ReliabilitySettings
from app.errors import CIRCUIT_OPEN, ProviderError
from app.providers.base import Completion, HealthStatus, LLMProvider
from app.schemas.chat import ChatCompletionRequest
from app.services.reliability import CircuitBreaker, Reliability

REQ = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}])
OK = Completion("ok", "stop", 3, 2)


class Scripted(LLMProvider):
    """Provider that plays back a list of outcomes (Completion or ProviderError)."""

    def __init__(self, outcomes, name="p"):
        self.name, self.outcomes, self.calls = name, list(outcomes), 0

    async def complete(self, request, model):
        self.calls += 1
        out = self.outcomes.pop(0) if self.outcomes else self.outcomes_default
        if isinstance(out, Exception):
            raise out
        return out

    outcomes_default = OK

    async def health_check(self):
        return HealthStatus(self.name, True, 0.0)


def err(kind="unavailable", retry_after=None):
    return ProviderError("p", kind, kind=kind, retryable=kind not in ("bad_request", "auth"), retry_after=retry_after)


class Clock:
    def __init__(self):
        self.t, self.slept = 1000.0, []

    def __call__(self):
        return self.t

    async def sleep(self, s):
        self.slept.append(round(s, 6))
        self.t += s


def make(**cfg):
    clock = Clock()
    cfg = {"backoff_jitter": 0.0, **cfg}
    return Reliability(ReliabilitySettings(**cfg), clock=clock, sleep=clock.sleep), clock


async def test_retries_with_exponential_backoff_then_succeeds():
    rel, clock = make()
    p = Scripted([err("unavailable"), err("timeout"), OK])
    completion, latency, attempts = await rel.call(p, REQ, "m")
    assert completion is OK and attempts == 3 and p.calls == 3
    assert clock.slept == [0.5, 1.0]                      # base * 2^(attempt-1)


async def test_gives_up_after_max_attempts_and_raises_the_last_error():
    rel, clock = make(max_attempts=3)
    p = Scripted([err("unavailable")] * 5)
    with pytest.raises(ProviderError) as ei:
        await rel.call(p, REQ, "m")
    assert ei.value.kind == "unavailable" and p.calls == 3 and len(clock.slept) == 2   # never retries forever


async def test_backoff_is_capped():
    rel, clock = make(max_attempts=6, backoff_base_s=1, backoff_max_s=3, breaker_failure_threshold=99)
    with pytest.raises(ProviderError):
        await rel.call(Scripted([err("timeout")] * 6), REQ, "m")
    assert clock.slept == [1, 2, 3, 3, 3]


@pytest.mark.parametrize("kind", ["bad_request", "auth"])
async def test_non_retryable_errors_are_not_retried(kind):
    rel, clock = make()
    p = Scripted([err(kind), OK])
    with pytest.raises(ProviderError):
        await rel.call(p, REQ, "m")
    assert p.calls == 1 and clock.slept == []
    assert rel.breaker("p").failures == 0 and rel.breaker("p").state == "closed"   # the provider answered; not a health signal


async def test_retry_after_is_respected_when_short():
    rel, clock = make()
    await rel.call(Scripted([err("rate_limit", retry_after=3.0), OK]), REQ, "m")
    assert clock.slept == [3.0]                            # longer than the 0.5s backoff, so Retry-After wins


async def test_long_retry_after_stops_retrying_so_caller_can_fail_over():
    rel, clock = make(max_retry_after_wait_s=10)
    p = Scripted([err("rate_limit", retry_after=60.0), OK])
    with pytest.raises(ProviderError) as ei:
        await rel.call(p, REQ, "m")
    assert ei.value.kind == "rate_limit" and p.calls == 1 and clock.slept == []


async def test_retryable_kinds_are_configurable():
    rel, clock = make(retryable_kinds=["timeout"])
    p = Scripted([err("unavailable"), OK])
    with pytest.raises(ProviderError):
        await rel.call(p, REQ, "m")
    assert p.calls == 1 and rel.is_retryable(err("timeout")) and not rel.is_retryable(err("unavailable"))


async def test_circuit_opens_after_consecutive_failures_and_fails_fast():
    rel, clock = make(max_attempts=1, breaker_failure_threshold=3, breaker_open_s=30)
    p = Scripted([err("unavailable")] * 3)
    for _ in range(3):
        with pytest.raises(ProviderError):
            await rel.call(p, REQ, "m")
    assert rel.breaker("p").state == "open" and not rel.available("p")
    with pytest.raises(ProviderError) as ei:
        await rel.call(p, REQ, "m")
    assert ei.value.kind == CIRCUIT_OPEN and p.calls == 3 and 0 < ei.value.retry_after <= 30   # provider NOT called
    assert rel.is_retryable(ei.value)                      # so the gateway may fall back


async def test_half_open_probe_closes_on_success_and_reopens_on_failure():
    rel, clock = make(max_attempts=1, breaker_failure_threshold=2, breaker_open_s=30)
    p = Scripted([err("timeout")] * 2 + [OK])
    for _ in range(2):
        with pytest.raises(ProviderError):
            await rel.call(p, REQ, "m")
    clock.t += 31
    assert rel.available("p")                              # cool-down elapsed: routing may try it again
    await rel.call(p, REQ, "m")                            # the probe succeeds
    assert rel.breaker("p").state == "closed" and rel.breaker("p").failures == 0

    q = Scripted([err("timeout")] * 3)
    rel2, clock2 = make(max_attempts=1, breaker_failure_threshold=2, breaker_open_s=30)
    for _ in range(2):
        with pytest.raises(ProviderError):
            await rel2.call(q, REQ, "m")
    clock2.t += 31
    with pytest.raises(ProviderError):
        await rel2.call(q, REQ, "m")                       # failed probe -> open again immediately
    assert rel2.breaker("p").state == "open" and q.calls == 3


def test_only_one_probe_in_half_open():
    clock = Clock()
    br = CircuitBreaker(1, 10, clock)
    br.record_failure()
    clock.t += 11
    assert br.allow() is True and br.state == "half_open"
    assert br.allow() is False                             # second concurrent request is rejected


async def test_breaker_opening_mid_retry_loop_stops_further_attempts():
    rel, clock = make(max_attempts=5, breaker_failure_threshold=2)
    p = Scripted([err("unavailable")] * 5)
    with pytest.raises(ProviderError) as ei:
        await rel.call(p, REQ, "m")
    assert p.calls == 2 and ei.value.kind == "unavailable"  # real error surfaces, not circuit_open


async def test_breakers_are_per_provider():
    rel, _ = make(max_attempts=1, breaker_failure_threshold=1)
    with pytest.raises(ProviderError):
        await rel.call(Scripted([err("timeout")], name="a"), REQ, "m")
    assert not rel.available("a") and rel.available("b")


def unavailable():
    return ProviderError("p", "model gone", kind="model_unavailable", retryable=False, status_code=404)


async def test_model_unavailable_is_not_retried_but_allows_fallback():
    rel, clock = make()
    p = Scripted([unavailable(), OK])
    with pytest.raises(ProviderError):
        await rel.call(p, REQ, "m")
    assert p.calls == 1 and clock.slept == []                          # retrying the same dead model is pointless
    assert not rel.is_retryable(unavailable()) and rel.can_fall_back(unavailable())
    assert rel.breaker("p").state == "closed" and rel.breaker("p").failures == 0   # the provider itself is healthy
    assert not rel.can_fall_back(err("bad_request")) and not rel.can_fall_back(err("auth"))


async def test_unavailable_models_are_remembered_then_forgiven():
    rel, clock = make()
    assert rel.model_available("m")
    rel.mark_model_unavailable("m", for_s=600)
    assert not rel.model_available("m") and rel.model_available("other")
    clock.t += 601
    assert rel.model_available("m")                                    # provider may re-enable models: we try again later


def test_http_404_is_classified_as_model_unavailable():
    from app.errors import error_from_http
    e = error_from_http("gemini", 404, {}, '{"error":{"message":"model no longer available to new users"}}')
    assert e.kind == "model_unavailable" and not e.retryable and e.status_code == 404
    assert error_from_http("x", 400, {}, "").kind == "bad_request" and error_from_http("x", 401, {}, "").kind == "auth"


async def test_rate_limits_do_not_trip_the_circuit_breaker():
    rel, clock = make(max_attempts=1, breaker_failure_threshold=2)
    p = Scripted([err("rate_limit", retry_after=60.0)] * 6)
    for _ in range(6):
        with pytest.raises(ProviderError):
            await rel.call(p, REQ, "m")
    assert p.calls == 6                                                 # the provider was still asked every time (never fast-failed)
    assert rel.breaker("p").state == "closed" and rel.breaker("p").failures == 0 and rel.available("p")


async def test_real_failures_still_trip_the_breaker_after_rate_limits():
    rel, clock = make(max_attempts=1, breaker_failure_threshold=2)
    p = Scripted([err("rate_limit")] * 3 + [err("timeout")] * 2)
    for _ in range(5):
        with pytest.raises(ProviderError):
            await rel.call(p, REQ, "m")
    assert rel.breaker("p").state == "open"                             # only the two timeouts counted
