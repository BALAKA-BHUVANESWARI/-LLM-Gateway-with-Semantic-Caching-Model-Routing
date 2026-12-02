import pytest

from app.config import load_pricing
from app.routing.profiles import ProfileBook
from app.routing.stats import P95_FACTOR, RATE_LIMIT_WEIGHT, StatsRegistry

PRICING = load_pricing("config/pricing.yaml")
M = "gpt-4o-mini"        # cheap tier: priors easy 1500 ms / 350 tokens / quality .92, hard 3500 ms / 900 tokens / .60


class Clock:
    def __init__(self, now: float = 1_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def make(**kw):
    clock = Clock()
    return StatsRegistry(ProfileBook(PRICING), clock=clock, **kw), clock


def ok(stats, model=M, complexity="easy", latency=1000.0, out=100, n=1, **kw):
    for _ in range(n):
        stats.observe(model, complexity, latency_ms=latency, prompt_tokens=20, completion_tokens=out, cost_usd=0.0001, **kw)


def test_without_history_the_estimate_is_the_prior():
    stats, _ = make()
    e = stats.estimate(M, "easy")
    assert (e.quality, e.latency_p50_ms, e.out_tokens, e.error_rate, e.n) == (0.92, 1500, 350, 0.0, 0)
    assert e.latency_p95_ms == 1500 * P95_FACTOR
    assert set(e.sources.values()) == {"prior"}


def test_history_is_blended_with_the_prior_by_sample_count():
    stats, _ = make()
    ok(stats, latency=1000, out=100, n=20)
    e = stats.estimate(M, "easy")
    assert e.latency_p50_ms == pytest.approx((5 * 1500 + 20 * 1000) / 25)     # (k*prior + n*observed) / (k + n)
    assert e.out_tokens == pytest.approx((5 * 350 + 20 * 100) / 25)
    assert e.n == 20 and e.sources["latency"] == "blend" and e.sources["tokens"] == "blend"
    assert e.sources["quality"] == "prior"                                    # no quality score was ever recorded


def test_more_history_means_less_prior():
    few, _ = make()
    many, _ = make()
    ok(few, latency=1000, n=5)
    ok(many, latency=1000, n=200)
    assert abs(many.estimate(M, "easy").latency_p50_ms - 1000) < abs(few.estimate(M, "easy").latency_p50_ms - 1000)


def test_complexity_series_is_used_once_it_has_enough_samples():
    stats, _ = make()
    ok(stats, complexity="easy", latency=200, n=10)
    ok(stats, complexity="hard", latency=9000, n=10)
    easy, hard = stats.estimate(M, "easy"), stats.estimate(M, "hard")
    assert easy.latency_p50_ms < 1000 < hard.latency_p50_ms        # each bucket reflects its own queries


def test_a_thin_bucket_borrows_the_all_series():
    stats, _ = make()
    ok(stats, complexity="easy", latency=200, n=20)
    ok(stats, complexity="hard", latency=9000, n=2)               # fewer than min_bucket_n hard samples
    hard = stats.estimate(M, "hard")
    assert hard.n == 22                                           # fell back to the "all" series (20 easy + 2 hard)
    assert hard.latency_p50_ms < 3500                             # dominated by the many fast easy requests


def test_unclassified_requests_feed_only_the_all_series():
    stats, _ = make()
    ok(stats, complexity="n/a", n=3)
    assert set(stats.summary()[M]) == {"all"}


def test_p95_needs_ten_samples_before_it_is_measured():
    stats, _ = make()
    ok(stats, latency=1000, n=9)
    assert stats.estimate(M, "easy").latency_p95_ms == pytest.approx(
        (5 * 1500 * P95_FACTOR + 9 * 1000 * P95_FACTOR) / 14)      # p50 * factor stands in for the p95
    stats, _ = make()
    for ms in [100] * 18 + [5000, 5000]:
        ok(stats, latency=ms)
    assert stats.summary()[M]["easy"]["latency_ms"]["p95"] > 1000


def test_failures_raise_the_error_rate_and_it_fades_with_time():
    stats, clock = make(half_life_s=120.0, fail_alpha=0.15)
    assert stats.error_rate(M) == 0.0
    stats.observe_failure(M, "easy", "unavailable")
    assert stats.error_rate(M) == pytest.approx(0.15)
    clock.now += 120
    assert stats.error_rate(M) == pytest.approx(0.075)            # one half-life
    clock.now += 12_000
    assert stats.error_rate(M) < 1e-6


def test_successes_dilute_the_error_rate():
    stats, _ = make()
    for _ in range(5):
        stats.observe_failure(M, "easy", "timeout")
    before = stats.error_rate(M)
    ok(stats, n=10)
    assert stats.error_rate(M) < before / 2


def test_a_rate_limit_counts_as_half_a_failure():
    stats, _ = make(fail_alpha=0.2)
    stats.observe_failure("gpt-4o", "hard", "rate_limit")
    stats.observe_failure("claude-sonnet-4-5", "hard", "timeout")
    assert stats.error_rate("gpt-4o") == pytest.approx(stats.error_rate("claude-sonnet-4-5") * RATE_LIMIT_WEIGHT)
    s = stats.summary()["gpt-4o"]["all"]
    assert s["failures"] == 1 and s["rate_limited"] == 1


def test_quality_scores_blend_with_the_prior():
    stats, _ = make(quality_strength=10.0)
    for _ in range(10):
        stats.observe_quality(M, "hard", 1.0)
    e = stats.estimate(M, "hard")
    assert e.quality == pytest.approx((10 * 0.60 + 10 * 1.0) / 20) and e.sources["quality"] == "blend"
    assert stats.estimate(M, "easy").quality == 0.92              # the other complexity is untouched


def test_quality_scores_use_a_sliding_window_of_about_100():
    stats, _ = make()
    for _ in range(150):
        stats.observe_quality(M, "easy", 0.0)
    for _ in range(100):
        stats.observe_quality(M, "easy", 1.0)
    s = stats.summary()[M]["easy"]["quality"]
    assert s["n"] == 100 and s["mean"] > 0.6                       # old zeros are forgotten, not averaged in forever


@pytest.mark.parametrize("complexity, score", [("n/a", 0.5), ("all", 0.5), ("easy", 1.2), ("easy", -0.1)])
def test_bad_quality_input_is_rejected(complexity, score):
    stats, _ = make()
    with pytest.raises(ValueError):
        stats.observe_quality(M, complexity, score)


def test_the_window_keeps_only_recent_requests():
    stats, _ = make(window=5)
    ok(stats, latency=9000, n=5)
    ok(stats, latency=100, n=5)
    assert stats.summary()[M]["all"]["latency_ms"] == {"p50": 100.0, "p95": 100.0, "samples": 5}


def test_truncated_answers_are_counted():
    stats, _ = make()
    ok(stats, finish_reason="length", n=2)
    ok(stats, n=1)
    assert stats.summary()[M]["all"]["truncated"] == 2


def test_snapshot_restore_roundtrip_keeps_every_estimate():
    stats, clock = make()
    ok(stats, latency=700, out=50, n=12)
    ok(stats, "gpt-4o", "hard", latency=4000, n=7)
    stats.observe_failure("gpt-4o", "hard", "unavailable")
    stats.observe_quality(M, "easy", 0.5)
    fresh = StatsRegistry(ProfileBook(PRICING), clock=clock)
    assert fresh.restore(stats.snapshot()) == len(stats.snapshot()["series"])
    assert not fresh.dirty
    for model, complexity in ((M, "easy"), (M, "hard"), ("gpt-4o", "hard")):
        assert fresh.estimate(model, complexity) == stats.estimate(model, complexity)
    assert fresh.error_rate("gpt-4o") == pytest.approx(stats.error_rate("gpt-4o"))


def test_restore_skips_models_that_are_no_longer_configured_and_rejects_foreign_data():
    stats, clock = make()
    ok(stats, n=3)
    snap = stats.snapshot()
    snap["series"]["retired-model|all"] = snap["series"][f"{M}|all"]
    fresh = StatsRegistry(ProfileBook(PRICING), clock=clock)
    assert fresh.restore(snap) == 2                                # gpt-4o-mini's "all" and "easy" series only
    assert "retired-model" not in fresh.summary()
    for bad in ({"version": 99, "series": {}}, {"series": {}}, "garbage", None):
        with pytest.raises(ValueError):
            fresh.restore(bad)


def test_every_write_marks_the_registry_dirty_for_persistence():
    stats, _ = make()
    assert not stats.dirty
    ok(stats)
    assert stats.dirty
    stats.dirty = False
    stats.observe_failure(M, "easy", "timeout")
    assert stats.dirty
    stats.dirty = False
    stats.observe_quality(M, "easy", 0.5)
    assert stats.dirty


def test_summary_reports_measured_numbers_only():
    stats, _ = make()
    stats.observe_quality(M, "easy", 0.8)                          # a quality-only series has no latency
    ok(stats, latency=500, out=40, n=3)
    s = stats.summary()[M]
    assert s["easy"]["quality"]["mean"] == pytest.approx(0.8)
    assert s["all"]["latency_ms"]["samples"] == 3 and s["all"]["avg_output_tokens"] == 40.0
    assert "gpt-4o" not in stats.summary()                         # nothing observed: nothing reported
