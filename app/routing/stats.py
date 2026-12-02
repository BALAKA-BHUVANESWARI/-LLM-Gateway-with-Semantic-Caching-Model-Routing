"""Rolling per-model statistics: the "historical metrics" behind the scored routing engine.

For every model we remember a window of recent successful requests (latency, tokens, cost), a recent failure rate
that fades with time, and optional quality scores. `estimate()` turns that into what the engine needs for ONE request:
expected quality, latency, output length and failure rate, always blended with the prior beliefs from
config/model_profiles.yaml:

    estimate = (k * prior + n * observed) / (k + n)

so a model with no history behaves like its prior, and a model with plenty of history behaves like its measurements.
Statistics are kept per (model, complexity) with an "all" series that every request also feeds; a complexity series is
trusted once it holds `min_bucket_n` samples, otherwise the "all" series stands in.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from .profiles import COMPLEXITIES, ProfileBook

P95_FACTOR = 2.0     # assumed p95/p50 ratio for priors and for series too short to measure a p95
RATE_LIMIT_WEIGHT = 0.5   # a 429 counts as half a failure: a capacity signal, not proof the model is unhealthy
SNAPSHOT_VERSION = 1


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("no values")
    idx = q / 100 * (len(sorted_values) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (idx - lo)


@dataclass
class Series:
    """Observations for one (model, bucket)."""
    window: int = 200
    lat: deque = field(default_factory=deque)       # latency_ms of recent successful requests
    out: deque = field(default_factory=deque)       # billed output tokens
    inp: deque = field(default_factory=deque)       # input tokens
    cost: deque = field(default_factory=deque)      # USD
    ok: int = 0
    failures: int = 0
    rate_limited: int = 0
    truncated: int = 0                              # finish_reason == "length"
    fail_ewma: float = 0.0
    fail_ts: float = 0.0
    q_mean: float = 0.0
    q_n: float = 0.0

    def __post_init__(self) -> None:
        for name in ("lat", "out", "inp", "cost"):
            setattr(self, name, deque(getattr(self, name), maxlen=self.window))

    def p(self, q: float) -> float | None:
        return _percentile(sorted(self.lat), q) if self.lat else None

    @staticmethod
    def _mean(values) -> float | None:
        return sum(values) / len(values) if values else None

    def to_dict(self) -> dict:
        return {"lat": list(self.lat), "out": list(self.out), "inp": list(self.inp), "cost": list(self.cost),
                "ok": self.ok, "failures": self.failures, "rate_limited": self.rate_limited, "truncated": self.truncated,
                "fail_ewma": self.fail_ewma, "fail_ts": self.fail_ts, "q_mean": self.q_mean, "q_n": self.q_n}

    @classmethod
    def from_dict(cls, d: dict, window: int) -> "Series":
        s = cls(window=window)
        for name in ("lat", "out", "inp", "cost"):
            for v in d.get(name, [])[-window:]:
                getattr(s, name).append(float(v))
        for name in ("ok", "failures", "rate_limited", "truncated"):
            setattr(s, name, int(d.get(name, 0)))
        s.fail_ewma, s.fail_ts = float(d.get("fail_ewma", 0.0)), float(d.get("fail_ts", 0.0))
        s.q_mean, s.q_n = float(d.get("q_mean", 0.0)), float(d.get("q_n", 0.0))
        return s


@dataclass
class Estimate:
    """What the engine expects of one model for one request. `n` is how many measured requests back it up."""
    quality: float
    latency_p50_ms: float
    latency_p95_ms: float
    out_tokens: float
    error_rate: float
    n: int
    sources: dict[str, str]      # per metric: "prior" | "blend" (prior + observed)

    def latency(self, stat: str) -> float:
        return self.latency_p95_ms if stat == "p95" else self.latency_p50_ms


class StatsRegistry:
    def __init__(
        self, profiles: ProfileBook, *, window: int = 200, prior_strength: float = 5.0, quality_strength: float = 10.0,
        min_bucket_n: int = 5, half_life_s: float = 120.0, fail_alpha: float = 0.15,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.profiles = profiles
        self.window, self.k, self.kq = window, prior_strength, quality_strength
        self.min_bucket_n, self.half_life_s, self.fail_alpha = min_bucket_n, half_life_s, fail_alpha
        self.clock = clock
        self._series: dict[tuple[str, str], Series] = {}
        self.dirty = False

    # ---- recording ----------------------------------------------------------------------
    def _get(self, model: str, bucket: str) -> Series:
        key = (model, bucket)
        if key not in self._series:
            self._series[key] = Series(window=self.window)
        return self._series[key]

    def _buckets(self, complexity: str) -> list[str]:
        return ["all", complexity] if complexity in COMPLEXITIES else ["all"]

    def _decayed(self, s: Series, now: float) -> float:
        if self.half_life_s <= 0 or s.fail_ewma <= 0:
            return s.fail_ewma
        return s.fail_ewma * 0.5 ** (max(0.0, now - s.fail_ts) / self.half_life_s)

    def _bump_failure(self, s: Series, target: float, now: float) -> None:
        cur = self._decayed(s, now)
        s.fail_ewma = cur + self.fail_alpha * (target - cur)
        s.fail_ts = now

    def observe(self, model: str, complexity: str, *, latency_ms: float, prompt_tokens: int, completion_tokens: int,
                cost_usd: float, finish_reason: str = "stop") -> None:
        now = self.clock()
        for bucket in self._buckets(complexity):
            s = self._get(model, bucket)
            s.lat.append(float(latency_ms))
            s.out.append(float(completion_tokens))
            s.inp.append(float(prompt_tokens))
            s.cost.append(float(cost_usd))
            s.ok += 1
            s.truncated += finish_reason == "length"
            self._bump_failure(s, 0.0, now)
        self.dirty = True

    def observe_failure(self, model: str, complexity: str, kind: str) -> None:
        now = self.clock()
        for bucket in self._buckets(complexity):
            s = self._get(model, bucket)
            s.failures += 1
            s.rate_limited += kind == "rate_limit"
            self._bump_failure(s, RATE_LIMIT_WEIGHT if kind == "rate_limit" else 1.0, now)
        self.dirty = True

    def observe_quality(self, model: str, complexity: str, score: float) -> None:
        """Feed a measured answer-quality score in 0..1 (an LLM judge, a human rating, a graded benchmark answer)."""
        if complexity not in COMPLEXITIES:
            raise ValueError("quality is tracked per complexity: easy or hard")
        if not 0.0 <= score <= 1.0:
            raise ValueError("quality score must be between 0 and 1")
        s = self._get(model, complexity)
        s.q_n = min(s.q_n + 1, 100.0)                 # a window of ~100 recent scores
        s.q_mean += (score - s.q_mean) / s.q_n
        self.dirty = True

    # ---- reading ------------------------------------------------------------------------
    def error_rate(self, model: str, now: float | None = None) -> float:
        s = self._series.get((model, "all"))
        return self._decayed(s, self.clock() if now is None else now) if s else 0.0

    def median_latency(self, model: str) -> float | None:
        s = self._series.get((model, "all"))
        return s.p(50) if s is not None and s.lat else None

    def estimate(self, model: str, complexity: str) -> Estimate:
        prior = self.profiles.prior(model, complexity)
        own = self._series.get((model, complexity))
        series = own if own is not None and len(own.lat) >= self.min_bucket_n else self._series.get((model, "all"))
        n = len(series.lat) if series else 0
        sources = {"latency": "prior", "tokens": "prior", "quality": "prior"}

        p50 = prior.latency_ms
        p95 = prior.latency_ms * P95_FACTOR
        tokens = prior.out_tokens
        if series is not None and n:
            obs50 = series.p(50)
            obs95 = series.p(95) if n >= 10 else obs50 * P95_FACTOR
            p50 = (self.k * prior.latency_ms + n * obs50) / (self.k + n)
            p95 = (self.k * prior.latency_ms * P95_FACTOR + n * obs95) / (self.k + n)
            tokens = (self.k * prior.out_tokens + n * series._mean(series.out)) / (self.k + n)
            sources["latency"] = sources["tokens"] = "blend"

        quality = prior.quality
        qs = self._series.get((model, complexity)) if complexity in COMPLEXITIES else None
        if qs is not None and qs.q_n > 0:
            quality = (self.kq * prior.quality + qs.q_n * qs.q_mean) / (self.kq + qs.q_n)
            sources["quality"] = "blend"
        return Estimate(quality, p50, max(p95, p50), tokens, self.error_rate(model), n, sources)

    def summary(self) -> dict:
        """Observed numbers per model and bucket, for GET /v1/routing/stats."""
        out: dict[str, dict] = {}
        now = self.clock()
        for (model, bucket), s in sorted(self._series.items()):
            out.setdefault(model, {})[bucket] = {
                "requests_ok": s.ok, "failures": s.failures, "rate_limited": s.rate_limited, "truncated": s.truncated,
                "recent_error_rate": round(self._decayed(s, now), 4),
                "latency_ms": ({"p50": round(s.p(50), 1), "p95": round(s.p(95), 1), "samples": len(s.lat)} if s.lat else None),
                "avg_output_tokens": round(s._mean(s.out), 1) if s.out else None,
                "avg_input_tokens": round(s._mean(s.inp), 1) if s.inp else None,
                "avg_cost_usd": round(s._mean(s.cost), 8) if s.cost else None,
                "quality": ({"mean": round(s.q_mean, 4), "n": s.q_n} if s.q_n else None),
            }
        return out

    # ---- persistence --------------------------------------------------------------------
    def snapshot(self) -> dict:
        return {"version": SNAPSHOT_VERSION, "saved_at": self.clock(),
                "series": {f"{m}|{b}": s.to_dict() for (m, b), s in self._series.items()}}

    def restore(self, data: dict) -> int:
        """Load a snapshot. Entries for models the profile book does not know are skipped. Returns series restored."""
        if not isinstance(data, dict) or data.get("version") != SNAPSHOT_VERSION:
            raise ValueError("unsupported routing statistics snapshot")
        loaded = 0
        for key, raw in (data.get("series") or {}).items():
            model, _, bucket = key.rpartition("|")
            if not model or bucket not in ("all", *COMPLEXITIES) or not self.profiles.has(model):
                continue
            self._series[(model, bucket)] = Series.from_dict(raw, self.window)
            loaded += 1
        self.dirty = False
        return loaded
