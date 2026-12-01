"""In-memory per-provider usage, latency, error and cost tracking."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field


@dataclass
class ProviderStats:
    requests: int = 0
    successes: int = 0
    failures: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    errors: Counter = field(default_factory=Counter)
    latencies_ms: deque = field(default_factory=lambda: deque(maxlen=500))


class Metrics:
    def __init__(self) -> None:
        self._stats: dict[str, ProviderStats] = defaultdict(ProviderStats)

    def record_success(
        self, provider: str, latency_ms: float, prompt: int, completion: int, cost: float | None
    ) -> None:
        s = self._stats[provider]
        s.requests += 1
        s.successes += 1
        s.prompt_tokens += prompt
        s.completion_tokens += completion
        s.estimated_cost_usd += cost or 0.0
        s.latencies_ms.append(latency_ms)

    def record_failure(self, provider: str, kind: str, latency_ms: float) -> None:
        s = self._stats[provider]
        s.requests += 1
        s.failures += 1
        s.errors[kind] += 1
        s.latencies_ms.append(latency_ms)

    def snapshot(self) -> dict:
        out = {}
        for name, s in self._stats.items():
            lat = sorted(s.latencies_ms)
            out[name] = {
                "requests": s.requests,
                "successes": s.successes,
                "failures": s.failures,
                "errors": dict(s.errors),
                "prompt_tokens": s.prompt_tokens,
                "completion_tokens": s.completion_tokens,
                "estimated_cost_usd": round(s.estimated_cost_usd, 8),
                "latency_ms_avg": round(sum(lat) / len(lat), 2) if lat else None,
                "latency_ms_p95": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 2) if lat else None,
            }
        return out
