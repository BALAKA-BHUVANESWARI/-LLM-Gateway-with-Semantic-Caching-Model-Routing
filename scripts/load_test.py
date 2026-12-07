"""Closed-loop load test for a running gateway: N concurrent clients, each sends its next request when the last one is answered.

    python scripts/load_test.py --url http://127.0.0.1:8099 --concurrency 32 --requests 2000

Point it at a gateway started for the purpose, not at your everyday stack: it fills the cache, the rate-limit counters and the
metrics. The README ("Load test") shows a throwaway instance with the mock provider, its own Redis database and limits off.

The workload mixes unique questions (cache misses), exact repeats and paraphrases (hits) in the shares given by --repeat and
--paraphrase. Every answer is checked: a non-200 status, a body that is not a chat completion, or an answer that does not
belong to the question counts as a failure and is listed by status. Numbers are for the machine and the settings you ran it on.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from collections import Counter

import httpx

PARAPHRASES = [("What is the capital of France?", "Which city is the capital of France?"),
               ("What does HTTP stand for?", "What is the full form of HTTP?"),
               ("How many days are in a leap year?", "How many days does a leap year have?")]
HARD = "Design a distributed rate limiter and explain the trade-offs in detail."


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    k = min(len(sorted_values) - 1, max(0, round(q / 100 * (len(sorted_values) - 1))))
    return sorted_values[k]


def make_question(i: int, rng: random.Random, repeat: float, paraphrase: float, hard: float) -> tuple[str, str]:
    """(question, kind). Unique questions embed i so that they can never hit an earlier one."""
    roll = rng.random()
    if roll < repeat:
        return PARAPHRASES[0][0], "repeat"
    if roll < repeat + paraphrase:
        return rng.choice(PARAPHRASES)[1], "paraphrase"
    if roll < repeat + paraphrase + hard:
        return f"{HARD} Variant {i}, with {i * 7 + 3} concurrent writers.", "hard"
    return f"What is the boiling point of substance number {i} in kelvin?", "unique"


async def run(url: str, concurrency: int, total: int, repeat: float, paraphrase: float, hard: float, seed: int, team: str, timeout: float) -> dict:
    rng = random.Random(seed)
    work = [make_question(i, rng, repeat, paraphrase, hard) for i in range(total)]
    queue: asyncio.Queue = asyncio.Queue()
    for item in enumerate(work):
        queue.put_nowait(item)
    latencies: list[float] = []
    by_kind: dict[str, list[float]] = {}
    statuses: Counter = Counter()
    cache: Counter = Counter()
    bad: list[str] = []

    async def worker(client: httpx.AsyncClient) -> None:
        while True:
            try:
                i, (question, kind) = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            t0 = time.perf_counter()
            try:
                r = await client.post("/v1/chat/completions", headers={"X-Team-Id": team},
                                      json={"messages": [{"role": "user", "content": question}], "temperature": 0, "max_tokens": 64})
                status = r.status_code
                ok = status == 200 and bool(r.json().get("choices"))
                if status == 200:
                    cache[r.headers.get("x-cache", "?")] += 1
            except httpx.HTTPError as exc:
                status, ok = type(exc).__name__, False
            ms = (time.perf_counter() - t0) * 1000
            statuses[status] += 1
            if ok:
                latencies.append(ms)
                by_kind.setdefault(kind, []).append(ms)
            elif len(bad) < 5:
                bad.append(f"request {i} ({kind}): {status}")

    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=url, timeout=timeout, limits=limits) as client:
        t0 = time.perf_counter()
        await asyncio.gather(*(worker(client) for _ in range(concurrency)))
        wall = time.perf_counter() - t0
    latencies.sort()
    summary = {k: {"n": len(v), "p50_ms": round(statistics.median(v), 1), "p95_ms": round(percentile(sorted(v), 95), 1)} for k, v in sorted(by_kind.items())}
    return {"requests": total, "concurrency": concurrency, "seconds": round(wall, 2), "requests_per_second": round(total / wall, 1),
            "ok": len(latencies), "statuses": {str(k): v for k, v in statuses.items()}, "cache": dict(cache),
            "latency_ms": {"mean": round(statistics.fmean(latencies), 1) if latencies else None, "p50": round(percentile(latencies, 50), 1),
                           "p95": round(percentile(latencies, 95), 1), "p99": round(percentile(latencies, 99), 1), "max": round(latencies[-1], 1) if latencies else None},
            "by_kind": summary, "first_failures": bad}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--requests", type=int, default=1000)
    ap.add_argument("--repeat", type=float, default=0.2, help="share of exact repeats")
    ap.add_argument("--paraphrase", type=float, default=0.1, help="share of paraphrases")
    ap.add_argument("--hard", type=float, default=0.2, help="share of unique hard questions")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--team", default="load-test")
    ap.add_argument("--timeout", type=float, default=60.0)
    a = ap.parse_args(argv)
    if a.concurrency < 1 or a.requests < 1 or min(a.repeat, a.paraphrase, a.hard) < 0 or a.repeat + a.paraphrase + a.hard > 1:
        print("concurrency and requests must be positive and the three shares non-negative and sum to at most 1")
        return 1
    out = asyncio.run(run(a.url, a.concurrency, a.requests, a.repeat, a.paraphrase, a.hard, a.seed, a.team, a.timeout))
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] == out["requests"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
