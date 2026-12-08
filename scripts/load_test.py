"""Closed-loop load test for a running gateway: N concurrent clients, each sends its next request when the last one is answered.

    python scripts/load_test.py --url http://127.0.0.1:8099 --concurrency 32 --requests 2000
    python scripts/load_test.py --url http://127.0.0.1:8099 --concurrency 64 --requests 4000 --processes 3

Point it at a gateway started for the purpose, not at your everyday stack: it fills the cache, the rate-limit counters and the
metrics. The README ("Load test") shows a throwaway instance with the mock provider, its own cache prefix and limits off.

The workload mixes unique questions (cache misses), exact repeats and paraphrases (hits) in the shares given by --repeat and
--paraphrase. Every answer is checked: a non-200 status or a body that is not a chat completion counts as a failure and is listed by
status. With 64 clients one Python process needed 0.9 of a core for about 100 requests per second on the author's machine (with 16 clients
0.3 to 0.4 of a core for about 130): with many clients give it more --processes, and watch the load generator's own CPU, or you measure
the generator and not the gateway. Numbers are for the machine and the settings you ran it on.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing
import queue
import random
import statistics
import time
from collections import Counter

import httpx

PARAPHRASES = [("What is the capital of France?", "Which city is the capital of France?"),
               ("What does HTTP stand for?", "What is the full form of HTTP?"),
               ("How many days are in a leap year?", "How many days does a leap year have?")]
HARD = "Design a distributed rate limiter and explain the trade-offs in detail."
BARRIER_WAIT_S = 120.0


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


def split_work(total: int, concurrency: int, processes: int) -> list[tuple[int, int, int]]:
    """(first question index, requests, clients) for each process: the totals add up and every process gets at least one client."""
    shares = []
    first = 0
    for p in range(processes):
        n = total // processes + (1 if p < total % processes else 0)
        c = concurrency // processes + (1 if p < concurrency % processes else 0)
        shares.append((first, n, c))
        first += n
    return shares


async def run_share(url: str, concurrency: int, total: int, first: int, repeat: float, paraphrase: float, hard: float, seed: int, team: str,
                    timeout: float, ready=None) -> dict:
    """One process's part of the run, as raw numbers (merged by `summarize`). `ready` is called once the connections can be opened, just before the clock starts."""
    rng = random.Random(seed)
    work = [make_question(first + i, rng, repeat, paraphrase, hard) for i in range(total)]
    todo: asyncio.Queue = asyncio.Queue()
    for item in enumerate(work):
        todo.put_nowait(item)
    latencies: dict[str, list[float]] = {}
    statuses: Counter = Counter()
    cache: Counter = Counter()
    bad: list[str] = []

    async def worker(client: httpx.AsyncClient) -> None:
        while True:
            try:
                i, (question, kind) = todo.get_nowait()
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
            statuses[str(status)] += 1
            if ok:
                latencies.setdefault(kind, []).append(ms)
            elif len(bad) < 5:
                bad.append(f"request {first + i} ({kind}): {status}")

    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=url, timeout=timeout, limits=limits) as client:
        if ready is not None:
            ready()
        started = time.time()
        await asyncio.gather(*(worker(client) for _ in range(concurrency)))
        ended = time.time()
    return {"requests": total, "latencies": latencies, "statuses": dict(statuses), "cache": dict(cache), "bad": bad, "started": started, "ended": ended}


def summarize(parts: list[dict], concurrency: int, processes: int = 1) -> dict:
    """Merge the raw parts into the report. The wall time runs from the first request of any process to the last answer of any process."""
    wall = max(p["ended"] for p in parts) - min(p["started"] for p in parts)
    total = sum(p["requests"] for p in parts)
    by_kind: dict[str, list[float]] = {}
    for p in parts:
        for kind, values in p["latencies"].items():
            by_kind.setdefault(kind, []).extend(values)
    everything = sorted(v for values in by_kind.values() for v in values)
    statuses, cache = Counter(), Counter()
    for p in parts:
        statuses.update(p["statuses"])
        cache.update(p["cache"])
    return {"requests": total, "concurrency": concurrency, "processes": processes, "seconds": round(wall, 2),
            "requests_per_second": round(total / wall, 1) if wall > 0 else None,
            "ok": len(everything), "statuses": dict(statuses), "cache": dict(cache),
            "latency_ms": {"mean": round(statistics.fmean(everything), 1) if everything else None, "p50": round(percentile(everything, 50), 1),
                           "p95": round(percentile(everything, 95), 1), "p99": round(percentile(everything, 99), 1),
                           "max": round(everything[-1], 1) if everything else None},
            "by_kind": {k: {"n": len(v), "p50_ms": round(statistics.median(v), 1), "p95_ms": round(percentile(sorted(v), 95), 1)} for k, v in sorted(by_kind.items())},
            "first_failures": [line for p in parts for line in p["bad"]][:5]}


async def run(url: str, concurrency: int, total: int, repeat: float, paraphrase: float, hard: float, seed: int, team: str, timeout: float) -> dict:
    """The whole run in this process."""
    return summarize([await run_share(url, concurrency, total, 0, repeat, paraphrase, hard, seed, team, timeout)], concurrency)


def _process_main(args: tuple, barrier, results) -> None:
    """Entry point of a load-generating process: connect, wait until every process is ready, run its share, hand the raw numbers back."""
    url, concurrency, total, first, repeat, paraphrase, hard, seed, team, timeout = args
    try:
        part = asyncio.run(run_share(url, concurrency, total, first, repeat, paraphrase, hard, seed, team, timeout, ready=lambda: barrier.wait(BARRIER_WAIT_S)))
    except BaseException as exc:                 # a process that dies silently would leave the others waiting at the barrier
        barrier.abort()
        results.put({"error": f"{type(exc).__name__}: {exc}"})
        return
    results.put(part)


def run_processes(url: str, concurrency: int, total: int, repeat: float, paraphrase: float, hard: float, seed: int, team: str, timeout: float, processes: int) -> dict:
    ctx = multiprocessing.get_context("spawn")
    barrier, results = ctx.Barrier(processes), ctx.Queue()
    shares = split_work(total, concurrency, processes)
    procs = [ctx.Process(target=_process_main, args=((url, c, n, first, repeat, paraphrase, hard, seed + p, team, timeout), barrier, results), daemon=True)
             for p, (first, n, c) in enumerate(shares)]
    for proc in procs:
        proc.start()
    parts: list[dict] = []
    while len(parts) < len(procs):
        try:
            parts.append(results.get(timeout=1.0))
        except queue.Empty:
            if any(proc.exitcode not in (None, 0) for proc in procs):          # one died without reporting (a crash, not an error it could catch)
                barrier.abort()
                raise RuntimeError("a load-generating process died before it reported")
    for proc in procs:
        proc.join(timeout=10)
    errors = [p["error"] for p in parts if "error" in p]
    if errors:
        raise RuntimeError("; ".join(errors))
    return summarize(parts, concurrency, processes)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--requests", type=int, default=1000)
    ap.add_argument("--processes", type=int, default=1, help="load-generating processes; the clients and requests are shared out between them")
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
    if a.processes < 1 or a.processes > a.concurrency or a.processes > a.requests:
        print("processes must be at least 1 and no more than the clients (--concurrency) or the requests")
        return 1
    if a.processes == 1:
        out = asyncio.run(run(a.url, a.concurrency, a.requests, a.repeat, a.paraphrase, a.hard, a.seed, a.team, a.timeout))
    else:
        out = run_processes(a.url, a.concurrency, a.requests, a.repeat, a.paraphrase, a.hard, a.seed, a.team, a.timeout, a.processes)
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] == out["requests"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
