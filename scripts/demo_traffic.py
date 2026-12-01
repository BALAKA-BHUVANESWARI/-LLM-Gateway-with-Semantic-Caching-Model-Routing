"""Send a varied stream of requests so every dashboard panel has something to show.

    python scripts/demo_traffic.py                      # against http://127.0.0.1:8000
    python scripts/demo_traffic.py --rounds 3 --url http://127.0.0.1:8000

Covers: easy/hard routing, exact + semantic cache hits, cache bypass, model overrides, rate-limit 429s (team demo-rate),
budget exhaustion with warnings and 402s (team demo-budget). Provider failures / retries / circuit breaker need failing
providers: restart the app with e.g. MOCK_ERROR_RATE=0.3 (see README). Uses the mock models, so it costs nothing.
"""
import argparse
import collections
import time

import httpx

EASY = ["What is the capital of France?", "What does HTTP stand for?", "Define the word ephemeral.", "How many days are in a leap year?"]
PARAPHRASE = {"What is the capital of France?": "Which city is the capital of France?", "What does HTTP stand for?": "What is the full form of HTTP?"}
HARD = ["Design a distributed rate limiter and explain the trade-offs in detail.",
        "Write a Python function that merges overlapping intervals and explain its time complexity.",
        "Prove that the square root of 2 is irrational, step by step."]


def post(client, text, team="demo", headers=None, **body):
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 64, **body},
                    headers={"X-Team-Id": team, **(headers or {})})
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()
    seen = collections.Counter()
    with httpx.Client(base_url=a.url, timeout=30) as c:
        def go(*args, **kw):
            r = post(c, *args, **kw)
            seen[(r.status_code, r.headers.get("x-cache", "-"))] += 1
            return r

        for rnd in range(a.rounds):
            for q in EASY + HARD:                       # misses on round 1, exact hits afterwards
                go(q)
            for q, p in PARAPHRASE.items():             # semantic candidates (served only if similarity >= threshold)
                go(p)
            go(EASY[0], headers={"X-Cache-Bypass": "true"})
            go(EASY[1], headers={"X-Model-Override": "mock-strong"})
            go("What is the weather in Paris today?")  # time-sensitive: never cached
            for i in range(6):                          # team with a 6/min limit and burst 3 -> 429s
                go(f"What is {i} plus {i}?", team="demo-rate")
            for i in range(14):                         # tiny budget -> warnings, then 402
                go(f"Name the number {i}.", team="demo-budget", model="mock-strong", max_tokens=8)
            time.sleep(1)
    print("status / X-Cache  ->  count")
    for (status, cache), n in sorted(seen.items()):
        print(f"  {status}  {cache:13s} {n}")


if __name__ == "__main__":
    main()
