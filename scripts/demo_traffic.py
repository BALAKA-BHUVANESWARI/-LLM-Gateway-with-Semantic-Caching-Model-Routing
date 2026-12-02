"""Send a varied stream of requests so every dashboard panel has something to show.

    python scripts/demo_traffic.py                      # against http://127.0.0.1:8010
    python scripts/demo_traffic.py --rounds 3 --url http://127.0.0.1:8010

If the gateway runs with AUTH_MODE=required, give it the admin key (or set GATEWAY_ADMIN_KEY in your shell, never on the
command line of a shared machine): the script creates one short-lived key per demo team, uses them, and revokes them at the end.

Covers: easy/hard routing, exact + semantic cache hits, cache bypass, model overrides, rate-limit 429s (team demo-rate),
budget exhaustion with warnings and 402s (team demo-budget). Provider failures / retries / circuit breaker need failing
providers: restart the app with e.g. MOCK_ERROR_RATE=0.3 (see README). Uses the mock models, so it costs nothing.
"""
import argparse
import collections
import os
import time

import httpx

EASY = ["What is the capital of France?", "What does HTTP stand for?", "Define the word ephemeral.", "How many days are in a leap year?"]
PARAPHRASE = {"What is the capital of France?": "Which city is the capital of France?", "What does HTTP stand for?": "What is the full form of HTTP?"}
HARD = ["Design a distributed rate limiter and explain the trade-offs in detail.",
        "Write a Python function that merges overlapping intervals and explain its time complexity.",
        "Prove that the square root of 2 is irrational, step by step."]


TEAMS = ("demo", "demo-rate", "demo-budget")


def post(client, text, team="demo", headers=None, keys=None, **body):
    """With per-team keys the team comes from the key (X-Team-Id would be refused if it disagreed); without, from X-Team-Id."""
    who = {"Authorization": f"Bearer {keys[team]}"} if keys else {"X-Team-Id": team}
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 64, **body},
                    headers={**who, **(headers or {})})
    return r


def mint_keys(client, admin_key):
    """One member key per demo team, expiring in a day, so a forgotten demo never leaves a long-lived credential behind."""
    keys, ids = {}, []
    for team in TEAMS:
        r = client.post("/v1/keys", json={"team": team, "role": "member", "name": "demo-traffic", "expires_in_days": 1},
                        headers={"Authorization": f"Bearer {admin_key}"})
        r.raise_for_status()
        keys[team], ids = r.json()["key"], ids + [r.json()["id"]]
    return keys, ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8010")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--admin-key", default=os.environ.get("GATEWAY_ADMIN_KEY"),
                    help="only when AUTH_MODE=required: used to create (and afterwards revoke) one key per demo team")
    a = ap.parse_args()
    seen = collections.Counter()
    with httpx.Client(base_url=a.url, timeout=30) as c:
        keys, key_ids = (mint_keys(c, a.admin_key) if a.admin_key and c.get("/v1/whoami").status_code == 401 else (None, []))

        def go(*args, **kw):
            r = post(c, *args, keys=keys, **kw)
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
        for key_id in key_ids:                          # leave nothing behind
            c.delete(f"/v1/keys/{key_id}", headers={"Authorization": f"Bearer {a.admin_key}"})
    print("status / X-Cache  ->  count")
    for (status, cache), n in sorted(seen.items()):
        print(f"  {status}  {cache:13s} {n}")


if __name__ == "__main__":
    main()
