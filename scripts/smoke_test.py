"""One-command check of the whole request path, with NO server to start (the gateway runs in-process).

    python scripts/smoke_test.py            # uses the API keys in .env: makes a handful of REAL (tiny) provider calls
    python scripts/smoke_test.py --mock     # ignores all keys: mock provider only, costs nothing

Needs Redis:  docker compose up -d redis
Shows, for each request: HTTP status, which model answered, cache result, routing decision, estimated cost, latency.
"""
import argparse
import asyncio
import os
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `app` imports work when run as a script

import httpx
import redis.asyncio as aioredis
from dotenv import load_dotenv

from app.main import create_app

KEY_VARS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="ignore API keys; use the mock provider")
    ap.add_argument("--max-tokens", type=int, default=1000, help="reasoning models (gpt-oss) need room to think")
    ap.add_argument("--model", default=None, help="also send one request naming this model")
    a = ap.parse_args()

    load_dotenv()
    env = dict(os.environ)
    if a.mock:
        env.update({k: "" for k in KEY_VARS})
    prefix = f"smoke-{uuid.uuid4().hex[:6]}"          # private cache + limits namespace: never touches your real data
    env.update({"CACHE_PREFIX": prefix, "LOG_LEVEL": "WARNING",
                "AUTH_MODE": "off", "AUDIT_ENABLED": "false"})   # a private in-process app: no key to send, and your real audit log stays clean
    url = env.get("REDIS_URL", "redis://127.0.0.1:6379")
    try:
        await aioredis.from_url(url, socket_connect_timeout=2).ping()
    except Exception:
        raise SystemExit("Redis is not reachable: run `docker compose up -d redis` and try again.")

    app = create_app(env=env)
    gw = app.state.gateway
    print(f"providers configured: {sorted(gw.providers)}   routing config: {env.get('ROUTING_CONFIG', 'config/routing.yaml')}\n")

    tests = [
        ("easy question (auto-routed)", {"content": "What is the capital of France?"}),
        ("same question again", {"content": "What is the capital of France?"}),
        ("hard question (auto-routed)", {"content": "Design a distributed rate limiter and explain the trade-offs in detail."}),
    ]
    if a.model:
        tests.append((f"model named: {a.model}", {"content": "Say hello in one word.", "model": a.model}))

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw", timeout=120) as c:
            print(f"{'request':32} {'HTTP':5} {'model':26} {'cache':10} {'routing':22} {'cost USD':10} {'ms':>6}")
            for label, spec in tests:
                body = {"messages": [{"role": "user", "content": spec["content"]}], "temperature": 0, "max_tokens": a.max_tokens}
                if "model" in spec:
                    body["model"] = spec["model"]
                t0 = time.perf_counter()
                r = await c.post("/v1/chat/completions", json=body, headers={"X-Team-Id": "smoke"})
                ms = (time.perf_counter() - t0) * 1000
                h = r.headers
                print(f"{label:32} {r.status_code:<5} {h.get('x-model-used', '-'):26} {h.get('x-cache', '-'):10} "
                      f"{h.get('x-routing-decision', '-'):22} {h.get('x-estimated-cost-usd', '-'):10} {ms:6.0f}")
                if r.status_code == 200:
                    text = (r.json()["choices"][0]["message"]["content"] or "").strip().replace("\n", " ")
                    print(f"{'':32} answer: {text[:90] or '(empty: raise --max-tokens)'}")
                else:
                    print(f"{'':32} error : {r.json()['error']['message'][:150]}")

    r = aioredis.from_url(url)                     # remove the private smoke-test keys
    async for key in r.scan_iter(match=f"{prefix}*", count=500):
        await r.delete(key)
    try:
        await r.ft(f"{prefix}:idx").dropindex()
    except Exception:
        pass
    await r.aclose()


if __name__ == "__main__":
    asyncio.run(main())
