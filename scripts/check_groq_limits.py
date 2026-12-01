"""Shows which Groq rate limit you are hitting right now (makes ONE tiny request; the key is never printed).

    python scripts/check_groq_limits.py
    python scripts/check_groq_limits.py --model openai/gpt-oss-20b
"""
import argparse
import os

import httpx
from dotenv import load_dotenv

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="openai/gpt-oss-120b")
a = ap.parse_args()

load_dotenv()
key = os.environ.get("GROQ_API_KEY")
if not key:
    raise SystemExit("GROQ_API_KEY is not set (.env)")

r = httpx.post(
    "https://api.groq.com/openai/v1/chat/completions",
    headers={"Authorization": f"Bearer {key}"},
    json={"model": a.model, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]},
    timeout=60,
)
print(f"model {a.model}: HTTP {r.status_code}")
for name, value in r.headers.items():
    if name.lower().startswith("x-ratelimit") or name.lower() == "retry-after":
        print(f"  {name}: {value}")
if r.status_code != 200:
    try:
        print("  message:", r.json()["error"]["message"])
    except Exception:
        print("  body:", r.text[:300])
else:
    print("  OK: this model accepts requests right now")
