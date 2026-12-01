"""List the model IDs your API keys can actually use (keys come from .env / the environment; only IDs are printed).

    python scripts/list_models.py
"""
import os

import httpx
from dotenv import load_dotenv

load_dotenv()

SOURCES = {
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1/models", lambda k: {"Authorization": f"Bearer {k}"}),
    "gemini": ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200", lambda k: {"x-goog-api-key": k}),
}

for name, (var, url, headers) in SOURCES.items():
    key = os.environ.get(var)
    if not key:
        print(f"[{name}] {var} not set: skipped")
        continue
    r = httpx.get(url, headers=headers(key), timeout=30)
    if r.status_code != 200:
        print(f"[{name}] HTTP {r.status_code}: {r.text[:200]}")
        continue
    data = r.json()
    if name == "groq":
        ids = sorted(m["id"] for m in data["data"])
    else:  # only models that can generate text
        ids = sorted(m["name"].removeprefix("models/") for m in data["models"] if "generateContent" in m.get("supportedGenerationMethods", []))
    print(f"[{name}] {len(ids)} models:")
    for i in ids:
        print("  ", i)
