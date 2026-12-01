# Intelligent LLM Gateway

OpenAI-compatible gateway in front of multiple LLM providers, built in seven phases.
The full README (architecture, results, interview notes) is written in Phase 7.

**Status: Phase 1 complete** — basic proxy, providers, cost tracking, logging, `/metrics`, Docker.
Caching, routing, evaluation, reliability and Grafana come in later phases.

## Run locally

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env          # add keys for the providers you want; leave the rest empty
uvicorn app.main:create_app --factory --reload
```

Docs: http://localhost:8000/docs · Metrics: http://localhost:8000/metrics

## Run with Docker

```powershell
docker compose up --build        # app on :8000, Redis Stack (unused until Phase 2)
docker compose logs -f app       # structured JSON logs
docker compose ps                # container health
docker compose restart app
docker compose down              # stop; add -v to also delete Redis data
```

## Providers and models

| Provider | Env var | Notes |
|---|---|---|
| `mock` | – | always on; simulated latency/usage/cost/errors |
| `openai` | `OPENAI_API_KEY` | |
| `anthropic` | `ANTHROPIC_API_KEY` | `max_tokens` defaults to 1024 (required by the API); temperature > 1 rejected |
| `groq` | `GROQ_API_KEY` | reuses the OpenAI adapter (OpenAI-compatible API) |
| `gemini` | `GEMINI_API_KEY` | separate adapter for `generateContent` |

Models are the entries of `config/pricing.yaml` (each maps to one provider and has a price).
`DEFAULT_MODEL` is used when a request omits `model`. Pricing values are **unverified estimates**;
check them against provider pricing pages. Mock-model costs are flagged simulated.

## API

```powershell
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -H "X-Team-Id: team-a" `
  -d '{"model":"mock-cheap","messages":[{"role":"user","content":"What is the capital of France?"}]}'
```

Response headers: `X-Cache` (`HIT-EXACT` | `HIT-SEMANTIC` | `MISS`), `X-Cache-Similarity` (semantic hits), `X-Model-Used`, `X-Estimated-Cost-USD`,
`X-Cost-Type` (`simulated` | `estimated`). Unsupported parameters (e.g. `tools`, `stream=true`)
return HTTP 400 instead of being ignored. Other endpoints: `/health`, `/health/providers`, `/v1/models`, `/metrics`.

Provider errors map to: 429 (rate limit, with `Retry-After`), 504 (timeout), 502 (unavailable / bad
upstream response / upstream auth), 400 (provider rejected request), 503 (provider not configured).

## Caching (Phase 2)

Flow: eligibility check -> exact lookup -> semantic lookup -> provider -> store. Backend: **Redis Stack**
(exact entries are plain keys with TTL; semantic entries are hashes in a RediSearch `FLAT` / `COSINE` vector index,
384-d MiniLM embeddings). Chosen over FAISS because it is already in the stack, persists, has native TTL, and supports
metadata pre-filtering; FAISS would only win at millions of vectors.

**When a request is cached:** `temperature` is given and <= `CACHE_MAX_TEMPERATURE` (0.3), no PII/secret patterns, no
time-sensitive wording (today, latest, weather...), response finished normally (`stop`). Multi-turn conversations use the
exact cache only. Send `temperature: 0` to make requests cacheable.

**A semantic hit needs ALL of:** same team, model, system prompt and generation parameters (hashed into one TAG
pre-filter) + single-turn question + cosine similarity >= `SEMANTIC_THRESHOLD` + matching numbers, negation and code
blocks. Cache keys also include `CACHE_VERSION`. Redis errors fail open (request served uncached, `gateway_cache_errors_total`).

Controls: `X-Cache-Bypass: true` skips lookup *and* store; `DELETE /v1/cache` (with `X-Team-Id`) or `?all=true`
invalidates; `GET /health/cache`. Settings: `CACHE_ENABLED`, `SEMANTIC_CACHE_ENABLED`, `CACHE_TTL_S`, `SEMANTIC_THRESHOLD`.

**Known limitation:** the default threshold 0.92 is deliberately conservative and *not yet tuned*. With MiniLM, a plain
paraphrase ("What is a Python list?" vs "Explain Python lists") scored ~0.89 and is rejected at 0.92; "list" vs "tuple"
scored ~0.64. Phase 4 measures hit-rate vs false-hit-rate across thresholds. Lexical guards do not catch every wrong
match (e.g. "France" vs "Germany" differ by one word); that is exactly what the threshold sweep must quantify.

## Tests

Cache tests need Redis Stack: `docker compose up -d redis` (they skip automatically if it is unreachable).

```powershell
python -m pytest
```
No real API calls are made (httpx `MockTransport` + the mock provider).

## Phase 1 limitations (by design)

No retries/fallback (Phase 5), routing/`X-Model-Override` (Phase 3), rate limits and budgets (Phase 5),
streaming and tool calls (rejected with 400), or multimodal message content.
