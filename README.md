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
`X-Routing-Decision` (`classifier:complexity:source`, or `cache`), `X-Cost-Type` (`simulated` | `estimated`). Unsupported parameters (e.g. `tools`, `stream=true`)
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

## Model routing (Phase 3)

A request with no `model`, `"auto"` or `"default"` is **routed**: the last user message is classified `easy`/`hard`,
easy -> a `cheap`-tier model, hard -> a `strong`-tier model (tiers are set per model in `config/pricing.yaml`).
A model named in the body is honored; `X-Model-Override: <model>` wins over everything. Both are checked against the
team's `allowed_models` (403 if forbidden, 400 if unknown).

Within a tier the router picks among models whose provider is configured and which the team may use, ordered by
`objective`: `cost` (blended list price) or `latency` (running average of *measured* provider latency; cost until measured).
Mock models take part in auto-routing only when no real provider is configured. If a team's allow-list lacks the wanted
tier, the router degrades to the other tier and records that in the reason. Policies live in `config/routing.yaml`
(`default:` plus per-team `teams:`: `allowed_models`, `objective`, `forced_tier`). Every decision is logged
(`routing_decision`, with reasons, never the prompt) and counted in `gateway_routing_decisions_total`.
The cache is checked *before* routing and keyed by what the client asked for (`auto` / a model), so hits skip classification.

Classifiers (`classifier:` in routing.yaml or `ROUTING_CLASSIFIER`):
- `rules` (default): additive score from length, coding/reasoning keywords, multi-step cues, simple-question form.
- `ml`: TF-IDF (1-2 grams) + Logistic Regression, `router/artifacts/router.joblib`. If the artifact is missing the gateway logs an
  error and uses rules. `ml_min_confidence` can send low-confidence predictions back to the rules.

Train / evaluate / label:
```powershell
python -m router.train                                  # writes router/artifacts/{router.joblib,metrics.json,report.md}
python -m router.label_data suggest --input new.txt     # pre-label with the rules (reviewed=false)
python -m router.label_data review                      # accept / correct labels interactively
python -m router.label_data stats
python -m router.train --reviewed-only                  # train only on human-reviewed rows
```

**Measured result (router/artifacts/report.md, seed 42, 43 held-out queries):** rules accuracy 0.837 / hard-recall 0.667;
ML accuracy 0.954 / hard-recall 0.952. 5-fold CV over all 211 rows: rules 0.829, ML 0.948. **Read with caution:** the 211 queries
are assistant-written and **none are human-reviewed yet**, so ML may be learning the authoring style; the rules were not tuned on
this data. The default stays `rules` until labels are reviewed and Phase 4 measures cost/latency/quality on a public dataset.

## Tests

Cache tests need Redis Stack: `docker compose up -d redis` (they skip automatically if it is unreachable).

```powershell
python -m pytest
```
No real API calls are made (httpx `MockTransport` + the mock provider).

## Phase 1 limitations (by design)

No retries/fallback (Phase 5), rate limits and budgets (Phase 5),
streaming and tool calls (rejected with 400), or multimodal message content.
