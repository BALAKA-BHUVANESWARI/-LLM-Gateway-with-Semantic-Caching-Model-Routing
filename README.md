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

Response headers: `X-Cache` (always `MISS` until Phase 2), `X-Model-Used`, `X-Estimated-Cost-USD`,
`X-Cost-Type` (`simulated` | `estimated`). Unsupported parameters (e.g. `tools`, `stream=true`)
return HTTP 400 instead of being ignored. Other endpoints: `/health`, `/health/providers`, `/v1/models`, `/metrics`.

Provider errors map to: 429 (rate limit, with `Retry-After`), 504 (timeout), 502 (unavailable / bad
upstream response / upstream auth), 400 (provider rejected request), 503 (provider not configured).

## Tests

```powershell
python -m pytest
```
No real API calls are made (httpx `MockTransport` + the mock provider).

## Phase 1 limitations (by design)

No retries/fallback (Phase 5), caching (Phase 2), routing/`X-Model-Override` (Phase 3), rate limits and budgets (Phase 5),
streaming and tool calls (rejected with 400), or multimodal message content.
