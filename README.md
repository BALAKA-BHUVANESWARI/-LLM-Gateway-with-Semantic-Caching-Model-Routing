# LLM Gateway

OpenAI-compatible gateway over **Groq** (primary), **Google AI Studio Gemini** (secondary) and a **mock** provider.

## Setup

```powershell
pip install -e ".[dev]"
copy .env.example .env     # then put GROQ_API_KEY / GEMINI_API_KEY in .env (git-ignored)
uvicorn gateway.app:create_app --factory --reload
```

Local dev without spending quota: `GATEWAY_PROVIDERS=mock` (optionally `MOCK_MODE=rate_limit|timeout|failure|bad_request`, `MOCK_LATENCY_MS=100`).

## Choosing provider and model (no code changes)

- Order / fallbacks: `routing.order` in `config.yaml` or `GATEWAY_PROVIDERS=gemini,groq`.
- Models: `GROQ_MODEL`, `GEMINI_MODEL` or `config.yaml`.
- Per request: `model: "default"` → configured order; `"gemini/gemini-2.5-flash"` → pinned to that provider, no fallback; any other name → used on the primary provider, fallbacks use their own defaults.

## Endpoints

`POST /v1/chat/completions` · `GET /v1/models` · `GET /health` · `GET /health/providers[?refresh=true]` · `GET /metrics`

Responses are OpenAI-shaped plus a `gateway` block (provider, model, latency, estimated cost, attempts, fallback_used).

## Behaviour

- Providers are called **one at a time**; the next is tried only after a *retryable* failure (429, 408, 5xx, timeout, connection error, malformed response).
- 400/401/403/404/422 and Gemini prompt blocks are **never retried or failed over**.
- 429 / `Retry-After` (header, or Gemini's `retryDelay`) puts that provider in cooldown. If every provider is cooling down, the gateway sleeps only when the wait ≤ `max_retry_wait_s`; otherwise it returns 429/502/504/503 with a `Retry-After` header.
- Not supported yet: streaming, tool calls, multimodal input.
- Pricing in `config.yaml` is an estimate; verify against current provider pricing.

## Tests

```powershell
python -m pytest
```
Tests use `httpx.MockTransport` and the mock provider; no real API calls are made.

## Bulk evaluation (mock only)

```powershell
python scripts/bulk_eval.py --n 500 --primary-error-rate 0.3
```
