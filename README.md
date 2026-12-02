# Intelligent LLM Gateway

OpenAI-compatible gateway in front of multiple LLM providers, built in seven phases.
The full README (architecture, results, interview notes) is written in Phase 7.

**Status: Phases 1-6, 8 and 9 complete** — proxy, providers, caching, routing, evaluation, reliability/limits, monitoring,
streaming + tool calling, and the scored routing engine. Phases 10-11 (security/multi-tenancy, advanced evaluation) are planned.

## Run locally

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env          # add keys for the providers you want; leave the rest empty
python -m uvicorn app.main:create_app --factory --port 8010 --reload
```

The gateway uses port **8010** on your machine (8000 is often taken by other projects). Docker: change it with `GATEWAY_PORT` in `.env`; local `uvicorn`: change `--port`.
Docs: http://localhost:8010/docs · Metrics: http://localhost:8010/metrics

## Run with Docker (full stack)

```powershell
docker compose up --build          # gateway + Redis Stack + Prometheus + Grafana (first build downloads PyTorch CPU + the MiniLM model)
```

| What | URL |
|---|---|
| Gateway + OpenAPI docs | http://localhost:8010 , http://localhost:8010/docs |
| Metrics (raw) | http://localhost:8010/metrics |
| Prometheus | http://localhost:9090 (Status -> Targets: `llm-gateway` should be UP) |
| Grafana | http://localhost:3000 , login `admin` / `$GRAFANA_ADMIN_PASSWORD` (default `admin`: local only, ports are bound to 127.0.0.1) -> folder *LLM Gateway* -> dashboard *LLM Gateway* |

```powershell
docker compose up -d                       # start in the background
docker compose down                        # stop (data is kept in volumes)
docker compose restart app                 # restart one service (also: redis, prometheus, grafana)
docker compose logs -f app                 # structured JSON logs (prompts are never logged)
docker compose ps                          # state + health of every container
docker inspect --format "{{.State.Health.Status}}" llm_gateway-app-1
docker compose down -v                     # RESET all local data: cache, budgets/rate limits, Prometheus history, Grafana state
python scripts/demo_traffic.py             # send varied traffic so every dashboard panel has data
$env:MOCK_ERROR_RATE="0.4"; docker compose up -d app   # inject provider failures -> retries / breaker / 5xx panels (unset to go back)
```

Services: `app` (Dockerfile health check on `/health`), `redis` (redis-stack-server with `--appendonly yes`, so budgets, rate-limit state and the cache
survive restarts), `prometheus` (scrapes `app:8000/metrics` every 5 s, 15 d retention), `grafana` (datasource + dashboard provisioned from
`dashboards/grafana/`, nothing to click). Start order is enforced with health-based `depends_on`; all services `restart: unless-stopped`; image tags are pinned.
Ollama is intentionally not included: it would add a large service and model downloads, and the mock provider already covers keyless local runs.
Put real keys in `.env` (copy `.env.example`); compose reads it automatically.

### Monitoring

The dashboard (34 panels) covers: total requests and status codes, end-to-end latency (avg / P50 / P95), exact vs semantic hit rate, cache outcomes and misses,
semantic similarity and rejections, estimated cost by model, tokens, cache and routing savings, model distribution, routing decisions, LLM latency by model,
provider failures, retries, fallbacks, circuit breaker state, rate-limit violations, team budget usage, fail-open backend errors, and the last offline
evaluation run's false-hit rate and cost savings (static gauges loaded from `eval/reports/threshold_0.96/summary.json`: *not live traffic*).
Metric labels are bounded (model/provider/route templates; `team` appears only on the budget gauge, and only for teams in `config/limits.yaml`, else `other`).

Caveats: costs are estimates (simulated for mock models) and the routing saving is a counterfactual against `DEFAULT_MODEL`; percentiles come from histogram buckets;
counters reset when the app restarts (Prometheus handles that, but a series seen only once shows `increase` = 0); the budget gauge updates when a team's request
settles or is rejected, so it can lag after a restart; with only the mock provider there are no cross-provider fallbacks to chart (they are covered by tests).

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
curl http://localhost:8010/v1/chat/completions -H "Content-Type: application/json" -H "X-Team-Id: team-a" `
  -d '{"model":"mock-cheap","messages":[{"role":"user","content":"What is the capital of France?"}]}'
```

Open **http://localhost:8010/ui** for a small chat playground (model picker, streaming toggle, per-answer cache/model/cost chips).

Response headers: `X-Cache` (`HIT-EXACT` | `HIT-SEMANTIC` | `MISS`), `X-Cache-Similarity` (semantic hits), `X-Model-Used`, `X-Estimated-Cost-USD`,
`X-Routing-Decision` (`classifier:complexity:source`, or `cache`), `X-Routing-Policy` (scored engine: the policy that chose the model), `X-Cost-Type`
(`simulated` | `estimated`). Unsupported parameters (e.g. `logit_bias`, `n`) return HTTP 400 instead of being ignored. Other endpoints: `/health`,
`/health/providers`, `/v1/models`, `/v1/routing/stats`, `/v1/routing/explain`, `/metrics`.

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

**Threshold:** the default is **0.96**, raised from 0.92 after the Phase 4 measurements (see Evaluation). It is a trade-off, not a
guarantee: with MiniLM a plain paraphrase ("What is a Python list?" vs "Explain Python lists") scores ~0.89 and is NOT served from
cache, and some wrong matches (antonyms, word order) still score above 0.96 or can occur at any threshold. The committed
`eval/reports/report.md` was measured at 0.92; `eval/reports/threshold_0.96/report.md` at the current default.

## Model routing (Phase 3)

A request with no `model`, `"auto"` or `"default"` is **routed**: the last user message is classified `easy`/`hard`,
easy -> a `cheap`-tier model, hard -> a `strong`-tier model (tiers are set per model in `config/pricing.yaml`).
A model named in the body is honored; `X-Model-Override: <model>` wins over everything. Both are checked against the
team's `allowed_models` (403 if forbidden, 400 if unknown).

This is the `tiered` engine. Phase 9 added a `scored` engine that also weighs measured latency, failures, quality and cost per request
(see "Advanced routing (Phase 9)"); the shipped `config/routing.yaml` uses it, a config without an `engine:` key keeps the behavior described here.

Within a tier the router picks among models whose provider is configured and which the team may use, ordered by
`objective`: `cost` (blended list price) or `latency` (running average of *measured* provider latency; cost until measured).
Mock models take part in auto-routing only when no real provider is configured. If a team's allow-list lacks the wanted
tier, the router degrades to the other tier and records that in the reason. Policies live in `config/routing.yaml`
(`default:` plus per-team `teams:`: `allowed_models`, `objective`, `forced_tier`). Every decision is logged
(`routing_decision`, with reasons, never the prompt) and counted in `gateway_routing_decisions_total`.
The cache is checked *before* routing and keyed by what the client asked for (`auto` / a model), so hits skip classification.

**Provider-side restrictions:** if your provider account only allows certain models (e.g. a Groq organisation allow-list), copy `config/routing.yaml` to
`config/routing.local.yaml` (git-ignored), list the permitted models under `default.allowed_models`, and set `ROUTING_CONFIG=config/routing.local.yaml` in `.env`
(works for local runs and Docker). Auto-routing then only picks listed models, and naming another model returns `403 model_not_allowed` from the gateway.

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

## Evaluation (Phase 4)

```powershell
pip install -r requirements-eval.txt
docker compose up -d redis
python -m eval.build_dataset                 # downloads QQP / GSM8K / MBPP (not committed), builds eval/datasets/workload.jsonl
python -m eval.benchmark                     # mock provider: simulated cost/latency, no API spend  -> eval/reports/report.md
python -m eval.benchmark --threshold 0.96 --skip-sweep --out-dir eval/reports/threshold_0.96
# real run (needs GROQ_API_KEY in .env): quality, real latency/cost
python -m eval.benchmark --provider real --strong-model openai/gpt-oss-120b --judge-model openai/gpt-oss-120b --max-tokens 2048
python -m eval.judge --calibrate --model openai/gpt-oss-120b     # judge vs human-scored set
```

The four modes (baseline / cache only / router only / cache + router) replay the same 367-request workload through the real
gateway code in-process. The workload mixes QQP questions, QQP duplicate and non-duplicate pairs, GSM8K, MBPP, 30 handwritten
trap pairs (list/tuple, weather today/yesterday, password for alice/bob, numbers, negation, antonyms...), 6 multi-turn
context cases and 10 system-prompt variants. A debug-only header (`EVAL_DEBUG_HEADERS`) reveals which earlier request a
cache hit was served from, so false hits are judged against ground-truth groups. Full results: **`eval/reports/report.md`**
(threshold 0.92) and `eval/reports/threshold_0.96/report.md`; sweep data and plot: `threshold_sweep.csv/png`.

**Daily token limits.** Free tiers also cap tokens *per day* (Groq: 200,000/day for `gpt-oss-120b`), refilled continuously (~139 tokens/min). Once it is spent a real run crawls: one ~1,000-token request every several minutes. `python scripts/check_groq_limits.py` shows your state, and `eval.benchmark --provider real` now runs a **pre-flight** probe and aborts with the provider's message instead of crawling (skip with `--skip-preflight`). Plan real runs around the daily budget (a 43-request subset with low reasoning effort needs roughly 50-100k tokens on the strong model) and do not re-run experiments needlessly.

**Real runs on a rate-limited (free-tier) account.** Groq's tokens-per-minute limit is checked against the prompt plus the *requested* `max_tokens`, not the
tokens actually used. With 8,000 TPM and `--max-tokens 2048` that is only ~3 requests per minute whatever the answers' real length, so a 64-request mode takes ~20 minutes.
Ways to cut that: a lower `--max-tokens` (but reasoning models spend it on hidden thinking, so too low truncates answers), `GROQ_REASONING_EFFORT=low` in `.env`
(fewer thinking tokens; untested against Groq: remove it if you see a 400), a smaller `--subset`, or a paid tier. Keep every setting identical across the four modes,
check the `Errors` row of the report (a mode with many failed requests is not comparable), and use `--reuse-raw` to avoid repeating finished modes. A progress line is printed every 10 requests.

**What this run is, and is not.** It used the *mock provider*: costs are simulated (~4 chars/token, mock price rows) and provider
latency is a configured assumption (cheap 50 ms, strong 150 ms). Measured for real: cache and false-hit behaviour (real
MiniLM + Redis vector search), routing decisions, cache/embedding overhead. **Not measured here (no API key): answer quality
(LLM judge), GSM8K accuracy, real latency and real cost.** The report prints `n/a` for those. Judge reliability is also `n/a`:
the shipped calibration scores are assistant-written and unreviewed.

Measured results (single run, seed 7, simulated costs):

| | Baseline | Cache only | Router only | Cache + router |
|---|---|---|---|---|
| Cost saved vs baseline | - | 19.5% | 51.7% | 60.0% |
| Cache hit rate | n/a | 20.7% | n/a | 20.7% |
| False-hit rate (semantic hits) | n/a | 20.0% (4/20) | n/a | 20.0% (4/20) |

What the numbers do and do not say:
- The cost savings are mechanical (fewer or cheaper calls) but **say nothing about quality**; router savings in particular come
  with an unmeasured quality cost. Hit rate is driven by how many repeats/paraphrases the designed workload contains.
- **Semantic caching returned wrong answers.** At 0.92, 4 of 20 semantic hits were wrong, all on handwritten traps: ascending vs
  descending sort, enable vs disable autocommit, pros vs cons, and "Is Python faster than Java?" vs "Is Java faster than Python?"
  (similarity **0.993**). Embeddings cannot separate antonyms or word order; the lexical guards only cover numbers, negation and code.
  Raising the threshold helps but does not remove them. At 0.96 there was 1 false hit in 10 semantic hits (cost saved 17.8%
  instead of 19.5%). On the QQP threshold sweep (2000 pairs) false hits are 17% of hits at 0.92 and 9.6% at 0.96 (5.5% at 0.98).
  The in-workload false-hit rate is lower than the sweep's because the cache holds only ~90 entries (fewer near neighbours).
  **Treat the semantic cache as opt-in for workloads that tolerate near-duplicates; the exact cache had 0 wrong hits.**
- Multi-turn context and system-prompt variants: 0 false hits (scope isolation and the exact-only rule worked).
- Cache overhead is real: on a cold cache every miss pays embedding + Redis lookup (~20 ms here), so cache-only P50/P95 were
  *worse* than baseline while the mean improved only because of hits. Run-to-run latency noise on this machine was ~10%.
- **Routing:** on public prompts the rule-based router (accuracy 0.860) beat the ML router (0.740), the opposite of the Phase 3
  author-data result: the ML model learned the author's phrasing. Both miss GSM8K word problems (recall ~0.37-0.40) because
  they contain no "hard" keywords. The default classifier therefore stays `rules`.

## Reliability and usage controls (Phase 5)

**Retries / backoff** (`app/services/reliability.py`): retryable errors (`rate_limit`, `timeout`, `unavailable`, `invalid_response`; configurable via
`RETRYABLE_KINDS`) are retried up to `RETRY_MAX_ATTEMPTS` (default 3) with exponential backoff (0.5 s, 1 s, ... capped, +-20% jitter). `Retry-After` is
respected; if it exceeds `RETRY_MAX_AFTER_WAIT_S` (10 s) the gateway stops waiting and fails over. Non-retryable errors (400/401/403/404/422, blocked prompts) are
returned immediately: never retried, never failed over. One special case: HTTP 404 from a provider (`model_unavailable`: the model was withdrawn or is closed to your account, even if the provider's
`/models` list still shows it) is never retried either, but an *auto-routed* request falls back to another model, routing avoids that model for 10 minutes, and a
*named* model returns a clear `502 model_unavailable` pointing at `scripts/list_models.py`.

**Circuit breaker** (per provider): opens after `BREAKER_FAILURE_THRESHOLD` (5) consecutive retryable *health* failures (timeouts, 5xx, bad responses; **429 rate limits do not count**: they are a capacity signal, and counting them made a healthy-but-throttled provider look dead), rejects instantly for `BREAKER_OPEN_S` (30 s),
then allows one half-open probe. Routing skips providers whose circuit is open; state is in `/health/providers` and `gateway_circuit_breaker_state`.

**Fallback:** only for auto-routed requests, to the next-best model of the same tier (cost/latency order). A model named by the client (body or
`X-Model-Override`) is never swapped: you get that model or its error. Cross-tier fallback (cheap<->strong) is off by default (`FALLBACK_CROSS_TIER`) because it
silently changes cost or quality. Fallbacks are sequential (never parallel), logged, counted in `gateway_fallbacks_total` and returned as `X-Fallback-From`.
If everything fails the client gets 429 / 504 / 502 / 503 (with `Retry-After` when known): failures are not hidden.

**Rate limits** (`app/services/limits.py`, `config/limits.yaml`): per-team Redis token buckets for requests/minute (with burst) and tokens/minute. Token usage is
*reserved* up front (estimated input + `max_tokens`, or 1024 if unset) and *reconciled* with the real usage after the call (refunded on failure). Violations return
HTTP 429 + `Retry-After`. Cache hits count as requests but spend no tokens.

**Budgets:** monthly (UTC) cost budget per team, stored as integer nano-USD in Redis. The worst-case cost is reserved atomically (Lua check-and-increment) before
the provider call and settled to the actual cost after, so concurrent requests cannot overspend; tests fire 40 simultaneous reservations at a $10 budget and exactly 10
succeed. Crossing `warn_at` fractions (50/80/95%) logs a warning, counts `gateway_budget_warnings_total` and adds `X-Budget-Warning`. Exhausted budget => HTTP **402**
`budget_exceeded` (not 429, so clients do not retry-loop). Cache hits are still served (they cost nothing). Simulated mock costs count toward budgets.
`GET /v1/usage` shows a team's spend and limits. `0` = unlimited; `strict_teams: true` rejects unknown teams with 403.

Notes: the limits fail **open** if Redis is down (logged, `gateway_limits_errors_total`, skipped for 10 s); a single request can overshoot a budget by at most the
amount its real cost exceeds its reservation (only when output exceeds `max_tokens`/the 1024 default estimate). Rate-limit state lives in Redis under a separate
`<prefix>-limits:` namespace, so `DELETE /v1/cache` never resets it. On Windows use `127.0.0.1` rather than `localhost` for Redis (IPv6 resolution stalled connections ~2 s).

## Streaming and tool calling (Phase 8)

**Streaming** (`"stream": true`) returns OpenAI-compatible Server-Sent Events: a `chat.completion.chunk` per increment (first chunk carries `role`), a final chunk with
`finish_reason`, optionally a usage chunk (`"stream_options": {"include_usage": true}`), then `data: [DONE]`. Retries, the circuit breaker and same-tier fallback work
exactly as for normal calls **until the first chunk arrives**, so those failures are still ordinary JSON HTTP errors (400/429/502/...). After the first byte the status is
already 200 and retrying could duplicate text, so a provider failure mid-stream is sent in-band as `data: {"error": {...}}` followed by `[DONE]`; the text already delivered
stays (no fake `stop`), the failure counts against the provider's circuit breaker, and the request is still billed for the tokens that ran (reservations are settled in a
`finally`, also when the client disconnects). Streams never read or write the cache (`X-Cache: BYPASS`): a cached answer cannot replay chunking and a half-delivered answer
must never be stored. Cost headers are omitted for streams (unknown until the end); request `include_usage` for token counts.

**Tool calling** uses the OpenAI format (`tools`, `tool_choice` = `none|auto|required|{function}`, assistant `tool_calls`, `role: "tool"` results) and works with and without
streaming. OpenAI/Groq are passed through; **Gemini** and **Anthropic** are translated (`functionDeclarations` / `tool_use`+`tool_result` blocks, consecutive results merged into one turn,
unsupported JSON-schema keys stripped for Gemini). Gemini 3 requires each function call's *thought signature* to be sent back, so the gateway carries it inside the tool-call `id`
(`call_<random>.<signature>`): clients must echo ids unchanged, which every OpenAI client does. Requests involving tools are never cached (same reasoning as above).
Mock provider: with `tools` it deterministically calls the first (or forced) tool; `MOCK_STREAM_FAIL_AFTER=N` breaks a stream after N chunks to test partial responses.

**Verified live:** Groq `gpt-oss-20b` (stream, tool call, streamed tool call, tool-result round trip) through the gateway; Gemini `gemini-3.5-flash-lite` through the adapter. **Not verified live:**
Anthropic and OpenAI (no keys): their translation is covered by unit tests against canned responses written from the provider docs, so treat them as untested against the real APIs.
Limits: one choice (`n=1`), text-only content, tool *execution* is the client's job (the gateway only relays calls).

## Advanced routing (Phase 9)

`config/routing.yaml` selects the engine (`engine:`, or `ROUTING_ENGINE=tiered|scored`):

- **`tiered`**: the Phase 3 logic and the code default when the key is absent (classify -> tier -> cheapest or fastest model). It ignores history.
- **`scored`** (shipped): for each allowed, healthy model the decision engine estimates the quality, cost, latency and failure rate to expect for *this* request,
  drops models that break a hard constraint of the policy, and picks the highest utility:
  `utility = w_quality*quality - w_cost*s(cost/cost_scale) - w_latency*s(latency/latency_scale) - w_availability*min(1, (error_rate/0.5)^2)`, with `s(x) = x/(1+x)`.

**Historical metrics.** Every successful request records latency, tokens and cost per model and complexity (window of 200). Failures feed a time-decayed failure rate
(half-life 120 s; a 429 counts as half a failure; local circuit-open rejections, bad requests and auth errors are not counted). Each estimate is
`(k*prior + n*observed) / (k + n)`: a model with no history behaves like its prior, a model with plenty behaves like its measurements. Expected cost uses the model's
*measured* output length, so a reasoning model that bills 1,500 hidden tokens is not "cheap" just because its price per token is. With `ROUTING_STATS_PERSIST=true`
(the Docker default) the statistics are kept in Redis (`<prefix>-routing:stats`) and survive restarts; Redis problems never fail a request (several gateway processes on
one Redis overwrite each other's snapshot, last writer wins).

**The priors are assumptions.** `config/model_profiles.yaml` holds the starting beliefs per tier (expected quality for easy/hard queries, latency, output tokens) with
per-model overrides. Latency and token overrides for the Groq and Gemini models are rounded central values from real runs on 2026-12-01 (those runs used different
`max_tokens` and reasoning settings, so they are not precise). **Quality is not measured for any model**: the numbers encode the same judgement as `tier` in `pricing.yaml`
and matter mostly through the policy's `min_quality` floor. Measured quality can be fed in with `StatsRegistry.observe_quality` (that is what Phase 11's judge is for).

**Policies.** Built-in presets: `balanced` (shipped default), `cost`, `latency`, `quality`. A team picks one with `teams.<name>.policy` (the legacy `objective: cost|latency` means
the preset of that name). Custom policies go under `policies:` and may `extends` a preset or another policy: `weights` (quality, cost, latency, availability), `min_quality` (one number
or per easy/hard), `max_latency_ms`, `max_cost_usd` (expected, per request), `max_error_rate`, `latency_stat: p50|p95`, `strict`.
```yaml
policies:
  fast-and-cheap: {extends: cost, max_latency_ms: 4000, latency_stat: p95}
teams:
  support-bot: {policy: fast-and-cheap, allowed_models: [gpt-4o-mini, claude-haiku-4-5]}
```
If no model meets every constraint they are relaxed (latency/cost caps first, then the error-rate cap, the quality floor last) and the reason says which; with `strict: true` the
answer is 503 `no_model_meets_policy` instead. Unknown policy names stop the gateway at startup, not on the first request. Fallbacks stay in the chosen model's tier; with
`FALLBACK_CROSS_TIER` models of the other tier that failed a constraint come last.

**See why a model was chosen.** `X-Routing-Policy` on responses; `GET /v1/routing/stats` (what has been measured, and what the engine currently expects per model);
`POST /v1/routing/explain` (body = a chat request, `X-Team-Id` honoured: classifies it and scores every candidate with each term of its utility and each constraint it violates;
calls no provider and records nothing). Prometheus: `gateway_routing_policy_decisions_total{policy,model}`, `gateway_routing_model_latency_ms`, `gateway_routing_model_error_rate`.
With the shipped priors the scored engine picks the same *tier* as `tiered` (tested for the mock, OpenAI+Anthropic, Groq, Groq+Gemini and all-provider pools) and, except with every
provider configured, the same model. There an easy query goes to `gpt-4o-mini` rather than `openai/gpt-oss-20b`, because expected cost includes output length and gpt-oss's reasoning
tokens are billed (that rests on the output-length priors above).

**Verified live** (Docker stack, `ROUTING_ENGINE=scored`, the Groq pair, 5 real requests): easy queries went to `gpt-oss-20b`, hard ones to `gpt-oss-120b`, `X-Routing-Policy` was set, measured
latency and output length were blended into the estimates, and after `docker compose restart app` the history was restored from Redis. The priors turned out conservative for this setup
(`GROQ_REASONING_EFFORT=low`): easy answers took ~0.4 s and ~50 tokens against priors of 2 s and 900 tokens, and three requests already moved the expected easy latency from 2000 to 1404 ms.
**Not verified live:** policies other than `cost`, behaviour during a real provider outage (covered by unit and mock-provider tests), and pools with OpenAI/Anthropic/Gemini models.
To use the scored engine with a personal routing file, add `engine: scored` to it or set `ROUTING_ENGINE=scored` in `.env`.

### Rules vs ML on unseen datasets

```powershell
python -m router.compare                    # a few minutes on CPU; downloads ARC, MATH and MMLU once (cached, git-ignored)
python -m router.compare --no-embeddings    # skip the MiniLM experiment
```
Writes `router/artifacts/compare_report.md` and `compare.json` (full tables, bootstrap intervals, the datasets' revisions). The ML router (TF-IDF + logistic regression on the 211
authored queries) never saw these data. "Hard" means: ARC-Challenge (vs ARC-Easy), MATH levels 4-5 (vs 1-2), MMLU college/professional subjects (vs high-school), or, for the Phase 4
workload, GSM8K/MBPP (vs QQP). **These labels are proxies for "needs a stronger model"; no model answered these queries, so nothing here measures answer quality.** Classes are balanced
(300 per class, subject/level-stratified; the workload has 90 easy / 60 hard), so 50% is chance.

| Accuracy (95% bootstrap interval) | rules | ml | hybrid (ml, rules below 0.7 confidence) | embed (MiniLM + LR, experiment) |
|---|---|---|---|---|
| authored queries, 5-fold CV (the data ml was built from) | 82.9% | **95.7%** | - | 96.7% |
| ARC Easy vs Challenge | 53.5% | 52.5% | 55.3% | 54.5% |
| MATH level 1-2 vs 4-5 | 54.8% | 50.8% | 53.5% | **60.8%** |
| MMLU high-school vs college/professional | 52.0% | 50.0% | 50.7% | 53.2% |
| **macro average, the three public benchmarks** | 53.4% (51-56) | 51.1% (49-53) | 53.2% (51-55) | 56.2% (54-58) |
| Phase 4 workload (labels from the source) | **98.7%** | 82.0% | 90.7% | 56.7% |

What this says, and what it does not:
- ML's advantage shows **only on data like its training set**. On unseen data it is no better than the rules: ml minus rules is -2.3 points on the public benchmarks (interval -5.1 to +0.5,
  so no reliable difference) and -16.7 on the workload. As in Phase 4 it looks like the model learned the author's phrasing (the labels were written by the same author).
- **On public difficulty labels neither classifier works**: every one is within a few points of chance. Training on more varied data does not rescue it (leave-one-dataset-out: 52-54% for TF-IDF), and
  inside ARC even in-domain cross-validation reaches only 54%, so ARC-Challenge is not distinguishable from ARC-Easy by wording; MATH is (71% in-domain), which is where the embedding model gained.
  ML calls more queries hard than the rules do (hard-recall 35-44% vs 16-45%) at lower precision, so its errors move rather than disappear.
- `hybrid` is ahead of plain `ml` on every dataset, but significantly so only on the workload (+8.7 points) and pooled over the public benchmarks (+2.1, interval +0.2 to +3.9): the rules add signal
  where ML is unsure. It does not beat the rules alone.
- The embedding classifier is better than TF-IDF on the public benchmarks (+5.1 points, interval +2.1 to +8.1) but collapses on the workload (56.7%) and costs ~31 ms per query against 0.09 ms (rules)
  and 0.5 ms (ml). It is an experiment; it is not wired in.
- Routing decisions (`balanced`, Groq pair, cold start, simulated cost; `compare_report.md` section 4): hard queries sent to the cheap model: rules 53%, ml 50%, hybrid 51%, embed 33%; easy queries
  sent to the strong model: 17%, 32%, 24%, 54%. A router that is *cheaper than the oracle* gets there by under-routing hard queries, which is a quality risk this comparison cannot price.
  `balanced`, `cost`, `latency` and the tiered engine make identical decisions on this pool (the quality floor decides), and `quality` sends everything to the strong model.
- **Conclusion: the default classifier stays `rules`.** Nothing here supports switching to ML, and a better router needs labels from *outcomes* (did the cheap model's answer pass a judge?), not from
  text-difficulty proxies. That is Phase 11. Limits: 211 training queries, proxy labels, intervals only cover resampling the queries, simulated cost = list prices x the priors above.

## Tests

Cache tests need Redis Stack: `docker compose up -d redis` (they skip automatically if it is unreachable).

```powershell
python -m pytest
```
No real API calls are made (httpx `MockTransport` + the mock provider).

## Current limitations

Message content must be text (no images/audio); one choice per request; cached answers are never streamed. The limits and breaker state are per-Redis / per-process respectively (breaker state is in-memory, so each gateway process has its own).
