# Intelligent LLM Gateway

OpenAI-compatible gateway in front of multiple LLM providers: semantic caching, model routing, retries and fallback, per-team limits and budgets, security, monitoring, and an evaluation framework that measures what the cache and the router save and what they get wrong.

**Status: Phases 1-6 and 8-11 complete** — proxy, providers, caching, routing, evaluation, reliability/limits, monitoring,
streaming + tool calling, the scored routing engine, security/multi-tenancy (API keys, roles, audit log, abuse limits), and advanced evaluation (an LLM judge, human-review tooling, routing-quality and cache-precision measurement, regression checks).
Phase 7 (the architecture write-up) is not written yet, so the phase numbers jump from 6 to 8.
**No human labels exist yet**, so the judge is unvalidated: read [Advanced evaluation](#advanced-evaluation-phase-11) before trusting a judged number.
**Security is OFF by default** (so local demos need no key): read [Security and multi-tenancy](#security-and-multi-tenancy-phase-10) before putting the gateway on any port other people can reach.

## Screenshots

Taken from the [Docker stack](#run-with-docker-full-stack) while `scripts/demo_traffic.py` and about ten minutes of steady requests were running. Most requests went to the mock models; a handful were routed to Groq's free tier. Costs are estimates (simulated for the mock models) and these are demo numbers, not a benchmark: measured throughput is under [Load test](#load-test).

### Grafana dashboard

![Grafana dashboard: overview and caching](screenshots/04-grafana-overview-caching.png)

**Overview and Caching.** Request rate by status, end-to-end latency, exact vs semantic hit rate, cache outcomes, cache lookup latency and nearest-neighbour similarity.

![Grafana dashboard: cost and tokens, models and routing, provider latency](screenshots/05-grafana-cost-routing-latency.png)

**Cost and tokens, Models and routing, Provider latency.** Estimated cost and the savings from the cache and from routing, which model served each request, and latency per model.

![Grafana dashboard: reliability, team usage controls, offline evaluation](screenshots/06-grafana-reliability-team-limits-evaluation.png)

**Reliability, Team usage controls, Offline evaluation.** Circuit breakers, rate-limit violations, budget use and rejections per team, and the last offline evaluation run (static values from `eval/reports/`, not live traffic). The failure panels are empty: no provider call failed during this run.

<details>
<summary>Security and answer-quality rows (mostly empty unless switched on)</summary>

![Grafana dashboard: security and answer quality](screenshots/07-grafana-security-quality.png)

The authentication and access counters stay at zero while `AUTH_MODE` is off, and the answer-quality panels stay empty until quality sampling is enabled: see [Security and multi-tenancy](#security-and-multi-tenancy-phase-10) and [Advanced evaluation](#advanced-evaluation-phase-11).

</details>

### Prometheus

![Prometheus targets page: the gateway and Prometheus are up](screenshots/02-prometheus-targets.png)

![Prometheus graph page: chat requests by status and cache results](screenshots/03-prometheus-graphs.png)

**Targets, and two queries over the last ten minutes.** Chat requests per second by status (the 402s and 429s come from the demo teams with a tiny budget and a low rate limit) and cache lookups by outcome.

### API docs

![Swagger UI of the gateway](screenshots/01-gateway-api-docs.png)

**OpenAPI docs at `/docs`.** The OpenAI-compatible `/v1/chat/completions`, plus health, metrics, cache, usage, routing, key management, audit and quality endpoints.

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
The app container runs as an unprivileged user (uid 10001) with all Linux capabilities dropped and `no-new-privileges`; the audit log lives on the `audit-data` volume
(`down -v` deletes it too). To keep the gateway's own secrets in files rather than environment variables, see `docker-compose.secrets.yml` (Security section below).
With one worker the gateway's Python code runs in one process: one event loop and one encoder thread (*What limits it now* under Load test). `WEB_CONCURRENCY=2 docker compose up -d app` starts two workers in the container, each with its own copy of the embedding model (about 0.6 GB); what they share and what they do not is under *Several workers* there.

### Monitoring

The dashboard (59 panels) covers: total requests and status codes, end-to-end latency (avg / P50 / P95), exact vs semantic hit rate, cache outcomes and misses,
semantic similarity and rejections, estimated cost by model, tokens, cache and routing savings, model distribution, routing decisions, LLM latency by model,
provider failures, retries, fallbacks, circuit breaker state, rate-limit violations, team budget usage, fail-open backend errors, and the last offline
evaluation run's false-hit rate and cost savings (static gauges loaded from `eval/reports/threshold_0.96/summary.json`: *not live traffic*), and a *Security and access* row
(authentication outcomes, access denials by reason, address lockouts, audit events recorded and audit events that could not be stored), and an *Answer quality and cache precision* row (Phase 11: judged adequacy per model,
cache precision per similarity band, judge spend; empty until quality sampling is switched on), and a *Cache-hit verifier* row
(results, candidates turned away, time per check; empty until the verifier is switched on).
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
`/health/providers`, `/v1/models`, `/v1/usage`, `/v1/routing/stats`, `/v1/routing/explain`, `/v1/whoami`, `/v1/keys`, `/v1/audit`, `/metrics`.
With `AUTH_MODE=required` every `/v1` call also needs `Authorization: Bearer <key>` (and `X-Team-Id` is no longer how you pick a team).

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
pre-filter) + single-turn question + cosine similarity >= `SEMANTIC_THRESHOLD` + matching numbers, negation (also a hyphenated `non-`) and code
blocks. Cache keys also include `CACHE_VERSION`. Redis errors fail open (request served uncached, `gateway_cache_errors_total`).

Controls: `X-Cache-Bypass: true` skips lookup *and* store; `DELETE /v1/cache` (with `X-Team-Id`) or `?all=true`
invalidates; `GET /health/cache`. Settings: `CACHE_ENABLED`, `SEMANTIC_CACHE_ENABLED`, `CACHE_TTL_S`, `SEMANTIC_THRESHOLD`.

**Threshold:** the default is **0.96**, raised from 0.92 after the Phase 4 measurements (see Evaluation). It is a trade-off, not a
guarantee: with MiniLM a plain paraphrase ("What is a Python list?" vs "Explain Python lists") scores ~0.89 and is NOT served from
cache, and some wrong matches (antonyms, word order) still score above 0.96 or can occur at any threshold. The committed
`eval/reports/report.md` was measured at 0.92; `eval/reports/threshold_0.96/report.md` at the current default.

### Verifying semantic hits (optional)

The embedding model finds the nearest cached question, but it cannot read the two questions together. With `CACHE_VERIFIER_ENABLED=true` a **cross-encoder** (`cross-encoder/quora-distilroberta-base`, trained on duplicate-question pairs) does: it returns the probability that the new and the cached question ask the same thing, and a semantic hit is served only when that probability reaches `CACHE_VERIFIER_THRESHOLD`. **Off by default.**

*Why it exists.* The lexical guards catch numbers, negation and code, not meaning. On the committed pair files, measured with the real MiniLM embedder, "Is Java faster than Python?" vs "Is Python faster than Java?" scores 0.993 and "How do I convert Celsius to Fahrenheit?" vs "...Fahrenheit to Celsius?" 0.995: both pass the 0.96 threshold and both guards. Of the 109 handwritten pairs, 10 are candidates at cosine >= 0.96 with the guards on (8 equivalent and those 2 different ones). A lower threshold would win many more hits and, without a verifier, serve wrong ones: at >= 0.86 there are 53 candidates, 34 equivalent and 19 different. Shifting that trade is what the verifier is for. **How well it does so is in "Measured" below.**

*The rule: serve only on a clear yes.* A model that is not loaded, a check slower than `CACHE_VERIFIER_TIMEOUT_MS` (time waiting for a free worker counts), an exception, a score that is not a number between 0 and 1, and a cached entry stored without its question text are all a **miss**: never an error for the client, and the new answer is cached under its own key as usual. The verifier is asked only after similarity and the lexical guards already agreed, and only about the single nearest entry: if it says no, the next-nearest one is not tried. It can only remove hits, never add one.

| Setting | Default | Meaning |
|---|---|---|
| `CACHE_VERIFIER_ENABLED` | `false` | switch it on (needs `SEMANTIC_CACHE_ENABLED`, which is the default) |
| `CACHE_VERIFIER_MODEL`, `CACHE_VERIFIER_REVISION` | `cross-encoder/quora-distilroberta-base`, a pinned commit | an empty revision means the newest one of the named model; any model must give exactly one score per pair |
| `CACHE_VERIFIER_THRESHOLD` | `0.5` | the model's own decision boundary; **not tuned** on this project's data |
| `CACHE_VERIFIER_TIMEOUT_MS` | `400` | per candidate, queue time included |
| `CACHE_VERIFIER_CONCURRENCY` | `2` | predictions running at once, in the verifier's own thread pool (the event loop stays free) |

What you can see: the `X-Cache-Verifier-Score` response header on `HIT-SEMANTIC`; a `verifier` block (`enabled`, `loaded`, `model`, `threshold`) in `GET /health/cache`; the metrics `gateway_cache_verifier_checks_total{result}` (`accepted`, `rejected`, `error`, `timeout`, `unverifiable`), `gateway_cache_verifier_seconds` and `gateway_cache_verifier_score`; and a dashboard row. The logs say that a candidate was declined and why, never what was asked.

**Storage and privacy.** While the verifier is on, a new semantic cache entry also stores the question text (cut to its first 1,000 characters, the part the model reads; the entry already holds the full answer, has the same TTL and is removed by `DELETE /v1/cache`). Entries written while it was off carry no text: they are never served while it is on (`unverifiable`) until they expire or you clear the cache.

**The model.** The first start downloads it (about 330 MB, Apache-2.0) from huggingface.co. If that fails the gateway still starts and semantic hits are simply declined (`loaded: false` in `/health/cache`). The Docker image does not contain the model, so every new container downloads it again.

*Measuring it.* `python -m eval.verifier_eval` scores labelled question pairs (`eval/datasets/adversarial.jsonl` and `verifier_pairs.jsonl`: 109 handwritten pairs, 49 equivalent, labelled by the assistant and not reviewed by a human) and reports, per cosine threshold, the equivalent hits the verifier would lose and the wrong hits it would stop, with Wilson intervals, the same two numbers across verifier thresholds, which kinds of pair it gets wrong and the time per check. It runs offline and never downloads (`--allow-download` is the explicit opt-in); `--qqp N` adds QQP pairs in a section of their own, marked optimistic because the default model was trained on QQP.

**Measured** (`python -m eval.verifier_eval`, model `cross-encoder/quora-distilroberta-base`, verifier threshold 0.5, the 109 handwritten pairs, guards on; full report in `eval/reports/verifier/report.md`):

| cosine at least | candidates | without verifier: correct / false | with verifier: correct / false | equivalent hits lost | wrong hits stopped |
|---|---|---|---|---|---|
| 0.80 | 74 | 44 / 30 | 33 / 2 | 11/44 = 25% (95% CI 15% to 39%) | 28/30 = 93% (95% CI 79% to 98%) |
| 0.86 | 53 | 34 / 19 | 25 / 2 | 9/34 = 26% (95% CI 15% to 43%) | 17/19 = 89% (95% CI 69% to 97%) |
| 0.92 | 27 | 16 / 11 | 15 / 2 | 1/16 = 6% (95% CI 1% to 28%) | 9/11 = 82% (95% CI 52% to 95%) |
| 0.96 | 10 | 8 / 2 | 7 / 0 | 1/8 = 12% (95% CI 2% to 47%) | 2/2 = 100% (95% CI 34% to 100%) |

A check took 38 ms on average (95th percentile 53 ms) over 109 sequential calls on one machine, so the default 400 ms timeout is far above it. Measured again later with the same pairs: 31.5 ms (95th percentile 35.8 ms) with torch's default 4 threads and 42.6 ms (49.4 ms) with one thread, which is the gateway's default now (`EMBEDDING_THREADS`, see Load test). Raising the verifier threshold from 0.5 to 0.9 loses more equivalent hits (25% to 41%) and stops no more wrong ones (93% both), and 0.1 to 0.4 lose fewer (11% to 20%) while stopping 90% to 93%, so 0.5 is not obviously the best: **the threshold is tuned on pairs you can see here, confirm it on pairs you have not looked at.** The pairs are hard near misses written by the assistant and labelled by it (no human review), not live traffic, so these rates are not the share of real requests that would change. The model was trained on QQP, which is why QQP is not used to judge it. The tests around the model use a fake scorer and a stand-in model.

**Limits:** top-1 only; English pairs only; no circuit breaker (a model that hangs costs each semantic candidate up to `CACHE_VERIFIER_TIMEOUT_MS` until it recovers); one more model in the process (memory and CPU) and one prediction per semantic candidate; the handwritten pairs are near misses chosen to be hard, not a sample of real traffic.

## Model routing (Phase 3)

A request with no `model`, `"auto"` or `"default"` is **routed**: the last user message is classified `easy`/`hard`,
easy -> a `cheap`-tier model, hard -> a `strong`-tier model (tiers are set per model in `config/pricing.yaml`).
A model named in the body is honored; `X-Model-Override: <model>` wins over everything. Both are checked against the
team's `allowed_models` (403 if forbidden, 400 if unknown).

This is the `tiered` engine. Phase 9 added a `scored` engine that also weighs measured latency, failures, quality and cost per request
(see "Advanced routing (Phase 9)"); the shipped `config/routing.yaml` uses it, a config without an `engine:` key keeps the behavior described here.

Within a tier the router picks among models whose provider is configured and which the team may use, ordered by
`objective`: `cost` (the **expected cost per answer**: the model's real input and output prices times the answer length to expect, which is the prior in
`config/model_profiles.yaml` blended with what has been measured; the list price only breaks ties) or `latency` (running average of *measured* provider latency; cost until measured).
Mock models take part in auto-routing only when no real provider is configured. If a team's allow-list lacks the wanted
tier, the router degrades to the other tier and records that in the reason. Policies live in `config/routing.yaml`
(`default:` plus per-team `teams:`: `allowed_models`, `objective`, `forced_tier`). Every decision is logged
(`routing_decision`, with reasons, never the prompt) and counted in `gateway_routing_decisions_total`.
The cache is checked *before* routing and keyed by what the client asked for (`auto` / a model), so hits skip classification.

**Price guard (`require_saving`, on by default).** A tier is a label, not a price. In the saved 40-question trial (`openai/gpt-oss-120b` for everything, against the
`router_only` run) the tiered router sent 20 easy questions to `gemini-3.5-flash-lite` (tier `cheap`, $2.50 per 1M output tokens) instead of `openai/gpt-oss-120b` (tier `strong`, $0.71).
The "cheap" model wrote about half as many tokens per answer (667 against 1,505 on average, over the 20 easy questions) but charges 3.5 times as much for each of them, so the 21 questions routed elsewhere cost
72% more (0.038 against 0.022 USD). Now an easy question goes to a cheap-tier model only if that model is expected to cost **less per answer** than the cheapest strong-tier model
(same prices and answer-length expectations as above, input tokens included, `max_tokens` capping the expected answer); otherwise the strong model answers and the decision's
reason says why (`price guard: ...`). It does not apply to hard questions, to a team that forces a tier or uses `objective: latency`, or to a client that names its model. Switch it off with
`require_saving: false` in `config/routing.yaml` or `ROUTING_REQUIRE_SAVING=false`. Redirects are counted in `gateway_routing_price_guard_total{from_model,to_model}` and shown by
`POST /v1/routing/explain` (`decision.price_guard`, and `price_inversions`, the cheap-tier models that are not cheaper than a strong-tier one in your pool); at startup the gateway also logs a
`routing_price_inversion` warning for each of them: if the label is simply wrong, fix the `tier` in `config/pricing.yaml`. The `scored` engine does not use the setting, its utility already includes the expected cost.

*Measured by replaying that saved trial through the router as it is now (offline: no model was called; where the router picks a model that answered the question in the trial, that answer's recorded cost is used):*

| | models chosen for the 40 questions | cost of the 40 answers | against always-`gpt-oss-120b` (0.029812 USD) |
|---|---|---|---|
| the recorded `router_only` run | 20 `gemini-3.5-flash-lite`, 19 `gpt-oss-120b`, 1 `gemini-3.6-flash` | 0.046205 USD | +55.0% (+71.7% on the 21 that went elsewhere) |
| tiered router today, `require_saving: false` | 20 `gemini-3.5-flash-lite`, 20 `gpt-oss-120b` | 0.041329 USD | +38.6% |
| tiered router today, `require_saving: true` | 40 `gpt-oss-120b` | 0.029812 USD | +0.0% |

The replay chooses `gpt-oss-120b` for the one question that was answered by `gemini-3.6-flash` in the recorded run, so that answer was presumably a fallback after a failure and not a routing choice.
**This removes the extra cost; it does not create a saving.** The trial's pool had no cheap-tier model that is cheaper per answer than `gpt-oss-120b`, so everything now goes to it, which is also the baseline, and the trial's
quality comparison (19 graded pairs) has nothing left to compare. Money is saved only when the pool holds a model that is really cheaper, for example `openai/gpt-oss-20b` ($0.075 / $0.30 per 1M tokens); that model was not part of the saved trial, so what it would save and what it would cost in quality is **not measured**.
Limits: the comparison uses the expected cost of a typical answer (priors until measured), not the cost of that particular answer; a tie goes to the strong model; the reference is the single cheapest strong-tier model.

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
python -m eval.build_dataset --pinned        # the same workload from the dataset revisions recorded in eval/datasets/manifest.json (what CI uses)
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
and matter mostly through the policy's `min_quality` floor. Measured quality can be fed in with `StatsRegistry.observe_quality`: Phase 11's judge does that when you switch it on
([Advanced evaluation](#advanced-evaluation-phase-11)); it is off by default, so with the shipped configuration these numbers stay assumptions.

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
  text-difficulty proxies. [Phase 11](#advanced-evaluation-phase-11) provides the tools for that. Limits: 211 training queries, proxy labels, intervals only cover resampling the queries, simulated cost = list prices x the priors above.

## Security and multi-tenancy (Phase 10)

**Two modes, and you choose.** `AUTH_MODE=off` (the shipped default, `config/security.yaml`) changes nothing for you: `X-Team-Id` is trusted, so *anyone who can reach the port can spend any
team's budget, read its usage and clear its cache*. That is fine on your own machine and wrong on anything else (the gateway logs an `auth_disabled` warning at startup so it is never silent).
`AUTH_MODE=required` makes every `/v1` call carry `Authorization: Bearer <key>`; the **team comes from the key**, and an `X-Team-Id` naming a different team is refused (403 `team_mismatch`).

```powershell
python -m app.security generate-key        # 1. a random value for GATEWAY_ADMIN_KEY (run it again for GATEWAY_KEY_PEPPER and METRICS_TOKEN)
#   2. in .env:  AUTH_MODE=required   GATEWAY_ADMIN_KEY=<value>   GATEWAY_KEY_PEPPER=<value>   METRICS_TOKEN=<value>
docker compose up -d --build               # 3. the gateway refuses to start if the admin key is missing, short (< 32 characters) or a placeholder
$admin = @{ Authorization = "Bearer <GATEWAY_ADMIN_KEY>" }                       # 4. mint one key per person or application (shown ONCE)
Invoke-RestMethod http://localhost:8010/v1/keys -Method Post -Headers $admin -ContentType application/json `
  -Body (@{ team = "team-a"; role = "member"; name = "alice" } | ConvertTo-Json)
Invoke-RestMethod http://localhost:8010/v1/whoami -Headers @{ Authorization = "Bearer <the new key>" }
```
The browser playground (`/ui`) asks for a key when the gateway needs one; it keeps it in the page's memory only (not in the URL, not in `localStorage`).
`python scripts/demo_traffic.py --admin-key ...` creates short-lived keys for its demo teams and revokes them afterwards.

**Keys.** `llmgw_<10 hex id>_<256-bit random secret>`. Redis stores only `HMAC-SHA256(pepper, id:secret)`, so a copy of Redis cannot call the gateway, and with a pepper kept outside Redis it
cannot even be used to check guesses. (A slow password hash would add latency to every request and buys nothing for a 256-bit random secret.) Keys are looked up on every request, so **revocation
takes effect on the next call**. Optional expiry (`expires_in_days`, or `default_key_ttl_days` in the config); `POST /v1/keys/{id}/rotate` issues a replacement and revokes the old key now or after
`grace_s`. Unknown id, wrong secret and malformed key give the same 401 `invalid_api_key`; a revoked or expired key says so only after its secret has verified. If Redis is down, authentication **fails closed**
(503, never "let them in"); only the admin key from the environment keeps working, so you can still get in. Changing the pepper invalidates every stored key.

**Roles** (a key may be narrowed to fewer scopes, never more):

| Role | Scopes | Meant for |
|---|---|---|
| `member` | `chat models usage explain` | an application or person using the gateway as their team |
| `team_admin` | member + `cache keys audit` | runs a team: its keys (member / team_admin only), its cache, its audit trail |
| `admin` | everything, including `stats health any_team` | the platform: all teams, `GET /v1/routing/stats`, `/health/providers`, `DELETE /v1/cache?all=true` |

| Endpoint | Needs |
|---|---|
| `POST /v1/chat/completions`, `POST /v1/routing/explain`, `GET /v1/models` (only the models the team may use), `GET /v1/usage`, `GET /v1/whoami` | `chat`, `explain`, `models`, `usage`, any valid key |
| `DELETE /v1/cache` (own team), `/v1/keys*` (own team), `GET /v1/audit` (own team) | `cache`, `keys`, `audit` |
| the same for another team, `DELETE /v1/cache?all=true`, `GET /v1/routing/stats`, `/health/providers`, `/health/cache` | `any_team`, `stats`, `health` (admin) |
| `/health`, `/ui`, `/docs`, `/openapi.json` | nothing (public); `/metrics` is public unless `METRICS_TOKEN` is set |

A team admin cannot mint a key above their own role or in another team, and a key in another team looks exactly like one that does not exist (404). With `AUTH_MODE=off` the key and audit endpoints
answer 409 `auth_disabled`: otherwise anyone could mint keys that become valid the day auth is switched on.

**Tenant isolation.** The team is taken from the key and nowhere else, then used everywhere state is kept: the exact-cache key and the semantic-cache filter (a prompt cached by team A is never served to
team B, whether repeated word for word or by meaning), rate-limit buckets and budgets, usage, the model allow-list, `explain`, key management and the audit trail. `DELETE /v1/cache` clears one team's entries
(a team admin only their own) and never touches keys or audit, which live under their own Redis prefixes (`<prefix>-auth:`, `<prefix>-audit:`). Isolation is tested, not assumed:
`tests/integration/test_auth_redis.py` runs against real Redis and checks exact and semantic isolation across teams, that a spoofed `X-Team-Id` reaches neither the cache nor the provider, per-team limits and usage,
and the scope of invalidation; `test_auth_api.py` runs the same matrix for every endpoint and role. Removing an authorization check on purpose (mutation testing) makes those tests fail.

**Abuse protection** (applies to every caller, **including with `AUTH_MODE=off`**; the limits are in `config/security.yaml`). A request body above `max_body_bytes` (1 MiB) is refused with 413 *while it is read*,
not afterwards; chat requests are checked for message count and size, tool-schema size, stop sequences and `max_tokens` (default ceiling 8192, which a team may lower) *before* any provider is called or a token reserved.
Per team: `allow_streaming`, `allow_tools`, `max_tokens`. Wrong keys from one address (10 in 5 minutes by default) lock that address out for 5 minutes (429 with `Retry-After`, valid keys included); only keys that fail
to verify count, so a client retrying with a revoked key cannot lock anyone out. Behind a reverse proxy set `TRUSTED_PROXIES` (CIDRs): only then is `X-Forwarded-For` believed, and only real IP addresses from it are used.
Every response carries `X-Content-Type-Options`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, a request id (`X-Request-ID`; a caller's own is kept only if it is 8-64 safe characters) and, for `/v1`, `Cache-Control: no-store`.

**Audit log.** One event per API call plus the security events (failed login, lockout, access denied, rejected request, key created / rotated / revoked, cache invalidated, audit read). An event says *who*
(team, key id, role), *what* (method, path, status, outcome), *when*, *from where* (address, request id) and a few facts about the call (model, cache result, routing, estimated cost): **never a prompt, an answer or a key**
(forbidden fields are dropped, secrets are redacted, strings are clipped). Sinks: the `gateway.audit` logger (`docker compose logs app`), an in-memory ring, an append-only **hash-chained file**
(`AUDIT_LOG_PATH`: each record contains the hash of the previous one, so editing or deleting a record in the middle is detectable) and Redis streams per team (`AUDIT_REDIS_STREAM=true`: they survive restarts and are what
`GET /v1/audit` reads). `GET /v1/audit?team=&type=&since=&limit=` returns them: a team admin sees their own team, an admin any team (what an admin does *to* a team appears in that team's trail). Docker enables both durable sinks.
```powershell
docker compose exec app python -m app.security audit-verify /srv/data/audit/audit.jsonl     # RESULT: chain intact | TAMPERED OR CORRUPT (file, line)
```
With several workers (`WEB_CONCURRENCY`) all of them append to the one file: each append takes a lock (`audit.jsonl.lock`, next to the log) and continues from the last record in the file, so it stays a single chain that `audit-verify` accepts (*Several workers* under Load test). Repeated failure events from one source are folded (a bad-key flood produces a handful of events and a counter, `gateway_audit_suppressed_total`, not thousands of lines). Audit writes never block or fail a request
(they fail open and are counted in `gateway_audit_write_failures_total`; the dashboard has a panel for it). `audit.requests: denied` records only refused or failed calls, `off` none; security events are always kept.

**Secrets.** The admin key, pepper, metrics token and provider keys come from the environment or, if `NAME_FILE` is set, from that file (Docker and Kubernetes secrets). `docker-compose.secrets.yml` wires this for the
gateway's own three secrets and gives Prometheus the metrics token as a file as well. Nothing secret is in YAML or in git (`secrets/` and `.env` are git-ignored and kept out of the Docker build context).
Every value read this way is registered for scrubbing, and the shapes of known keys (`gsk_`, `sk-`, `AIza`, `llmgw_`, `Bearer ...`, `api_key=...`) are redacted from log lines and provider error messages even if nobody registered them,
because some providers echo the key back in their errors. Typos in `security.yaml` stop the gateway at startup instead of being ignored. (YAML trap: an unquoted `off` is the boolean *false*; `auth.mode` and `audit.requests` accept it.)

**Metrics** (no team, key or address is ever a label): `gateway_auth_requests_total{result}`, `gateway_auth_lockouts_total`, `gateway_access_denied_total{reason}`, `gateway_audit_events_total{type,outcome}`,
`gateway_audit_write_failures_total{sink}`, `gateway_audit_suppressed_total{type}`, charted in the *Security and access* row of the dashboard.

**What this does not do (read before relying on it):**
- **No TLS.** Keys travel in a header: put the gateway behind a TLS-terminating proxy (and set `TRUSTED_PROXIES`) before exposing it beyond localhost. Docker publishes every port on `127.0.0.1` only.
- **Keys are static bearer secrets**, one identity per key: no SSO/OIDC, no per-end-user identity, no scopes beyond the table above. The admin key from the environment is a root credential that cannot be revoked without a restart.
- **The lockout is in memory, per gateway process** (several instances each count separately; with several workers each one counts alone, so the limit is divided by the number of workers: *Several workers* under Load test). It makes guessing a 256-bit secret no easier, which was never feasible; it exists mostly to keep the audit log readable.
- **Redis has no password and holds cached answers in plaintext** (separated per team by key, not encrypted). Anyone who can reach Redis can read every team's cache and, without a pepper, hash-check keys. Compose publishes it on `127.0.0.1` for local pytest: do not expose it.
- **Audit tail truncation is only detectable** against a head hash you saved earlier (`audit-verify` prints it); someone with write access to the file can drop its last records. The Redis copy is a second witness, not a tamper-proof one.
- **Every team shares the same provider API keys**, so one team's spend is one account's spend: the per-team budgets are the control. There is no per-key rate limit (limits are per team).
- `/docs` and `/openapi.json` are public (they describe the API, not your data); `/metrics` lists team names and budgets until you set `METRICS_TOKEN`.
- There has been no external penetration test. The tests drive the ASGI app directly, against real Redis for the isolation checks, plus the one Docker run described below.

**Verified live** (Docker stack rebuilt with the non-root image, 2026-12-02 to 2026-12-03; every request used mock models, so no provider quota was spent): with `AUTH_MODE=required` a script ran 48 checks against the real
containers and Redis: nine endpoints answer 401 to an anonymous caller (naming a team in `X-Team-Id` is not credentials) while `/health` stays public; a team-B key gets a MISS for a prompt team A had cached and a
403 when it claims team A; a member cannot clear a cache, read stats or audit, and a team admin can clear only their own team's cache (team A's entry survived); rotating or revoking a key takes effect on the next call; a
team admin sees only their own team's audit events; ten wrong keys lock the address (429, also for a valid key, `Retry-After` set); a 2 MiB body and a chunked 3 MB body without `Content-Length` both get 413; streaming works
with a key. The container runs as uid 10001 and the audit file's hash chain verified (118 records, written across three process lifetimes: a start and two restarts). Searching the container logs, the audit file, `GET /v1/audit`, `/v1/keys`, `/metrics`,
`/openapi.json`, the Redis audit streams and the key store for the real provider keys from `.env` and for the throwaway admin key, pepper and metrics token found **no occurrence**. The playground signed in and out under its
Content-Security-Policy, kept nothing in `localStorage`/`sessionStorage` or the URL, and the PowerShell commands above work on Windows PowerShell 5.1 (with a real key in place of the placeholders). With `docker-compose.secrets.yml` the secrets were read from
`/run/secrets` by the non-root user (none in the container environment), `/metrics` answered 401 without the token, and Prometheus scraped it with the token from a file (target `up`). The stack was then restored to its default
(`AUTH_MODE=off`) and the throwaway secrets and test keys were deleted.
**Not verified live:** Grafana's new panels were not looked at (the Grafana admin login in this environment does not work, which is unrelated to this change): their queries were validated against Prometheus by the e2e test and
Grafana logged no provisioning error. No real provider was called, so scrubbing of a key *echoed by a provider* is covered by tests that fake the upstream, not by a real one. Several gateway instances, a TLS proxy in front, and hostile
clients on a real network were not tried.

## Advanced evaluation (Phase 11)

Until now the gateway's quality numbers were *assumed* (the Phase 9 priors) or measured only on mock answers (Phase 4). Phase 11 adds the means to measure answer quality and to notice when a change makes things worse:
an **LLM judge** (on a sample of live traffic, or offline), tooling to build a **human-reviewed dataset** and to measure the judge against it, a **routing-quality** measurement, **cache precision** monitoring and a **regression check**.
Everything that touches live traffic is **off by default**: with no configuration the gateway behaves as in Phase 10, calls no judge and sends no text anywhere new. The offline tools run on your machine (they are not in the Docker image).

**What a judge score is, and is not.** It is the opinion of another language model. A judge tends to prefer answers written by its own model family, text inside an answer can try to talk it into a high score (the prompt fences the data and the reply must be
strict JSON of integers, which limits that and does not remove it), and it has **not been measured against people on this project's data: there are no human labels in the repository.** The tooling to collect them is below; the labelling itself is work only a
person can do. Read every judged number as "the judge thinks" until `python -m eval.human_review report` says how often the judge agrees with people.
The rubric (`app/quality/judge.py`) scores an answer 1-5 on correctness, relevance, completeness and instruction following; an answer is **adequate** when correctness *and* relevance are both at least `adequate_at` (4). Verdicts are cached by a hash of
everything they depend on (rubric version, judge model, the texts), so re-running an evaluation does not pay twice; the cache holds hashes and scores, never text. A golden test pins the prompt: changing it forces a `RUBRIC_VERSION` bump, because scores
produced by different prompts must not be compared.

### Live sampling (off by default)

```ini
# in .env (the judge's provider needs its API key there too), or edit config/quality.yaml
QUALITY_ENABLED=true
QUALITY_JUDGE_MODEL=gemini-3.5-flash-lite
QUALITY_SAMPLE_RATE=0.05
QUALITY_CACHE_AUDIT_RATE=0.5
QUALITY_MAX_JUDGE_TOKENS_PER_DAY=50000
```
```powershell
docker compose up -d app
Invoke-RestMethod http://localhost:8010/v1/quality/stats        # needs the admin key when AUTH_MODE=required
```
Settings (`config/quality.yaml`; Docker passes the `QUALITY_*` variables through from `.env`, `QUALITY_TEAMS` is a comma-separated list, `QUALITY_MAX_JUDGE_TOKENS_PER_DAY` takes a number or `unlimited`): `sample_rate` is the share of eligible routed answers that are judged;
`cache_audit_rate` the share of semantic cache hits (rarer, so a separate knob); `teams` restricts judging to those teams (empty = all); `feed_router` (below); `adequate_at`; `max_judge_tokens_per_day`, a rolling 24 h cap counted **per gateway process and forgotten on restart** (with several workers each one gets an equal share of it);
`min_interval_s` (judge calls at least this far apart); `max_queue` (waiting jobs); `max_chars` (how much of the question and of the answer the judge sees, and it is told how much was cut). The gateway **refuses to start** if the judge model is not in
`pricing.yaml` or its provider has no API key, rather than failing on the first sample.

**It cannot slow or fail a request.** The request path only draws a random number and, for a chosen request, puts a copy of the question and the answer on a bounded in-memory queue without waiting (a full queue drops the sample and counts it). One background worker
judges one job at a time, paced by `min_interval_s`, and gives up on a job rather than wait out a provider's long rate limit. A failure while sampling or judging is caught, logged as the exception *type* only (an error text could echo a prompt) and counted in
`gateway_quality_judgements_total{kind,outcome}`. Judge calls do compete for the judge provider's quota.

**What is sampled.** Only requests a judge can grade fairly: **one plain user message** (no system prompt, no earlier turns, no tools: the judge could not see that context), **complete answers** (a stream only when it ended with `finish_reason: stop`; cut-off, failed and cancelled
streams are not judged) and **text that does not look sensitive** (emails, phone numbers and long digit runs, SSN-, key- and token-like strings, "password", "my account"...: a pattern match, not a PII detector). Requests the random draw picks that fail these tests are counted as `skipped`; cut-off answers and requests from teams outside `teams` are ignored without being counted.

**Privacy, plainly.** A judged request sends its question *and* the answer to the judge model's provider, a second third party next to the one that answered. Use `teams:` to limit judging to teams that agreed to it, and leave the feature off when prompts must not leave the gateway.
The sampler keeps no prompt or answer beyond the in-memory queue, logs none and puts none in a metric label.

**Measured quality can steer routing.** A judged routed answer is one measurement of that model for the question's complexity class (adequate = 1, not = 0), fed to the routing engine with `StatsRegistry.observe_quality` and blended with the Phase 9 prior like latency is:
`(10*prior + n*measured) / (10 + n)`, n capped at 100 so old scores fade. `GET /v1/routing/stats` shows the result. Requests where the client named the model itself are judged and charted but **not** fed to the router (they have no complexity class). With `feed_router: false` quality is
measured but never steers. The risk: measurements are gateway-wide, so with tenants you do not trust one tenant's traffic could steer routing for everybody; restrict `teams` or turn `feed_router` off.

**Cache precision.** A semantic hit has a similarity score, and the false-hit risk lives in it. For a sampled hit the judge sees the *new* question and the *cached* answer (the cache stores no source text, by design) and says whether that answer is correct and relevant for the new question.
Verdicts are tallied per similarity band (`<0.92`, `0.92-0.94`, `0.94-0.96`, `0.96-0.98`, `>=0.98`) with a Wilson 95% interval. Exact hits are not audited (same request, same team). Read a weak band as a reason to raise `SEMANTIC_THRESHOLD`, and read it with its sample size.

**Where the numbers are.** `GET /v1/quality/stats` (admin; counts since this process started, Prometheus keeps the history): judgements by outcome, adequacy per model and class with intervals, cache precision per band, budget used, queue depth; with sampling off it answers `{"enabled": false}`.
Prometheus: `gateway_quality_judgements_total{kind,outcome}`, `gateway_quality_adequate_total{model,complexity,adequate}`, `gateway_quality_judge_score{model,complexity}`, `gateway_cache_audit_total{band,verdict}`, `gateway_routing_model_quality{model,complexity}` (the engine's current estimate),
`gateway_quality_judge_tokens_total`, `gateway_quality_judge_cost_usd_total`, `gateway_quality_queue_depth`, `gateway_quality_budget_used_ratio`; every label has a bounded set of values. The dashboard's *Answer quality and cache precision* row (11 panels) stays empty until sampling is switched on.

### Offline tools

None of these calls a provider unless you pass a judge model.

**Human review** (`eval/human_review.py`): the ground truth a judge is measured against.
```powershell
python -m eval.human_review build --from-raw eval/reports/real_trial/raw --n 40      # a queue and a blind review page: eval/datasets/human/review.html
#   open review.html in a browser, rate each answer on the four criteria, press "Download labels"
python -m eval.human_review import $HOME\Downloads\labels-<you>.jsonl                  # validated, stored with who rated and when
python -m eval.human_review judge --model gemini-3.5-flash-lite                       # the judge scores the same items (spends that provider's tokens)
python -m eval.human_review report --calibration-check                                # reviewers' agreement, judge vs people
```
The page is blind (no model name, no judge score), offline (it makes no network requests; a Content-Security-Policy forbids them), keeps your progress in the browser until you download, and shows answer text as text only. Labels are validated strictly (four integers 1-5, a known item,
a reviewer name), there is one label per item and reviewer, and the consensus of several reviewers is the mean per criterion, so a split decision counts as *not adequate*. The report gives reviewer agreement (Cohen's kappa with a bootstrap interval) and, for each judge, accuracy and kappa on adequate-or-not,
rank correlation, and the **false-adequate rate**: the share of answers people rate inadequate that the judge lets through, which decides whether judged scores should be allowed to steer routing. Below 30 reviewed items, or below 10 of either kind, it says outright that nothing firm can be concluded.
The 12 rows of `eval/datasets/judge_calibration.jsonl` were written by the assistant (`human_reviewed: false`); `build --calibration` queues them so a person can score them, which measures how good those labels were. `eval/datasets/human/` is git-ignored except its README.

**Routing quality** (`eval/routing_quality.py`): does routing to a cheaper model cost answer quality?
```powershell
python -m eval.routing_quality --raw eval/reports/real_trial/raw                                  # uses the graders already on disk
python -m eval.routing_quality --raw eval/reports/real_trial/raw --judge-model gemini-3.5-flash-lite     # also judges what is still ungraded
```
For each question it pairs the baseline answer (always the strong model) with the routed one and grades both as adequate or not, using the best grader available for that answer: a human label, else an exact match against a numeric reference (GSM8K style), else the judge. The report says how many
answers each grader decided. Only questions where routing really chose a different model are compared (for the others the two answers differ by sampling noise alone). It prints the adequacy of each arm with Wilson intervals, the paired change with a Newcombe interval (unlike a bootstrap it does not shrink to a point when the two arms never disagree: 19 agreeing pairs still allow about +-17 points) and a sign test, the regressions
by item id, the cost on those items, and, per routed model and class, the measured adequacy next to the Phase 9 prior ("prior looks too optimistic", "too pessimistic", "consistent" or "too few graded answers"). Multi-turn and system-prompt items cannot be graded out of context and are reported as
ungraded, never assumed adequate. It changes no prior: it only reports.

**Regression checks** (`eval/regress.py`, and golden tests):
```powershell
python -m eval.regress run        # replay the mock benchmark with the committed settings (Redis + the embedding model needed), then compare
python -m eval.regress check      # compare eval/reports/regress_run/summary.json with the committed baseline
python -m eval.regress update     # record a reviewed run as the new baseline
```
The mock benchmark is deterministic (fixed workload, seed and threshold), so unchanged behaviour reproduces the committed numbers (`eval/reports/threshold_0.96/summary.json`) and any difference is a behaviour change. `check` exits 1 if a run had failed requests or a wrong *exact* cache hit, or if one of 13 metrics
got worse than the baseline by more than its tolerance (2 points for cost saved and hit rates, 3 for hard-question recall and ML accuracy, **none** for false semantic hits and for must-miss questions served from the cache); it says `improved` when one got better, and exits 2 ("not comparable") for a run with another
workload, seed, threshold or provider instead of calling it a pass. **Replayed on the final Phase 11 code it reproduces the committed baseline exactly (all 13 metrics +0.0%, no field differs except dates, commit and latency)**, so Phases 8-11 did not change mock cache or routing behaviour.
The mock provider has no answer quality, so this catches cache, routing and reliability regressions only. The golden tests (`tests/unit/test_regress.py`) pin the judge prompt, the rules classifier's accuracy floors on the 211 labelled queries, and the lexical cache guards on the adversarial pairs (every pair that
differs in a number or in negation stays blocked; no real paraphrase is blocked).

**What this does not do (read before relying on it):**
- **No human labels exist yet**, so the judge is unvalidated and its agreement with people is unknown. A usable validation needs 30+ reviewed items with at least 10 of each kind, ideally rated by two people.
- **Judge bias and quota.** A judge may favour its own model family: prefer a judge from a different provider than the routed models (the example judges Groq-routed answers with a Gemini model, which is the right direction for that pair), and note that a judge on the *same* provider spends the quota that serves your users.
- **Judged text leaves your process** (see Privacy above), and the sensitive-text filter is a heuristic that will miss things.
- **The token budget is per process and forgotten on restart** (with several workers each one gets an equal share of the cap), and queued samples are lost when the gateway stops.
- **Only some traffic is judged** (single plain user messages, complete answers, non-sensitive text), so the numbers may not describe system-prompted, multi-turn, tool-calling or sensitive traffic. Explicit-model requests are measured but do not feed the router.
- **Quality numbers are gateway-wide**, not per team, and a 5% sample of a small deployment rests on few answers: read the counts and intervals, not the point values.
- The cache audit judges the new question against the cached answer; a wrong hit that the judge also finds acceptable is invisible to it.
- The regression check covers mock behaviour; it cannot see a drop in real answer quality.

**Verified** (Docker stack and real providers, 2026-12-03; free tiers only, the judge spent about 4,100 tokens in the live check and about 80,000 in the offline runs below):
- *Live sampling*, Gemini judge, 100% sampling, Groq-routed answers: 10 routed answers were judged (8 easy on `gpt-oss-20b`, 2 hard on `gpt-oss-120b`; all adequate) and the routing engine's easy estimate for `gpt-oss-20b` moved from the prior 0.92 to 0.956,
  exactly what the blend formula gives. A system prompt, a multi-turn chat and a question containing an email address were skipped without a judge call, and an answer cut off by `max_tokens` was not judged.
- *Cache audit*, with `SEMANTIC_THRESHOLD` lowered to 0.85 for the check: a true paraphrase (similarity 0.957) was judged adequate, and a real false hit ("How many days are in a non-leap year?" answered with the cached leap-year answer, similarity 0.940)
  was judged **inadequate**, so the audit does catch wrong hits. Two audited hits are an existence proof, not a precision estimate.
- The app logs held no prompt, answer or key text; all 11 new dashboard panels evaluated in the real Prometheus with live data; the stack, the test team's data and the router's saved statistics were restored afterwards.
- *Calibration* of the Gemini judge on the 12 assistant-written rows: all 12 scored; correctness mean absolute error 0.0 (it caught the wrong answers), relevance 0.33, completeness 0.5, instruction following 0.75. This only shows the judge is not blind: those labels are not human and the rows are easy.
- *Routing quality* on a local real trial (40 questions, `gpt-oss-120b` baseline vs the `router_only` run, which sent 21 questions to another model, mostly `gemini-3.5-flash-lite`; the raw data is git-ignored): 19 pairs could be graded (exact match for numeric references, otherwise the judge).
  Judged by Gemini both arms were 19/19 adequate; judged by `gpt-oss-120b`, a judge from the other family, the baseline stayed 19/19 and the routed arm fell to 18/19 (one Gemini answer marked inadequate). Either way the interval on the change is about -25 to +17 points, so a real loss cannot be excluded,
  and the two judges disagreeing on one answer is the self-preference risk in miniature. **Cost went the wrong way: those 21 questions cost 0.022 USD on the baseline and 0.038 USD routed (72% more)**, because the "cheap" Gemini model's listed output price is above `gpt-oss-120b`'s. Nothing was saved there whatever happened to quality.
- Running this on real data exposed two reporting flaws, both fixed and tested: a bootstrap interval that printed "+0% to +0%" for agreeing pairs (now Newcombe's interval) and a negative saving printed as "saved".

**Not verified:** Grafana's panels were not looked at (the Grafana admin login in this environment does not work), only evaluated as queries; the stream sampler was tested with fakes, not a real provider; no human has used the review page on real labels; several gateway instances, high sampling rates and a full day of budget use were not tried.

## Load test

`scripts/load_test.py` is a closed-loop load generator: N clients, each sends its next request when the last one is answered. The workload mixes unique questions (misses), exact repeats and paraphrases (`--repeat`, `--paraphrase`, `--hard`); anything but a 200 with a chat completion is counted as a failure and listed by status. Run it against a **throwaway** gateway, never your everyday stack: it fills the cache and the metrics, and with real keys loaded it makes real provider calls (my first attempt did exactly that: the keys in `.env` were picked up, 1,143 of 2,000 requests came back 429 from the free-tier limits, and those numbers were thrown away). Blank the keys, give the instance its own cache prefix and keep it on Redis database 0 (RediSearch indexes cannot live in another database, so a test instance there fails every semantic lookup):

```powershell
$env:GROQ_API_KEY=""; $env:GEMINI_API_KEY=""; $env:OPENAI_API_KEY=""; $env:CACHE_PREFIX="loadtest"; $env:LIMITS_ENABLED="false"; $env:MOCK_LATENCY_MS="50"; $env:MOCK_LATENCY_JITTER_MS="10"
python -m uvicorn app.main:create_app --factory --port 8099
python scripts/load_test.py --url http://127.0.0.1:8099 --concurrency 16 --requests 2000
python scripts/load_test.py --url http://127.0.0.1:8099 --concurrency 128 --requests 3000 --processes 4
```

Check that `x-model-used` starts with `mock-` before trusting a run. Afterwards drop the `loadtest:idx` index and the `loadtest:*` keys; do not `FLUSHDB`. `--processes N` shares the clients and the requests between N generator processes that start together; the report merges their raw numbers. Look at the generator's own CPU before you trust a number: with 64 clients one process needed 0.9 of a core for about 100 requests per second, so the first table that stood here (one process) was partly measuring the generator.

### What limited the throughput

The first version of this section reported 14.5, 64.8 and 82.1 requests per second for 1, 16 and 64 clients, said that the gateway and not the provider was the limit, and guessed that embedding the question on the CPU was the cause. That was only partly right: the model is not slow, the way the encoder calls were scheduled was. What I measured, with the generator spread over several processes, a timer around each step of a request and the CPU used per thread (the measuring wrapper is not part of the repository):

- **Before** (the code of commit `ce42756`): each question was encoded in a thread of the default `asyncio.to_thread` pool, up to 12 at once, each running torch with its default thread count (4 on this machine). In a stand-alone test with no server and no Redis (threads that each call the encoder in a loop; the script is not in the repository), one caller encoded 41 to 77 questions per second, and 4, 12 and 32 callers together reached only 80 to 96 per second: more callers added waiting and no throughput (a call took 41 to 44 ms with 4 callers, 119 to 131 ms with 12, 351 to 378 ms with 32). In one diagnostic run of the old code with per-step timers (one torch thread, 16 clients, 31 requests per second on a busier machine, so not comparable with the tables) the encode step took 356 ms on average where it takes 23 ms alone, and each Redis call made from the event loop 26 to 30 ms. At 16 clients the server used 4.1 cores (3.6 of them in worker threads, 0.5 in the event-loop thread) and the machine was 93% busy. With **one** client the server already used 2.6 to 2.8 cores for 16 to 18 requests per second; with four torch threads and the OpenMP runtime's spin-wait switched off (`KMP_BLOCKTIME=0`) the same one-client run used 0.55 cores. I did not separate CPU oversubscription from contention for the interpreter lock; both disappear with one encoder thread.
- **After.** One encoder thread takes whatever questions are queued at that moment, never waiting to fill a batch, and encodes them in one call (`EMBEDDING_MAX_BATCH`, default 32), with torch limited to one thread (`EMBEDDING_THREADS`, default 1). In the stand-alone test one thread encoding a batch of 8, 16, 32 and 64 questions reached 124, 140, 150 and 144 questions per second (a batch of 32 takes 213 ms). A batched vector matches the one-at-a-time vector to a cosine of at least 0.9999998. Limiting torch to one thread alone (the old pool with `OMP_NUM_THREADS=1`) gave 88 requests per second at 16 clients in one run, using 1.4 cores; the batching thread gave 120 to 135.
- **The garbage collector.** The first full collection after startup walked everything torch and the models had left on the heap and stopped the event loop: 450 ms in one 16-client run of the new code (the event loop's worst lag was 451 ms), 821 and 998 ms in the two 16-client runs of the old code. With `GC_FREEZE` (default on, below) the same 16-client run had no full collection and a worst lag of 69 ms (one run each).

| Setting | Default | Meaning |
|---|---|---|
| `EMBEDDING_THREADS` | `1` | torch's thread count for the whole process (the cache-hit verifier's model too); `0` leaves torch's own default |
| `EMBEDDING_MAX_BATCH` | `32` | most questions encoded in one call; not tuned |
| `GC_FREEZE` | `true` | collect once after the models are loaded at startup, then freeze what survives; undone at shutdown |
| `REDIS_MAX_CONNECTIONS` | `1000` | most connections per Redis client (cache, usage limits, keys, audit stream, routing statistics); a caller beyond it waits up to 2 s for a free one |
| `WEB_CONCURRENCY` | `1` | worker processes of `python -m app.serve`, the Docker image's command; each loads its own copy of the embedding model (about 0.6 GB resident). What several workers share and what they do not: *Several workers* below |

### Before and after

Same machine, same mock provider (50 ms, 10 ms jitter), limits off, `LOG_LEVEL=WARNING`, a cache with no `loadtest:*` keys at the start of each run, and the same seeds, so the workload is the same in every run. The runs alternated: before, after, before, after. 1 and 16 clients: one generator process, 1,000 requests; 64 and 128 clients: 3 and 4 generator processes, 3,000 requests. Each cell is requests per second, then the median and 95th percentile latency of all requests:

| clients (generator processes) | requests | before, run 1 | after, run 1 | before, run 2 | after, run 2 |
|---|---|---|---|---|---|
| 1 (1) | 1,000 | 18.0 rps, 63 / 96 ms | 17.3 rps, 75 / 94 ms | 15.8 rps, 76 / 113 ms | 17.8 rps, 69 / 88 ms |
| 16 (1) | 1,000 | 77.0 rps, 73 / 472 ms | 134.8 rps, 31 / 323 ms | 74.5 rps, 78 / 463 ms | 131.7 rps, 35 / 369 ms |
| 64 (3) | 3,000 | 52.5 rps, 1,077 / 2,161 ms | 115.0 rps, 477 / 1,135 ms | 55.5 rps, 978 / 2,425 ms | 128.6 rps, 467 / 1,017 ms |
| 128 (4) | 3,000 | 71.8 rps, 930 / 4,701 ms | 168.0 rps, 308 / 2,239 ms | 79.5 rps, 1,128 / 2,677 ms | 193.5 rps, 270 / 1,773 ms |

The cache is not emptied between the levels of one run, so the hit share grows (30%, 62%, 45% and 66% of the requests) and the rows cannot be compared with each other, only the before and after columns of one row. The hit counts are identical in every run of a row (299, 619, 1,359 and 1,980), so the cache behaved the same before and after, and there were no failures. What it shows:

- **One client: no change.** 16 to 18 requests per second both before and after, with a median of 63 to 76 ms before and 69 to 75 ms after: a single client never has a queue, and one thread encodes a single question no faster than four. What changed is the CPU: 2.6 to 2.8 cores before, 0.3 after.
- **16 clients:** 74.5 and 77.0 requests per second before, 131.7 and 134.8 after (+75% to +77%); median 73 to 78 ms before, 31 to 35 ms after. The 95th percentile (463 to 472 ms before, 323 to 369 ms after) is still above 300 ms: that tail is a miss waiting in the queue of the single encoder thread (*What limits it now*, below).
- **64 and 128 clients:** 52.5 and 55.5 requests per second before, 115.0 and 128.6 after at 64 clients; 71.8 and 79.5 before, 168.0 and 193.5 after at 128 (a factor of 2.2 to 2.4 in each pair of runs). The median fell by more than half (1.0 to 1.1 s to 0.47 s at 64 clients, 0.9 to 1.1 s to 0.27 to 0.31 s at 128), the 95th percentile from 2.2 to 4.7 s to 1.0 to 2.2 s.
- **Resources, at 16 clients and above:** server CPU 3.4 to 4.2 cores before, 1.0 to 1.3 after; the machine 93% to 99% busy before, 53% to 75% after; the worst event-loop lag 0.4 to 1.0 s before, 23 to 101 ms after; the slowest full garbage collection 0.36 to 1.0 s before, at most 41 ms after.

### Torch threads, after the change

One run each, one generator process (the 64-client rows of these runs were limited by the generator and are left out):

| `EMBEDDING_THREADS` | 1 client: requests/s, server cores | 16 clients: requests/s, server cores |
|---|---|---|
| 1 | 17.9, 0.30 | 126.3, 0.99 |
| 2 | 19.8, 1.19 | 139.1, 1.75 |
| 4 | 15.9, 2.53 | 118.4, 2.95 |

Four threads were not faster than one at either level and used 3 to 8 times the CPU. Two were 10% faster at 16 clients for 75% more CPU, which is inside the spread between runs of the same one-thread setting (120 to 135 over four runs), so the default is 1. The thread count is process-wide: the cache-hit verifier's model runs with it too, and a check took 42.6 ms on average (95th percentile 49.4 ms) against 31.5 ms (35.8 ms) with torch's default 4 threads, over the same 109 sequential checks.

### The same test in the Docker image (Linux)

The project's own image (`llm_gateway-app`: Linux, CPU torch, the model baked in) with the old and the new code mounted over it, started as throwaway containers on the compose network (provider keys blank, `CACHE_PREFIX=loadtest`, Redis database 0, routing statistics and audit persistence off), the generator on the Windows host reaching them through Docker Desktop's port forwarding. The container sees 8 CPUs and torch's default is 4 threads. Same workload and seeds; run order: new, old, new with torch's default threads (`EMBEDDING_THREADS=0`), old, new. Each cell is requests per second, the container's CPU in cores (its cgroup counter), and for 16 and 64 clients the median latency:

| clients | before (old code) | after (new code, 1 thread, the default) | after, torch's default threads |
|---|---|---|---|
| 1 | 13.2 and 13.1 rps, 1.67 and 1.68 cores | 13.4 and 13.4 rps, 0.42 and 0.45 cores | 12.3 rps, 1.83 cores |
| 16 | 52.0 and 50.2 rps, 2.2 cores, median about 80 ms | 110.8 and 84.3 rps, 1.2 cores, median 52 and 72 ms | 59.5 rps, 3.61 cores, median 95 ms |
| 64 | not usable: lookups timed out, 660 and 635 hits of 3,000 instead of 1,359 | 120.4 and 81.9 rps, 1.5 to 1.6 cores, median 500 and 595 ms | 77.1 rps, 4.34 cores, median 626 ms |
| 128 | not usable: lookups timed out (776 and 403 hits instead of 1,980) | 161.7 rps, 1.65 cores in one run; the other lost the cache to `MaxConnectionsError` (931 hits) | lost the cache the same way (735 hits) |

- The CPU burn of one client is there on Linux too (1.7 cores before, 0.4 after, the same 13 requests per second), smaller than the 2.6 to 2.8 cores seen on Windows. At 16 clients the new code with one thread was 1.7 to 2.1 times faster than the old code (pairs: 110.8 against 52.0, 84.3 against 50.2). With torch's default threads it was barely faster than the old code (59.5) and used 3 times the CPU of the one-thread default, so the default of 1 thread holds in the image.
- The numbers are noisier than the Windows ones (the same code gave 110.8 and 84.3 at 16 clients, and the machine was 28% to 92% busy), and they include Docker Desktop's port forwarding, so only compare columns of one row.
- **A finding that is not about speed:** when the cache did not answer, the gateway kept serving (it fails open) but every request became a miss, which is why the hit counts above are wrong in those runs. The old code's lookups timed out at 64 and 128 clients (`TimeoutError`, 2 s socket timeout; the event loop too busy to read the replies, which fits the loop lag measured above). With the new code `MaxConnectionsError` appeared in 3 of 5 runs in the image (once with `EMBEDDING_THREADS=0`): redis-py's asyncio pool allows at most 100 connections by default (version 8.2.0) and the gateway set no limit, so up to 128 clients can ask for more at once, and a single such error opens the cache's breaker so that the following requests all miss. **Fixed:** every Redis client is now built by `app/redis_client.py` with a blocking pool (`REDIS_MAX_CONNECTIONS`, default 1000): a caller beyond the limit waits up to 2 s for a free connection instead of failing at once. In three runs with the fix, at 128 clients, the hit count was the expected 1,980 every time and the gateway logged no cache error; two runs of the unfixed code from the commit before logged 0 and 19 (one `MaxConnectionsError`, 18 `TimeoutError`). That is a small sample, taken while the machine was busy with other work (up to 93%), and the fix does not touch the timeouts, which come from a loop or a machine too busy to read the replies. `tests/integration/test_redis_pool.py` shows the mechanism directly: 20 callers through 5 connections fail with the plain pool and all succeed with the gateway's client. The Windows runs of the new code at 128 clients never lost the cache (hit counts identical in both runs).

### What limits it now

With the changes above, one thing limits the gateway as soon as a few clients ask at the same time: **the single encoder thread**. I ran the step timers again on the new code (one torch thread, the default), added the CPU time of the encoder thread, and repeated the four client levels three times, with the variants listed below in between (the wrapper is not in the repository; the first of the three runs had no CPU timer). "Busy" is the time spent inside encode calls divided by the length of the run:

| clients | requests/s, 3 runs | requests that miss | encoder thread busy | questions per encode call | one encode call | per question | event-loop thread |
|---|---|---|---|---|---|---|---|
| 1 | 15.4, 15.5, 15.9 | 70% | 28% | 1 | 25 to 26 ms | 25 to 26 ms | 0.11 to 0.12 cores |
| 16 | 131, 104, 131 | 38% | 94% to 95% | 6.0 to 6.5 | 114 to 155 ms | 19 to 24 ms | 0.54 to 0.55 cores |
| 64 | 120, 97, 106 | 55% | 97% to 98% | 23 to 24 | 347 to 436 ms | 15 to 18 ms | 0.57 to 0.59 cores |
| 128 | 159, 139, 127 | 34% | 96% | 27 to 28 | 490 to 614 ms | 18 to 22 ms | 0.73 cores |

- **From 16 clients up the encoder thread is busy 93% to 99% of the time (all 18 runs of this section), and the throughput is what it can encode divided by the share of requests that need it.** A hit never reaches the encoder, a miss does. In the second run at 128 clients one question took 20.5 ms, which is 49 per second while busy, 47 per second at 96% busy; with 34% of the requests missing that is 138 requests per second, and the run measured 138.7. More clients only lengthen the queue: the median latency was 36 to 41 ms at 16 clients and 0.5 to 0.63 s at 64, with no more requests per second.
- **That queue is the tail at 16 clients** that the table above left open (95th percentile above 300 ms): a miss spends 180 to 243 ms in the embedding step on average (95th percentile 254 to 354 ms), waiting for the batch in progress and then for its own, while the whole cache lookup of a hit takes about 7 ms at the median. The provider (47 ms) and Redis (1.7 ms per command at one client, 5 to 6 ms at 16) are not where a request waits.
- **Not the event loop, Redis or the provider.** The event-loop thread used 0.54 to 0.73 cores (4 to 6 ms of CPU per request) and its lag at the 95th percentile was 10 ms at 16 clients and 24 to 42 ms at 128. A Redis `GET` took 15 to 16 ms at 64 clients and 41 to 49 ms at 128, but that is timed from the event loop and includes the wait until the loop gets round to the reply: it follows the loop's lag, not Redis's own speed.
- **Why the encoder is slower inside the server than alone:** 15 to 24 ms per question against 9 to 11 ms in a stand-alone run of the same questions (batches of 24, one torch thread, nothing else running; 8.8, 9.7 and 11.0 ms in three runs, because the machine's speed drifts: 91 to 114 questions per second, below the 124 to 150 measured earlier with questions of equal length). Two causes were measured, and neither is a defect of the code. *The machine:* it has 4 cores with hyperthreading, and with 4 or 6 other busy processes, which share nothing with the encoder (not even the interpreter lock), the stand-alone encoder needed 1.4 to 1.5 times as long per question (16.9 and 15.0 ms against 11.0 ms); in the server the encoder thread's own CPU time was 12.6 to 17.3 ms per question, with the machine 40% to 63% busy (3 to 5 of its 8 logical CPUs: the server's two busy threads, the load generator at 0.4 to 0.9 cores and other programs). *Waiting:* from 16 clients up the encoder thread was on a CPU for only 67% to 84% of the time it was inside an encode call (97% to 102% at one client); the rest it waited, for the interpreter lock or for a CPU, which these runs cannot tell apart. A synthetic stand-alone test shows how much the lock alone can cost: with a second Python thread that works in 8 ms bursts and sleeps 4 ms, the same encode took 1.8 times as long (on a CPU 65% of the time) at Python's default switch interval of 5 ms, and 1.3 times as long at 0.5 ms.
- **What did not help** (one run per variant and level; runs of the same code differ by up to 20%, so only bigger differences count):
  - *Two torch threads:* 124, 148 and 152 requests per second at 16, 64 and 128 clients (baseline 104 to 131, 97 to 120, 127 to 159) for 1.9 to 2.1 cores instead of 1.1 to 1.4. At 128 clients the event loop was later than in any baseline run (lag averaging 33 ms against 4 to 9 ms, a Redis `GET` 97 ms against 41 to 49 ms). The default stays at 1.
  - *A switch interval of 0.5 ms* (`sys.setswitchinterval`, set in my measuring wrapper, not a setting of the gateway): the encoder was on a CPU for 85% to 94% of its calls instead of 67% to 84%, but the event loop paid for it. At 128 clients its lag averaged 43 ms, a Redis `GET` took 148 ms, and the gateway did 114.5 requests per second against 127 to 159 in the baseline runs. Two threads need the same lock; moving the wait from one to the other gains nothing.
  - *Encoding a batch as sub-batches of 8* (sentence-transformers then sorts the questions by length, so each pass pads less): 1.2 times faster stand-alone with 24 questions (195 ms instead of 233 ms; sub-batches of 4 were not faster, and a batch of 8 changes nothing), but 134, 100 and 125 requests per second in the server, inside the spread.
- **A single process that only serves cache hits** (every request the same question, so no encoder): 172, 246 and 227 requests per second at 16, 64 and 128 clients, with the event-loop thread at 0.7 to 0.8 cores, the load generator at 0.7 to 1.5 cores (one process at 16 clients) and the machine 51% to 63% busy. The loop was not full; the generator and the machine were close to their own limits, so read this as a floor for the hit path, not a ceiling.

### Several workers (Docker image)

One process has one encoder thread and one interpreter lock, so the way to more throughput on one machine is more processes. The image now starts through a small launcher, `python -m app.serve` (`app/serve.py`), and the number of workers is `WEB_CONCURRENCY`: `1` by default, passed on by `docker-compose.yml` (`WEB_CONCURRENCY=2 docker compose up -d app`); a value that is not a whole number of at least 1 stops the start with a message. Every worker loads its own copy of the embedding model, about 0.6 GB resident each after a load test (the Docker VM here has 3.8 GB). Development with `--reload` is unchanged (`uvicorn app.main:create_app --factory --reload`): one process needs none of what follows.

**First measurement, with plain `uvicorn --workers 2`.** Each worker had one torch thread; everything else as in the Linux section; same seeds; the hit counts were the expected ones and the gateway logged no cache error in any run. Requests per second, two runs of each, in the order 1 worker, 2 workers, 1 worker, 2 workers, then 2 workers with the stall described below fixed by hand:

| clients | 1 worker | 2 workers | 2 workers, `TCP_NODELAY` set |
|---|---|---|---|
| 1 | 16.1, 16.2 | 9.1, 9.3 | 16.3, 16.5 |
| 16 | 129.5, 123.2 | 130.0, 148.3 | 183.2, 183.1 |
| 64 | 97.7, 130.1 | 180.6, 175.3 | 174.7, 184.5 |
| 128 | 146.4, 181.3 | 236.4, 204.6 | 214.4, 161.8 |
| container CPU at 128 clients | 1.6 cores | 2.9 to 3.0 | 3.0 |
| machine busy at 128 clients | 50% to 67% | 72% to 80% | 78% to 87% |

- **A second worker helps while the machine has room.** Means of the two runs: 126 requests per second with one worker at 16 clients, 183 with two workers and `TCP_NODELAY` (1.45 times); 114 against 178 to 180 at 64 clients (1.6 times); 164 against about 220 (2 workers) and 188 (with `TCP_NODELAY`) at 128 clients, where the machine was 72% to 87% busy and two runs of one setting differ by 15% to 25%: the 4-core machine, not the gateway, was running out. A third worker was not tried (the stack's one-worker app container uses about 0.7 GB of the Docker VM's 3.8 GB, and there was no CPU left).
- Connections are handed out by whichever worker accepts first. With 16 connections from one generator process the first two-worker run split the CPU 1.11 and 0.30 cores between the workers, the other three runs 0.92 to 1.00 each.
- **A 46 ms stall on every request of a kept-alive connection (the one-client column).** With several workers uvicorn creates the listening socket itself. asyncio turns on `TCP_NODELAY` for an accepted connection only if the socket's protocol is TCP, and the socket uvicorn makes (`socket.socket(family=...)`) has protocol 0, so in the image (uvicorn 0.35.0, Python 3.12) the connections of two or more workers keep Nagle's algorithm on (checked: `TCP_NODELAY` is 0 on them and 1 with a single process). The response leaves in two writes (headers, then body) and the second waits for the client's delayed acknowledgement. One request at a time over one connection (30 requests per series): an exact hit took 50.0 ms against 4.1 ms with one worker, a miss 130.0 against 83.7 ms; with a new connection for each request there was no difference (20.1 against 23.8 ms and 96.9 against 97.6 ms). Setting `TCP_NODELAY` on the listening socket, with a throwaway launcher that wrapped uvicorn's `Config.bind_socket`, brought the series to 7.0 and 80.7 ms. The effect on throughput is largest at 16 clients (130 to 148 without it, 183 with it). Streamed answers are many small writes and are probably hit harder; I did not measure that.
- **Not safe with several workers as the code then stood.** Each worker had its own breaker state, lockout counters and routing statistics (the snapshot in Redis is last writer wins, as described above), served its own `/metrics` (a scrape saw one worker, whichever took the connection), and appended to the audit file with its own sequence number and previous hash: with two processes writing the same file `audit-verify` reported "chain broken" at line 41 of 99 records (one process: intact). The next part is what was done about each of these.

**What holds with several workers now** (`WEB_CONCURRENCY` above 1; each rule has a test, and breaking each of them on purpose made one fail):

| | |
|---|---|
| Shared | the cache, the rate and budget limits and the API keys (all in Redis; no worker keeps a copy of the keys, so a revoked key stops working on every worker at once); `/metrics`; the audit file |
| Divided between the workers | the failed-login lockout threshold and the judge's daily token cap: each worker gets the limit divided by the number of workers (rounded down, at least 1), so the total stays near what is configured |
| Still per worker (the gateway says so at startup) | circuit-breaker state; the routing statistics and `GET /v1/routing/stats`; `/health/providers`; `/v1/quality/stats`; the folding of repeated failure events; the in-memory events behind `GET /v1/audit` (set `AUDIT_REDIS_STREAM=true`, the compose default, to read the shared stream instead) |

- **`TCP_NODELAY`:** the launcher gives uvicorn a protocol class (`NoDelayHTTPProtocol`, the one uvicorn would choose itself) that sets the option on every connection a worker accepts. It is set per connection because what an accepted connection inherits from its listening socket differs between systems, Python ignores the protocol of a socket made from a file descriptor on Windows, and asyncio's Windows event loop never sets the option on connections it accepts.
- **One `/metrics`:** the launcher makes an empty temporary directory, names it in `PROMETHEUS_MULTIPROC_DIR` before the first worker starts (prometheus_client reads it once, when it is imported) and deletes it when the workers stop; a directory named in the environment is used as given, after the leftover files of an earlier run are deleted, because the library adds up whatever it finds there. Counters and histograms are added up. Every gauge says how its workers combine: the largest value over the live workers, except `gateway_quality_queue_depth`, which is summed. On Linux the gauge files of a dead worker are dropped at the next scrape and its counters stay. `process_*` and `python_*` metrics are not exported in this mode; neither the Grafana dashboard nor the alert rules use them. Started any other way (`uvicorn --workers 2`), the gateway runs but logs `metrics_per_worker`.
- **One audit chain:** each append takes a lock (`audit.jsonl.lock` next to the log: `flock` on Linux, `msvcrt.locking` on Windows), continues from the last record the file holds, rotates the file if it is full, and writes. A worker that cannot get the lock within 2 s skips the file for that event: the request does not fail, the event still goes to the log, the in-memory list and the Redis stream (if on), and `gateway_audit_write_failures_total{sink="file"}` counts the miss. The lock holds between processes on one host and one filesystem; I did not test a file on a network share. A worker still notices when the end of the log was cut off after its own last record (the property the single-process chain had), but not after another worker's. The file is read back only when it is not as this process left it (its size, modification time or identity changed, so another worker wrote, or it was cut or swapped): my first version read the end of the file before every append, and on the Windows machine that made an append cost 19.4 ms instead of 1.3 ms, because opening a file for reading right after it was written took 25 to 40 ms there (probably the antivirus scanning it; not confirmed; an open for appending took 1.6 ms). With the check, one append costs 0.2 ms more than before on that machine (the lock file; 1.9 ms against 1.7 ms, alternating runs) and nothing measurable more in the image (about 0.25 to 0.4 ms per event either way, within the noise).
- **A crash loop ends.** uvicorn's supervisor starts a new worker whenever one dies, however often; a worker that cannot start (`AUTH_MODE=required` without an admin key, say) would be restarted for ever while the container looks alive. The launcher stops after 5 replacements within 60 s and exits with status 3, the code uvicorn uses for a failed start, so that Docker's restart policy takes over.
- **A slow start is not a hang.** uvicorn's supervisor asks every worker each half second to answer a ping within 5 s and kills and replaces one that does not, one that is still loading its model included. The thread that answers needs the interpreter lock, which a model load on a machine that is short of memory can hold for longer, and every replacement loads the model again. A worker younger than 3 minutes (about five times what loading the model takes here) is therefore only checked for being there at all: one that crashes is still replaced at once and counted by the crash-loop limit; after 3 minutes uvicorn's own check applies. A worker that hangs while starting is noticed after those 3 minutes instead of after 5 s.
- **Windows is for development only with several workers.** uvicorn stops each worker with a console break event, which Windows delivers to every program attached to the console, so stopping workers can end the shell and other programs started from it (my own test runs died with status 0xC000013A until the launcher was started in a console of its own). The launcher logs a warning; the Docker image runs Linux.

**Measured again, with the launcher.** The same image with the working tree's code mounted over it and started the way the Dockerfile now starts it (`python -m app.serve`, `WEB_CONCURRENCY` 1 or 2), as throwaway containers on the compose network (provider keys blank, `CACHE_PREFIX=loadtest`, Redis database 0, routing statistics off), the same workload and seeds, the generator on the host. This machine was busier than in the first measurement: a Windows update was installing and the host has 7.7 GB of RAM, of which 0.6 to 0.8 GB were free. All numbers are therefore lower than in the first table, and two runs of one setting differ by 10% to 30%. Requests per second, in the order the runs were made (audit file off in the first three, on, the compose default, in the last four):

| run | workers | audit file | 1 client | 16 | 64 | 128 | container CPU at 128 clients | machine busy at 128 clients |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | off | 12.9 | 67.8 | 45.9 | 54.6 | 1.72 cores | 99% |
| 2 | 1 | off | 12.8 | 85.5 | 98.0 | 124.4 | 1.65 | 81% |
| 3 | 2 | off | 11.0 | 91.7 | 75.1 | 146.3 | 3.12 | 88% |
| 4 | 2 | on | 13.8 | 97.0 | 90.0 | 171.4 | 3.10 | 75% |
| 5 | 1 | on | 12.3 | 73.4 | 83.7 | 123.7 | 1.68 | 71% |
| 6 | 2 | on | 13.7 | 98.1 | 132.2 | 191.2 | 3.05 | 77% |
| 7 | 1 | on | 13.6 | 86.9 | 76.5 | 132.7 | 1.72 | 71% |

- **Two workers gave 1.2 to 1.4 times the requests per second at 16 to 128 clients, and nothing at one.** Means of the four runs with the audit file on: one worker 80, 80 and 128 at 16, 64 and 128 clients, two workers 98, 111 and 181 (1.2, 1.4 and 1.4 times); at one client 13.0 and 13.8, because one client waits for the 50 ms of the mock provider and for the encoder whatever the number of workers. At 128 clients the median latency fell from 0.47 to 0.55 s to 0.31 to 0.39 s and the 95th percentile from 2.2 to 2.4 s to 1.6 to 1.8 s. Two workers used 3.05 to 3.12 cores against 1.65 to 1.72 for one, 1.5 each at 128 clients (at 16 clients, with one generator process, 1.3 and 0.5). The host was 71% to 99% busy, so as in the first measurement the machine, not the gateway, set the limit.
- **The hit counts were the expected ones in every run in the table** (299, or 300 when the one-request-at-a-time series ran first, then 619, 1,359 and 1,980 at 1, 16, 64 and 128 clients), and the gateway logged no cache error. One more run (2 workers, audit file off, host 96% to 99% busy) is left out: the gateway logged one `cache_error` and, as designed, skipped the cache for 10 s (`BACKOFF_S`), which cost 231 hits at 64 clients and 126 at 128 (1,128 and 1,854): its 5.8, 42.0, 52.3 and 80.3 requests per second say nothing about the workers. I did not find out which Redis call failed.
- **The stall is gone.** One request at a time over one connection (30 per series), medians of the exact hits: 6.9 and 8.7 ms with the launcher and two workers, 6.8 and 10.1 ms with one worker, 50.2 ms with plain `uvicorn --workers 2` (first measurement: 4.1 against 50.0 ms); of the misses: 95.7 and 110.2 ms, 109.4 and 133.4 ms, and 160.5 ms. With a new connection for each request there was no difference (exact hits 13.9 and 14.9 ms, 10.9 and 11.1 ms, 14.0 ms).
- **`/metrics` adds the workers up.** After every group of two levels it counted exactly the requests that had been sent (2,000, then 6,000), though each scrape is answered by one worker.
- **One audit chain from two workers.** The two-worker runs with the audit file on wrote 8,124 and 8,001 records to one file, as many as `/metrics` counted audit events, and `python -m app.security audit-verify` printed `chain intact` and exited with status 0; the one-worker runs wrote 8,001 records, intact. The lock file next to the log stays empty. Without the lock the same load forked the chain (first measurement: "chain broken" at line 41 of 99 records).
- **Memory.** A worker is about 470 MiB resident right after it has started and 570 to 600 MiB after 8,000 requests: 1,218 to 1,230 MiB for the two-worker container (all its processes) against 594 to 612 MiB for one worker (`docker stats`, which counts differently: 827 to 843 MiB against 407 to 423 MiB). A third worker was not tried.
- **Stopping.** `docker stop` ended the two-worker container with status 0 after 3 to 6 s (four runs): the launcher stops the workers and waits for them. Python's `resource_tracker` then prints a warning about leaked semaphores; plain `uvicorn --workers 2` prints it too. One worker took longer after a burst of 128 clients: 11 to 24 s (one run was killed at the 20 s I allowed, status 137). Plain `uvicorn`, as the image ran before, took 14 s, the launcher 16 s, and 5 s without a burst: the server has logged `Finished server process` 0.2 s after the signal, the rest is the Python process exiting, and I did not look into it further. Compose gives a stopping container 10 s unless `stop_grace_period` says otherwise, so a one-worker gateway that has just served a burst may be killed instead of stopped; its shutdown work is done by then and its state is in Redis and the audit file.
- **A crash loop.** With an application that cannot start, in the image, plain `uvicorn --workers 2` was still replacing workers after 61 s (16 replacements, the container alive); the launcher gave up after 11 s with status 3 (24 s in an earlier run, when the machine was busier).
- **A slow start.** Before the third run in the table the host was paging heavily (0.7 GB of 7.7 GB free, 10,000 to 12,000 page-ins per second): the two workers took 231 s to start instead of 34 to 54 s and uvicorn replaced workers six times; the Docker VM's kernel log shows no out-of-memory kill. The cause, reproduced in the image: an application whose import holds the interpreter lock for 8 s (a C call that does not release it) got both workers killed and replaced five times before the launcher gave up after 44 s with status 3, while 3 s, or 8 s of `time.sleep` (which releases the lock), made no difference. With the grace period both workers start in the same experiment, also with a lock held for 40 s, and none is replaced.

### What this does not show

One Windows 11 laptop with a 4-core processor (8 logical CPUs through hyperthreading), shared with the Docker stack, the load generator and whatever else was running (other programs used about 2 to 3 of the 8 logical CPUs during these runs), so absolute numbers are not capacity figures. The provider was the mock, so nothing here includes real provider latency, streaming, authentication, rate limits or the verifier. Each run lasted well under two minutes, with one uvicorn worker unless a section says otherwise. The Linux image was measured once, in the section above (noisier, through Docker Desktop's port forwarding); a native Linux host and a different CPU count were not tried. What limits one process is the encoder thread (*What limits it now*); how much of its slowness is the shared interpreter lock and how much the machine was estimated with a synthetic test and one changed switch interval, not isolated. Several workers were measured only in the image on this one machine: in seven comparable runs (and the six of the first measurement), with two workers at most and the host 71% to 99% busy at 128 clients, and a third worker was not tried. One run at one client (not part of the tables) returned 422 hits where every other run returned 299, with the same cache prefix; I could not reproduce it and do not know why. The default batch size and the choice of one thread were not tuned beyond the runs above.

## Tests

Cache tests need Redis Stack: `docker compose up -d redis` (they skip automatically if it is unreachable).

```powershell
python -m pytest
```
No real API calls are made (httpx `MockTransport` + the mock provider).

The suite has 988 tests. Phase 10 added 167: unit tests for keys, secrets and redaction, the audit chain, the security config, client-address handling and the deployment files (`tests/unit/test_security_*.py`);
API tests for every endpoint and role with an in-memory key store (`test_auth_api.py`, `test_security_audit_api.py`, no Redis needed); `test_auth_redis.py` against real Redis (keys surviving a restart,
cache and limit isolation between teams, audit streams, the audit file's chain check through the CLI); and two more checks in `tests/e2e/`. Phase 11 added 158: the statistics helpers (`test_quality_stats.py`); the judge's prompt layout, strict parsing, injection fencing, verdict cache, budget and retries (`test_quality_judge.py`);
the live sampler: what is and is not sampled, the sensitive-text filter, queue and budget limits, failure isolation and the cache-audit bands (`test_quality_service.py`); the review queue, page and report (`test_human_review.py`);
the routing-quality analysis (`test_routing_quality.py`); the regression checker with its golden tests (`test_regress.py`); the API, including streams and a cache audit against real Redis (`tests/integration/test_quality_api.py`);
and the dashboard row (`test_monitoring_config.py`). Deliberately breaking each of the sampler's safety properties (the sensitive-text skip, the team filter, the 1/0 feed to the router, the audit band tally, failure isolation, no error text in logs,
queue-full counting, the truncation notice, the stream completeness conditions) made at least one test fail. A later hardening round added 14 tests (`test_ci_config.py`: the workflow and the workload hash; the hyphenated `non-` guard in `test_cache_policy.py` and `tests/integration/test_cache.py`); putting the platform line endings back into the workload writer and removing the `non-` rule each made a test fail. The load-ceiling work added 53: 24 for the batching embedder (`test_embedder.py`), 14 for the heap freeze (`test_gc_freeze.py`) and 15 more for the load generator (`test_load_test.py`, including a run with two real processes); breaking each rule of the embedder and of the freeze on purpose (27 and 15 ways) made a test fail every time. The Redis connection limit added 14 (`test_redis_client.py`, and `tests/integration/test_redis_pool.py` against the real Redis); breaking each part of it on purpose (14 ways) made a test fail every time. Making several workers safe added 60: the worker count, the shares of the limits and the image and compose files (`test_workers.py`, 15); the launcher, including two real workers behind it, workers that are slow to start, a crash loop and, on Linux, a kept-alive connection that Nagle's algorithm does not hold back (`test_serve.py`, 20); the file lock (`test_filelock.py`, 6); the audit chain with several writers, one test with three real processes appending at the same moment while the file rotates (`test_audit_workers.py`, 11); and `/metrics` with workers that record, stay alive or die (`test_metrics_workers.py`, 8). Breaking each of these rules on purpose (70 ways; 4 of them can only be broken on Linux and were run in the image) made a test fail every time. Running the suite in the image found two flaws in the tests themselves (one depended on the log level, one on Linux removing a dead worker's gauges at a scrape), a benchmark found a cost I had added to every audit append (19.4 ms on Windows instead of 1.3), and the measurements found that uvicorn replaces workers that are slow to start; all four are fixed (*Several workers* under Load test). In the last full run on Windows, with the Docker stack up (285 s), 984 passed, 3 were skipped and 1 failed; in the project's image (Linux, no network, so without the tests that need Redis; 143 s) 884 passed and 97 were skipped. `tests/e2e/` checks a *running* stack and
skips when it is down; with `AUTH_MODE=required` pass `GATEWAY_API_KEY` (a member key) and, if set, `METRICS_TOKEN`. The skipped e2e test only runs against such a stack; the two other skipped tests only run on Linux (the launcher's kept-alive timing, and checking whether a process exists with signal 0). The failure is
`test_grafana_datasource_and_dashboard_are_provisioned`, which logs in to Grafana as `admin` with `$GRAFANA_ADMIN_PASSWORD` (default `admin`) and fails when the Grafana volume holds a different admin password, as it does
on the author's machine: it says nothing about the gateway.

### Continuous integration

`.github/workflows/ci.yml` runs on every push to `main`, every pull request and by hand. GitHub Actions is free for public repositories. The workflow can only read the repository (`permissions: contents: read`) and uses no secret and no real provider.

- **tests**: `python -m pytest --ignore=tests/e2e` on Python 3.12, with the same Redis Stack image as `docker-compose.yml` as a service. torch and sentence-transformers are not installed (the tests use a fake embedder), which keeps the job small. `tests/e2e` needs the Docker stack and is left out.
- **regression**: installs CPU-only torch like the Dockerfile, rebuilds the workload from the dataset revisions pinned in `eval/datasets/manifest.json` (`python -m eval.build_dataset --pinned`), fails if that changes the manifest, replays the mock benchmark with the real MiniLM model and Redis (`python -m eval.regress run`) and compares it with the committed baseline. Exit 1 means a cache or routing number got worse, exit 2 that the run is not comparable. The replayed report is kept as a build artifact.

The workload hash recorded in the manifest and the baseline is taken over LF line endings. The file used to be written with the platform's line endings, so a Windows build and a Linux build of the same workload had different hashes and the regression job could never have matched the baseline on a Linux runner. This was found by running the job's steps in a container before the first push; `tests/unit/test_ci_config.py` now pins it.

**Verified:** the workflow file is checked by `tests/unit/test_ci_config.py` (both jobs, triggers, read-only permissions, no secret, only versioned `actions/*` steps, the same Redis image and Python version as the project, CPU torch installed before the other requirements). The commands of the *tests* job ran in a clean `python:3.12-slim` container next to the project's Redis Stack (739 passed and 2 skipped, namely the test that needs the real MiniLM model and the check of a locally built workload; torch absent). The steps of the *regression* job ran in a Linux container from the project's image on a copy of the tracked files plus the new ones, without `.env` or local configuration, offline and with the datasets and the model taken from local caches (so the download step was not exercised): the workload was rebuilt from the pinned revisions with the same hash, and the replay matched the committed baseline on all 13 metrics (+0.0%).
**On GitHub:** by 2026-12-09 the workflow had run five times, each on a push to `main` (from `0110f57` to `a8d33a6`), and every run passed (both jobs, about four minutes each), so the things the container runs could not show (the hosted runner, the download of the model and datasets, the action versions, the Redis service container) worked. **Not verified:** the regression job assumes the replay is bit-for-bit stable across CPUs; a hit decided at exactly the threshold could flip on different hardware, and the replayed report (the build artifact) is then the place to look.

## Current limitations

Message content must be text (no images/audio); one choice per request; cached answers are never streamed. Security is **off by default** and, once on, has the limits listed under *What this does not do* in the Security section (no TLS, static bearer keys, in-memory lockout, unauthenticated Redis). The limits and breaker state are per-Redis / per-process respectively (breaker state is in-memory, so each gateway process has its own). Several uvicorn workers in one container (`WEB_CONCURRENCY`) are supported on Linux, which is what the image runs, but some state stays per worker: circuit-breaker state, the routing statistics, `/health/providers`, `/v1/quality/stats` and, without `AUDIT_REDIS_STREAM`, the events behind `GET /v1/audit`; the lockout and the judge's token cap are divided between the workers (*Several workers* under Load test). On Windows several workers are for development only.
Answer quality is measured only if you switch the judge on, and a judge's scores are a language model's opinion, not ground truth (there are no human labels yet; see the limits in the Phase 11 section).
