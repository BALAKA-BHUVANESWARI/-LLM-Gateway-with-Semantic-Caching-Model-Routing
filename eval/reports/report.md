# Evaluation report

Generated 2026-12-01 at commit `9731abf`. Provider mode: **mock**. Workload: 367 requests, seed 7, sha256 `6e8b57fb4e4b`. Semantic threshold **0.92**. Pricing snapshot 2026-12-01 (unverified list prices).

> **Simulated run.** The mock provider generated every answer. Costs are *simulated* (token counts estimated at ~4 chars/token, priced with the pricing.yaml mock rows) and provider latency is a *configured assumption* (mock-cheap=50 ms, mock-strong=150 ms), not a measurement. What IS measured for real: cache hit / false-hit behaviour (real MiniLM embeddings, real Redis vector search, real guards), routing decisions, and gateway/cache overhead. Quality and real-provider cost/latency are unavailable in this run.

## Main results (cold cache, first pass)

| Metric | Baseline | Cache only | Router only | Cache + router |
|---|---|---|---|---|
| Total estimated cost (simulated USD) | 0.105580 | 0.084987 | 0.050997 | 0.042196 |
| &nbsp;&nbsp;input / output cost | 0.021250 / 0.084330 | 0.017018 / 0.067970 | 0.012097 / 0.038900 | 0.009824 / 0.032372 |
| Cost saved vs baseline | - | 19.5% | 51.7% | 60.0% |
| Cache hit rate | n/a | 20.7% (56 exact + 20 semantic / 367) | n/a | 20.7% (56 exact + 20 semantic / 367) |
| False-hit rate (false semantic hits / semantic hits) | n/a | 20.0% (4/20) | n/a | 20.0% (4/20) |
| Average latency (ms) | 164.03 | 145.61 | 82.00 | 80.04 |
| P50 latency (ms) | 165.91 | 181.83 | 65.58 | 79.72 |
| P95 latency (ms) | 167.82 | 192.14 | 166.53 | 184.63 |
| Average quality score (LLM judge, 1-5) | n/a (no real provider / judge) | n/a (no real provider / judge) | n/a (no real provider / judge) | n/a (no real provider / judge) |
| GSM8K exact-match accuracy | n/a (needs real provider) | n/a (needs real provider) | n/a (needs real provider) | n/a (needs real provider) |
| Errors / 429 retries | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

## Warm cache (second identical pass)

| Metric | Cache only | Cache + router |
|---|---|---|
| Total estimated cost (simulated USD) | 0.006123 | 0.004546 |
| Cache hit rate | 96.5% | 96.5% |
| Average latency (ms) | 8.36 | 6.39 |
| P50 latency (ms) | 1.90 | 1.86 |
| P95 latency (ms) | 16.69 | 16.23 |

Cold = cache empty at start (hits come only from repeats/paraphrases inside the stream); warm = same requests again.

## Latency by cache outcome (cold pass, mean ms, n in brackets)

| Mode | LLM call (MISS) | Exact hit | Semantic hit |
|---|---|---|---|
| Baseline | 164.03 (367) | n/a | n/a |
| Cache only | 181.94 (291) | 2.45 (56) | 17.89 (20) |
| Router only | 82.00 (367) | n/a | n/a |
| Cache + router | 99.52 (291) | 2.08 (56) | 14.90 (20) |

Semantic-hit latency includes embedding the question with MiniLM on CPU (the 'embedding cost': $0 in money, shown here in time).

## Cache correctness by request kind (cache-only mode, cold pass)

| Kind | Requests | Exact hits | Semantic hits | False hits | Must-miss requests | ...of which wrongly served from cache |
|---|---|---|---|---|---|---|
| adversarial | 59 | 0 | 9 | 4 | 20 | 4 |
| coding | 30 | 0 | 0 | 0 | 0 | 0 |
| complex | 30 | 0 | 0 | 0 | 0 | 0 |
| context | 18 | 6 | 0 | 0 | 6 | 0 |
| near_miss | 30 | 0 | 0 | 0 | 30 | 0 |
| repeat | 50 | 50 | 0 | 0 | 0 | 0 |
| similar | 40 | 0 | 11 | 0 | 0 | 0 |
| simple | 90 | 0 | 0 | 0 | 0 | 0 |
| system | 20 | 0 | 0 | 0 | 10 | 0 |

*Must-miss* = ground truth says the cached answer would be for a different question or context. Kinds: similar = QQP duplicates (hit allowed), near_miss = QQP non-duplicates, adversarial = handwritten traps, context = same last message with different history, system = same question with a different system prompt.

## Routing

Model distribution — router only: `{'mock-strong': 75, 'mock-cheap': 292}`; cache + router: `{'mock-strong': 74, 'mock-cheap': 293}`.

Classifier comparison on public-prompt proxy labels (150 first-appearance prompts; proxy labels: QQP questions = easy; GSM8K and MBPP = hard). The ML model was trained on the small assistant-written set, so this is an out-of-distribution test.

| Router | Accuracy | Precision (hard) | Recall (hard) | F1 (hard) | Confusion [TN FP / FN TP] | per-kind accuracy | overhead (us/query) |
|---|---|---|---|---|---|---|---|
| rules | 0.860 | 0.954 | 0.683 | 0.796 | 88 2 / 19 41 | {'coding': 1.0, 'complex': 0.367, 'simple': 0.978} | 44.6 |
| ml | 0.740 | 0.684 | 0.650 | 0.667 | 72 18 / 21 39 | {'coding': 0.9, 'complex': 0.4, 'simple': 0.8} | 412.4 |

## Semantic threshold sweep

QQP: 2000 pairs (1000 duplicate / 1000 non-duplicate); adversarial: 30 handwritten pairs. `hit rate` = queries served from cache; `false-hit rate` = wrong hits / hits; `recall` = true paraphrases served from cache. A hit is correct only if it is served from the query's own equivalent partner.

![hit rate vs false-hit rate](threshold_sweep.png)

| Threshold | QQP hit | QQP false-hit | QQP recall | QQP hit (no guards) | QQP false-hit (no guards) | Adversarial hit | Adversarial false-hit |
|---|---|---|---|---|---|---|---|
| 0.70 | 61.0% | 37.2% | 76.6% | 69.2% | 38.7% | 73.3% | 59.1% |
| 0.80 | 47.4% | 28.6% | 67.8% | 52.3% | 29.7% | 70.0% | 57.1% |
| 0.84 | 40.1% | 25.7% | 59.5% | 43.5% | 26.8% | 56.7% | 52.9% |
| 0.88 | 29.9% | 19.9% | 47.9% | 31.7% | 20.5% | 46.7% | 57.1% |
| 0.90 | 24.8% | 18.2% | 40.5% | 25.9% | 19.1% | 43.3% | 53.8% |
| 0.92 | 20.1% | 17.0% | 33.3% | 20.9% | 17.7% | 33.3% | 60.0% |
| 0.94 | 14.8% | 14.1% | 25.5% | 15.4% | 14.9% | 26.7% | 50.0% |
| 0.96 | 8.8% | 9.6% | 16.0% | 9.2% | 10.8% | 13.3% | 25.0% |
| 0.98 | 4.5% | 5.5% | 8.6% | 4.6% | 6.5% | 6.7% | 50.0% |

Full table: `threshold_sweep.csv`.

## Overheads and costs not in the table above

- Embedding cost: $0.00 (local MiniLM; time cost shown in the latency table).
- Classifier overhead: rules 44.6 us/query, ML 412.4 us/query.
- LLM judge cost: n/a (judge not run).
- Judge reliability vs human-scored set: n/a (run `python -m eval.judge --calibrate --model ...` with a provider key; the shipped calibration scores are assistant-assigned and unreviewed).

## Limitations

- One run on one seed; no confidence intervals. Differences of a few percent are within what a different sample could change.
- The workload is a designed mix, not production traffic: hit rates depend on how many repeats/paraphrases it contains (see kinds above) and must not be read as expected savings for a real application.
- False-hit ground truth is QQP's duplicate labels plus handwritten labels; QQP labels are noisy, and a hit served by a different-but-equivalent entry is counted false (conservative).
- Routing proxy labels (source dataset => easy/hard) are coarse: some QQP questions are hard, some MBPP prompts are easy.
