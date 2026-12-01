# Evaluation report

Generated 2026-12-01 at commit `9731abf`. Provider mode: **mock**. Workload: 367 requests, seed 7, sha256 `6e8b57fb4e4b`. Semantic threshold **0.96**. Pricing snapshot 2026-12-01 (unverified list prices).

> **Simulated run.** The mock provider generated every answer. Costs are *simulated* (token counts estimated at ~4 chars/token, priced with the pricing.yaml mock rows) and provider latency is a *configured assumption* (mock-cheap=50 ms, mock-strong=150 ms), not a measurement. What IS measured for real: cache hit / false-hit behaviour (real MiniLM embeddings, real Redis vector search, real guards), routing decisions, and gateway/cache overhead. Quality and real-provider cost/latency are unavailable in this run.

## Main results (cold cache, first pass)

| Metric | Baseline | Cache only | Router only | Cache + router |
|---|---|---|---|---|
| Total estimated cost (simulated USD) | 0.105580 | 0.086750 | 0.050997 | 0.042492 |
| &nbsp;&nbsp;input / output cost | 0.021250 / 0.084330 | 0.017290 / 0.069460 | 0.012097 / 0.038900 | 0.009871 / 0.032621 |
| Cost saved vs baseline | - | 17.8% | 51.7% | 59.8% |
| Cache hit rate | n/a | 18.0% (56 exact + 10 semantic / 367) | n/a | 18.0% (56 exact + 10 semantic / 367) |
| False-hit rate (false semantic hits / semantic hits) | n/a | 10.0% (1/10) | n/a | 10.0% (1/10) |
| Average latency (ms) | 160.05 | 161.13 | 82.28 | 95.83 |
| P50 latency (ms) | 159.09 | 189.23 | 63.41 | 92.33 |
| P95 latency (ms) | 167.56 | 217.29 | 157.44 | 219.44 |
| Average quality score (LLM judge, 1-5) | n/a (no real provider / judge) | n/a (no real provider / judge) | n/a (no real provider / judge) | n/a (no real provider / judge) |
| GSM8K exact-match accuracy | n/a (needs real provider) | n/a (needs real provider) | n/a (needs real provider) | n/a (needs real provider) |
| Errors / 429 retries | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

## Warm cache (second identical pass)

| Metric | Cache only | Cache + router |
|---|---|---|
| Total estimated cost (simulated USD) | 0.006123 | 0.004546 |
| Cache hit rate | 96.5% | 96.5% |
| Average latency (ms) | 8.69 | 6.44 |
| P50 latency (ms) | 2.43 | 2.21 |
| P95 latency (ms) | 22.25 | 20.91 |

Cold = cache empty at start (hits come only from repeats/paraphrases inside the stream); warm = same requests again.

## Latency by cache outcome (cold pass, mean ms, n in brackets)

| Mode | LLM call (MISS) | Exact hit | Semantic hit |
|---|---|---|---|
| Baseline | 160.05 (367) | n/a | n/a |
| Cache only | 194.82 (301) | 3.44 (56) | 30.09 (10) |
| Router only | 82.28 (367) | n/a | n/a |
| Cache + router | 115.23 (301) | 3.27 (56) | 30.21 (10) |

Semantic-hit latency includes embedding the question with MiniLM on CPU (the 'embedding cost': $0 in money, shown here in time).

## Cache correctness by request kind (cache-only mode, cold pass)

| Kind | Requests | Exact hits | Semantic hits | False hits | Must-miss requests | ...of which wrongly served from cache |
|---|---|---|---|---|---|---|
| adversarial | 59 | 0 | 4 | 1 | 20 | 1 |
| coding | 30 | 0 | 0 | 0 | 0 | 0 |
| complex | 30 | 0 | 0 | 0 | 0 | 0 |
| context | 18 | 6 | 0 | 0 | 6 | 0 |
| near_miss | 30 | 0 | 0 | 0 | 30 | 0 |
| repeat | 50 | 50 | 0 | 0 | 0 | 0 |
| similar | 40 | 0 | 6 | 0 | 0 | 0 |
| simple | 90 | 0 | 0 | 0 | 0 | 0 |
| system | 20 | 0 | 0 | 0 | 10 | 0 |

*Must-miss* = ground truth says the cached answer would be for a different question or context. Kinds: similar = QQP duplicates (hit allowed), near_miss = QQP non-duplicates, adversarial = handwritten traps, context = same last message with different history, system = same question with a different system prompt.

## Routing

Model distribution — router only: `{'mock-strong': 75, 'mock-cheap': 292}`; cache + router: `{'mock-strong': 75, 'mock-cheap': 292}`.

Classifier comparison on public-prompt proxy labels (150 first-appearance prompts; proxy labels: QQP questions = easy; GSM8K and MBPP = hard). The ML model was trained on the small assistant-written set, so this is an out-of-distribution test.

| Router | Accuracy | Precision (hard) | Recall (hard) | F1 (hard) | Confusion [TN FP / FN TP] | per-kind accuracy | overhead (us/query) |
|---|---|---|---|---|---|---|---|
| rules | 0.860 | 0.954 | 0.683 | 0.796 | 88 2 / 19 41 | {'coding': 1.0, 'complex': 0.367, 'simple': 0.978} | 72.3 |
| ml | 0.740 | 0.684 | 0.650 | 0.667 | 72 18 / 21 39 | {'coding': 0.9, 'complex': 0.4, 'simple': 0.8} | 659.3 |

## Overheads and costs not in the table above

- Embedding cost: $0.00 (local MiniLM; time cost shown in the latency table).
- Classifier overhead: rules 72.3 us/query, ML 659.3 us/query.
- LLM judge cost: n/a (judge not run).
- Judge reliability vs human-scored set: n/a (run `python -m eval.judge --calibrate --model ...` with a provider key; the shipped calibration scores are assistant-assigned and unreviewed).

## Limitations

- One run on one seed; no confidence intervals. Differences of a few percent are within what a different sample could change.
- The workload is a designed mix, not production traffic: hit rates depend on how many repeats/paraphrases it contains (see kinds above) and must not be read as expected savings for a real application.
- False-hit ground truth is QQP's duplicate labels plus handwritten labels; QQP labels are noisy, and a hit served by a different-but-equivalent entry is counted false (conservative).
- Routing proxy labels (source dataset => easy/hard) are coarse: some QQP questions are hard, some MBPP prompts are easy.
