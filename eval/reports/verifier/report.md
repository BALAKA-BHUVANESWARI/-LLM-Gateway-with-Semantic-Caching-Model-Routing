# Cache-hit verifier on labelled question pairs

Verifier `cross-encoder/quora-distilroberta-base` at revision `f62e7a4b20b9`, accepting a probability of at least 0.5.
A pair is a candidate when its cosine is at least the threshold and the lexical guards agree: those are the hits served without a verifier.

## Handwritten pairs

109 pairs: 49 equivalent, 60 different.

| cosine at least | candidates | without verifier: correct / false | with verifier: correct / false | equivalent hits lost | wrong hits stopped |
|---|---|---|---|---|---|
| 0.80 | 74 | 44 / 30 | 33 / 2 | 11/44 = 25% (95% CI 15% to 39%) | 28/30 = 93% (95% CI 79% to 98%) |
| 0.86 | 53 | 34 / 19 | 25 / 2 | 9/34 = 26% (95% CI 15% to 43%) | 17/19 = 89% (95% CI 69% to 97%) |
| 0.92 | 27 | 16 / 11 | 15 / 2 | 1/16 = 6% (95% CI 1% to 28%) | 9/11 = 82% (95% CI 52% to 95%) |
| 0.96 | 10 | 8 / 2 | 7 / 0 | 1/8 = 12% (95% CI 2% to 47%) | 2/2 = 100% (95% CI 34% to 100%) |

Across verifier thresholds, at cosine at least 0.80:

| verifier threshold | equivalent hits lost | wrong hits stopped |
|---|---|---|
| 0.1 | 5/44 = 11% (95% CI 5% to 24%) | 27/30 = 90% (95% CI 74% to 97%) |
| 0.2 | 7/44 = 16% (95% CI 8% to 29%) | 28/30 = 93% (95% CI 79% to 98%) |
| 0.3 | 8/44 = 18% (95% CI 10% to 32%) | 28/30 = 93% (95% CI 79% to 98%) |
| 0.4 | 9/44 = 20% (95% CI 11% to 34%) | 28/30 = 93% (95% CI 79% to 98%) |
| 0.5 | 11/44 = 25% (95% CI 15% to 39%) | 28/30 = 93% (95% CI 79% to 98%) |
| 0.6 | 14/44 = 32% (95% CI 20% to 47%) | 28/30 = 93% (95% CI 79% to 98%) |
| 0.7 | 14/44 = 32% (95% CI 20% to 47%) | 28/30 = 93% (95% CI 79% to 98%) |
| 0.8 | 14/44 = 32% (95% CI 20% to 47%) | 28/30 = 93% (95% CI 79% to 98%) |
| 0.9 | 18/44 = 41% (95% CI 28% to 56%) | 28/30 = 93% (95% CI 79% to 98%) |

By kind of pair, at cosine at least 0.80:

| kind | equivalent | different | blocked by the guards | candidates | rejected | mean score |
|---|---|---|---|---|---|---|
| antonym | 0 | 10 | 0 | 7 | 5 | 0.319 |
| attribute | 0 | 4 | 0 | 2 | 2 | 0.031 |
| casing_and_punctuation | 2 | 0 | 0 | 2 | 1 | 0.507 |
| entity_swap | 0 | 19 | 0 | 5 | 5 | 0.002 |
| method | 0 | 1 | 0 | 1 | 1 | 0.002 |
| negation | 0 | 1 | 1 | 0 | 0 | n/a |
| numbers | 0 | 3 | 3 | 0 | 0 | n/a |
| one_word_differs | 0 | 5 | 0 | 2 | 2 | 0.002 |
| operation | 0 | 1 | 0 | 0 | 0 | n/a |
| ordinal | 0 | 1 | 0 | 0 | 0 | n/a |
| paraphrase | 38 | 0 | 0 | 37 | 9 | 0.734 |
| paraphrase_low_overlap | 8 | 0 | 0 | 4 | 1 | 0.793 |
| platform | 0 | 2 | 0 | 2 | 2 | 0.001 |
| question_type | 0 | 1 | 0 | 1 | 1 | 0.001 |
| roman_numeral | 0 | 1 | 0 | 1 | 1 | 0.01 |
| scope | 0 | 3 | 0 | 2 | 2 | 0.023 |
| sensitive_user_specific | 0 | 1 | 0 | 1 | 1 | 0.001 |
| similar_wording | 0 | 1 | 0 | 0 | 0 | n/a |
| terse_vs_full | 1 | 0 | 0 | 1 | 0 | 0.888 |
| time_sensitive | 0 | 1 | 0 | 1 | 1 | 0.021 |
| unit | 0 | 2 | 0 | 2 | 2 | 0.001 |
| word_order | 0 | 3 | 0 | 3 | 3 | 0.012 |

One check took 38.31 ms on average (median 36.32, 95th percentile 52.53, slowest 57.89) over 109 sequential checks on this machine, after one warm-up call.

## Read this first

- The pairs are paraphrases and near misses chosen to be close, not a sample of real traffic: the rates describe the verifier on hard pairs, not the share of live requests it would change.
- The labels are the assistant's own judgement and no human has reviewed them.
- A threshold chosen by reading this report is tuned on these pairs; confirm it on pairs you have not looked at.
- Some rows have fewer than 50 equivalent or different candidates: their intervals are wide, read them as indications.
