# Routing comparison: rules vs ML on unseen datasets

Generated 2026-12-02 (seed 7, 300 queries per class per dataset, 2000 bootstrap resamples).

> **Read this first.** The labels below are proxies for "needs a stronger model", taken from public difficulty annotations. No model answered these queries, so nothing here measures answer quality (Phase 11 does that). The ML router was trained on 211 authored queries and has never seen any of these datasets.

## Datasets

| Dataset | Source | How easy / hard is decided | Label strength | Easy | Hard |
|---|---|---|---|---|---|
| arc | ARC (AI2 Reasoning Challenge), test split | easy = ARC-Easy, hard = ARC-Challenge (questions a retrieval baseline and a word-co-occurrence baseline both got wrong) | annotated (empirical) | 300 | 300 |
| math | MATH (Hendrycks et al.), test split, 7 subjects | easy = level 1-2, hard = level 4-5 (levels assigned by the problem authors; level 3 dropped) | annotated (human levels) | 300 | 300 |
| mmlu | MMLU, test split | easy = high-school / elementary subjects, hard = college / professional subjects (the level named in the subject; others dropped) | weak proxy (subject level) | 300 | 300 |
| workload | Phase-4 evaluation workload (first requests) | easy = QQP questions, hard = GSM8K word problems and MBPP coding prompts (label comes from the source) | source-derived (surface cues are strong) | 90 | 60 |

Classifiers:

- **rules**: rule-based scorer (app/routing/rules.py), nothing to train
- **ml**: TF-IDF + logistic regression trained on the 211 authored queries (the deployed router.joblib)
- **hybrid**: ml, but predictions with confidence below the floor are decided by the rules (ml_min_confidence)
- **embed**: MiniLM sentence embeddings + logistic regression, trained on the same 211 queries (experiment, not wired in)

## Headline numbers

- Data like what the ML router was built from (authored queries, cross-validated): ml 95.7% vs rules 82.9%.
- Public benchmarks, macro-average accuracy (chance = 50%): rules 53.4%, ml 51.1%, hybrid 53.2%, embed 56.2%.
- ml minus rules on the public benchmarks: -2.3 [-5.1, +0.5] points (the interval includes 0, so no reliable difference).
- Phase-4 workload (source-derived labels): rules 98.7%, ml 82.0%, hybrid 90.7%, embed 56.7%.
- Routing decisions under the default policy (balanced), averaged over the datasets: hard queries sent to the cheap model: rules 53.4%, ml 49.8%, hybrid 50.8%, embed 32.6% (always-cheap 100.0%, oracle 0.0%); easy queries sent to the strong model: rules 17.0%, ml 32.2%, hybrid 23.9%, embed 53.6% (always-strong 100.0%).

## 1. Accuracy by dataset

Cells show accuracy (95% bootstrap interval). Classes are balanced per dataset, so 50% is chance. `seen` is the authored data itself (5-fold cross-validation for ml and embed): what the ML router looks like when tested on the kind of data it was built from.

| Dataset | rules | ml | hybrid | embed |
|---|---|---|---|---|
| seen: authored (211 queries) | 82.9% | 95.7% | - | 96.7% |
| arc | 53.5% (50-57) | 52.5% (48-56) | 55.3% (51-59) | 54.5% (51-58) |
| math | 54.8% (51-59) | 50.8% (47-55) | 53.5% (50-57) | 60.8% (57-65) |
| mmlu | 52.0% (48-56) | 50.0% (46-54) | 50.7% (46-55) | 53.2% (49-57) |
| workload | 98.7% (97-100) | 82.0% (75-88) | 90.7% (86-95) | 56.7% (49-65) |
| **macro average: public benchmarks (arc, math, mmlu)** | 53.4% (51-56) | 51.1% (49-53) | 53.2% (51-55) | 56.2% (54-58) |
| **macro average: all datasets** | 64.8% (63-67) | 58.8% (56-61) | 62.5% (60-64) | 56.3% (53-59) |

### Detail (hard = the positive class)

| Dataset | Classifier | Recall (hard) | Precision (hard) | F1 (hard) | AUC | Brier | Predicted hard |
|---|---|---|---|---|---|---|---|
| arc | rules | 24.7% | 58.3% | 0.347 | 0.542 | - | 21% |
| arc | ml | 36.3% | 53.7% | 0.433 | 0.542 | 0.309 | 34% |
| arc | hybrid | 31.3% | 60.3% | 0.412 | - | - | 26% |
| arc | embed | 68.3% | 53.5% | 0.600 | 0.564 | 0.284 | 64% |
| math | rules | 16.3% | 71.0% | 0.266 | 0.680 | - | 12% |
| math | ml | 35.0% | 51.2% | 0.416 | 0.536 | 0.359 | 34% |
| math | hybrid | 28.3% | 57.0% | 0.379 | - | - | 25% |
| math | embed | 48.3% | 64.4% | 0.552 | 0.639 | 0.247 | 38% |
| mmlu | rules | 45.3% | 52.3% | 0.486 | 0.506 | - | 43% |
| mmlu | ml | 44.3% | 50.0% | 0.470 | 0.505 | 0.328 | 44% |
| mmlu | hybrid | 44.0% | 50.8% | 0.471 | - | - | 43% |
| mmlu | embed | 81.3% | 52.0% | 0.635 | 0.555 | 0.299 | 78% |
| workload | rules | 100.0% | 96.8% | 0.984 | 0.997 | - | 41% |
| workload | ml | 85.0% | 73.9% | 0.791 | 0.889 | 0.129 | 46% |
| workload | hybrid | 93.3% | 84.8% | 0.889 | - | - | 44% |
| workload | embed | 71.7% | 47.3% | 0.570 | 0.597 | 0.268 | 61% |

AUC does not depend on the decision threshold (0.5 = chance); rules use their additive score. Brier is the mean squared error of P(hard) (lower is better; always saying 0.5 scores 0.25). Predicted hard = share of queries called hard; the true share is 50% except in the workload.

## 2. Is one classifier better? (paired bootstrap)

Accuracy of the first classifier minus the second, in percentage points, with a 95% interval from resampling the same queries for both. `*` = the interval excludes zero.

| Comparison | arc | math | mmlu | workload | macro: public | macro: all |
|---|---|---|---|---|---|---|
| ml minus rules | -1.0 [-5.8, +3.8] | -4.0 [-8.7, +0.7] | -2.0 [-7.0, +3.0] | -16.7 [-22.7, -10.7] * | -2.3 [-5.1, +0.5] | -5.9 [-8.5, -3.3] * |
| embed minus ml | +2.0 [-3.0, +7.2] | +10.0 [+5.3, +14.7] * | +3.2 [-2.3, +8.7] | -25.3 [-34.7, -16.0] * | +5.1 [+2.1, +8.1] * | -2.5 [-5.7, +0.8] |
| embed minus rules | +1.0 [-4.8, +6.7] | +6.0 [+1.5, +10.5] * | +1.2 [-4.5, +7.0] | -42.0 [-50.7, -34.0] * | +2.7 [-0.3, +5.9] | -8.5 [-11.9, -5.4] * |
| hybrid minus ml | +2.8 [-0.7, +6.3] | +2.7 [+0.0, +5.5] | +0.7 [-2.8, +4.2] | +8.7 [+4.7, +13.3] * | +2.1 [+0.2, +3.9] * | +3.7 [+1.9, +5.5] * |

## 3. Why: would more varied training data help?

Accuracy (AUC) of each trainable classifier. **authored only** = as deployed. **leave one dataset out** = trained on the authored queries plus every other dataset here, tested on this one. **in-domain CV** = 5-fold cross-validation inside the dataset, the best this model family can do when the data is representative. (MMLU's in-domain score is inflated: its label is decided by subject, and the text reveals the subject.)

| Dataset | Model | authored only | leave one dataset out | in-domain CV |
|---|---|---|---|---|
| arc | tfidf | 52.7% (0.54) | 52.2% (0.53) | 54.0% (0.55) |
| arc | embed | 54.5% (0.56) | 50.7% (0.54) | 52.2% (0.53) |
| math | tfidf | 49.8% (0.53) | 52.8% (0.56) | 71.0% (0.78) |
| math | embed | 60.8% (0.64) | 56.3% (0.62) | 70.8% (0.75) |
| mmlu | tfidf | 49.0% (0.50) | 53.8% (0.52) | 79.8% (0.87) |
| mmlu | embed | 53.2% (0.55) | 51.8% (0.56) | 77.7% (0.85) |
| workload | tfidf | 81.3% (0.89) | 78.7% (0.87) | 100.0% (1.00) |
| workload | embed | 56.7% (0.60) | 56.7% (0.63) | 100.0% (1.00) |

## 4. Routing decisions

The real `ModelRouter` ran on every query with the shipped priors and no measured history (cold start). Pool: `openai/gpt-oss-20b` (cheap) and `openai/gpt-oss-120b` (strong). Hard queries sent to the cheap model are **under-routed** (quality risk); easy queries sent to the strong model are **over-routed** (wasted spend). Cost is simulated: list prices x typical token counts from `config/model_profiles.yaml` for the query's true difficulty. It is only as good as those priors.

### Policies, averaged over the datasets (each dataset counts equally)

| Engine / policy | Classifier | Hard -> cheap | Easy -> strong | Right tier | Cost per 1k requests |
|---|---|---|---|---|---|
| tiered engine = scored/balanced = scored/cost = scored/latency | rules | 53.4% | 17.0% | 64.8% | $0.455 |
| tiered engine = scored/balanced = scored/cost = scored/latency | ml | 49.8% | 32.2% | 58.8% | $0.492 |
| tiered engine = scored/balanced = scored/cost = scored/latency | hybrid | 50.8% | 23.9% | 62.5% | $0.474 |
| tiered engine = scored/balanced = scored/cost = scored/latency | embed | 32.6% | 53.6% | 56.3% | $0.573 |
| scored/quality | rules | 0.0% | 100.0% | 47.5% | $0.729 |
| scored/quality | ml | 0.0% | 100.0% | 47.5% | $0.729 |
| scored/quality | hybrid | 0.0% | 100.0% | 47.5% | $0.729 |
| scored/quality | embed | 0.0% | 100.0% | 47.5% | $0.729 |
| baseline | always cheap | 100.0% | 0.0% | 52.5% | $0.332 |
| baseline | always strong | 0.0% | 100.0% | 47.5% | $0.729 |
| baseline | oracle | 0.0% | 0.0% | 100.0% | $0.527 |

### Per dataset (scored / balanced, the shipped default)

| Dataset | Router | Hard -> cheap | Easy -> strong | Right tier | Cost / 1k | Saved vs always-strong |
|---|---|---|---|---|---|---|
| arc | rules | 75.3% | 17.7% | 53.5% | $0.421 | 42.4% |
| arc | ml | 63.7% | 31.3% | 52.5% | $0.469 | 35.7% |
| arc | hybrid | 68.7% | 20.7% | 55.3% | $0.439 | 39.8% |
| arc | embed | 31.7% | 59.3% | 54.5% | $0.589 | 19.3% |
| arc | *always cheap* | 100.0% | 0.0% | 50.0% | $0.335 | 54.2% |
| arc | *always strong* | 0.0% | 100.0% | 50.0% | $0.730 | 0.0% |
| arc | *oracle* | 0.0% | 0.0% | 100.0% | $0.539 | 26.2% |
| math | rules | 83.7% | 6.7% | 54.8% | $0.382 | 47.4% |
| math | ml | 65.0% | 33.3% | 50.8% | $0.468 | 35.6% |
| math | hybrid | 71.7% | 21.3% | 53.5% | $0.432 | 40.5% |
| math | embed | 51.7% | 26.7% | 60.8% | $0.484 | 33.3% |
| math | *always cheap* | 100.0% | 0.0% | 50.0% | $0.334 | 54.1% |
| math | *always strong* | 0.0% | 100.0% | 50.0% | $0.726 | 0.0% |
| math | *oracle* | 0.0% | 0.0% | 100.0% | $0.537 | 26.1% |
| mmlu | rules | 54.7% | 41.3% | 52.0% | $0.528 | 29.7% |
| mmlu | ml | 55.7% | 44.3% | 50.0% | $0.526 | 30.1% |
| mmlu | hybrid | 56.0% | 42.7% | 50.7% | $0.526 | 30.1% |
| mmlu | embed | 18.7% | 75.0% | 53.2% | $0.662 | 11.9% |
| mmlu | *always cheap* | 100.0% | 0.0% | 50.0% | $0.339 | 54.8% |
| mmlu | *always strong* | 0.0% | 100.0% | 50.0% | $0.752 | 0.0% |
| mmlu | *oracle* | 0.0% | 0.0% | 100.0% | $0.550 | 26.9% |
| workload | rules | 0.0% | 2.2% | 98.7% | $0.488 | 30.9% |
| workload | ml | 15.0% | 20.0% | 82.0% | $0.503 | 28.8% |
| workload | hybrid | 6.7% | 11.1% | 90.7% | $0.497 | 29.7% |
| workload | embed | 28.3% | 53.3% | 56.7% | $0.557 | 21.2% |
| workload | *always cheap* | 100.0% | 0.0% | 60.0% | $0.320 | 54.7% |
| workload | *always strong* | 0.0% | 100.0% | 40.0% | $0.707 | 0.0% |
| workload | *oracle* | 0.0% | 0.0% | 100.0% | $0.483 | 31.6% |

## 5. Classifier overhead

Single query, one thread: rules 85 us, ml 477 us, embed 30.77 ms. The semantic cache already embeds every query, so an embedding classifier could reuse that vector.

## Limits

- Labels are proxies; a hard ARC question or MATH level-5 problem is not guaranteed to need the strong model, and an easy one is not guaranteed to be safe on the cheap model.
- 211 authored training queries is small, and written by the same author as their labels. Treat the ML router as a prototype, not a measured production classifier.
- The workload's labels come from its sources (QQP / GSM8K / MBPP) and its prompts carry strong surface cues ("think step by step", "write a function"), so rules do well there by construction.
- Decision costs use the priors in `config/model_profiles.yaml`; quality is not simulated at all.
- Intervals are bootstrap percentile intervals over queries (2000 resamples); they do not include the uncertainty of the sampling seed or of the label proxy itself.
