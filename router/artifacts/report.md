# Router evaluation (rule-based vs ML)

Dataset: 211 queries (108 easy / 103 hard); **0 human-reviewed**. Split: 168 train / 43 test (seed 42, stratified). Selected C=100 by CV on train only.

> Caveat: queries were written by the assistant and labelled by the same author; labels are a judgement call and queries are not a sample of real traffic. Treat these numbers as a sanity check of the pipeline, not as production accuracy.

## Held-out test split
| Router | Accuracy | Precision (hard) | Recall (hard) | F1 (hard) | Confusion (easy/hard) |
|---|---|---|---|---|---|
| rules | 0.837 | 1.000 | 0.667 | 0.800 | TN=22 FP=0 FN=7 TP=14 |
| ml (tfidf+LR) | 0.954 | 0.952 | 0.952 | 0.952 | TN=21 FP=1 FN=1 TP=20 |

## 5-fold cross-validation over all rows (rules are not trained, so their row is the whole set)
| Router | Accuracy | Precision (hard) | Recall (hard) | F1 (hard) | Confusion (easy/hard) |
|---|---|---|---|---|---|
| rules | 0.829 | 0.986 | 0.660 | 0.791 | TN=107 FP=1 FN=35 TP=68 |
| ml (tfidf+LR) | 0.948 | 0.942 | 0.952 | 0.947 | TN=102 FP=6 FN=5 TP=98 |

Classifier overhead (single-thread, per query): rules 23.8 us, ml 341.3 us.

## Test-split errors

**rules**
- (hard->easy) Explain how HTTP/2 multiplexing differs from HTTP/1.1 pipelining and what head-of-line blocking problems remain.
- (hard->easy) Explain how garbage collection works in the JVM, comparing G1 and ZGC for low-latency services.
- (hard->easy) Describe the differences between process, thread, and coroutine scheduling and when each is preferable.
- (hard->easy) Describe how you would migrate a large PostgreSQL database to a new schema with zero downtime.
- (hard->easy) Explain how to implement OAuth refresh token rotation securely and handle token reuse detection.
- (hard->easy) Solve: a train leaves at 3pm at 60 mph, another at 4pm at 80 mph in the same direction; when does the second catch up? Show your work.
- (hard->easy) Derive the quadratic formula.

**ml**
- (easy->hard) Who wrote Romeo and Juliet?
- (hard->easy) Solve: a train leaves at 3pm at 60 mph, another at 4pm at 80 mph in the same direction; when does the second catch up? Show your work.
