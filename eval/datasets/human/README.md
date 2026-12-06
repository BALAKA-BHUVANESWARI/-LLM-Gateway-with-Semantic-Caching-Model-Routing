# Human review data (git-ignored except this file)

`python -m eval.human_review` keeps its working files here:

| file | what it holds | commit it? |
|---|---|---|
| `queue.jsonl` | the questions and answers to review (real model output) and where each came from (`meta`, never shown to reviewers) | your call: it contains model answers |
| `review.html` | the blind, offline review page built from the queue | no, rebuild it |
| `labels.jsonl` | one line per (item, reviewer): four 1-5 scores, an optional note, who and when | your call: it is only useful together with the queue |
| `judged-<model>.jsonl` | the LLM judge's scores for the same items | no |
| `.verdicts.jsonl` | the judge's verdict cache (hashes and scores only, no text) | no |

Everything is ignored by git on purpose: the answers are third-party model output and the labels are somebody's work, so publishing them
is a decision for the person who owns them (`git add -f eval/datasets/human/labels.jsonl eval/datasets/human/queue.jsonl`).

## How to produce a human-reviewed set

1. `python -m eval.human_review build --from-raw eval/reports/real_trial/raw --n 40` (add `--calibration` to also queue the 12
   assistant-scored calibration rows: their labels are not human labels until a person re-scores them).
2. Open `review.html` in a browser and rate each answer on the four criteria (the same rubric the judge uses). It is blind: no model name,
   no judge score. It makes no network requests; progress is kept in the browser until you press **Download labels**.
3. `python -m eval.human_review import ~/Downloads/labels-<you>.jsonl`. A second person doing the same on at least 20 of the same
   items is what makes agreement measurable.
4. `python -m eval.human_review judge --model <judge model>` (spends that provider's tokens; questions and answers are sent there), then
   `python -m eval.human_review report --calibration-check`.

The report refuses to sound confident on a small set: with fewer than 30 reviewed items, or fewer than 10 of each kind (adequate and
inadequate), it says the numbers are too thin to conclude from. A judge's **false-adequate rate** (bad answers it lets through) is the
number that decides whether its verdicts can be allowed to steer routing.
