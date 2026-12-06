"""The regression checker, and golden tests that pin behaviour a change must not quietly make worse."""
import copy
import csv
import hashlib
import json
from pathlib import Path

import pytest

from app.cache.policy import guard_signature
from app.quality import judge as J
from app.routing.rules import classify_rules
from eval import regress as R

BASELINE = json.loads(R.BASELINE.read_text(encoding="utf-8"))


def mode(cost, hit_rate=0.0, hits=0, semantic=0, false_hits=0, errors=0, wrong_exact=0, kinds=None):
    return {"requests": 100, "ok": 100 - errors, "errors": errors, "cost_usd": cost, "hit_rate": hit_rate, "semantic_hits": semantic,
            "false_semantic_hits": false_hits, "wrong_exact_hits": wrong_exact, "by_kind": kinds or {"adversarial": {"must_miss_but_hit": 0}}}


def summary(**over):
    s = {"meta": {"items": 100, "seed": 7, "workload_sha": "abc", "threshold": 0.96, "provider": "mock", "strong_model": "mock-strong"},
         "cold": {"baseline": mode(1.0), "cache_only": mode(0.8, 0.2, semantic=10, false_hits=1), "router_only": mode(0.5),
                  "cache_router": mode(0.4, 0.2, semantic=10, false_hits=1)},
         "warm": {"cache_only": mode(0.05, 0.95), "cache_router": mode(0.04, 0.95)},
         "router": {"rules": {"accuracy": 0.86, "recall_hard": 0.68}, "ml": {"accuracy": 0.74}}}
    for path, value in over.items():
        node = s
        keys = path.split(".")
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = value
    return s


def statuses(result):
    return {r["name"]: r["status"] for r in result["metrics"]}


# ------------------------------------------------------------------------------------------------ compare
def test_an_identical_run_passes_with_every_metric_ok():
    result = R.compare(summary(), summary())
    assert result["verdict"] == "pass" and set(statuses(result).values()) == {"ok"} and result["invariants_broken"] == []


def test_the_committed_baseline_is_complete_comparable_with_itself_and_breaks_no_invariant():
    result = R.compare(BASELINE, copy.deepcopy(BASELINE))
    assert result["verdict"] == "pass" and "n/a" not in statuses(result).values()       # every metric the checker reads exists in the file
    assert R.invariants(BASELINE) == [] and result["false_hit_rate"]["base"] == result["false_hit_rate"]["new"]


@pytest.mark.parametrize("change, metric", [
    ({"cold.cache_router.false_semantic_hits": 2}, "cache + router: false semantic hits (cold)"),
    ({"cold.cache_only.false_semantic_hits": 3}, "cache only: false semantic hits (cold)"),
    ({"cold.cache_only.hit_rate": 0.15}, "cache only: hit rate (cold)"),
    ({"warm.cache_only.hit_rate": 0.90}, "cache only: hit rate (warm)"),
    ({"cold.router_only.cost_usd": 0.6}, "router only: cost saved vs baseline (cold)"),
    ({"cold.cache_router.cost_usd": 0.5}, "cache + router: cost saved vs baseline (cold)"),
    ({"cold.cache_only.by_kind": {"adversarial": {"must_miss_but_hit": 1}}}, "cache only: must-miss questions served from cache (cold)"),
    ({"router.rules.accuracy": 0.80}, "router rules: accuracy on proxy labels"),
    ({"router.rules.recall_hard": 0.60}, "router rules: hard-question recall"),
    ({"router.ml.accuracy": 0.60}, "router ml: accuracy on proxy labels"),
])
def test_getting_worse_by_more_than_the_tolerance_is_a_regression(change, metric):
    result = R.compare(summary(), summary(**change))
    assert result["verdict"] == "regression" and statuses(result)[metric] == "REGRESSION"
    assert sum(s == "REGRESSION" for s in statuses(result).values()) >= 1 and "REGRESSION" in R.render(result)


def test_small_movements_inside_the_tolerance_pass_and_better_numbers_are_called_improvements():
    result = R.compare(summary(), summary(**{"cold.cache_only.hit_rate": 0.19, "router.rules.accuracy": 0.845}))   # -1 pt and -1.5 pt: within 2 pt
    assert result["verdict"] == "pass" and statuses(result)["cache only: hit rate (cold)"] == "ok"
    better = R.compare(summary(), summary(**{"cold.cache_router.false_semantic_hits": 0, "cold.router_only.cost_usd": 0.4}))
    assert better["verdict"] == "pass" and statuses(better)["cache + router: false semantic hits (cold)"] == "improved"
    assert statuses(better)["router only: cost saved vs baseline (cold)"] == "improved" and "update" in R.render(better)


def test_failed_requests_and_wrong_exact_hits_fail_the_run_whatever_the_baseline_says():
    for field, text in (("errors", "failed request"), ("wrong_exact_hits", "wrong EXACT")):
        bad = summary()
        bad["cold"]["cache_only"][field] = 2
        result = R.compare(bad, bad)                                                     # even when the baseline was equally broken
        assert result["verdict"] == "regression" and any(text in v for v in result["invariants_broken"])
        assert "INVARIANT BROKEN" in R.render(result)


def test_a_run_with_other_settings_is_not_comparable_rather_than_passing():
    for key, value in (("threshold", 0.92), ("seed", 8), ("workload_sha", "zzz"), ("provider", "real"), ("items", 50), ("strong_model", "x")):
        other = summary()
        other["meta"][key] = value
        result = R.compare(summary(), other)
        assert result["verdict"] == "not comparable" and result["not_comparable"] == [key]
        assert "cannot be compared" in R.render(result)


def test_missing_data_is_reported_as_not_available_and_never_as_a_pass_or_fail():
    new = summary()
    del new["router"]
    result = R.compare(summary(), new)
    assert statuses(result)["router rules: accuracy on proxy labels"] == "n/a" and result["verdict"] == "pass"


# ------------------------------------------------------------------------------------------------ command line
def test_check_exit_codes_and_update(tmp_path, capsys):
    base, new = tmp_path / "base" / "summary.json", tmp_path / "new" / "summary.json"
    for path, s in ((base, summary()), (new, summary(**{"cold.cache_router.false_semantic_hits": 4}))):
        path.parent.mkdir()
        path.write_text(json.dumps(s), encoding="utf-8")
    (new.parent / "report.md").write_text("# new report", encoding="utf-8")
    assert R.main(["--baseline", str(base), "check", "--new", str(base)]) == 0
    assert R.main(["--baseline", str(base), "check", "--new", str(new)]) == 1
    assert "REGRESSION CHECK: REGRESSION" in capsys.readouterr().out
    other = summary()
    other["meta"]["seed"] = 1
    (tmp_path / "other.json").write_text(json.dumps(other), encoding="utf-8")
    assert R.main(["--baseline", str(base), "check", "--new", str(tmp_path / "other.json")]) == 2
    assert R.main(["--baseline", str(base), "update", "--new", str(new)]) == 0           # accepted after review
    assert json.loads(base.read_text())["cold"]["cache_router"]["false_semantic_hits"] == 4 and (base.parent / "report.md").read_text() == "# new report"
    broken = summary()
    broken["cold"]["baseline"]["errors"] = 1
    (tmp_path / "broken.json").write_text(json.dumps(broken), encoding="utf-8")
    assert R.main(["--baseline", str(base), "update", "--new", str(tmp_path / "broken.json")]) == 1      # never records a broken run
    with pytest.raises(SystemExit):
        R.main(["--baseline", str(base), "check", "--new", str(tmp_path / "missing.json")])


# ------------------------------------------------------------------------------------------------ golden tests
def test_the_judge_rubric_is_pinned_so_a_prompt_change_forces_a_version_bump():
    """Verdicts are cached and compared across runs by RUBRIC_VERSION. If this fails you changed what the judge is asked or how the
    prompt is laid out: bump RUBRIC_VERSION in app/quality/judge.py, then update the digest below (and re-check the judge against
    human labels: its numbers no longer carry over)."""
    layout = J.SYSTEM + "\n----\n" + J.build_prompt("QUESTION-TEXT", "ANSWER-TEXT", "REFERENCE-TEXT", "BASELINE-TEXT", 100)
    pins = {"2": "9a63e39f525a0257b64918de48085be181f7a8091803347e5cff4e5fd3208974"}
    digest = hashlib.sha256(layout.encode()).hexdigest()
    assert J.RUBRIC_VERSION in pins, "a new RUBRIC_VERSION needs a pin: " + digest
    assert digest == pins[J.RUBRIC_VERSION], f"the judge prompt changed without a version bump; current digest {digest}"


def test_the_rules_classifier_has_not_got_worse_on_the_committed_labelled_queries():
    """211 assistant-labelled queries (router/data/queries.csv). Measured when this was written: accuracy 0.829, hard recall 0.660,
    easy recall 0.991. The floors sit just under those; a better classifier passes, a worse one is a regression."""
    rows = list(csv.DictReader(Path("router/data/queries.csv").open(encoding="utf-8")))
    predicted = [classify_rules(r["query"]).label for r in rows]
    labels = [r["label"] for r in rows]
    hard = [p for p, l in zip(predicted, labels) if l == "hard"]
    easy = [p for p, l in zip(predicted, labels) if l == "easy"]
    assert len(rows) >= 200
    assert sum(p == l for p, l in zip(predicted, labels)) / len(rows) >= 0.82
    assert hard.count("hard") / len(hard) >= 0.65
    assert easy.count("easy") / len(easy) >= 0.98


def test_the_lexical_guards_block_what_they_promise_and_never_a_real_paraphrase():
    """eval/datasets/adversarial.jsonl: 10 paraphrases and 20 look-alikes with a different meaning. The guards (numbers, negation,
    code) can separate only some look-alikes: embeddings do the rest, badly (see the README). Pinned: every pair that differs in a
    number or in negation IS blocked, no paraphrase is blocked, and the guards separate at least the 4 look-alikes they do today."""
    pairs = [json.loads(line) for line in Path("eval/datasets/adversarial.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    blocked = {id(p): guard_signature(p["a"]) != guard_signature(p["b"]) for p in pairs}
    for p in pairs:
        if p["category"] in ("numbers", "negation"):
            assert blocked[id(p)], f"guard no longer separates: {p['a']!r} / {p['b']!r}"
        if p["equivalent"]:
            assert not blocked[id(p)], f"guard blocks a real paraphrase: {p['a']!r} / {p['b']!r}"
    assert sum(blocked[id(p)] for p in pairs if not p["equivalent"]) >= 4
