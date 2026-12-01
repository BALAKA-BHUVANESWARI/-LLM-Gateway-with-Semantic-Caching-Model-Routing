"""Train and evaluate the ML router, and compare it with the rule-based router.

    python -m router.train                      # uses router/data/queries.csv
    python -m router.train --reviewed-only      # only rows you have reviewed (reviewed=true)

Outputs (router/artifacts/): router.joblib (deployed model, fit on ALL rows), metrics.json, report.md.
Reported test metrics come from a model fit on the training split only, so they are not inflated by
the final refit. The positive class is "hard".
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from app.routing.rules import classify_rules

LABELS = ["easy", "hard"]


def load_rows(path: Path, reviewed_only: bool) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    bad = [r for r in rows if r["label"] not in LABELS]
    if bad:
        raise ValueError(f"{len(bad)} rows have a label other than easy/hard, e.g. {bad[0]}")
    if reviewed_only:
        rows = [r for r in rows if r["reviewed"].lower() == "true"]
    return rows


def make_pipeline(C: float = 1.0) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)),
        ("lr", LogisticRegression(C=C, max_iter=2000)),
    ])


def metrics_for(y_true: list[str], y_pred: list[str]) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=["hard"], zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision_hard": round(float(p[0]), 4),
        "recall_hard": round(float(r[0]), 4),
        "f1_hard": round(float(f1[0]), 4),
        # rows = true [easy, hard]; columns = predicted [easy, hard]
        "confusion_matrix": cm.tolist(),
        "n": len(y_true),
    }


def time_per_query_us(predict_one, texts: list[str]) -> float:
    start = time.perf_counter()
    for t in texts:
        predict_one(t)
    return round((time.perf_counter() - start) / len(texts) * 1e6, 1)


def run(rows: list[dict], seed: int, test_size: float) -> tuple[dict, Pipeline, list[dict]]:
    X = [r["query"] for r in rows]
    y = [r["label"] for r in rows]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)

    # choose C by cross-validation on the TRAINING split only
    search = GridSearchCV(
        make_pipeline(), {"lr__C": [0.1, 1, 10, 100]}, scoring="f1_macro",
        cv=StratifiedKFold(5, shuffle=True, random_state=seed),
    ).fit(X_tr, y_tr)
    best_C = search.best_params_["lr__C"]

    ml_pred = search.predict(X_te)
    rule_pred = [classify_rules(t).label for t in X_te]

    # 5-fold CV over all rows (ML: refit per fold; rules have nothing to fit)
    cv_pred = cross_val_predict(
        make_pipeline(best_C), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed)
    )
    rule_all = [classify_rules(t).label for t in X]

    final = make_pipeline(best_C).fit(X, y)  # deployed model sees every row
    ml_wrong = [{"query": q, "true": t, "predicted": p} for q, t, p in zip(X_te, y_te, ml_pred) if t != p]
    rule_wrong = [{"query": q, "true": t, "predicted": p} for q, t, p in zip(X_te, y_te, rule_pred) if t != p]
    result = {
        "dataset": {"rows": len(rows), "easy": y.count("easy"), "hard": y.count("hard"),
                    "reviewed": sum(r["reviewed"].lower() == "true" for r in rows),
                    "train": len(X_tr), "test": len(X_te), "seed": seed, "best_C": best_C},
        "test_split": {"ml": metrics_for(y_te, list(ml_pred)), "rules": metrics_for(y_te, rule_pred)},
        "cross_validation_all_rows": {"ml": metrics_for(y, list(cv_pred)), "rules": metrics_for(y, rule_all)},
        "classifier_overhead_us_per_query": {
            "ml": time_per_query_us(lambda t: final.predict_proba([t]), X_te),
            "rules": time_per_query_us(classify_rules, X_te),
        },
        "test_errors": {"ml": ml_wrong, "rules": rule_wrong},
    }
    return result, final, rows


def report_md(res: dict) -> str:
    d, t, cv, oh = res["dataset"], res["test_split"], res["cross_validation_all_rows"], res["classifier_overhead_us_per_query"]

    def row(name, m):
        (tn, fp), (fn, tp) = m["confusion_matrix"]
        return (f"| {name} | {m['accuracy']:.3f} | {m['precision_hard']:.3f} | {m['recall_hard']:.3f} | "
                f"{m['f1_hard']:.3f} | TN={tn} FP={fp} FN={fn} TP={tp} |")

    head = "| Router | Accuracy | Precision (hard) | Recall (hard) | F1 (hard) | Confusion (easy/hard) |\n|---|---|---|---|---|---|"
    out = [
        "# Router evaluation (rule-based vs ML)", "",
        f"Dataset: {d['rows']} queries ({d['easy']} easy / {d['hard']} hard); **{d['reviewed']} human-reviewed**. "
        f"Split: {d['train']} train / {d['test']} test (seed {d['seed']}, stratified). Selected C={d['best_C']} by CV on train only.", "",
        "> Caveat: queries were written by the assistant and labelled by the same author; labels are a judgement call and "
        "queries are not a sample of real traffic. Treat these numbers as a sanity check of the pipeline, not as production accuracy.", "",
        "## Held-out test split", head, row("rules", t["rules"]), row("ml (tfidf+LR)", t["ml"]), "",
        "## 5-fold cross-validation over all rows (rules are not trained, so their row is the whole set)", head,
        row("rules", cv["rules"]), row("ml (tfidf+LR)", cv["ml"]), "",
        f"Classifier overhead (single-thread, per query): rules {oh['rules']} us, ml {oh['ml']} us.", "",
        "## Test-split errors", "", "**rules**", *[f"- ({e['true']}->{e['predicted']}) {e['query']}" for e in res["test_errors"]["rules"]], "",
        "**ml**", *[f"- ({e['true']}->{e['predicted']}) {e['query']}" for e in res["test_errors"]["ml"]], "",
    ]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("router/data/queries.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("router/artifacts"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--reviewed-only", action="store_true")
    a = ap.parse_args()

    rows = load_rows(a.data, a.reviewed_only)
    res, final, _ = run(rows, a.seed, a.test_size)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, a.out_dir / "router.joblib")
    (a.out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (a.out_dir / "report.md").write_text(report_md(res), encoding="utf-8")
    print(report_md(res))


if __name__ == "__main__":
    main()
