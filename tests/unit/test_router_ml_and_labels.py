import csv

import pytest

from app.routing.rules import classify_rules
from router import label_data, train
from router.predict import MLClassifier

DATA = "router/data/queries.csv"


def test_dataset_is_well_formed():
    rows = train.load_rows(__import__("pathlib").Path(DATA), reviewed_only=False)
    queries = [r["query"] for r in rows]
    assert len(queries) == len(set(queries))             # no duplicates (would leak across the split)
    assert {r["label"] for r in rows} == {"easy", "hard"}
    assert min(sum(r["label"] == c for r in rows) for c in ("easy", "hard")) >= 50


def test_training_run_produces_all_requested_metrics():
    from pathlib import Path
    rows = train.load_rows(Path(DATA), reviewed_only=False)
    res, pipeline, _ = train.run(rows, seed=1, test_size=0.2)
    for who in ("ml", "rules"):
        m = res["test_split"][who]
        assert {"accuracy", "precision_hard", "recall_hard", "f1_hard", "confusion_matrix"} <= set(m)
        assert sum(map(sum, m["confusion_matrix"])) == m["n"]
    assert res["test_split"]["ml"]["accuracy"] >= 0.7     # loose sanity bound, not a quality claim
    assert "Held-out test split" in train.report_md(res)


def test_metrics_for_known_case():
    m = train.metrics_for(["easy", "hard", "hard", "easy"], ["easy", "hard", "easy", "hard"])
    assert m["accuracy"] == 0.5 and m["precision_hard"] == 0.5 and m["recall_hard"] == 0.5
    assert m["confusion_matrix"] == [[1, 1], [1, 1]]


def test_trained_artifact_loads_and_predicts(tmp_path):
    from pathlib import Path
    clf = MLClassifier(Path("router/artifacts/router.joblib"))
    easy = clf.predict("What is the capital of Spain?")
    hard = clf.predict("Explain in detail how to design a fault tolerant distributed database and justify the trade-offs.")
    assert (easy.label, hard.label) == ("easy", "hard")
    assert 0.5 <= hard.confidence <= 1 and hard.classifier == "ml"


def test_load_rows_rejects_bad_labels(tmp_path):
    p = tmp_path / "q.csv"
    p.write_text("query,label,source,reviewed\nx,medium,a,false\n")
    with pytest.raises(ValueError):
        train.load_rows(p, False)


def test_reviewed_only_filter(tmp_path):
    p = tmp_path / "q.csv"
    p.write_text("query,label,source,reviewed\na,easy,x,true\nb,hard,x,false\n")
    assert [r["query"] for r in train.load_rows(p, True)] == ["a"]


def test_suggest_prelabels_with_rules_and_skips_known(tmp_path):
    rows = [{"query": "known", "label": "easy", "source": "x", "reviewed": "true"}]
    out = label_data.suggest(["known", "What is the capital of Peru?", "Prove that sqrt(3) is irrational and explain each step"], rows)
    assert [r["query"] for r in out][1:] == ["What is the capital of Peru?", "Prove that sqrt(3) is irrational and explain each step"]
    new = out[1:]
    assert all(r["reviewed"] == "false" and r["source"] == "suggested-rules" for r in new)
    assert new[0]["label"] == classify_rules(new[0]["query"]).label == "easy"


def test_review_accepts_corrects_skips_and_quits():
    rows = [{"query": f"q{i}", "label": "easy", "source": "s", "reviewed": "false"} for i in range(4)]
    answers = iter(["", "h", "s", "q"])  # accept, relabel hard, skip, quit
    n = label_data.review(rows, ask=lambda _: next(answers), show=lambda *_: None)
    assert n == 2
    assert [(r["label"], r["reviewed"]) for r in rows] == [
        ("easy", "true"), ("hard", "true"), ("easy", "false"), ("easy", "false")]


def test_review_reasks_on_invalid_input():
    rows = [{"query": "q", "label": "easy", "source": "s", "reviewed": "false"}]
    answers = iter(["zzz", "e"])
    assert label_data.review(rows, ask=lambda _: next(answers), show=lambda *_: None) == 1


def test_csv_roundtrip_and_read_queries(tmp_path):
    from pathlib import Path
    rows = [{"query": "has, comma", "label": "hard", "source": "s", "reviewed": "false"}]
    p = tmp_path / "d.csv"
    label_data.write_rows(p, rows)
    assert label_data.read_rows(p) == rows
    t = tmp_path / "in.txt"
    t.write_text("one\n\n two \n")
    assert label_data.read_queries(Path(t)) == ["one", "two"]
