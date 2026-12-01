"""Load the trained TF-IDF + Logistic Regression router and classify a query.

    python -m router.predict "Explain how Raft elects a leader"
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib

from app.routing.rules import Classification

DEFAULT_MODEL_PATH = Path("router/artifacts/router.joblib")


class MLClassifier:
    def __init__(self, path: str | Path = DEFAULT_MODEL_PATH) -> None:
        self.pipeline = joblib.load(path)  # our own artifact, produced by `python -m router.train`
        self._hard_idx = list(self.pipeline.classes_).index("hard")

    def predict(self, text: str) -> Classification:
        proba = self.pipeline.predict_proba([text])[0]
        p_hard = float(proba[self._hard_idx])
        label = "hard" if p_hard >= 0.5 else "easy"
        return Classification(
            label, "ml", p_hard, [f"p_hard={p_hard:.2f}"], confidence=max(p_hard, 1 - p_hard)
        )


if __name__ == "__main__":
    clf = MLClassifier()
    for q in sys.argv[1:]:
        r = clf.predict(q)
        print(f"{r.label:5s} p_hard={r.score:.3f}  {q}")
