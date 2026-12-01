"""Semantic-cache threshold sweep: hit rate vs false-hit rate.

For every labelled pair (a, b): `a` is put in the cache pool, `b` is looked up. The nearest neighbour of `b` is
taken from the WHOLE pool (like the gateway's KNN-1), and it counts as a hit when similarity >= threshold and the
lexical guards (numbers / negation / code) agree. A hit is CORRECT only when the neighbour is b's own partner and the
pair is labelled equivalent; any other hit is a FALSE HIT. (Conservative: a neighbour that happens to be a true
paraphrase from another pair is also counted false; with unique questions per pair this is rare.)

Rates reported per threshold:
  hit_rate          hits / queries
  recall_equiv      correct hits / equivalent pairs      (how many real paraphrases we serve from cache)
  false_hit_rate    false hits / hits                    (how often a served answer is for a different question)
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np

from app.cache.policy import guard_signature, normalize_text

THRESHOLDS = [round(t, 2) for t in np.arange(0.50, 1.0, 0.02)] + [0.92]


def embed_texts(texts: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def sweep(pairs: list[dict], vecs_a: np.ndarray, vecs_b: np.ndarray, thresholds=THRESHOLDS) -> list[dict]:
    """pairs[i] = {a, b, equivalent}. vecs_* are unit-normalised embeddings of a / b."""
    sims = vecs_b @ vecs_a.T                                   # cosine similarity (normalised vectors)
    nn = sims.argmax(axis=1)
    nn_sim = sims[np.arange(len(pairs)), nn]
    guard_a = [guard_signature(normalize_text(p["a"])) for p in pairs]
    guard_b = [guard_signature(normalize_text(p["b"])) for p in pairs]
    guard_ok = np.array([guard_a[nn[i]] == guard_b[i] for i in range(len(pairs))])
    own = nn == np.arange(len(pairs))
    equiv = np.array([bool(p["equivalent"]) for p in pairs])
    n, n_equiv = len(pairs), int(equiv.sum())

    rows = []
    for t in thresholds:
        for use_guards in (False, True):
            hit = (nn_sim >= t) & (guard_ok if use_guards else True)
            correct = hit & own & equiv
            hits, ok = int(hit.sum()), int(correct.sum())
            rows.append({
                "threshold": t, "guards": use_guards, "queries": n, "hits": hits, "correct_hits": ok,
                "false_hits": hits - ok, "hit_rate": hits / n,
                "recall_equiv": ok / n_equiv if n_equiv else None,
                "false_hit_rate": (hits - ok) / hits if hits else None,
            })
    return rows


def sample_qqp_pairs(qqp: list[dict], n_each: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    seen: set[str] = set()
    dup, non = [], []
    for r in rng.sample(qqp, len(qqp)):
        q1, q2 = r["question1"].strip(), r["question2"].strip()
        if not (15 <= len(q1) <= 250 and 15 <= len(q2) <= 250) or q1 in seen or q2 in seen or q1 == q2:
            continue
        (dup if r["label"] == 1 else non).append({"a": q1, "b": q2, "equivalent": bool(r["label"])})
        seen.update((q1, q2))
    return dup[:n_each] + non[:n_each]


def run_sweep(pairs: list[dict]) -> list[dict]:
    vecs = embed_texts([p["a"] for p in pairs] + [p["b"] for p in pairs])
    return sweep(pairs, vecs[: len(pairs)], vecs[len(pairs):])


def write_csv(path: Path, tables: dict[str, list[dict]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "threshold", "guards", "queries", "hits", "correct_hits", "false_hits",
                    "hit_rate", "recall_equiv", "false_hit_rate"])
        for name, rows in tables.items():
            for r in rows:
                w.writerow([name, r["threshold"], r["guards"], r["queries"], r["hits"], r["correct_hits"],
                            r["false_hits"], f"{r['hit_rate']:.4f}",
                            "" if r["recall_equiv"] is None else f"{r['recall_equiv']:.4f}",
                            "" if r["false_hit_rate"] is None else f"{r['false_hit_rate']:.4f}"])


def plot(path: Path, tables: dict[str, list[dict]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    styles = {"qqp (guards on)": ("tab:blue", "-"), "qqp (guards off)": ("tab:blue", "--"),
              "adversarial (guards on)": ("tab:red", "-")}
    for label, (color, ls) in styles.items():
        name, guards = label.split(" (")[0], "on" in label
        rows = [r for r in tables.get(name, []) if r["guards"] == guards and r["false_hit_rate"] is not None]
        rows = sorted({r["threshold"]: r for r in rows}.values(), key=lambda r: r["threshold"])
        if not rows:
            continue
        ax.plot([100 * r["false_hit_rate"] for r in rows], [100 * r["hit_rate"] for r in rows], ls, color=color, marker="o", ms=3, label=label)
        for r in rows[::4]:
            ax.annotate(f"{r['threshold']:.2f}", (100 * r["false_hit_rate"], 100 * r["hit_rate"]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("false-hit rate (% of cache hits that were for a different question)")
    ax.set_ylabel("cache hit rate (% of queries served from semantic cache)")
    ax.set_title("Semantic cache: hit rate vs false-hit rate (labels = similarity threshold)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def load_adversarial(path: Path) -> list[dict]:
    return [{"a": p["a"], "b": p["b"], "equivalent": p["equivalent"], "category": p["category"]}
            for p in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())]
