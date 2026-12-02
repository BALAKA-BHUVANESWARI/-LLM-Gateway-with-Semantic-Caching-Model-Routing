"""Compare rule-based and ML query routing on datasets the ML router was never trained on.

    python -m router.compare                    # downloads ARC / MATH / MMLU on first use (cache: eval/datasets/raw)
    python -m router.compare --no-embeddings    # skip the sentence-embedding classifier
    python -m router.compare --n-per-class 150 --bootstrap 500

Writes router/artifacts/compare.json and router/artifacts/compare_report.md.

Three layers are measured:
  1. Classification. Does each classifier call a query easy or hard the way an independent label does? (ARC-Easy vs
     ARC-Challenge, MATH levels 1-2 vs 4-5, MMLU high-school vs college/professional subjects, and the Phase-4
     workload.) Paired bootstrap confidence intervals say whether a difference between two classifiers is real.
  2. Diagnostics. Would training on more varied data help (leave-one-dataset-out), and can the label be learned from
     the text at all (in-domain cross-validation)?
  3. Decisions. The real ModelRouter and decision engine run on every query for each classifier and policy, and the
     choices are scored for under-routing (hard -> cheap), over-routing (easy -> strong) and simulated cost.

The labels are PROXIES for "needs a stronger model". No model answered these queries, so nothing here measures answer
quality; that is the job of the LLM-as-judge work in Phase 11. Simulated cost = list prices x the priors in
config/model_profiles.yaml, which are assumptions anchored on a few real runs, not a billing statement.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from app.config import Pricing, RoutingConfig, TeamPolicy, load_pricing
from app.providers.base import estimate_tokens
from app.routing.profiles import ProfileBook, load_profiles
from app.routing.router import ModelRouter
from app.routing.rules import Classification, classify_rules
from app.routing.stats import StatsRegistry
from app.schemas.chat import ChatCompletionRequest, ChatMessage
from router.train import make_pipeline

LABELS = ("easy", "hard")
C_GRID = (0.1, 1.0, 10.0, 100.0)
HYBRID_FLOOR = 0.7                       # ml predictions less confident than this fall back to the rules (ml_min_confidence)
POLICIES = ("balanced", "cost", "latency", "quality")
DEFAULT_POOL = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")   # the free Groq pair this project is run with
PUBLIC = ("arc", "math", "mmlu")         # datasets with an independent difficulty annotation (the workload's labels come from its sources)
PAIRS = (("ml", "rules"), ("embed", "ml"), ("embed", "rules"), ("hybrid", "ml"))
DEFAULT_OUT = Path("router/artifacts")
RAW_DIR = Path("eval/datasets/raw")
WORKLOAD = Path("eval/datasets/workload.jsonl")
AUTHORED = Path("router/data/queries.csv")
MATH_SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus")

DATASET_INFO: dict[str, dict[str, str]] = {
    "arc": {
        "title": "ARC (AI2 Reasoning Challenge), test split",
        "label_rule": "easy = ARC-Easy, hard = ARC-Challenge (questions a retrieval baseline and a word-co-occurrence baseline both got wrong)",
        "strength": "annotated (empirical)",
    },
    "math": {
        "title": "MATH (Hendrycks et al.), test split, 7 subjects",
        "label_rule": "easy = level 1-2, hard = level 4-5 (levels assigned by the problem authors; level 3 dropped)",
        "strength": "annotated (human levels)",
    },
    "mmlu": {
        "title": "MMLU, test split",
        "label_rule": "easy = high-school / elementary subjects, hard = college / professional subjects (the level named in the subject; others dropped)",
        "strength": "weak proxy (subject level)",
    },
    "workload": {
        "title": "Phase-4 evaluation workload (first requests)",
        "label_rule": "easy = QQP questions, hard = GSM8K word problems and MBPP coding prompts (label comes from the source)",
        "strength": "source-derived (surface cues are strong)",
    },
}
CLASSIFIER_INFO = {
    "rules": "rule-based scorer (app/routing/rules.py), nothing to train",
    "ml": "TF-IDF + logistic regression trained on the 211 authored queries (the deployed router.joblib)",
    "hybrid": "ml, but predictions with confidence below the floor are decided by the rules (ml_min_confidence)",
    "embed": "MiniLM sentence embeddings + logistic regression, trained on the same 211 queries (experiment, not wired in)",
}


# ---- items and dataset builders ---------------------------------------------------------------------------------
@dataclass(frozen=True)
class Item:
    text: str
    label: str            # "easy" | "hard"
    dataset: str
    stratum: str = ""     # used to spread a sample evenly (subject, level, ...)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def mcq_text(question: str, options: Sequence[str], labels: Sequence[str] | None = None) -> str:
    """A multiple-choice question the way a user would paste it into a chat."""
    labels = list(labels) if labels else [chr(65 + i) for i in range(len(options))]
    return question.strip() + "\n" + "\n".join(f"{lab}. {str(opt).strip()}" for lab, opt in zip(labels, options))


def build_arc(easy_rows: Sequence[dict], challenge_rows: Sequence[dict]) -> list[Item]:
    out = []
    for rows, label in ((easy_rows, "easy"), (challenge_rows, "hard")):
        for r in rows:
            c = r["choices"]
            out.append(Item(mcq_text(r["question"], c["text"], c["label"]), label, "arc"))
    return out


MATH_LEVEL = {"Level 1": "easy", "Level 2": "easy", "Level 4": "hard", "Level 5": "hard"}


def build_math(rows: Sequence[dict]) -> list[Item]:
    return [Item(r["problem"].strip(), MATH_LEVEL[r["level"]], "math", f"{r['type']}|{r['level']}")
            for r in rows if r.get("level") in MATH_LEVEL]


def mmlu_label(subject: str) -> str | None:
    """The education level the subject names. Subjects that name none (anatomy, philosophy, ...) are left out."""
    if subject.startswith(("high_school_", "elementary_")):
        return "easy"
    if subject.startswith(("college_", "professional_")):
        return "hard"
    return None


def build_mmlu(rows: Sequence[dict]) -> list[Item]:
    out = []
    for r in rows:
        label = mmlu_label(r["subject"])
        if label:
            out.append(Item(mcq_text(r["question"], list(r["choices"])), label, "mmlu", r["subject"]))
    return out


def build_workload(rows: Sequence[dict]) -> list[Item]:
    out = []
    for r in rows:
        if r.get("phase") != "first" or r.get("router_label") not in LABELS:
            continue
        text = next((m["content"] for m in reversed(r["messages"]) if m["role"] == "user"), "")
        if text:
            out.append(Item(text, r["router_label"], "workload", r["kind"]))
    return out


def stratified_sample(items: Sequence[Item], n: int, rng: random.Random) -> list[Item]:
    """Up to n items, drawn round-robin across strata so no subject or level dominates the sample."""
    groups: dict[str, list[Item]] = {}
    for it in items:
        groups.setdefault(it.stratum, []).append(it)
    queues = [rng.sample(g, len(g)) for _, g in sorted(groups.items())]
    out: list[Item] = []
    while len(out) < n and any(queues):
        order = list(range(len(queues)))
        rng.shuffle(order)
        for i in order:
            if queues[i] and len(out) < n:
                out.append(queues[i].pop())
    return out


def select(items: Sequence[Item], n_per_class: int, rng: random.Random, exclude: Sequence[str] = ()) -> list[Item]:
    """Drop duplicates (and anything in `exclude`, e.g. the training queries), then sample up to n per class."""
    seen = {_norm(t) for t in exclude}
    unique = []
    for it in items:
        key = _norm(it.text)
        if key not in seen:
            seen.add(key)
            unique.append(it)
    out: list[Item] = []
    for label in LABELS:
        out += stratified_sample([i for i in unique if i.label == label], n_per_class, rng)
    return out


# ---- loading (needs the network the first time) ----------------------------------------------------------------
def _hf_rows(repo: str, filename: str, raw_dir: Path) -> list[dict]:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    return pq.read_table(hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", cache_dir=raw_dir)).to_pylist()


def _revision(repo: str) -> str:
    try:
        from huggingface_hub import HfApi
        return str(HfApi().dataset_info(repo).sha)
    except Exception:       # offline: the cached files are still used
        return "unknown (offline)"


def load_public(names: Sequence[str], n_per_class: int, seed: int, exclude: Sequence[str], raw_dir: Path = RAW_DIR,
                workload_path: Path = WORKLOAD) -> tuple[dict[str, list[Item]], dict[str, dict]]:
    rng = random.Random(seed)
    datasets: dict[str, list[Item]] = {}
    prov: dict[str, dict] = {}
    if "arc" in names:
        easy = _hf_rows("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet", raw_dir)
        hard = _hf_rows("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet", raw_dir)
        datasets["arc"] = select(build_arc(easy, hard), n_per_class, rng, exclude)
        prov["arc"] = {"repo": "allenai/ai2_arc", "revision": _revision("allenai/ai2_arc"), "pool": len(easy) + len(hard)}
    if "math" in names:
        rows: list[dict] = []
        for subject in MATH_SUBJECTS:
            rows += _hf_rows("EleutherAI/hendrycks_math", f"{subject}/test-00000-of-00001.parquet", raw_dir)
        datasets["math"] = select(build_math(rows), n_per_class, rng, exclude)
        prov["math"] = {"repo": "EleutherAI/hendrycks_math", "revision": _revision("EleutherAI/hendrycks_math"), "pool": len(rows)}
    if "mmlu" in names:
        rows = _hf_rows("cais/mmlu", "all/test-00000-of-00001.parquet", raw_dir)
        datasets["mmlu"] = select(build_mmlu(rows), n_per_class, rng, exclude)
        prov["mmlu"] = {"repo": "cais/mmlu", "revision": _revision("cais/mmlu"), "pool": len(rows)}
    if "workload" in names:
        if workload_path.exists():
            rows = [json.loads(line) for line in workload_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            datasets["workload"] = select(build_workload(rows), 10_000, rng, exclude)     # small: keep every item
            prov["workload"] = {"file": str(workload_path), "pool": len(rows)}
        else:
            print(f"note: {workload_path} not found (run `python -m eval.build_dataset`); skipping the workload", file=sys.stderr)
    return datasets, prov


def load_authored(path: Path = AUTHORED) -> list[Item]:
    import csv
    with path.open(newline="", encoding="utf-8") as f:
        return [Item(r["query"], r["label"], "authored") for r in csv.DictReader(f)]


# ---- text models ----------------------------------------------------------------------------------------------------
class TextModel(Protocol):
    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "TextModel": ...
    def p_hard(self, texts: Sequence[str]) -> np.ndarray: ...


def _folds(labels: Sequence[str], k: int, seed: int) -> StratifiedKFold:
    return StratifiedKFold(n_splits=max(2, min(k, min(Counter(labels).values()))), shuffle=True, random_state=seed)


class TfidfModel:
    """The recipe in router/train.py: TF-IDF (1-2 grams) + logistic regression, C chosen by cross-validation."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.model = None
        self.best_c: float | None = None

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "TfidfModel":
        search = GridSearchCV(make_pipeline(), {"lr__C": list(C_GRID)}, scoring="f1_macro", cv=_folds(labels, 3, self.seed))
        search.fit(list(texts), list(labels))
        self.model, self.best_c = search.best_estimator_, search.best_params_["lr__C"]
        return self

    def p_hard(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.predict_proba(list(texts))[:, list(self.model.classes_).index("hard")]


class DeployedModel:
    """The trained pipeline the gateway loads (router/artifacts/router.joblib), batch-scored."""

    def __init__(self, path: Path) -> None:
        from router.predict import MLClassifier
        self._pipeline = MLClassifier(path).pipeline

    def fit(self, texts, labels):
        raise TypeError("the deployed model is already trained")

    def p_hard(self, texts: Sequence[str]) -> np.ndarray:
        return self._pipeline.predict_proba(list(texts))[:, list(self._pipeline.classes_).index("hard")]


class EmbedModel:
    """Logistic regression on sentence embeddings. `embed` maps a list of texts to an (n, d) array."""

    def __init__(self, embed: Callable[[Sequence[str]], np.ndarray], seed: int = 0) -> None:
        self.embed, self.seed = embed, seed
        self.model = None

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "EmbedModel":
        search = GridSearchCV(LogisticRegression(max_iter=2000), {"C": list(C_GRID)}, scoring="f1_macro", cv=_folds(labels, 3, self.seed))
        search.fit(self.embed(texts), list(labels))
        self.model = search.best_estimator_
        return self

    def p_hard(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.predict_proba(self.embed(texts))[:, list(self.model.classes_).index("hard")]


class Embedder:
    """Sentence-transformers encoder with a text -> vector cache (the same model the semantic cache uses)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self._cache: dict[str, np.ndarray] = {}

    def encode_uncached(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            for t, v in zip(missing, self.encode_uncached(missing)):
                self._cache[t] = v
        return np.stack([self._cache[t] for t in texts])


def cv_p_hard(make: Callable[[], TextModel], texts: Sequence[str], labels: Sequence[str], seed: int, k: int = 5) -> np.ndarray:
    """Out-of-fold P(hard) for every row (each fold refits the model, including its choice of C)."""
    tx, y = np.array(list(texts), dtype=object), np.array(list(labels))
    p = np.zeros(len(tx))
    for train, test in _folds(labels, k, seed).split(tx, y):
        p[test] = make().fit(list(tx[train]), list(y[train])).p_hard(list(tx[test]))
    return p


# ---- predictions ------------------------------------------------------------------------------------------------
@dataclass
class Preds:
    labels: list[str]
    score: list[float]                  # higher = harder (rules: additive score, models: P(hard)); used for AUC
    p_hard: list[float] | None = None   # a probability, when the classifier has one


def rules_preds(texts: Sequence[str]) -> Preds:
    cl = [classify_rules(t) for t in texts]
    return Preds([c.label for c in cl], [c.score for c in cl])


def model_preds(model: TextModel, texts: Sequence[str]) -> Preds:
    p = [float(x) for x in model.p_hard(texts)]
    return Preds(["hard" if x >= 0.5 else "easy" for x in p], p, p)


def hybrid_preds(ml: Preds, rules: Preds, floor: float) -> Preds:
    """What ModelRouter.classify does with ml_min_confidence: a doubtful ml prediction is replaced by the rules'."""
    labels = []
    for lab, p, rule_lab in zip(ml.labels, ml.p_hard or [], rules.labels):
        labels.append(lab if max(p, 1 - p) >= floor else rule_lab)
    return Preds(labels, [float(h == "hard") for h in labels])


# ---- metrics ----------------------------------------------------------------------------------------------------
def binary_metrics(y_true: Sequence[str], y_pred: Sequence[str], score: Sequence[float] | None = None,
                   p_hard: Sequence[float] | None = None) -> dict:
    """Accuracy and the usual scores for the positive class "hard". `score` adds AUC, `p_hard` adds the Brier score."""
    yt = np.array([t == "hard" for t in y_true])
    yp = np.array([p == "hard" for p in y_pred])
    n = len(yt)
    tp, fp = int((yt & yp).sum()), int((~yt & yp).sum())
    fn, tn = int((yt & ~yp).sum()), int((~yt & ~yp).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    out = {
        "n": n, "accuracy": (tp + tn) / n if n else 0.0, "balanced_accuracy": (recall + specificity) / 2,
        "precision_hard": precision, "recall_hard": recall,
        "f1_hard": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "predicted_hard_share": float(yp.mean()) if n else 0.0,
        "auc": None, "brier": None,
    }
    if score is not None and 0 < yt.sum() < n:
        out["auc"] = float(roc_auc_score(yt, np.asarray(score, dtype=float)))
    if p_hard is not None and n:
        out["brier"] = float(np.mean((np.asarray(p_hard, dtype=float) - yt) ** 2))
    return out


class Boot:
    """Bootstrap resamples drawn once per dataset, so every classifier is compared on the same resamples (paired)."""

    def __init__(self, sizes: dict[str, int], n_boot: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.idx = {d: rng.integers(0, n, size=(n_boot, n)) for d, n in sizes.items() if n}

    def accuracy(self, dataset: str, correct: np.ndarray) -> np.ndarray:
        return correct[self.idx[dataset]].mean(axis=1)

    def macro(self, datasets: Sequence[str], correct: dict[str, np.ndarray]) -> np.ndarray:
        return np.mean([self.accuracy(d, correct[d]) for d in datasets], axis=0)


def interval(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def accuracy_of(p: np.ndarray, labels: Sequence[str]) -> float:
    return float(np.mean([("hard" if x >= 0.5 else "easy") == t for x, t in zip(p, labels)]))


# ---- routing decisions ----------------------------------------------------------------------------------------
class Replay:
    """Feeds precomputed classifications to ModelRouter, so the real routing code makes every decision."""

    def __init__(self, table: dict[str, Classification]) -> None:
        self.table = table

    def predict(self, text: str) -> Classification:
        return self.table[text]


def replay_table(texts: Sequence[str], preds: Preds) -> dict[str, Classification]:
    return {t: Classification(lab, "ml", p, [f"p_hard={p:.2f}"], confidence=max(p, 1 - p))
            for t, lab, p in zip(texts, preds.labels, preds.p_hard or [])}


def tier_models(pricing: Pricing, pool: Sequence[str]) -> tuple[str, str]:
    cheap = next((m for m in pool if pricing.models[m].tier == "cheap"), None)
    strong = next((m for m in pool if pricing.models[m].tier == "strong"), None)
    if cheap is None or strong is None:
        raise ValueError("the evaluation pool needs at least one cheap and one strong model")
    return cheap, strong


def build_router(*, engine: str, policy: str | None, replay: Replay | None, floor: float, pool: Sequence[str],
                 pricing: Pricing, profiles: ProfileBook) -> ModelRouter:
    cfg = RoutingConfig(engine=engine, classifier="rules" if replay is None else "ml", ml_min_confidence=floor,
                        default=TeamPolicy(allowed_models=list(pool), objective="cost", policy=policy))
    providers = {pricing.models[m].provider for m in pool}
    return ModelRouter(cfg, pricing, providers, replay, stats=StatsRegistry(profiles), profiles=profiles)


def route_all(router: ModelRouter, texts: Sequence[str]):
    return [router.route(ChatCompletionRequest(messages=[ChatMessage(role="user", content=t)]), "default") for t in texts]


def simulated_cost(pricing: Pricing, profiles: ProfileBook, model: str, label: str, text: str) -> float:
    """List price x (input tokens, and the prior's typical output tokens for a query of this TRUE difficulty)."""
    info = pricing.models[model]
    return (estimate_tokens(text) * info.input_per_1m + profiles.prior(model, label).out_tokens * info.output_per_1m) / 1_000_000


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if len(values) else None


def decision_stats(items: Sequence[Item], models: Sequence[str], pricing: Pricing, profiles: ProfileBook) -> dict:
    strong = [pricing.models[m].tier == "strong" for m in models]
    hard = [s for it, s in zip(items, strong) if it.label == "hard"]
    easy = [s for it, s in zip(items, strong) if it.label == "easy"]
    costs = [simulated_cost(pricing, profiles, m, it.label, it.text) for it, m in zip(items, models)]
    return {
        "strong_share": _mean(strong),
        "under_routed": _mean([not s for s in hard]),          # hard queries sent to a cheap model (quality risk)
        "over_routed": _mean(easy),                           # easy queries sent to a strong model (wasted spend)
        "tier_accuracy": _mean([s == (it.label == "hard") for it, s in zip(items, strong)]),
        "cost_per_1k_usd": 1000 * (_mean(costs) or 0.0),
    }


def evaluate_decisions(datasets: dict[str, list[Item]], preds: dict[str, dict[str, Preds]], *, pool: Sequence[str],
                       policies: Sequence[str], hybrid_floor: float, pricing: Pricing, profiles: ProfileBook) -> dict:
    cheap, strong = tier_models(pricing, pool)
    # one Replay per ml-style classifier, covering every dataset
    all_texts = {d: [i.text for i in its] for d, its in datasets.items()}
    replays: dict[str, Replay] = {}
    for clf in ("ml", "embed"):
        if clf in preds:
            table: dict[str, Classification] = {}
            for d in datasets:
                table.update(replay_table(all_texts[d], preds[clf][d]))
            replays[clf] = Replay(table)
    setups = {"rules": (None, 0.0), "ml": (replays.get("ml"), 0.0), "hybrid": (replays.get("ml"), hybrid_floor),
              "embed": (replays.get("embed"), 0.0)}
    setups = {c: s for c, s in setups.items() if c in preds}

    per_dataset: dict[str, dict] = {}
    for d, items in datasets.items():
        texts = all_texts[d]
        out: dict = {"baselines": {
            "always_cheap": decision_stats(items, [cheap] * len(items), pricing, profiles),
            "always_strong": decision_stats(items, [strong] * len(items), pricing, profiles),
            "oracle": decision_stats(items, [strong if it.label == "hard" else cheap for it in items], pricing, profiles),
        }, "policies": {}}
        runs = [("tiered", None)] + [("scored", p) for p in policies]
        for engine, policy in runs:
            key = "tiered" if engine == "tiered" else policy
            out["policies"][key] = {}
            for clf, (replay, floor) in setups.items():
                router = build_router(engine=engine, policy=policy, replay=replay, floor=floor, pool=pool,
                                      pricing=pricing, profiles=profiles)
                decisions = route_all(router, texts)
                if [x.complexity for x in decisions] != preds[clf][d].labels:     # the label metrics and the decisions must agree
                    raise RuntimeError(f"classification parity broken for {clf} on {d}: the router labelled queries differently")
                out["policies"][key][clf] = decision_stats(items, [x.model for x in decisions], pricing, profiles)
        per_dataset[d] = out

    metrics = ("strong_share", "under_routed", "over_routed", "tier_accuracy", "cost_per_1k_usd")
    macro: dict = {"baselines": {}, "policies": {}}
    for b in ("always_cheap", "always_strong", "oracle"):
        macro["baselines"][b] = {m: _mean([per_dataset[d]["baselines"][b][m] for d in datasets]) for m in metrics}
    for key in next(iter(per_dataset.values()))["policies"]:
        macro["policies"][key] = {
            clf: {m: _mean([per_dataset[d]["policies"][key][clf][m] for d in datasets]) for m in metrics} for clf in setups}
    return {"pool": list(pool), "cheap_model": cheap, "strong_model": strong, "per_dataset": per_dataset, "macro": macro}


# ---- the whole analysis ---------------------------------------------------------------------------------------
def time_per_query_us(fn: Callable[[str], object], texts: Sequence[str]) -> float:
    start = time.perf_counter()
    for t in texts:
        fn(t)
    return (time.perf_counter() - start) / max(1, len(texts)) * 1e6


def analyze(
    datasets: dict[str, list[Item]], authored: list[Item], *, ml: TextModel, embed: TextModel | None,
    make_tfidf: Callable[[], TextModel], make_embed: Callable[[], TextModel] | None, pricing: Pricing,
    profiles: ProfileBook, pool: Sequence[str] = DEFAULT_POOL, policies: Sequence[str] = POLICIES,
    hybrid_floor: float = HYBRID_FLOOR, n_boot: int = 2000, seed: int = 7, run_diagnostics: bool = True,
    latency_fns: dict[str, Callable[[str], object]] | None = None,
) -> dict:
    names = list(datasets)
    texts = {d: [i.text for i in its] for d, its in datasets.items()}
    truth = {d: [i.label for i in its] for d, its in datasets.items()}
    a_texts, a_labels = [i.text for i in authored], [i.label for i in authored]

    preds: dict[str, dict[str, Preds]] = {"rules": {}, "ml": {}, "hybrid": {}}
    if embed is not None:
        preds["embed"] = {}
    for d in names:
        preds["rules"][d] = rules_preds(texts[d])
        preds["ml"][d] = model_preds(ml, texts[d])
        preds["hybrid"][d] = hybrid_preds(preds["ml"][d], preds["rules"][d], hybrid_floor)
        if embed is not None:
            preds["embed"][d] = model_preds(embed, texts[d])
    clfs = list(preds)
    probabilistic = {"ml", "embed"}

    label_metrics = {d: {c: binary_metrics(truth[d], preds[c][d].labels,
                                           preds[c][d].score if c != "hybrid" else None,
                                           preds[c][d].p_hard if c in probabilistic else None) for c in clfs} for d in names}

    # reference: the same classifiers on the data the ML router was built from (5-fold CV for ml/embed, rules need none)
    cv = {"rules": binary_metrics(a_labels, rules_preds(a_texts).labels, rules_preds(a_texts).score)}
    p = cv_p_hard(make_tfidf, a_texts, a_labels, seed)
    cv["ml"] = binary_metrics(a_labels, ["hard" if x >= 0.5 else "easy" for x in p], p, p)
    if make_embed is not None and embed is not None:
        p = cv_p_hard(make_embed, a_texts, a_labels, seed)
        cv["embed"] = binary_metrics(a_labels, ["hard" if x >= 0.5 else "easy" for x in p], p, p)

    # bootstrap: accuracy intervals, and paired differences between classifiers
    boot = Boot({d: len(texts[d]) for d in names}, n_boot, seed)
    correct = {c: {d: np.array([a == t for a, t in zip(preds[c][d].labels, truth[d])]) for d in names} for c in clfs}
    groups = {"public": [d for d in names if d in PUBLIC], "all": names}
    groups = {g: ds for g, ds in groups.items() if ds}
    accuracy_ci: dict[str, dict[str, list[float]]] = {c: {} for c in clfs}
    macro_accuracy: dict[str, dict[str, float]] = {c: {} for c in clfs}
    for c in clfs:
        for d in names:
            accuracy_ci[c][d] = list(interval(boot.accuracy(d, correct[c][d])))
        for g, ds in groups.items():
            accuracy_ci[c][g] = list(interval(boot.macro(ds, correct[c])))
            macro_accuracy[c][g] = float(np.mean([label_metrics[d][c]["accuracy"] for d in ds]))
    paired: dict[str, dict[str, dict]] = {}
    for a, b in PAIRS:
        if a not in preds or b not in preds:
            continue
        rows: dict[str, dict] = {}
        for key, ds in [(d, [d]) for d in names] + list(groups.items()):
            diff = boot.macro(ds, correct[a]) - boot.macro(ds, correct[b])
            observed = float(np.mean([label_metrics[d][a]["accuracy"] - label_metrics[d][b]["accuracy"] for d in ds]))
            lo, hi = interval(diff)
            rows[key] = {"delta": observed, "ci": [lo, hi], "excludes_zero": bool(lo > 0 or hi < 0)}
        paired[f"{a}-{b}"] = rows

    result: dict = {
        "authored": {"n": len(authored), "easy": a_labels.count("easy"), "hard": a_labels.count("hard"), "cv": cv},
        "label_metrics": label_metrics, "accuracy_ci": accuracy_ci, "macro_accuracy": macro_accuracy, "paired": paired,
        "groups": groups,
    }

    if run_diagnostics:
        factories: dict[str, Callable[[], TextModel]] = {"tfidf": make_tfidf}
        if make_embed is not None:
            factories["embed"] = make_embed
        result["diagnostics"] = diagnostics(datasets, authored, factories, seed)

    result["decisions"] = evaluate_decisions(datasets, preds, pool=pool, policies=policies, hybrid_floor=hybrid_floor,
                                             pricing=pricing, profiles=profiles)
    if latency_fns:
        sample = [t for d in names for t in texts[d][:100]][:200]
        result["overhead_us_per_query"] = {name: round(time_per_query_us(fn, sample), 1) for name, fn in latency_fns.items()}
    return result


def diagnostics(datasets: dict[str, list[Item]], authored: list[Item], factories: dict[str, Callable[[], TextModel]],
                seed: int) -> dict:
    """For each dataset and each trainable classifier: trained on the authored queries only, trained on the authored
    queries plus every OTHER dataset (leave-one-dataset-out), and cross-validated inside the dataset itself."""
    out: dict[str, dict] = {}
    a_texts, a_labels = [i.text for i in authored], [i.label for i in authored]
    for d, items in datasets.items():
        texts, labels = [i.text for i in items], [i.label for i in items]
        others = [i for k, its in datasets.items() if k != d for i in its]
        mix_texts, mix_labels = a_texts + [i.text for i in others], a_labels + [i.label for i in others]
        out[d] = {}
        for name, make in factories.items():
            def summary(p: np.ndarray) -> dict:
                m = binary_metrics(labels, ["hard" if x >= 0.5 else "easy" for x in p], p)
                return {"accuracy": m["accuracy"], "auc": m["auc"], "predicted_hard_share": m["predicted_hard_share"]}

            out[d][name] = {
                "authored_only": summary(make().fit(a_texts, a_labels).p_hard(texts)),
                "leave_one_dataset_out": summary(make().fit(mix_texts, mix_labels).p_hard(texts)) if others else None,
                "in_domain_cv": summary(cv_p_hard(make, texts, labels, seed)),
            }
    return out


def with_metadata(res: dict, datasets: dict[str, list[Item]], provenance: dict[str, dict], params: dict) -> dict:
    """Add what the report needs to describe the run: parameters, dataset descriptions and sizes, date, library versions."""
    res["params"] = params
    res["datasets"] = {d: {**DATASET_INFO[d], "easy": sum(i.label == "easy" for i in its), "hard": sum(i.label == "hard" for i in its),
                           "provenance": provenance.get(d)} for d, its in datasets.items()}
    res["generated_at"] = time.strftime("%Y-%m-%d")
    res["environment"] = {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "numpy": np.__version__}
    return res


# ---- report ---------------------------------------------------------------------------------------------------
def _pct(x: float | None, digits: int = 1) -> str:
    return "-" if x is None else f"{100 * x:.{digits}f}%"


def _num(x: float | None, digits: int = 3) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def _acc(m: float, ci: Sequence[float]) -> str:
    return f"{100 * m:.1f}% ({100 * ci[0]:.0f}-{100 * ci[1]:.0f})"


def _delta(row: dict) -> str:
    lo, hi = row["ci"]
    return f"{100 * row['delta']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]" + (" *" if row["excludes_zero"] else "")


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers), *["| " + " | ".join(r) + " |" for r in rows], ""]


def _policy_label(key: str) -> str:
    return "tiered engine" if key == "tiered" else f"scored/{key}"


def merge_identical_policies(macro_policies: dict[str, dict]) -> list[tuple[str, dict]]:
    """Policies that decided every query the same way have identical numbers: show them once, under all their names."""
    merged: list[tuple[list[str], dict]] = []
    for key, by_clf in macro_policies.items():
        for names, other in merged:
            if other == by_clf:
                names.append(key)
                break
        else:
            merged.append(([key], by_clf))
    return [(" = ".join(_policy_label(k) for k in names), by_clf) for names, by_clf in merged]


def headline(res: dict) -> list[str]:
    """The few numbers everything else elaborates on, stated without interpretation."""
    acc, groups = res["macro_accuracy"], res["groups"]
    clfs = list(acc)
    lines = []
    cv = res["authored"]["cv"]
    if "ml" in cv:
        lines.append(f"Data like what the ML router was built from (authored queries, cross-validated): "
                     f"ml {_pct(cv['ml']['accuracy'])} vs rules {_pct(cv['rules']['accuracy'])}.")
    if "public" in groups:
        lines.append("Public benchmarks, macro-average accuracy (chance = 50%): "
                     + ", ".join(f"{c} {_pct(acc[c]['public'])}" for c in clfs) + ".")
        row = res["paired"].get("ml-rules", {}).get("public")
        if row:
            verdict = "the interval excludes 0" if row["excludes_zero"] else "the interval includes 0, so no reliable difference"
            lines.append(f"ml minus rules on the public benchmarks: {_delta(row)} points ({verdict}).")
    if "workload" in res["label_metrics"]:
        w = res["label_metrics"]["workload"]
        lines.append("Phase-4 workload (source-derived labels): " + ", ".join(f"{c} {_pct(w[c]['accuracy'])}" for c in clfs) + ".")
    dec = res["decisions"]["macro"]
    default = dec["policies"].get("balanced") or next(iter(dec["policies"].values()))
    lines.append("Routing decisions under the default policy (balanced), averaged over the datasets: hard queries sent to the "
                 "cheap model: " + ", ".join(f"{c} {_pct(m['under_routed'])}" for c, m in default.items())
                 + f" (always-cheap {_pct(dec['baselines']['always_cheap']['under_routed'])}, oracle 0.0%); easy queries sent to the "
                 "strong model: " + ", ".join(f"{c} {_pct(m['over_routed'])}" for c, m in default.items())
                 + f" (always-strong {_pct(dec['baselines']['always_strong']['over_routed'])}).")
    return lines


def render_report(res: dict) -> str:
    p, names = res["params"], list(res["datasets"])
    clfs = list(next(iter(res["label_metrics"].values())))
    lm, groups = res["label_metrics"], res["groups"]
    out = [
        "# Routing comparison: rules vs ML on unseen datasets", "",
        f"Generated {res['generated_at']} (seed {p['seed']}, {p['n_per_class']} queries per class per dataset, "
        f"{p['bootstrap']} bootstrap resamples).", "",
        "> **Read this first.** The labels below are proxies for \"needs a stronger model\", taken from public difficulty "
        "annotations. No model answered these queries, so nothing here measures answer quality (Phase 11 does that). "
        "The ML router was trained on 211 authored queries and has never seen any of these datasets.", "",
        "## Datasets", "",
    ]
    out += _table(["Dataset", "Source", "How easy / hard is decided", "Label strength", "Easy", "Hard"], [
        [d, info["title"], info["label_rule"], info["strength"], str(info["easy"]), str(info["hard"])]
        for d, info in res["datasets"].items()])
    out += ["Classifiers:", "", *[f"- **{c}**: {CLASSIFIER_INFO[c]}" for c in clfs], ""]
    out += ["## Headline numbers", "", *[f"- {line}" for line in headline(res)], ""]

    out += ["## 1. Accuracy by dataset", "",
            "Cells show accuracy (95% bootstrap interval). Classes are balanced per dataset, so 50% is chance. "
            "`seen` is the authored data itself (5-fold cross-validation for ml and embed): what the ML router looks like "
            "when tested on the kind of data it was built from.", ""]
    rows = [[f"seen: authored ({res['authored']['n']} queries)",
             *[_pct(res["authored"]["cv"][c]["accuracy"]) if c in res["authored"]["cv"] else "-" for c in clfs]]]
    for d in names:
        rows.append([d, *[_acc(lm[d][c]["accuracy"], res["accuracy_ci"][c][d]) for c in clfs]])
    for g, ds in groups.items():
        label = "macro average: " + ("public benchmarks (" + ", ".join(ds) + ")" if g == "public" else "all datasets")
        rows.append([f"**{label}**", *[_acc(res["macro_accuracy"][c][g], res["accuracy_ci"][c][g]) for c in clfs]])
    out += _table(["Dataset", *clfs], rows)

    out += ["### Detail (hard = the positive class)", ""]
    rows = []
    for d in names:
        for c in clfs:
            m = lm[d][c]
            rows.append([d, c, _pct(m["recall_hard"]), _pct(m["precision_hard"]), _num(m["f1_hard"]), _num(m["auc"]),
                         _num(m["brier"]), _pct(m["predicted_hard_share"], 0)])
    out += _table(["Dataset", "Classifier", "Recall (hard)", "Precision (hard)", "F1 (hard)", "AUC", "Brier", "Predicted hard"], rows)
    out += ["AUC does not depend on the decision threshold (0.5 = chance); rules use their additive score. Brier is the mean "
            "squared error of P(hard) (lower is better; always saying 0.5 scores 0.25). Predicted hard = share of queries "
            "called hard; the true share is 50% except in the workload.", ""]

    out += ["## 2. Is one classifier better? (paired bootstrap)", "",
            "Accuracy of the first classifier minus the second, in percentage points, with a 95% interval from resampling "
            "the same queries for both. `*` = the interval excludes zero.", ""]
    keys = [*names, *groups]
    rows = [[pair.replace("-", " minus "), *[_delta(paired_rows[k]) for k in keys]] for pair, paired_rows in res["paired"].items()]
    out += _table(["Comparison", *[("macro: " + k if k in groups else k) for k in keys]], rows)

    if "diagnostics" in res:
        out += ["## 3. Why: would more varied training data help?", "",
                "Accuracy (AUC) of each trainable classifier. **authored only** = as deployed. **leave one dataset out** = "
                "trained on the authored queries plus every other dataset here, tested on this one. **in-domain CV** = "
                "5-fold cross-validation inside the dataset, the best this model family can do when the data is "
                "representative. (MMLU's in-domain score is inflated: its label is decided by subject, and the text "
                "reveals the subject.)", ""]
        trained = list(next(iter(res["diagnostics"].values())))
        rows = []
        for d in names:
            for t in trained:
                x = res["diagnostics"][d][t]

                def cell(v):
                    return "-" if v is None else f"{_pct(v['accuracy'])} ({_num(v['auc'], 2)})"

                rows.append([d, t, cell(x["authored_only"]), cell(x["leave_one_dataset_out"]), cell(x["in_domain_cv"])])
        out += _table(["Dataset", "Model", "authored only", "leave one dataset out", "in-domain CV"], rows)

    dec = res["decisions"]
    cheap, strong = dec["cheap_model"], dec["strong_model"]
    out += ["## 4. Routing decisions", "",
            f"The real `ModelRouter` ran on every query with the shipped priors and no measured history (cold start). Pool: "
            f"`{cheap}` (cheap) and `{strong}` (strong). Hard queries sent to the cheap model are **under-routed** (quality "
            f"risk); easy queries sent to the strong model are **over-routed** (wasted spend). Cost is simulated: list "
            f"prices x typical token counts from `config/model_profiles.yaml` for the query's true difficulty. It is only "
            f"as good as those priors.", "",
            "### Policies, averaged over the datasets (each dataset counts equally)", ""]
    rows = []
    for label, by_clf in merge_identical_policies(dec["macro"]["policies"]):
        for c, m in by_clf.items():
            rows.append([label, c, _pct(m["under_routed"]), _pct(m["over_routed"]),
                         _pct(m["tier_accuracy"]), f"${m['cost_per_1k_usd']:.3f}"])
    for b, m in dec["macro"]["baselines"].items():
        rows.append(["baseline", b.replace("_", " "), _pct(m["under_routed"]), _pct(m["over_routed"]), _pct(m["tier_accuracy"]),
                     f"${m['cost_per_1k_usd']:.3f}"])
    out += _table(["Engine / policy", "Classifier", "Hard -> cheap", "Easy -> strong", "Right tier", "Cost per 1k requests"], rows)

    out += ["### Per dataset (scored / balanced, the shipped default)", ""]
    rows = []
    for d in names:
        pd_ = dec["per_dataset"][d]
        strong_cost = pd_["baselines"]["always_strong"]["cost_per_1k_usd"]
        for c, m in pd_["policies"]["balanced"].items():
            rows.append([d, c, _pct(m["under_routed"]), _pct(m["over_routed"]), _pct(m["tier_accuracy"]),
                         f"${m['cost_per_1k_usd']:.3f}", _pct(1 - m["cost_per_1k_usd"] / strong_cost) if strong_cost else "-"])
        for b in ("always_cheap", "always_strong", "oracle"):
            m = pd_["baselines"][b]
            rows.append([d, f"*{b.replace('_', ' ')}*", _pct(m["under_routed"]), _pct(m["over_routed"]), _pct(m["tier_accuracy"]),
                         f"${m['cost_per_1k_usd']:.3f}", _pct(1 - m["cost_per_1k_usd"] / strong_cost) if strong_cost else "-"])
    out += _table(["Dataset", "Router", "Hard -> cheap", "Easy -> strong", "Right tier", "Cost / 1k", "Saved vs always-strong"], rows)

    if "overhead_us_per_query" in res:
        oh = res["overhead_us_per_query"]
        out += ["## 5. Classifier overhead", "",
                "Single query, one thread: " + ", ".join(f"{k} {v / 1000:.2f} ms" if v >= 1000 else f"{k} {v:.0f} us" for k, v in oh.items())
                + ". The semantic cache already embeds every query, so an embedding classifier could reuse that vector.", ""]

    out += ["## Limits", "",
            "- Labels are proxies; a hard ARC question or MATH level-5 problem is not guaranteed to need the strong model, "
            "and an easy one is not guaranteed to be safe on the cheap model.",
            "- 211 authored training queries is small, and written by the same author as their labels. Treat the ML router "
            "as a prototype, not a measured production classifier.",
            "- The workload's labels come from its sources (QQP / GSM8K / MBPP) and its prompts carry strong surface cues "
            "(\"think step by step\", \"write a function\"), so rules do well there by construction.",
            "- Decision costs use the priors in `config/model_profiles.yaml`; quality is not simulated at all.",
            f"- Intervals are bootstrap percentile intervals over queries ({p['bootstrap']} resamples); they do not include "
            "the uncertainty of the sampling seed or of the label proxy itself.", ""]
    return "\n".join(out)


# ---- entry point --------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--datasets", default="arc,math,mmlu,workload")
    ap.add_argument("--n-per-class", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--hybrid-floor", type=float, default=HYBRID_FLOOR)
    ap.add_argument("--pool", default=",".join(DEFAULT_POOL), help="comma-separated models from config/pricing.yaml")
    ap.add_argument("--no-embeddings", action="store_true")
    ap.add_argument("--no-diagnostics", action="store_true")
    ap.add_argument("--render-only", action="store_true", help="rebuild compare_report.md from an existing compare.json")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--pricing", type=Path, default=Path("config/pricing.yaml"))
    ap.add_argument("--profiles", type=Path, default=Path("config/model_profiles.yaml"))
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if a.render_only:
        report = render_report(json.loads((a.out_dir / "compare.json").read_text(encoding="utf-8")))
        (a.out_dir / "compare_report.md").write_text(report, encoding="utf-8")
        print(report)
        return

    pricing = load_pricing(a.pricing)
    profiles = load_profiles(a.profiles, pricing)
    authored = load_authored()
    wanted = [n.strip() for n in a.datasets.split(",") if n.strip()]
    unknown = sorted(set(wanted) - set(DATASET_INFO))
    if unknown:
        raise SystemExit(f"unknown dataset(s) {unknown}; choose from {sorted(DATASET_INFO)}")
    datasets, provenance = load_public(wanted, a.n_per_class, a.seed, [i.text for i in authored])
    if not datasets:
        raise SystemExit("no dataset could be loaded")

    artifact = Path("router/artifacts/router.joblib")
    ml: TextModel = DeployedModel(artifact) if artifact.exists() else TfidfModel().fit([i.text for i in authored], [i.label for i in authored])
    embed = make_embed = None
    embedder: Embedder | None = None
    if not a.no_embeddings:
        try:
            embedder = Embedder()
            make_embed = lambda: EmbedModel(embedder, a.seed)  # noqa: E731
            embed = make_embed().fit([i.text for i in authored], [i.label for i in authored])
        except Exception as exc:   # no model download possible: carry on without the experiment
            print(f"note: embedding classifier skipped ({type(exc).__name__}: {exc})", file=sys.stderr)
            embed = make_embed = embedder = None

    latency_fns: dict[str, Callable[[str], object]] = {
        "rules": classify_rules, "ml": lambda t: ml.p_hard([t])}
    if embedder is not None and embed is not None:
        latency_fns["embed"] = lambda t: embed.model.predict_proba(embedder.encode_uncached([t]))

    res = analyze(datasets, authored, ml=ml, embed=embed, make_tfidf=lambda: TfidfModel(a.seed), make_embed=make_embed,
                  pricing=pricing, profiles=profiles, pool=[m.strip() for m in a.pool.split(",")], hybrid_floor=a.hybrid_floor,
                  n_boot=a.bootstrap, seed=a.seed, run_diagnostics=not a.no_diagnostics, latency_fns=latency_fns)
    with_metadata(res, datasets, provenance, {
        "seed": a.seed, "n_per_class": a.n_per_class, "bootstrap": a.bootstrap, "hybrid_floor": a.hybrid_floor,
        "pool": a.pool, "policies": list(POLICIES), "ml_artifact": str(artifact) if artifact.exists() else "retrained"})

    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "compare.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    report = render_report(res)
    (a.out_dir / "compare_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
