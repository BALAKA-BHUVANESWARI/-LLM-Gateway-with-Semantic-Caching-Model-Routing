"""Does the cache-hit verifier pay for itself? An offline measurement on labelled question pairs: no gateway, no provider calls.

    python -m eval.verifier_eval                  # the handwritten pairs (adversarial.jsonl + verifier_pairs.jsonl)
    python -m eval.verifier_eval --qqp 200        # plus 200 duplicate and 200 non-duplicate QQP pairs, reported apart (see below)

For every labelled pair it takes the MiniLM cosine similarity (what the cache sees) and the verifier's probability that the two questions
ask the same thing. At a cosine threshold t a pair is a CANDIDATE when its cosine is at least t and the lexical guards (numbers, negation,
code) agree: exactly the pairs the gateway serves from the semantic cache when no verifier is on. The verifier keeps the candidates whose
probability reaches its threshold. Per cosine threshold the report gives
    equivalent hits lost    equivalent candidates the verifier turns away (the cost: answers that could have come from the cache)
    wrong hits stopped      different candidates the verifier turns away (the benefit: wrong answers it does not serve)
with 95% Wilson intervals, the same two numbers across verifier thresholds, and what one check costs in milliseconds.

What this cannot tell you (the report repeats it):
  * the pairs are paraphrases and near misses chosen to be close, not a sample of real traffic; the rates describe the verifier on hard
    pairs, not the share of live requests it would change;
  * the labels are the assistant's own judgement, not reviewed by a human;
  * the default verifier model was trained on Quora Question Pairs, so QQP pairs flatter it. They are reported in their own section and
    must not be used to pick a threshold;
  * a threshold picked by reading this report is tuned on these pairs: confirm it on pairs you have not looked at.

Nothing is downloaded: the run is offline unless --allow-download is given (the verifier model is about 330 MB from huggingface.co).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Awaitable, Callable

import numpy as np

from app.cache.policy import guard_signature, normalize_text
from app.quality.stats import wilson_interval

DATA_DIR = Path("eval/datasets")
DEFAULT_PAIRS = (DATA_DIR / "adversarial.jsonl", DATA_DIR / "verifier_pairs.jsonl")
OUT_DIR = Path("eval/reports/verifier")
COSINES = (0.80, 0.86, 0.92, 0.96)
CURVE = tuple(round(i / 10, 1) for i in range(1, 10))
FEW = 50            # fewer equivalent (or different) candidates than this and the intervals say little

Score = Callable[[str, str], Awaitable[float]]


def rate(k: int, n: int) -> dict:
    lo, hi = wilson_interval(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)]}


# ------------------------------------------------------------------------------------------------ pairs
def load_pairs(paths) -> list[dict]:
    """JSONL lines {a, b, equivalent, category}: `a` is the cached question, `b` the new one. A malformed or repeated pair stops the run."""
    pairs, seen = [], set()
    for path in paths:
        for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            p, where = json.loads(line), f"{path}:{number}"
            if not all(isinstance(p.get(k), str) and p[k].strip() for k in ("a", "b")):
                raise ValueError(f"{where}: a and b must be non-empty strings")
            if not isinstance(p.get("equivalent"), bool):
                raise ValueError(f"{where}: equivalent must be true or false")
            if p["a"] == p["b"] or (p["a"], p["b"]) in seen or (p["b"], p["a"]) in seen:
                raise ValueError(f"{where}: this pair is identical or already listed")
            seen.add((p["a"], p["b"]))
            pairs.append({"a": p["a"], "b": p["b"], "equivalent": p["equivalent"],
                          "category": str(p.get("category") or "uncategorised"), "origin": Path(path).stem})
    return pairs


def qqp_pairs(n_each: int, seed: int) -> list[dict]:
    """QQP validation pairs from the local dataset cache, at the revision the workload manifest pins."""
    from eval import sweep
    from eval.build_dataset import _download

    revision = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))["sources"]["qqp"]["revision"]
    rows, _ = _download("nyu-mll/glue", "qqp/validation-00000-of-00001.parquet", revision)
    return [{**p, "category": "qqp_duplicate" if p["equivalent"] else "qqp_not_duplicate", "origin": "qqp"}
            for p in sweep.sample_qqp_pairs(rows, n_each, seed)]


def cosines_for(pairs: list[dict], embed) -> list[float]:
    """Cosine similarity of the two questions of every pair. `embed(texts)` returns one unit-length vector per text."""
    vecs = np.asarray(embed([p["a"] for p in pairs] + [p["b"] for p in pairs]), dtype=float)
    return [float(vecs[i] @ vecs[len(pairs) + i]) for i in range(len(pairs))]


# ------------------------------------------------------------------------------------------------ the verifier
async def score_pairs(score: Score, pairs: list[dict]) -> tuple[list[float], list[float], int]:
    """(scores, seconds per check, number of pairs that could not be scored). The new question goes first and the cached one second, as in the
    gateway. A pair the verifier cannot score gets NaN, which counts as a rejection (the gateway treats an error as a miss)."""
    if pairs:
        try:
            await score(pairs[0]["b"], pairs[0]["a"])      # warm-up: the first call pays for the model's start-up, not for a check
        except Exception:
            pass
    scores, seconds, failures = [], [], 0
    for p in pairs:
        t0 = time.perf_counter()
        try:
            value = await score(p["b"], p["a"])
        except Exception:
            value = float("nan")
            failures += 1
        seconds.append(time.perf_counter() - t0)
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        scores.append(float(value) if ok else float("nan"))
    return scores, seconds, failures


def latency_ms(seconds: list[float]) -> dict:
    if not seconds:
        return {"checks": 0}
    ms = sorted(s * 1000 for s in seconds)
    pick = lambda q: ms[min(len(ms) - 1, math.ceil(q * len(ms)) - 1)]       # noqa: E731
    return {"checks": len(ms), "mean": round(sum(ms) / len(ms), 2), "p50": round(pick(0.5), 2), "p95": round(pick(0.95), 2),
            "max": round(ms[-1], 2)}


# ------------------------------------------------------------------------------------------------ the measurement
def evaluate(pairs: list[dict], cosines: list[float], scores: list[float], *, verifier_threshold: float, cosine_thresholds=COSINES,
             curve_thresholds=CURVE, curve_cosine: float | None = None, guards: bool = True) -> dict:
    if not len(pairs) == len(cosines) == len(scores):
        raise ValueError("pairs, cosines and scores must have the same length")
    curve_cosine = min(cosine_thresholds) if curve_cosine is None else curve_cosine
    agree = [(not guards) or guard_signature(normalize_text(p["a"])) == guard_signature(normalize_text(p["b"])) for p in pairs]

    def passes(i: int, threshold: float) -> bool:
        return scores[i] >= threshold          # NaN is never >= anything: a score that is not a number is a rejection

    def cell(cosine: float, threshold: float) -> dict:
        cand = [i for i in range(len(pairs)) if agree[i] and cosines[i] >= cosine]
        same = [i for i in cand if pairs[i]["equivalent"]]
        diff = [i for i in cand if not pairs[i]["equivalent"]]
        lost = [i for i in same if not passes(i, threshold)]
        removed = [i for i in diff if not passes(i, threshold)]

        def served(correct: int, wrong: int) -> dict:
            return {"correct": correct, "false": wrong, "false_hit_rate": round(wrong / (correct + wrong), 4) if correct + wrong else None}

        return {"cosine": cosine, "candidates": len(cand), "equivalent": len(same), "different": len(diff),
                "without_verifier": served(len(same), len(diff)),
                "with_verifier": served(len(same) - len(lost), len(diff) - len(removed)),
                "lost_hits": rate(len(lost), len(same)), "wrong_hits_stopped": rate(len(removed), len(diff))}

    kinds: dict[str, dict] = {}
    for i, p in enumerate(pairs):
        k = kinds.setdefault(p["category"], {"category": p["category"], "equivalent": 0, "different": 0, "blocked_by_guards": 0,
                                             "candidates": 0, "rejected": 0, "_sum": 0.0, "_scored": 0})
        k["equivalent" if p["equivalent"] else "different"] += 1
        if not agree[i]:
            k["blocked_by_guards"] += 1
        elif cosines[i] >= curve_cosine:
            k["candidates"] += 1
            k["rejected"] += 0 if passes(i, verifier_threshold) else 1
            if scores[i] == scores[i]:
                k["_sum"] += scores[i]
                k["_scored"] += 1
    by_kind = [{**{k: v for k, v in row.items() if not k.startswith("_")},
                "mean_score": round(row["_sum"] / row["_scored"], 3) if row["_scored"] else None}
               for row in sorted(kinds.values(), key=lambda r: r["category"])]
    curve = []
    for v in curve_thresholds:
        c = cell(curve_cosine, v)
        curve.append({"verifier_threshold": v, "lost_hits": c["lost_hits"], "wrong_hits_stopped": c["wrong_hits_stopped"]})
    return {"pairs": len(pairs), "equivalent": sum(p["equivalent"] for p in pairs), "different": sum(not p["equivalent"] for p in pairs),
            "guards": guards, "verifier_threshold": verifier_threshold,
            "by_cosine": [cell(c, verifier_threshold) for c in cosine_thresholds],
            "curve_cosine": curve_cosine, "curve": curve, "by_kind": by_kind}


def notes_for(report: dict) -> list[str]:
    notes = ["The pairs are paraphrases and near misses chosen to be close, not a sample of real traffic: the rates describe the verifier "
             "on hard pairs, not the share of live requests it would change.",
             "The labels are the assistant's own judgement and no human has reviewed them.",
             "A threshold chosen by reading this report is tuned on these pairs; confirm it on pairs you have not looked at."]
    hand = report["groups"].get("handwritten")
    if hand and any(min(row["equivalent"], row["different"]) < FEW for row in hand["by_cosine"]):
        notes.append(f"Some rows have fewer than {FEW} equivalent or different candidates: their intervals are wide, read them as indications.")
    if report["scoring_failures"]:
        notes.append(f"{report['scoring_failures']} pair(s) could not be scored; they count as rejected, as the gateway treats an error as a miss.")
    if "qqp" in report["groups"]:
        notes.append("QQP section: the default verifier model was trained on Quora Question Pairs, so these numbers are optimistic. "
                     "Do not pick a threshold from them.")
    return notes


def build_report(pairs, cosines, scores, seconds, failures, *, model, revision, verifier_threshold, cosine_thresholds=COSINES, guards=True) -> dict:
    groups = {}
    for name, keep in (("handwritten", lambda p: p["origin"] != "qqp"), ("qqp", lambda p: p["origin"] == "qqp")):
        idx = [i for i, p in enumerate(pairs) if keep(p)]
        if idx:
            groups[name] = evaluate([pairs[i] for i in idx], [cosines[i] for i in idx], [scores[i] for i in idx],
                                    verifier_threshold=verifier_threshold, cosine_thresholds=cosine_thresholds, guards=guards)
    report = {"verifier": {"model": model, "revision": revision or None, "threshold": verifier_threshold},
              "cosine_thresholds": list(cosine_thresholds), "groups": groups, "latency_ms": latency_ms(seconds),
              "scoring_failures": failures,
              "pairs": [{"a": p["a"], "b": p["b"], "equivalent": p["equivalent"], "category": p["category"], "origin": p["origin"],
                         "cosine": round(c, 4), "verifier_score": None if s != s else round(s, 4)} for p, c, s in zip(pairs, cosines, scores)]}
    report["notes"] = notes_for(report)
    return report


# ------------------------------------------------------------------------------------------------ the report
def _fmt(r: dict) -> str:
    if r["rate"] is None:
        return "n/a"
    return f"{r['k']}/{r['n']} = {r['rate']:.0%} (95% CI {r['ci95'][0]:.0%} to {r['ci95'][1]:.0%})"


def render(report: dict) -> str:
    v, lat = report["verifier"], report["latency_ms"]
    out = ["# Cache-hit verifier on labelled question pairs", "",
           f"Verifier `{v['model']}` at revision `{(v['revision'] or 'newest')[:12]}`, accepting a probability of at least {v['threshold']}.",
           "A pair is a candidate when its cosine is at least the threshold and the lexical guards agree: those are the hits served without a verifier.", ""]
    for name, g in report["groups"].items():
        title = "Handwritten pairs" if name == "handwritten" else "QQP pairs (the model was trained on these: optimistic, do not tune on them)"
        out += [f"## {title}", "", f"{g['pairs']} pairs: {g['equivalent']} equivalent, {g['different']} different.", "",
                "| cosine at least | candidates | without verifier: correct / false | with verifier: correct / false | equivalent hits lost | wrong hits stopped |",
                "|---|---|---|---|---|---|"]
        for row in g["by_cosine"]:
            a, b = row["without_verifier"], row["with_verifier"]
            out.append(f"| {row['cosine']:.2f} | {row['candidates']} | {a['correct']} / {a['false']} | {b['correct']} / {b['false']} "
                       f"| {_fmt(row['lost_hits'])} | {_fmt(row['wrong_hits_stopped'])} |")
        out += ["", f"Across verifier thresholds, at cosine at least {g['curve_cosine']:.2f}:", "",
                "| verifier threshold | equivalent hits lost | wrong hits stopped |", "|---|---|---|"]
        out += [f"| {c['verifier_threshold']} | {_fmt(c['lost_hits'])} | {_fmt(c['wrong_hits_stopped'])} |" for c in g["curve"]]
        out += ["", f"By kind of pair, at cosine at least {g['curve_cosine']:.2f}:", "",
                "| kind | equivalent | different | blocked by the guards | candidates | rejected | mean score |", "|---|---|---|---|---|---|---|"]
        out += [f"| {k['category']} | {k['equivalent']} | {k['different']} | {k['blocked_by_guards']} | {k['candidates']} | {k['rejected']} "
                f"| {'n/a' if k['mean_score'] is None else k['mean_score']} |" for k in g["by_kind"]]
        out.append("")
    if lat.get("checks"):
        out += [f"One check took {lat['mean']} ms on average (median {lat['p50']}, 95th percentile {lat['p95']}, slowest {lat['max']}) "
                f"over {lat['checks']} sequential checks on this machine, after one warm-up call.", ""]
    out += ["## Read this first", ""] + [f"- {n}" for n in report["notes"]]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------ command line
def _default_embed(texts: list[str]):
    from eval import sweep

    return sweep.embed_texts(texts)


def _default_verifier(model: str, revision: str | None):
    from app.cache.verifier import CrossEncoderVerifier

    verifier = CrossEncoderVerifier(model, revision, timeout_s=120.0, concurrency=1)    # a generous limit: timeouts are not what is measured here
    verifier.load()
    return verifier


def main(argv: list[str] | None = None, *, embed=None, make_verifier=None) -> int:
    from app.config import CacheSettings

    d = CacheSettings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, nargs="+", default=list(DEFAULT_PAIRS), help="JSONL files of labelled pairs")
    ap.add_argument("--qqp", type=int, default=0, metavar="N", help="also use N duplicate and N non-duplicate QQP pairs from the local cache")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--model", default=d.verifier_model)
    ap.add_argument("--revision", default=d.verifier_revision)
    ap.add_argument("--threshold", type=float, default=d.verifier_threshold, help="the verifier's acceptance threshold (CACHE_VERIFIER_THRESHOLD)")
    ap.add_argument("--cosines", default=",".join(str(c) for c in COSINES), help="comma-separated cosine thresholds to report")
    ap.add_argument("--no-guards", action="store_true", help="ignore the lexical guards (numbers, negation, code)")
    ap.add_argument("--allow-download", action="store_true", help="let the run fetch the models from huggingface.co (about 330 MB for the verifier)")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    a = ap.parse_args(argv)

    if not 0.0 <= a.threshold <= 1.0:
        print("--threshold must be between 0 and 1")
        return 1
    if not a.allow_download:        # must be set before any Hugging Face library is imported
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        cosine_thresholds = tuple(float(c) for c in a.cosines.split(",") if c.strip())
        pairs = load_pairs(a.pairs)
        if a.qqp:
            pairs += qqp_pairs(a.qqp, a.seed)
    except (ValueError, OSError) as exc:
        print(f"cannot load the pairs: {exc}")
        return 1
    if not pairs or not cosine_thresholds:
        print("nothing to evaluate")
        return 1

    verifier = None
    try:
        verifier = (make_verifier or _default_verifier)(a.model, a.revision)
    except Exception as exc:
        print(f"the verifier model {a.model!r} is not available on this machine ({type(exc).__name__}). Nothing was downloaded."
              + ("" if a.allow_download else " Run with --allow-download to fetch it (about 330 MB from huggingface.co)."))
        return 2
    try:
        cosines = cosines_for(pairs, embed or _default_embed)
        scores, seconds, failures = asyncio.run(score_pairs(verifier.score, pairs))
    finally:
        close = getattr(verifier, "close", None)
        if close:
            close()
    report = build_report(pairs, cosines, scores, seconds, failures, model=a.model, revision=a.revision, verifier_threshold=a.threshold,
                          cosine_thresholds=cosine_thresholds, guards=not a.no_guards)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    text = render(report)
    (a.out / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"written: {a.out / 'report.md'} and {a.out / 'report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
