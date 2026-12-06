"""Regression check for the evaluation numbers: did a change make the cache, the router or reliability worse?

    python -m eval.regress run                  # replay the mock benchmark (Redis + the embedding model needed), then check it
    python -m eval.regress check                # compare eval/reports/regress_run/summary.json with the committed baseline
    python -m eval.regress update               # accept a REVIEWED run as the new baseline (copies summary.json and report.md)

The mock benchmark is deterministic (fixed workload, seed and thresholds), so a run on unchanged behaviour reproduces the
committed numbers; any difference is a behaviour change. `check` separates three things:
  * invariants that must hold on every run (no failed requests, no wrong EXACT cache hits);
  * metrics that may not get worse than the baseline by more than a stated tolerance (hit rate, cost saved, false semantic
    hits, must-miss questions served from the cache, router accuracy);
  * comparability: a run with another workload, seed, threshold or provider is "not comparable", never "pass".
An intentional change (a new threshold, a better classifier) shows up as `improved` or `REGRESSION` here; after reviewing it,
`update` records it, and that diff is what code review should look at. Exit codes: 0 pass, 1 regression, 2 not comparable.

What it does not do: judge answer quality (the mock provider has none) or touch real providers. Quality is the job of
eval.routing_quality and eval.human_review.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.quality.stats import two_proportion_test

BASELINE = Path("eval/reports/threshold_0.96/summary.json")
RUN_DIR = Path("eval/reports/regress_run")
SAME_RUN = ("items", "seed", "workload_sha", "threshold", "provider", "strong_model")


def at(*path: str) -> Callable[[dict], float | None]:
    def get(summary: dict):
        node = summary
        for key in path:
            if not isinstance(node, dict) or key not in node:
                return None
            node = node[key]
        return node
    return get


def saved_vs_baseline(mode: str) -> Callable[[dict], float | None]:
    """Share of the baseline's cost this mode avoids (cold phase)."""
    def get(summary: dict):
        base, this = at("cold", "baseline", "cost_usd")(summary), at("cold", mode, "cost_usd")(summary)
        return None if not base or this is None else 1 - this / base
    return get


def must_miss_served(phase: str, mode: str) -> Callable[[dict], float | None]:
    """Questions that must NOT be answered from the cache (adversarial near-misses...) but were."""
    def get(summary: dict):
        kinds = at(phase, mode, "by_kind")(summary)
        return None if kinds is None else sum(k.get("must_miss_but_hit", 0) for k in kinds.values())
    return get


@dataclass(frozen=True)
class Metric:
    name: str
    get: Callable[[dict], float | None]
    better: str                 # "higher" | "lower"
    tolerance: float = 0.0      # how far it may move the wrong way before that counts as a regression
    pct: bool = False


METRICS = [
    Metric("cache + router: cost saved vs baseline (cold)", saved_vs_baseline("cache_router"), "higher", 0.02, True),
    Metric("router only: cost saved vs baseline (cold)", saved_vs_baseline("router_only"), "higher", 0.02, True),
    Metric("cache only: cost saved vs baseline (cold)", saved_vs_baseline("cache_only"), "higher", 0.02, True),
    Metric("cache only: hit rate (cold)", at("cold", "cache_only", "hit_rate"), "higher", 0.02, True),
    Metric("cache only: hit rate (warm)", at("warm", "cache_only", "hit_rate"), "higher", 0.02, True),
    Metric("cache + router: hit rate (cold)", at("cold", "cache_router", "hit_rate"), "higher", 0.02, True),
    Metric("cache only: false semantic hits (cold)", at("cold", "cache_only", "false_semantic_hits"), "lower"),
    Metric("cache + router: false semantic hits (cold)", at("cold", "cache_router", "false_semantic_hits"), "lower"),
    Metric("cache only: must-miss questions served from cache (cold)", must_miss_served("cold", "cache_only"), "lower"),
    Metric("cache + router: must-miss questions served from cache (cold)", must_miss_served("cold", "cache_router"), "lower"),
    Metric("router rules: accuracy on proxy labels", at("router", "rules", "accuracy"), "higher", 0.02, True),
    Metric("router rules: hard-question recall", at("router", "rules", "recall_hard"), "higher", 0.03, True),
    Metric("router ml: accuracy on proxy labels", at("router", "ml", "accuracy"), "higher", 0.03, True),
]


def invariants(summary: dict) -> list[str]:
    """Things that must be true of every run, whatever the baseline says."""
    out = []
    for phase in ("cold", "warm"):
        for mode, m in (summary.get(phase) or {}).items():
            if m.get("errors"):
                out.append(f"{phase}/{mode}: {m['errors']} failed request(s)")
            if m.get("wrong_exact_hits"):
                out.append(f"{phase}/{mode}: {m['wrong_exact_hits']} wrong EXACT cache hit(s); an exact hit must be the same request")
    return out


def compare(base: dict, new: dict) -> dict:
    mismatched = [k for k in SAME_RUN if (base.get("meta") or {}).get(k) != (new.get("meta") or {}).get(k)]
    rows = []
    for m in METRICS:
        b, n = m.get(base), m.get(new)
        if b is None or n is None:
            rows.append({"name": m.name, "base": b, "new": n, "delta": None, "tolerance": m.tolerance, "status": "n/a", "pct": m.pct})
            continue
        delta = n - b
        worse = -delta if m.better == "higher" else delta
        status = "REGRESSION" if worse > m.tolerance + 1e-12 else "improved" if -worse > m.tolerance + 1e-12 else "ok"
        rows.append({"name": m.name, "base": b, "new": n, "delta": delta, "tolerance": m.tolerance, "status": status, "pct": m.pct})
    broken = invariants(new)
    verdict = ("not comparable" if mismatched else "regression" if broken or any(r["status"] == "REGRESSION" for r in rows) else "pass")
    fh = {}
    for key, label in (("cold", "cache + router (cold)"),):
        b_hits, n_hits = at(key, "cache_router", "semantic_hits")(base), at(key, "cache_router", "semantic_hits")(new)
        b_false, n_false = at(key, "cache_router", "false_semantic_hits")(base), at(key, "cache_router", "false_semantic_hits")(new)
        if None not in (b_hits, n_hits, b_false, n_false):
            diff, p = two_proportion_test(n_false, n_hits, b_false, b_hits)
            fh = {"label": label, "base": f"{b_false}/{b_hits}", "new": f"{n_false}/{n_hits}", "difference": round(diff, 4), "p_value": round(p, 4)}
    return {"verdict": verdict, "not_comparable": mismatched, "invariants_broken": broken, "metrics": rows, "false_hit_rate": fh}


def render(result: dict) -> str:
    def f(v, pct):
        return "n/a" if v is None else (f"{v:.1%}" if pct else f"{v:g}")

    lines = [f"REGRESSION CHECK: {result['verdict'].upper()}"]
    if result["not_comparable"]:
        lines.append("the runs differ in " + ", ".join(result["not_comparable"]) + ": they cannot be compared. Re-run with the baseline's settings "
                     "(python -m eval.regress run) or, if the new settings are intended, update the baseline.")
    for v in result["invariants_broken"]:
        lines.append(f"INVARIANT BROKEN: {v}")
    lines.append(f"{'metric':<64s} {'baseline':>9s} {'new':>9s} {'change':>9s}  status")
    for r in result["metrics"]:
        change = "" if r["delta"] is None else (f"{r['delta']:+.1%}" if r["pct"] else f"{r['delta']:+g}")
        lines.append(f"{r['name']:<64s} {f(r['base'], r['pct']):>9s} {f(r['new'], r['pct']):>9s} {change:>9s}  {r['status']}"
                     + (f" (tolerance {r['tolerance']:.0%})" if r["status"] == "REGRESSION" and r["pct"] else ""))
    fh = result["false_hit_rate"]
    if fh:
        lines.append(f"false semantic hits, {fh['label']}: baseline {fh['base']} -> new {fh['new']} (two-proportion p = {fh['p_value']}; "
                     "with so few semantic hits this is context, not a test)")
    if result["verdict"] == "pass" and any(r["status"] == "improved" for r in result["metrics"]):
        lines.append("Some numbers improved: after reviewing why, `python -m eval.regress update` records the new baseline.")
    return "\n".join(lines)


def load(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot read {path}: {exc}")


def cmd_check(a) -> int:
    result = compare(load(a.baseline), load(a.new))
    print(render(result))
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return {"pass": 0, "regression": 1, "not comparable": 2}[result["verdict"]]


def cmd_run(a) -> int:
    meta = load(a.baseline).get("meta", {})
    a.out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "eval.benchmark", "--provider", "mock", "--threshold", str(meta.get("threshold", 0.96)),
           "--seed", str(meta.get("seed", 7)), "--skip-sweep", "--out-dir", str(a.out_dir)]
    print("replaying the mock benchmark:", " ".join(cmd))
    code = subprocess.run(cmd).returncode
    if code != 0:
        print(f"the benchmark failed (exit {code}); is Redis up (docker compose up -d redis)?")
        return 3
    a.new = a.out_dir / "summary.json"
    return cmd_check(a)


def cmd_update(a) -> int:
    new = load(a.new)
    broken = invariants(new)
    if broken and not a.force:
        print("refusing to record a run that breaks an invariant:\n  " + "\n  ".join(broken) + "\n(--force overrides, but fix the cause first)")
        return 1
    a.baseline.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.new, a.baseline)
    report = Path(a.new).with_name("report.md")
    if report.exists():
        shutil.copyfile(report, a.baseline.with_name("report.md"))
    print(f"baseline updated: {a.baseline} (and report.md). Commit it together with the change that caused it, and say why in the message.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", type=Path, default=BASELINE)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="compare a run with the baseline")
    c.add_argument("--new", type=Path, default=RUN_DIR / "summary.json")
    c.add_argument("--json", type=Path)
    r = sub.add_parser("run", help="replay the mock benchmark with the baseline's settings, then check")
    r.add_argument("--out-dir", type=Path, default=RUN_DIR)
    r.add_argument("--json", type=Path)
    u = sub.add_parser("update", help="record a reviewed run as the new baseline")
    u.add_argument("--new", type=Path, default=RUN_DIR / "summary.json")
    u.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    return {"check": cmd_check, "run": cmd_run, "update": cmd_update}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
