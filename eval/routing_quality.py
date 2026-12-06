"""Does routing to cheaper models cost answer quality? A paired comparison on answers that already exist (no new model calls
unless you ask for a judge).

    python -m eval.routing_quality --raw eval/reports/real_trial/raw                       # graders already on disk
    python -m eval.routing_quality --raw ... --judge-model gemini-3.5-flash-lite          # also judge what is still ungraded

For every question answered by the baseline mode (always the strong model) AND by a routed mode, both answers are graded and
compared pairwise. A grade is "adequate" or not, taken from the best grader available for that answer:
    human labels (eval.human_review)  >  exact match against a numeric reference (GSM8K style)  >  an LLM judge
and the report says which grader decided how many answers, because they are not equally trustworthy. Only pairs where routing
actually chose a different model are compared: for the rest the two answers differ by sampling noise alone.

What this can and cannot say: it measures the quality cost on THIS sample with intervals that show how little a few dozen
items tell; it does not change any routing prior (it prints a suggestion you may act on) and it is only as good as its graders.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

from app.quality.judge import Judge, JudgeBudget, VerdictCache
from app.quality.stats import paired_proportion_ci, sign_test, wilson_interval
from eval import human_review as H
from eval.benchmark import gsm_correct

MIN_PRIOR_CHECK = 10          # graded answers per (model, complexity) before a prior is compared with the measurement
OUT_DIR = Path("eval/reports/routing_quality")


def numeric(reference) -> bool:
    try:
        float(str(reference).replace(",", ""))
        return True
    except ValueError:
        return False


def load_runs(raw_dir: Path) -> dict[str, dict[str, dict]]:
    """mode -> item id -> record: answers a model wrote (successful cache misses) in the cold phase."""
    runs: dict[str, dict[str, dict]] = defaultdict(dict)
    for path in sorted(Path(raw_dir).glob("*_cold.jsonl")):
        for r in H.read_jsonl(path):
            if r.get("status") == 200 and r.get("answer") and r.get("cache", "MISS") == "MISS":
                runs[r["mode"]][r["item_id"]] = r
    return dict(runs)


def complexity_of(record: dict) -> str:
    """The class the gateway's own classifier gave the question ("rules:hard:auto" -> hard), the one routing priors are keyed by."""
    parts = str(record.get("routing", "")).split(":")
    return parts[1] if len(parts) >= 2 and parts[1] in ("easy", "hard") else "n/a"


class Grader:
    """Decides whether an answer is adequate, remembering which kind of evidence decided."""

    def __init__(self, workload: dict[str, dict], consensus: dict[str, dict], judged: dict[str, dict[str, dict | None]], at: float):
        self.workload, self.consensus, self.judged, self.at = workload, consensus, judged, at

    def question(self, item_id: str) -> str | None:
        w = self.workload.get(item_id)
        return w["messages"][0]["content"] if w and len(w["messages"]) == 1 and w["messages"][0]["role"] == "user" else None

    def grade(self, item_id: str, answer: str) -> tuple[bool, str] | None:
        q = self.question(item_id)
        if q is None:
            return None                                   # follow-ups and system prompts cannot be graded out of context
        iid = H.item_id(q, answer)
        if iid in self.consensus:
            return H.is_adequate(self.consensus[iid], self.at), "human"
        ref = self.workload[item_id].get("reference")
        if ref and numeric(ref):
            return gsm_correct(answer, str(ref).replace(",", "")), "exact"
        for scores in self.judged.values():               # the first judge that scored it (--judge restricts which are loaded)
            if scores.get(iid):
                return H.is_adequate(scores[iid], self.at), "judge"
        return None

    def needs_judge(self, item_id: str, answer: str) -> dict | None:
        q = self.question(item_id)
        if q is None or self.grade(item_id, answer) is not None:
            return None
        ref = self.workload[item_id].get("reference")
        return {"id": H.item_id(q, answer), "question": q, "answer": answer, "reference": ref or None}


def rate(k: int, n: int) -> dict:
    lo, hi = wilson_interval(k, n)
    return {"adequate": k, "graded": n, "rate": round(k / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)]}


def analyse(runs: dict, grader: Grader, baseline_mode: str, routed_mode: str, priors=None) -> dict:
    base, routed = runs.get(baseline_mode, {}), runs.get(routed_mode, {})
    ids = sorted(set(base) & set(routed))
    differing = [i for i in ids if routed[i]["model"] != base[i]["model"]]
    graded, kinds = {}, defaultdict(int)
    for mode, recs in ((baseline_mode, base), (routed_mode, routed)):
        for i in ids:
            g = grader.grade(i, recs[i]["answer"])
            graded[(mode, i)] = g
            kinds[g[1] if g else "ungraded"] += 1
    pairs = [(i, graded[(baseline_mode, i)][0], graded[(routed_mode, i)][0]) for i in differing
             if graded[(baseline_mode, i)] and graded[(routed_mode, i)]]
    b_ok, r_ok = [int(p[1]) for p in pairs], [int(p[2]) for p in pairs]
    reg = [p[0] for p in pairs if p[1] and not p[2]]
    imp = [p[0] for p in pairs if p[2] and not p[1]]
    paired = {"pairs_graded": len(pairs), "both_adequate": sum(1 for p in pairs if p[1] and p[2]), "regressions": len(reg),
              "improvements": len(imp), "neither": sum(1 for p in pairs if not p[1] and not p[2]),
              "baseline": rate(sum(b_ok), len(pairs)), "routed": rate(sum(r_ok), len(pairs)),
              "regression_items": reg, "sign_test_p": round(sign_test(len(reg), len(imp)), 4)}
    ci = paired_proportion_ci([bool(x) for x in r_ok], [bool(x) for x in b_ok]) if pairs else None
    paired["adequacy_change"] = None if ci is None else {"estimate": round(ci[0], 4), "ci95": [round(ci[1], 4), round(ci[2], 4)]}
    base_cost = sum(base[i].get("cost_usd", 0.0) for i in differing)
    routed_cost = sum(routed[i].get("cost_usd", 0.0) for i in differing)
    cost = {"items": len(differing), "baseline_usd": round(base_cost, 6), "routed_usd": round(routed_cost, 6),
            "saved_pct": round(100 * (base_cost - routed_cost) / base_cost, 1) if base_cost else None,
            "simulated": any(base[i].get("simulated") or routed[i].get("simulated") for i in differing)}
    cells: dict[tuple, list[bool]] = defaultdict(list)
    for i in ids:
        g = graded[(routed_mode, i)]
        if g:
            cells[(routed[i]["model"], complexity_of(routed[i]))].append(g[0])
    by_cell = []
    for (model, comp), oks in sorted(cells.items()):
        cell = {"model": model, "complexity": comp, **rate(sum(oks), len(oks))}
        if priors is not None and comp in ("easy", "hard") and priors.has(model):
            prior = priors.prior(model, comp).quality
            lo, hi = cell["ci95"]
            cell["prior"] = prior
            cell["verdict"] = ("too few graded answers to compare" if len(oks) < MIN_PRIOR_CHECK else
                               "prior looks too optimistic" if prior > hi else "prior looks too pessimistic" if prior < lo else "consistent with the prior")
        by_cell.append(cell)
    notes = []
    if not pairs:
        notes.append("No pair could be graded: nothing is known about the quality cost of routing here. Add a grader (a judge model or human labels).")
    elif len(pairs) < 30:
        notes.append(f"Only {len(pairs)} graded pairs: the interval on the adequacy change is wide; treat this as a smoke test, not a measurement.")
    if cost["saved_pct"] is not None and cost["saved_pct"] < 0:
        notes.append(f"The routed models cost {-cost['saved_pct']:.1f}% MORE than the baseline on these items: a cheaper tier is not always a cheaper price "
                     "(compare input and output prices in config/pricing.yaml), so routing saved nothing here whatever it did to quality.")
    if kinds.get("judge") and not kinds.get("human"):
        notes.append("Judged by an LLM and not checked against human labels: the judge's own error (and any preference for its own model family) is in these numbers.")
    return {"baseline_mode": baseline_mode, "routed_mode": routed_mode, "items_in_both_modes": len(ids), "routed_to_a_different_model": len(differing),
            "graded_by": dict(kinds), "paired": paired, "cost": cost, "routed_model_quality": by_cell, "notes": notes}


def render(r: dict) -> str:
    p, c = r["paired"], r["cost"]

    def fmt(d):
        return "n/a" if d["rate"] is None else f"{d['rate']:.0%} ({d['adequate']}/{d['graded']}, 95% CI {d['ci95'][0]:.0%}-{d['ci95'][1]:.0%})"

    lines = [f"Routing quality: {r['routed_mode']} vs {r['baseline_mode']}",
             f"{r['items_in_both_modes']} questions answered in both modes; routing chose a different model for {r['routed_to_a_different_model']}.",
             "answers graded by: " + (", ".join(f"{k} {v}" for k, v in sorted(r["graded_by"].items())) or "nobody"),
             f"on the {p['pairs_graded']} graded pairs where the model differed:",
             f"  baseline adequate   {fmt(p['baseline'])}", f"  routed adequate     {fmt(p['routed'])}"]
    if p["adequacy_change"]:
        a = p["adequacy_change"]
        lines.append(f"  change              {a['estimate']:+.0%} (95% CI {a['ci95'][0]:+.0%} to {a['ci95'][1]:+.0%}); "
                     f"{p['regressions']} regressions, {p['improvements']} improvements, sign test p = {p['sign_test_p']}")
    if c["saved_pct"] is not None:
        verdict = f"{c['saved_pct']:.1f}% saved" if c["saved_pct"] >= 0 else f"{-c['saved_pct']:.1f}% MORE expensive, nothing saved"
        lines.append(f"  cost on those items {c['baseline_usd']:.6f} -> {c['routed_usd']:.6f} USD ({verdict}{', simulated' if c['simulated'] else ''})")
    if p["regression_items"]:
        lines.append("  regressions (look at these): " + ", ".join(p["regression_items"][:20]))
    if r["routed_model_quality"]:
        lines.append("measured adequacy of the routed answers, per model and the class the router gave the question:")
        for cell in r["routed_model_quality"]:
            extra = f"   prior {cell['prior']:.2f}: {cell['verdict']}" if "prior" in cell else ""
            lines.append(f"  {cell['model']:<26s} {cell['complexity']:<5s} {fmt(cell)}{extra}")
    lines += [""] + [f"NOTE: {n}" for n in r["notes"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=H.DEFAULT_RAW, help="benchmark raw folder holding <mode>_cold.jsonl files")
    ap.add_argument("--baseline", default="baseline")
    ap.add_argument("--routed", default="router_only")
    ap.add_argument("--workload", type=Path, default=H.WORKLOAD)
    ap.add_argument("--human-dir", type=Path, default=H.HUMAN_DIR, help="where human labels and judged-*.jsonl live")
    ap.add_argument("--judge", help="only use this judge's existing scores (model name)")
    ap.add_argument("--judge-model", help="judge the answers that are still ungraded with this model (spends its provider's tokens)")
    ap.add_argument("--budget-tokens", type=int, default=100_000)
    ap.add_argument("--adequate-at", type=float, default=H.ADEQUATE_AT)
    ap.add_argument("--profiles", default="config/model_profiles.yaml", help="model priors to compare with ('' to skip)")
    ap.add_argument("--json", type=Path, help="write the report as JSON (default: eval/reports/routing_quality/report.json)")
    a = ap.parse_args(argv)

    runs = load_runs(a.raw)
    if a.baseline not in runs or a.routed not in runs:
        print(f"need <mode>_cold.jsonl for both {a.baseline!r} and {a.routed!r} in {a.raw} (found: {sorted(runs) or 'nothing'})")
        return 1
    workload = {w["id"]: w for w in H.read_jsonl(a.workload)}
    judged = H.load_judged(a.human_dir, a.judge)
    grader = Grader(workload, H.consensus(H.read_jsonl(a.human_dir / "labels.jsonl")), judged, a.adequate_at)

    if a.judge_model:
        from app.config import load_pricing, load_settings
        from app.providers import build_providers
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        pricing = load_pricing("config/pricing.yaml")
        provider = build_providers(load_settings({}), os.environ).get(pricing.models[a.judge_model].provider) if a.judge_model in pricing.models else None
        if provider is None:
            print(f"cannot judge with {a.judge_model!r}: unknown model, or its provider has no API key in the environment")
            return 1
        both = set(runs[a.baseline]) & set(runs[a.routed])
        todo = {}
        for i in sorted(i for i in both if runs[a.routed][i]["model"] != runs[a.baseline][i]["model"]):
            for recs in (runs[a.baseline], runs[a.routed]):
                if job := grader.needs_judge(i, recs[i]["answer"]):
                    todo[job["id"]] = job
        print(f"{len(todo)} answer(s) need a judge ({a.judge_model}); at most about {len(todo) * 1500:,} tokens, budget {a.budget_tokens:,}. "
              "The questions and answers are sent to that model's provider.")
        judge = Judge(provider, a.judge_model, pricing, cache=VerdictCache(a.human_dir / ".verdicts.jsonl"), budget=JudgeBudget(a.budget_tokens),
                      give_up_over_s=120.0)
        stats = asyncio.run(H.run_judge(list(todo.values()), judge, H.judged_path(a.human_dir, a.judge_model)))
        print(json.dumps(stats))
        judged = H.load_judged(a.human_dir, a.judge)
        grader.judged = judged

    priors = None
    if a.profiles:
        from app.config import load_pricing
        from app.routing.profiles import load_profiles
        priors = load_profiles(a.profiles, load_pricing("config/pricing.yaml"))
    report = analyse(runs, grader, a.baseline, a.routed, priors)
    print(render(report))
    out = a.json or (OUT_DIR / "report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
