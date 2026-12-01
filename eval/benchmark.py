"""Run the full evaluation and write eval/reports/report.md.

    docker compose up -d redis
    python -m eval.build_dataset
    python -m eval.benchmark                              # mock provider: simulated cost/latency, no API spend
    python -m eval.benchmark --provider real --strong-model openai/gpt-oss-120b \\
        --judge-model openai/gpt-oss-120b             # real run: needs the provider key in .env / environment

Anything that cannot be measured in the chosen setup is reported as "n/a" with the reason, never filled in.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
import redis

from app.cache.embeddings import SentenceTransformerEmbedder
from app.config import load_pricing
from app.routing.rules import classify_rules
from eval import sweep as sweep_mod
from eval.replay import MODES, RunConfig, Record, run_mode, to_dicts

REPORT_DIR = Path("eval/reports")
MODE_TITLES = {"baseline": "Baseline", "cache_only": "Cache only", "router_only": "Router only", "cache_router": "Cache + router"}
NA = "n/a"


# ---------------------------------------------------------------------------------------- statistics
def percentile(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def summarize(records: list[Record]) -> dict:
    ok = [r for r in records if r.status == 200]
    lat = [r.latency_ms for r in ok]
    exact = [r for r in ok if r.cache == "HIT-EXACT"]
    sem = [r for r in ok if r.cache == "HIT-SEMANTIC"]
    miss = [r for r in ok if r.cache == "MISS"]
    by_kind: dict[str, dict] = {}
    for r in ok:
        k = by_kind.setdefault(r.kind, {"requests": 0, "exact_hits": 0, "semantic_hits": 0, "false_hits": 0,
                                        "must_miss": 0, "must_miss_but_hit": 0})
        k["requests"] += 1
        k["exact_hits"] += r.cache == "HIT-EXACT"
        k["semantic_hits"] += r.cache == "HIT-SEMANTIC"
        k["false_hits"] += r.cache.startswith("HIT") and r.wrong_hit
        k["must_miss"] += r.expect == "different"
        k["must_miss_but_hit"] += r.expect == "different" and r.cache.startswith("HIT")
    return {
        "requests": len(records), "ok": len(ok), "errors": len(records) - len(ok),
        "retries_429": sum(r.retries for r in records),
        "simulated": any(r.simulated for r in ok),
        "cost_usd": sum(r.cost_usd for r in ok),
        "input_cost_usd": sum(r.input_cost_usd for r in ok),
        "output_cost_usd": sum(r.output_cost_usd for r in ok),
        "tokens_in": sum(r.prompt_tokens for r in miss), "tokens_out": sum(r.completion_tokens for r in miss),
        "exact_hits": len(exact), "semantic_hits": len(sem), "misses": len(miss),
        "hit_rate": (len(exact) + len(sem)) / len(ok) if ok else None,
        "false_semantic_hits": sum(r.wrong_hit for r in sem),
        "false_hit_rate": sum(r.wrong_hit for r in sem) / len(sem) if sem else None,
        "wrong_exact_hits": sum(r.wrong_hit for r in exact),
        "latency_ms": {"avg": float(np.mean(lat)) if lat else None, "p50": percentile(lat, 50), "p95": percentile(lat, 95)},
        "latency_by_outcome_ms": {name: ({"n": len(rs), "avg": float(np.mean([r.latency_ms for r in rs]))} if rs else None)
                                  for name, rs in (("MISS", miss), ("HIT-EXACT", exact), ("HIT-SEMANTIC", sem))},
        "models": dict(Counter(r.model for r in ok)),
        "routing": dict(Counter(r.routing for r in ok)),
        "by_kind": by_kind,
    }


def subset_items(items: list[dict], n_firsts: int, seed: int) -> list[dict]:
    """A smaller workload that keeps its structure: n random first-appearance requests plus the repeat/paraphrase followers
    whose answer should come from one of them. 'Must miss' followers are dropped (their trap partner may not be in the subset);
    false-hit behaviour is measured offline without an LLM (see the threshold sweep and the mock run)."""
    rng = np.random.default_rng(seed)
    firsts = [i for i in items if i["phase"] == "first"]
    keep = {firsts[j]["id"] for j in rng.choice(len(firsts), size=min(n_firsts, len(firsts)), replace=False)}
    kept_groups = {i["group"] for i in firsts if i["id"] in keep}
    return [i for i in items if i["id"] in keep or (i["phase"] == "follow" and i["expect"] == "equivalent" and i["group"] in kept_groups)]


def load_raw(raw_dir: Path, mode: str, phases: tuple[str, ...]) -> dict[str, list[Record]] | None:
    files = {p: raw_dir / f"{mode}_{p}.jsonl" for p in phases}
    if not all(f.exists() for f in files.values()):
        return None
    return {p: [Record(**json.loads(l)) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()] for p, f in files.items()}


async def preflight(models: list[str], max_tokens: int, pricing, providers: dict | None = None) -> None:
    """Before spending hours on a real run, send one small request of the real size to every model that will be used.
    Aborts with the provider's own message if it is refusing requests for a long time (typically a DAILY token limit:
    the run would otherwise crawl for hours and produce mostly failures)."""
    from app.config import load_settings
    from app.errors import ProviderError
    from app.providers import build_providers
    from app.schemas.chat import ChatCompletionRequest

    providers = providers if providers is not None else build_providers(load_settings({}), {**os.environ})
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], max_tokens=max_tokens, temperature=0)
    for model in dict.fromkeys(models):
        prov = providers.get(pricing.models[model].provider)
        if prov is None:
            raise SystemExit(f"{model}: provider is not configured (API key missing in .env)")
        try:
            await prov.complete(req, model)
        except ProviderError as exc:
            if exc.kind == "rate_limit" and (exc.retry_after or 0) > 120:
                raise SystemExit(
                    f"\nPRE-FLIGHT FAILED for {model}:\n  {exc.message}\n\n"
                    f"The provider will not accept requests of this size for another {exc.retry_after / 60:.1f} minutes "
                    "(usually a DAILY token limit). A real run needs many thousands of tokens, so it would crawl for hours and mostly fail.\n"
                    "Wait, use a plan with higher limits, or run a smaller test. (--skip-preflight overrides this check.)")
            if exc.kind in ("auth", "model_unavailable", "bad_request"):
                raise SystemExit(f"\nPRE-FLIGHT FAILED for {model}: {exc.kind} (HTTP {exc.status_code}): {exc.message}")
            # other errors (short rate limits, transient 5xx) are normal: the run itself retries them


def savings_pct(baseline_cost: float, cost: float) -> float | None:
    return None if baseline_cost <= 0 else 100 * (baseline_cost - cost) / baseline_cost


# ---------------------------------------------------------------------------------------- router comparison
def router_comparison(items: list[dict]) -> dict:
    from router.train import metrics_for

    labelled = [i for i in items if i["router_label"] and i["phase"] == "first"]
    from eval.build_dataset import GSM_SUFFIX
    # classify the dataset's own text: our fixed "think step by step" suffix would hand the rules a keyword for free
    texts = [next(m["content"] for m in reversed(i["messages"]) if m["role"] == "user").replace(GSM_SUFFIX, "") for i in labelled]
    truth = [i["router_label"] for i in labelled]
    out: dict = {"n": len(labelled), "label_note": "proxy labels: QQP questions = easy; GSM8K and MBPP = hard"}
    preds = {"rules": [classify_rules(t).label for t in texts]}
    t0 = time.perf_counter()
    [classify_rules(t) for t in texts]
    overhead = {"rules": round((time.perf_counter() - t0) / len(texts) * 1e6, 1)}
    try:
        from router.predict import MLClassifier
        ml = MLClassifier()
        t0 = time.perf_counter()
        preds["ml"] = [ml.predict(t).label for t in texts]
        overhead["ml"] = round((time.perf_counter() - t0) / len(texts) * 1e6, 1)
    except Exception as exc:  # artifact missing: say so
        out["ml_unavailable"] = f"{type(exc).__name__}: run `python -m router.train`"
    for name, p in preds.items():
        out[name] = metrics_for(truth, p)
        out[name]["by_kind"] = {}
        for kind in sorted({i["kind"] for i in labelled}):
            idx = [j for j, i in enumerate(labelled) if i["kind"] == kind]
            out[name]["by_kind"][kind] = round(sum(p[j] == truth[j] for j in idx) / len(idx), 3)
    out["overhead_us_per_query"] = overhead
    return out


# ---------------------------------------------------------------------------------------- quality (needs a real provider)
_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_answer(text: str) -> str | None:
    m = re.findall(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)", text, re.I)
    return (m[-1] if m else None) and m[-1].replace(",", "").rstrip(".")


def gsm_correct(answer: str, reference: str) -> bool:
    got = extract_answer(answer)
    try:
        return got is not None and abs(float(got) - float(reference)) < 1e-6
    except ValueError:
        return False


async def quality(mode_records: dict[str, list[Record]], items: list[dict], judge, sample: int, seed: int) -> dict:
    by_id = {i["id"]: i for i in items}
    out: dict = {}
    base = {r.item_id: r.answer for r in mode_records["baseline"]}
    ids = sorted(by_id)
    rng = np.random.default_rng(seed)
    sampled = set(rng.choice(ids, size=min(sample, len(ids)), replace=False).tolist()) if judge else set()
    judge_cost = 0.0
    for mode, recs in mode_records.items():
        gsm = [r for r in recs if r.status == 200 and by_id[r.item_id]["reference"]]
        gsm_ok = sum(gsm_correct(r.answer, by_id[r.item_id]["reference"]) for r in gsm)
        entry = {"gsm8k_exact_match": {"correct": gsm_ok, "n": len(gsm)}, "judge_mean": None, "judged": 0, "unscored": 0}
        if judge:
            scores = []
            for r in recs:
                if r.status != 200 or r.item_id not in sampled:
                    continue
                it = by_id[r.item_id]
                question = it["messages"][-1]["content"]
                res = await judge.score(question, r.answer, it["reference"], None if mode == "baseline" else base.get(r.item_id))
                judge_cost += res.cost_usd
                if res.scores:
                    scores.append(sum(res.scores.values()) / len(res.scores))
                else:
                    entry["unscored"] += 1
            entry["judge_mean"] = float(np.mean(scores)) if scores else None
            entry["judged"] = len(scores)
        out[mode] = entry
    out["judge_cost_usd"] = judge_cost if judge else None
    return out


# ---------------------------------------------------------------------------------------- report
def _f(v, fmt="{:.2f}", na=NA):
    return na if v is None else fmt.format(v)


def render_report(s: dict) -> str:
    cold, warm = s["cold"], s["warm"]
    modes = list(MODES)
    unit = "simulated USD" if s["simulated"] else "estimated USD"
    base_cost = cold["baseline"]["cost_usd"]
    q = s.get("quality")

    def row(label, fn):
        return f"| {label} | " + " | ".join(fn(m) for m in modes) + " |"

    def hit_cell(m):
        c = cold[m]
        return NA if c["hit_rate"] is None or m in ("baseline", "router_only") else f"{100 * c['hit_rate']:.1f}% ({c['exact_hits']} exact + {c['semantic_hits']} semantic / {c['ok']})"

    def false_cell(m):
        c = cold[m]
        if m in ("baseline", "router_only"):
            return NA
        if c["semantic_hits"] == 0:
            return "0 semantic hits"
        return f"{100 * c['false_hit_rate']:.1f}% ({c['false_semantic_hits']}/{c['semantic_hits']})"

    def qual_cell(m):
        if not q or q[m]["judge_mean"] is None:
            return NA + " (no real provider / judge)"
        return f"{q[m]['judge_mean']:.2f} (n={q[m]['judged']}, unscored={q[m]['unscored']})"

    def gsm_cell(m):
        if not q or q[m]["gsm8k_exact_match"]["n"] == 0 or s["simulated"]:
            return NA + " (needs real provider)"
        g = q[m]["gsm8k_exact_match"]
        return f"{100 * g['correct'] / g['n']:.1f}% ({g['correct']}/{g['n']})"

    L = [
        "# Evaluation report", "",
        f"Generated {s['meta']['date']} at commit `{s['meta']['commit']}`. Provider mode: **{s['meta']['provider']}**. "
        f"Workload: {s['meta']['items']} requests, seed {s['meta']['seed']}, sha256 `{s['meta']['workload_sha'][:12]}`. "
        f"Semantic threshold **{s['meta']['threshold']}**. Pricing snapshot {s['meta']['pricing_snapshot']} (unverified list prices).", "",
    ]
    if s["simulated"]:
        lat = s["meta"]["mock_latency_ms"]
        L += [
            "> **Simulated run.** The mock provider generated every answer. Costs are *simulated* (token counts estimated at ~4 chars/token, "
            "priced with the pricing.yaml mock rows) and provider latency is a *configured assumption* "
            f"({', '.join(f'{k}={v:g} ms' for k, v in lat.items())}), not a measurement. What IS measured for real: cache hit / false-hit behaviour "
            "(real MiniLM embeddings, real Redis vector search, real guards), routing decisions, and gateway/cache overhead. "
            "Quality and real-provider cost/latency are unavailable in this run.", ""]
    else:
        L += ["> **Real-provider run.** Costs are estimates from the pricing snapshot, not billing. Latency includes network time; "
              "client-side 429 waits are excluded.", ""]

    L += ["## Main results (cold cache, first pass)", "",
          "| Metric | Baseline | Cache only | Router only | Cache + router |", "|---|---|---|---|---|",
          row(f"Total estimated cost ({unit})", lambda m: f"{cold[m]['cost_usd']:.6f}"),
          row("&nbsp;&nbsp;input / output cost", lambda m: f"{cold[m]['input_cost_usd']:.6f} / {cold[m]['output_cost_usd']:.6f}"),
          row("Cost saved vs baseline", lambda m: "-" if m == "baseline" else _f(savings_pct(base_cost, cold[m]["cost_usd"]), "{:.1f}%")),
          row("Cache hit rate", hit_cell),
          row("False-hit rate (false semantic hits / semantic hits)", false_cell),
          row("Average latency (ms)", lambda m: _f(cold[m]["latency_ms"]["avg"])),
          row("P50 latency (ms)", lambda m: _f(cold[m]["latency_ms"]["p50"])),
          row("P95 latency (ms)", lambda m: _f(cold[m]["latency_ms"]["p95"])),
          row("Average quality score (LLM judge, 1-5)", qual_cell),
          row("GSM8K exact-match accuracy", gsm_cell),
          row("Errors / 429 retries", lambda m: f"{cold[m]['errors']} / {cold[m]['retries_429']}"), ""]

    L += ["## Warm cache (second identical pass)", "",
          "| Metric | Cache only | Cache + router |", "|---|---|---|"]
    for label, fn in (
        (f"Total estimated cost ({unit})", lambda c: f"{c['cost_usd']:.6f}"),
        ("Cache hit rate", lambda c: _f(100 * c["hit_rate"] if c["hit_rate"] is not None else None, "{:.1f}%")),
        ("Average latency (ms)", lambda c: _f(c["latency_ms"]["avg"])),
        ("P50 latency (ms)", lambda c: _f(c["latency_ms"]["p50"])),
        ("P95 latency (ms)", lambda c: _f(c["latency_ms"]["p95"])),
    ):
        L.append(f"| {label} | {fn(warm['cache_only'])} | {fn(warm['cache_router'])} |")
    L += ["", "Cold = cache empty at start (hits come only from repeats/paraphrases inside the stream); warm = same requests again.", ""]

    L += ["## Latency by cache outcome (cold pass, mean ms, n in brackets)", "",
          "| Mode | LLM call (MISS) | Exact hit | Semantic hit |", "|---|---|---|---|"]
    for m in modes:
        o = cold[m]["latency_by_outcome_ms"]
        cell = lambda k: NA if o[k] is None else f"{o[k]['avg']:.2f} ({o[k]['n']})"  # noqa: E731
        L.append(f"| {MODE_TITLES[m]} | {cell('MISS')} | {cell('HIT-EXACT')} | {cell('HIT-SEMANTIC')} |")
    L += ["", "Semantic-hit latency includes embedding the question with MiniLM on CPU (the 'embedding cost': $0 in money, shown here in time).", ""]

    L += ["## Cache correctness by request kind (cache-only mode, cold pass)", "",
          "| Kind | Requests | Exact hits | Semantic hits | False hits | Must-miss requests | ...of which wrongly served from cache |",
          "|---|---|---|---|---|---|---|"]
    for kind, k in sorted(cold["cache_only"]["by_kind"].items()):
        L.append(f"| {kind} | {k['requests']} | {k['exact_hits']} | {k['semantic_hits']} | {k['false_hits']} | {k['must_miss']} | {k['must_miss_but_hit']} |")
    L += ["", "*Must-miss* = ground truth says the cached answer would be for a different question or context. "
          "Kinds: similar = QQP duplicates (hit allowed), near_miss = QQP non-duplicates, adversarial = handwritten traps, "
          "context = same last message with different history, system = same question with a different system prompt.", ""]

    R = s["router"]
    L += ["## Routing", "", f"Model distribution — router only: `{cold['router_only']['models']}`; cache + router: `{cold['cache_router']['models']}`.", "",
          f"Classifier comparison on public-prompt proxy labels ({R['n']} first-appearance prompts; {R['label_note']}). "
          "The ML model was trained on the small assistant-written set, so this is an out-of-distribution test.", "",
          "| Router | Accuracy | Precision (hard) | Recall (hard) | F1 (hard) | Confusion [TN FP / FN TP] | per-kind accuracy | overhead (us/query) |",
          "|---|---|---|---|---|---|---|---|"]
    for name in ("rules", "ml"):
        if name not in R:
            L.append(f"| {name} | {NA} ({R.get('ml_unavailable', '')}) | | | | | | |")
            continue
        m = R[name]
        (tn, fp), (fn, tp) = m["confusion_matrix"]
        L.append(f"| {name} | {m['accuracy']:.3f} | {m['precision_hard']:.3f} | {m['recall_hard']:.3f} | {m['f1_hard']:.3f} | "
                 f"{tn} {fp} / {fn} {tp} | {m['by_kind']} | {R['overhead_us_per_query'].get(name)} |")
    L.append("")

    sw = s["sweep"]
    if sw:
        L += ["## Semantic threshold sweep", "",
              f"QQP: {sw['qqp_pairs']} pairs ({sw['qqp_pairs'] // 2} duplicate / {sw['qqp_pairs'] // 2} non-duplicate); "
              f"adversarial: {sw['adv_pairs']} handwritten pairs. `hit rate` = queries served from cache; `false-hit rate` = wrong hits / hits; "
              "`recall` = true paraphrases served from cache. A hit is correct only if it is served from the query's own equivalent partner.", "",
              "![hit rate vs false-hit rate](threshold_sweep.png)", "",
              "| Threshold | QQP hit | QQP false-hit | QQP recall | QQP hit (no guards) | QQP false-hit (no guards) | Adversarial hit | Adversarial false-hit |",
              "|---|---|---|---|---|---|---|---|"]
        for t in sw["table_thresholds"]:
            def get(name, guards):
                return next(r for r in sw["tables"][name] if r["threshold"] == t and r["guards"] == guards)
            a, b, c = get("qqp", True), get("qqp", False), get("adversarial", True)
            p = lambda v: NA if v is None else f"{100 * v:.1f}%"  # noqa: E731
            L.append(f"| {t:.2f} | {p(a['hit_rate'])} | {p(a['false_hit_rate'])} | {p(a['recall_equiv'])} | {p(b['hit_rate'])} | "
                     f"{p(b['false_hit_rate'])} | {p(c['hit_rate'])} | {p(c['false_hit_rate'])} |")
        L += ["", "Full table: `threshold_sweep.csv`.", ""]

    L += ["## Overheads and costs not in the table above", "",
          f"- Embedding cost: {'$0.00 (local MiniLM; time cost shown in the latency table)'}.",
          f"- Classifier overhead: rules {R['overhead_us_per_query'].get('rules')} us/query"
          + (f", ML {R['overhead_us_per_query']['ml']} us/query" if "ml" in R else "") + ".",
          f"- LLM judge cost: {NA if not q or q.get('judge_cost_usd') is None else '$%.6f' % q['judge_cost_usd']}"
          + ("" if q and q.get("judge_cost_usd") is not None else " (judge not run)") + ".",
          f"- Judge reliability vs human-scored set: {NA} (run `python -m eval.judge --calibrate --model ...` with a provider key; "
          "the shipped calibration scores are assistant-assigned and unreviewed).", ""]

    L += ["## Limitations", "",
          "- One run on one seed; no confidence intervals. Differences of a few percent are within what a different sample could change.",
          "- The workload is a designed mix, not production traffic: hit rates depend on how many repeats/paraphrases it contains "
          "(see kinds above) and must not be read as expected savings for a real application.",
          "- False-hit ground truth is QQP's duplicate labels plus handwritten labels; QQP labels are noisy, and a hit served by a "
          "different-but-equivalent entry is counted false (conservative).",
          "- Routing proxy labels (source dataset => easy/hard) are coarse: some QQP questions are hard, some MBPP prompts are easy.",
          ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------------------- main
def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


async def evaluate(args) -> dict:
    items = [json.loads(line) for line in Path(args.workload).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        items = items[: args.limit]
    if args.subset:
        items = subset_items(items, args.subset, args.seed)
    manifest = json.loads(Path("eval/datasets/manifest.json").read_text(encoding="utf-8"))
    pricing = load_pricing("config/pricing.yaml")

    embedder = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    embedder.load()
    cfg = RunConfig(
        provider=args.provider, strong_model=args.strong_model or ("mock-strong" if args.provider == "mock" else "openai/gpt-oss-120b"),
        threshold=args.threshold, redis_url=args.redis_url, embedder=embedder, max_tokens=args.max_tokens,
        mock_latency_ms={"mock-cheap": args.mock_cheap_ms, "mock-strong": args.mock_strong_ms},
    )
    raw_dir = REPORT_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    all_records: dict[str, dict[str, list[Record]]] = {}
    for mode in MODES:
        reused = load_raw(raw_dir, mode, ("cold", "warm") if MODES[mode][1] else ("cold",)) if args.reuse_raw else None
        if reused is not None:
            print(f"reusing saved results for {mode}", flush=True)
            all_records[mode] = reused
            continue
        print(f"running {mode} ...", flush=True)
        all_records[mode] = await run_mode(mode, items, cfg)
        for phase, recs in all_records[mode].items():
            (raw_dir / f"{mode}_{phase}.jsonl").write_text("\n".join(json.dumps(d) for d in to_dicts(recs)), encoding="utf-8")

    cold = {m: summarize(all_records[m]["cold"]) for m in MODES}
    warm = {m: summarize(all_records[m]["warm"]) for m in ("cache_only", "cache_router")}
    judge = None
    if args.judge_model and args.provider == "real":
        from eval.judge import Judge
        from app.providers import build_providers
        from app.config import load_settings
        providers = build_providers(load_settings({}), {**os.environ})
        prov = providers.get(pricing.models[args.judge_model].provider)
        if prov is None:
            raise SystemExit(f"judge provider for {args.judge_model} is not configured")
        judge = Judge(prov, args.judge_model, pricing)
    qual = await quality({m: all_records[m]["cold"] for m in MODES}, items, judge, args.judge_sample, args.seed) if args.provider == "real" else None

    sweep_summary = None
    if not args.skip_sweep:
        from eval.build_dataset import _download
        print("threshold sweep ...", flush=True)
        qqp, _ = _download("nyu-mll/glue", "qqp/validation-00000-of-00001.parquet")
        qqp_pairs = sweep_mod.sample_qqp_pairs(qqp, args.sweep_pairs, seed=args.seed + 1000)
        adv = sweep_mod.load_adversarial(Path("eval/datasets/adversarial.jsonl"))
        tables = {"qqp": sweep_mod.run_sweep(qqp_pairs), "adversarial": sweep_mod.run_sweep(adv)}
        sweep_mod.write_csv(REPORT_DIR / "threshold_sweep.csv", tables)
        sweep_mod.plot(REPORT_DIR / "threshold_sweep.png", tables)
        sweep_summary = {"tables": tables, "qqp_pairs": len(qqp_pairs), "adv_pairs": len(adv),
                         "table_thresholds": [0.70, 0.80, 0.84, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98]}

    return {
        "meta": {"date": time.strftime("%Y-%m-%d"), "commit": _git_commit(), "provider": args.provider, "items": len(items),
                 "seed": manifest["seed"], "workload_sha": manifest["workload_sha256"], "threshold": args.threshold,
                 "pricing_snapshot": pricing.snapshot_date,
                 "mock_latency_ms": {"mock-cheap": args.mock_cheap_ms, "mock-strong": args.mock_strong_ms},
                 "strong_model": cfg.strong_model},
        "simulated": args.provider == "mock", "cold": cold, "warm": warm, "router": router_comparison(items),
        "quality": qual, "sweep": sweep_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["mock", "real"], default="mock")
    ap.add_argument("--strong-model", default=None)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--judge-sample", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=512, help="per-request output cap; use ~2048 for reasoning models (gpt-oss)")
    ap.add_argument("--threshold", type=float, default=0.96)
    ap.add_argument("--workload", default="eval/datasets/workload.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N workload items (quick runs)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sweep-pairs", type=int, default=1000, help="pairs per class (duplicate / non-duplicate)")
    ap.add_argument("--skip-sweep", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true", help="do not probe the real models before starting")
    ap.add_argument("--subset", type=int, default=0, help="use N random first-appearance requests + their repeat/paraphrase followers")
    ap.add_argument("--reuse-raw", action="store_true", help="reuse saved raw results in --out-dir instead of re-running modes (same workload/flags!)")
    ap.add_argument("--mock-cheap-ms", type=float, default=50.0)
    ap.add_argument("--mock-strong-ms", type=float, default=150.0)
    ap.add_argument("--redis-url", default="redis://127.0.0.1:6379")
    ap.add_argument("--out-dir", default="eval/reports")
    args = ap.parse_args()
    global REPORT_DIR
    REPORT_DIR = Path(args.out_dir)
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    try:
        redis.from_url(args.redis_url).ping()
    except Exception:
        raise SystemExit("Redis Stack is not reachable: run `docker compose up -d redis`")
    if not Path(args.workload).exists():
        raise SystemExit("workload missing: run `python -m eval.build_dataset`")

    if args.provider == "real" and not args.skip_preflight:
        strong = args.strong_model or "openai/gpt-oss-120b"
        print(f"pre-flight: probing {strong}" + (f" and {args.judge_model}" if args.judge_model else "") + " ...", flush=True)
        asyncio.run(preflight([strong] + ([args.judge_model] if args.judge_model else []), args.max_tokens, load_pricing("config/pricing.yaml")))
    summary = asyncio.run(evaluate(args))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    report = render_report(summary)
    (REPORT_DIR / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
