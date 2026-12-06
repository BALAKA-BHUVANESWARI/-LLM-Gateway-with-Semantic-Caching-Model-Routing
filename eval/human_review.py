"""Human review of answers: the ground truth an LLM judge is measured against.

    python -m eval.human_review build --from-raw eval/reports/real_trial/raw --n 40   # queue + a blind, offline review page
    #   open eval/datasets/human/review.html, rate the answers, press "Download labels"
    python -m eval.human_review import ~/Downloads/labels-alice.jsonl                  # validate and store the labels
    python -m eval.human_review judge --model gemini-3.5-flash-lite                    # have the judge score the same items
    python -m eval.human_review report                                                 # reviewers' agreement, judge vs humans

Nothing here is a human label until a person has made it: `build` only prepares the work, `import` records it with who made it
and when, and `report` refuses to call anything "reliable" on a handful of items. The shipped assistant-written calibration rows
can be put through the same review (`--calibration`), which measures how good those assistant labels were.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from app.quality.judge import CRITERIA, RUBRIC_VERSION, Judge, JudgeBudget, VerdictCache, agreement, mean_score
from app.quality.stats import cohens_kappa, kappa_ci, spearman, wilson_interval
from eval.review_page import queue_id, render_page

HUMAN_DIR = Path("eval/datasets/human")
WORKLOAD = Path("eval/datasets/workload.jsonl")
CALIBRATION = Path("eval/datasets/judge_calibration.jsonl")
DEFAULT_RAW = Path("eval/reports/real_trial/raw")
REVIEWER = re.compile(r"^[A-Za-z0-9._-]{1,40}$")
ADEQUATE_AT = 4.0
ENOUGH_ITEMS, ENOUGH_PER_CLASS = 30, 10          # below this the report says what it cannot conclude


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def item_id(question: str, answer: str) -> str:
    """Content-derived, so the same question and answer always has the same id, whichever run produced it."""
    return hashlib.sha256(json.dumps([question, answer], ensure_ascii=False).encode()).hexdigest()[:12]


def is_adequate(scores: dict, at: float = ADEQUATE_AT) -> bool:
    """The gateway's rule: an answer is adequate when it is correct AND relevant (completeness and format do not decide that)."""
    return min(scores["correctness"], scores["relevance"]) >= at


# ------------------------------------------------------------------------------------------------ building the queue
def items_from_raw(raw_dirs: list[Path], workload_path: Path = WORKLOAD) -> list[dict]:
    """Answers a model actually produced (cache misses), for single-turn text questions; duplicates (the same question and
    answer in several modes) appear once. The model is kept in `meta` for the analysis and is never shown to a reviewer."""
    workload = {w["id"]: w for w in read_jsonl(workload_path)}
    out: dict[str, dict] = {}
    for raw in raw_dirs:
        for path in sorted(Path(raw).glob("*.jsonl")):
            for r in read_jsonl(path):
                w = workload.get(r.get("item_id"))
                if w is None or r.get("status") != 200 or r.get("cache") != "MISS" or not r.get("answer"):
                    continue
                if len(w["messages"]) != 1 or w["messages"][0]["role"] != "user":
                    continue                       # a follow-up or a system prompt cannot be rated without the context
                question = w["messages"][0]["content"]
                iid = item_id(question, r["answer"])
                out.setdefault(iid, {"id": iid, "question": question, "answer": r["answer"], "reference": w.get("reference") or None,
                                     "meta": {"source": "raw", "model": r.get("model", ""), "mode": r.get("mode", ""),
                                              "kind": r.get("kind", ""), "item_id": r["item_id"]}})
    return list(out.values())


def items_from_calibration(path: Path = CALIBRATION) -> list[dict]:
    out = []
    for r in read_jsonl(path):
        iid = item_id(r["question"], r["answer"])
        out.append({"id": iid, "question": r["question"], "answer": r["answer"], "reference": r.get("reference") or None,
                    "meta": {"source": "calibration", "model": "", "assistant_scores": r["human"]}})
    return out


def select(items: list[dict], n: int, seed: int = 1) -> list[dict]:
    """n items, spread evenly over (source, model) so no model dominates, then shuffled so the reviewer cannot tell them apart
    by position. Deterministic for a seed."""
    rng = random.Random(seed)
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for it in sorted(items, key=lambda i: i["id"]):
        strata[(it["meta"].get("source", ""), it["meta"].get("model", ""))].append(it)
    pools = [strata[k] for k in sorted(strata)]
    for pool in pools:
        rng.shuffle(pool)
    chosen: list[dict] = []
    while len(chosen) < n and any(pools):
        for pool in pools:
            if pool and len(chosen) < n:
                chosen.append(pool.pop())
    rng.shuffle(chosen)
    return chosen


def build_queue(items: list[dict], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    queue_path, page_path = out_dir / "queue.jsonl", out_dir / "review.html"
    write_jsonl(queue_path, items)
    page_path.write_text(render_page(items), encoding="utf-8")
    return queue_path, page_path


# ------------------------------------------------------------------------------------------------ labels
def parse_labels(text: str, known_ids: set[str]) -> tuple[list[dict], list[str]]:
    """Validated labels and a list of problems (with line numbers). Strict on purpose: a label that is wrong in some small
    way is a wrong measurement."""
    labels, problems = [], []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("not an object")
        except ValueError as exc:
            problems.append(f"line {n}: not valid JSON ({exc})")
            continue
        scores = row.get("scores")
        if row.get("id") not in known_ids:
            problems.append(f"line {n}: id {str(row.get('id'))[:20]!r} is not in the queue")
        elif not isinstance(row.get("reviewer"), str) or not REVIEWER.match(row["reviewer"]):
            problems.append(f"line {n}: reviewer must be 1-40 characters of letters, digits, . _ -")
        elif (not isinstance(scores, dict) or set(scores) != set(CRITERIA)
              or any(type(v) is not int or not 1 <= v <= 5 for v in scores.values())):
            problems.append(f"line {n}: scores must be integers 1-5 for exactly {', '.join(CRITERIA)}")
        elif not isinstance(row.get("note", ""), str) or len(row.get("note", "")) > 2000:
            problems.append(f"line {n}: note must be text of at most 2000 characters")
        else:
            labels.append({"id": row["id"], "reviewer": row["reviewer"], "scores": {c: scores[c] for c in CRITERIA},
                           "note": row.get("note", ""), "at": str(row.get("at", ""))[:40]})
    return labels, problems


def merge_labels(existing: list[dict], new: list[dict]) -> tuple[list[dict], int, int]:
    """(merged, added, replaced): one label per (item, reviewer); a re-import by the same reviewer replaces their earlier one."""
    book = {(l["id"], l["reviewer"]): l for l in existing}
    added = replaced = 0
    for l in new:
        key = (l["id"], l["reviewer"])
        replaced += key in book
        added += key not in book
        book[key] = {**l, "imported_at": now()}
    return [book[k] for k in sorted(book)], added, replaced


def consensus(labels: list[dict]) -> dict[str, dict[str, float]]:
    """item id -> mean score per criterion over its reviewers. With two reviewers who differ the mean falls between them,
    which for the adequacy rule means: when in doubt, not adequate."""
    by_item: dict[str, list[dict]] = defaultdict(list)
    for l in labels:
        by_item[l["id"]].append(l["scores"])
    return {i: {c: sum(s[c] for s in rows) / len(rows) for c in CRITERIA} for i, rows in by_item.items()}


# ------------------------------------------------------------------------------------------------ the report
def _rate(k: int, n: int) -> dict:
    lo, hi = wilson_interval(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)]}


def _kappa(a: list, b: list, **kw) -> dict | None:
    r = kappa_ci(a, b, **kw)
    return None if r is None else {"kappa": round(r[0], 3), "ci95": [round(r[1], 3), round(r[2], 3)]}


def judge_vs_humans(name: str, cons: dict, judged: dict, at: float) -> dict:
    ids = sorted(i for i in cons if judged.get(i))
    unscored = sum(1 for i in cons if i in judged and not judged[i])
    out: dict = {"judge": name, "items": len(ids), "unscored": unscored}
    if not ids:
        return out
    j = [judged[i] for i in ids]
    h = [cons[i] for i in ids]
    h_ok, j_ok = [is_adequate(x, at) for x in h], [is_adequate(x, at) for x in j]
    tp = sum(a and b for a, b in zip(h_ok, j_ok))
    tn = sum((not a) and (not b) for a, b in zip(h_ok, j_ok))
    fa = sum((not a) and b for a, b in zip(h_ok, j_ok))        # the judge calls adequate what people call inadequate
    fi = sum(a and (not b) for a, b in zip(h_ok, j_ok))
    rho = spearman([mean_score(x) for x in j], [mean_score(x) for x in h])
    out.update({
        "criteria": agreement(j, h),
        "mean_score_spearman": None if rho is None else round(float(rho), 3),
        "adequacy": {"accuracy": _rate(tp + tn, len(ids)), "kappa": _kappa(h_ok, j_ok),
                     "false_adequate": _rate(fa, fa + tn),         # of the answers people rate inadequate, the share the judge lets through
                     "false_inadequate": _rate(fi, fi + tp),
                     "human_adequate": tp + fi, "human_inadequate": tn + fa},
    })
    return out


def build_report(queue: list[dict], labels: list[dict], judged: dict[str, dict[str, dict | None]], at: float = ADEQUATE_AT) -> dict:
    cons = consensus(labels)
    reviewers: dict[str, int] = defaultdict(int)
    for l in labels:
        reviewers[l["reviewer"]] += 1
    n_ok = sum(is_adequate(s, at) for s in cons.values())
    n_bad = len(cons) - n_ok
    pairs = []
    names = sorted(reviewers)
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            a = {l["id"]: l["scores"] for l in labels if l["reviewer"] == names[x]}
            b = {l["id"]: l["scores"] for l in labels if l["reviewer"] == names[y]}
            shared = sorted(set(a) & set(b))
            if len(shared) < 5:
                continue
            pairs.append({"reviewers": [names[x], names[y]], "items": len(shared),
                          "adequacy_kappa": _kappa([is_adequate(a[i], at) for i in shared], [is_adequate(b[i], at) for i in shared]),
                          "adequacy_agreement": round(sum(is_adequate(a[i], at) == is_adequate(b[i], at) for i in shared) / len(shared), 3),
                          "weighted_kappa": {c: (None if (k := cohens_kappa([a[i][c] for i in shared], [b[i][c] for i in shared],
                                                                          weights="quadratic")) is None else round(k, 3)) for c in CRITERIA}})
    enough = len(cons) >= ENOUGH_ITEMS and min(n_ok, n_bad) >= ENOUGH_PER_CLASS
    notes = []
    if not labels:
        notes.append("No human labels yet: nothing here has been measured. Build a queue, rate it, import the labels.")
    if len(names) == 1:
        notes.append("One reviewer: the labels are one person's opinion and reviewer agreement is unknown. A second reviewer on even 20 items would tell.")
    if labels and not enough:
        notes.append(f"Too little to conclude anything firm: {len(cons)} reviewed items ({n_ok} adequate, {n_bad} inadequate); "
                     f"at least {ENOUGH_ITEMS} items with {ENOUGH_PER_CLASS} of each kind are needed before the judge's error rates mean much. "
                     "Read the intervals, not the point values.")
    return {"rubric_version": RUBRIC_VERSION, "adequate_at": at, "queue_items": len(queue), "items_reviewed": len(cons),
            "reviewers": dict(sorted(reviewers.items())), "human_adequate": n_ok, "human_inadequate": n_bad,
            "enough_to_judge_the_judge": enough, "between_reviewers": pairs,
            "judges": [judge_vs_humans(name, cons, scores, at) for name, scores in sorted(judged.items())], "notes": notes}


def render_report(r: dict) -> str:
    def rate(d):
        return "n/a" if d["rate"] is None else f"{d['rate']:.1%} ({d['k']}/{d['n']}, 95% CI {d['ci95'][0]:.0%}-{d['ci95'][1]:.0%})"

    def kap(d):
        return "undefined" if d is None else f"{d['kappa']:.2f} (95% CI {d['ci95'][0]:.2f} to {d['ci95'][1]:.2f})"

    lines = [f"Human review report (rubric v{r['rubric_version']}, adequate = correctness and relevance >= {r['adequate_at']:g})",
             f"queue {r['queue_items']} items | reviewed {r['items_reviewed']} | reviewers: "
             + (", ".join(f"{k} ({v})" for k, v in r["reviewers"].items()) or "none"),
             f"consensus: {r['human_adequate']} adequate / {r['human_inadequate']} inadequate", ""]
    for p in r["between_reviewers"]:
        lines.append(f"reviewers {p['reviewers'][0]} vs {p['reviewers'][1]} on {p['items']} shared items: adequacy agree {p['adequacy_agreement']:.0%}, "
                     f"kappa {kap(p['adequacy_kappa'])}; weighted kappa " + ", ".join(f"{c} {v}" for c, v in p["weighted_kappa"].items()))
    for j in r["judges"]:
        lines.append(f"\njudge: {j['judge']}  ({j['items']} items compared, {j['unscored']} unscored)")
        if "adequacy" not in j:
            continue
        a = j["adequacy"]
        lines += [f"  adequacy accuracy        {rate(a['accuracy'])}", f"  adequacy kappa           {kap(a['kappa'])}",
                  f"  FALSE ADEQUATE           {rate(a['false_adequate'])}   <- bad answers the judge lets through (they would raise a model's measured quality)",
                  f"  false inadequate         {rate(a['false_inadequate'])}   <- good answers the judge marks down",
                  f"  mean-score rank corr.    {j['mean_score_spearman']}"]
        for c, v in j["criteria"].items():
            lines.append(f"  {c:<22s} MAE {v['mae']}  within +-1: {v['within_1']:.0%}  spearman {v['spearman']}")
    lines += [""] + [f"NOTE: {n}" for n in r["notes"]]
    if r["enough_to_judge_the_judge"]:
        lines.append("There is enough data for the error rates above to mean something; the intervals still say how much.")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ judging the queue
def judged_path(out_dir: Path, model: str) -> Path:
    return out_dir / f"judged-{re.sub(r'[^A-Za-z0-9._-]', '_', model)}.jsonl"


def load_judged(out_dir: Path, only: str | None = None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for path in sorted(out_dir.glob("judged-*.jsonl")):
        rows = read_jsonl(path)
        if not rows:
            continue
        name = rows[0].get("judge_model", path.stem[7:])
        if only and only not in (name, path.stem[7:]):
            continue
        out[name] = {r["id"]: r.get("scores") for r in rows}
    return out


async def run_judge(queue: list[dict], judge: Judge, out_path: Path, say=print, give_up_after: int = 3) -> dict:
    """Score every queue item not yet scored by this judge; one line is written per item as it finishes, so an interrupted
    or rate-limited run resumes where it stopped. Stops early when the budget is spent or the provider keeps failing."""
    done = {r["id"] for r in read_jsonl(out_path)}
    todo = [i for i in queue if i["id"] not in done]
    stats = {"scored": 0, "failed": 0, "tokens": 0, "cost_usd": 0.0, "remaining": len(todo), "stopped": None}
    streak = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for n, it in enumerate(todo, 1):
            res = await judge.score(it["question"], it["answer"], it.get("reference"))
            if res.error == "budget_exhausted":
                stats["stopped"] = "the judge token budget is spent"
                break
            f.write(json.dumps({"id": it["id"], "judge_model": judge.model, "rubric_version": RUBRIC_VERSION, "scores": res.scores,
                                "error": res.error, "tokens": res.tokens, "cost_usd": res.cost_usd, "cached": res.cached,
                                "at": now()}, sort_keys=True) + "\n")
            f.flush()
            stats["tokens"] += res.tokens
            stats["cost_usd"] += res.cost_usd
            stats["remaining"] -= 1
            if res.scores is None:
                stats["failed"] += 1
                streak += 1
                if res.error and res.error.startswith("provider_") and streak >= give_up_after:
                    stats["stopped"] = f"{streak} provider failures in a row ({res.error}); try again later"
                    break
            else:
                stats["scored"] += 1
                streak = 0
            if n % 10 == 0:
                say(f"  judged {n}/{len(todo)} (tokens so far {stats['tokens']})")
    return stats


# ------------------------------------------------------------------------------------------------ command line
def load_queue(out_dir: Path) -> list[dict]:
    queue = read_jsonl(out_dir / "queue.jsonl")
    if not queue:
        raise SystemExit(f"no queue at {out_dir / 'queue.jsonl'}: run  python -m eval.human_review build  first")
    return queue


def cmd_build(a) -> int:
    out_dir: Path = a.out_dir
    existing = read_jsonl(out_dir / "queue.jsonl")
    if read_jsonl(out_dir / "labels.jsonl") and not (a.extend or a.force):
        print("labels already exist for the current queue. Rebuilding would orphan them: use --extend to ADD items to the queue "
              "(existing items and labels stay valid), or --force to start over (labels.jsonl is kept but ignored for removed items).")
        return 1
    pool: list[dict] = []
    raws = a.from_raw or ([DEFAULT_RAW] if DEFAULT_RAW.exists() and not a.calibration else [])
    if raws:
        pool += items_from_raw(raws, a.workload)
    if a.calibration:
        pool += items_from_calibration(a.calibration_file)
    if not pool:
        print("nothing to review: give --from-raw DIR (a benchmark raw folder) and/or --calibration")
        return 1
    keep = existing if a.extend else []
    known = {i["id"] for i in keep}
    fresh = select([i for i in pool if i["id"] not in known], a.n, a.seed)
    items = keep + fresh
    queue_path, page_path = build_queue(items, out_dir)
    by_model: dict[str, int] = defaultdict(int)
    for i in fresh:
        by_model[i["meta"].get("model") or i["meta"].get("source", "?")] += 1
    print(f"queue: {len(items)} items ({len(fresh)} new) -> {queue_path}\nreview page (blind, offline): {page_path}")
    print("new items by model/source (never shown to reviewers): " + ", ".join(f"{k} {v}" for k, v in sorted(by_model.items())))
    print("next: open the page, rate, press 'Download labels', then  python -m eval.human_review import <file>")
    return 0


def cmd_import(a) -> int:
    queue = load_queue(a.out_dir)
    known = {i["id"] for i in queue}
    incoming: list[dict] = []
    bad = 0
    for path in a.files:
        labels, problems = parse_labels(Path(path).read_text(encoding="utf-8"), known)
        for p in problems:
            print(f"{path}: {p}")
        bad += len(problems)
        incoming += labels
    if bad and not a.skip_invalid:
        print(f"{bad} problem(s): nothing imported (fix the file, or pass --skip-invalid to import the valid lines).")
        return 1
    merged, added, replaced = merge_labels(read_jsonl(a.out_dir / "labels.jsonl"), incoming)
    write_jsonl(a.out_dir / "labels.jsonl", merged)
    print(f"imported {added} new and {replaced} replaced labels ({bad} skipped) -> {a.out_dir / 'labels.jsonl'}")
    return 0


def cmd_judge(a) -> int:
    from app.config import load_pricing, load_settings
    from app.providers import build_providers
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    queue = load_queue(a.out_dir)
    pricing = load_pricing("config/pricing.yaml")
    if a.model not in pricing.models:
        print(f"{a.model!r} is not in config/pricing.yaml")
        return 1
    provider = build_providers(load_settings({}), os.environ).get(pricing.models[a.model].provider)
    if provider is None:
        print(f"the provider for {a.model} is not configured (its API key is missing from the environment)")
        return 1
    out = judged_path(a.out_dir, a.model)
    todo = len([i for i in queue if i["id"] not in {r["id"] for r in read_jsonl(out)}])
    print(f"{todo} item(s) to judge with {a.model} (about {todo * 1500:,} tokens at most); token budget {a.budget_tokens:,}. "
          "The questions and answers are sent to that model's provider.")
    judge = Judge(provider, a.model, pricing, cache=VerdictCache(a.out_dir / ".verdicts.jsonl"), budget=JudgeBudget(a.budget_tokens),
                  give_up_over_s=120.0)
    stats = asyncio.run(run_judge(queue, judge, out))
    print(json.dumps(stats, indent=2))
    return 0 if not stats["stopped"] else 2


def cmd_report(a) -> int:
    queue = load_queue(a.out_dir)
    labels = read_jsonl(a.out_dir / "labels.jsonl")
    judged = load_judged(a.out_dir, a.judge)
    if a.calibration_check:
        assistant = {i["id"]: i["meta"]["assistant_scores"] for i in queue if i["meta"].get("assistant_scores")}
        if assistant:
            judged["assistant-written calibration labels"] = assistant
    report = build_report(queue, labels, judged, a.adequate_at)
    print(render_report(report))
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=HUMAN_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="make the review queue and the blind review page")
    b.add_argument("--from-raw", type=Path, action="append", help="a benchmark raw folder (repeatable); default: the real-trial raw folder")
    b.add_argument("--calibration", action="store_true", help="also queue the shipped assistant-scored rows, to measure those labels")
    b.add_argument("--calibration-file", type=Path, default=CALIBRATION)
    b.add_argument("--workload", type=Path, default=WORKLOAD)
    b.add_argument("--n", type=int, default=40, help="how many new items to queue")
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--extend", action="store_true", help="keep the existing queue (and its labels) and add --n new items")
    b.add_argument("--force", action="store_true", help="start a new queue even though labels exist")
    i = sub.add_parser("import", help="validate and store labels downloaded from the review page")
    i.add_argument("files", nargs="+", type=Path)
    i.add_argument("--skip-invalid", action="store_true")
    j = sub.add_parser("judge", help="score the queue with an LLM judge (spends that provider's tokens)")
    j.add_argument("--model", required=True, help="a model from config/pricing.yaml whose provider key is set")
    j.add_argument("--budget-tokens", type=int, default=100_000, help="stop when the judge has used this many tokens (default 100000)")
    r = sub.add_parser("report", help="reviewer agreement and judge-vs-human agreement")
    r.add_argument("--judge", help="only this judge (model name)")
    r.add_argument("--adequate-at", type=float, default=ADEQUATE_AT)
    r.add_argument("--calibration-check", action="store_true", help="also compare the assistant-written calibration labels with the humans")
    r.add_argument("--json", type=Path, help="also write the report as JSON")
    a = ap.parse_args(argv)
    return {"build": cmd_build, "import": cmd_import, "judge": cmd_judge, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
