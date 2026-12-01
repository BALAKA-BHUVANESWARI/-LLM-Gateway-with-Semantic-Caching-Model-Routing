"""Helper for building and correcting the routing training labels.

    # 1) pre-label new queries (one per line, or a CSV with a 'query' column) with the rule-based router
    python -m router.label_data suggest --input new_queries.txt
    # 2) review: Enter = accept the shown label, e = easy, h = hard, s = skip, q = save and quit
    python -m router.label_data review
    # 3) counts
    python -m router.label_data stats

Only rows with reviewed=true count as human-verified. `python -m router.train --reviewed-only` uses just those.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from app.routing.rules import classify_rules

FIELDS = ["query", "label", "source", "reviewed"]
DEFAULT_DATA = Path("router/data/queries.csv")


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def read_queries(path: Path) -> list[str]:
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            return [r["query"].strip() for r in csv.DictReader(f) if r.get("query", "").strip()]
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def suggest(queries: list[str], rows: list[dict]) -> list[dict]:
    """Append rule-based suggestions (reviewed=false) for queries not already in the dataset."""
    known = {r["query"] for r in rows}
    added = []
    for q in queries:
        if q in known:
            continue
        known.add(q)
        added.append({"query": q, "label": classify_rules(q).label, "source": "suggested-rules", "reviewed": "false"})
    return rows + added


def review(rows: list[dict], ask=input, show=print, include_reviewed: bool = False) -> int:
    """Interactive review. `ask`/`show` are injectable so this can be tested. Returns rows changed/confirmed."""
    done = 0
    todo = [r for r in rows if include_reviewed or r["reviewed"].lower() != "true"]
    for i, r in enumerate(todo, 1):
        rules = classify_rules(r["query"])
        show(f"\n[{i}/{len(todo)}] {r['query']}\n  label={r['label']}  rules={rules.label} ({', '.join(rules.reasons)})")
        while True:
            ans = ask("  Enter=accept  e=easy  h=hard  s=skip  q=quit > ").strip().lower()
            if ans in ("", "e", "h"):
                if ans:
                    r["label"] = "easy" if ans == "e" else "hard"
                r["reviewed"] = "true"
                done += 1
                break
            if ans == "s":
                break
            if ans == "q":
                return done
            show("  please answer Enter, e, h, s or q")
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("suggest")
    s.add_argument("--input", type=Path, required=True)
    for name in ("suggest", "review", "stats"):
        p = s if name == "suggest" else sub.add_parser(name)
        p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    sub.choices["review"].add_argument("--all", action="store_true", help="also re-review reviewed rows")
    a = ap.parse_args()

    rows = read_rows(a.data)
    if a.cmd == "suggest":
        new = suggest(read_queries(a.input), rows)
        write_rows(a.data, new)
        print(f"added {len(new) - len(rows)} suggested rows (reviewed=false) to {a.data}")
    elif a.cmd == "review":
        try:
            n = review(rows, include_reviewed=a.all)
        finally:
            write_rows(a.data, rows)  # always save progress, even on Ctrl+C
        print(f"\nreviewed {n} rows; saved to {a.data}")
    else:
        rev = sum(r["reviewed"].lower() == "true" for r in rows)
        easy = sum(r["label"] == "easy" for r in rows)
        print(f"{len(rows)} rows: {easy} easy / {len(rows) - easy} hard; {rev} reviewed, {len(rows) - rev} unreviewed")


if __name__ == "__main__":
    main()
