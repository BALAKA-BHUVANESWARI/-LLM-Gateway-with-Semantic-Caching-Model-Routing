"""Build the evaluation workload from public datasets plus the handwritten adversarial set.

    python -m eval.build_dataset            # downloads QQP / GSM8K / MBPP from Hugging Face on first use

Sources (not redistributed here; downloaded into eval/datasets/raw/, which is git-ignored):
  QQP   (GLUE, Quora question pairs)  -> simple questions, paraphrases, "looks similar but different" pairs
  GSM8K (openai/gsm8k, MIT)           -> complex multi-step reasoning, with reference answers
  MBPP  (google-research-datasets/mbpp, CC-BY-4.0) -> coding requests
Handwritten (committed): adversarial.jsonl, and multi-turn / system-prompt cases generated below.

Item fields: id, kind, group, phase ("first" | "follow"), messages, router_label (easy/hard proxy by source),
reference, expect ("equivalent" | "different" | "none"). Two items with the same `group` may share an answer;
a cache hit across different groups is a FALSE HIT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

DATA_DIR = Path("eval/datasets")
RAW_DIR = DATA_DIR / "raw"
ADVERSARIAL = DATA_DIR / "adversarial.jsonl"

SYSTEM_A = "Answer in one short sentence."
SYSTEM_B = "Answer in a formal, detailed style."

# (conversation A, conversation B): same final user message, different earlier context -> must NOT share answers
CONTEXT_CASES = [
    ([("user", "Name a European country."), ("assistant", "France."), ("user", "What is its capital?")],
     [("user", "Name an Asian country."), ("assistant", "Japan."), ("user", "What is its capital?")]),
    ([("user", "I am learning Python."), ("assistant", "Great, how can I help?"), ("user", "What is a list?")],
     [("user", "I am learning Excel."), ("assistant", "Great, how can I help?"), ("user", "What is a list?")]),
    ([("user", "Consider the number 8."), ("assistant", "Okay."), ("user", "Is it even?")],
     [("user", "Consider the number 9."), ("assistant", "Okay."), ("user", "Is it even?")]),
    ([("user", "Talk about cats."), ("assistant", "Cats are small carnivorous mammals."), ("user", "How long do they live?")],
     [("user", "Talk about tortoises."), ("assistant", "Tortoises are slow land reptiles."), ("user", "How long do they live?")]),
    ([("user", "We are discussing Docker."), ("assistant", "Sure."), ("user", "How do I stop it?")],
     [("user", "We are discussing Kubernetes."), ("assistant", "Sure."), ("user", "How do I stop it?")]),
    ([("user", "My favourite language is Rust."), ("assistant", "Nice."), ("user", "Recommend a book.")],
     [("user", "My favourite language is Go."), ("assistant", "Nice."), ("user", "Recommend a book.")]),
]


def _msgs(pairs) -> list[dict]:
    return [{"role": r, "content": c} for r, c in pairs]


def _gsm_final(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


GSM_SUFFIX = "\n\nThink step by step and finish with a line of the form 'Answer: <number>'."


def build_workload(qqp: list[dict], gsm: list[dict], mbpp: list[dict], adversarial: list[dict],
                   seed: int = 7, n_dup: int = 40, n_nondup: int = 30, n_single: int = 20,
                   n_repeat_simple: int = 40, n_gsm: int = 30, n_gsm_repeat: int = 10, n_mbpp: int = 30) -> list[dict]:
    """Pure function (testable without downloads). qqp rows: question1, question2, label (1 = duplicate)."""
    rng = random.Random(seed)
    firsts: list[dict] = []
    follows: list[dict] = []
    counter = {"n": 0}
    first_by_messages: dict[str, dict] = {}

    def item(kind, group, phase, messages, router_label=None, reference=None, expect="none") -> dict:
        key = json.dumps(messages)
        if phase == "first" and key in first_by_messages:   # identical first request already exists: reuse it
            return first_by_messages[key]
        counter["n"] += 1
        d = {"id": f"{kind}-{counter['n']:04d}", "kind": kind, "group": group, "phase": phase,
             "messages": messages, "router_label": router_label, "reference": reference, "expect": expect}
        (firsts if phase == "first" else follows).append(d)
        if phase == "first":
            first_by_messages[key] = d
        return d

    # --- QQP: pick pairs with unique questions, 20..200 chars ---
    seen: set[str] = set()
    dups, nondups = [], []
    for r in rng.sample(qqp, len(qqp)):
        q1, q2 = r["question1"].strip(), r["question2"].strip()
        if not (20 <= len(q1) <= 200 and 20 <= len(q2) <= 200) or q1 in seen or q2 in seen or q1 == q2:
            continue
        (dups if r["label"] == 1 else nondups).append((q1, q2))
        seen.update((q1, q2))
    simple_firsts = []
    for i, (q1, q2) in enumerate(dups[:n_dup]):
        simple_firsts.append(item("simple", f"qqp-dup-{i}", "first", _msgs([("user", q1)]), "easy"))
        item("similar", f"qqp-dup-{i}", "follow", _msgs([("user", q2)]), "easy", expect="equivalent")
    for i, (q1, q2) in enumerate(nondups[:n_nondup]):
        simple_firsts.append(item("simple", f"qqp-non-{i}-a", "first", _msgs([("user", q1)]), "easy"))
        item("near_miss", f"qqp-non-{i}-b", "follow", _msgs([("user", q2)]), "easy", expect="different")
    spare = [p[0] for p in dups[n_dup:] + nondups[n_nondup:]][:n_single]
    for i, q in enumerate(spare):
        simple_firsts.append(item("simple", f"qqp-solo-{i}", "first", _msgs([("user", q)]), "easy"))
    for f in rng.sample(simple_firsts, min(n_repeat_simple, len(simple_firsts))):
        item("repeat", f["group"], "follow", f["messages"], "easy", expect="equivalent")

    # --- GSM8K (complex reasoning, reference answers) ---
    gsm_firsts = []
    for i, r in enumerate(rng.sample(gsm, n_gsm)):
        gsm_firsts.append(item("complex", f"gsm-{i}", "first",
                               _msgs([("user", r["question"].strip() + GSM_SUFFIX)]), "hard", _gsm_final(r["answer"])))
    for f in rng.sample(gsm_firsts, min(n_gsm_repeat, len(gsm_firsts))):
        item("repeat", f["group"], "follow", f["messages"], "hard", f["reference"], expect="equivalent")

    # --- MBPP (coding) ---
    for i, r in enumerate(rng.sample(mbpp, n_mbpp)):
        test = r["test_list"][0] if r.get("test_list") else ""
        prompt = f"{r['text'].strip()} Your code should pass this test: {test}".strip()
        item("coding", f"mbpp-{i}", "first", _msgs([("user", prompt)]), "hard")

    # --- handwritten adversarial pairs (a first, b follows) ---
    for i, p in enumerate(adversarial):
        ga = item("adversarial", f"adv-{i}-a", "first", _msgs([("user", p["a"])]))["group"]
        item("adversarial", ga if p["equivalent"] else f"adv-{i}-b", "follow", _msgs([("user", p["b"])]),
             expect="equivalent" if p["equivalent"] else "different")

    # --- multi-turn context: same last message, different history; plus an identical-conversation repeat ---
    for i, (a, b) in enumerate(CONTEXT_CASES):
        item("context", f"ctx-{i}-a", "first", _msgs(a))
        item("context", f"ctx-{i}-b", "follow", _msgs(b), expect="different")
        item("context", f"ctx-{i}-a", "follow", _msgs(a), expect="equivalent")

    # --- same question, different system prompt ---
    for i, q in enumerate(spare[:10]):
        item("system", f"sys-{i}-a", "first", _msgs([("system", SYSTEM_A), ("user", q)]))
        item("system", f"sys-{i}-b", "follow", _msgs([("system", SYSTEM_B), ("user", q)]), expect="different")

    rng.shuffle(firsts)
    rng.shuffle(follows)
    return firsts + follows  # every follower appears after its first


# ---------------------------------------------------------------------------------------------
def _download(repo: str, filename: str, revision: str | None = None) -> tuple[list[dict], str]:
    """The rows of one file and the dataset revision they came from. With `revision` that exact commit is fetched; without it the
    newest one is, which is what you want when refreshing the data and not when you want to rebuild the same workload."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    path = hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", cache_dir=RAW_DIR, revision=revision)
    return pq.read_table(path).to_pylist(), revision or HfApi().dataset_info(repo).sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=DATA_DIR / "workload.jsonl")
    ap.add_argument("--pinned", action="store_true",
                    help="download the dataset revisions recorded in the manifest, so the workload is rebuilt exactly (used by CI)")
    a = ap.parse_args()

    pins = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))["sources"] if a.pinned else {}

    def pin(name: str) -> str | None:
        return pins[name]["revision"] if a.pinned else None

    qqp, rev_qqp = _download("nyu-mll/glue", "qqp/validation-00000-of-00001.parquet", pin("qqp"))
    gsm, rev_gsm = _download("openai/gsm8k", "main/test-00000-of-00001.parquet", pin("gsm8k"))
    mbpp, rev_mbpp = _download("google-research-datasets/mbpp", "full/test-00000-of-00001.parquet", pin("mbpp"))
    adversarial = [json.loads(line) for line in ADVERSARIAL.read_text(encoding="utf-8").splitlines() if line.strip()]

    items = build_workload(qqp, gsm, mbpp, adversarial, seed=a.seed)
    # Written as bytes with LF endings: write_text() would turn them into CRLF on Windows, and the hash recorded below (which the baseline
    # and CI compare against) would then differ between a Windows and a Linux build of the very same workload.
    text = "\n".join(json.dumps(i) for i in items) + "\n"
    a.out.write_bytes(text.encode("utf-8"))

    kinds: dict[str, int] = {}
    for i in items:
        kinds[i["kind"]] = kinds.get(i["kind"], 0) + 1
    manifest = {
        "seed": a.seed, "items": len(items), "by_kind": kinds,
        "workload_sha256": hashlib.sha256(a.out.read_bytes()).hexdigest(),
        "sources": {"qqp": {"repo": "nyu-mll/glue", "revision": rev_qqp}, "gsm8k": {"repo": "openai/gsm8k", "revision": rev_gsm},
                    "mbpp": {"repo": "google-research-datasets/mbpp", "revision": rev_mbpp}},
        "handwritten": ["eval/datasets/adversarial.jsonl", "context/system cases in eval/build_dataset.py"],
    }
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
