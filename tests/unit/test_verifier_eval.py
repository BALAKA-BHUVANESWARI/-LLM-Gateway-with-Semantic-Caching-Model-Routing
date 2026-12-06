"""The verifier evaluation tool (eval/verifier_eval.py) and its pair files. No model, no network: a fake embedder and a fake verifier stand in."""
import json
import os
import re
import string
import subprocess
import sys

import numpy as np
import pytest

from app.cache.policy import guard_signature, normalize_text
from eval import verifier_eval as V


def pair(a, b, equivalent, category="c", origin="handwritten"):
    return {"a": a, "b": b, "equivalent": equivalent, "category": category, "origin": origin}


def write_pairs(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def words(texts):
    """A fake sentence embedder: the bag of words, hashed into 64 dimensions and normalised."""
    out = np.zeros((len(texts), 64))
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            out[i, sum(map(ord, w)) % 64] += 1.0
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


@pytest.fixture
def hf_env(monkeypatch):
    """main() sets the offline variables in os.environ. Registering them with monkeypatch first makes sure they are removed again afterwards."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    return monkeypatch


# ------------------------------------------------------------------------------------------------ the committed pair files
def test_the_committed_pair_files_are_well_formed_unique_and_have_both_kinds_of_pairs():
    pairs = V.load_pairs(V.DEFAULT_PAIRS)
    assert len(pairs) >= 100
    same = sum(p["equivalent"] for p in pairs)
    assert same >= 40 and len(pairs) - same >= 40
    assert len({p["category"] for p in pairs}) >= 10
    assert {p["origin"] for p in pairs} == {"adversarial", "verifier_pairs"}


def test_no_pair_in_the_files_has_two_questions_that_differ_only_in_case_or_punctuation():
    strip = str.maketrans("", "", string.punctuation)
    for p in V.load_pairs(V.DEFAULT_PAIRS):
        assert normalize_text(p["a"]).lower().translate(strip) != normalize_text(p["b"]).lower().translate(strip), p


def test_few_of_the_equivalent_pairs_are_blocked_by_the_lexical_guards_before_the_verifier_could_see_them():
    equivalent = [p for p in V.load_pairs(V.DEFAULT_PAIRS) if p["equivalent"]]
    blocked = [p for p in equivalent if guard_signature(normalize_text(p["a"])) != guard_signature(normalize_text(p["b"]))]
    assert len(blocked) <= len(equivalent) // 10


# ------------------------------------------------------------------------------------------------ loading
@pytest.mark.parametrize("row,message", [
    ({"a": "x question here", "equivalent": True}, "non-empty strings"),
    ({"a": "x question here", "b": "  ", "equivalent": True}, "non-empty strings"),
    ({"a": "x question here", "b": "y question here", "equivalent": "yes"}, "true or false"),
    ({"a": "same text", "b": "same text", "equivalent": True}, "identical or already listed"),
])
def test_a_malformed_pair_stops_the_run_and_names_the_line(tmp_path, row, message):
    path = write_pairs(tmp_path / "p.jsonl", [row])
    with pytest.raises(ValueError, match=message) as info:
        V.load_pairs([path])
    assert f"{path}:1" in str(info.value)


def test_a_repeated_pair_is_refused_even_when_the_two_questions_are_swapped(tmp_path):
    rows = [{"a": "first question", "b": "second question", "equivalent": True},
            {"a": "second question", "b": "first question", "equivalent": False}]
    with pytest.raises(ValueError, match="already listed"):
        V.load_pairs([write_pairs(tmp_path / "p.jsonl", rows)])


def test_qqp_pairs_come_from_the_revision_the_manifest_pins_and_are_marked_as_qqp(monkeypatch):
    seen = {}
    rows = [{"question1": f"What is the number {i} question about cooking?", "question2": f"Tell me about question {i} in the kitchen please",
             "label": i % 2} for i in range(40)]

    def fake_download(repo, filename, revision=None):
        seen.update(repo=repo, filename=filename, revision=revision)
        return rows, revision

    monkeypatch.setattr("eval.build_dataset._download", fake_download)
    out = V.qqp_pairs(3, seed=1)
    pinned = json.loads((V.DATA_DIR / "manifest.json").read_text(encoding="utf-8"))["sources"]["qqp"]["revision"]
    assert seen == {"repo": "nyu-mll/glue", "filename": "qqp/validation-00000-of-00001.parquet", "revision": pinned}
    assert len(out) == 6 and {p["origin"] for p in out} == {"qqp"}
    assert {p["category"] for p in out} == {"qqp_duplicate", "qqp_not_duplicate"}


def test_cosines_are_the_dot_product_of_the_two_questions_vectors_in_pair_order():
    vectors = {"a1": [1.0, 0.0], "b1": [0.6, 0.8], "a2": [0.0, 1.0], "b2": [0.0, 1.0]}
    cos = V.cosines_for([pair("a1", "b1", True), pair("a2", "b2", True)], lambda texts: [vectors[t] for t in texts])
    assert cos == pytest.approx([0.6, 1.0])


# ------------------------------------------------------------------------------------------------ the verifier side
async def test_pairs_are_scored_with_the_new_question_first_after_one_warm_up_call():
    calls = []

    async def score(question, cached):
        calls.append((question, cached))
        return 0.75

    scores, seconds, failures = await V.score_pairs(score, [pair("cached 1", "new 1", True), pair("cached 2", "new 2", False)])
    assert calls == [("new 1", "cached 1"), ("new 1", "cached 1"), ("new 2", "cached 2")]       # the first call is the warm-up
    assert scores == [0.75, 0.75] and len(seconds) == 2 and failures == 0


async def test_a_pair_that_cannot_be_scored_becomes_nan_and_is_counted_not_hidden():
    async def score(question, cached):
        if question == "boom":
            raise RuntimeError("model crashed")
        return {"none": None, "flag": True, "text": "0.9"}.get(question, 0.4)

    pairs = [pair("c", "boom", True), pair("c", "none", True), pair("c", "flag", True), pair("c", "text", True), pair("c", "ok", True)]
    scores, _, failures = await V.score_pairs(score, pairs)
    assert [s == s for s in scores] == [False, False, False, False, True] and scores[4] == 0.4 and failures == 1


def test_latency_is_summarised_in_milliseconds_with_percentiles():
    assert V.latency_ms([i / 1000 for i in range(1, 101)]) == {"checks": 100, "mean": 50.5, "p50": 50.0, "p95": 95.0, "max": 100.0}
    assert V.latency_ms([]) == {"checks": 0}


# ------------------------------------------------------------------------------------------------ the measurement
PAIRS = [
    pair("p1 q", "p1 r", True, "para"),                                   # equivalent, the verifier says yes
    pair("p2 q", "p2 r", True, "para"),                                   # equivalent, the verifier says no: a lost hit
    pair("p3 q", "p3 r", False, "swap"),                                  # different, the verifier says no: a wrong hit stopped
    pair("p4 q", "p4 r", False, "swap"),                                  # different, the verifier says yes: a wrong hit that remains
    pair("Give me 5 examples", "Give me 50 examples", False, "number"),   # the numbers differ: the guards block it before the verifier
    pair("Is 5 a prime number", "Is 5 a prime number or not", True, "negation"),     # 'not' on one side only: blocked by the guards
    pair("p7 q", "p7 r", True, "para"),                                   # equivalent but too far apart for the lower cosine thresholds
]
COS = [0.95, 0.90, 0.93, 0.97, 0.99, 0.99, 0.70]
SCORES = [0.9, 0.2, 0.1, 0.8, 0.0, 0.0, 0.9]


def run(threshold=0.5, cosines=(0.8, 0.92, 0.96), **kw):
    return V.evaluate(PAIRS, COS, SCORES, verifier_threshold=threshold, cosine_thresholds=cosines, **kw)


def row(report, cosine):
    return next(r for r in report["by_cosine"] if r["cosine"] == cosine)


def test_the_verifier_is_judged_only_on_candidates_the_cache_would_have_served():
    r = row(run(), 0.8)
    assert (r["candidates"], r["equivalent"], r["different"]) == (4, 2, 2)      # pairs 1-4; 5 and 6 fail the guards, 7 is below the cosine
    assert r["without_verifier"] == {"correct": 2, "false": 2, "false_hit_rate": 0.5}
    assert r["with_verifier"] == {"correct": 1, "false": 1, "false_hit_rate": 0.5}
    assert (r["lost_hits"]["k"], r["lost_hits"]["n"]) == (1, 2) and (r["wrong_hits_stopped"]["k"], r["wrong_hits_stopped"]["n"]) == (1, 2)


def test_a_higher_cosine_threshold_leaves_fewer_candidates_and_the_threshold_itself_is_included():
    rep = run(cosines=(0.8, 0.93, 0.97, 0.99))
    assert [r["candidates"] for r in rep["by_cosine"]] == [4, 3, 1, 0]          # at 0.93 pairs 1, 3 and 4 remain; at 0.99 only guard-blocked pairs reach it
    assert row(rep, 0.99)["lost_hits"]["rate"] is None and row(rep, 0.99)["with_verifier"]["false_hit_rate"] is None


def test_the_verifier_threshold_is_included_and_a_nan_score_is_always_a_rejection():
    assert row(run(threshold=0.9), 0.8)["with_verifier"]["correct"] == 1       # pair 1 scores exactly 0.9: kept
    assert row(run(threshold=0.9001), 0.8)["with_verifier"]["correct"] == 0
    nan = V.evaluate(PAIRS, COS, [float("nan")] * len(PAIRS), verifier_threshold=0.0, cosine_thresholds=(0.8,))
    assert row(nan, 0.8)["with_verifier"] == {"correct": 0, "false": 0, "false_hit_rate": None}


def test_without_the_guards_the_blocked_pairs_become_candidates():
    assert row(run(guards=False), 0.8)["candidates"] == 6


def test_the_curve_shows_the_trade_off_across_verifier_thresholds():
    curve = {c["verifier_threshold"]: c for c in run()["curve"]}
    lost = [curve[t]["lost_hits"]["k"] for t in sorted(curve)]
    stopped = [curve[t]["wrong_hits_stopped"]["k"] for t in sorted(curve)]
    assert lost == sorted(lost) and stopped == sorted(stopped)                  # a stricter verifier loses more and stops more
    assert (curve[0.1]["lost_hits"]["k"], curve[0.9]["lost_hits"]["k"]) == (0, 1)
    assert (curve[0.1]["wrong_hits_stopped"]["k"], curve[0.9]["wrong_hits_stopped"]["k"]) == (0, 2)


def test_the_kind_table_says_which_pairs_the_guards_blocked_and_how_the_verifier_scored_the_rest():
    kinds = {k["category"]: k for k in run()["by_kind"]}
    assert kinds["number"]["blocked_by_guards"] == 1 and kinds["number"]["candidates"] == 0
    assert kinds["negation"]["blocked_by_guards"] == 1
    assert (kinds["para"]["candidates"], kinds["para"]["rejected"], kinds["para"]["mean_score"]) == (2, 1, 0.55)
    assert (kinds["swap"]["candidates"], kinds["swap"]["rejected"]) == (2, 1)


def test_intervals_are_wilson_intervals_not_point_estimates():
    lost = row(run(), 0.8)["lost_hits"]
    assert lost["rate"] == 0.5 and lost["ci95"] == [0.0945, 0.9055]


def test_mismatched_lengths_are_refused():
    with pytest.raises(ValueError):
        V.evaluate(PAIRS, COS[:-1], SCORES, verifier_threshold=0.5)


# ------------------------------------------------------------------------------------------------ the report
def report_for(pairs, scores, failures=0):
    return V.build_report(pairs, [0.9] * len(pairs), scores, [0.001] * len(pairs), failures, model="org/model", revision="abc",
                          verifier_threshold=0.5, cosine_thresholds=(0.8,))


def test_qqp_pairs_get_their_own_section_and_the_contamination_warning():
    pairs = [pair("a one", "b one", True), pair("a two", "b two", False), pair("a three", "b three", True, origin="qqp")]
    rep = report_for(pairs, [0.9, 0.1, 0.9])
    assert set(rep["groups"]) == {"handwritten", "qqp"} and rep["groups"]["qqp"]["pairs"] == 1
    text = V.render(rep)
    assert "trained on these" in text and "Do not pick a threshold from them" in text
    assert "qqp" not in report_for(pairs[:2], [0.9, 0.1])["groups"]


def test_the_report_states_its_limits_and_counts_pairs_it_could_not_score():
    pairs = [pair("a one", "b one", True), pair("a two", "b two", False)]
    rep = report_for(pairs, [0.9, float("nan")], failures=1)
    text = V.render(rep)
    for needle in ("not a sample of real traffic", "no human has reviewed", "confirm it on pairs you have not looked at",
                   "1 pair(s) could not be scored", "fewer than 50", "One check took"):
        assert needle in text
    assert rep["pairs"][1]["verifier_score"] is None and rep["pairs"][0]["verifier_score"] == 0.9


# ------------------------------------------------------------------------------------------------ the command line
class FakeVerifier:
    def __init__(self, equivalent_by_question):
        self.truth, self.closed = equivalent_by_question, False

    async def score(self, question, cached_question):
        return 0.9 if self.truth[question] else 0.1

    def close(self):
        self.closed = True


def small_files(tmp_path):
    rows = [{"a": "what is the capital of france", "b": "which city is the capital of france", "equivalent": True, "category": "paraphrase"},
            {"a": "how do i read a csv file", "b": "how do i write a csv file", "equivalent": False, "category": "antonym"},
            {"a": "who painted the mona lisa", "b": "which artist painted the mona lisa", "equivalent": True, "category": "paraphrase"},
            {"a": "is rust faster than go", "b": "is go faster than rust", "equivalent": False, "category": "word_order"}]
    return write_pairs(tmp_path / "pairs.jsonl", rows), {r["b"]: r["equivalent"] for r in rows}


def test_the_command_line_writes_a_report_from_a_fake_embedder_and_verifier(tmp_path, hf_env, capsys):
    path, truth = small_files(tmp_path)
    fake = FakeVerifier(truth)
    code = V.main(["--pairs", str(path), "--cosines", "0.0", "--out", str(tmp_path / "out")], embed=words, make_verifier=lambda m, r: fake)
    assert code == 0 and fake.closed
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    row0 = report["groups"]["handwritten"]["by_cosine"][0]
    assert (row0["candidates"], row0["lost_hits"]["k"], row0["wrong_hits_stopped"]["k"], row0["wrong_hits_stopped"]["n"]) == (4, 0, 2, 2)
    assert report["latency_ms"]["checks"] == 4 and len(report["pairs"]) == 4
    assert "Cache-hit verifier on labelled question pairs" in (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "written:" in capsys.readouterr().out


def test_without_allow_download_the_run_is_forced_offline_and_with_it_the_environment_is_left_alone(tmp_path, hf_env):
    path, truth = small_files(tmp_path)
    args = ["--pairs", str(path), "--cosines", "0.0", "--out", str(tmp_path / "out")]
    V.main(args, embed=words, make_verifier=lambda m, r: FakeVerifier(truth))
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"
    hf_env.setenv("HF_HUB_OFFLINE", "0")
    hf_env.setenv("TRANSFORMERS_OFFLINE", "0")
    V.main([*args, "--allow-download"], embed=words, make_verifier=lambda m, r: FakeVerifier(truth))
    assert os.environ["HF_HUB_OFFLINE"] == "0" and os.environ["TRANSFORMERS_OFFLINE"] == "0"


def test_a_missing_model_ends_the_run_with_code_2_and_a_message_that_nothing_was_downloaded(tmp_path, hf_env, capsys):
    path, _ = small_files(tmp_path)

    def missing(model, revision):
        raise OSError("couldn't find it in the cached files")

    assert V.main(["--pairs", str(path), "--out", str(tmp_path / "out")], embed=words, make_verifier=missing) == 2
    said = capsys.readouterr().out
    assert "Nothing was downloaded" in said and "--allow-download" in said and not (tmp_path / "out").exists()


@pytest.mark.parametrize("extra", [["--threshold", "1.5"], ["--threshold", "-0.1"], ["--cosines", " , "]])
def test_nonsense_arguments_end_the_run_with_code_1_before_any_model_is_touched(tmp_path, hf_env, extra):
    path, _ = small_files(tmp_path)

    def must_not_load(model, revision):
        raise AssertionError("the verifier must not be loaded")

    assert V.main(["--pairs", str(path), *extra], embed=words, make_verifier=must_not_load) == 1


def test_a_broken_pair_file_ends_the_run_with_code_1(tmp_path, hf_env):
    path = write_pairs(tmp_path / "bad.jsonl", [{"a": "only one side here", "equivalent": True}])
    assert V.main(["--pairs", str(path)], embed=words, make_verifier=lambda m, r: None) == 1


def test_importing_the_tool_loads_no_model_library_so_offline_mode_can_still_be_set_in_time():
    code = ("import sys, eval.verifier_eval; "
            "bad = [m for m in ('huggingface_hub', 'sentence_transformers', 'torch', 'transformers') if m in sys.modules]; "
            "sys.exit(1 if bad else 0)")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).returncode == 0
