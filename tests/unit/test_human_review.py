"""Human review tooling: the queue, the blind page, label validation, the agreement report and judging the queue."""
import asyncio
import json
import re

import pytest

from app.config import load_pricing
from app.errors import ProviderError
from app.providers.base import Completion
from app.quality import judge as J
from eval import human_review as H
from eval.review_page import embed_json, queue_id, render_page

PRICING = load_pricing("config/pricing.yaml")
GOOD = {"correctness": 5, "relevance": 5, "completeness": 5, "instruction_following": 5}
BAD = {"correctness": 2, "relevance": 5, "completeness": 4, "instruction_following": 5}
GOOD_JSON, BAD_JSON = json.dumps(GOOD), json.dumps(BAD)


def run(coro):
    return asyncio.run(coro)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def raw_record(item_id, answer, model="strong-1", cache="MISS", status=200, mode="baseline", kind="simple"):
    return {"item_id": item_id, "answer": answer, "model": model, "cache": cache, "status": status, "mode": mode, "kind": kind}


@pytest.fixture
def data(tmp_path):
    """A tiny workload and raw benchmark folder: single-turn items with and without a reference, a follow-up, a system prompt."""
    workload = [
        {"id": "q1", "kind": "simple", "messages": [{"role": "user", "content": "What is 2+2?"}], "reference": "4"},
        {"id": "q2", "kind": "simple", "messages": [{"role": "user", "content": "Name a colour."}], "reference": None},
        {"id": "q3", "kind": "simple", "messages": [{"role": "user", "content": "And its cube?"}, {"role": "assistant", "content": "x"},
                                                      {"role": "user", "content": "ok"}], "reference": None},
        {"id": "q4", "kind": "system", "messages": [{"role": "system", "content": "Answer in French."}, {"role": "user", "content": "Hi"}], "reference": None},
        {"id": "q5", "kind": "simple", "messages": [{"role": "user", "content": "Capital of Peru?"}], "reference": "Lima"},
    ]
    write_jsonl(tmp_path / "workload.jsonl", workload)
    raw = tmp_path / "raw"
    write_jsonl(raw / "baseline_cold.jsonl", [raw_record("q1", "4"), raw_record("q2", "Blue"), raw_record("q3", "27"),
                                             raw_record("q4", "Salut"), raw_record("q5", "Lima", status=500), raw_record("q5", "")])
    write_jsonl(raw / "router_only_cold.jsonl", [raw_record("q1", "4", model="cheap-1", mode="router_only"),     # same text as baseline: one item
                                                raw_record("q2", "Red", model="cheap-1", mode="router_only"),
                                                raw_record("q1", "cached", cache="HIT-EXACT", mode="router_only")])
    return tmp_path


def items_of(data):
    return H.items_from_raw([data / "raw"], data / "workload.jsonl")


# ------------------------------------------------------------------------------------------------ queue
def test_item_ids_come_from_the_content_only():
    assert H.item_id("q", "a") == H.item_id("q", "a") and H.item_id("q", "a") != H.item_id("q", "b") and H.item_id("q", "a") != H.item_id("p", "a")
    assert len(H.item_id("q", "a")) == 12


def test_raw_answers_become_items_only_when_a_model_wrote_them_for_a_single_plain_question(data):
    items = items_of(data)
    by_answer = {(i["question"], i["answer"]): i for i in items}
    assert set(by_answer) == {("What is 2+2?", "4"), ("Name a colour.", "Blue"), ("Name a colour.", "Red")}   # no follow-up, no system prompt,
    assert len(items) == 3                                                                                  # no failure, no cache hit, no duplicate
    four = by_answer[("What is 2+2?", "4")]
    assert four["reference"] == "4" and by_answer[("Name a colour.", "Blue")]["reference"] is None
    assert four["meta"]["model"] == "strong-1" and four["meta"]["source"] == "raw"          # kept for analysis, not for the reviewer


def test_selection_is_deterministic_balanced_across_models_and_never_oversized():
    items = [{"id": f"s{i}", "meta": {"source": "raw", "model": "strong"}} for i in range(20)] + \
            [{"id": f"c{i}", "meta": {"source": "raw", "model": "cheap"}} for i in range(4)]
    a = H.select(items, 8, seed=1)
    assert [i["id"] for i in a] == [i["id"] for i in H.select(items, 8, seed=1)] and [i["id"] for i in a] != [i["id"] for i in H.select(items, 8, seed=2)]
    assert sum(i["meta"]["model"] == "cheap" for i in a) == 4                           # the small group is fully represented, not drowned
    assert len(H.select(items, 100)) == 24 and len({i["id"] for i in a}) == 8


def test_calibration_rows_keep_the_assistant_scores_in_meta(tmp_path):
    write_jsonl(tmp_path / "cal.jsonl", [{"question": "q", "answer": "a", "reference": None, "human": GOOD, "human_reviewed": False}])
    (item,) = H.items_from_calibration(tmp_path / "cal.jsonl")
    assert item["meta"] == {"source": "calibration", "model": "", "assistant_scores": GOOD} and item["reference"] is None


# ------------------------------------------------------------------------------------------------ the page
def hostile_items():
    attack = 'x</script><img src=x onerror=alert(1)> & <b>bold</b>   end'
    return [{"id": "i1", "question": attack, "answer": attack, "reference": "ref </script>", "meta": {"source": "raw", "model": "SECRET-MODEL-NAME"}},
            {"id": "i2", "question": "plain?", "answer": "plain.", "reference": None, "meta": {"source": "calibration", "model": "",
                                                                                              "assistant_scores": GOOD}}]


def test_the_page_is_blind_and_makes_no_requests():
    page = render_page(hostile_items())
    for leaked in ("SECRET-MODEL-NAME", "assistant_scores", "calibration", '"meta"', "judge"):
        assert leaked not in page
    assert "default-src 'none'" in page and "http://" not in page and "https://" not in page and "fetch(" not in page and "XMLHttpRequest" not in page


def test_hostile_text_cannot_break_out_of_the_data_block_and_survives_intact():
    page = render_page(hostile_items())
    assert page.count("</script>") == 2 and "<img src=x" not in page and "<b>bold</b>" not in page      # only the page's own two script tags
    block = re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S).group(1)
    data = json.loads(block)
    assert data["items"][0]["answer"] == hostile_items()[0]["answer"] and data["items"][0]["reference"] == "ref </script>"
    assert set(data["items"][0]) == {"id", "question", "answer", "reference"} and data["queue_id"] == queue_id(hostile_items())
    assert [c["key"] for c in data["criteria"]] == J.CRITERIA and data["rubric_version"] == J.RUBRIC_VERSION
    assert "textContent" in page and "innerHTML" not in page                                           # shown as text, never parsed as markup


def test_embed_json_escapes_everything_that_could_close_or_open_a_tag():
    out = embed_json({"t": "</script><!-- & <x>   "})
    assert "<" not in out and ">" not in out and "&" not in out and " " not in out and " " not in out
    assert json.loads(out) == {"t": "</script><!-- & <x>   "}


def test_the_queue_id_ignores_order_but_not_content():
    a, b, c = {"id": "a"}, {"id": "b"}, {"id": "c"}
    assert queue_id([a, b]) == queue_id([b, a]) and queue_id([a, b]) != queue_id([a, c])


# ------------------------------------------------------------------------------------------------ labels
def line(**over):
    row = {"id": "i1", "reviewer": "alice", "scores": dict(GOOD), "note": "ok", "at": "2026-12-03T10:00:00Z"}
    row.update(over)
    return json.dumps(row)


def test_valid_labels_are_accepted_and_normalised():
    labels, problems = H.parse_labels(line() + "\n\n" + line(id="i2", reviewer="bob.2"), {"i1", "i2"})
    assert problems == [] and [(l["id"], l["reviewer"]) for l in labels] == [("i1", "alice"), ("i2", "bob.2")]
    assert labels[0]["scores"] == GOOD and set(labels[0]) == {"id", "reviewer", "scores", "note", "at"}


@pytest.mark.parametrize("bad, fragment", [
    ("not json", "not valid JSON"),
    ("[1, 2]", "not an object"),
    (line(id="zzz"), "not in the queue"),
    (line(reviewer="al ice"), "reviewer"),
    (line(reviewer="x" * 41), "reviewer"),
    (line(reviewer=None), "reviewer"),
    (line(scores={**GOOD, "correctness": 4.5}), "integers 1-5"),
    (line(scores={**GOOD, "correctness": True}), "integers 1-5"),
    (line(scores={**GOOD, "correctness": 0}), "integers 1-5"),
    (line(scores={**GOOD, "relevance": 6}), "integers 1-5"),
    (line(scores={"correctness": 5, "relevance": 5, "completeness": 5}), "integers 1-5"),
    (line(scores={**GOOD, "style": 3}), "integers 1-5"),
    (line(note="n" * 2001), "note"),
])
def test_anything_malformed_is_reported_with_its_line_number_and_not_imported(bad, fragment):
    labels, problems = H.parse_labels(line() + "\n" + bad, {"i1"})
    assert len(labels) == 1 and len(problems) == 1 and problems[0].startswith("line 2:") and fragment in problems[0]


def test_merging_keeps_one_label_per_item_and_reviewer_and_lets_a_reviewer_correct_themselves():
    first, _, _ = H.merge_labels([], [{"id": "i1", "reviewer": "alice", "scores": GOOD, "note": "", "at": ""}])
    merged, added, replaced = H.merge_labels(first, [{"id": "i1", "reviewer": "alice", "scores": BAD, "note": "changed my mind", "at": ""},
                                                     {"id": "i1", "reviewer": "bob", "scores": GOOD, "note": "", "at": ""}])
    assert (added, replaced, len(merged)) == (1, 1, 2)
    alice = next(l for l in merged if l["reviewer"] == "alice")
    assert alice["scores"] == BAD and "imported_at" in alice


def test_consensus_is_the_mean_and_the_adequacy_boundary_is_four():
    labels = [{"id": "i1", "reviewer": "a", "scores": {**GOOD, "correctness": 4}}, {"id": "i1", "reviewer": "b", "scores": {**GOOD, "correctness": 3}},
              {"id": "i2", "reviewer": "a", "scores": GOOD}]
    cons = H.consensus(labels)
    assert cons["i1"]["correctness"] == 3.5 and cons["i2"] == GOOD
    assert H.is_adequate(cons["i2"]) and not H.is_adequate(cons["i1"])                  # reviewers split 4/3: in doubt, not adequate
    assert H.is_adequate({**GOOD, "correctness": 4, "relevance": 4}) and not H.is_adequate({**GOOD, "relevance": 3.99})
    assert H.is_adequate({**GOOD, "completeness": 1, "instruction_following": 1})       # incompleteness alone does not make an answer wrong


# ------------------------------------------------------------------------------------------------ the report
def labelled(n_good, n_bad, reviewer="alice"):
    queue = [{"id": f"i{k}", "question": "q", "answer": "a", "meta": {}} for k in range(n_good + n_bad)]
    labels = [{"id": f"i{k}", "reviewer": reviewer, "scores": GOOD if k < n_good else BAD} for k in range(n_good + n_bad)]
    return queue, labels


def test_without_labels_the_report_says_nothing_was_measured():
    r = H.build_report([{"id": "i1"}], [], {})
    assert r["items_reviewed"] == 0 and r["enough_to_judge_the_judge"] is False and any("No human labels" in n for n in r["notes"])
    assert "NOTE: No human labels" in H.render_report(r)


def test_a_perfect_judge_on_a_small_set_still_gets_a_wide_interval_and_a_warning():
    queue, labels = labelled(6, 4)
    judged = {"perfect": {l["id"]: l["scores"] for l in labels}}
    r = H.build_report(queue, labels, judged)
    (j,) = r["judges"]
    assert j["adequacy"]["accuracy"]["rate"] == 1.0 and j["adequacy"]["kappa"]["kappa"] == 1.0
    assert j["adequacy"]["false_adequate"]["rate"] == 0.0 and j["adequacy"]["false_adequate"]["ci95"][1] > 0.3     # 0/4 is not "never"
    assert r["enough_to_judge_the_judge"] is False and any("Too little" in n for n in r["notes"]) and any("One reviewer" in n for n in r["notes"])


def test_a_judge_that_approves_everything_is_caught_by_the_false_adequate_rate():
    queue, labels = labelled(20, 20)
    judged = {"yes-man": {l["id"]: GOOD for l in labels}, "grumpy": {l["id"]: BAD for l in labels}}
    r = H.build_report(queue, labels, judged)
    yes, grumpy = (next(j for j in r["judges"] if j["judge"] == n)["adequacy"] for n in ("yes-man", "grumpy"))
    assert yes["false_adequate"]["rate"] == 1.0 and yes["false_inadequate"]["rate"] == 0.0 and yes["accuracy"]["rate"] == 0.5
    assert grumpy["false_adequate"]["rate"] == 0.0 and grumpy["false_inadequate"]["rate"] == 1.0
    assert (yes["human_adequate"], yes["human_inadequate"]) == (20, 20) and r["enough_to_judge_the_judge"] is True
    text = H.render_report(r)
    assert "FALSE ADEQUATE" in text and "100.0% (20/20" in text


def test_unscored_judge_items_are_counted_not_guessed():
    queue, labels = labelled(5, 5)
    ids = [l["id"] for l in labels]
    judged = {"flaky": {**{i: GOOD for i in ids[:4]}, **{i: None for i in ids[4:]}}}
    (j,) = H.build_report(queue, labels, judged)["judges"]
    assert j["items"] == 4 and j["unscored"] == 6


def test_reviewer_agreement_needs_five_shared_items_and_reports_kappa():
    queue, a = labelled(10, 10, "alice")
    b = [{**l, "reviewer": "bob"} for l in a[:12]]                                      # 12 shared items, identical ratings
    r = H.build_report(queue, a + b, {})
    (pair,) = r["between_reviewers"]
    assert pair["reviewers"] == ["alice", "bob"] and pair["items"] == 12 and pair["adequacy_agreement"] == 1.0
    assert pair["adequacy_kappa"]["kappa"] == 1.0 and pair["weighted_kappa"]["correctness"] == 1.0
    assert H.build_report(queue, a + [{**l, "reviewer": "bob"} for l in a[:4]], {})["between_reviewers"] == []     # only 4 shared: not reported
    assert not any("One reviewer" in n for n in r["notes"])


# ------------------------------------------------------------------------------------------------ judging the queue
class Scripted:
    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), 0

    async def complete(self, request, model):
        self.calls += 1
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return Completion(out, "stop", 100, 20)


def judge_with(outputs, **kw):
    async def no_sleep(_):
        return None
    provider = Scripted(outputs)
    return J.Judge(provider, "mock-strong", PRICING, sleep=no_sleep, **kw), provider


QUEUE = [{"id": f"i{k}", "question": f"question number {k}", "answer": f"answer {k}", "reference": None} for k in range(5)]


def test_judging_writes_one_line_per_item_with_scores_and_no_text(tmp_path):
    judge, provider = judge_with([GOOD_JSON, BAD_JSON, GOOD_JSON, GOOD_JSON, GOOD_JSON])
    out = tmp_path / "judged-x.jsonl"
    stats = run(H.run_judge(QUEUE, judge, out, say=lambda *_: None))
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert stats["scored"] == 5 and stats["failed"] == 0 and stats["stopped"] is None and stats["remaining"] == 0 and stats["tokens"] == 600
    assert [r["id"] for r in rows] == [q["id"] for q in QUEUE] and rows[1]["scores"] == BAD
    assert all(r["judge_model"] == "mock-strong" and r["rubric_version"] == J.RUBRIC_VERSION for r in rows)
    assert "question number" not in out.read_text(encoding="utf-8") and "answer 0" not in out.read_text(encoding="utf-8")


def test_an_interrupted_judging_run_resumes_and_does_not_pay_twice(tmp_path):
    out = tmp_path / "judged-x.jsonl"
    judge, _ = judge_with([GOOD_JSON, GOOD_JSON])
    run(H.run_judge(QUEUE[:2], judge, out, say=lambda *_: None))
    judge2, provider2 = judge_with([GOOD_JSON] * 3)
    stats = run(H.run_judge(QUEUE, judge2, out, say=lambda *_: None))
    assert provider2.calls == 3 and stats["scored"] == 3 and len(out.read_text(encoding="utf-8").splitlines()) == 5


def test_judging_stops_when_the_budget_is_spent_and_when_the_provider_keeps_failing(tmp_path):
    judge, provider = judge_with([GOOD_JSON] * 5, budget=J.JudgeBudget(max_tokens=150))
    stats = run(H.run_judge(QUEUE, judge, tmp_path / "a.jsonl", say=lambda *_: None))
    assert stats["scored"] == 2 and "budget" in stats["stopped"] and stats["remaining"] == 3 and provider.calls == 2

    down = ProviderError("groq", "limit", kind="auth", status_code=401)
    judge2, provider2 = judge_with([down] * 5)
    stats2 = run(H.run_judge(QUEUE, judge2, tmp_path / "b.jsonl", say=lambda *_: None))
    assert stats2["failed"] == 3 and "provider failures in a row" in stats2["stopped"] and provider2.calls == 3     # did not hammer a dead provider


def test_judged_files_are_found_by_model_name_and_unsafe_names_are_neutralised(tmp_path):
    assert H.judged_path(tmp_path, "openai/gpt-oss-120b").name == "judged-openai_gpt-oss-120b.jsonl"
    write_jsonl(H.judged_path(tmp_path, "m1"), [{"id": "i1", "judge_model": "m1", "scores": GOOD}, {"id": "i2", "judge_model": "m1", "scores": None}])
    write_jsonl(H.judged_path(tmp_path, "m2"), [{"id": "i1", "judge_model": "m2", "scores": BAD}])
    assert set(H.load_judged(tmp_path)) == {"m1", "m2"} and H.load_judged(tmp_path, "m2") == {"m2": {"i1": BAD}}
    assert H.load_judged(tmp_path)["m1"]["i2"] is None


# ------------------------------------------------------------------------------------------------ the command line, end to end
def cli(data, *args):
    return H.main(["--out-dir", str(data / "human"), *map(str, args)])


def test_build_import_report_flow(data, capsys):
    assert cli(data, "build", "--from-raw", data / "raw", "--workload", data / "workload.jsonl", "--n", "10") == 0
    queue = H.read_jsonl(data / "human" / "queue.jsonl")
    assert len(queue) == 3 and (data / "human" / "review.html").exists()
    ids = {q["answer"]: q["id"] for q in queue}
    good = "\n".join(json.dumps({"id": ids[a], "reviewer": "alice", "scores": GOOD, "note": "", "at": "t"}) for a in ("4", "Blue", "Red"))
    labels_file = data / "labels-alice.jsonl"
    labels_file.write_text(good + "\n", encoding="utf-8")
    assert cli(data, "import", labels_file) == 0
    assert len(H.read_jsonl(data / "human" / "labels.jsonl")) == 3
    assert cli(data, "import", labels_file) == 0 and len(H.read_jsonl(data / "human" / "labels.jsonl")) == 3          # re-import replaces
    report_json = data / "report.json"
    assert cli(data, "report", "--json", report_json) == 0
    out = capsys.readouterr().out
    assert "reviewed 3" in out and "alice (3)" in out and json.loads(report_json.read_text())["items_reviewed"] == 3


def test_an_invalid_label_file_imports_nothing_unless_told_to(data, capsys):
    cli(data, "build", "--from-raw", data / "raw", "--workload", data / "workload.jsonl")
    queue = H.read_jsonl(data / "human" / "queue.jsonl")
    rows = [json.dumps({"id": queue[0]["id"], "reviewer": "alice", "scores": GOOD}), json.dumps({"id": "nope", "reviewer": "alice", "scores": GOOD})]
    f = data / "mixed.jsonl"
    f.write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert cli(data, "import", f) == 1 and H.read_jsonl(data / "human" / "labels.jsonl") == []
    assert "nothing imported" in capsys.readouterr().out
    assert cli(data, "import", "--skip-invalid", f) == 0 and len(H.read_jsonl(data / "human" / "labels.jsonl")) == 1


def test_rebuilding_never_orphans_labels_and_extending_keeps_them_valid(data):
    cli(data, "build", "--from-raw", data / "raw", "--workload", data / "workload.jsonl", "--n", "2")
    first = H.read_jsonl(data / "human" / "queue.jsonl")
    assert len(first) == 2
    H.write_jsonl(data / "human" / "labels.jsonl", [{"id": first[0]["id"], "reviewer": "alice", "scores": GOOD}])
    assert cli(data, "build", "--from-raw", data / "raw", "--workload", data / "workload.jsonl") == 1          # refuses: labels exist
    assert H.read_jsonl(data / "human" / "queue.jsonl") == first
    assert cli(data, "build", "--from-raw", data / "raw", "--workload", data / "workload.jsonl", "--extend", "--n", "5") == 0
    extended = H.read_jsonl(data / "human" / "queue.jsonl")
    assert [i["id"] for i in extended[:2]] == [i["id"] for i in first] and len(extended) == 3 and len({i["id"] for i in extended}) == 3


def test_calibration_labels_can_be_checked_against_the_humans(data, capsys):
    write_jsonl(data / "cal.jsonl", [{"question": f"cal question {k}", "answer": f"cal answer {k}", "reference": None,
                                     "human": GOOD if k % 2 else BAD, "human_reviewed": False} for k in range(6)])
    cli(data, "build", "--calibration", "--calibration-file", data / "cal.jsonl", "--from-raw", data / "raw", "--workload", data / "workload.jsonl")
    queue = H.read_jsonl(data / "human" / "queue.jsonl")
    cal = [q for q in queue if q["meta"]["source"] == "calibration"]
    human = "\n".join(json.dumps({"id": q["id"], "reviewer": "alice", "scores": q["meta"]["assistant_scores"]}) for q in cal)
    (data / "l.jsonl").write_text(human + "\n", encoding="utf-8")
    cli(data, "import", data / "l.jsonl")
    cli(data, "report", "--calibration-check")
    out = capsys.readouterr().out
    assert "assistant-written calibration labels" in out and "6 items compared" in out
