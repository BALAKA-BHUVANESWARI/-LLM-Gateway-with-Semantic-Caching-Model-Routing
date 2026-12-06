"""Routing quality: paired comparison of baseline and routed answers, with the grader that decided each one."""
import json

import pytest

from app.config import load_pricing
from app.quality.stats import sign_test
from app.routing.profiles import ProfileBook
from eval import human_review as H
from eval import routing_quality as R

GOOD = {"correctness": 5, "relevance": 5, "completeness": 5, "instruction_following": 5}
BAD = {"correctness": 2, "relevance": 5, "completeness": 4, "instruction_following": 5}


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def work(item_id, question, reference=None, kind="simple"):
    return {"id": item_id, "kind": kind, "messages": [{"role": "user", "content": question}], "reference": reference}


WORKLOAD = {w["id"]: w for w in [
    work("s1", "Question one?"), work("s2", "Question two?"), work("s3", "Question three?"), work("s4", "Question four?"),
    work("s5", "Question five?"), work("s6", "Question six?"),
    work("g1", "Sum A. Finish with 'Answer: <number>'.", "42", "complex"), work("g2", "Sum B. Finish with 'Answer: <number>'.", "1,000", "complex"),
    {"id": "m1", "kind": "context", "messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                                                  {"role": "user", "content": "c"}], "reference": None},
]}


def rec(item_id, answer, model, cost, mode, routing="rules:easy:auto"):
    return {"item_id": item_id, "answer": answer, "model": model, "cost_usd": cost, "mode": mode, "status": 200, "cache": "MISS",
            "routing": routing, "simulated": False}


def runs(routed_model="cheap-1"):
    base = {i: rec(i, f"strong answer {i}", "strong-1", 0.01, "baseline", "none:n/a:request") for i in ("s1", "s2", "s3", "s4", "s5", "s6", "m1")}
    base["g1"] = rec("g1", "Working... Answer: 42", "strong-1", 0.02, "baseline", "none:n/a:request")
    base["g2"] = rec("g2", "Working... Answer: 1000", "strong-1", 0.02, "baseline", "none:n/a:request")
    routed = {i: rec(i, f"routed answer {i}", routed_model, 0.001, "router_only") for i in ("s1", "s2", "s3", "s4", "s5", "s6", "m1")}
    routed["g1"] = rec("g1", "Answer: 42", routed_model, 0.002, "router_only", "rules:hard:auto")
    routed["g2"] = rec("g2", "Answer: 7", routed_model, 0.002, "router_only", "rules:hard:auto")
    return {"baseline": base, "router_only": routed}


def judged_for(runs_, verdicts):
    """verdicts: {(mode, item): scores or None} -> {judge: {content id: scores}}"""
    out = {}
    for (mode, i), scores in verdicts.items():
        out[H.item_id(WORKLOAD[i]["messages"][0]["content"], runs_[mode][i]["answer"])] = scores
    return {"judge-x": out}


def grader(runs_, verdicts, human=None):
    return R.Grader(WORKLOAD, human or {}, judged_for(runs_, verdicts), 4.0)


VERDICTS = {("baseline", "s1"): GOOD, ("router_only", "s1"): GOOD,        # both adequate
            ("baseline", "s2"): GOOD, ("router_only", "s2"): BAD,         # regression
            ("baseline", "s3"): BAD, ("router_only", "s3"): GOOD,         # improvement
            ("baseline", "s4"): BAD, ("router_only", "s4"): BAD,          # neither
            ("baseline", "s5"): GOOD,                                     # the routed answer was never graded
            }


def test_every_answer_is_graded_by_the_best_available_evidence_and_says_which():
    r = runs()
    human = {H.item_id("Question six?", "routed answer s6"): {**BAD}}                                  # a person says inadequate...
    g = grader(r, {**VERDICTS, ("router_only", "s6"): GOOD}, human)                                    # ...the judge says adequate
    assert g.grade("s6", "routed answer s6") == (False, "human")                                       # people outrank the judge
    assert g.grade("g1", "Answer: 42") == (True, "exact") and g.grade("g2", "Answer: 7") == (False, "exact")
    assert g.grade("g2", "Answer: 1000") == (True, "exact")                                            # "1,000" in the reference matches 1000
    assert g.grade("s1", "routed answer s1") == (True, "judge") and g.grade("s2", "routed answer s2") == (False, "judge")
    assert g.grade("s5", "routed answer s5") is None                                                   # nobody graded it: unknown, not "bad"
    assert g.grade("m1", "anything") is None                                                           # a follow-up cannot be graded out of context


def test_the_paired_analysis_counts_regressions_improvements_and_the_cost_saved():
    r = runs()
    rep = R.analyse(r, grader(r, VERDICTS), "baseline", "router_only")
    p = rep["paired"]
    assert rep["items_in_both_modes"] == 9 and rep["routed_to_a_different_model"] == 9
    assert p["pairs_graded"] == 6                                                    # s1-s4 judged, g1/g2 exact; s5 ungraded; s6 and m1 unknown
    assert (p["both_adequate"], p["regressions"], p["improvements"], p["neither"]) == (2, 2, 1, 1)
    assert p["regression_items"] == ["g2", "s2"] and p["sign_test_p"] == round(sign_test(2, 1), 4) == 1.0
    assert p["baseline"]["adequate"] == 4 and p["routed"]["adequate"] == 3
    assert p["adequacy_change"]["estimate"] == pytest.approx(-1 / 6, abs=1e-4)
    lo, hi = p["adequacy_change"]["ci95"]
    assert lo < p["adequacy_change"]["estimate"] < hi                                # six pairs: the interval is wide, as it should be
    assert rep["graded_by"] == {"judge": 9, "exact": 4, "ungraded": 5}
    assert rep["cost"]["saved_pct"] == 90.0 and rep["cost"]["baseline_usd"] == 0.11 and rep["cost"]["routed_usd"] == 0.011
    assert any("Only 6 graded pairs" in n for n in rep["notes"]) and any("Judged by an LLM" in n for n in rep["notes"])


def test_pairs_where_routing_picked_the_same_model_are_not_compared():
    r = runs(routed_model="strong-1")                                                # routing chose the baseline model everywhere
    rep = R.analyse(r, grader(r, VERDICTS), "baseline", "router_only")
    assert rep["routed_to_a_different_model"] == 0 and rep["paired"]["pairs_graded"] == 0
    assert rep["paired"]["adequacy_change"] is None and any("No pair could be graded" in n for n in rep["notes"])


def test_a_consistent_gap_is_significant_and_the_report_says_so_in_numbers():
    ids = [f"p{k}" for k in range(12)]
    wl = {i: work(i, f"Pair question {i}?") for i in ids}
    base = {i: rec(i, f"b {i}", "strong-1", 0.01, "baseline") for i in ids}
    routed = {i: rec(i, f"r {i}", "cheap-1", 0.001, "router_only") for i in ids}
    verdicts = {}
    for i in ids:
        verdicts[H.item_id(wl[i]["messages"][0]["content"], base[i]["answer"])] = GOOD
        verdicts[H.item_id(wl[i]["messages"][0]["content"], routed[i]["answer"])] = BAD     # every cheap answer is worse
    rep = R.analyse({"baseline": base, "router_only": routed}, R.Grader(wl, {}, {"j": verdicts}, 4.0), "baseline", "router_only")
    p = rep["paired"]
    assert (p["regressions"], p["improvements"]) == (12, 0) and p["sign_test_p"] < 0.001
    assert p["adequacy_change"]["estimate"] == -1.0 and rep["cost"]["saved_pct"] == 90.0
    text = R.render(rep)
    assert "-100%" in text and "12 regressions, 0 improvements" in text and "90.0% saved" in text


def agreeing_pairs(n=19, routed_price=0.001, base_price=0.01):
    """n questions where routing chose another model and both answers were judged adequate."""
    ids = [f"a{k}" for k in range(n)]
    wl = {i: work(i, f"Agreeing question {i}?") for i in ids}
    base = {i: rec(i, f"b {i}", "strong-1", base_price, "baseline", "none:n/a:request") for i in ids}
    routed = {i: rec(i, f"r {i}", "cheap-1", routed_price, "router_only") for i in ids}
    verdicts = {}
    for i in ids:
        verdicts[H.item_id(wl[i]["messages"][0]["content"], base[i]["answer"])] = GOOD
        verdicts[H.item_id(wl[i]["messages"][0]["content"], routed[i]["answer"])] = GOOD
    return R.analyse({"baseline": base, "router_only": routed}, R.Grader(wl, {}, {"j": verdicts}, 4.0), "baseline", "router_only")


def test_nineteen_agreeing_pairs_are_not_reported_as_certain():
    """Found on real data: a bootstrap of the differences printed 'change +0% (CI +0% to +0%)' for 19 pairs that all agreed."""
    rep = agreeing_pairs()
    change = rep["paired"]["adequacy_change"]
    assert change["estimate"] == 0.0 and change["ci95"][0] < -0.15 and change["ci95"][1] > 0.15
    text = R.render(rep)
    assert "0 regressions, 0 improvements" in text and "-17%" in text and "+17%" in text


def test_routing_that_costs_more_than_the_baseline_is_called_that_and_not_a_negative_saving():
    """Found on real data: the report said '(-71.7% saved)' when the 'cheap' tier's listed prices made the routed answers dearer."""
    rep = agreeing_pairs(routed_price=0.017, base_price=0.01)
    assert rep["cost"]["saved_pct"] == -70.0
    text = R.render(rep)
    assert "70.0% MORE expensive, nothing saved" in text and "% saved" not in text
    assert any("cost 70.0% MORE" in n for n in rep["notes"])
    cheaper = agreeing_pairs(routed_price=0.001, base_price=0.01)
    assert cheaper["cost"]["saved_pct"] == 90.0 and "MORE expensive" not in R.render(cheaper) and not any("MORE" in n for n in cheaper["notes"])


def test_priors_are_compared_with_what_was_measured_but_only_when_there_is_enough_to_compare():
    pricing = load_pricing("config/pricing.yaml")
    book = ProfileBook(pricing)                                                      # gpt-4o-mini: easy prior 0.92
    ids = [f"e{k}" for k in range(12)]
    wl = {i: work(i, f"Easy question {i}?") for i in ids}
    base = {i: rec(i, f"b {i}", "gpt-4o", 0.01, "baseline", "none:n/a:request") for i in ids}
    routed = {i: rec(i, f"r {i}", "gpt-4o-mini", 0.001, "router_only") for i in ids}

    def cells(ok_count):
        v = {H.item_id(wl[i]["messages"][0]["content"], routed[i]["answer"]): (GOOD if k < ok_count else BAD) for k, i in enumerate(ids)}
        v.update({H.item_id(wl[i]["messages"][0]["content"], base[i]["answer"]): GOOD for i in ids})
        rep = R.analyse({"baseline": base, "router_only": routed}, R.Grader(wl, {}, {"j": v}, 4.0), "baseline", "router_only", priors=book)
        return rep["routed_model_quality"]

    (low,) = cells(3)                                                                # 3 of 12 adequate vs a prior of 0.92
    assert (low["model"], low["complexity"], low["prior"], low["graded"], low["adequate"]) == ("gpt-4o-mini", "easy", 0.92, 12, 3)
    assert low["verdict"] == "prior looks too optimistic"
    (fine,) = cells(12)
    assert fine["verdict"] == "consistent with the prior"                            # 12/12: the interval still reaches below 0.92 -> no claim
    book_few = R.analyse({"baseline": {i: base[i] for i in ids[:5]}, "router_only": {i: routed[i] for i in ids[:5]}},
                         R.Grader(wl, {}, {"j": {H.item_id(wl[i]["messages"][0]["content"], routed[i]["answer"]): BAD for i in ids[:5]}}, 4.0),
                         "baseline", "router_only", priors=book)["routed_model_quality"][0]
    assert book_few["verdict"] == "too few graded answers to compare"


def test_unknown_models_have_no_prior_to_compare_and_do_not_crash():
    r = runs()
    rep = R.analyse(r, grader(r, VERDICTS), "baseline", "router_only", priors=ProfileBook(load_pricing("config/pricing.yaml")))
    assert all("prior" not in cell for cell in rep["routed_model_quality"])         # cheap-1 is not a model in the pricing file


def test_complexity_comes_from_the_routing_label():
    assert R.complexity_of({"routing": "rules:hard:auto"}) == "hard" and R.complexity_of({"routing": "none:n/a:request"}) == "n/a"
    assert R.complexity_of({"routing": "cache"}) == "n/a" and R.complexity_of({}) == "n/a"


def test_only_successful_cold_cache_misses_count_as_answers_a_model_wrote(tmp_path):
    write_jsonl(tmp_path / "baseline_cold.jsonl", [rec("a", "ok", "m", 0, "baseline"), {**rec("b", "x", "m", 0, "baseline"), "status": 500},
                                                    {**rec("c", "", "m", 0, "baseline")}, {**rec("d", "hit", "m", 0, "baseline"), "cache": "HIT-SEMANTIC"}])
    write_jsonl(tmp_path / "baseline_warm.jsonl", [rec("e", "warm", "m", 0, "baseline")])                                 # warm phase: not read
    assert set(R.load_runs(tmp_path)["baseline"]) == {"a"}


def test_command_line_round_trip(tmp_path, capsys):
    r = runs()
    raw = tmp_path / "raw"
    write_jsonl(raw / "baseline_cold.jsonl", list(r["baseline"].values()))
    write_jsonl(raw / "router_only_cold.jsonl", list(r["router_only"].values()))
    write_jsonl(tmp_path / "workload.jsonl", list(WORKLOAD.values()))
    human = tmp_path / "human"
    judged_rows = [{"id": iid, "judge_model": "judge-x", "scores": scores} for iid, scores in judged_for(r, VERDICTS)["judge-x"].items()]
    write_jsonl(human / "judged-judge-x.jsonl", judged_rows)
    out = tmp_path / "report.json"
    code = R.main(["--raw", str(raw), "--workload", str(tmp_path / "workload.jsonl"), "--human-dir", str(human), "--profiles", "", "--json", str(out)])
    assert code == 0
    text = capsys.readouterr().out
    assert "Routing quality: router_only vs baseline" in text and "answers graded by: exact 4, judge 9, ungraded 5" in text
    assert json.loads(out.read_text())["paired"]["regression_items"] == ["g2", "s2"]
    assert R.main(["--raw", str(tmp_path / "empty"), "--workload", str(tmp_path / "workload.jsonl"), "--human-dir", str(human)]) == 1
