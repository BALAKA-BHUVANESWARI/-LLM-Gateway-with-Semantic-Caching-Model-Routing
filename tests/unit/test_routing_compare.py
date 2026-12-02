"""router/compare.py on synthetic data: no downloads, no sentence-transformers model."""
import hashlib
import random
import re

import numpy as np
import pytest

from app.config import RoutingConfig, load_pricing
from app.routing.profiles import load_profiles
from app.routing.router import ModelRouter
from app.schemas.chat import ChatCompletionRequest
from router import compare as C

PRICING = load_pricing("config/pricing.yaml")
PROFILES = load_profiles("config/model_profiles.yaml", PRICING)
WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima", "mike",
         "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray", "yankee",
         "zulu", "ant", "bee", "cat", "dog", "elk", "fox", "gnu", "hen", "ibis"]


def easy(w):
    return f"What is the capital of {w}?"


def hard(w):
    return f"Explain in detail the trade-offs and architecture of the {w} distributed consensus protocol and justify your design."


def items(dataset, n_easy, n_hard, offset=0):
    return ([C.Item(easy(WORDS[(offset + i) % len(WORDS)] + str(i)), "easy", dataset) for i in range(n_easy)]
            + [C.Item(hard(WORDS[(offset + i) % len(WORDS)] + str(i)), "hard", dataset) for i in range(n_hard)])


def fake_embed(texts):
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norm == 0, 1, norm)


# ---- dataset builders ---------------------------------------------------------------------------------------
def test_mcq_text_lists_the_options_the_way_a_user_would_paste_them():
    assert C.mcq_text(" Which? ", ["x", " y "]) == "Which?\nA. x\nB. y"
    assert C.mcq_text("Q", ["x", "y"], ["1", "2"]) == "Q\n1. x\n2. y"


def test_arc_easy_and_challenge_become_easy_and_hard():
    row = {"question": "Why is the sky blue?", "choices": {"text": ["a", "b"], "label": ["A", "B"]}}
    out = C.build_arc([row], [row])
    assert [(i.label, i.dataset) for i in out] == [("easy", "arc"), ("hard", "arc")]
    assert out[0].text == "Why is the sky blue?\nA. a\nB. b"


def test_math_levels_one_two_are_easy_and_four_five_are_hard_and_the_rest_is_dropped():
    rows = [{"problem": f"p{lv}", "level": f"Level {lv}", "type": "algebra"} for lv in (1, 2, 3, 4, 5)]
    rows.append({"problem": "odd", "level": "Level ?", "type": "algebra"})
    got = {i.text: i.label for i in C.build_math(rows)}
    assert got == {"p1": "easy", "p2": "easy", "p4": "hard", "p5": "hard"}


@pytest.mark.parametrize("subject, label", [
    ("high_school_biology", "easy"), ("elementary_mathematics", "easy"), ("college_physics", "hard"),
    ("professional_law", "hard"), ("anatomy", None), ("philosophy", None),
])
def test_mmlu_difficulty_is_the_education_level_named_in_the_subject(subject, label):
    assert C.mmlu_label(subject) == label


def test_mmlu_items_skip_subjects_without_a_level():
    rows = [{"question": "q", "subject": s, "choices": ["a", "b", "c", "d"]} for s in ("college_biology", "anatomy")]
    out = C.build_mmlu(rows)
    assert len(out) == 1 and out[0].label == "hard" and out[0].stratum == "college_biology" and "D. d" in out[0].text


def test_workload_items_are_first_requests_with_a_router_label_and_their_last_user_message():
    rows = [
        {"phase": "first", "router_label": "easy", "kind": "simple", "messages": [{"role": "user", "content": "hi there"}]},
        {"phase": "follow", "router_label": "easy", "kind": "repeat", "messages": [{"role": "user", "content": "again"}]},
        {"phase": "first", "router_label": None, "kind": "adversarial", "messages": [{"role": "user", "content": "x"}]},
        {"phase": "first", "router_label": "hard", "kind": "coding",
         "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "write code"}]},
    ]
    assert [(i.text, i.label) for i in C.build_workload(rows)] == [("hi there", "easy"), ("write code", "hard")]


# ---- sampling ---------------------------------------------------------------------------------------------------
def test_stratified_sampling_spreads_the_sample_over_strata_and_is_reproducible():
    pool = [C.Item(f"{s}-{i}", "easy", "d", s) for s in "abc" for i in range(40)]
    one = C.stratified_sample(pool, 30, random.Random(1))
    assert len(one) == 30 and {s: sum(i.stratum == s for i in one) for s in "abc"} == {"a": 10, "b": 10, "c": 10}
    assert one == C.stratified_sample(pool, 30, random.Random(1))
    assert one != C.stratified_sample(pool, 30, random.Random(2))
    assert len(C.stratified_sample(pool[:5], 30, random.Random(1))) == 5          # never more than exist


def test_select_drops_duplicates_and_training_texts_and_caps_each_class():
    pool = [C.Item("Same  question", "easy", "d"), C.Item("same question", "easy", "d"), C.Item("in training", "easy", "d"),
            *[C.Item(f"easy {i}", "easy", "d") for i in range(10)], *[C.Item(f"hard {i}", "hard", "d") for i in range(10)]]
    out = C.select(pool, 4, random.Random(0), exclude=["IN TRAINING"])
    assert sum(i.label == "easy" for i in out) == 4 and sum(i.label == "hard" for i in out) == 4
    assert "in training" not in {i.text for i in out}
    everything = C.select(pool, 100, random.Random(0), exclude=["IN TRAINING"])
    texts = [i.text for i in everything]
    assert len(texts) == len({" ".join(t.lower().split()) for t in texts}) == 21     # one "same question", no training text


# ---- metrics ----------------------------------------------------------------------------------------------------
def test_binary_metrics_for_a_known_confusion_matrix():
    y = ["hard"] * 4 + ["easy"] * 6
    pred = ["hard", "hard", "hard", "easy", "hard", "easy", "easy", "easy", "easy", "easy"]
    m = C.binary_metrics(y, pred, score=[9, 8, 7, 1, 6, 0, 0, 0, 0, 0], p_hard=[1, 1, 1, 0, 1, 0, 0, 0, 0, 0])
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 1, 1, 5)
    assert m["accuracy"] == pytest.approx(0.8) and m["precision_hard"] == pytest.approx(0.75) and m["recall_hard"] == pytest.approx(0.75)
    assert m["f1_hard"] == pytest.approx(0.75) and m["balanced_accuracy"] == pytest.approx((0.75 + 5 / 6) / 2)
    assert m["auc"] == pytest.approx(23 / 24)                                          # 23 of the 24 hard/easy pairs are ranked correctly
    assert m["brier"] == pytest.approx(2 / 10)                                         # two wrong 0/1 probabilities out of ten


def test_auc_is_undefined_for_one_class_and_chance_for_a_constant_score():
    assert C.binary_metrics(["easy", "easy"], ["easy", "easy"], score=[0.1, 0.2])["auc"] is None
    assert C.binary_metrics(["easy", "hard"] * 5, ["easy"] * 10, score=[1.0] * 10)["auc"] == pytest.approx(0.5)


def test_bootstrap_is_paired_and_intervals_contain_the_estimate():
    boot = C.Boot({"a": 200, "b": 50}, n_boot=300, seed=1)
    right = np.array([True] * 150 + [False] * 50)
    lo, hi = C.interval(boot.accuracy("a", right))
    assert lo < 0.75 < hi
    assert np.all(boot.accuracy("a", right) - boot.accuracy("a", right) == 0)         # same resamples for every classifier
    macro = boot.macro(["a", "b"], {"a": right, "b": np.ones(50, bool)})
    assert macro.shape == (300,) and 0.8 < macro.mean() < 0.95


def test_hybrid_labels_match_what_the_router_does_with_ml_min_confidence():
    texts = [easy("x"), easy("y"), hard("z"), hard("w")]
    ml = C.Preds(["hard", "easy", "easy", "hard"], [0.9, 0.2, 0.45, 0.55], [0.9, 0.2, 0.45, 0.55])
    rules = C.rules_preds(texts)
    floor = 0.7
    expected = C.hybrid_preds(ml, rules, floor).labels
    router = ModelRouter(RoutingConfig(classifier="ml", ml_min_confidence=floor), PRICING, {"mock"},
                         ml=C.Replay(C.replay_table(texts, ml)))
    got = [router.classify(ChatCompletionRequest(messages=[{"role": "user", "content": t}]))[0].label for t in texts]
    assert got == expected
    assert expected[:2] == ["hard", "easy"]                                            # confident ml predictions stand
    assert expected[2:] == rules.labels[2:]                                            # doubtful ones are handed to the rules


def test_models_label_hard_from_p_hard_and_keep_the_probability():
    class Fixed:
        def p_hard(self, texts):
            return np.array([0.5, 0.49, 0.99])

    p = C.model_preds(Fixed(), ["a", "b", "c"])
    assert p.labels == ["hard", "easy", "hard"] and p.p_hard == p.score == pytest.approx([0.5, 0.49, 0.99])


# ---- decisions -------------------------------------------------------------------------------------------------
def test_tier_models_need_both_tiers():
    assert C.tier_models(PRICING, ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]) == ("openai/gpt-oss-20b", "openai/gpt-oss-120b")
    with pytest.raises(ValueError, match="cheap and one strong"):
        C.tier_models(PRICING, ["gpt-4o"])


def test_decision_stats_count_under_and_over_routing_and_price_the_true_difficulty():
    its = [C.Item(easy("a"), "easy", "d"), C.Item(hard("a"), "hard", "d")]
    cheap, strong = "openai/gpt-oss-20b", "openai/gpt-oss-120b"
    right = C.decision_stats(its, [cheap, strong], PRICING, PROFILES)
    swapped = C.decision_stats(its, [strong, cheap], PRICING, PROFILES)
    assert (right["under_routed"], right["over_routed"], right["tier_accuracy"]) == (0.0, 0.0, 1.0)
    assert (swapped["under_routed"], swapped["over_routed"], swapped["tier_accuracy"]) == (1.0, 1.0, 0.0)
    assert C.decision_stats(its, [strong, strong], PRICING, PROFILES)["cost_per_1k_usd"] > right["cost_per_1k_usd"]
    expected = C.simulated_cost(PRICING, PROFILES, cheap, "easy", its[0].text)
    assert expected == pytest.approx((len(its[0].text) / 4 * 0.075 + 900 * 0.30) / 1e6, rel=0.05)


def test_decisions_come_from_the_real_router_and_a_label_mismatch_is_caught():
    data = {"arc": items("arc", 12, 12)}
    texts = [i.text for i in data["arc"]]
    truth = [i.label for i in data["arc"]]
    real_rules = C.rules_preds(texts)
    p = [0.1 if t == "easy" else 0.9 for t in truth]
    ml = C.Preds(list(truth), p, p)                                    # a confident, correct classifier
    preds = {"rules": {"arc": real_rules}, "ml": {"arc": ml}, "hybrid": {"arc": C.hybrid_preds(ml, real_rules, 0.7)}}
    kwargs = dict(pool=C.DEFAULT_POOL, policies=("balanced", "quality"), hybrid_floor=0.7, pricing=PRICING, profiles=PROFILES)

    # label metrics that disagree with what the router derives from the same text must fail loudly, not be reported
    flipped = ["hard" if lab == "easy" else "easy" for lab in real_rules.labels]
    with pytest.raises(RuntimeError, match="parity"):
        C.evaluate_decisions(data, {**preds, "rules": {"arc": C.Preds(flipped, real_rules.score)}}, **kwargs)
    out = C.evaluate_decisions(data, preds, **kwargs)
    d = out["per_dataset"]["arc"]
    assert d["baselines"]["oracle"]["under_routed"] == 0 and d["baselines"]["always_cheap"]["under_routed"] == 1
    assert d["baselines"]["always_strong"]["over_routed"] == 1
    assert d["policies"]["balanced"]["ml"]["tier_accuracy"] == 1.0                    # confident, right classifier -> right tier
    assert d["policies"]["quality"]["ml"]["strong_share"] == 1.0                      # the quality policy sends everything to strong
    assert d["policies"]["tiered"]["ml"] == d["policies"]["balanced"]["ml"]
    assert out["macro"]["policies"]["balanced"]["ml"]["tier_accuracy"] == 1.0


def test_identical_policies_are_shown_once_under_all_their_names():
    same = {"rules": {"cost_per_1k_usd": 1.0}}
    merged = C.merge_identical_policies({"tiered": same, "balanced": dict(same), "quality": {"rules": {"cost_per_1k_usd": 2.0}}})
    assert [name for name, _ in merged] == ["tiered engine = scored/balanced", "scored/quality"]


# ---- the whole analysis --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def analysis():
    authored = items("authored", 40, 40, offset=3)
    datasets = {"arc": items("arc", 24, 24, offset=11), "workload": items("workload", 18, 12, offset=20)}
    ml = C.TfidfModel(seed=0).fit([i.text for i in authored], [i.label for i in authored])
    embed = C.EmbedModel(fake_embed).fit([i.text for i in authored], [i.label for i in authored])
    res = C.analyze(datasets, authored, ml=ml, embed=embed, make_tfidf=lambda: C.TfidfModel(0), make_embed=lambda: C.EmbedModel(fake_embed),
                    pricing=PRICING, profiles=PROFILES, n_boot=100, seed=3,
                    latency_fns={"rules": C.classify_rules, "ml": lambda t: ml.p_hard([t])})
    C.with_metadata(res, datasets, {"arc": {"repo": "x", "revision": "r"}}, {"seed": 3, "n_per_class": 24, "bootstrap": 100})
    return res


def test_the_analysis_covers_every_classifier_and_dataset(analysis):
    assert set(analysis["label_metrics"]) == {"arc", "workload"}
    for per_clf in analysis["label_metrics"].values():
        assert set(per_clf) == {"rules", "ml", "hybrid", "embed"}
        assert all(0.0 <= m["accuracy"] <= 1.0 for m in per_clf.values())
    assert analysis["authored"]["n"] == 80 and set(analysis["authored"]["cv"]) == {"rules", "ml", "embed"}
    assert analysis["authored"]["cv"]["ml"]["accuracy"] > 0.9                         # the synthetic task is easy to learn
    assert analysis["groups"] == {"public": ["arc"], "all": ["arc", "workload"]}


def test_paired_comparisons_have_intervals_and_a_zero_flag(analysis):
    for pair in ("ml-rules", "embed-ml", "embed-rules", "hybrid-ml"):
        row = analysis["paired"][pair]["arc"]
        lo, hi = row["ci"]
        assert lo <= hi and isinstance(row["excludes_zero"], bool)
    ml, rules = (analysis["label_metrics"]["arc"][c]["accuracy"] for c in ("ml", "rules"))
    assert analysis["paired"]["ml-rules"]["arc"]["delta"] == pytest.approx(ml - rules)


def test_diagnostics_report_the_three_training_regimes(analysis):
    cell = analysis["diagnostics"]["arc"]["tfidf"]
    assert set(cell) == {"authored_only", "leave_one_dataset_out", "in_domain_cv"}
    assert cell["in_domain_cv"]["accuracy"] >= 0.9 and set(analysis["diagnostics"]["arc"]) == {"tfidf", "embed"}


def test_decisions_in_the_analysis_are_consistent_with_the_baselines(analysis):
    dec = analysis["decisions"]
    assert (dec["cheap_model"], dec["strong_model"]) == C.DEFAULT_POOL
    base = dec["macro"]["baselines"]
    assert base["oracle"]["under_routed"] == 0 and base["always_cheap"]["under_routed"] == 1
    assert base["always_cheap"]["cost_per_1k_usd"] < base["oracle"]["cost_per_1k_usd"] < base["always_strong"]["cost_per_1k_usd"]
    assert dec["macro"]["policies"]["quality"]["rules"]["strong_share"] == 1.0
    assert analysis["overhead_us_per_query"]["rules"] > 0


def test_the_report_renders_every_section_from_the_results(analysis):
    text = C.render_report(analysis)
    for heading in ("# Routing comparison", "## Headline numbers", "## 1. Accuracy by dataset", "## 2. Is one classifier better?",
                    "## 3. Why:", "## 4. Routing decisions", "## 5. Classifier overhead", "## Limits"):
        assert heading in text
    assert "seen: authored (80 queries)" in text and "macro average" in text and "always strong" in text
    assert "proxies" in text                                                          # the caveat is not optional
    assert C.render_report(__import__("json").loads(__import__("json").dumps(analysis))) == text    # survives a JSON round trip


def test_cross_validated_probabilities_cover_every_row_and_never_see_their_own_fold():
    tx = [i.text for i in items("x", 20, 20)]
    y = [i.label for i in items("x", 20, 20)]
    p = C.cv_p_hard(lambda: C.TfidfModel(0), tx, y, seed=0)
    assert p.shape == (40,) and np.all((p >= 0) & (p <= 1))
    assert np.mean([(x >= 0.5) == (t == "hard") for x, t in zip(p, y)]) > 0.9
