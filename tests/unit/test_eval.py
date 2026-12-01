import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from app.providers.base import Completion
from eval import judge as J
from eval.benchmark import extract_answer, gsm_correct, render_report, savings_pct, summarize
from eval.build_dataset import build_workload
from eval.replay import Record, fingerprint_groups
from eval.sweep import sweep


# ---------------------------------------------------------------- workload builder
def synthetic():
    qqp = [{"question1": f"How do I solve problem number {i} in subject area {i}?",
            "question2": f"What is the way to approach problem {i} within subject {i} please?",
            "label": i % 2} for i in range(400)]
    gsm = [{"question": f"Tom has {i} apples and buys {i + 1} more, how many now?", "answer": f"steps\n#### {2 * i + 1}"} for i in range(60)]
    mbpp = [{"text": f"Write a function number {i}.", "test_list": [f"assert f({i}) == {i}"]} for i in range(60)]
    adv = [{"a": "Is 17 prime?", "b": "Is 18 prime?", "equivalent": False},
           {"a": "What is an API?", "b": "Explain what an API is.", "equivalent": True},
           {"a": "Is 17 prime?", "b": "Is 17 a prime number?", "equivalent": True}]  # same first as pair 1
    return qqp, gsm, mbpp, adv


def test_workload_structure_and_determinism():
    a = build_workload(*synthetic(), seed=3)
    assert a == build_workload(*synthetic(), seed=3)                  # same seed -> identical workload
    assert a != build_workload(*synthetic(), seed=4)
    ids = [i["id"] for i in a]
    assert len(ids) == len(set(ids))
    phases = [i["phase"] for i in a]
    assert phases == sorted(phases, key=lambda p: p != "first")       # all firsts precede all followers
    firsts = {i["group"] for i in a if i["phase"] == "first"}
    for it in a:
        if it["expect"] == "equivalent":
            assert it["group"] in firsts                               # an equivalent follower always has a first
        if it["expect"] == "different":
            assert it["group"] not in firsts or it["kind"] == "context"  # context 'b' is itself a first? no: follower
    assert {"simple", "similar", "near_miss", "repeat", "complex", "coding", "adversarial", "context", "system"} <= {i["kind"] for i in a}
    fingerprint_groups(a)                                              # identical requests never have different groups


def test_workload_labels_and_references():
    a = build_workload(*synthetic(), seed=1)
    assert all(i["router_label"] == "hard" and i["reference"] for i in a if i["kind"] == "complex")
    assert all(i["router_label"] == "easy" for i in a if i["kind"] in ("simple", "similar", "near_miss"))
    assert all(i["messages"][0]["content"].count("Answer:") == 1 for i in a if i["kind"] == "complex" and i["phase"] == "first")


def test_context_cases_share_last_message_but_not_history():
    a = build_workload(*synthetic(), seed=1)
    ctx = [i for i in a if i["kind"] == "context"]
    by_group = {i["group"]: i for i in ctx}
    for n in range(6):
        ga, gb = by_group[f"ctx-{n}-a"], by_group[f"ctx-{n}-b"]
        assert ga["messages"][-1] == gb["messages"][-1] and ga["messages"][:-1] != gb["messages"][:-1]


# ---------------------------------------------------------------- statistics
def rec(**kw):
    base = dict(item_id="x", kind="simple", group="g", expect="none", router_label=None, mode="m", phase="cold",
                status=200, cache="MISS", model="mock-strong", latency_ms=100.0, prompt_tokens=10, completion_tokens=10,
                cost_usd=0.01, input_cost_usd=0.004, output_cost_usd=0.006, simulated=True)
    base.update(kw)
    return Record(**base)


def test_summarize_hits_false_hits_and_latency():
    recs = [rec(latency_ms=l) for l in (100, 200, 300, 400)] + [
        rec(cache="HIT-EXACT", cost_usd=0, input_cost_usd=0, output_cost_usd=0, latency_ms=2),
        rec(cache="HIT-SEMANTIC", latency_ms=20, cost_usd=0, wrong_hit=False, expect="equivalent", kind="similar"),
        rec(cache="HIT-SEMANTIC", latency_ms=22, cost_usd=0, wrong_hit=True, expect="different", kind="near_miss"),
        rec(status=502, error="x"),
    ]
    s = summarize(recs)
    assert (s["requests"], s["ok"], s["errors"]) == (8, 7, 1)
    assert (s["exact_hits"], s["semantic_hits"], s["misses"]) == (1, 2, 4)
    assert s["hit_rate"] == pytest.approx(3 / 7)
    assert (s["false_semantic_hits"], s["false_hit_rate"]) == (1, 0.5)
    assert s["cost_usd"] == pytest.approx(0.04)
    assert s["latency_ms"]["p50"] == pytest.approx(np.percentile([100, 200, 300, 400, 2, 20, 22], 50))
    assert s["by_kind"]["near_miss"]["must_miss_but_hit"] == 1
    assert s["latency_by_outcome_ms"]["HIT-EXACT"]["n"] == 1


def test_summarize_no_semantic_hits_has_no_false_hit_rate():
    assert summarize([rec()])["false_hit_rate"] is None


def test_savings_pct():
    assert savings_pct(10, 7.5) == pytest.approx(25.0)
    assert savings_pct(0, 0) is None
    assert savings_pct(10, 12) == pytest.approx(-20.0)  # more expensive is reported honestly, not clamped


def test_gsm_answer_parsing():
    assert extract_answer("so 2+2... Answer: 1,234.") == "1234"
    assert extract_answer("no marker 5") is None
    assert gsm_correct("steps\nAnswer: 42", "42") and not gsm_correct("Answer: 41", "42") and not gsm_correct("42", "42")


def test_report_marks_unavailable_metrics_and_invents_nothing():
    modes = ["baseline", "cache_only", "router_only", "cache_router"]
    cold = {m: summarize([rec(), rec(cache="HIT-EXACT", cost_usd=0)] if "cache" in m else [rec(), rec()]) for m in modes}
    s = {"meta": {"date": "d", "commit": "c", "provider": "mock", "items": 2, "seed": 1, "workload_sha": "a" * 64, "threshold": 0.92,
                  "pricing_snapshot": "s", "mock_latency_ms": {"mock-cheap": 50, "mock-strong": 150}, "strong_model": "mock-strong"},
         "simulated": True, "cold": cold, "warm": {m: cold[m] for m in ("cache_only", "cache_router")},
         "router": {"n": 2, "label_note": "n", "rules": {"accuracy": 1, "precision_hard": 1, "recall_hard": 1, "f1_hard": 1,
                    "confusion_matrix": [[1, 0], [0, 1]], "by_kind": {}}, "ml_unavailable": "no artifact",
                    "overhead_us_per_query": {"rules": 1.0}},
         "quality": None, "sweep": None}
    text = render_report(s)
    assert "| Metric | Baseline | Cache only | Router only | Cache + router |" in text
    assert "Simulated run" in text and "nan" not in text.lower()
    assert text.count("n/a (no real provider / judge)") == 4            # quality is unavailable, never filled in
    assert "Cost saved vs baseline" in text and "| - |" in text


# ---------------------------------------------------------------- threshold sweep
def unit(v):
    v = np.array(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_sweep_counts_correct_and_false_hits():
    pairs = [{"a": "alpha question", "b": "alpha query", "equivalent": True},
             {"a": "beta question", "b": "beta other thing", "equivalent": False},
             {"a": "gamma topic", "b": "unrelated stuff", "equivalent": True}]
    A = np.stack([unit([1, 0, 0, 0]), unit([0, 1, 0, 0]), unit([0, 0, 1, 0])])
    B = np.stack([unit([1, 0.2, 0, 0]),      # sim ~0.98 to its own a -> correct hit
                  unit([0.3, 1, 0, 0]),      # sim ~0.96 to own a (not equivalent) -> false hit
                  unit([0, 0, 0, 1])])       # sim 0 to everything -> never a hit
    rows = {(r["threshold"], r["guards"]): r for r in sweep(pairs, A, B, thresholds=[0.5, 0.97, 0.99])}
    r = rows[(0.5, True)]
    assert (r["hits"], r["correct_hits"], r["false_hits"]) == (2, 1, 1)
    assert r["hit_rate"] == pytest.approx(2 / 3) and r["recall_equiv"] == pytest.approx(1 / 2) and r["false_hit_rate"] == 0.5
    assert rows[(0.97, True)]["hits"] == 1 and rows[(0.97, True)]["false_hit_rate"] == 0.0
    assert rows[(0.99, True)]["hits"] == 0 and rows[(0.99, True)]["false_hit_rate"] is None


def test_sweep_guards_block_number_mismatch_but_no_guards_does_not():
    pairs = [{"a": "give me 5 examples", "b": "give me 50 examples", "equivalent": False}]
    A, B = np.stack([unit([1, 0])]), np.stack([unit([1, 0.01])])
    rows = {r["guards"]: r for r in sweep(pairs, A, B, thresholds=[0.9])}
    assert rows[False]["false_hits"] == 1 and rows[True]["hits"] == 0


def test_sweep_hit_rate_never_increases_with_threshold():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(40, 8)).astype(np.float32)
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    B = A + rng.normal(scale=0.4, size=A.shape).astype(np.float32)
    B /= np.linalg.norm(B, axis=1, keepdims=True)
    pairs = [{"a": f"q{i}", "b": f"p{i}", "equivalent": i % 2 == 0} for i in range(40)]
    rows = [r for r in sweep(pairs, A, B, thresholds=[0.3, 0.5, 0.7, 0.9]) if r["guards"]]
    hits = [r["hits"] for r in sorted(rows, key=lambda r: r["threshold"])]
    assert hits == sorted(hits, reverse=True)


# ---------------------------------------------------------------- judge
def test_parse_scores():
    ok = '{"correctness":4,"relevance":5,"completeness":3,"instruction_following":5}'
    assert J.parse_scores("Sure! " + ok + " done")["completeness"] == 3
    assert J.parse_scores("no json") is None
    assert J.parse_scores('{"correctness":9,"relevance":5,"completeness":3,"instruction_following":5}') is None   # out of range
    assert J.parse_scores('{"correctness":4}') is None                                                          # missing keys


def test_prompt_never_presents_baseline_as_truth():
    p = J.build_prompt("Q?", "cand", reference="ref", baseline="base")
    assert "context only, may be wrong" in p and "REFERENCE ANSWER (trusted)" in p and p.index("base") < p.index("cand")
    assert "BASELINE" not in J.build_prompt("Q?", "cand")


class StubProvider:
    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), 0

    async def complete(self, request, model):
        self.calls += 1
        return Completion(self.outputs.pop(0), "stop", 100, 20)


def judge_with(outputs):
    from app.config import load_pricing
    pricing = load_pricing("config/pricing.yaml")
    return J.Judge(StubProvider(outputs), "mock-strong", pricing)


GOOD = '{"correctness":5,"relevance":5,"completeness":5,"instruction_following":5}'


def test_judge_retries_once_on_bad_output_and_tracks_cost():
    j = judge_with(["garbage", GOOD])
    res = asyncio.run(j.score("q", "a"))
    assert res.scores["correctness"] == 5 and j.provider.calls == 2 and res.cost_usd > 0
    failed = asyncio.run(judge_with(["x", "y"]).score("q", "a"))
    assert failed.scores is None                                     # unparseable stays unparseable, not defaulted


def test_agreement_metrics():
    h = [dict(correctness=5, relevance=5, completeness=5, instruction_following=5),
         dict(correctness=1, relevance=2, completeness=1, instruction_following=2),
         dict(correctness=3, relevance=3, completeness=3, instruction_following=3)]
    j = [dict(correctness=5, relevance=4, completeness=5, instruction_following=5),
         dict(correctness=2, relevance=2, completeness=1, instruction_following=1),
         dict(correctness=3, relevance=3, completeness=2, instruction_following=3)]
    a = J.agreement(j, h)
    assert a["correctness"]["mae"] == pytest.approx(1 / 3, abs=1e-3) and a["correctness"]["within_1"] == 1.0
    assert a["correctness"]["spearman"] == pytest.approx(1.0)


def test_calibrate_with_stub(tmp_path):
    rows = [{"question": "q", "reference": None, "answer": "a", "human": dict(correctness=5, relevance=5, completeness=5, instruction_following=5),
             "human_reviewed": False}] * 3
    p = tmp_path / "cal.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    out = asyncio.run(J.calibrate(judge_with([GOOD, GOOD, GOOD]), p))
    assert out["items"] == 3 and out["human_reviewed"] is False and out["agreement"]["correctness"]["mae"] == 0


def test_shipped_datasets_are_well_formed():
    adv = [json.loads(l) for l in Path("eval/datasets/adversarial.jsonl").read_text().splitlines() if l.strip()]
    assert len(adv) >= 20 and {a["equivalent"] for a in adv} == {True, False}
    assert any("list" in a["a"].lower() and "tuple" in a["b"].lower() for a in adv)           # spec examples are covered
    assert any("weather" in a["a"].lower() for a in adv) and any("password" in a["a"].lower() for a in adv)
    cal = [json.loads(l) for l in Path("eval/datasets/judge_calibration.jsonl").read_text().splitlines() if l.strip()]
    assert all(set(c["human"]) == set(J.CRITERIA) and all(1 <= v <= 5 for v in c["human"].values()) for c in cal)


# ---------------------------------------------------------------- real-run robustness (rate limits, subsets, reuse)
class FlakyJudgeProvider:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    async def complete(self, request, model):
        self.calls += 1
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return Completion(out, "stop", 100, 20)


def judge_for(provider):
    from app.config import load_pricing
    slept = []

    async def fake_sleep(s):
        slept.append(round(s, 2))

    return J.Judge(provider, "mock-strong", load_pricing("config/pricing.yaml"), sleep=fake_sleep), slept


def rate_limited(retry_after=5.8):
    from app.errors import ProviderError
    return ProviderError("groq", "Rate limit reached", kind="rate_limit", retryable=True, retry_after=retry_after, status_code=429)


def test_judge_waits_out_rate_limits_using_retry_after():
    j, slept = judge_for(FlakyJudgeProvider([rate_limited(5.8), rate_limited(2.0), GOOD]))
    res = asyncio.run(j.score("q", "a"))
    assert res.scores["correctness"] == 5 and slept == [6.3, 2.5]       # Retry-After (+0.5s margin) honoured, then success


def test_judge_gives_up_on_a_persistent_error_without_crashing_and_reports_unscored():
    j, slept = judge_for(FlakyJudgeProvider([rate_limited()] * 10))
    res = asyncio.run(j.score("q", "a"))
    assert res.scores is None and "rate_limit" in res.raw and len(slept) == 5   # 6 attempts, then unscored: no exception


def test_judge_does_not_retry_non_retryable_errors():
    from app.errors import ProviderError
    j, slept = judge_for(FlakyJudgeProvider([ProviderError("groq", "bad key", kind="auth", status_code=403)]))
    assert asyncio.run(j.score("q", "a")).scores is None and slept == [] and j.provider.calls == 1


def test_subset_keeps_structure_and_is_deterministic():
    from eval.benchmark import subset_items
    items = build_workload(*synthetic(), seed=2)
    sub = subset_items(items, 30, seed=5)
    assert sub == subset_items(items, 30, seed=5) and sub != subset_items(items, 30, seed=6)
    assert sum(i["phase"] == "first" for i in sub) == 30
    firsts = {i["group"] for i in sub if i["phase"] == "first"}
    followers = [i for i in sub if i["phase"] == "follow"]
    assert followers and all(i["expect"] == "equivalent" and i["group"] in firsts for i in followers)   # no orphan followers
    assert [i["phase"] for i in sub] == sorted((i["phase"] for i in sub), key=lambda p: p != "first")   # firsts still come first


def test_saved_raw_results_reload_identically(tmp_path):
    from dataclasses import asdict
    from eval.benchmark import load_raw
    recs = [rec(item_id="a"), rec(item_id="b", cache="HIT-EXACT", cost_usd=0.0)]
    (tmp_path / "cache_only_cold.jsonl").write_text("\n".join(json.dumps(asdict(r)) for r in recs))
    assert load_raw(tmp_path, "cache_only", ("cold",)) == {"cold": recs}
    assert load_raw(tmp_path, "cache_only", ("cold", "warm")) is None      # a missing pass means: re-run, never half-reuse


def test_reasoning_effort_is_sent_only_to_gpt_oss_models():
    from app.schemas.chat import ChatCompletionRequest
    from app.config import load_settings
    from app.providers import build_providers
    env = {"GROQ_API_KEY": "k", "GROQ_REASONING_EFFORT": "low"}
    groq = build_providers(load_settings(env), env)["groq"]
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}])
    assert groq._build_body(req, "openai/gpt-oss-120b")["reasoning_effort"] == "low"
    assert "reasoning_effort" not in groq._build_body(req, "some-other-model")
    plain = build_providers(load_settings({"GROQ_API_KEY": "k"}), {"GROQ_API_KEY": "k"})["groq"]
    assert "reasoning_effort" not in plain._build_body(req, "openai/gpt-oss-120b")     # off unless you ask for it


def test_replay_passes_provider_timeout_from_the_environment(monkeypatch):
    from eval.replay import RunConfig, build_app
    monkeypatch.setenv("PROVIDER_TIMEOUT_S", "77")
    app, _, _ = build_app("baseline", RunConfig())
    assert app.state.gateway.settings.provider_timeout_s == 77.0


# ---------------------------------------------------------------- pre-flight check before expensive real runs
class ProbeProvider:
    def __init__(self, outcome):
        self.outcome, self.calls = outcome, 0

    async def complete(self, request, model):
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return Completion("ok", "stop", 5, 1)


def _pricing():
    from app.config import load_pricing
    return load_pricing("config/pricing.yaml")


def test_preflight_aborts_on_a_long_daily_limit_with_the_providers_message():
    from app.errors import ProviderError
    from eval.benchmark import preflight
    exc = ProviderError("groq", "Rate limit reached ... on tokens per day (TPD): Limit 200000, Used 199660", kind="rate_limit",
                        status_code=429, retry_after=230.0, retryable=True)
    with pytest.raises(SystemExit) as ei:
        asyncio.run(preflight(["openai/gpt-oss-120b"], 800, _pricing(), {"groq": ProbeProvider(exc)}))
    msg = str(ei.value)
    assert "PRE-FLIGHT FAILED" in msg and "tokens per day" in msg and "3.8 minutes" in msg and "--skip-preflight" in msg


def test_preflight_passes_on_short_rate_limits_and_probes_each_model_once():
    from app.errors import ProviderError
    from eval.benchmark import preflight
    ok, short = ProbeProvider(None), ProbeProvider(ProviderError("groq", "slow", kind="rate_limit", retry_after=5.0, retryable=True))
    asyncio.run(preflight(["gemini-3.5-flash-lite", "gemini-3.5-flash-lite"], 800, _pricing(), {"gemini": ok}))
    asyncio.run(preflight(["openai/gpt-oss-120b"], 800, _pricing(), {"groq": short}))     # a 5 s limit is normal: the run retries it
    assert ok.calls == 1 and short.calls == 1


def test_preflight_fails_fast_on_auth_and_missing_provider():
    from app.errors import ProviderError
    from eval.benchmark import preflight
    auth = ProviderError("groq", "forbidden", kind="auth", status_code=403)
    with pytest.raises(SystemExit, match="auth"):
        asyncio.run(preflight(["openai/gpt-oss-120b"], 800, _pricing(), {"groq": ProbeProvider(auth)}))
    with pytest.raises(SystemExit, match="not configured"):
        asyncio.run(preflight(["openai/gpt-oss-120b"], 800, _pricing(), {}))
