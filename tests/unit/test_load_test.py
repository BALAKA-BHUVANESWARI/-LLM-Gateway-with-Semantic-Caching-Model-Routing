"""scripts/load_test.py: the parts that do not need a server (workload mix, percentiles, argument checks) and one run against a fake app."""
import random
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import load_test as lt  # noqa: E402


def test_percentile_picks_the_nearest_rank_and_handles_nothing():
    values = [float(i) for i in range(1, 101)]
    assert lt.percentile(values, 50) in (50.0, 51.0) and lt.percentile(values, 100) == 100.0 and lt.percentile(values, 0) == 1.0
    assert lt.percentile([], 95) != lt.percentile([], 95)          # NaN, not a crash


def test_the_mix_follows_the_shares_and_unique_questions_never_repeat():
    rng = random.Random(1)
    items = [lt.make_question(i, rng, 0.2, 0.1, 0.2) for i in range(5000)]
    share = {k: sum(1 for _, kind in items if kind == k) / len(items) for k in ("repeat", "paraphrase", "hard", "unique")}
    assert share["repeat"] == pytest.approx(0.2, abs=0.03) and share["paraphrase"] == pytest.approx(0.1, abs=0.03)
    assert share["hard"] == pytest.approx(0.2, abs=0.03) and share["unique"] == pytest.approx(0.5, abs=0.03)
    unique = [q for q, kind in items if kind in ("unique", "hard")]
    assert len(set(unique)) == len(unique)


def test_the_same_seed_gives_the_same_workload():
    a = [lt.make_question(i, random.Random(5 + i), 0.3, 0.3, 0.1) for i in range(50)]
    assert a == [lt.make_question(i, random.Random(5 + i), 0.3, 0.3, 0.1) for i in range(50)]


@pytest.mark.parametrize("argv", [["--concurrency", "0"], ["--requests", "0"], ["--repeat", "-0.1"], ["--repeat", "0.6", "--paraphrase", "0.3", "--hard", "0.3"]])
def test_bad_arguments_are_refused_before_any_request(argv, capsys):
    assert lt.main(argv) == 1 and "must" in capsys.readouterr().out


def test_a_run_counts_failures_and_cache_headers(monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) % 4 == 0:
            return httpx.Response(429)
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]}, headers={"x-cache": "HIT-EXACT" if len(seen) % 2 else "MISS"})

    real = httpx.AsyncClient
    monkeypatch.setattr(lt.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    import asyncio
    out = asyncio.run(lt.run("http://test", 4, 40, 0.2, 0.1, 0.2, 1, "t", 5.0))
    assert out["requests"] == 40 and out["ok"] == 30 and out["statuses"] == {"200": 30, "429": 10}
    assert sum(out["cache"].values()) == 30 and out["first_failures"] and "429" in out["first_failures"][0]
