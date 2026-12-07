"""scripts/load_test.py: the parts that do not need a server (workload mix, percentiles, argument checks, sharing work between processes, merging
their numbers), one run against a fake app, and one run with two load-generating processes against a tiny local HTTP server."""
import json
import queue
import random
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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


@pytest.mark.parametrize("argv", [["--concurrency", "0"], ["--requests", "0"], ["--repeat", "-0.1"], ["--repeat", "0.6", "--paraphrase", "0.3", "--hard", "0.3"],
                                  ["--processes", "0"], ["--processes", "5", "--concurrency", "4"], ["--processes", "3", "--requests", "2", "--concurrency", "8"]])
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


# ------------------------------------------------------------------------------------------------ more than one load-generating process
@pytest.mark.parametrize("total,concurrency,processes", [(10, 4, 3), (1000, 64, 3), (7, 7, 7), (5, 2, 2), (100, 3, 1)])
def test_the_work_is_shared_out_completely_and_every_process_gets_a_client(total, concurrency, processes):
    shares = lt.split_work(total, concurrency, processes)
    assert len(shares) == processes
    assert sum(n for _, n, _ in shares) == total and sum(c for _, _, c in shares) == concurrency
    assert all(c >= 1 and n >= 1 for _, n, c in shares)
    assert [first for first, _, _ in shares] == [sum(n for _, n, _ in shares[:i]) for i in range(processes)]      # question numbers carry on where the last process stopped


def test_processes_never_ask_the_same_unique_question():
    questions = []
    for p, (first, n, _) in enumerate(lt.split_work(600, 12, 3)):
        rng = random.Random(7 + p)
        questions += [q for q, kind in (lt.make_question(first + i, rng, 0.2, 0.1, 0.2) for i in range(n)) if kind in ("unique", "hard")]
    assert len(questions) > 300 and len(set(questions)) == len(questions)


def part(latencies, started, ended, requests=None, statuses=None, cache=None, bad=()):
    ok = sum(len(v) for v in latencies.values())
    return {"requests": requests or ok, "latencies": latencies, "statuses": statuses or {"200": ok}, "cache": cache or {}, "bad": list(bad),
            "started": started, "ended": ended}


def test_merging_adds_the_counts_and_takes_the_wall_time_from_the_first_start_to_the_last_end():
    a = part({"unique": [10.0, 20.0], "repeat": [1.0, 5.0]}, 100.0, 102.0, cache={"MISS": 2, "HIT-EXACT": 2})
    b = part({"unique": [30.0], "repeat": [2.0, 3.0]}, 100.5, 104.0, requests=4, statuses={"200": 3, "429": 1}, cache={"MISS": 1, "HIT-EXACT": 2},
             bad=["request 9 (repeat): 429"])
    out = lt.summarize([a, b], concurrency=8, processes=2)
    assert (out["requests"], out["ok"], out["processes"], out["concurrency"]) == (8, 7, 2, 8)
    assert out["seconds"] == 4.0 and out["requests_per_second"] == 2.0                       # 8 requests between t=100 and t=104, not 4 s per process
    assert out["statuses"] == {"200": 7, "429": 1} and out["cache"] == {"MISS": 3, "HIT-EXACT": 4}
    assert out["by_kind"]["unique"] == {"n": 3, "p50_ms": 20.0, "p95_ms": 30.0} and out["by_kind"]["repeat"]["p50_ms"] == 2.5
    assert out["latency_ms"]["max"] == 30.0 and out["latency_ms"]["mean"] == pytest.approx(71 / 7, abs=0.06)
    assert out["first_failures"] == ["request 9 (repeat): 429"]


def test_only_the_first_five_failures_are_listed():
    parts = [part({"unique": [1.0]}, 0.0, 1.0, bad=[f"p{i} failure {j}" for j in range(3)]) for i in range(3)]
    assert len(lt.summarize(parts, 3)["first_failures"]) == 5


class FakeGateway(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        body = json.dumps({"choices": [{"message": {"content": "x"}}]}).encode()
        self.send_response(200)
        for name, value in (("Content-Type", "application/json"), ("Content-Length", str(len(body))), ("X-Cache", "MISS")):
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_two_load_generating_processes_share_one_run(capsys):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeGateway)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        code = lt.main(["--url", f"http://127.0.0.1:{server.server_address[1]}", "--concurrency", "4", "--requests", "40", "--processes", "2"])
    finally:
        server.shutdown()
        server.server_close()
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and (out["requests"], out["ok"], out["processes"], out["concurrency"]) == (40, 40, 2, 4)
    assert out["statuses"] == {"200": 40} and out["cache"] == {"MISS": 40} and out["requests_per_second"] > 0


def test_a_process_that_fails_reports_the_error_and_releases_the_others(monkeypatch):
    async def boom(*args, **kwargs):
        raise RuntimeError("kaput")

    monkeypatch.setattr(lt, "run_share", boom)
    aborted, results = [], queue.Queue()
    lt._process_main(("http://x", 1, 1, 0, 0.2, 0.1, 0.2, 1, "t", 5.0), types.SimpleNamespace(abort=lambda: aborted.append(True)), results)
    assert results.get_nowait() == {"error": "RuntimeError: kaput"} and aborted == [True]       # the others stop waiting at the barrier


def test_a_process_that_dies_without_reporting_is_noticed_instead_of_waited_for_forever(monkeypatch):
    aborted = []

    class Dead:
        exitcode = 1

        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        def join(self, timeout=None):
            pass

    class Context:
        Process = Dead

        def Barrier(self, n):
            return types.SimpleNamespace(abort=lambda: aborted.append(True))

        def Queue(self):
            return queue.Queue()

    monkeypatch.setattr(lt.multiprocessing, "get_context", lambda name: Context())
    with pytest.raises(RuntimeError, match="died"):
        lt.run_processes("http://x", 4, 40, 0.2, 0.1, 0.2, 1, "t", 5.0, 2)
    assert aborted == [True]


def test_an_error_in_one_process_is_raised_by_the_parent(monkeypatch):
    class Reporting:
        exitcode = 0

        def __init__(self, target=None, args=(), daemon=None):
            self.target, self.args = target, args

        def start(self):
            _, _, results = self.args
            results.put({"error": "ValueError: bad thing"})

        def join(self, timeout=None):
            pass

    class Context:
        Process = Reporting

        def Barrier(self, n):
            return None

        def Queue(self):
            return queue.Queue()

    monkeypatch.setattr(lt.multiprocessing, "get_context", lambda name: Context())
    with pytest.raises(RuntimeError, match="ValueError: bad thing"):
        lt.run_processes("http://x", 4, 40, 0.2, 0.1, 0.2, 1, "t", 5.0, 2)
