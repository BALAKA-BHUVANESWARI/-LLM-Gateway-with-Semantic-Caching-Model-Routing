"""/metrics with several workers: every worker's numbers added up, each gauge combined the way it says, dead workers' gauges dropped."""
import multiprocessing
import os
import time
from pathlib import Path

import pytest
from prometheus_client import Gauge
from prometheus_client.parser import text_string_to_metric_families

from app import metrics
from tests.workers_helpers import metrics_worker

CTX = multiprocessing.get_context("spawn")


@pytest.fixture
def metrics_dir(tmp_path, monkeypatch):
    """What `python -m app.serve` does for its workers: a directory named in PROMETHEUS_MULTIPROC_DIR before they import prometheus_client."""
    directory = tmp_path / "metrics"
    directory.mkdir()
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(directory))
    return directory


def sample(text, name, **labels):
    for family in text_string_to_metric_families(text if isinstance(text, str) else text.decode()):
        for s in family.samples:
            if s.name == name and all(s.labels.get(k) == v for k, v in labels.items()):
                return s.value
    return None


class Worker:
    """A child process that has recorded some metrics and then stays alive (a worker that has exited counts as a dead one) until `stop()`."""

    def __init__(self, actions):
        self.ready, self.done = CTX.Event(), CTX.Event()
        self.proc = CTX.Process(target=metrics_worker, args=(actions, self.ready, self.done))
        self.proc.start()

    def wait_until_recorded(self):
        deadline = time.monotonic() + 90
        while not self.ready.wait(0.5):
            assert self.proc.is_alive() and time.monotonic() < deadline, "a worker died or did not start"
        return self

    def stop(self):
        self.done.set()
        self.proc.join(60)
        if self.proc.is_alive():
            self.proc.kill()

    @property
    def pid(self):
        return self.proc.pid


@pytest.fixture
def start_workers():
    started = []

    def start(*actions_per_worker):
        workers = [Worker(a) for a in actions_per_worker]
        started.extend(workers)
        return [w.wait_until_recorded() for w in workers]

    yield start
    for w in started:
        w.stop()


# ---- one /metrics for all workers ----------------------------------------------------------------------------------------------------
def test_counters_and_histograms_of_all_workers_are_added_up(metrics_dir, start_workers):
    start_workers([("inc", "HTTP_REQUESTS", ("/x", "200"), 3), ("observe", "HTTP_LATENCY", ("/x",), 0.2)],
                  [("inc", "HTTP_REQUESTS", ("/x", "200"), 4), ("observe", "HTTP_LATENCY", ("/x",), 2.0)])
    text = metrics.render()
    assert sample(text, "gateway_http_requests_total", route="/x", status="200") == 7
    assert sample(text, "gateway_http_request_duration_seconds_count", route="/x") == 2
    assert sample(text, "gateway_http_request_duration_seconds_sum", route="/x") == pytest.approx(2.2)
    assert sample(text, "gateway_http_request_duration_seconds_bucket", route="/x", le="0.25") == 1       # buckets add up too, cumulatively
    assert sample(text, "gateway_http_request_duration_seconds_bucket", route="/x", le="2.5") == 2


def test_each_gauge_is_combined_the_way_it_declares(metrics_dir, start_workers):
    start_workers([("set", "CIRCUIT_STATE", ("openai",), 0), ("set", "QUALITY_QUEUE_DEPTH", (), 3), ("set", "BUDGET_USED_RATIO", ("team-a",), 0.25)],
                  [("set", "CIRCUIT_STATE", ("openai",), 2), ("set", "QUALITY_QUEUE_DEPTH", (), 4), ("set", "BUDGET_USED_RATIO", ("team-a",), 0.5)])
    text = metrics.render().decode()
    assert sample(text, "gateway_circuit_breaker_state", provider="openai") == 2           # livemax: one worker has the circuit open, so it is open
    assert sample(text, "gateway_team_budget_used_ratio", team="team-a") == 0.5            # livemax
    assert sample(text, "gateway_quality_queue_depth") == 7                                # livesum: jobs waiting in all the workers
    assert 'pid="' not in text                                                             # one series per label set, not one per worker


def test_every_gauge_says_how_the_workers_are_combined():
    gauges = {name: g for name, g in vars(metrics).items() if isinstance(g, Gauge)}
    assert len(gauges) >= 10
    for name, gauge in gauges.items():
        # The default ("all") would give each worker its own series with a pid label, and a new set of them whenever a worker is replaced.
        assert gauge._multiprocess_mode in ("livemax", "livesum"), name


def test_without_the_launcher_metrics_are_the_plain_registry_of_the_one_process(monkeypatch):
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    assert metrics.multiprocess_dir() is None
    metrics.HTTP_REQUESTS.labels("/render-test", "200").inc()
    text = metrics.render()
    assert sample(text, "gateway_http_requests_total", route="/render-test", status="200") >= 1       # this process's own counters ...
    assert b"python_info" in text                                                                      # ... next to the usual python_* metrics


def test_with_the_launcher_the_per_process_metrics_are_not_part_of_the_answer(metrics_dir, start_workers):
    start_workers([("inc", "HTTP_REQUESTS", ("/x", "200"), 1)])
    text = metrics.render()
    assert b"gateway_http_requests_total" in text and b"python_info" not in text          # python_* and process_* are per process: left out (documented)


def test_the_metrics_route_serves_the_workers_sum(metrics_dir, make_client, start_workers):
    client = make_client()
    start_workers([("inc", "HTTP_REQUESTS", ("/x", "200"), 5)])
    assert sample(client.get("/metrics").text, "gateway_http_requests_total", route="/x", status="200") == 5


# ---- workers that are gone ---------------------------------------------------------------------------------------------------------
def files(directory, prefix):
    return sorted(p.name for p in Path(directory).glob(f"{prefix}_*.db"))


def test_the_gauges_of_a_dead_worker_are_dropped_and_its_counters_are_kept(metrics_dir, start_workers):
    gone_worker, alive = start_workers([("inc", "HTTP_REQUESTS", ("/x", "200"), 2), ("set", "CIRCUIT_STATE", ("openai",), 2)],
                                       [("set", "CIRCUIT_STATE", ("openai",), 0)])
    gone_worker.stop()                                                                    # exits; nobody tells prometheus_client
    assert files(metrics_dir, "gauge_livemax") == sorted([f"gauge_livemax_{gone_worker.pid}.db", f"gauge_livemax_{alive.pid}.db"])    # both still there
    removed = metrics.forget_dead_workers(str(metrics_dir), is_running=lambda pid: pid == alive.pid)    # (a scrape on Linux would already have done this)
    assert removed == [gone_worker.pid]
    assert files(metrics_dir, "gauge_livemax") == [f"gauge_livemax_{alive.pid}.db"]       # the dead worker's gauge file is gone ...
    assert f"counter_{gone_worker.pid}.db" in files(metrics_dir, "counter")               # ... its counters are not: they are totals
    text = metrics.render()
    assert sample(text, "gateway_circuit_breaker_state", provider="openai") == 0          # the open circuit nobody sees any more is not reported
    assert sample(text, "gateway_http_requests_total", route="/x", status="200") == 2


@pytest.mark.skipif(os.name != "posix", reason="whether a process exists is checked with signal 0, which means something else on Windows")
def test_a_worker_that_really_exited_is_noticed_at_the_next_scrape(metrics_dir, start_workers):
    (worker,) = start_workers([("set", "CIRCUIT_STATE", ("openai",), 2), ("inc", "HTTP_REQUESTS", ("/x", "200"), 1)])
    assert sample(metrics.render(), "gateway_circuit_breaker_state", provider="openai") == 2      # alive: reported
    worker.stop()                                                                                 # exited: nobody told prometheus_client
    text = metrics.render()
    assert sample(text, "gateway_circuit_breaker_state", provider="openai") is None
    assert sample(text, "gateway_http_requests_total", route="/x", status="200") == 1
