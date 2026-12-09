"""The audit file with several workers: one chain that every worker continues, whoever wrote the last record (README "Several workers")."""
import json
import logging
import multiprocessing
import os

import pytest
from prometheus_client import REGISTRY

from app.security import audit
from app.security.audit import AuditLog, discover_files, verify_files
from app.security.config import AuditConfig
from app.security.filelock import FileLock
from tests.workers_helpers import audit_writer, release_after


def worker(tmp_path, **kwargs):
    """Another worker of the same gateway: its own AuditLog (so its own idea of the chain head) on the same file."""
    return AuditLog(AuditConfig(path=str(tmp_path / "audit.jsonl"), **kwargs))


def seqs(path):
    return [json.loads(line)["seq"] for f in discover_files(path) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_workers_that_take_turns_continue_one_chain(tmp_path):
    a, b = worker(tmp_path), worker(tmp_path)
    for log in (a, a, b, b, a, b, a, a, b):
        log.emit("request", team="t", status=200)
    path = tmp_path / "audit.jsonl"
    assert seqs(path) == list(range(1, 10))                                # no two records with one number, none missing
    report = verify_files(discover_files(path))
    assert report.ok and report.records == 9


def test_a_worker_that_starts_later_continues_from_the_file_not_from_zero(tmp_path):
    a = worker(tmp_path)
    for _ in range(3):
        a.emit("request", team="t")
    late = worker(tmp_path)                                                 # loaded its chain head when it started ...
    a.emit("request", team="t")                                            # ... and the other worker wrote since
    late.emit("request", team="t")
    assert seqs(tmp_path / "audit.jsonl") == [1, 2, 3, 4, 5]


def test_a_worker_continues_from_the_rotated_file_when_a_crash_left_no_live_file(tmp_path):
    """A process killed between the rotation and its first write leaves only audit.jsonl.1: whoever writes next must continue that chain."""
    a = worker(tmp_path)
    for _ in range(3):
        a.emit("request", team="t")
    path = tmp_path / "audit.jsonl"
    path.rename(tmp_path / "audit.jsonl.1")
    worker(tmp_path).emit("request", team="t")                             # starts now: finds only the rotated file
    a.emit("request", team="t")                                            # was running already, and has to follow
    assert seqs(path) == [1, 2, 3, 4, 5]
    assert verify_files(discover_files(path)).ok


def test_rotation_by_one_worker_is_followed_by_the_others(tmp_path):
    a, b = worker(tmp_path, max_file_bytes=1024, max_files=50), worker(tmp_path, max_file_bytes=1024, max_files=50)
    for i in range(40):
        (a if i % 3 else b).emit("request", team="t", status=200, detail={"i": i})
    files = discover_files(tmp_path / "audit.jsonl")
    assert len(files) > 3                                                   # the file was rotated, and by both workers
    assert seqs(tmp_path / "audit.jsonl") == list(range(1, 41))
    assert verify_files(files).ok


def test_cutting_the_end_off_the_log_is_still_flagged_by_the_worker_that_wrote_those_records(tmp_path):
    """The chain a single process kept in memory used to expose a cut at the end: its next record did not follow what was left. It still does
    for a worker's own records, even though the head now comes from the file."""
    log = worker(tmp_path)
    for _ in range(5):
        log.emit("request", team="t")
    path = tmp_path / "audit.jsonl"
    path.write_text("\n".join(path.read_text(encoding="utf-8").splitlines()[:3]) + "\n", encoding="utf-8")     # records 4 and 5 are gone
    records = []
    handler, gateway = logging.Handler(), logging.getLogger("gateway")
    handler.emit = records.append
    gateway.addHandler(handler)
    try:
        log.emit("request", team="t")
    finally:
        gateway.removeHandler(handler)
    report = verify_files([path])
    assert not report.ok and report.line == 4 and "removed" in report.error
    assert [r.getMessage() for r in records if r.levelno >= logging.ERROR] == ["audit_file_shorter_than_written"]      # (the INFO "audit" lines depend on the log level)


def reads_of_the_file_end(monkeypatch):
    """Count how often an AuditLog looks at the end of its file. Each look reads the file: 25 to 40 ms right after a write on the Windows
    machine of the README measurements (an append alone: 1.6 ms), so the log must do it only when it has to."""
    calls, real = [], audit._last_line
    monkeypatch.setattr(audit, "_last_line", lambda path: calls.append(path.name) or real(path))
    return calls


def test_a_worker_on_its_own_does_not_read_the_file_back_before_each_append(tmp_path, monkeypatch):
    calls = reads_of_the_file_end(monkeypatch)
    log = worker(tmp_path)
    calls.clear()                                                           # whatever starting up looked at
    for _ in range(10):
        log.emit("request", team="t")
    assert calls == []                                                      # nobody else wrote: its own head is the file's
    assert seqs(tmp_path / "audit.jsonl") == list(range(1, 11))


def test_the_file_is_read_again_only_when_someone_else_has_written_to_it(tmp_path, monkeypatch):
    first = worker(tmp_path)
    first.emit("request", team="t")
    calls = reads_of_the_file_end(monkeypatch)
    second = worker(tmp_path)                                               # starts later: looks at the file once, now
    calls.clear()
    for log in (first, first, second, second, first):                       # the writer changes before the 3rd and the 5th of these
        log.emit("request", team="t")
    assert len(calls) == 2
    assert seqs(tmp_path / "audit.jsonl") == [1, 2, 3, 4, 5, 6]


def test_an_append_by_another_worker_is_noticed_even_when_the_modification_time_did_not_move(tmp_path):
    """Timestamps are coarse (a few milliseconds on Linux): two appends within one tick leave the same one. The size tells them apart."""
    first, second = worker(tmp_path), worker(tmp_path)
    first.emit("request", team="t")
    path = tmp_path / "audit.jsonl"
    before = path.stat()
    second.emit("request", team="t")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))             # as if the clock had not moved
    first.emit("request", team="t")
    assert seqs(path) == [1, 2, 3]
    assert verify_files([path]).ok


def sample(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_an_append_waits_for_the_other_workers_and_gives_up_without_failing_the_request(tmp_path):
    log = worker(tmp_path)
    log._lock_timeout_s = 0.3
    log.emit("request", team="t")                                           # record 1
    failures = sample("gateway_audit_write_failures_total", sink="file")
    with FileLock(tmp_path / "audit.jsonl.lock", 5.0) as other:             # another worker is in the middle of its append
        watchdog = release_after(8, lambda: other.__exit__(None, None, None))      # an append that waits for ever must fail the test, not hang it
        try:
            event = log.emit("request", team="t")
        finally:
            watchdog.cancel()
    assert event is not None and "hash" not in event                        # the request is not failed; the event is still in memory and in the log stream
    assert sample("gateway_audit_write_failures_total", sink="file") == failures + 1       # ... and the miss is counted, not silent
    log.emit("request", team="t")                                           # the lock is free again: the chain goes on where it was
    assert seqs(tmp_path / "audit.jsonl") == [1, 2]
    assert verify_files([tmp_path / "audit.jsonl"]).ok


def test_the_lock_file_is_not_taken_for_a_log_file(tmp_path):
    log = worker(tmp_path)
    log.emit("request", team="t")
    assert (tmp_path / "audit.jsonl.lock").exists()
    assert [f.name for f in discover_files(tmp_path / "audit.jsonl")] == ["audit.jsonl"]


@pytest.mark.parametrize("workers, each", [(3, 25)])
def test_processes_appending_at_the_same_moment_keep_one_unbroken_chain(tmp_path, workers, each):
    """The real thing: separate processes, all released at once, a small size limit so that the file is rotated while they write."""
    path, ctx = tmp_path / "audit.jsonl", multiprocessing.get_context("spawn")
    go, ready = ctx.Event(), [ctx.Event() for _ in range(workers)]
    procs = [ctx.Process(target=audit_writer, args=(str(path), f"w{i}", each, ready[i], go, 4096)) for i in range(workers)]
    for p in procs:
        p.start()
    try:
        assert all(r.wait(90) for r in ready), "a writer did not start"
        go.set()
        for p in procs:
            p.join(120)
            assert p.exitcode == 0
    finally:
        for p in procs:
            if p.is_alive():
                p.kill()
    files = discover_files(path)
    report = verify_files(files)
    assert report.ok, f"{report.error} ({report.file}, line {report.line})"
    assert report.records == workers * each and seqs(path) == list(range(1, workers * each + 1))
    assert len(files) > 3                                                    # rotation really happened while they were writing
    teams = [json.loads(line)["team"] for f in files for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert sorted({t: teams.count(t) for t in set(teams)}.items()) == [(f"w{i}", each) for i in range(workers)]
