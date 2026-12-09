"""The audit log: event shape, the hash chain, rotation, flood folding, and "never what was said"."""
import json

import pytest

from app.security import audit as audit_mod
from app.security.__main__ import main as cli
from app.security.audit import AuditLog, discover_files, outcome_for_status, verify_files
from app.security.config import AuditConfig

SECRET = "gsk_" + "Ab3dEf6hIj9kLm2nOp5qRs8tUv1wXy4z"


class Clock:
    def __init__(self):
        self.t = 1_800_000_000.0

    def __call__(self):
        return self.t


def make(tmp_path=None, **cfg):
    clock = Clock()
    path = str(tmp_path / "audit.jsonl") if tmp_path is not None else ""
    return AuditLog(AuditConfig(path=path, **cfg), clock=clock), clock


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# ------------------------------------------------------------------------------------------------ shape
def test_an_event_carries_who_what_when_and_drops_empty_fields():
    log, _ = make()
    ev = log.emit("request", team="a", key_id="k1", role="member", auth="key", ip="9.9.9.9", request_id="r1", method="POST",
                  path="/v1/chat/completions", status=200, latency_ms=12.3456, detail={"model": "mock-cheap"})
    assert ev["type"] == "request" and ev["outcome"] == "success" and ev["team"] == "a" and ev["latency_ms"] == 12.35
    assert ev["ts"].endswith("Z") and ev["id"].startswith("evt_") and ev["detail"] == {"model": "mock-cheap"}
    bare = log.emit("auth.failure", outcome="denied", ip="1.2.3.4")
    assert "team" not in bare and "key_id" not in bare and bare["detail"] == {}


def test_a_disabled_log_records_nothing():
    log, _ = make(enabled=False)
    assert log.emit("request") is None


def test_outcome_is_derived_from_the_status():
    assert [outcome_for_status(s) for s in (200, 201, 302, 401, 402, 403, 413, 429, 400, 404, 500, 502, None)] == [
        "success", "success", "success", "denied", "denied", "denied", "denied", "denied", "error", "error", "error", "error", "error"]


def test_prompts_and_answers_can_never_be_written_even_if_a_caller_tries():
    log, _ = make()
    ev = log.emit("request", detail={"model": "m", "content": "my secret prompt", "messages": [{"role": "user", "content": "hi"}],
                                     "nested": {"prompt": "again", "ok": 1}, "response": "the answer", "text": "x", "input": "y"})
    dumped = json.dumps(ev)
    for leaked in ("my secret prompt", "again", "the answer", '"hi"'):
        assert leaked not in dumped
    assert ev["detail"]["model"] == "m" and ev["detail"]["nested"] == {"ok": 1}


def test_secrets_in_any_field_are_scrubbed_and_long_values_clipped():
    log, _ = make()
    ev = log.emit("access.denied", path=f"/v1/x?key={SECRET}", request_id=SECRET, detail={"why": f"header was {SECRET}", "long": "z" * 5000})
    dumped = json.dumps(ev)
    assert SECRET not in dumped
    assert len(ev["detail"]["long"]) < 300
    huge = log.emit("request", detail={f"k{i}": "v" * 150 for i in range(40)})
    assert huge["detail"] == {"truncated": True}


def test_emit_never_raises_even_when_the_file_cannot_be_written(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    log = AuditLog(AuditConfig(path=str(blocker / "sub" / "audit.jsonl")))           # a directory below a regular file: impossible
    ev = log.emit("request", team="a")
    assert ev is not None and ev["team"] == "a"                                       # still in memory and in the log stream
    assert "hash" not in ev


# ------------------------------------------------------------------------------------------------ the chain
def test_the_chain_links_every_record_to_the_one_before(tmp_path):
    log, _ = make(tmp_path)
    for i in range(5):
        log.emit("request", team="a", status=200 + i)
    rows = lines(tmp_path / "audit.jsonl")
    assert [r["seq"] for r in rows] == [1, 2, 3, 4, 5]
    assert rows[0]["prev"] == audit_mod.GENESIS
    assert all(rows[i]["prev"] == rows[i - 1]["hash"] for i in range(1, 5))
    report = verify_files([tmp_path / "audit.jsonl"])
    assert report.ok and report.records == 5 and report.head == rows[-1]["hash"]


def test_editing_a_record_is_detected(tmp_path):
    log, _ = make(tmp_path)
    for _ in range(4):
        log.emit("request", team="a", status=200)
    f = tmp_path / "audit.jsonl"
    rows = lines(f)
    rows[1]["status"] = 500                                                            # rewrite history
    f.write_text("\n".join(audit_mod.canonical(r) for r in rows) + "\n", encoding="utf-8")
    report = verify_files([f])
    assert not report.ok and "modified" in report.error and report.line == 2


def test_removing_inserting_or_reordering_records_is_detected(tmp_path):
    log, _ = make(tmp_path)
    for _ in range(5):
        log.emit("request", team="a", status=200)
    f = tmp_path / "audit.jsonl"
    original = f.read_text(encoding="utf-8").splitlines()

    f.write_text("\n".join(original[:2] + original[3:]) + "\n", encoding="utf-8")                  # remove the 3rd
    removed = verify_files([f])
    assert not removed.ok and "removed, inserted or re-ordered" in removed.error and removed.line == 3

    f.write_text("\n".join([original[0], original[2], original[1]] + original[3:]) + "\n", encoding="utf-8")   # swap 2 and 3
    assert not verify_files([f]).ok

    f.write_text("\n".join(original[:2] + [original[1]] + original[2:]) + "\n", encoding="utf-8")  # duplicate one
    assert not verify_files([f]).ok

    f.write_text("\n".join(original[:2] + ["{not json"] + original[2:]) + "\n", encoding="utf-8")
    assert "not a valid audit record" in verify_files([f]).error


def test_removing_the_END_of_the_log_is_only_detectable_against_a_saved_head_hash(tmp_path):
    """Documented limit: a chain cannot prove that nothing was cut off the end. Keeping the printed head hash elsewhere can."""
    log, _ = make(tmp_path)
    for _ in range(5):
        log.emit("request", team="a", status=200)
    f = tmp_path / "audit.jsonl"
    saved_head = verify_files([f]).head
    f.write_text("\n".join(f.read_text(encoding="utf-8").splitlines()[:3]) + "\n", encoding="utf-8")
    truncated = verify_files([f])
    assert truncated.ok and truncated.records == 3                                      # the chain itself still verifies ...
    assert truncated.head != saved_head                                                 # ... but the head no longer matches the saved one


def test_the_chain_continues_across_a_restart(tmp_path):
    first, _ = make(tmp_path)
    for _ in range(3):
        first.emit("request", team="a")
    second, _ = make(tmp_path)                                                          # a new process, same file
    second.emit("request", team="a")
    rows = lines(tmp_path / "audit.jsonl")
    assert [r["seq"] for r in rows] == [1, 2, 3, 4] and rows[3]["prev"] == rows[2]["hash"]
    assert verify_files([tmp_path / "audit.jsonl"]).ok


def test_a_torn_last_line_after_a_crash_is_flagged_at_exactly_that_boundary(tmp_path):
    log, _ = make(tmp_path)
    for _ in range(3):
        log.emit("request", team="a")
    f = tmp_path / "audit.jsonl"
    with open(f, "a", encoding="utf-8") as fh:
        fh.write('{"id":"evt_torn","seq":4,"pre')                                      # the process died mid-write
    again, _ = make(tmp_path)
    again.emit("request", team="a")
    report = verify_files([f])
    assert not report.ok and report.line == 4                                           # flagged, not silently papered over


def test_rotation_keeps_the_chain_and_a_bounded_number_of_files(tmp_path):
    log, _ = make(tmp_path, max_file_bytes=1024, max_files=2)
    for i in range(60):
        log.emit("request", team="a", status=200, detail={"i": i})
    names = sorted(p.name for p in tmp_path.iterdir() if p.name != "audit.jsonl.lock")  # the lock file the workers share is not a log file
    assert names == ["audit.jsonl", "audit.jsonl.1", "audit.jsonl.2"]                   # never more than live + max_files
    files = discover_files(tmp_path / "audit.jsonl")
    assert [p.name for p in files] == ["audit.jsonl.2", "audit.jsonl.1", "audit.jsonl"]    # oldest first
    report = verify_files(files)
    assert report.ok and report.records > 10
    assert report.first_prev != audit_mod.GENESIS                                       # the oldest retained record anchors the chain


def test_verify_cli_reports_intact_and_tampered(tmp_path, capsys):
    log, _ = make(tmp_path)
    for _ in range(3):
        log.emit("request", team="a")
    f = tmp_path / "audit.jsonl"
    assert cli(["audit-verify", str(f)]) == 0
    out = capsys.readouterr().out
    assert "chain intact" in out and "records       : 3" in out and "head hash" in out
    f.write_text(f.read_text(encoding="utf-8").replace('"outcome":"success"', '"outcome":"denied"', 1), encoding="utf-8")
    assert cli(["audit-verify", str(f)]) == 1
    assert "TAMPERED" in capsys.readouterr().out
    assert cli(["audit-verify", str(tmp_path / "missing.jsonl")]) == 2
    assert cli([]) == 2
    assert len(cli.__module__) > 0 and cli(["generate-key"]) == 0 and len(capsys.readouterr().out.strip()) >= 43


# ------------------------------------------------------------------------------------------------ flood protection
def test_a_flood_of_failures_from_one_address_is_folded_into_few_events():
    log, clock = make()
    first = log.emit("auth.failure", outcome="denied", ip="6.6.6.6")
    assert first is not None
    assert all(log.emit("auth.failure", outcome="denied", ip="6.6.6.6") is None for _ in range(50))
    assert log.emit("auth.failure", outcome="denied", ip="7.7.7.7") is not None          # another source is not affected
    assert log.emit("request", team="a") is not None                                      # normal events are never folded
    clock.t += audit_mod.FLOOD_WINDOW_S + 1
    again = log.emit("auth.failure", outcome="denied", ip="6.6.6.6")
    assert again["detail"]["folded_earlier_events"] == 50                                 # nothing is silently lost: it is counted


def test_the_flood_table_stays_bounded():
    log, clock = make()
    for i in range(6000):                                   # 6000 distinct sources over 60 s, twice the 30 s folding window
        log.emit("auth.failure", outcome="denied", ip=f"10.1.{i // 250}.{i % 250}")
        clock.t += 0.01
    assert len(log._recent) < 5000                          # expired entries were pruned along the way, not kept forever


# ------------------------------------------------------------------------------------------------ querying (memory source)
async def test_query_filters_by_team_type_and_time_and_returns_newest_first():
    log, clock = make()
    log.emit("request", team="a", status=200)
    clock.t += 10
    log.emit("key.created", team="a", detail={"key_id": "x"})
    clock.t += 10
    log.emit("request", team="b", status=200)
    clock.t += 10
    log.emit("auth.failure", outcome="denied", ip="1.1.1.1")                              # no team
    rows, source = await log.query("a")
    assert source == "memory" and [r["type"] for r in rows] == ["key.created", "request"]
    assert [r["team"] for r in (await log.query("b"))[0]] == ["b"]
    everything = (await log.query(None))[0]
    assert len(everything) == 4 and everything[0]["type"] == "auth.failure"
    assert [r["type"] for r in (await log.query(None, type="request"))[0]] == ["request", "request"]
    assert len((await log.query(None, since=1_800_000_015.0))[0]) == 2
    assert len((await log.query(None, limit=1))[0]) == 1


async def test_the_memory_ring_is_bounded():
    log, _ = make(memory_events=10)
    for i in range(50):
        log.emit("request", team="a", detail={"i": i})
    rows, _ = await log.query("a", limit=500)
    assert len(rows) == 10 and rows[0]["detail"]["i"] == 49
