"""The launcher (python -m app.serve): TCP_NODELAY on every connection, one /metrics for all workers, the worker count, and an end to a crash loop."""
import asyncio
import http.client
import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import uvicorn
from prometheus_client.parser import text_string_to_metric_families
from uvicorn.server import ServerState

from app import serve
from app.serve import NoDelayHTTPProtocol, RestartBudget, metrics_directory

ROOT = Path(__file__).resolve().parents[2]


async def hello(scope, receive, send):
    if scope["type"] == "http":
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-length", b"2")]})
        await send({"type": "http.response.body", "body": b"hi"})


# ---- TCP_NODELAY ---------------------------------------------------------------------------------------------------------------------
class Recording(NoDelayHTTPProtocol):
    seen: list[int] = []

    def connection_made(self, transport):
        super().connection_made(transport)
        Recording.seen.append(transport.get_extra_info("socket").getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))


def test_a_connection_gets_tcp_nodelay_even_on_a_listening_socket_that_uvicorn_made_itself():
    """With several workers uvicorn hands every worker a socket it made itself (protocol 0): asyncio does not switch Nagle's algorithm off for
    the connections accepted from it (on Windows it never does). The protocol does."""
    Recording.seen.clear()
    config = uvicorn.Config(hello, host="127.0.0.1", port=0, http=Recording, lifespan="off", log_level="warning")
    sock = config.bind_socket()
    server = uvicorn.Server(config)
    thread = threading.Thread(target=lambda: asyncio.run(server.serve(sockets=[sock])), daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 20
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        assert server.started
        conn = http.client.HTTPConnection("127.0.0.1", sock.getsockname()[1], timeout=10)
        conn.request("GET", "/")
        assert conn.getresponse().read() == b"hi"
        conn.close()
    finally:
        server.should_exit = True
        thread.join(20)
        sock.close()
    assert len(Recording.seen) == 1 and Recording.seen[0] != 0


class FakeSocket:
    def __init__(self, family=socket.AF_INET, fail=False):
        self.family, self.fail, self.options = family, fail, []

    def setsockopt(self, *args):
        if self.fail:
            raise OSError("connection reset by peer")
        self.options.append(args)

    def getsockname(self):
        return ("127.0.0.1", 8000)

    def getpeername(self):
        return ("127.0.0.1", 50000)


class FakeTransport:
    def __init__(self, sock):
        self.sock = sock

    def get_extra_info(self, name, default=None):
        return {"socket": self.sock}.get(name, default)


def protocol():
    config = uvicorn.Config(hello, lifespan="off")
    config.load()
    return NoDelayHTTPProtocol(config, ServerState(), {})


async def test_a_connection_that_has_already_gone_does_not_stop_uvicorn_from_taking_it_over():
    p = protocol()
    p.connection_made(FakeTransport(FakeSocket(fail=True)))                    # setsockopt fails: not an error of the request
    assert p in p.connections                                                  # uvicorn's own bookkeeping still ran


async def test_only_tcp_connections_get_the_option():
    p = protocol()
    other, tcp = FakeSocket(family=-1), FakeSocket()
    p.connection_made(FakeTransport(other))
    protocol().connection_made(FakeTransport(tcp))
    assert other.options == [] and tcp.options == [(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)]


# ---- the worker count ----------------------------------------------------------------------------------------------------------------
def test_the_launcher_refuses_a_bad_worker_count_before_it_starts_anything(monkeypatch, capsys):
    monkeypatch.setattr(serve, "load_dotenv", lambda: None)                    # not the developer's .env
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)
    assert serve.main(["--workers", "0"]) == 2
    monkeypatch.setenv("WEB_CONCURRENCY", "two")
    assert serve.main([]) == 2
    assert "WEB_CONCURRENCY" in capsys.readouterr().err


@pytest.fixture
def stubbed_uvicorn(monkeypatch, tmp_path):
    """main() with nothing started for real: the server, the supervisor and the listening socket are stand-ins that record what they were given."""
    configs, started = [], []

    class FakeServer:
        started = True

        def __init__(self, config):
            configs.append(config)

        def run(self, sockets=None):
            started.append("server")

    class FakeSupervisor:
        gave_up = False

        def __init__(self, config, target, sockets, **kwargs):
            started.append("supervisor")

        def run(self):
            pass

    class FakeListeningSocket:
        def close(self):
            pass

    monkeypatch.setattr(serve, "load_dotenv", lambda: None)
    monkeypatch.setattr(serve.uvicorn, "Server", FakeServer)
    monkeypatch.setattr(serve, "_Supervisor", FakeSupervisor)
    monkeypatch.setattr(uvicorn.Config, "bind_socket", lambda self: FakeListeningSocket())
    monkeypatch.setenv("WEB_CONCURRENCY", "1")                                  # main() exports the number it settled on: put it back afterwards
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path / "metrics"))
    return configs, started


def test_one_worker_and_several_both_hand_the_protocol_to_uvicorn(stubbed_uvicorn):
    """The protocol only helps if the configuration names it: one worker runs in the launcher's own process, several through the supervisor."""
    configs, started = stubbed_uvicorn
    assert serve.main(["--workers", "1"]) == 0 and serve.main(["--workers", "3"]) == 0
    assert started == ["server", "supervisor"]
    assert [c.http for c in configs] == [NoDelayHTTPProtocol, NoDelayHTTPProtocol] and [c.workers for c in configs] == [1, 3]


@pytest.mark.parametrize("windows, workers, warned", [(True, 2, True), (False, 2, False), (True, 1, False)])
def test_several_workers_on_windows_are_called_development_only(stubbed_uvicorn, monkeypatch, windows, workers, warned):
    """uvicorn stops its workers on Windows with a console break event that can end other programs sharing the console: say so (README)."""
    said = []

    class Recorder:
        def info(self, *args):
            pass

        def warning(self, message, *args):
            said.append(message % args if args else message)

    monkeypatch.setattr(serve, "log", Recorder())
    monkeypatch.setattr(serve, "_on_windows", lambda: windows)
    assert serve.main(["--workers", str(workers)]) == 0
    assert said == ([serve.WINDOWS_WARNING] if warned else []) and "development only" in serve.WINDOWS_WARNING


# ---- the metrics directory ---------------------------------------------------------------------------------------------------------
def test_a_fresh_metrics_directory_is_made_when_none_is_named():
    directory, created = metrics_directory({})
    try:
        assert created and directory.is_dir() and list(directory.iterdir()) == []
    finally:
        directory.rmdir()


def test_a_named_metrics_directory_is_used_but_cleared_of_the_leftovers_of_an_earlier_run(tmp_path):
    for name in ("counter_1.db", "gauge_livemax_2.db", "gauge_all_3.db", "histogram_4.db", "keep.txt"):
        (tmp_path / name).write_bytes(b"x")
    directory, created = metrics_directory({"PROMETHEUS_MULTIPROC_DIR": str(tmp_path)})
    assert directory == tmp_path and not created
    assert sorted(p.name for p in tmp_path.iterdir()) == ["keep.txt"]           # counters of a container that is gone must not be added again
    new = tmp_path / "does" / "not" / "exist"
    assert metrics_directory({"PROMETHEUS_MULTIPROC_DIR": str(new)}) == (new, False) and new.is_dir()


# ---- a crash loop --------------------------------------------------------------------------------------------------------------------
def test_five_replaced_workers_within_a_minute_are_a_crash_loop_and_four_are_not():
    now = [0.0]
    budget = RestartBudget(limit=5, window_s=60, clock=lambda: now[0])
    assert not budget.record(2)
    now[0] = 10
    assert not budget.record(2)                                                 # four so far
    assert not budget.record(0)                                                 # nothing replaced: still four
    now[0] = 20
    assert budget.record(1)                                                     # the fifth
    now[0] = 200
    assert not budget.record(1)                                                 # the old ones fell out of the window: one restart now


# ---- a worker that is still starting -------------------------------------------------------------------------------------------------------
class FakeWorker:
    """What the supervisor sees of one of uvicorn's worker handles: a pid, the process behind it, and an is_alive() that sends a ping."""
    created = 0

    def __init__(self, *args, exists=True, answers=True):
        FakeWorker.created += 1
        self.pid, self.exists, self.answers, self.pings = 1000 + FakeWorker.created, exists, answers, 0
        self.process = types.SimpleNamespace(is_alive=lambda: self.exists)

    def start(self):
        pass

    def kill(self):
        self.exists = False

    def join(self):
        pass

    def is_alive(self, timeout=5):
        if not self.exists:
            return False
        self.pings += 1
        return self.answers


@pytest.fixture
def supervisor(monkeypatch):
    """A supervisor over stand-in workers and a clock the test moves; uvicorn's supervisor takes over SIGINT and SIGTERM when it is made."""
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    monkeypatch.setattr(uvicorn.supervisors.multiprocess, "Process", FakeWorker)       # the replacements are stand-ins too
    now = [0.0]

    def make(**kwargs):
        return serve._Supervisor(uvicorn.Config(hello, workers=1), target=None, sockets=[], clock=lambda: now[0], **kwargs), now

    return make


def test_a_worker_that_is_still_starting_is_not_killed_for_failing_to_answer_a_ping(supervisor):
    """uvicorn kills a worker that cannot answer within 5 s, one that is busy importing the application (and holds the interpreter lock) too."""
    sup, now = supervisor(grace_s=100)
    worker = FakeWorker(answers=False)
    sup.processes = [worker]
    for second in (0, 50, 99):
        now[0] = second
        sup.keep_subprocess_alive()
    assert sup.processes == [worker] and worker.pings == 0 and not sup.gave_up


def test_after_the_grace_period_a_worker_that_does_not_answer_is_replaced_and_its_replacement_gets_a_grace_period_of_its_own(supervisor):
    sup, now = supervisor(grace_s=100)
    silent = FakeWorker(answers=False)
    sup.processes = [silent]
    sup.keep_subprocess_alive()                                                 # first seen at 0
    now[0] = 101
    sup.keep_subprocess_alive()
    assert silent.pings == 1 and not silent.exists and sup.processes != [silent]          # asked, no answer: killed, replaced
    replacement = sup.processes[0]
    replacement.answers = False
    now[0] = 102
    sup.keep_subprocess_alive()
    assert sup.processes == [replacement] and replacement.pings == 0           # starting: left alone, like the first one was
    now[0] = 202
    sup.keep_subprocess_alive()
    assert replacement.pings == 1 and sup.processes != [replacement]           # and judged like any other once its time is up


def test_a_worker_that_answers_is_left_alone_before_and_after_the_grace_period(supervisor):
    sup, now = supervisor(grace_s=100)
    worker = FakeWorker()
    sup.processes = [worker]
    for second in (0, 50, 150, 300):
        now[0] = second
        sup.keep_subprocess_alive()
    assert sup.processes == [worker] and worker.pings == 2                     # asked at 150 and 300, not before


def test_a_worker_that_exits_while_starting_is_replaced_at_once_and_counts_towards_a_crash_loop(supervisor):
    """The grace period is for a worker that is there and cannot answer yet, not for one that crashed."""
    sup, now = supervisor(grace_s=100, budget=RestartBudget(limit=2, window_s=60, clock=lambda: 0.0))
    first = FakeWorker()
    sup.processes = [first]
    sup.keep_subprocess_alive()
    first.exists = False                                                        # crashed 1 s after it started
    now[0] = 1
    sup.keep_subprocess_alive()
    second = sup.processes[0]
    assert second is not first and second.exists and not sup.gave_up
    second.exists = False
    sup.keep_subprocess_alive()
    assert sup.processes[0] is not second and sup.gave_up and sup.should_exit.is_set()


# ---- the whole thing: python -m app.serve ------------------------------------------------------------------------------------------------
def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get(port, path, timeout=10):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def sample(text, name, **labels):
    for family in text_string_to_metric_families(text.decode() if isinstance(text, bytes) else text):
        for s in family.samples:
            if s.name == name and all(s.labels.get(k) == v for k, v in labels.items()):
                return s.value
    return None


def process_exists(pid):
    try:
        os.kill(pid, 0)                                                         # signal 0 only asks whether the process is there (POSIX)
    except ProcessLookupError:
        return False
    try:                                                                        # a zombie, waiting for a parent that is gone, is gone for our purposes
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return True


def wait_until_gone(pids, timeout=20):
    deadline = time.monotonic() + timeout
    while any(process_exists(pid) for pid in pids) and time.monotonic() < deadline:
        time.sleep(0.1)
    return not any(process_exists(pid) for pid in pids)


class Launched:
    def __init__(self, proc, port, log_path):
        self.proc, self.port, self.log_path = proc, port, log_path

    def log(self):
        return self.log_path.read_text(encoding="utf-8", errors="replace")[-4000:]

    def stop(self):
        """Stop it the way a container is stopped: SIGTERM, and wait for the launcher to take its workers with it.

        Windows has no signal that only the launcher gets, and its console is shared (see the `launch` fixture), so there the launcher and
        its workers are killed instead; what a graceful stop must do (exit status, the metrics directory, the workers) is asserted by the
        POSIX run."""
        if self.proc.poll() is not None:
            return
        if os.name == "nt":
            self.kill_tree()
            return
        self.proc.send_signal(signal.SIGTERM)
        try:
            self.proc.wait(60)
        except subprocess.TimeoutExpired:
            self.kill_tree()                                                    # a launcher that ignores SIGTERM: the whole group

    def kill_tree(self):
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True)
        else:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)                      # the launcher and its workers: one process group
            except ProcessLookupError:
                pass
        self.proc.wait(30)


@pytest.fixture
def launch(tmp_path):
    """Starts `python -m app.serve` as a process of its own.

    On Windows uvicorn stops a worker with os.kill(pid, CTRL_BREAK_EVENT), and for a pid that does not lead a process group Windows delivers
    that event to EVERY process attached to the console. The launcher and its workers would take the test run with them (exit status
    0xC000013A; it ended three runs of these very tests, and a small experiment reproduced it every time). A console of its own, hidden,
    keeps the event inside the launcher's tree."""
    launched = []
    before = set(Path(tempfile.gettempdir()).glob("gateway-metrics-*"))

    def start(*args, env=None):
        port = free_port()
        log_path = tmp_path / f"serve{len(launched)}.log"
        environ = {k: v for k, v in os.environ.items() if k.upper() not in ("PROMETHEUS_MULTIPROC_DIR", "WEB_CONCURRENCY")}
        environ.update(env or {})
        extra = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW} if os.name == "nt"
                 else {"start_new_session": True})
        with open(log_path, "wb") as log:
            proc = subprocess.Popen([sys.executable, "-m", "app.serve", "--port", str(port), "--no-factory", *args],
                                    cwd=ROOT, env=environ, stdout=log, stderr=subprocess.STDOUT, **extra)
        launched.append(Launched(proc, port, log_path))
        return launched[-1]

    yield start
    for item in launched:
        item.stop()
    if os.name == "nt":                                                         # a launcher that was killed cannot remove the directory it made
        for leftover in set(Path(tempfile.gettempdir()).glob("gateway-metrics-*")) - before:
            shutil.rmtree(leftover, ignore_errors=True)


def wait_until_up(launched, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        assert launched.proc.poll() is None, f"the launcher exited with {launched.proc.returncode}:\n{launched.log()}"
        try:
            status, body = get(launched.port, "/pid", 2)
            if status == 200:
                return json.loads(body)
        except OSError:
            pass
        time.sleep(0.25)
    pytest.fail(f"no answer within {timeout} s:\n{launched.log()}")


def test_two_workers_answer_and_one_metrics_endpoint_adds_them_up(launch):
    launched = launch("--app", "tests.workers_app:app", "--workers", "2", env={"WEB_CONCURRENCY": "7"})
    first = wait_until_up(launched)
    assert first["workers"] == "2"                                              # --workers wins over the environment, and the workers are told the same number
    directory = Path(first["metrics_dir"])
    assert directory.is_dir()
    seen, total, deadline = set(), 0, time.monotonic() + 90
    while len(seen) < 2 and time.monotonic() < deadline:                        # connections go to whichever worker accepts first: keep going until both did
        with ThreadPoolExecutor(8) as pool:
            for status, body in pool.map(lambda _: get(launched.port, "/count"), range(16)):
                assert status == 200
                seen.add(json.loads(body)["pid"])
                total += 1
    assert len(seen) == 2, f"only one worker answered:\n{launched.log()}"
    status, body = get(launched.port, "/metrics")
    assert status == 200 and sample(body, "gateway_http_requests_total", route="/count", status="200") == total      # whichever worker answers the scrape
    launched.stop()
    if os.name == "posix":
        assert launched.proc.returncode == 0, launched.log()                    # SIGTERM is a normal stop
        assert not directory.exists()                                           # the launcher removes the directory it made
        assert wait_until_gone(seen), "a worker outlived the launcher"
    else:
        shutil.rmtree(directory, ignore_errors=True)                            # a killed launcher cannot clean up after itself


def test_one_worker_is_the_plain_single_process_setup(launch):
    launched = launch("--app", "tests.workers_app:app", "--workers", "1")
    first = wait_until_up(launched)
    assert first["workers"] == "1" and first["metrics_dir"] is None             # no multiprocess mode: nothing changes for the default
    status, body = get(launched.port, "/metrics")
    assert status == 200 and b"python_info" in body


def test_the_launcher_stops_with_the_startup_failure_status_when_the_workers_keep_dying(launch):
    launched = launch("--app", "tests.workers_crash_app:app", "--workers", "2")
    try:
        launched.proc.wait(90)                                                  # five restarts take a few seconds
    except subprocess.TimeoutExpired:
        pytest.fail(f"still restarting workers after 90 s:\n{launched.log()}")
    assert launched.proc.returncode == 3, launched.log()
    assert "Workers keep dying" in launched.log()


def test_workers_that_are_slow_to_start_are_not_replaced_for_it(launch):
    """An import that keeps the interpreter lock for longer than uvicorn's 5 s ping timeout (a model load on a machine that is short of memory)
    got every worker killed and replaced, again and again, until the launcher gave up (measured in the image: README "Several workers")."""
    launched = launch("--app", "tests.workers_slow_app:app", "--workers", "2", env={"SLOW_START_S": "7"})
    wait_until_up(launched, timeout=90)
    log = launched.log()
    assert " died" not in log and "Workers keep dying" not in log, log


@pytest.mark.skipif(sys.platform != "linux", reason="the stall comes from the delayed acknowledgements of Linux's TCP stack")
def test_a_kept_alive_connection_is_not_held_back_by_nagles_algorithm(launch):
    """The headers and the body leave in two writes. Without TCP_NODELAY the second waits for the client's delayed acknowledgement:
    about 40 ms for every request on the connection (measured in README "Several workers"); with it, a millisecond or two."""
    launched = launch("--app", "tests.workers_app:app", "--workers", "2")
    wait_until_up(launched)
    conn = http.client.HTTPConnection("127.0.0.1", launched.port, timeout=10)
    times = []
    for _ in range(40):
        started = time.perf_counter()
        conn.request("GET", "/pid")
        conn.getresponse().read()
        times.append(time.perf_counter() - started)
    conn.close()
    assert statistics.median(times[5:]) < 0.02, f"median {statistics.median(times[5:]) * 1000:.1f} ms per request on one connection"
