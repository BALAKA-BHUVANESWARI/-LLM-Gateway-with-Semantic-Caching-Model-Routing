"""Run the gateway:   python -m app.serve [--host 0.0.0.0] [--port 8000] [--workers N]

One worker behaves like `uvicorn app.main:create_app --factory`. The number of workers is `--workers`, else `WEB_CONCURRENCY`,
else 1. Several workers need four things that plain `uvicorn --workers` does not do (measured in README "Several workers"):

  1. TCP_NODELAY. With several workers uvicorn creates the listening socket itself, with protocol 0, and asyncio switches Nagle's
     algorithm off only for connections accepted from a socket whose protocol is TCP. Without that, the second write of every
     response on a kept-alive connection (headers go first, then the body) waits for the client's delayed acknowledgement:
     about 40 ms on each request.
  2. One /metrics for all workers. prometheus_client's multiprocess mode needs a directory that is empty at the start and that is
     named before the first worker imports the library, so this creates it, passes it on and removes it at the end.
  3. An end to a crash loop. uvicorn's supervisor starts a new worker whenever one dies, however often that happens: a worker
     that cannot start (no admin key, say) would be restarted for ever and the container would look alive. Here the launcher
     gives up and exits with status 3 (what uvicorn uses for a failed start), so that Docker's restart policy takes over.
  4. Time to start. uvicorn kills a worker that does not answer its ping within 5 s, even while the worker is still loading the
     model; on a machine that is short of memory that replaced workers again and again. A new worker is not pinged for 3 minutes.

For development with reloading keep using `uvicorn app.main:create_app --factory --reload`: one process needs none of this.
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import socket
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Callable, Sequence

import uvicorn
from dotenv import load_dotenv
from uvicorn.protocols.http.auto import AutoHTTPProtocol
from uvicorn.supervisors import Multiprocess

from .workers import worker_count

log = logging.getLogger("uvicorn.error")        # uvicorn's own start and stop messages go here too
DEFAULT_APP = "app.main:create_app"
STARTUP_FAILURE = 3                             # the exit status uvicorn uses when the server could not start
MULTIPROC_ENV = "PROMETHEUS_MULTIPROC_DIR"      # the name prometheus_client reads (app/metrics.py: render)
RESTART_LIMIT = 5                               # worker restarts within RESTART_WINDOW_S that count as a crash loop
RESTART_WINDOW_S = 60.0
STARTUP_GRACE_S = 180.0                         # a new worker is not asked to answer pings for this long (about five times what loading the model takes)
WINDOWS_WARNING = ("Several workers on Windows are for development only: uvicorn stops each worker with a console break event, which Windows "
                   "delivers to every program attached to this console, so it can end other programs started from it. The Docker image runs Linux.")


def _on_windows() -> bool:
    return os.name == "nt"


# ---- 1. TCP_NODELAY --------------------------------------------------------------------------------------------------------------
class NoDelayHTTPProtocol(AutoHTTPProtocol):
    """The protocol uvicorn would pick itself (h11, or httptools when installed), plus TCP_NODELAY on every connection it accepts.

    The option is set here, on the accepted connection, rather than on the listening socket or by giving that socket the TCP protocol:
    what an accepted connection inherits differs between systems, Python ignores a protocol given together with a file descriptor on
    Windows, and asyncio's Windows event loop never sets the option on connections it accepts at all."""

    def connection_made(self, transport) -> None:           # type: ignore[override]
        sock = transport.get_extra_info("socket")
        if sock is not None and sock.family in (socket.AF_INET, socket.AF_INET6):
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:                                  # the peer is already gone; connection_lost follows
                pass
        super().connection_made(transport)


# ---- 2. one /metrics -------------------------------------------------------------------------------------------------------------
def metrics_directory(environ: dict[str, str]) -> tuple[Path, bool]:
    """The directory for prometheus_client's multiprocess mode, and whether this call made it (then the caller removes it).

    One named in PROMETHEUS_MULTIPROC_DIR is used as it is, after the leftovers of an earlier run are deleted from it: the library
    adds up every file it finds there, so counters of a container that has since been replaced would be counted again."""
    given = environ.get(MULTIPROC_ENV)
    if not given:
        return Path(tempfile.mkdtemp(prefix="gateway-metrics-")), True
    path = Path(given)
    path.mkdir(parents=True, exist_ok=True)
    for prefix in ("counter_", "gauge_", "histogram_"):
        for leftover in path.glob(f"{prefix}*.db"):
            leftover.unlink(missing_ok=True)
    return path, False


# ---- 3. a crash loop -------------------------------------------------------------------------------------------------------------
class RestartBudget:
    """Counts worker restarts inside a sliding window."""

    def __init__(self, limit: int = RESTART_LIMIT, window_s: float = RESTART_WINDOW_S, clock: Callable[[], float] = time.monotonic) -> None:
        self.limit, self.window_s, self.clock = limit, window_s, clock
        self._times: deque[float] = deque()

    def record(self, restarts: int) -> bool:
        """Note that `restarts` workers were just replaced. True once `limit` replacements fall inside the window."""
        now = self.clock()
        self._times.extend([now] * restarts)
        while self._times and now - self._times[0] > self.window_s:
            self._times.popleft()
        return len(self._times) >= self.limit


class _Supervisor(Multiprocess):
    """uvicorn's supervisor, with an end to a crash loop and a grace period for workers that are still starting.

    Each half second uvicorn asks every worker to answer a ping within 5 s and kills and replaces one that does not, one that is still
    importing the application included. The thread that answers needs the interpreter lock, and a worker that is loading the model on
    a machine that is short of memory can hold the lock for longer (README "Several workers": a start that took 231 s instead of 35,
    with six replacements, each of which loads the model again and so makes it worse). A worker younger than `grace_s` is therefore
    only checked for being there at all: one that crashes is still replaced at once, one that merely cannot answer yet is left alone."""

    def __init__(self, *args, budget: RestartBudget | None = None, grace_s: float = STARTUP_GRACE_S,
                 clock: Callable[[], float] = time.monotonic, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.budget = budget or RestartBudget()
        self.grace_s, self.clock = grace_s, clock
        self.gave_up = False

    def _skip_the_ping_for_workers_that_are_starting(self) -> None:
        now = self.clock()
        for process in self.processes:
            first_seen = process.__dict__.setdefault("first_seen", now)
            if now - first_seen < self.grace_s:
                process.is_alive = process.process.is_alive        # shadows uvicorn's method: is the process there, without the ping
            else:
                process.__dict__.pop("is_alive", None)             # uvicorn's own check again: there, and answering

    def keep_subprocess_alive(self) -> None:
        self._skip_the_ping_for_workers_that_are_starting()
        before = [p.pid for p in self.processes]
        super().keep_subprocess_alive()                       # replaces the workers that died
        replaced = sum(1 for old, p in zip(before, self.processes) if p.pid != old)
        if self.budget.record(replaced) and not self.gave_up:
            self.gave_up = True
            log.error("Workers keep dying (%d replaced within %d s): stopping, so that the container's restart policy takes over",
                      self.budget.limit, self.budget.window_s)
            self.should_exit.set()


# ---- the command -----------------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m app.serve", description="Run the LLM gateway with one or several uvicorn workers.")
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (the Docker image uses 0.0.0.0)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--workers", type=int, default=None, help="worker processes; default: $WEB_CONCURRENCY, else 1")
    p.add_argument("--app", default=DEFAULT_APP, help="what to serve, as module:attribute (default: the gateway)")
    p.add_argument("--no-factory", action="store_true", help="--app is an ASGI application, not a function that returns one")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv()                                             # as create_app does: a .env file next to the project is honoured
    try:
        workers = args.workers if args.workers is not None else worker_count(os.environ)
        if workers < 1:
            raise ValueError(f"--workers must be at least 1, not {workers}")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    os.environ["WEB_CONCURRENCY"] = str(workers)              # the workers read it too (app/workers.py), and must agree with --workers

    config = uvicorn.Config(args.app, host=args.host, port=args.port, factory=not args.no_factory, workers=workers,
                            http=NoDelayHTTPProtocol)
    server = uvicorn.Server(config)
    if workers == 1:
        try:
            server.run()
        except KeyboardInterrupt:
            pass
        return 0 if server.started else STARTUP_FAILURE

    directory, created = metrics_directory(os.environ)
    os.environ[MULTIPROC_ENV] = str(directory)                # before the first worker starts: they inherit it, then import prometheus_client
    sock = supervisor = None
    try:
        log.info("Running %d workers; /metrics adds them up (files in %s)", workers, directory)
        if _on_windows():
            log.warning(WINDOWS_WARNING)
        sock = config.bind_socket()
        supervisor = _Supervisor(config, target=server.run, sockets=[sock])
        supervisor.run()
    except KeyboardInterrupt:
        pass
    finally:
        if sock is not None:
            sock.close()
        if created:
            shutil.rmtree(directory, ignore_errors=True)
    return STARTUP_FAILURE if supervisor is not None and supervisor.gave_up else 0


if __name__ == "__main__":
    sys.exit(main())
