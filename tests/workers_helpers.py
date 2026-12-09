"""Functions that the several-workers tests run in spawned child processes (a child can only run what it can import).

The children are fresh interpreters, so they import prometheus_client AFTER the parent set PROMETHEUS_MULTIPROC_DIR: exactly what a worker of
`python -m app.serve` does. The parent itself imported it long before, in the normal one-process mode, which is why these tests never use
the parent's own metrics."""
from __future__ import annotations

import threading


def release_after(seconds: float, release) -> threading.Timer:
    """A watchdog for a wait that has to end by itself. If it does not (that is the bug a test is looking for), `release` lets go of what the
    waiter is waiting for after `seconds`, so that the test goes on and fails on its assertion instead of hanging. Cancel it when the test passes."""
    timer = threading.Timer(seconds, release)
    timer.daemon = True
    timer.start()
    return timer


def audit_writer(path: str, tag: str, count: int, ready, go, max_file_bytes: int) -> None:
    """One 'worker' appending `count` audit events to a file shared with the others, all starting at the same moment."""
    from app.security.audit import AuditLog
    from app.security.config import AuditConfig

    log = AuditLog(AuditConfig(path=path, max_file_bytes=max_file_bytes, max_files=200))
    ready.set()
    go.wait(60)
    for i in range(count):
        log.emit("request", team=tag, path=f"/v1/chat/completions#{i}", status=200)


def metrics_worker(actions: list, ready, done) -> None:
    """One 'worker' that records metrics, then stays alive (a worker that has exited is a dead one) until the parent has read them.

    actions: ("inc", NAME, labels, amount) | ("set", NAME, labels, value) | ("observe", NAME, labels, value), NAME being a name in app.metrics."""
    from app import metrics

    for kind, name, labels, value in actions:
        metric = getattr(metrics, name)
        metric = metric.labels(*labels) if labels else metric
        getattr(metric, kind)(value)                       # kind is the method: inc, set or observe
    ready.set()
    done.wait(60)
