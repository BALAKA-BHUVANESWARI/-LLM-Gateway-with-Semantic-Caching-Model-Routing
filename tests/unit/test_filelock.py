"""The lock that the workers share when they append to the audit file."""
import subprocess
import sys
import threading
import time

import pytest

from app.security.filelock import FileLock, FileLockTimeout
from tests.workers_helpers import release_after

HOLDER = """
import sys, time
from app.security.filelock import FileLock
lock = FileLock(sys.argv[1], 5.0)
lock.__enter__()
print("held", flush=True)
time.sleep(120)
"""


def test_a_second_holder_is_kept_out_for_the_whole_wait_and_then_gives_up(tmp_path):
    path = tmp_path / "x.lock"
    with FileLock(path, 5.0) as first:
        watchdog = release_after(8, lambda: first.__exit__(None, None, None))      # a wait without an end must fail the test, not hang it
        try:
            started = time.monotonic()
            with pytest.raises(FileLockTimeout):
                with FileLock(path, 0.3):
                    pytest.fail("two holders at once")
            assert time.monotonic() - started >= 0.25                     # it did wait, it did not fail at once
        finally:
            watchdog.cancel()


def test_the_lock_is_free_again_after_the_block_even_when_the_block_raised(tmp_path):
    path = tmp_path / "x.lock"
    with pytest.raises(RuntimeError):
        with FileLock(path, 1.0):
            raise RuntimeError("boom")
    with FileLock(path, 0.5):                                              # would time out if the first holder had kept it
        pass


def test_a_waiter_gets_the_lock_as_soon_as_the_holder_lets_go(tmp_path):
    path = tmp_path / "x.lock"
    holding, waited = threading.Event(), []

    def hold():
        with FileLock(path, 1.0):
            holding.set()
            time.sleep(0.4)

    thread = threading.Thread(target=hold)
    thread.start()
    assert holding.wait(5)
    started = time.monotonic()
    with FileLock(path, 5.0):
        waited.append(time.monotonic() - started)
    thread.join()
    assert 0.15 <= waited[0] < 3                                           # it waited for the holder, and not for its own timeout


def test_another_process_is_kept_out_and_a_holder_that_is_killed_leaves_nothing_behind(tmp_path):
    path = tmp_path / "x.lock"
    holder = subprocess.Popen([sys.executable, "-c", HOLDER, str(path)], stdout=subprocess.PIPE, text=True)
    watchdog = release_after(8, holder.kill)                               # a wait without an end must fail the test, not hang it
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(FileLockTimeout):
            with FileLock(path, 0.3):
                pytest.fail("two holders at once")
        holder.kill()                                                      # a worker that crashes: no chance to release anything
        holder.wait(30)
        with FileLock(path, 10.0):                                         # the system released the lock when the process died
            pass
    finally:
        watchdog.cancel()
        holder.kill()
        holder.wait(30)
        holder.stdout.close()


def test_an_error_that_is_not_contention_is_raised_at_once_and_not_waited_out(tmp_path):
    started = time.monotonic()
    with pytest.raises(OSError) as raised:
        with FileLock(tmp_path / "no-such-directory" / "x.lock", 30.0):
            pass
    assert not isinstance(raised.value, FileLockTimeout) and time.monotonic() - started < 5


def test_an_error_from_the_locking_call_itself_is_not_taken_for_a_busy_lock_and_the_file_is_closed(tmp_path, monkeypatch):
    """Only "someone else holds it" is worth waiting for: a disk or permission error would otherwise look like a 2 second wait on every
    audit event, and the descriptor must not leak out of each failed attempt."""
    import errno
    import os

    from app.security import filelock

    def broken(fd):
        raise OSError(errno.EIO, "input/output error")

    opened, closed = [], []
    real_open, real_close = os.open, os.close
    monkeypatch.setattr(filelock, "_try_lock", broken)
    monkeypatch.setattr(filelock.os, "open", lambda *a, **k: opened.append(real_open(*a, **k)) or opened[-1])
    monkeypatch.setattr(filelock.os, "close", lambda fd: closed.append(fd) or real_close(fd))
    started = time.monotonic()
    with pytest.raises(OSError) as raised:
        with FileLock(tmp_path / "x.lock", 30.0):
            pass
    assert raised.value.errno == errno.EIO and time.monotonic() - started < 5
    assert opened and closed == opened
