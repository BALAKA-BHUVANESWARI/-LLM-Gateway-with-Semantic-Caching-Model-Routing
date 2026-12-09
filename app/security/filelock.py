"""A lock that several processes can share: a file that one process at a time holds.

POSIX uses flock(2); Windows uses msvcrt.locking on the file's first byte. The system lets go of the lock when its holder exits, killed or
not, so a worker that crashes cannot leave it held. flock belongs to an open file, not to a process, so two holders in the SAME process
keep each other out too (POSIX `lockf` would let both in).

Waiting is bounded: a holder that is stuck (a disk that stopped answering) must not hang every other worker's event loop with it.
"""
from __future__ import annotations

import errno
import os
import time

try:
    import fcntl

    def _try_lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)

    _BUSY = (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES)           # "someone else holds it", as opposed to a real error
except ImportError:                                                    # Windows has no fcntl
    import msvcrt

    def _try_lock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

    _BUSY = (errno.EACCES, errno.EDEADLOCK)


class FileLockTimeout(TimeoutError):
    """The lock stayed held by someone else for the whole wait."""


class FileLock:
    """`with FileLock(path, timeout_s): ...` holds the lock named by `path` (a file, made if it is missing) for the block."""

    def __init__(self, path, timeout_s: float = 2.0) -> None:
        self.path, self.timeout_s = os.fspath(path), timeout_s
        self._fd: int | None = None

    def __enter__(self) -> "FileLock":
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        deadline = time.monotonic() + self.timeout_s
        pause = 0.0005
        try:
            while True:
                try:
                    _try_lock(fd)
                    break
                except OSError as exc:
                    if exc.errno not in _BUSY:
                        raise                                          # not "held by someone else": retrying cannot help
                if time.monotonic() >= deadline:
                    raise FileLockTimeout(f"{self.path} stayed locked for {self.timeout_s} s")
                time.sleep(pause)
                pause = min(pause * 2, 0.01)
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return self

    def __exit__(self, *exc_info) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            _unlock(fd)
        finally:
            os.close(fd)                                               # closing releases it as well
