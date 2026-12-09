"""How many worker processes the gateway runs with, and how a limit that is counted per process is shared out between them.

`WEB_CONCURRENCY` is the name uvicorn and gunicorn already read for this number, so a deployment that sets it for them means the
same thing here. `python -m app.serve` starts the workers (README "Several workers"); the application reads the number too, to
split the limits that each worker can only count for itself. Imports nothing from the application: the launcher uses it before
any metric exists.
"""
from __future__ import annotations

from typing import Mapping


def worker_count(env: Mapping[str, str]) -> int:
    """`WEB_CONCURRENCY` as a whole number of at least 1; 1 when it is not set. Anything else is a startup error, not a guess."""
    raw = (env.get("WEB_CONCURRENCY") or "").strip()
    if not raw:
        return 1
    try:
        count = int(raw)
    except ValueError:
        count = 0
    if count < 1:
        raise ValueError(f"WEB_CONCURRENCY must be a whole number of at least 1, not {raw!r}")
    return count


def share(limit: int | None, workers: int) -> int | None:
    """One worker's part of a limit that has to hold for the whole container.

    Each worker counts only what it sees itself, so a cap that is not divided is spent once per worker. Rounded down, so the
    parts never add up to more than the cap (one each at least, so a worker never gets a limit of zero). `None` (no limit) and
    a limit of zero stay as they are."""
    if limit is None or limit <= 0 or workers <= 1:
        return limit
    return max(1, limit // workers)
