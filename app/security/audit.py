"""Audit log: who did what, when, from where, and what came of it. Never what was said.

One event per audited API call, plus the security-relevant ones (failed logins, lockouts, key changes, cache wipes, audit
reads). Sinks, all fail-open (a broken sink is counted and logged, it never fails a request):
  - the `gateway.audit` logger  (one JSON line each; picked up by `docker logs` and any log shipper)
  - an in-process ring buffer   (the query API's source when Redis is off; lost on restart)
  - a JSONL file with a HASH CHAIN  (append-only; each record commits to the one before it, so an edited, removed or
    re-ordered record is detected by `python -m app.security audit-verify`. Truncating the TAIL is only detectable if
    you keep the head hash that `audit-verify` prints somewhere else.)
  - Redis streams, one per team plus one for all  (survive restarts; the query API reads these)
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .. import metrics
from .config import AuditConfig
from .redact import redact, redact_obj

log = logging.getLogger("gateway.audit")
GENESIS = "0" * 64

TYPES = ("request", "auth.failure", "auth.locked", "auth.lockout", "access.denied", "request.rejected",
         "key.created", "key.revoked", "key.rotated", "cache.invalidated", "audit.read")
# Failure events are folded when one source repeats them, so a flood cannot push everyone else's history out of a capped log.
FLOOD_TYPES = frozenset({"auth.failure", "auth.locked", "access.denied", "request.rejected"})
FLOOD_WINDOW_S = 30.0
# Never accepted in `detail`, whatever a caller passes: the audit log must not become a copy of the conversations.
FORBIDDEN_DETAIL = frozenset({"content", "messages", "prompt", "completion", "text", "input", "output", "body", "response", "query"})
MAX_STR = 200
MAX_DETAIL_CHARS = 2000


def outcome_for_status(status: int | None) -> str:
    if status is None:
        return "error"
    if status < 400:
        return "success"
    return "denied" if status in (401, 402, 403, 413, 429) else "error"


def _clip(value, depth: int = 0):
    if isinstance(value, str):
        return value if len(value) <= MAX_STR else value[:MAX_STR] + "..."
    if isinstance(value, dict) and depth < 3:
        return {str(k)[:MAX_STR]: _clip(v, depth + 1) for k, v in value.items() if str(k).lower() not in FORBIDDEN_DETAIL}
    if isinstance(value, (list, tuple)) and depth < 3:
        return [_clip(v, depth + 1) for v in list(value)[:50]]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _clip(str(value), depth)


def clean_detail(detail: dict | None) -> dict:
    out = _clip(redact_obj(detail or {}))
    if len(json.dumps(out, default=str)) > MAX_DETAIL_CHARS:
        return {"truncated": True}
    return out


def canonical(event: dict) -> str:
    return json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _digest(event: dict) -> str:
    return hashlib.sha256(canonical({k: v for k, v in event.items() if k != "hash"}).encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, cfg: AuditConfig, *, redis=None, prefix: str = "llmgw-audit", clock=time.time) -> None:
        self.cfg, self.prefix, self.clock = cfg, prefix, clock
        self.redis = redis if cfg.redis_stream else None
        self.path = Path(cfg.path) if cfg.path else None
        self._lock = threading.Lock()
        self._memory: deque[dict] = deque(maxlen=cfg.memory_events)
        self._pending: set[asyncio.Task] = set()
        self._seq, self._prev = 0, GENESIS
        self._recent: dict[tuple, list] = {}
        self._redis_down_until = 0.0
        if self.path is not None and cfg.enabled:
            self._resume_chain()

    # ---- writing ------------------------------------------------------------------------------------------
    def emit(self, type: str, *, outcome: str = "success", team: str | None = None, key_id: str | None = None,
             role: str | None = None, auth: str | None = None, ip: str | None = None, request_id: str | None = None,
             method: str | None = None, path: str | None = None, status: int | None = None,
             latency_ms: float | None = None, detail: dict | None = None, flood_key: str | None = None) -> dict | None:
        """Record one event. Never raises. Returns the stored event, or None when disabled or folded into an earlier one."""
        if not self.cfg.enabled:
            return None
        try:
            now = self.clock()
            detail = clean_detail(detail)
            if type in FLOOD_TYPES:
                # keyed by reason too: a wrong key must not be hidden behind an earlier "no key at all" from the same address
                folded = self._fold((type, flood_key or ip or key_id or "-", detail.get("reason")), now)
                if folded is None:
                    metrics.AUDIT_SUPPRESSED.labels(type).inc()
                    return None
                if folded:
                    detail["folded_earlier_events"] = folded
            event = {"id": f"evt_{uuid.uuid4().hex[:16]}",
                     "ts": datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                     "type": type, "outcome": outcome, "team": team, "key_id": key_id, "role": role, "auth": auth, "ip": ip,
                     "request_id": request_id, "method": method, "path": path, "status": status,
                     "latency_ms": None if latency_ms is None else round(latency_ms, 2), "detail": detail}
            event = {k: (redact(v) if isinstance(v, str) else v) for k, v in event.items() if v is not None or k == "detail"}
            if self.path is not None:
                self._append_file(event)
            self._memory.append(event)
            log.log(logging.INFO if outcome == "success" else logging.WARNING, "audit", extra={"fields": event})
            metrics.AUDIT_EVENTS.labels(type if type in TYPES else "other", outcome).inc()
            self._schedule_redis(event)
            return event
        except Exception as exc:                                    # fail open: auditing must never fail a request
            metrics.AUDIT_FAILURES.labels("emit").inc()
            logging.getLogger("gateway").error("audit_emit_failed", extra={"fields": {"error": type_name(exc)}})
            return None

    def _fold(self, key: tuple, now: float) -> int | None:
        """0 or n: emit now (n earlier events of this kind were folded since the last one). None: fold this one."""
        rec = self._recent.get(key)
        if rec is not None and now - rec[0] < FLOOD_WINDOW_S:
            rec[1] += 1
            return None
        folded = rec[1] if rec else 0
        self._recent[key] = [now, 0]
        if len(self._recent) > 5000:                                # bound memory under a flood of distinct sources
            for k in [k for k, v in self._recent.items() if now - v[0] >= FLOOD_WINDOW_S]:
                del self._recent[k]
        return folded

    # ---- the hash-chained file ----------------------------------------------------------------------------
    def _resume_chain(self) -> None:
        for candidate in (self.path, self.path.with_name(self.path.name + ".1")):
            last = _last_line(candidate)
            if last is None:
                continue
            try:
                rec = json.loads(last)
                self._seq, self._prev = int(rec["seq"]), str(rec["hash"])
            except Exception:
                # A torn last line (crash mid-write) or tampering: continue the chain from a marker so that
                # `audit-verify` flags this exact boundary instead of the log silently restarting.
                self._seq, self._prev = 0, hashlib.sha256(b"broken:" + last.encode("utf-8", "replace")).hexdigest()
                logging.getLogger("gateway").error("audit_chain_broken_at_startup", extra={"fields": {"file": str(candidate)}})
            return

    def _append_file(self, event: dict) -> None:
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if self.path.exists() and self.path.stat().st_size >= self.cfg.max_file_bytes:
                    self._rotate()
                event["seq"], event["prev"] = self._seq + 1, self._prev
                event["hash"] = _digest(event)
                with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
                    fh.write(canonical(event) + "\n")
                self._seq, self._prev = event["seq"], event["hash"]
            except Exception as exc:
                event.pop("seq", None), event.pop("prev", None), event.pop("hash", None)
                metrics.AUDIT_FAILURES.labels("file").inc()
                logging.getLogger("gateway").error("audit_file_write_failed", extra={"fields": {"error": type_name(exc)}})

    def _rotate(self) -> None:
        keep = self.cfg.max_files
        if keep == 0:
            self.path.unlink()
            return
        oldest = self.path.with_name(f"{self.path.name}.{keep}")
        if oldest.exists():
            oldest.unlink()
        for i in range(keep - 1, 0, -1):
            src = self.path.with_name(f"{self.path.name}.{i}")
            if src.exists():
                src.replace(self.path.with_name(f"{self.path.name}.{i + 1}"))
        self.path.replace(self.path.with_name(f"{self.path.name}.1"))

    # ---- Redis streams ------------------------------------------------------------------------------------
    def _schedule_redis(self, event: dict) -> None:
        if self.redis is None or time.monotonic() < self._redis_down_until:
            return
        try:
            task = asyncio.get_running_loop().create_task(self._redis_write(event))
        except RuntimeError:                                         # no running loop (a sync caller): memory + file still have it
            return
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)

    async def _redis_write(self, event: dict) -> None:
        try:
            data = json.dumps(event, ensure_ascii=False)
            pipe = self.redis.pipeline(transaction=False)
            pipe.xadd(f"{self.prefix}:all", {"e": data}, maxlen=self.cfg.stream_maxlen * 5, approximate=True)
            if event.get("team"):
                pipe.xadd(f"{self.prefix}:t:{event['team']}", {"e": data}, maxlen=self.cfg.stream_maxlen, approximate=True)
            await pipe.execute()
        except Exception as exc:
            self._redis_down_until = time.monotonic() + 10
            metrics.AUDIT_FAILURES.labels("redis").inc()
            logging.getLogger("gateway").warning("audit_redis_write_failed", extra={"fields": {"error": type_name(exc)}})

    async def flush(self) -> None:
        """Wait for Redis writes already in flight (read-your-writes for query(); also used at shutdown)."""
        if self._pending:
            await asyncio.gather(*list(self._pending), return_exceptions=True)

    # ---- reading ------------------------------------------------------------------------------------------
    async def query(self, team: str | None, *, limit: int = 100, type: str | None = None,
                    since: float | None = None) -> tuple[list[dict], str]:
        """Newest first. `team=None` is every team (admins only; the route enforces that). Returns (events, source)."""
        await self.flush()
        limit = max(1, min(int(limit), 500))
        if self.redis is not None and time.monotonic() >= self._redis_down_until:
            try:
                return await self._query_redis(team, limit, type, since), "redis"
            except Exception as exc:
                self._redis_down_until = time.monotonic() + 10
                metrics.AUDIT_FAILURES.labels("redis").inc()
                logging.getLogger("gateway").warning("audit_redis_read_failed", extra={"fields": {"error": type_name(exc)}})
        out = []
        for ev in reversed(self._memory):
            if _matches(ev, team, type, since):
                out.append(ev)
                if len(out) >= limit:
                    break
        return out, "memory"

    async def _query_redis(self, team, limit, type, since) -> list[dict]:
        stream = f"{self.prefix}:all" if team is None else f"{self.prefix}:t:{team}"
        out: list[dict] = []
        upper, scanned = "+", 0
        while len(out) < limit and scanned < 5000:
            rows = await self.redis.xrevrange(stream, max=upper, min="-", count=500)
            if not rows:
                break
            for entry_id, fields in rows:
                scanned += 1
                raw = fields.get(b"e", fields.get("e"))
                ev = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
                if _matches(ev, team, type, since):
                    out.append(ev)
                    if len(out) >= limit:
                        break
            last = rows[-1][0]
            upper = "(" + (last.decode() if isinstance(last, bytes) else last)
            if len(rows) < 500:
                break
        return out


def _matches(ev: dict, team: str | None, type: str | None, since: float | None) -> bool:
    if team is not None and ev.get("team") != team:
        return False
    if type is not None and ev.get("type") != type:
        return False
    if since is not None:
        try:
            if datetime.fromisoformat(ev["ts"].replace("Z", "+00:00")).timestamp() < since:
                return False
        except (KeyError, ValueError):
            return False
    return True


def type_name(exc: BaseException) -> str:
    return type(exc).__name__


def _last_line(path: Path) -> str | None:
    try:
        size = path.stat().st_size
        if size == 0:
            return None
        with open(path, "rb") as fh:
            fh.seek(max(0, size - 65536))
            lines = [ln for ln in fh.read().decode("utf-8", "replace").splitlines() if ln.strip()]
        return lines[-1] if lines else None
    except OSError:
        return None


# ---- verification (python -m app.security audit-verify) --------------------------------------------------------
@dataclass
class ChainReport:
    ok: bool
    records: int
    head: str
    first_prev: str | None
    error: str | None = None
    file: str | None = None
    line: int | None = None


def discover_files(path: Path) -> list[Path]:
    """The live file and its rotated siblings, oldest first."""
    rotated = []
    for p in path.parent.glob(path.name + ".*"):
        suffix = p.name[len(path.name) + 1:]
        if suffix.isdigit():
            rotated.append((int(suffix), p))
    files = [p for _, p in sorted(rotated, reverse=True)]
    if path.exists():
        files.append(path)
    return files


def verify_files(files: list[Path]) -> ChainReport:
    head, seq, count, first_prev = GENESIS, None, 0, None
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for lineno, raw in enumerate(fh, 1):
                if not raw.strip():
                    continue
                where = {"file": str(f), "line": lineno}
                try:
                    ev = json.loads(raw)
                    stored, prev, rec_seq = ev["hash"], ev["prev"], int(ev["seq"])
                except Exception:
                    return ChainReport(False, count, head, first_prev, "not a valid audit record", **where)
                if _digest(ev) != stored:
                    return ChainReport(False, count, head, first_prev, "hash mismatch: the record was modified", **where)
                if count == 0:
                    first_prev = prev                       # the oldest retained record anchors the chain
                elif prev != head:
                    return ChainReport(False, count, head, first_prev, "chain broken: a record was removed, inserted or re-ordered", **where)
                elif rec_seq != seq + 1:
                    return ChainReport(False, count, head, first_prev, f"sequence gap: expected {seq + 1}, found {rec_seq}", **where)
                head, seq, count = stored, rec_seq, count + 1
    return ChainReport(True, count, head, first_prev)
