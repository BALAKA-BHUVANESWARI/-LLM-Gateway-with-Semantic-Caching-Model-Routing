"""The live sampler: judges a small share of real traffic in the background and uses the verdicts two ways.

  * routed answers      -> measured adequacy per (model, complexity) for the routing engine (StatsRegistry.observe_quality)
  * semantic cache hits -> was the cached answer adequate for the NEW question? (the cache's precision, by similarity band)

It never slows or fails a request: the hot path makes a sampling decision and a non-blocking queue put, nothing else. One worker
task does the judging, spaced out by min_interval_s and inside a rolling token budget, and it survives any judge failure.
Prompts and answers are held in memory only until they are judged: never logged, never stored, never a metric label. Text that
looks sensitive (emails, numbers, keys, "password"...) is never sent to the judge at all.
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass

from .. import metrics
from ..cache.policy import looks_sensitive
from ..config import Pricing
from ..routing.profiles import COMPLEXITIES
from ..routing.stats import StatsRegistry
from ..workers import share
from .config import QualityConfig
from .judge import Judge, JudgeBudget, VerdictCache
from .stats import BAND_LABELS, similarity_band, wilson_interval

log = logging.getLogger("gateway.quality")
HOLD_CHARS = 100_000      # a queued job keeps at most this much text in memory (the queue is bounded, so memory is too)


@dataclass
class Job:
    kind: str                       # "response" | "cache_hit"
    question: str
    answer: str
    model: str = ""
    complexity: str = "n/a"
    similarity: float | None = None


def single_turn_question(request) -> str | None:
    """The question when the request is ONE plain user message, else None. A system prompt, earlier turns or tools change what a
    good answer is, and the judge would not see them (sending them would also widen what leaves the gateway), so such requests
    are not judged."""
    if request.tools or len(request.messages) != 1:
        return None
    message = request.messages[0]
    return message.content if message.role == "user" and message.content and not message.tool_calls else None


class QualityService:
    def __init__(self, cfg: QualityConfig, judge: Judge, stats: StatsRegistry | None = None, *,
                 rng: random.Random | None = None, sleep=asyncio.sleep, clock=time.monotonic, after_observe=None) -> None:
        self.cfg, self.judge, self.stats = cfg, judge, stats
        self.rng = rng or random.Random(cfg.seed)
        self.sleep, self.clock = sleep, clock
        self.after_observe = after_observe                  # async callable: persist the routing statistics after an update
        self._queue: asyncio.Queue[Job] | None = None
        self._task: asyncio.Task | None = None
        self._last_call = float("-inf")
        self.counts: Counter = Counter()                    # (kind, outcome) -> n, for GET /v1/quality/stats
        self._audit: dict[str, list[int]] = {b: [0, 0] for b in BAND_LABELS}              # band -> [adequate, inadequate]
        self._responses: dict[tuple[str, str], list[int]] = {}                             # (model, complexity) -> [adequate, judged]

    # ---- lifecycle ----------------------------------------------------------------
    async def start(self) -> None:
        if self._task is not None or not self.cfg.enabled:
            return
        self._queue = asyncio.Queue(maxsize=self.cfg.max_queue)         # created inside the running loop
        self._task = asyncio.create_task(self._run(), name="quality-judge")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        self._queue = None

    async def drain(self) -> None:
        """Wait until every queued job has been judged (tests, and a clean shutdown of an evaluation)."""
        if self._queue is not None:
            await self._queue.join()

    # ---- hot path (must stay cheap and must never raise) -----------------------------
    def offer_response(self, request, answer: str, *, model: str, complexity: str, team: str, chosen: bool = False) -> None:
        """`chosen=True`: wants_response() already said yes for this request (a stream decides before its text exists)."""
        self._offer("response", self.cfg.sample_rate, request, answer, team, chosen, model=model, complexity=complexity)

    def offer_cache_hit(self, request, answer: str, *, similarity: float | None, team: str) -> None:
        self._offer("cache_hit", self.cfg.cache_audit_rate, request, answer, team, False, similarity=similarity)

    def wants_response(self, request, team: str) -> bool:
        """Decide NOW, cheaply, whether this request's answer will be judged. A streamed answer needs to know before it exists:
        only then does it keep a copy of the text (up to HOLD_CHARS) while streaming; every other stream keeps nothing."""
        return self._choose("response", self.cfg.sample_rate, request, team)

    def _count(self, kind: str, outcome: str) -> None:
        self.counts[(kind, outcome)] += 1
        metrics.QUALITY_JUDGEMENTS.labels(kind, outcome).inc()

    def _choose(self, kind: str, rate: float, request, team: str) -> bool:
        """The sampling decision: enabled, started, an allowed team, drawn by the rate, and a question the judge can judge fairly."""
        if not self.cfg.enabled or rate <= 0 or self._queue is None:
            return False
        if self.cfg.teams and team not in self.cfg.teams:
            return False
        if self.rng.random() >= rate:
            return False
        if single_turn_question(request) is None:
            self._count(kind, "skipped")
            return False
        return True

    def _offer(self, kind: str, rate: float, request, answer: str, team: str, chosen: bool, **extra) -> None:
        if self._queue is None or not (chosen or self._choose(kind, rate, request, team)):
            return
        question = single_turn_question(request)
        if question is None or not answer or looks_sensitive(question) or looks_sensitive(answer):
            return self._count(kind, "skipped")
        job = Job(kind, question[:HOLD_CHARS], answer[:HOLD_CHARS], **extra)    # the judge shows max_chars of it and says it cut the rest
        try:
            self._queue.put_nowait(job)
        except asyncio.QueueFull:
            return self._count(kind, "dropped")
        metrics.QUALITY_QUEUE_DEPTH.set(self._queue.qsize())

    # ---- worker -----------------------------------------------------------------------
    async def _run(self) -> None:
        assert self._queue is not None
        queue = self._queue
        while True:
            job = await queue.get()
            try:
                wait = self._last_call + self.cfg.min_interval_s - self.clock()
                if wait > 0:
                    await self.sleep(wait)           # leave room in the provider's rate limit for user traffic
                self._last_call = self.clock()
                await self.process(job)
            except asyncio.CancelledError:
                raise
            except Exception as exc:                 # one bad job must not stop the worker; the message may hold text, so log the type only
                self._count(job.kind, "failed")
                log.warning("quality_job_failed", extra={"fields": {"kind": job.kind, "error": type(exc).__name__}})
            finally:
                queue.task_done()
                metrics.QUALITY_QUEUE_DEPTH.set(queue.qsize())

    async def process(self, job: Job) -> None:
        res = await self.judge.score(job.question, job.answer)
        if res.tokens:
            metrics.JUDGE_TOKENS.inc(res.tokens)
        if res.cost_usd:
            metrics.JUDGE_COST_USD.labels(str(self.judge.info.simulated).lower()).inc(res.cost_usd)
        budget = self.judge.budget
        if budget is not None and budget.ratio() is not None:
            metrics.QUALITY_BUDGET_USED.set(budget.ratio())
        if res.scores is None:
            return self._count(job.kind, "budget" if res.error == "budget_exhausted" else "failed")
        self._count(job.kind, "scored")
        adequate = bool(res.adequate(self.cfg.adequate_at))
        if job.kind == "cache_hit":
            self._audit[similarity_band(job.similarity)][0 if adequate else 1] += 1
            metrics.CACHE_AUDIT.labels(similarity_band(job.similarity), "adequate" if adequate else "inadequate").inc()
            return
        metrics.QUALITY_SCORE.labels(job.model, job.complexity).observe(res.overall)
        metrics.QUALITY_ADEQUATE.labels(job.model, job.complexity, "true" if adequate else "false").inc()
        tally = self._responses.setdefault((job.model, job.complexity), [0, 0])
        tally[0] += adequate
        tally[1] += 1
        if self.cfg.feed_router and self.stats is not None and job.complexity in COMPLEXITIES:
            # 1/0, not the 1-5 score: the routing prior is "the share of answers that are good enough"
            self.stats.observe_quality(job.model, job.complexity, 1.0 if adequate else 0.0)
            metrics.record_model_stats(job.model, self.stats)
            if self.after_observe is not None:
                try:
                    await self.after_observe()                # persist the routing history; a failing save must not turn a verdict into a failure
                except Exception as exc:
                    log.warning("quality_persist_failed", extra={"fields": {"error": type(exc).__name__}})

    # ---- reporting --------------------------------------------------------------------
    @staticmethod
    def _rate(ok: int, n: int) -> dict:
        lo, hi = wilson_interval(ok, n)
        return {"judged": n, "adequate": ok, "adequate_rate": round(ok / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)]}

    def snapshot(self) -> dict:
        budget = self.judge.budget
        responses = [{"model": m, "complexity": c, **self._rate(ok, n)} for (m, c), (ok, n) in sorted(self._responses.items())]
        bands = [{"band": b, **{"audited": ok + bad}, "adequate": ok, "precision": round(ok / (ok + bad), 4) if ok + bad else None,
                  "ci95": [round(x, 4) for x in wilson_interval(ok, ok + bad)]} for b, (ok, bad) in self._audit.items() if ok + bad]
        ok_all, bad_all = sum(v[0] for v in self._audit.values()), sum(v[1] for v in self._audit.values())
        return {
            "enabled": self.cfg.enabled, "running": self._task is not None and not self._task.done(),
            "judge_model": self.cfg.judge_model, "sample_rate": self.cfg.sample_rate, "cache_audit_rate": self.cfg.cache_audit_rate,
            "teams": self.cfg.teams or "all", "feed_router": self.cfg.feed_router, "adequate_at": self.cfg.adequate_at,
            "budget": {"max_tokens_per_day": self.cfg.max_judge_tokens_per_day,
                       "used": budget.used() if budget else 0, "ratio": budget.ratio() if budget else None},
            "queue": {"depth": self._queue.qsize() if self._queue is not None else 0, "max": self.cfg.max_queue},
            "judgements": {kind: {o: n for (k, o), n in sorted(self.counts.items()) if k == kind} for kind in ("response", "cache_hit")},
            "responses": responses,
            "cache_audit": {"audited": ok_all + bad_all, "adequate": ok_all,
                            "precision": round(ok_all / (ok_all + bad_all), 4) if ok_all + bad_all else None,
                            "ci95": [round(x, 4) for x in wilson_interval(ok_all, ok_all + bad_all)], "by_band": bands},
            "note": ("Counts are since this process started (Prometheus keeps the history). 'precision' = share of audited semantic "
                     "hits whose cached answer the judge rated correct and relevant for the NEW question; it measures the judge's "
                     "opinion, whose reliability is checked with python -m eval.human_review."),
        }


def build_quality(cfg: QualityConfig, pricing: Pricing, providers: dict, stats: StatsRegistry | None, workers: int = 1) -> QualityService | None:
    """The sampler for this configuration, or None when it is switched off. A bad configuration stops startup.
    Each worker has its own judge budget, so the daily cap is divided between the `workers` (otherwise each could spend all of it)."""
    if not cfg.enabled:
        return None
    if not cfg.judge_model:
        raise ValueError("quality.enabled needs quality.judge_model (a model from config/pricing.yaml)")
    info = pricing.models.get(cfg.judge_model)
    if info is None:
        raise ValueError(f"quality.judge_model {cfg.judge_model!r} is not in the pricing file")
    provider = providers.get(info.provider)
    if provider is None:
        raise ValueError(f"quality.judge_model {cfg.judge_model!r} needs provider {info.provider!r}, which has no API key configured")
    if cfg.sample_rate == 0 and cfg.cache_audit_rate == 0:
        log.warning("quality_enabled_but_idle", extra={"fields": {"hint": "sample_rate and cache_audit_rate are both 0"}})
    judge = Judge(provider, cfg.judge_model, pricing, cache=VerdictCache(max_entries=2000),
                  budget=JudgeBudget(share(cfg.max_judge_tokens_per_day, workers)), max_attempts=2, max_wait_s=15.0, give_up_over_s=20.0,
                  max_chars=cfg.max_chars)
    log.info("quality_enabled", extra={"fields": {"judge_model": cfg.judge_model, "judge_provider": info.provider,
                                                  "sample_rate": cfg.sample_rate, "cache_audit_rate": cfg.cache_audit_rate,
                                                  "teams": cfg.teams or "all", "feed_router": cfg.feed_router}})
    return QualityService(cfg, judge, stats)
