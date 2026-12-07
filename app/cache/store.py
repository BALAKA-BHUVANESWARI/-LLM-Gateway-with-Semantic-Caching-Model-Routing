"""Redis-backed exact + semantic cache. Fails open: a Redis problem is logged, counted and
treated as a cache miss, never as a failed client request."""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field

import redis.asyncio as aioredis
from redis.commands.search.field import TagField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

from .. import metrics
from ..config import CacheSettings
from ..schemas.chat import ChatCompletionRequest
from .embeddings import EMBEDDING_DIM
from .policy import Eligibility, exact_hash, guard_signature, last_user_message, semantic_scope
from .verifier import MAX_CHARS, VerifierError, VerifierTimeout

log = logging.getLogger("gateway.cache")
BACKOFF_S = 10  # after a Redis error, skip the cache for a while instead of erroring per request


@dataclass
class CachedEntry:
    content: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    model: str
    provider: str
    cost_usd: float  # what the original call cost: the saving when this entry is reused
    cost_simulated: bool
    created_at: float
    expires_at: float
    source_id: str = ""  # fingerprint of the request that produced this entry


@dataclass
class Lookup:
    """Result of a lookup; also carries what `store()` needs so nothing is recomputed."""
    team: str
    exact_key: str
    scope: str
    eligibility: Eligibility
    kind: str | None = None           # "exact" | "semantic" | None (miss)
    entry: CachedEntry | None = None
    similarity: float | None = None   # nearest-neighbour similarity, even if rejected
    vector: bytes | None = None
    guard: str = ""
    question: str = ""                # the new question as it is stored with a semantic entry (only kept while the verifier is on)
    verifier_score: float | None = None   # the verifier's probability for the candidate it checked
    layer_latency_s: dict = field(default_factory=dict)


def _s(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


class CacheService:
    def __init__(self, redis: aioredis.Redis, embedder, cfg: CacheSettings, verifier=None) -> None:
        self.redis = redis
        self.embedder = embedder
        self.cfg = cfg
        self.verifier = verifier        # None = semantic hits are served on similarity and the lexical guards alone
        self.index_name = f"{cfg.prefix}:idx"
        self._index_ready = False
        self._down_until = 0.0

    # ---- setup / health -----------------------------------------------------------
    async def ensure_index(self) -> None:
        ft = self.redis.ft(self.index_name)
        try:
            await ft.info()
        except Exception as exc:  # index missing (or Redis down -> the create below also fails)
            if "unknown" not in str(exc).lower() and "no such index" not in str(exc).lower():
                raise
            await ft.create_index(
                [
                    TagField("scope"),
                    VectorField("embedding", "FLAT", {
                        "TYPE": "FLOAT32", "DIM": EMBEDDING_DIM, "DISTANCE_METRIC": "COSINE"}),
                ],
                definition=IndexDefinition(prefix=[f"{self.cfg.prefix}:sem:"], index_type=IndexType.HASH),
            )
            log.info("created vector index", extra={"fields": {"index": self.index_name}})
        self._index_ready = True

    async def health(self) -> dict:
        try:
            await self.redis.ping()
            await self.ensure_index()
            out = {"redis": True, "index": True, "embedder_loaded": getattr(self.embedder, "loaded", True)}
            if self.verifier is not None:
                out["verifier"] = {"enabled": True, "loaded": getattr(self.verifier, "loaded", True), "model": self.cfg.verifier_model,
                                   "threshold": self.cfg.verifier_threshold}
            return out
        except Exception as exc:
            return {"redis": False, "error": type(exc).__name__}

    def _available(self) -> bool:
        return time.monotonic() >= self._down_until

    def _fail(self, op: str, exc: Exception) -> None:
        metrics.CACHE_ERRORS.labels(op).inc()
        self._down_until = time.monotonic() + BACKOFF_S
        log.warning("cache_error", extra={"fields": {"op": op, "error": type(exc).__name__}})

    # ---- lookup -------------------------------------------------------------------
    async def lookup(
        self, request: ChatCompletionRequest, team: str, model: str, elig: Eligibility
    ) -> Lookup:
        cfg = self.cfg
        lk = Lookup(
            team=team,
            exact_key=f"{cfg.prefix}:exact:{team}:{exact_hash(request, team, model, cfg.version)}",
            scope=semantic_scope(request, team, model, cfg.version),
            eligibility=elig,
        )
        if not self._available():
            return lk
        try:
            t0 = time.perf_counter()
            raw = await self.redis.get(lk.exact_key)
            lk.layer_latency_s["exact"] = time.perf_counter() - t0
            if raw is not None:
                lk.kind, lk.entry = "exact", CachedEntry(**json.loads(raw))
                return lk
            if elig.semantic:
                await self._semantic_lookup(lk, request)
        except Exception as exc:
            self._fail("lookup", exc)
            lk.kind = lk.entry = None
        return lk

    async def _semantic_lookup(self, lk: Lookup, request: ChatCompletionRequest) -> None:
        question = last_user_message(request)
        lk.guard = guard_signature(question)
        lk.question = question[:MAX_CHARS]
        t0 = time.perf_counter()
        vec = await self.embedder.embed(question)
        lk.vector = vec.tobytes()
        if not self._index_ready:
            await self.ensure_index()
        q = (
            Query(f"(@scope:{{{lk.scope}}})=>[KNN 1 @embedding $vec AS dist]")
            .sort_by("dist").return_fields("dist", "response", "guard", *(("question",) if self.verifier is not None else ())).dialect(2)
        )
        res = await self.redis.ft(self.index_name).search(q, query_params={"vec": lk.vector})
        lk.layer_latency_s["semantic"] = time.perf_counter() - t0  # includes embedding time
        if not res.docs:
            return
        doc = res.docs[0]
        lk.similarity = 1.0 - float(_s(doc.dist))  # cosine distance -> similarity
        metrics.SEMANTIC_SIMILARITY.observe(max(0.0, min(1.0, lk.similarity)))
        if lk.similarity < self.cfg.semantic_threshold:
            metrics.SEMANTIC_REJECTED.labels("below_threshold").inc()
            return
        if _s(doc.guard) != lk.guard:
            metrics.SEMANTIC_REJECTED.labels("guard_mismatch").inc()
            return
        entry = CachedEntry(**json.loads(_s(doc.response)))
        if entry.expires_at < time.time():  # belt and braces: index may lag key expiry
            metrics.SEMANTIC_REJECTED.labels("expired").inc()
            return
        if self.verifier is not None and not await self._verified(lk, lk.question, _s(getattr(doc, "question", ""))):
            return
        lk.kind, lk.entry = "semantic", entry

    async def _verified(self, lk: Lookup, question: str, cached_question: str) -> bool:
        """Ask the verifier whether the cached question is the same as the new one. Only a clear yes returns True: an entry without its
        question text, an error, a timeout and a score that is not a probability are all a no, so a broken verifier costs hits, never
        correctness."""
        t0 = time.perf_counter()
        score: float | None = None
        if not cached_question:
            result = "unverifiable"           # stored before the verifier was switched on: there is nothing to compare with
        else:
            try:
                value = await self.verifier.score(question, cached_question)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:   # NaN fails the range test too
                    raise VerifierError("the score is not a probability")
                score = float(value)
                result = "accepted" if score >= self.cfg.verifier_threshold else "rejected"
            except VerifierTimeout:
                result = "timeout"
            except Exception as exc:          # the model, its thread pool or the score check: never a reason to serve
                result = "error"
                log.warning("cache_verifier_error", extra={"fields": {"error": type(exc).__name__}})
        elapsed = time.perf_counter() - t0
        lk.layer_latency_s["verifier"] = elapsed
        lk.verifier_score = score
        metrics.VERIFIER_CHECKS.labels(result).inc()
        metrics.VERIFIER_SECONDS.observe(elapsed)
        if score is not None:
            metrics.VERIFIER_SCORE.observe(score)
        if result != "accepted":
            metrics.SEMANTIC_REJECTED.labels("verifier_rejected" if result == "rejected" else "verifier_unavailable").inc()
            log.info("cache_verifier_declined", extra={"fields": {
                "result": result, "similarity": round(lk.similarity or 0.0, 4), "score": None if score is None else round(score, 4)}})
        return result == "accepted"

    # ---- store --------------------------------------------------------------------
    async def store(self, lk: Lookup, entry_data: dict) -> None:
        """Store a fresh provider response (call only for eligible, complete responses)."""
        if not self._available():
            return
        now = time.time()
        entry = CachedEntry(**entry_data, created_at=now, expires_at=now + self.cfg.ttl_s)
        payload = json.dumps(asdict(entry))
        try:
            await self.redis.set(lk.exact_key, payload, ex=self.cfg.ttl_s)
            if lk.eligibility.semantic and lk.vector is not None:
                key = f"{self.cfg.prefix}:sem:{lk.team}:{uuid.uuid4().hex}"
                fields = {"scope": lk.scope, "embedding": lk.vector, "response": payload, "guard": lk.guard}
                if self.verifier is not None and lk.question:
                    fields["question"] = lk.question      # without the verifier no question text is ever written to Redis
                async with self.redis.pipeline(transaction=False) as pipe:
                    pipe.hset(key, mapping=fields)
                    pipe.expire(key, self.cfg.ttl_s)
                    await pipe.execute()
        except Exception as exc:
            self._fail("store", exc)

    # ---- invalidation -------------------------------------------------------------
    async def invalidate(self, team: str | None = None) -> int:
        """Delete one team's entries, or every gateway cache entry when team is None."""
        pattern = f"{self.cfg.prefix}:*:{team}:*" if team else f"{self.cfg.prefix}:*"
        deleted = 0
        batch: list = []
        async for key in self.redis.scan_iter(match=pattern, count=500):
            if _s(key) == self.index_name:
                continue
            batch.append(key)
            if len(batch) >= 500:
                deleted += await self.redis.delete(*batch)
                batch = []
        if batch:
            deleted += await self.redis.delete(*batch)
        return deleted

    async def aclose(self) -> None:
        if self.verifier is not None and hasattr(self.verifier, "close"):
            self.verifier.close()
        if hasattr(self.embedder, "close"):
            await asyncio.to_thread(self.embedder.close)       # lets the encoder thread finish its batch and stop
        await self.redis.aclose()
