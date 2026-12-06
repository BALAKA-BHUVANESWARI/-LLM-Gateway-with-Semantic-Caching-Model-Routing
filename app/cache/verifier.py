"""Second check for semantic cache hits (off unless CACHE_VERIFIER_ENABLED=true).

The embedding model finds the nearest cached question, but it cannot tell "Is Python faster than Java?" from "Is Java faster than
Python?". A cross-encoder reads both questions together and returns the probability that they ask the same thing. With the verifier on,
a semantic hit is served only when that probability reaches CACHE_VERIFIER_THRESHOLD.

The rule that matters: a hit is served only on a positive answer. A model that is not loaded, an answer that takes too long, a model
that raises, a score that is not a probability and a cached entry without its question text all mean "miss" (see CacheService).
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

# Question text kept in each cache entry and shown to the model. The embedding model reads about this much too (256 word pieces), and
# the cross-encoder reads both texts inside one 512-piece window, so a longer text would only be cut by the tokenizer anyway.
MAX_CHARS = 1000


class VerifierError(Exception):
    """The verifier could not answer; the caller treats the candidate as a miss."""


class VerifierTimeout(VerifierError):
    """No answer within the time limit."""


class Verifier(Protocol):
    loaded: bool

    async def score(self, question: str, cached_question: str) -> float:
        """Probability in [0, 1] that both texts ask the same thing. Raises VerifierError when it cannot say."""


class CrossEncoderVerifier:
    """A sentence-transformers CrossEncoder trained on duplicate-question pairs. The model runs in its own small thread pool, so the event
    loop stays free and at most `concurrency` predictions run at once; a request that waits longer than `timeout_s` (queue time counts)
    gives up and its queued job is cancelled."""

    def __init__(self, model_name: str, revision: str | None = None, timeout_s: float = 0.4, concurrency: int = 2) -> None:
        self.model_name = model_name
        self.revision = revision or None
        self.timeout_s = timeout_s
        self.concurrency = max(1, concurrency)
        self._model = None
        self._sigmoid = None
        self._pool: ThreadPoolExecutor | None = None

    def load(self) -> None:
        from sentence_transformers import CrossEncoder   # heavy import, kept lazy like the embedder's

        from torch import nn

        self._model = CrossEncoder(self.model_name, revision=self.revision)
        self._sigmoid = nn.Sigmoid()      # one logit in, a probability out, whatever default the model's own config declares
        self._pool = self._new_pool()

    def _new_pool(self) -> ThreadPoolExecutor:
        return ThreadPoolExecutor(max_workers=self.concurrency, thread_name_prefix="cache-verifier")

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _predict(self, question: str, cached_question: str) -> float:
        out = self._model.predict([(question, cached_question)], batch_size=1, show_progress_bar=False, activation_fn=self._sigmoid)
        if out.size != 1:        # a model with several outputs (for example an NLI model) is not a duplicate detector
            raise VerifierError("the model must give one score per pair")
        return float(out.reshape(-1)[0])

    async def score(self, question: str, cached_question: str) -> float:
        if self._model is None or self._pool is None:
            raise VerifierError("the verifier model is not loaded")
        job = asyncio.get_running_loop().run_in_executor(self._pool, self._predict, question[:MAX_CHARS], cached_question[:MAX_CHARS])
        try:
            return await asyncio.wait_for(job, self.timeout_s)      # on timeout the job is cancelled if it has not started yet
        except asyncio.TimeoutError as exc:
            raise VerifierTimeout(f"no answer within {self.timeout_s * 1000:.0f} ms") from exc
        except Exception as exc:
            raise VerifierError(type(exc).__name__) from exc

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
