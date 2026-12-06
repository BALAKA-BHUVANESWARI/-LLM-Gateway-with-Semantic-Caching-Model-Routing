"""Deterministic fake embedder for logic tests: bag-of-words hashed into 384 dims.
Questions sharing most words get high cosine similarity; unrelated ones get ~0."""
import asyncio
import hashlib
import re

import numpy as np

from app.cache.embeddings import EMBEDDING_DIM


class FakeVerifier:
    """Stands in for the cross-encoder. `score` is a number, or a function of (question, cached question); `fail` is raised instead of
    answering; `delay_s` is slept first. Every request it receives is kept in `calls`."""
    loaded = True

    def __init__(self, score=0.9, fail: BaseException | None = None, delay_s: float = 0.0) -> None:
        self.score_value, self.fail, self.delay_s = score, fail, delay_s
        self.calls: list[tuple[str, str]] = []

    async def score(self, question: str, cached_question: str):
        self.calls.append((question, cached_question))
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.fail is not None:
            raise self.fail
        return self.score_value(question, cached_question) if callable(self.score_value) else self.score_value


class FakeEmbedder:
    loaded = True

    async def embed(self, text: str) -> np.ndarray:
        v = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % EMBEDDING_DIM] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v
