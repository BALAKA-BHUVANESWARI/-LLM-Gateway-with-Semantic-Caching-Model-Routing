"""Deterministic fake embedder for logic tests: bag-of-words hashed into 384 dims.
Questions sharing most words get high cosine similarity; unrelated ones get ~0."""
import hashlib
import re

import numpy as np

from app.cache.embeddings import EMBEDDING_DIM


class FakeEmbedder:
    loaded = True

    async def embed(self, text: str) -> np.ndarray:
        v = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % EMBEDDING_DIM] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v
