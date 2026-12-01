"""Local embeddings with sentence-transformers (all-MiniLM-L6-v2, 384 dims, no API cost)."""
from __future__ import annotations

import asyncio

import numpy as np

EMBEDDING_DIM = 384


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None

    def load(self) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, kept lazy

        self._model = SentenceTransformer(self.model_name)

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _encode(self, text: str) -> np.ndarray:
        # normalized vectors: cosine similarity == dot product
        return self._model.encode(text, normalize_embeddings=True).astype(np.float32)

    async def embed(self, text: str) -> np.ndarray:
        return await asyncio.to_thread(self._encode, text)  # keep the event loop free
