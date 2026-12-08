"""Local embeddings with sentence-transformers (all-MiniLM-L6-v2, 384 dims, no API cost).

One encoder thread serves every caller, and questions that arrive while it is busy are encoded together in its next call (at most `max_batch`).
Why not one thread per call: with the default thread pool the encoder threads contended with each other and with the event loop that serves
every request (README "Load test": in one diagnostic 16-client run with one torch thread an encode that takes about 23 ms alone took 356 ms, and
every Redis call made from the event loop took 26 to 30 ms). One thread with batches keeps the loop free and encodes more questions per second."""
from __future__ import annotations

import asyncio
import queue
import threading

import numpy as np

EMBEDDING_DIM = 384
_STOP = object()


def _deliver(loop: asyncio.AbstractEventLoop, future: asyncio.Future, value=None, error: BaseException | None = None) -> None:
    """Hand a result (or the error) to the event loop that is waiting for it, from the encoder thread."""
    def settle() -> None:
        if future.done():                    # the caller gave up (cancelled) while it waited
            return
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(value)
    try:
        loop.call_soon_threadsafe(settle)
    except RuntimeError:                     # that loop is already closed: nobody is waiting any more
        pass


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, threads: int = 0, max_batch: int = 32) -> None:
        if threads < 0 or max_batch < 1:
            raise ValueError("threads must be 0 (torch's default) or more, and max_batch at least 1")
        self.model_name = model_name
        self.threads = threads                # torch's intra-op threads for the whole process (set when the model loads); 0 leaves torch alone
        self.max_batch = max_batch
        self._model = None
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._worker: threading.Thread | None = None
        self._start_lock = threading.Lock()

    def load(self) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, kept lazy

        if self.threads:
            import torch

            torch.set_num_threads(self.threads)
        self._model = SentenceTransformer(self.model_name)

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _encode_many(self, texts: list[str]) -> list[np.ndarray]:
        # normalized vectors: cosine similarity == dot product. A batch gives the same vectors as one call each (cosine >= 0.9999998).
        out = self._model.encode(texts, batch_size=len(texts), normalize_embeddings=True, show_progress_bar=False)
        return list(np.asarray(out, dtype=np.float32))

    def _encode(self, text: str) -> np.ndarray:
        return self._encode_many([text])[0]

    # ---- the encoder thread ----------------------------------------------------------
    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        with self._start_lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run, name="embedder", daemon=True)
                self._worker.start()

    def _run(self) -> None:
        while True:
            first = self._queue.get()
            if first is _STOP:
                return
            batch, stop = [first], False
            while len(batch) < self.max_batch:           # whoever is already waiting goes along; nobody is held back to fill a batch
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item is _STOP:
                    stop = True
                    break
                batch.append(item)
            self._finish(batch)
            if stop:
                return

    def _finish(self, batch: list) -> None:
        try:
            vectors = self._encode_many([text for text, _, _ in batch])
        except Exception as exc:
            if len(batch) == 1:
                _deliver(batch[0][1], batch[0][2], error=exc)
                return
            for item in batch:                           # one bad input must not fail the questions that happened to be batched with it
                self._finish([item])
            return
        for (_, loop, future), vector in zip(batch, vectors):
            _deliver(loop, future, value=vector)

    async def embed(self, text: str) -> np.ndarray:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        self._ensure_worker()
        self._queue.put((text, loop, future))
        return await future

    def close(self) -> None:
        """Stop the encoder thread (it finishes the batch it is working on). Safe to call twice; a later embed() starts a new thread."""
        worker = self._worker
        if worker is not None and worker.is_alive():
            self._queue.put(_STOP)
            worker.join(timeout=5)
