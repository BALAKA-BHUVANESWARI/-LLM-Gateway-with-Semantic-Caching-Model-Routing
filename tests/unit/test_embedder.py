"""The embedder's single encoder thread with batching, its settings and how the app builds it.
No real model: sentence-transformers is replaced by a fake that records which thread ran, what it was asked and how many questions came together."""
import asyncio
import sys
import threading
import types

import numpy as np
import pytest

from app.cache.embeddings import SentenceTransformerEmbedder
from app.cache.store import CacheService
from app.config import CacheSettings, load_settings
from app.main import create_app


def vec(text: str) -> np.ndarray:
    """A vector that identifies its text, so a caller that gets someone else's vector is noticed."""
    return np.array([len(text), sum(map(ord, text)) % 1009, 1.0], dtype=np.float32)


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.threads: list[str] = []
        self.kwargs: list[dict] = []
        self.gate: threading.Event | None = None      # the FIRST encode call waits for this to be set, so a queue can build behind it
        self.started = threading.Event()

    def encode(self, texts, batch_size=32, normalize_embeddings=False, show_progress_bar=None):
        self.calls.append(list(texts))
        self.threads.append(threading.current_thread().name)
        self.kwargs.append({"batch_size": batch_size, "normalize": normalize_embeddings, "bar": show_progress_bar})
        self.started.set()
        gate, self.gate = self.gate, None
        if gate is not None:
            assert gate.wait(5), "the test never released the encoder thread"
        if "boom" in texts:
            raise ValueError("cannot encode this")
        return np.stack([vec(t) for t in texts])


def make(max_batch=32, threads=0):
    e = SentenceTransformerEmbedder("fake/model", threads=threads, max_batch=max_batch)
    e._model = FakeModel()
    return e, e._model


async def behind_a_busy_encoder(e, model, first, rest, between=None):
    """Start `first`, hold the encoder thread inside it, queue `rest` behind it, then let it go. Returns every result (exceptions included)."""
    gate = model.gate = threading.Event()
    head = asyncio.create_task(e.embed(first))
    await asyncio.get_running_loop().run_in_executor(None, model.started.wait, 5)
    tasks = [asyncio.create_task(e.embed(t)) for t in rest]
    while e._queue.qsize() < len(rest):
        await asyncio.sleep(0.005)
    if between is not None:
        await between(tasks)
    gate.set()
    return await asyncio.gather(head, *tasks, return_exceptions=True)


# ------------------------------------------------------------------------------------------------ one thread, batches
def test_a_question_is_encoded_off_the_event_loop_on_the_encoder_thread_and_comes_back_as_a_normalized_float32_vector():
    e, model = make()
    out = asyncio.run(e.embed("hello"))
    assert out.dtype == np.float32 and np.allclose(out, vec("hello"))
    assert model.calls == [["hello"]] and model.threads == ["embedder"] and threading.current_thread().name != "embedder"
    assert model.kwargs == [{"batch_size": 1, "normalize": True, "bar": False}]          # cosine == dot product; no progress bar on a server
    e.close()


def test_questions_that_arrive_while_the_thread_is_busy_are_encoded_together_in_its_next_call():
    e, model = make()
    results = asyncio.run(behind_a_busy_encoder(e, model, "first", ["a", "bb", "ccc", "dddd", "eeeee"]))
    assert model.calls == [["first"], ["a", "bb", "ccc", "dddd", "eeeee"]]                 # one call for the five, in the order they arrived
    assert model.kwargs[1]["batch_size"] == 5
    assert all(np.allclose(r, vec(t)) for r, t in zip(results, ["first", "a", "bb", "ccc", "dddd", "eeeee"]))
    e.close()


def test_nobody_is_held_back_to_fill_a_batch():
    e, model = make()

    async def main():
        return [await e.embed(t) for t in ("one", "two", "three")]          # one at a time: each goes straight through

    asyncio.run(main())
    assert model.calls == [["one"], ["two"], ["three"]]
    e.close()


def test_every_caller_gets_its_own_vector_whatever_the_batching():
    e, model = make(max_batch=7)
    texts = [f"question number {i} " * (1 + i % 5) for i in range(60)]

    async def main():
        return await asyncio.gather(*(e.embed(t) for t in texts))

    results = asyncio.run(main())
    assert all(np.allclose(r, vec(t)) for r, t in zip(results, texts))
    assert sum(len(c) for c in model.calls) == 60 and max(len(c) for c in model.calls) <= 7 and len(model.calls) < 60       # batched, never over the limit
    assert set(model.threads) == {"embedder"}                                                                              # one thread did all of it
    e.close()


def test_a_batch_is_never_larger_than_max_batch():
    e, model = make(max_batch=4)
    asyncio.run(behind_a_busy_encoder(e, model, "head", [f"q{i}" for i in range(10)]))
    assert [len(c) for c in model.calls] == [1, 4, 4, 2]
    e.close()


# ------------------------------------------------------------------------------------------------ failures
def test_an_error_reaches_the_caller_and_the_thread_keeps_serving():
    e, model = make()

    async def main():
        with pytest.raises(ValueError, match="cannot encode"):
            await e.embed("boom")
        return await e.embed("fine")

    assert np.allclose(asyncio.run(main()), vec("fine")) and model.threads == ["embedder", "embedder"]
    e.close()


def test_one_bad_question_does_not_fail_the_questions_that_were_batched_with_it():
    e, model = make()
    results = asyncio.run(behind_a_busy_encoder(e, model, "head", ["good one", "boom", "good two"]))
    assert np.allclose(results[0], vec("head")) and np.allclose(results[1], vec("good one")) and np.allclose(results[3], vec("good two"))
    assert isinstance(results[2], ValueError)
    assert model.calls[1] == ["good one", "boom", "good two"] and model.calls[2:] == [["good one"], ["boom"], ["good two"]]     # the batch failed, then one by one
    e.close()


def test_a_caller_that_gives_up_while_waiting_costs_nothing_and_breaks_nothing():
    e, model = make()
    problems: list = []

    async def cancel_the_middle_one(tasks):
        tasks[1].cancel()
        await asyncio.sleep(0.01)

    async def main():
        asyncio.get_running_loop().set_exception_handler(lambda loop, ctx: problems.append(ctx))
        results = await behind_a_busy_encoder(e, model, "head", ["a", "b", "c"], between=cancel_the_middle_one)
        await asyncio.sleep(0.05)                                                  # let the encoder thread's last hand-over run
        return results, await e.embed("after")

    results, after = asyncio.run(main())
    assert isinstance(results[2], asyncio.CancelledError) and np.allclose(results[1], vec("a")) and np.allclose(results[3], vec("c"))
    assert np.allclose(after, vec("after")) and e._worker.is_alive() and problems == []        # no "invalid state" noise from setting a cancelled future
    e.close()


def test_an_answer_for_an_event_loop_that_has_closed_is_dropped_quietly():
    e, model = make()
    gone = asyncio.new_event_loop()
    future = gone.create_future()
    gone.close()
    e._ensure_worker()
    e._queue.put(("orphan", gone, future))
    assert np.allclose(asyncio.run(e.embed("still works")), vec("still works")) and e._worker.is_alive()
    assert not future.done()
    e.close()


def test_the_same_embedder_serves_two_event_loops_one_after_the_other():
    e, model = make()
    assert np.allclose(asyncio.run(e.embed("loop one")), vec("loop one"))
    assert np.allclose(asyncio.run(e.embed("loop two")), vec("loop two"))
    assert len(set(model.threads)) == 1
    e.close()


def test_close_stops_the_thread_and_it_is_safe_twice_and_a_later_embed_starts_a_new_one():
    e, model = make()
    asyncio.run(e.embed("x"))
    first = e._worker
    assert first.is_alive()
    e.close()
    e.close()
    assert not first.is_alive()
    assert np.allclose(asyncio.run(e.embed("y")), vec("y")) and e._worker is not first and e._worker.is_alive()
    e.close()
    SentenceTransformerEmbedder("fake/model").close()                         # never used: nothing to stop


def test_the_encoder_thread_is_a_daemon_so_a_forgotten_close_cannot_keep_the_process_alive():
    e, _ = make()
    asyncio.run(e.embed("x"))
    assert e._worker.daemon
    e.close()


# ------------------------------------------------------------------------------------------------ the model and the torch thread count
def _fake_libraries(monkeypatch):
    seen: dict = {"threads": [], "models": []}
    st = types.ModuleType("sentence_transformers")
    st.SentenceTransformer = lambda name: seen["models"].append(name) or FakeModel()
    torch = types.ModuleType("torch")
    torch.set_num_threads = lambda n: seen["threads"].append(n)
    monkeypatch.setitem(sys.modules, "sentence_transformers", st)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return seen


def test_loading_sets_torch_threads_for_the_process_only_when_asked_to(monkeypatch):
    seen = _fake_libraries(monkeypatch)
    e = SentenceTransformerEmbedder("org/model", threads=3)
    assert not e.loaded
    e.load()
    assert seen == {"threads": [3], "models": ["org/model"]} and e.loaded
    seen["threads"].clear()
    SentenceTransformerEmbedder("org/model", threads=0).load()                # 0 = leave torch alone
    assert seen["threads"] == []


@pytest.mark.parametrize("kwargs", [{"threads": -1}, {"max_batch": 0}, {"max_batch": -3}])
def test_nonsense_constructor_values_are_refused(kwargs):
    with pytest.raises(ValueError):
        SentenceTransformerEmbedder("org/model", **kwargs)


# ------------------------------------------------------------------------------------------------ settings and wiring
def test_the_settings_have_defaults_and_can_be_set_from_the_environment():
    c = load_settings({}).cache
    assert (c.embedding_threads, c.embedding_max_batch) == (CacheSettings().embedding_threads, 32)
    c = load_settings({"EMBEDDING_THREADS": "0", "EMBEDDING_MAX_BATCH": "8"}).cache
    assert (c.embedding_threads, c.embedding_max_batch) == (0, 8)


@pytest.mark.parametrize("env", [{"EMBEDDING_THREADS": "-1"}, {"EMBEDDING_MAX_BATCH": "0"}, {"EMBEDDING_MAX_BATCH": "-2"}, {"EMBEDDING_THREADS": "many"}])
def test_a_nonsense_setting_stops_startup(env):
    with pytest.raises(ValueError):
        load_settings(env)


def test_the_app_builds_the_embedder_with_the_settings():
    env = {"PRICING_FILE": "config/pricing.yaml", "LIMITS_ENABLED": "false", "EMBEDDING_THREADS": "2", "EMBEDDING_MAX_BATCH": "8"}
    e = create_app(settings=load_settings(env), env=env).state.gateway.cache.embedder
    assert isinstance(e, SentenceTransformerEmbedder) and (e.threads, e.max_batch, e.loaded) == (2, 8, False)


def test_closing_the_cache_stops_the_embedder_and_copes_with_embedders_that_cannot_be_closed():
    class Redis:
        closed = False

        async def aclose(self):
            self.closed = True

    class Closable:
        closed = 0

        def close(self):
            self.closed += 1

    embedder, redis = Closable(), Redis()
    asyncio.run(CacheService(redis, embedder, CacheSettings()).aclose())
    assert embedder.closed == 1 and redis.closed
    other = Redis()
    asyncio.run(CacheService(other, object(), CacheSettings()).aclose())        # a fake without close(), like the ones the other tests use
    assert other.closed


def test_compose_passes_the_embedder_settings_through_with_the_code_defaults_and_env_example_only_comments_them():
    from pathlib import Path

    import yaml

    env = yaml.safe_load(Path("docker-compose.yml").read_text())["services"]["app"]["environment"]
    d = CacheSettings()
    assert env["EMBEDDING_THREADS"].endswith(f":-{d.embedding_threads}}}") and env["EMBEDDING_MAX_BATCH"].endswith(f":-{d.embedding_max_batch}}}")
    assert not [line for line in Path(".env.example").read_text().splitlines() if line.startswith("EMBEDDING_")]
