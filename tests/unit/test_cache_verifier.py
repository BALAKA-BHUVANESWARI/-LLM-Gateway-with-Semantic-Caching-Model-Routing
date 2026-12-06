"""The cache-hit verifier's model wrapper (timeouts, concurrency, what it refuses), its settings and how the app builds it.
No model, no Redis: the cross-encoder is replaced by a fake that records what it was asked."""
import asyncio
import threading
import time

import numpy as np
import pytest

from app.cache.verifier import MAX_CHARS, CrossEncoderVerifier, VerifierError, VerifierTimeout
from app.config import load_settings
from app.main import create_app


class FakeCrossEncoder:
    """What sentence-transformers' CrossEncoder.predict looks like to the verifier. Counts how many predictions ran at once."""

    def __init__(self, value=0.8, delay=0.0, fail=None, outputs=1) -> None:
        self.value, self.delay, self.fail, self.outputs = value, delay, fail, outputs
        self.calls: list[tuple[str, str]] = []
        self.activations: list = []
        self.running = self.peak = 0
        self._lock = threading.Lock()

    def predict(self, pairs, batch_size=32, show_progress_bar=None, activation_fn=None):
        with self._lock:
            self.running += 1
            self.peak = max(self.peak, self.running)
            self.calls.append(pairs[0])
            self.activations.append(activation_fn)
        try:
            if self.delay:
                time.sleep(self.delay)
            if self.fail is not None:
                raise self.fail
            return np.full(self.outputs, self.value, dtype=np.float32)
        finally:
            with self._lock:
                self.running -= 1


def loaded(model, **kw) -> CrossEncoderVerifier:
    v = CrossEncoderVerifier("some/model", **kw)
    v._model, v._sigmoid = model, object()
    v._pool = v._new_pool()                              # the same builder load() uses, so the pool size under test is the real one
    return v


# ------------------------------------------------------------------------------------------------ the model wrapper
async def test_it_returns_the_models_score_for_the_new_question_and_the_cached_one_in_that_order():
    model = FakeCrossEncoder(0.8)
    v = loaded(model)
    assert await v.score("new question", "cached question") == pytest.approx(0.8)
    assert model.calls == [("new question", "cached question")]
    assert model.activations == [v._sigmoid]            # a probability is asked for explicitly, whatever the model's own config says


async def test_both_texts_are_cut_to_max_chars_before_the_model_sees_them():
    model = FakeCrossEncoder()
    await loaded(model).score("q" * 5000, "c" * (MAX_CHARS + 1))
    assert [len(t) for t in model.calls[0]] == [MAX_CHARS, MAX_CHARS]


async def test_a_verifier_that_is_not_loaded_says_so_instead_of_guessing():
    with pytest.raises(VerifierError):
        await CrossEncoderVerifier("some/model").score("a", "b")


async def test_a_slow_model_times_out_and_a_job_still_waiting_in_the_queue_is_cancelled_before_it_runs():
    model = FakeCrossEncoder(delay=0.3)
    v = loaded(model, timeout_s=0.05, concurrency=1)
    first = asyncio.create_task(v.score("q1", "c1"))
    await asyncio.sleep(0.01)                           # the first job is running on the only worker
    with pytest.raises(VerifierTimeout):
        await v.score("q2", "c2")                       # queued behind it, gives up after 50 ms
    with pytest.raises(VerifierTimeout):
        await first
    await asyncio.sleep(0.4)                            # the running job finishes; the cancelled one must never start
    assert model.calls == [("q1", "c1")]


async def test_at_most_concurrency_predictions_run_at_once():
    model = FakeCrossEncoder(delay=0.05)
    v = loaded(model, timeout_s=5, concurrency=2)
    await asyncio.gather(*(v.score(f"q{i}", f"c{i}") for i in range(6)))
    assert len(model.calls) == 6 and model.peak == 2


async def test_a_model_error_becomes_a_verifier_error_that_names_only_the_exception_type():
    v = loaded(FakeCrossEncoder(fail=RuntimeError("private text that came from the model")))
    with pytest.raises(VerifierError) as info:
        await v.score("a", "b")
    assert str(info.value) == "RuntimeError"


async def test_a_model_with_several_outputs_is_refused():
    with pytest.raises(VerifierError):
        await loaded(FakeCrossEncoder(outputs=3)).score("a", "b")


def test_load_asks_for_the_pinned_revision_and_an_empty_one_means_the_newest(monkeypatch):
    pytest.importorskip("torch")
    sentence_transformers = pytest.importorskip("sentence_transformers")
    seen = []

    class Stub:
        def __init__(self, name, revision=None):
            seen.append((name, revision))

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", Stub)
    pinned, newest = CrossEncoderVerifier("org/model", revision="abc123"), CrossEncoderVerifier("org/model", revision="")
    pinned.load()
    newest.load()
    assert seen == [("org/model", "abc123"), ("org/model", None)] and pinned.loaded and newest.loaded
    pinned.close()
    newest.close()


# ------------------------------------------------------------------------------------------------ settings and wiring
def test_the_verifier_is_off_by_default_and_every_setting_can_be_set_from_the_environment():
    c = load_settings({}).cache
    assert (c.verifier_enabled, c.verifier_threshold, c.verifier_model) == (False, 0.5, "cross-encoder/quora-distilroberta-base")
    assert len(c.verifier_revision) == 40                                      # a pinned commit, not "latest"
    c = load_settings({"CACHE_VERIFIER_ENABLED": "true", "CACHE_VERIFIER_MODEL": "org/other", "CACHE_VERIFIER_REVISION": "",
                       "CACHE_VERIFIER_THRESHOLD": "0.8", "CACHE_VERIFIER_TIMEOUT_MS": "250", "CACHE_VERIFIER_CONCURRENCY": "1"}).cache
    assert (c.verifier_enabled, c.verifier_model, c.verifier_revision, c.verifier_threshold, c.verifier_timeout_ms, c.verifier_concurrency) \
        == (True, "org/other", "", 0.8, 250, 1)


@pytest.mark.parametrize("env", [{"CACHE_VERIFIER_THRESHOLD": "-0.1"}, {"CACHE_VERIFIER_THRESHOLD": "1.01"}, {"CACHE_VERIFIER_THRESHOLD": "nan"},
                                 {"CACHE_VERIFIER_TIMEOUT_MS": "0"}, {"CACHE_VERIFIER_CONCURRENCY": "0"}])
def test_a_nonsense_verifier_setting_stops_startup_instead_of_quietly_accepting_every_candidate(env):
    with pytest.raises(ValueError):
        load_settings(env)


def _app(**env):
    env = {"PRICING_FILE": "config/pricing.yaml", "LIMITS_ENABLED": "false", **env}
    return create_app(settings=load_settings(env), env=env)


def test_the_app_builds_a_verifier_only_when_it_is_switched_on_and_the_semantic_cache_is_on():
    assert _app().state.gateway.cache.verifier is None
    v = _app(CACHE_VERIFIER_ENABLED="true", CACHE_VERIFIER_TIMEOUT_MS="250", CACHE_VERIFIER_CONCURRENCY="3").state.gateway.cache.verifier
    assert isinstance(v, CrossEncoderVerifier) and not v.loaded                 # loaded later, in the startup hook
    assert (v.timeout_s, v.concurrency, v.model_name) == (0.25, 3, "cross-encoder/quora-distilroberta-base")
    assert _app(CACHE_VERIFIER_ENABLED="true", SEMANTIC_CACHE_ENABLED="false").state.gateway.cache.verifier is None   # nothing to verify


def test_compose_passes_the_verifier_settings_through_with_the_code_defaults_and_env_example_only_comments_them():
    from pathlib import Path

    import yaml

    from app.config import CacheSettings

    env = yaml.safe_load(Path("docker-compose.yml").read_text())["services"]["app"]["environment"]
    d = CacheSettings()
    assert env["CACHE_VERIFIER_ENABLED"].endswith(":-false}") and d.verifier_enabled is False          # off unless the operator turns it on
    assert env["CACHE_VERIFIER_THRESHOLD"].endswith(f":-{d.verifier_threshold}}}")
    assert env["CACHE_VERIFIER_TIMEOUT_MS"].endswith(f":-{d.verifier_timeout_ms}}}")
    assert not [line for line in Path(".env.example").read_text().splitlines() if line.startswith("CACHE_VERIFIER_")]
