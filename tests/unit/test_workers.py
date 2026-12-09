"""Several workers: how their number is read, how the limits that each worker can only count for itself are shared out, and what the gateway
says at startup when a setup would lose something (README "Several workers")."""
import logging
from types import SimpleNamespace

import pytest

from app.config import load_pricing, load_settings
from app.main import _log_workers
from app.quality.config import QualityConfig
from app.quality.service import build_quality
from app.security.config import AuditConfig
from app.security.runtime import build_security
from app.workers import share, worker_count


# ---- the number ----------------------------------------------------------------------------------------------------------------------
def test_there_is_one_worker_unless_web_concurrency_says_otherwise():
    assert worker_count({}) == 1 and worker_count({"WEB_CONCURRENCY": ""}) == 1 and worker_count({"WEB_CONCURRENCY": " 3 "}) == 3
    assert load_settings({}).workers == 1 and load_settings({"WEB_CONCURRENCY": "4"}).workers == 4


@pytest.mark.parametrize("bad", ["0", "-2", "two", "1.5", "2 workers"])
def test_a_worker_count_that_is_not_a_whole_number_of_at_least_one_stops_startup(bad):
    with pytest.raises(ValueError, match="WEB_CONCURRENCY"):
        load_settings({"WEB_CONCURRENCY": bad})


# ---- sharing a cap ---------------------------------------------------------------------------------------------------------------------
def test_the_parts_of_a_shared_cap_never_add_up_to_more_than_the_cap():
    for limit in range(1, 80):
        for workers in range(1, 9):
            part = share(limit, workers)
            assert part >= 1                                            # a worker is never left with a limit of nothing ...
            assert part * workers <= limit or part == 1                 # ... and the parts stay inside the cap, unless it is smaller than the workers
        assert share(limit, 1) == limit                                 # one worker: nothing changes
    assert share(None, 4) is None and share(0, 4) == 0                  # no limit stays no limit, a limit of zero stays zero
    assert share(10, 2) == 5 and share(10, 3) == 3 and share(50_000, 2) == 25_000


def lockout_limit(workers):
    env = {"WEB_CONCURRENCY": str(workers)} if workers else {}
    return build_security(load_settings(env), env).auth.throttle.max_failures


def test_the_lockout_limit_is_divided_between_the_workers():
    assert lockout_limit(None) == 10 and lockout_limit(1) == 10          # the shipped default: 10 wrong keys from one address
    assert lockout_limit(2) == 5 and lockout_limit(3) == 3               # each worker counts only what it sees, so the container still allows about 10


def judge_tokens(workers, cap=50_000):
    cfg = QualityConfig(enabled=True, judge_model="mock-strong", sample_rate=0.1, max_judge_tokens_per_day=cap)
    service = build_quality(cfg, load_pricing("config/pricing.yaml"), {"mock": object()}, None, workers=workers)
    return service.judge.budget.max_tokens


def test_the_judge_budget_is_divided_between_the_workers():
    assert judge_tokens(1) == 50_000 and judge_tokens(2) == 25_000 and judge_tokens(4) == 12_500
    assert judge_tokens(3, cap=None) is None                              # "unlimited" was asked for explicitly: stays unlimited


# ---- what the gateway says at startup ------------------------------------------------------------------------------------------------
@pytest.fixture
def gateway_log():
    logger = logging.getLogger("gateway")
    records, handler, level = [], logging.Handler(), logger.level
    handler.emit = records.append
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield records
    logger.removeHandler(handler)
    logger.setLevel(level)


def say(settings_env, audit, records):
    records.clear()
    _log_workers(load_settings(settings_env), SimpleNamespace(cfg=SimpleNamespace(audit=audit)))
    return [r.getMessage() for r in records]


def test_one_worker_says_nothing(gateway_log, monkeypatch):
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    assert say({}, AuditConfig(), gateway_log) == []


def test_several_workers_started_without_the_launcher_are_told_their_metrics_are_split(gateway_log, monkeypatch, tmp_path):
    env, audit = {"WEB_CONCURRENCY": "2"}, AuditConfig(redis_stream=True)
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    assert say(env, audit, gateway_log) == ["workers", "metrics_per_worker"]
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))         # what python -m app.serve does
    assert say(env, audit, gateway_log) == ["workers"]


def test_the_audit_query_is_flagged_when_events_are_only_in_one_workers_memory(gateway_log, monkeypatch, tmp_path):
    env = {"WEB_CONCURRENCY": "2"}
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    assert say(env, AuditConfig(redis_stream=False), gateway_log) == ["workers", "audit_query_per_worker"]
    assert say(env, AuditConfig(redis_stream=True), gateway_log) == ["workers"]       # the Redis streams are shared: every worker sees every event
    assert say(env, AuditConfig(enabled=False), gateway_log) == ["workers"]           # no audit log, nothing to query


def test_the_app_tells_the_pieces_that_divide_a_limit_how_many_workers_there_are(make_client, capsys, monkeypatch):
    """Not only the pieces: create_app has to pass the number on (a worker that kept the whole judge cap would spend it once per worker),
    and has to say so at startup (create_app sets up its own logging, so what it logs is read from stderr)."""
    import json

    def startup_events():
        return [json.loads(line).get("event") for line in capsys.readouterr().err.splitlines() if line.startswith("{")]

    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    quality = {"QUALITY_ENABLED": "true", "QUALITY_JUDGE_MODEL": "mock-strong", "QUALITY_SAMPLE_RATE": "0.1",
               "QUALITY_MAX_JUDGE_TOKENS_PER_DAY": "50000"}
    capsys.readouterr()
    client = make_client(WEB_CONCURRENCY="2", **quality)
    events = startup_events()
    assert client.app.state.gateway.quality.judge.budget.max_tokens == 25_000
    assert "workers" in events and "metrics_per_worker" in events
    single = make_client(**quality)
    assert single.app.state.gateway.quality.judge.budget.max_tokens == 50_000
    assert "workers" not in startup_events()


# ---- how it is deployed ------------------------------------------------------------------------------------------------------------------
def test_the_image_starts_the_gateway_through_the_launcher_and_leaves_the_number_to_the_environment():
    """Plain `uvicorn --workers N` would leave Nagle's algorithm on, give N unrelated /metrics and let a crashing worker restart forever."""
    import json
    import re
    from pathlib import Path

    text = Path("Dockerfile").read_text(encoding="utf-8")
    (cmd,) = re.findall(r"^CMD (\[.*\])\s*$", text, flags=re.MULTILINE)
    assert json.loads(cmd) == ["python", "-m", "app.serve", "--host", "0.0.0.0", "--port", "8000"]       # no "--workers": WEB_CONCURRENCY decides


def test_compose_passes_one_worker_by_default_and_env_example_only_comments_the_setting():
    from pathlib import Path

    import yaml

    env = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))["services"]["app"]["environment"]
    assert env["WEB_CONCURRENCY"] == "${WEB_CONCURRENCY:-%d}" % load_settings({}).workers and load_settings({}).workers == 1
    lines = Path(".env.example").read_text(encoding="utf-8").splitlines()
    assert not [line for line in lines if line.startswith("WEB_CONCURRENCY")]          # several workers are something to ask for ...
    assert [line for line in lines if line.startswith("# WEB_CONCURRENCY=1")]          # ... and the example says how
