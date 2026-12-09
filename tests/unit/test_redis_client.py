"""The gateway's Redis clients: one helper builds them all, with a blocking pool whose limit is a setting (REDIS_MAX_CONNECTIONS).
redis-py's default pool refuses the 101st simultaneous connection, and the cache then fails open (README "Load test"). No Redis needed here."""
import pytest
import redis.asyncio as aioredis

from app.config import CacheSettings, load_settings
from app.main import create_app
from app.redis_client import COMMAND_TIMEOUT_S, CONNECT_TIMEOUT_S, connect_redis


def test_the_client_has_a_blocking_pool_with_the_given_limit_and_the_old_timeouts():
    client = connect_redis("redis://127.0.0.1:6380/3", 321)
    pool = client.connection_pool
    assert isinstance(pool, aioredis.BlockingConnectionPool)           # a caller beyond the limit waits; the plain pool raises MaxConnectionsError at once
    assert pool.max_connections == 321
    assert pool.timeout == COMMAND_TIMEOUT_S == 2                      # how long it waits: as long as a command may take
    kwargs = pool.connection_kwargs
    assert (kwargs["host"], kwargs["port"], kwargs["db"]) == ("127.0.0.1", 6380, 3)         # the url is honoured
    assert kwargs["socket_connect_timeout"] == CONNECT_TIMEOUT_S == 1 and kwargs["socket_timeout"] == COMMAND_TIMEOUT_S


def test_the_client_owns_its_pool_so_closing_the_client_closes_the_connections():
    assert connect_redis("redis://127.0.0.1:1", 5).auto_close_connection_pool is True


@pytest.mark.parametrize("bad", [0, -1])
def test_a_limit_below_one_is_refused(bad):
    with pytest.raises(ValueError, match="at least 1"):
        connect_redis("redis://127.0.0.1:1", bad)


def test_the_limit_is_far_above_the_librarys_100_by_default_and_read_from_the_environment():
    assert CacheSettings().redis_max_connections == 1000
    assert load_settings({}).cache.redis_max_connections == 1000
    assert load_settings({"REDIS_MAX_CONNECTIONS": "250"}).cache.redis_max_connections == 250


@pytest.mark.parametrize("value", ["0", "-5", "many", ""])
def test_a_bad_limit_in_the_environment_stops_the_start(value):
    with pytest.raises(ValueError):
        load_settings({"REDIS_MAX_CONNECTIONS": value})


def test_compose_passes_the_same_default_through_and_env_example_only_comments_it():
    from pathlib import Path

    import yaml

    env = yaml.safe_load(Path("docker-compose.yml").read_text())["services"]["app"]["environment"]
    assert env["REDIS_MAX_CONNECTIONS"] == "${REDIS_MAX_CONNECTIONS:-%d}" % CacheSettings().redis_max_connections
    assert not [line for line in Path(".env.example").read_text().splitlines() if line.startswith("REDIS_MAX_CONNECTIONS")]


def test_every_redis_client_of_the_app_is_built_by_the_helper_with_the_configured_limit(monkeypatch, tmp_path):
    """Cache, usage limits, routing statistics, the key store and the audit stream: five clients, none built with plain from_url."""
    calls = []

    class Stub:
        """Stands in for a client: the app only keeps it (and registers a script) while it is built; nothing is sent."""

        def register_script(self, *_):
            return lambda *a, **k: None

        async def aclose(self):
            pass

    def recorder(url, max_connections):
        calls.append((url, max_connections))
        return Stub()

    monkeypatch.setattr("app.main.connect_redis", recorder)
    monkeypatch.setattr("app.security.runtime.connect_redis", recorder)
    env = {"PRICING_FILE": "config/pricing.yaml", "REDIS_URL": "redis://example.invalid:6379", "REDIS_MAX_CONNECTIONS": "37",
           "LIMITS_ENABLED": "true", "ROUTING_STATS_PERSIST": "true", "AUDIT_REDIS_STREAM": "true", "AUDIT_LOG_PATH": str(tmp_path / "audit.jsonl"),
           "AUTH_MODE": "required", "GATEWAY_ADMIN_KEY": "q7Xk2mP9vR4tZ8wB3nC6yH1jL5dF0gSa"}
    create_app(settings=load_settings(env), env=env)
    assert calls == [("redis://example.invalid:6379", 37)] * 5
