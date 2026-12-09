"""The connection limit against a REAL Redis (docker compose up -d redis): with the library's plain pool a burst beyond the limit fails, with the
gateway's client the callers beyond the limit wait for a free connection and every command succeeds."""
import asyncio

import pytest
import redis as sync_redis
import redis.asyncio as aioredis
from redis.exceptions import ConnectionError as RedisConnectionError, MaxConnectionsError

from app.redis_client import connect_redis
from tests.conftest import REDIS_URL

LIMIT, CALLERS, HOLD_S = 5, 20, 0.3


@pytest.fixture(autouse=True)
def need_redis():
    try:
        sync_redis.from_url(REDIS_URL).ping()
    except Exception:
        pytest.skip("Redis Stack not reachable")


async def hold_a_connection(client, key: str):
    return await client.blpop(key, timeout=HOLD_S)            # keeps its connection busy for HOLD_S seconds, then returns None


async def test_the_plain_pool_fails_beyond_its_limit():
    client = aioredis.from_url(REDIS_URL, max_connections=LIMIT)
    try:
        results = await asyncio.gather(*(hold_a_connection(client, "test-pool:none") for _ in range(CALLERS)), return_exceptions=True)
    finally:
        await client.aclose()
    assert any(isinstance(r, MaxConnectionsError) for r in results)            # this is the failure the gateway's client avoids


async def test_the_gateways_client_makes_callers_beyond_the_limit_wait_and_all_succeed():
    client = connect_redis(REDIS_URL, LIMIT)
    try:
        t0 = asyncio.get_running_loop().time()
        results = await asyncio.gather(*(hold_a_connection(client, "test-pool:none") for _ in range(CALLERS)), return_exceptions=True)
        took = asyncio.get_running_loop().time() - t0
    finally:
        await client.aclose()
    assert results == [None] * CALLERS                          # nobody failed
    assert took >= HOLD_S * (CALLERS / LIMIT) * 0.9             # 20 callers through 5 connections: four rounds of 0.3 s, so they really queued


async def test_a_caller_that_waits_longer_than_a_command_may_take_fails_like_a_slow_redis_call():
    client = connect_redis(REDIS_URL, 1)
    held = await client.connection_pool.get_connection()                     # takes the only connection and keeps it
    try:
        with pytest.raises(RedisConnectionError, match="No connection available"):
            await client.ping()                                  # waits 2 s for a connection, then gives up
    finally:
        await client.connection_pool.release(held)
        await client.aclose()
