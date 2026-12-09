"""The one place that builds the gateway's Redis clients.

redis-py's asyncio pool refuses a connection beyond its limit with `MaxConnectionsError` (the limit is 100 by default, version 8.2.0), and the cache
counts any such error as "the cache is down": the gateway keeps serving, but every request in the burst becomes a miss (README "Load test", the Docker
runs at 128 clients). These clients use a blocking pool with a much higher limit instead: a caller that finds every connection in use waits, at most as
long as a command may take, and only then fails the way any slow Redis call fails."""
from __future__ import annotations

import redis.asyncio as aioredis

CONNECT_TIMEOUT_S = 1
COMMAND_TIMEOUT_S = 2


def connect_redis(url: str, max_connections: int) -> aioredis.Redis:
    """A client for `url` (nothing is connected until the first command). The client owns its pool: closing the client closes the connections."""
    if max_connections < 1:
        raise ValueError("max_connections must be at least 1")
    pool = aioredis.BlockingConnectionPool.from_url(url, max_connections=max_connections, timeout=COMMAND_TIMEOUT_S,
                                                    socket_connect_timeout=CONNECT_TIMEOUT_S, socket_timeout=COMMAND_TIMEOUT_S)
    return aioredis.Redis.from_pool(pool)
