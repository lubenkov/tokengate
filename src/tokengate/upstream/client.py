from __future__ import annotations

import httpx

from tokengate.config import Config

__all__ = ["build_http_client"]


def build_http_client(
    config: Config, *, transport: httpx.AsyncBaseTransport | None = None
) -> httpx.AsyncClient:
    timeouts = config.server.timeouts
    pool = config.server.pool
    return httpx.AsyncClient(
        timeout=httpx.Timeout(
            connect=timeouts.connect,
            read=timeouts.read,
            write=timeouts.write,
            pool=timeouts.pool,
        ),
        limits=httpx.Limits(
            max_connections=pool.max_connections,
            max_keepalive_connections=pool.max_keepalive_connections,
        ),
        transport=transport,
        follow_redirects=False,
    )
