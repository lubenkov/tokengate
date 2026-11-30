from __future__ import annotations

from tokengate.config import Config, ConfigError
from tokengate.limiter.base import Lease, Limits, RateLimiter, Snapshot
from tokengate.limiter.memory import MemoryRateLimiter
from tokengate.limiter.redis import RedisRateLimiter

__all__ = [
    "Lease",
    "Limits",
    "MemoryRateLimiter",
    "RateLimiter",
    "RedisRateLimiter",
    "Snapshot",
    "build_limiter",
]


def build_limiter(config: Config) -> RateLimiter:
    if config.storage.backend == "memory":
        return MemoryRateLimiter()
    redis_config = config.storage.redis
    if redis_config is None:
        raise ConfigError("storage.redis is required when storage.backend is 'redis'")
    return RedisRateLimiter(
        redis_config.url.get_secret_value(),
        prefix=redis_config.prefix,
        socket_timeout=redis_config.socket_timeout_seconds,
        state_ttl_seconds=redis_config.state_ttl_seconds,
    )
