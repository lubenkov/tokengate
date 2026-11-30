from __future__ import annotations

from tokengate.config import Config, ConfigError
from tokengate.limiter.base import Lease, Limits, RateLimiter, Snapshot
from tokengate.limiter.memory import MemoryRateLimiter

__all__ = [
    "Lease",
    "Limits",
    "MemoryRateLimiter",
    "RateLimiter",
    "Snapshot",
    "build_limiter",
]


def build_limiter(config: Config) -> RateLimiter:
    if config.storage.backend == "memory":
        return MemoryRateLimiter()
    raise ConfigError("the redis storage backend is not available in this build")
