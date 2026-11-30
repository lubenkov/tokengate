from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

from tokengate.auth import KeyAuthenticator
from tokengate.config import Config
from tokengate.limiter.base import RateLimiter
from tokengate.metrics import Metrics
from tokengate.resilience.cache import TTLCache
from tokengate.resilience.circuit_breaker import BreakerRegistry
from tokengate.resilience.singleflight import SingleFlight
from tokengate.upstream.failover import UpstreamRouter

__all__ = ["AppState", "CompletionResult"]


@dataclass(frozen=True, slots=True)
class CompletionResult:
    status_code: int
    body: bytes
    content_type: str
    provider: str


@dataclass(slots=True)
class AppState:
    config: Config
    client: httpx.AsyncClient
    limiter: RateLimiter
    authenticator: KeyAuthenticator
    router: UpstreamRouter
    breakers: BreakerRegistry
    cache: TTLCache | None
    singleflight: SingleFlight[CompletionResult]
    metrics: Metrics
    logger: logging.Logger
    clock: Callable[[], float]
    started_at: float
    inflight: int = field(default=0)
    idle: asyncio.Event = field(default_factory=asyncio.Event)

    def __post_init__(self) -> None:
        self.idle.set()

    def begin_request(self) -> None:
        self.inflight += 1
        self.idle.clear()
        self.metrics.inflight.set(self.inflight)

    def end_request(self) -> None:
        self.inflight = max(0, self.inflight - 1)
        self.metrics.inflight.set(self.inflight)
        if self.inflight == 0:
            self.idle.set()
