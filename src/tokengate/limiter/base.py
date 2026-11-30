from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

__all__ = ["Lease", "Limits", "RateLimitReason", "RateLimiter", "Snapshot"]

RateLimitReason = Literal["rpm", "tpm", "budget"]


@dataclass(frozen=True, slots=True)
class Limits:
    rpm: int
    tpm: int
    daily_cost_usd: float | None = None
    total_cost_usd: float | None = None


@dataclass(frozen=True, slots=True)
class Snapshot:
    remaining_requests: int
    remaining_tokens: int
    retry_after_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class Lease:
    key_id: str
    limits: Limits
    reserved_tokens: int
    reserved_cost_usd: float
    snapshot: Snapshot


@runtime_checkable
class RateLimiter(Protocol):
    async def acquire(
        self,
        key_id: str,
        limits: Limits,
        estimated_tokens: int,
        estimated_cost_usd: float,
    ) -> Lease: ...

    async def reconcile(
        self,
        lease: Lease,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> Snapshot: ...

    async def ping(self) -> bool: ...

    async def close(self) -> None: ...
