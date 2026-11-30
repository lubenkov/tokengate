from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from datetime import time as datetime_time

from tokengate.errors import RateLimitExceeded
from tokengate.limiter.base import Lease, Limits, Snapshot

__all__ = ["MemoryRateLimiter"]

WINDOW_SECONDS = 60.0
CLEANUP_INTERVAL = 256


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _available(now: float, tat: float, burst: int, window: float) -> int:
    interval = window / burst
    tolerance = (burst - 1) * interval
    value = math.floor((now + tolerance - tat) / interval) + 1
    return max(0, min(burst, value))


def _consume(
    now: float, tat: float, burst: int, window: float, amount: int
) -> tuple[bool, float, float]:
    if amount <= 0:
        return True, tat, 0.0
    interval = window / burst
    tolerance = (burst - 1) * interval
    if amount > burst:
        return False, tat, interval * (amount - burst)
    available = _available(now, tat, burst, window)
    if available < amount:
        wait = (tat - tolerance + (amount - 1) * interval) - now
        return False, tat, max(0.0, wait)
    new_tat = max(tat, now) + amount * interval
    return True, new_tat, 0.0


def _seconds_to_next_midnight(now: datetime) -> float:
    tomorrow = datetime.combine(now.date() + timedelta(days=1), datetime_time.min, tzinfo=UTC)
    return max(1.0, (tomorrow - now).total_seconds())


@dataclass(slots=True)
class _KeyState:
    rpm_tat: float
    tpm_tat: float
    daily_cost: float
    total_cost: float
    day: date
    last_seen: float


class MemoryRateLimiter:
    """In-process GCRA limiter with two-phase token and cost accounting."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        utcnow: Callable[[], datetime] = _utcnow,
        stale_after_seconds: float = 3600.0,
    ) -> None:
        self._clock = clock
        self._utcnow = utcnow
        self._stale_after = stale_after_seconds
        self._states: dict[str, _KeyState] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._operations = 0

    def _lock_for(self, key_id: str) -> asyncio.Lock:
        lock = self._locks.get(key_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key_id] = lock
        return lock

    async def acquire(
        self,
        key_id: str,
        limits: Limits,
        estimated_tokens: int,
        estimated_cost_usd: float,
    ) -> Lease:
        if estimated_tokens < 0 or estimated_cost_usd < 0:
            raise ValueError("estimated values must be non-negative")
        now = self._clock()
        wall_now = self._utcnow()
        today = wall_now.date()
        async with self._lock_for(key_id):
            state = self._states.get(key_id)
            if state is None:
                state = _KeyState(
                    rpm_tat=now,
                    tpm_tat=now,
                    daily_cost=0.0,
                    total_cost=0.0,
                    day=today,
                    last_seen=now,
                )
                self._states[key_id] = state
            elif state.day != today:
                state.day = today
                state.daily_cost = 0.0

            rpm_ok, rpm_tat, rpm_wait = _consume(now, state.rpm_tat, limits.rpm, WINDOW_SECONDS, 1)
            tpm_ok, tpm_tat, tpm_wait = _consume(
                now, state.tpm_tat, limits.tpm, WINDOW_SECONDS, estimated_tokens
            )
            budget_wait = self._budget_wait(state, limits, estimated_cost_usd, wall_now)

            current = Snapshot(
                remaining_requests=_available(now, state.rpm_tat, limits.rpm, WINDOW_SECONDS),
                remaining_tokens=_available(now, state.tpm_tat, limits.tpm, WINDOW_SECONDS),
            )

            if not rpm_ok:
                raise RateLimitExceeded(
                    key_id=key_id,
                    reason="rpm",
                    retry_after=rpm_wait,
                    limits=limits,
                    snapshot=current,
                )
            if not tpm_ok:
                raise RateLimitExceeded(
                    key_id=key_id,
                    reason="tpm",
                    retry_after=tpm_wait,
                    limits=limits,
                    snapshot=current,
                )
            if budget_wait is not None:
                raise RateLimitExceeded(
                    key_id=key_id,
                    reason="budget",
                    retry_after=budget_wait,
                    limits=limits,
                    snapshot=current,
                )

            state.rpm_tat = rpm_tat
            state.tpm_tat = tpm_tat
            state.daily_cost += estimated_cost_usd
            state.total_cost += estimated_cost_usd
            state.last_seen = now

            snapshot = Snapshot(
                remaining_requests=_available(now, rpm_tat, limits.rpm, WINDOW_SECONDS),
                remaining_tokens=_available(now, tpm_tat, limits.tpm, WINDOW_SECONDS),
            )
            self._operations += 1
            if self._operations % CLEANUP_INTERVAL == 0:
                self._purge(now)
            return Lease(
                key_id=key_id,
                limits=limits,
                reserved_tokens=estimated_tokens,
                reserved_cost_usd=estimated_cost_usd,
                snapshot=snapshot,
            )

    async def reconcile(
        self,
        lease: Lease,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> Snapshot:
        actual_tokens = max(0, prompt_tokens) + max(0, completion_tokens)
        actual_cost = max(0.0, cost_usd)
        token_delta = actual_tokens - lease.reserved_tokens
        cost_delta = actual_cost - lease.reserved_cost_usd
        now = self._clock()
        today = self._utcnow().date()
        async with self._lock_for(lease.key_id):
            state = self._states.get(lease.key_id)
            if state is None:
                state = _KeyState(
                    rpm_tat=now,
                    tpm_tat=now,
                    daily_cost=0.0,
                    total_cost=0.0,
                    day=today,
                    last_seen=now,
                )
                self._states[lease.key_id] = state
            if state.day != today:
                state.day = today
                state.daily_cost = 0.0

            interval = WINDOW_SECONDS / lease.limits.tpm
            tolerance = (lease.limits.tpm - 1) * interval
            state.tpm_tat = state.tpm_tat + token_delta * interval
            state.tpm_tat = max(state.tpm_tat, now - tolerance)
            state.daily_cost = max(0.0, state.daily_cost + cost_delta)
            state.total_cost = max(0.0, state.total_cost + cost_delta)
            state.last_seen = now

            return Snapshot(
                remaining_requests=_available(
                    now, state.rpm_tat, lease.limits.rpm, WINDOW_SECONDS
                ),
                remaining_tokens=_available(
                    now, state.tpm_tat, lease.limits.tpm, WINDOW_SECONDS
                ),
            )

    def _budget_wait(
        self,
        state: _KeyState,
        limits: Limits,
        estimated_cost_usd: float,
        now: datetime,
    ) -> float | None:
        if (
            limits.daily_cost_usd is not None
            and state.daily_cost + estimated_cost_usd > limits.daily_cost_usd
        ):
            return _seconds_to_next_midnight(now)
        if (
            limits.total_cost_usd is not None
            and state.total_cost + estimated_cost_usd > limits.total_cost_usd
        ):
            return 86400.0
        return None

    def _purge(self, now: float) -> None:
        stale = [
            key_id
            for key_id, state in self._states.items()
            if now - state.last_seen > self._stale_after
        ]
        for key_id in stale:
            lock = self._locks.get(key_id)
            if lock is not None and lock.locked():
                continue
            self._states.pop(key_id, None)
            self._locks.pop(key_id, None)

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        self._states.clear()
        self._locks.clear()
