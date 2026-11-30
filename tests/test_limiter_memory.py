from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from tokengate.errors import RateLimitExceeded
from tokengate.limiter.base import Limits
from tokengate.limiter.memory import MemoryRateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.monotonic_value = 1000.0
        self.wall = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    def monotonic(self) -> float:
        return self.monotonic_value

    def utcnow(self) -> datetime:
        return self.wall

    def advance(self, seconds: float) -> None:
        self.monotonic_value += seconds
        self.wall += timedelta(seconds=seconds)


def _limiter(clock: FakeClock) -> MemoryRateLimiter:
    return MemoryRateLimiter(clock=clock.monotonic, utcnow=clock.utcnow)


async def test_rpm_burst_then_reject() -> None:
    clock = FakeClock()
    limiter = _limiter(clock)
    limits = Limits(rpm=5, tpm=100_000)
    remaining = []
    for _ in range(5):
        lease = await limiter.acquire("k", limits, 10, 0.0)
        remaining.append(lease.snapshot.remaining_requests)
    assert remaining == [4, 3, 2, 1, 0]
    with pytest.raises(RateLimitExceeded) as excinfo:
        await limiter.acquire("k", limits, 10, 0.0)
    error = excinfo.value
    assert error.reason == "rpm"
    assert 11.0 <= error.retry_after <= 12.1
    assert error.headers["Retry-After"] == "12"
    assert error.headers["X-RateLimit-Remaining-Requests"] == "0"


async def test_rpm_refills_over_window() -> None:
    clock = FakeClock()
    limiter = _limiter(clock)
    limits = Limits(rpm=5, tpm=100_000)
    for _ in range(5):
        await limiter.acquire("k", limits, 10, 0.0)
    clock.advance(12.0)
    lease = await limiter.acquire("k", limits, 10, 0.0)
    assert lease.snapshot.remaining_requests == 0
    with pytest.raises(RateLimitExceeded):
        await limiter.acquire("k", limits, 10, 0.0)
    clock.advance(12.0)
    lease = await limiter.acquire("k", limits, 10, 0.0)
    assert lease.snapshot.remaining_requests == 0


async def test_tpm_reservation_and_refund() -> None:
    clock = FakeClock()
    limiter = _limiter(clock)
    limits = Limits(rpm=1000, tpm=1000)
    lease = await limiter.acquire("k", limits, 600, 0.0)
    assert lease.snapshot.remaining_tokens == pytest.approx(400, abs=1)
    snapshot = await limiter.reconcile(lease, 100, 50, 0.0)
    assert snapshot.remaining_tokens == pytest.approx(850, abs=1)
    lease = await limiter.acquire("k", limits, 200, 0.0)
    assert lease.snapshot.remaining_tokens == pytest.approx(650, abs=1)
    snapshot = await limiter.reconcile(lease, 150, 350, 0.0)
    assert snapshot.remaining_tokens == pytest.approx(350, abs=1)


async def test_tpm_rejects_request_larger_than_burst() -> None:
    clock = FakeClock()
    limiter = _limiter(clock)
    with pytest.raises(RateLimitExceeded) as excinfo:
        await limiter.acquire("k", Limits(rpm=1000, tpm=100), 500, 0.0)
    assert excinfo.value.reason == "tpm"


async def test_tpm_denied_by_window() -> None:
    clock = FakeClock()
    limiter = _limiter(clock)
    limits = Limits(rpm=1000, tpm=1000)
    await limiter.acquire("k", limits, 900, 0.0)
    with pytest.raises(RateLimitExceeded) as excinfo:
        await limiter.acquire("k", limits, 200, 0.0)
    assert excinfo.value.reason == "tpm"
    assert excinfo.value.retry_after > 0


async def test_daily_budget_and_refund() -> None:
    clock = FakeClock()
    limiter = _limiter(clock)
    limits = Limits(rpm=1000, tpm=100_000, daily_cost_usd=1.0)
    lease = await limiter.acquire("k", limits, 10, 0.6)
    with pytest.raises(RateLimitExceeded) as excinfo:
        await limiter.acquire("k", limits, 10, 0.6)
    assert excinfo.value.reason == "budget"
    assert 43_000 < excinfo.value.retry_after <= 43_200
    await limiter.reconcile(lease, 10, 0, 0.1)
    await limiter.acquire("k", limits, 10, 0.5)
    with pytest.raises(RateLimitExceeded) as excinfo:
        await limiter.acquire("k", limits, 10, 1.5)
    assert excinfo.value.reason == "budget"


async def test_total_budget() -> None:
    clock = FakeClock()
    limiter = _limiter(clock)
    limits = Limits(rpm=1000, tpm=100_000, total_cost_usd=1.0)
    await limiter.acquire("k", limits, 10, 0.8)
    with pytest.raises(RateLimitExceeded) as excinfo:
        await limiter.acquire("k", limits, 10, 0.5)
    assert excinfo.value.reason == "budget"
    assert excinfo.value.retry_after == 86_400


async def test_daily_budget_resets_at_midnight() -> None:
    clock = FakeClock()
    limiter = _limiter(clock)
    limits = Limits(rpm=1000, tpm=100_000, daily_cost_usd=1.0)
    await limiter.acquire("k", limits, 10, 0.9)
    clock.advance(13 * 3600)
    lease = await limiter.acquire("k", limits, 10, 0.9)
    assert lease.reserved_cost_usd == 0.9


async def test_accounting_overspend_closes_budget() -> None:
    clock = FakeClock()
    limiter = _limiter(clock)
    limits = Limits(rpm=1000, tpm=100_000, daily_cost_usd=1.0)
    lease = await limiter.acquire("k", limits, 10, 0.2)
    await limiter.reconcile(lease, 10, 1000, 5.0)
    with pytest.raises(RateLimitExceeded) as excinfo:
        await limiter.acquire("k", limits, 10, 0.01)
    assert excinfo.value.reason == "budget"


async def test_zero_reservation_is_allowed_and_free() -> None:
    clock = FakeClock()
    limiter = _limiter(clock)
    limits = Limits(rpm=2, tpm=100)
    lease = await limiter.acquire("k", limits, 0, 0.0)
    assert lease.reserved_tokens == 0
    assert lease.snapshot.remaining_tokens == 100
    assert lease.snapshot.remaining_requests == 1


async def test_keys_are_isolated() -> None:
    clock = FakeClock()
    limiter = _limiter(clock)
    limits = Limits(rpm=1, tpm=1000)
    await limiter.acquire("a", limits, 10, 0.0)
    with pytest.raises(RateLimitExceeded):
        await limiter.acquire("a", limits, 10, 0.0)
    lease = await limiter.acquire("b", limits, 10, 0.0)
    assert lease.snapshot.remaining_requests == 0
