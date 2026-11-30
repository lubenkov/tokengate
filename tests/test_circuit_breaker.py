from __future__ import annotations

import asyncio

import pytest

from tokengate.config import CircuitBreakerConfig
from tokengate.resilience.circuit_breaker import (
    BreakerRegistry,
    CircuitBreaker,
    CircuitState,
)


class FakeClock:
    def __init__(self) -> None:
        self.value = 0.0

    def monotonic(self) -> float:
        return self.value


def _breaker(
    clock: FakeClock,
    *,
    failure_threshold: int = 3,
    failure_ratio: float = 0.5,
    min_requests: int = 5,
    window_seconds: float = 30.0,
    cooldown_seconds: float = 15.0,
) -> CircuitBreaker:
    return CircuitBreaker(
        "primary",
        failure_threshold=failure_threshold,
        failure_ratio=failure_ratio,
        min_requests=min_requests,
        window_seconds=window_seconds,
        cooldown_seconds=cooldown_seconds,
        clock=clock.monotonic,
    )


async def test_opens_after_consecutive_failures() -> None:
    clock = FakeClock()
    breaker = _breaker(clock, failure_threshold=3, cooldown_seconds=15)
    for _ in range(3):
        assert await breaker.allow()
        await breaker.record_failure()
    assert breaker.state is CircuitState.OPEN
    assert not await breaker.allow()


async def test_cooldown_opens_exactly_one_probe() -> None:
    clock = FakeClock()
    breaker = _breaker(clock, failure_threshold=2, cooldown_seconds=15)
    for _ in range(2):
        await breaker.allow()
        await breaker.record_failure()
    clock.value = 15.0
    probes = await asyncio.gather(*(breaker.allow() for _ in range(20)))
    assert sum(probes) == 1
    assert breaker.state is CircuitState.HALF_OPEN
    assert not await breaker.allow()


async def test_half_open_success_closes_breaker() -> None:
    clock = FakeClock()
    breaker = _breaker(clock, failure_threshold=1, cooldown_seconds=10)
    await breaker.allow()
    await breaker.record_failure()
    clock.value = 10.0
    assert await breaker.allow()
    await breaker.record_success()
    assert breaker.state is CircuitState.CLOSED
    assert await breaker.allow()


async def test_half_open_failure_reopens_and_resets_timer() -> None:
    clock = FakeClock()
    breaker = _breaker(clock, failure_threshold=1, cooldown_seconds=10)
    await breaker.allow()
    await breaker.record_failure()
    clock.value = 10.0
    assert await breaker.allow()
    await breaker.record_failure()
    assert breaker.state is CircuitState.OPEN
    clock.value = 15.0
    assert not await breaker.allow()
    clock.value = 20.0
    assert await breaker.allow()


async def test_failure_ratio_opens_breaker() -> None:
    clock = FakeClock()
    breaker = _breaker(
        clock,
        failure_threshold=100,
        failure_ratio=0.5,
        min_requests=4,
        window_seconds=30,
    )
    await breaker.allow()
    await breaker.record_success()
    for _ in range(3):
        await breaker.allow()
        await breaker.record_failure()
    assert breaker.state is CircuitState.OPEN


async def test_failures_outside_window_do_not_count() -> None:
    clock = FakeClock()
    breaker = _breaker(
        clock,
        failure_threshold=3,
        failure_ratio=0.9,
        min_requests=10,
        window_seconds=5,
    )
    for _ in range(2):
        await breaker.allow()
        await breaker.record_failure()
    assert breaker.state is CircuitState.CLOSED
    clock.value = 100.0
    assert await breaker.allow()
    await breaker.record_failure()
    assert breaker.state is CircuitState.CLOSED


async def test_state_change_callback() -> None:
    clock = FakeClock()
    changes: list[tuple[str, int]] = []
    breaker = CircuitBreaker(
        "primary",
        failure_threshold=1,
        cooldown_seconds=1,
        clock=clock.monotonic,
        on_state_change=lambda name, state: changes.append((name, int(state))),
    )
    await breaker.allow()
    await breaker.record_failure()
    clock.value = 1.0
    await breaker.allow()
    await breaker.record_success()
    assert changes == [("primary", 1), ("primary", 2), ("primary", 0)]


async def test_registry_reuses_instances() -> None:
    registry = BreakerRegistry(CircuitBreakerConfig())
    assert registry.get("primary") is registry.get("primary")
    assert registry.states() == {"primary": 0}


async def test_registry_state_after_failure() -> None:
    registry = BreakerRegistry(CircuitBreakerConfig(failure_threshold=1))
    breaker = registry.get("primary")
    await breaker.allow()
    await breaker.record_failure()
    assert registry.states() == {"primary": 1}


@pytest.mark.parametrize("threshold", [1, 3, 5])
async def test_threshold_is_respected(threshold: int) -> None:
    clock = FakeClock()
    breaker = _breaker(clock, failure_threshold=threshold, cooldown_seconds=10)
    for _ in range(threshold - 1):
        await breaker.allow()
        await breaker.record_failure()
        assert breaker.state is CircuitState.CLOSED
    await breaker.allow()
    await breaker.record_failure()
    assert breaker.state is CircuitState.OPEN
