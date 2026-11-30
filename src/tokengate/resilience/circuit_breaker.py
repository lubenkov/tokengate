from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable
from enum import IntEnum

from tokengate.config import CircuitBreakerConfig

__all__ = ["BreakerRegistry", "CircuitBreaker", "CircuitState"]


class CircuitState(IntEnum):
    CLOSED = 0
    OPEN = 1
    HALF_OPEN = 2


class CircuitBreaker:
    """Per-provider breaker with a single half-open probe after cooldown."""

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 3,
        failure_ratio: float = 0.5,
        min_requests: int = 5,
        window_seconds: float = 30.0,
        cooldown_seconds: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
        on_state_change: Callable[[str, CircuitState], None] | None = None,
    ) -> None:
        self.name = name
        self._failure_threshold = failure_threshold
        self._failure_ratio = failure_ratio
        self._min_requests = min_requests
        self._window_seconds = window_seconds
        self._cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._on_state_change = on_state_change
        self._events: deque[tuple[float, bool]] = deque()
        self._state = CircuitState.CLOSED
        self._opened_at = 0.0
        self._probe_in_flight = False
        self._probe_started = 0.0
        self._lock = asyncio.Lock()

    @property
    def state(self) -> CircuitState:
        return self._state

    async def allow(self) -> bool:
        async with self._lock:
            now = self._clock()
            if self._state is CircuitState.OPEN:
                if now - self._opened_at < self._cooldown_seconds:
                    return False
                self._set_state(CircuitState.HALF_OPEN)
                self._probe_in_flight = True
                self._probe_started = now
                return True
            if self._state is CircuitState.HALF_OPEN:
                if self._probe_in_flight:
                    if now - self._probe_started < self._cooldown_seconds:
                        return False
                    self._probe_started = now
                    return True
                self._probe_in_flight = True
                self._probe_started = now
                return True
            return True

    async def record_success(self) -> None:
        async with self._lock:
            now = self._clock()
            if self._state is CircuitState.HALF_OPEN:
                self._probe_in_flight = False
                self._events.clear()
                self._set_state(CircuitState.CLOSED)
                return
            self._events.append((now, True))
            self._trim(now)

    async def record_failure(self) -> None:
        async with self._lock:
            now = self._clock()
            if self._state is CircuitState.HALF_OPEN:
                self._probe_in_flight = False
                self._open(now)
                return
            self._events.append((now, False))
            self._trim(now)
            if self._should_open():
                self._open(now)

    def _should_open(self) -> bool:
        consecutive = 0
        for _, succeeded in reversed(self._events):
            if succeeded:
                break
            consecutive += 1
        if consecutive >= self._failure_threshold:
            return True
        total = len(self._events)
        if total < self._min_requests:
            return False
        failures = sum(1 for _, succeeded in self._events if not succeeded)
        return failures / total >= self._failure_ratio

    def _open(self, now: float) -> None:
        self._opened_at = now
        self._set_state(CircuitState.OPEN)
        self._events.clear()

    def _set_state(self, state: CircuitState) -> None:
        if state is self._state:
            return
        self._state = state
        if self._on_state_change is not None:
            self._on_state_change(self.name, state)

    def _trim(self, now: float) -> None:
        while self._events and now - self._events[0][0] > self._window_seconds:
            self._events.popleft()


class BreakerRegistry:
    def __init__(
        self,
        config: CircuitBreakerConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
        on_state_change: Callable[[str, CircuitState], None] | None = None,
    ) -> None:
        self._config = config
        self._clock = clock
        self._on_state_change = on_state_change
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, provider: str) -> CircuitBreaker:
        breaker = self._breakers.get(provider)
        if breaker is None:
            breaker = CircuitBreaker(
                provider,
                failure_threshold=self._config.failure_threshold,
                failure_ratio=self._config.failure_ratio,
                min_requests=self._config.min_requests,
                window_seconds=self._config.window_seconds,
                cooldown_seconds=self._config.cooldown_seconds,
                clock=self._clock,
                on_state_change=self._on_state_change,
            )
            self._breakers[provider] = breaker
        return breaker

    def states(self) -> dict[str, int]:
        return {name: int(breaker.state) for name, breaker in self._breakers.items()}
