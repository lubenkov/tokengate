from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

__all__ = ["SingleFlight"]

ResultT = TypeVar("ResultT")


@dataclass
class _Flight(Generic[ResultT]):
    future: asyncio.Future[ResultT]
    waiters: int = 0
    task: asyncio.Task[None] | None = None


class SingleFlight(Generic[ResultT]):
    """Coalesce identical concurrent work and cancel upstream only when all waiters leave."""

    def __init__(self) -> None:
        self._flights: dict[str, _Flight[ResultT]] = {}

    @property
    def inflight(self) -> int:
        return len(self._flights)

    async def do(
        self, key: str, fn: Callable[[], Awaitable[ResultT]]
    ) -> tuple[ResultT, bool]:
        flight = self._flights.get(key)
        leader = flight is None
        if flight is None:
            future: asyncio.Future[ResultT] = asyncio.get_running_loop().create_future()
            future.add_done_callback(_consume_exception)
            flight = _Flight(future=future)
            self._flights[key] = flight
            flight.task = asyncio.create_task(self._run(key, flight, fn))
        flight.waiters += 1
        try:
            result = await asyncio.shield(flight.future)
        except asyncio.CancelledError:
            await self._leave(key, flight)
            raise
        return result, leader

    async def _run(
        self,
        key: str,
        flight: _Flight[ResultT],
        fn: Callable[[], Awaitable[ResultT]],
    ) -> None:
        try:
            result = await fn()
        except asyncio.CancelledError:
            if not flight.future.done():
                flight.future.cancel()
            raise
        except Exception as exc:
            if not flight.future.done():
                flight.future.set_exception(exc)
        else:
            if not flight.future.done():
                flight.future.set_result(result)
        finally:
            self._forget(key, flight)

    async def _leave(self, key: str, flight: _Flight[ResultT]) -> None:
        flight.waiters -= 1
        if flight.waiters > 0:
            return
        self._forget(key, flight)
        task = flight.task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def _forget(self, key: str, flight: _Flight[ResultT]) -> None:
        if self._flights.get(key) is flight:
            del self._flights[key]


def _consume_exception(future: asyncio.Future[ResultT]) -> None:
    if not future.cancelled():
        future.exception()
