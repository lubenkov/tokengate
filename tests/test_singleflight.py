from __future__ import annotations

import asyncio

import pytest

from tokengate.resilience.singleflight import SingleFlight


async def test_twenty_concurrent_calls_use_one_upstream() -> None:
    flight: SingleFlight[int] = SingleFlight()
    calls = 0
    started = asyncio.Event()

    async def work() -> int:
        nonlocal calls
        calls += 1
        started.set()
        await asyncio.sleep(0.05)
        return 42

    results = await asyncio.gather(*(flight.do("key", work) for _ in range(20)))
    assert calls == 1
    assert all(value == 42 for value, _ in results)
    assert sum(1 for _, leader in results if leader) == 1
    assert flight.inflight == 0


async def test_cancelling_one_waiter_keeps_others_alive() -> None:
    flight: SingleFlight[int] = SingleFlight()
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def work() -> int:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return 7

    leader = asyncio.create_task(flight.do("key", work))
    await started.wait()
    waiters = [asyncio.create_task(flight.do("key", work)) for _ in range(4)]
    await asyncio.sleep(0.01)
    waiters[0].cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiters[0]
    release.set()
    assert (await leader)[0] == 7
    for waiter in waiters[1:]:
        value, leader_flag = await waiter
        assert value == 7
        assert leader_flag is False
    assert calls == 1


async def test_cancelling_all_waiters_cancels_upstream() -> None:
    flight: SingleFlight[int] = SingleFlight()
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def work() -> int:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return 1

    task = asyncio.create_task(flight.do("key", work))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(cancelled.wait(), timeout=1.0)
    assert flight.inflight == 0


async def test_exception_reaches_all_waiters_and_new_call_retries() -> None:
    flight: SingleFlight[int] = SingleFlight()
    calls = 0

    async def failing() -> int:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        raise RuntimeError("upstream down")

    results = await asyncio.gather(
        *(flight.do("key", failing) for _ in range(5)), return_exceptions=True
    )
    assert calls == 1
    assert all(isinstance(result, RuntimeError) for result in results)

    async def succeeding() -> int:
        nonlocal calls
        calls += 1
        return 5

    value, leader = await flight.do("key", succeeding)
    assert value == 5
    assert leader is True
    assert calls == 2


async def test_distinct_keys_do_not_coalesce() -> None:
    flight: SingleFlight[str] = SingleFlight()
    calls = 0

    async def work() -> str:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        return "done"

    results = await asyncio.gather(flight.do("a", work), flight.do("b", work))
    assert calls == 2
    assert [value for value, _ in results] == ["done", "done"]
