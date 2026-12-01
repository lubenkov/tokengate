from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncIterator

import pytest
from redis.asyncio import Redis

from tokengate.errors import RateLimitExceeded
from tokengate.limiter.base import Limits
from tokengate.limiter.redis import RedisRateLimiter

REDIS_URL = os.environ.get("REDIS_URL")

pytestmark = pytest.mark.skipif(
    REDIS_URL is None, reason="REDIS_URL is not set; skipping Redis integration tests"
)


def _url() -> str:
    assert REDIS_URL is not None
    return REDIS_URL


@pytest.fixture
async def limiter() -> AsyncIterator[RedisRateLimiter]:
    prefix = f"tokengate-test-{uuid.uuid4().hex}"
    instance = RedisRateLimiter(_url(), prefix=prefix)
    try:
        yield instance
    finally:
        await instance.close()
        admin: Redis = Redis.from_url(_url(), decode_responses=True)
        try:
            async for key in admin.scan_iter(match=f"{prefix}:*"):
                await admin.delete(key)
        finally:
            await admin.aclose()


@pytest.fixture
async def admin() -> AsyncIterator[Redis]:
    client: Redis = Redis.from_url(_url(), decode_responses=True)
    try:
        yield client
    finally:
        await client.aclose()


async def test_concurrent_acquires_are_atomic(limiter: RedisRateLimiter) -> None:
    limits = Limits(rpm=10, tpm=1_000_000)
    results = await asyncio.gather(
        *(limiter.acquire("k", limits, 10, 0.0) for _ in range(50)),
        return_exceptions=True,
    )
    allowed = [result for result in results if not isinstance(result, BaseException)]
    rejected = [result for result in results if isinstance(result, RateLimitExceeded)]
    assert len(allowed) == 10
    assert len(rejected) == 40
    assert all(error.reason == "rpm" for error in rejected)


async def test_noscript_reloads_script(limiter: RedisRateLimiter, admin: Redis) -> None:
    limits = Limits(rpm=100, tpm=10_000)
    await limiter.acquire("k", limits, 10, 0.0)
    await admin.script_flush()
    lease = await limiter.acquire("k", limits, 10, 0.0)
    assert lease.reserved_tokens == 10


async def test_two_phase_reconciliation(limiter: RedisRateLimiter) -> None:
    limits = Limits(rpm=100, tpm=1000)
    lease = await limiter.acquire("k", limits, 600, 0.0)
    assert lease.snapshot.remaining_tokens in (399, 400)
    snapshot = await limiter.reconcile(lease, 100, 50, 0.0)
    assert snapshot.remaining_tokens in (849, 850)
    lease = await limiter.acquire("k", limits, 200, 0.0)
    snapshot = await limiter.reconcile(lease, 150, 350, 0.0)
    assert snapshot.remaining_tokens in (349, 350, 351)


async def test_budget_enforced_in_lua(limiter: RedisRateLimiter) -> None:
    limits = Limits(rpm=100, tpm=1_000_000, daily_cost_usd=1.0)
    lease = await limiter.acquire("k", limits, 10, 0.6)
    with pytest.raises(RateLimitExceeded) as excinfo:
        await limiter.acquire("k", limits, 10, 0.6)
    assert excinfo.value.reason == "budget"
    await limiter.reconcile(lease, 10, 0, 0.1)
    await limiter.acquire("k", limits, 10, 0.5)


async def test_ping(limiter: RedisRateLimiter) -> None:
    assert await limiter.ping() is True


async def test_high_tpm_uses_microsecond_precision(limiter: RedisRateLimiter) -> None:
    limits = Limits(rpm=1_000_000, tpm=200_000)
    lease = await limiter.acquire("high-tpm", limits, 150_000, 0.0)
    assert lease.snapshot.remaining_tokens == 50_000
    with pytest.raises(RateLimitExceeded) as excinfo:
        await limiter.acquire("high-tpm", limits, 60_000, 0.0)
    assert excinfo.value.reason == "tpm"
    assert 2.0 <= excinfo.value.retry_after <= 4.0


async def test_state_keys_expire(limiter: RedisRateLimiter, admin: Redis) -> None:
    limits = Limits(rpm=100, tpm=10_000)
    await limiter.acquire("expiring", limits, 10, 0.0)
    keys = [key async for key in admin.scan_iter(match="*:ratelimit:expiring")]
    assert len(keys) == 1
    assert await admin.ttl(keys[0]) > 0
