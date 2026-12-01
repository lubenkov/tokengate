from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from datetime import time as datetime_time
from typing import Any, cast

from redis.asyncio import Redis
from redis.exceptions import NoScriptError

from tokengate.errors import RateLimitExceeded
from tokengate.limiter.base import Lease, Limits, RateLimitReason, Snapshot

__all__ = ["RedisRateLimiter"]

WINDOW_US = 60_000_000

ACQUIRE_SCRIPT = """
local key = KEYS[1]
local t = redis.call('TIME')
local now = (tonumber(t[1]) - 1700000000) * 1000000 + tonumber(t[2])

local rpm_interval = tonumber(ARGV[1])
local rpm_tau = tonumber(ARGV[2])
local rpm_burst = tonumber(ARGV[3])
local tpm_interval = tonumber(ARGV[4])
local tpm_tau = tonumber(ARGV[5])
local tpm_burst = tonumber(ARGV[6])
local tokens = tonumber(ARGV[7])
local cost = tonumber(ARGV[8])
local day = ARGV[9]
local daily_limit = tonumber(ARGV[10])
local total_limit = tonumber(ARGV[11])
local ttl = tonumber(ARGV[12])
local day_retry_us = tonumber(ARGV[13])
local total_retry_us = tonumber(ARGV[14])

local state = redis.call(
  'HMGET', key,
  'rpm_tat_us', 'tpm_tat_us', 'day', 'daily_cost', 'total_cost'
)
local rpm_tat = tonumber(state[1]) or now
local tpm_tat = tonumber(state[2]) or now
local stored_day = state[3]
local daily = tonumber(state[4]) or 0
local total = tonumber(state[5]) or 0
if stored_day ~= day then
  stored_day = day
  daily = 0
end

local function available(tat, tau, interval, burst)
  local value = math.floor((now + tau - tat) / interval) + 1
  if value < 0 then value = 0 end
  if value > burst then value = burst end
  return value
end

local rpm_available = available(rpm_tat, rpm_tau, rpm_interval, rpm_burst)
local tpm_available = available(tpm_tat, tpm_tau, tpm_interval, tpm_burst)
local allowed = 1
local reason = 0
local wait = 0

if rpm_available < 1 then
  allowed = 0
  reason = 1
  wait = rpm_tat - rpm_tau - now
elseif tokens > 0 and tpm_available < tokens then
  allowed = 0
  reason = 2
  wait = tpm_tat - tpm_tau + (tokens - 1) * tpm_interval - now
elseif daily_limit >= 0 and daily + cost > daily_limit then
  allowed = 0
  reason = 3
  wait = day_retry_us
elseif total_limit >= 0 and total + cost > total_limit then
  allowed = 0
  reason = 4
  wait = total_retry_us
end

if allowed == 1 then
  rpm_tat = math.max(rpm_tat, now) + rpm_interval
  if tokens > 0 then
    tpm_tat = math.max(tpm_tat, now) + tokens * tpm_interval
  end
  daily = daily + cost
  total = total + cost
  rpm_available = available(rpm_tat, rpm_tau, rpm_interval, rpm_burst)
  tpm_available = available(tpm_tat, tpm_tau, tpm_interval, tpm_burst)
  redis.call(
    'HSET', key,
    'rpm_tat_us', rpm_tat,
    'tpm_tat_us', tpm_tat,
    'day', stored_day,
    'daily_cost', daily,
    'total_cost', total
  )
  redis.call('EXPIRE', key, ttl)
end

if wait < 0 then wait = 0 end
return {allowed, reason, wait, rpm_available, tpm_available}
"""

RECONCILE_SCRIPT = """
local key = KEYS[1]
local t = redis.call('TIME')
local now = (tonumber(t[1]) - 1700000000) * 1000000 + tonumber(t[2])

local tpm_interval = tonumber(ARGV[1])
local tpm_tau = tonumber(ARGV[2])
local tpm_burst = tonumber(ARGV[3])
local rpm_interval = tonumber(ARGV[4])
local rpm_tau = tonumber(ARGV[5])
local rpm_burst = tonumber(ARGV[6])
local token_delta = tonumber(ARGV[7])
local cost_delta = tonumber(ARGV[8])
local ttl = tonumber(ARGV[9])
local day = ARGV[10]

local state = redis.call(
  'HMGET', key,
  'rpm_tat_us', 'tpm_tat_us', 'day', 'daily_cost', 'total_cost'
)
local rpm_tat = tonumber(state[1]) or now
local tpm_tat = tonumber(state[2]) or now
local stored_day = state[3]
local daily = tonumber(state[4]) or 0
local total = tonumber(state[5]) or 0
if stored_day ~= day then
  stored_day = day
  daily = 0
end

tpm_tat = tpm_tat + token_delta * tpm_interval
local floor_tat = now - tpm_tau
if tpm_tat < floor_tat then
  tpm_tat = floor_tat
end
daily = daily + cost_delta
if daily < 0 then daily = 0 end
total = total + cost_delta
if total < 0 then total = 0 end

redis.call(
  'HSET', key,
  'rpm_tat_us', rpm_tat,
  'tpm_tat_us', tpm_tat,
  'day', stored_day,
  'daily_cost', daily,
  'total_cost', total
)
redis.call('EXPIRE', key, ttl)

local function available(tat, tau, interval, burst)
  local value = math.floor((now + tau - tat) / interval) + 1
  if value < 0 then value = 0 end
  if value > burst then value = burst end
  return value
end

return {
  available(rpm_tat, rpm_tau, rpm_interval, rpm_burst),
  available(tpm_tat, tpm_tau, tpm_interval, tpm_burst)
}
"""


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _seconds_to_next_midnight(now: datetime) -> float:
    tomorrow = datetime.combine(now.date() + timedelta(days=1), datetime_time.min, tzinfo=UTC)
    return max(1.0, (tomorrow - now).total_seconds())


def _gcra_params(burst: int) -> tuple[int, int]:
    interval = max(1, round(WINDOW_US / burst))
    return interval, (burst - 1) * interval


class RedisRateLimiter:
    """Atomic GCRA limiter backed by one Lua script per accounting phase."""

    def __init__(
        self,
        url: str,
        *,
        prefix: str = "tokengate",
        socket_timeout: float = 2.0,
        state_ttl_seconds: int = 86400,
        clock: Callable[[], datetime] = _utcnow,
        client: Redis | None = None,
    ) -> None:
        self._redis: Any = client or Redis.from_url(
            url,
            decode_responses=True,
            socket_timeout=socket_timeout,
        )
        self._prefix = prefix
        self._ttl = state_ttl_seconds
        self._clock = clock
        self._scripts: dict[str, str] = {}

    def _state_key(self, key_id: str) -> str:
        return f"{self._prefix}:ratelimit:{key_id}"

    async def _eval(
        self,
        script_name: str,
        script: str,
        key: str,
        args: Sequence[int | float | str],
    ) -> list[Any]:
        sha = self._scripts.get(script_name)
        for attempt in range(2):
            try:
                if sha is None:
                    sha = await self._redis.script_load(script)
                    self._scripts[script_name] = sha
                result = await self._redis.evalsha(sha, 1, key, *args)
                return cast("list[Any]", result)
            except NoScriptError:
                sha = None
                self._scripts.pop(script_name, None)
                if attempt == 1:
                    raise
        raise RuntimeError("script execution failed")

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
        rpm_interval, rpm_tau = _gcra_params(limits.rpm)
        tpm_interval, tpm_tau = _gcra_params(limits.tpm)
        daily_limit = -1.0 if limits.daily_cost_usd is None else limits.daily_cost_usd
        total_limit = -1.0 if limits.total_cost_usd is None else limits.total_cost_usd
        args: list[int | float | str] = [
            rpm_interval,
            rpm_tau,
            limits.rpm,
            tpm_interval,
            tpm_tau,
            limits.tpm,
            estimated_tokens,
            estimated_cost_usd,
            now.date().isoformat(),
            daily_limit,
            total_limit,
            self._ttl,
            int(_seconds_to_next_midnight(now) * 1_000_000),
            86_400_000_000,
        ]
        raw = await self._eval("acquire", ACQUIRE_SCRIPT, self._state_key(key_id), args)
        allowed = bool(raw[0])
        reason_code = int(raw[1])
        wait_us = int(raw[2])
        snapshot = Snapshot(remaining_requests=int(raw[3]), remaining_tokens=int(raw[4]))
        if not allowed:
            reasons: dict[int, RateLimitReason] = {
                1: "rpm",
                2: "tpm",
                3: "budget",
                4: "budget",
            }
            reason = reasons.get(reason_code, "budget")
            retry_after = math.ceil(wait_us / 1_000_000)
            raise RateLimitExceeded(
                key_id=key_id,
                reason=reason,
                retry_after=float(retry_after),
                limits=limits,
                snapshot=snapshot,
            )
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
        rpm_interval, rpm_tau = _gcra_params(lease.limits.rpm)
        tpm_interval, tpm_tau = _gcra_params(lease.limits.tpm)
        args: list[int | float | str] = [
            tpm_interval,
            tpm_tau,
            lease.limits.tpm,
            rpm_interval,
            rpm_tau,
            lease.limits.rpm,
            token_delta,
            cost_delta,
            self._ttl,
            self._clock().date().isoformat(),
        ]
        raw = await self._eval(
            "reconcile", RECONCILE_SCRIPT, self._state_key(lease.key_id), args
        )
        return Snapshot(remaining_requests=int(raw[0]), remaining_tokens=int(raw[1]))

    async def ping(self) -> bool:
        return bool(await self._redis.ping())

    async def close(self) -> None:
        await self._redis.aclose()
