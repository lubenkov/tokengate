from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from tokengate.api.deps import get_state
from tokengate.api.state import AppState, CompletionResult
from tokengate.auth import KeyIdentity
from tokengate.config import ModelRoute
from tokengate.errors import ModelNotFoundError, RateLimitExceeded
from tokengate.limiter.base import Lease, Limits, Snapshot
from tokengate.limiter.estimate import (
    estimate_completion_tokens_from_choices,
    estimate_prompt_tokens,
    extract_usage,
)
from tokengate.logging import get_logger, log_event
from tokengate.resilience.cache import build_cache_key
from tokengate.upstream.failover import OpenUpstream, ProviderRejection
from tokengate.upstream.sse import SSEUsageTracker

__all__ = ["chat_completions", "router"]

router = APIRouter()
logger = get_logger("tokengate.chat")


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    messages: list[dict[str, Any]] = Field(min_length=1)
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    stream_options: dict[str, Any] | None = None


@dataclass(slots=True)
class _LeaseAccount:
    lease: Lease
    settled: bool = False
    snapshot: Snapshot | None = None

    async def settle(
        self,
        ctx: AppState,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> Snapshot:
        if self.settled:
            return self.snapshot if self.snapshot is not None else self.lease.snapshot
        self.settled = True
        try:
            self.snapshot = await ctx.limiter.reconcile(
                self.lease, prompt_tokens, completion_tokens, cost_usd
            )
        except Exception as exc:
            log_event(
                logger,
                logging.WARNING,
                "limiter_reconcile_failed",
                error=type(exc).__name__,
            )
            self.snapshot = self.lease.snapshot
        return self.snapshot


@router.post("/v1/chat/completions")
async def chat_completions(request: Request, body: ChatCompletionRequest) -> Response:
    ctx = get_state(request)
    identity = ctx.authenticator.authenticate(request.headers.get("authorization"))
    route = ctx.config.models.get(body.model)
    if route is None:
        raise ModelNotFoundError(body.model)
    payload = body.model_dump(exclude_none=True)
    limits = Limits(
        rpm=identity.rpm,
        tpm=identity.tpm,
        daily_cost_usd=identity.daily_cost_usd,
        total_cost_usd=identity.total_cost_usd,
    )
    max_tokens = body.max_tokens or body.max_completion_tokens or route.default_max_tokens
    prompt_estimate = estimate_prompt_tokens(body.messages, payload.get("tools"))
    estimated_tokens = prompt_estimate + max_tokens
    estimated_cost = route.pricing.cost_usd(prompt_estimate, max_tokens)
    if body.stream:
        return await _stream_response(
            ctx,
            identity,
            route,
            payload,
            limits,
            prompt_estimate,
            estimated_tokens,
            estimated_cost,
        )
    return await _json_response(
        ctx,
        identity,
        route,
        payload,
        limits,
        prompt_estimate,
        estimated_tokens,
        estimated_cost,
        body.temperature,
    )


async def _stream_response(
    ctx: AppState,
    identity: KeyIdentity,
    route: ModelRoute,
    payload: dict[str, Any],
    limits: Limits,
    prompt_estimate: int,
    estimated_tokens: int,
    estimated_cost: float,
) -> Response:
    model = str(payload["model"])
    lease = await _acquire(
        ctx, identity, limits, estimated_tokens, estimated_cost, model, stream=True
    )
    account = _LeaseAccount(lease)
    ctx.begin_request()
    try:
        outcome = await ctx.router.send_chat(route, payload)
    except BaseException:
        ctx.end_request()
        await account.settle(ctx, 0, 0, 0.0)
        raise

    if isinstance(outcome, ProviderRejection):
        ctx.end_request()
        snapshot = await account.settle(ctx, 0, 0, 0.0)
        status = str(outcome.status_code)
        _record_request(ctx, model, outcome.provider, status, stream=True)
        _record_upstream_duration(ctx, model, outcome.provider, status, outcome.started_at)
        return Response(
            content=outcome.body,
            status_code=outcome.status_code,
            media_type=outcome.content_type,
            headers={
                **_rate_headers(snapshot, limits),
                "X-TokenGate-Cache": "BYPASS",
                "X-TokenGate-Provider": outcome.provider,
            },
        )

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        "X-TokenGate-Cache": "BYPASS",
        "X-TokenGate-Provider": outcome.provider,
        **_rate_headers(lease.snapshot, limits),
    }
    media_type = outcome.response.headers.get("content-type", "text/event-stream")
    generator = _stream_body(ctx, outcome, account, model, prompt_estimate, route)
    return StreamingResponse(generator, media_type=media_type, headers=headers)


async def _stream_body(
    ctx: AppState,
    outcome: OpenUpstream,
    account: _LeaseAccount,
    model: str,
    prompt_estimate: int,
    route: ModelRoute,
) -> AsyncIterator[bytes]:
    tracker = SSEUsageTracker()
    status = "200"
    first_chunk = True
    try:
        async for chunk in outcome.response.aiter_bytes():
            if first_chunk:
                first_chunk = False
                ctx.metrics.ttft.labels(model=model, provider=outcome.provider).observe(
                    ctx.clock() - outcome.started_at
                )
            tracker.feed(chunk)
            yield chunk
        tracker.finish()
    except asyncio.CancelledError:
        status = "client_disconnect"
        raise
    except httpx.HTTPError:
        status = "upstream_error"
        with contextlib.suppress(Exception):
            await ctx.breakers.get(outcome.provider).record_failure()
        raise
    finally:
        with contextlib.suppress(Exception):
            await outcome.response.aclose()
        await _finalize_stream(
            ctx, outcome, account, tracker, model, prompt_estimate, route, status
        )


async def _finalize_stream(
    ctx: AppState,
    outcome: OpenUpstream,
    account: _LeaseAccount,
    tracker: SSEUsageTracker,
    model: str,
    prompt_estimate: int,
    route: ModelRoute,
    status: str,
) -> None:
    prompt_tokens = tracker.prompt_tokens(prompt_estimate)
    completion_tokens = tracker.completion_tokens()
    cost = route.pricing.cost_usd(prompt_tokens, completion_tokens)
    try:
        await account.settle(ctx, prompt_tokens, completion_tokens, cost)
        _record_tokens(ctx, model, outcome.provider, prompt_tokens, completion_tokens)
        _record_cost(ctx, account.lease.key_id, model, cost)
        _record_upstream_duration(ctx, model, outcome.provider, status, outcome.started_at)
        _record_request(ctx, model, outcome.provider, status, stream=True)
    finally:
        ctx.end_request()


async def _json_response(
    ctx: AppState,
    identity: KeyIdentity,
    route: ModelRoute,
    payload: dict[str, Any],
    limits: Limits,
    prompt_estimate: int,
    estimated_tokens: int,
    estimated_cost: float,
    temperature: float | None,
) -> Response:
    model = str(payload["model"])
    cacheable = _is_cacheable(ctx, temperature, stream=False)
    cache_key = ""
    if cacheable and ctx.cache is not None:
        params = {
            key: value
            for key, value in payload.items()
            if key not in {"model", "stream", "stream_options"}
        }
        cache_key = build_cache_key(model, payload["messages"], params)
        cached = ctx.cache.get(cache_key)
        if cached is not None:
            lease = await _acquire(ctx, identity, limits, 0, 0.0, model, stream=False)
            account = _LeaseAccount(lease)
            snapshot = await account.settle(ctx, 0, 0, 0.0)
            ctx.metrics.cache_events.labels(result="hit").inc()
            _record_request(ctx, model, cached.provider, "200", stream=False)
            return Response(
                content=cached.body,
                media_type=cached.content_type,
                headers={
                    **_rate_headers(snapshot, limits),
                    "X-TokenGate-Cache": "HIT",
                    "X-TokenGate-Provider": cached.provider,
                },
            )

    lease = await _acquire(
        ctx, identity, limits, estimated_tokens, estimated_cost, model, stream=False
    )
    account = _LeaseAccount(lease)
    ctx.begin_request()
    try:
        if cacheable:
            ctx.metrics.cache_events.labels(result="miss").inc()
            result, leader = await _coalesced(
                ctx, cache_key, route, payload, account, model, prompt_estimate
            )
            if leader:
                snapshot = account.snapshot if account.snapshot is not None else lease.snapshot
            else:
                ctx.metrics.cache_events.labels(result="coalesced").inc()
                snapshot = await account.settle(ctx, 0, 0, 0.0)
            cache_header = "MISS"
        else:
            result = await _call_upstream(ctx, route, payload, model)
            snapshot = await _settle_result(
                ctx, account, result, route, model, prompt_estimate
            )
            cache_header = "BYPASS"
        _record_request(
            ctx, model, result.provider, str(result.status_code), stream=False
        )
    finally:
        ctx.end_request()

    return Response(
        content=result.body,
        status_code=result.status_code,
        media_type=result.content_type,
        headers={
            **_rate_headers(snapshot, limits),
            "X-TokenGate-Cache": cache_header,
            "X-TokenGate-Provider": result.provider,
        },
    )


async def _coalesced(
    ctx: AppState,
    cache_key: str,
    route: ModelRoute,
    payload: dict[str, Any],
    account: _LeaseAccount,
    model: str,
    prompt_estimate: int,
) -> tuple[CompletionResult, bool]:
    produce_started = False

    async def produce() -> CompletionResult:
        nonlocal produce_started
        produce_started = True
        try:
            result = await _call_upstream(ctx, route, payload, model)
        except BaseException:
            await account.settle(ctx, 0, 0, 0.0)
            raise
        await _settle_result(ctx, account, result, route, model, prompt_estimate)
        if result.status_code == 200 and ctx.cache is not None:
            ctx.cache.set(
                cache_key,
                status_code=result.status_code,
                body=result.body,
                content_type=result.content_type,
                provider=result.provider,
            )
        return result

    try:
        return await ctx.singleflight.do(cache_key, produce)
    except BaseException:
        if not produce_started:
            await account.settle(ctx, 0, 0, 0.0)
        raise


async def _settle_result(
    ctx: AppState,
    account: _LeaseAccount,
    result: CompletionResult,
    route: ModelRoute,
    model: str,
    prompt_estimate: int,
) -> Snapshot:
    if result.status_code != 200:
        return await account.settle(ctx, 0, 0, 0.0)
    prompt_tokens, completion_tokens = _usage_from_body(result.body, prompt_estimate)
    cost = route.pricing.cost_usd(prompt_tokens, completion_tokens)
    snapshot = await account.settle(ctx, prompt_tokens, completion_tokens, cost)
    _record_tokens(ctx, model, result.provider, prompt_tokens, completion_tokens)
    _record_cost(ctx, account.lease.key_id, model, cost)
    return snapshot


async def _call_upstream(
    ctx: AppState,
    route: ModelRoute,
    payload: dict[str, Any],
    model: str,
) -> CompletionResult:
    outcome = await ctx.router.send_chat(route, payload)
    if isinstance(outcome, ProviderRejection):
        _record_upstream_duration(
            ctx, model, outcome.provider, str(outcome.status_code), outcome.started_at
        )
        return CompletionResult(
            status_code=outcome.status_code,
            body=outcome.body,
            content_type=outcome.content_type,
            provider=outcome.provider,
        )
    response = outcome.response
    try:
        await response.aread()
        body = response.content
        content_type = response.headers.get("content-type", "application/json")
    finally:
        with contextlib.suppress(Exception):
            await response.aclose()
    _record_upstream_duration(ctx, model, outcome.provider, "200", outcome.started_at)
    return CompletionResult(
        status_code=200,
        body=body,
        content_type=content_type,
        provider=outcome.provider,
    )


async def _acquire(
    ctx: AppState,
    identity: KeyIdentity,
    limits: Limits,
    estimated_tokens: int,
    estimated_cost: float,
    model: str,
    *,
    stream: bool,
) -> Lease:
    try:
        return await ctx.limiter.acquire(
            identity.id, limits, estimated_tokens, estimated_cost
        )
    except RateLimitExceeded as exc:
        ctx.metrics.rate_limited.labels(key_id=exc.key_id, reason=exc.reason).inc()
        _record_request(ctx, model, "", "429", stream=stream)
        raise


def _is_cacheable(ctx: AppState, temperature: float | None, *, stream: bool) -> bool:
    if ctx.cache is None or stream:
        return False
    return temperature is not None and float(temperature) == 0.0


def _usage_from_body(body: bytes, fallback_prompt: int) -> tuple[int, int]:
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return fallback_prompt, 0
    if not isinstance(data, Mapping):
        return fallback_prompt, 0
    parsed = extract_usage(data.get("usage"))
    if parsed is not None:
        return parsed
    return fallback_prompt, estimate_completion_tokens_from_choices(data.get("choices"))


def _rate_headers(snapshot: Snapshot, limits: Limits) -> dict[str, str]:
    return {
        "X-RateLimit-Limit-Requests": str(limits.rpm),
        "X-RateLimit-Limit-Tokens": str(limits.tpm),
        "X-RateLimit-Remaining-Requests": str(max(0, snapshot.remaining_requests)),
        "X-RateLimit-Remaining-Tokens": str(max(0, snapshot.remaining_tokens)),
    }


def _record_request(
    ctx: AppState, model: str, provider: str, status: str, *, stream: bool
) -> None:
    ctx.metrics.requests.labels(
        model=model,
        provider=provider,
        status=status,
        stream="true" if stream else "false",
    ).inc()


def _record_tokens(
    ctx: AppState, model: str, provider: str, prompt_tokens: int, completion_tokens: int
) -> None:
    if prompt_tokens > 0:
        ctx.metrics.tokens.labels(model=model, provider=provider, type="prompt").inc(
            prompt_tokens
        )
    if completion_tokens > 0:
        ctx.metrics.tokens.labels(model=model, provider=provider, type="completion").inc(
            completion_tokens
        )


def _record_cost(ctx: AppState, key_id: str, model: str, cost_usd: float) -> None:
    if cost_usd > 0:
        ctx.metrics.cost.labels(key_id=key_id, model=model).inc(cost_usd)


def _record_upstream_duration(
    ctx: AppState, model: str, provider: str, status: str, started_at: float
) -> None:
    ctx.metrics.upstream_duration.labels(
        model=model, provider=provider, status=status
    ).observe(ctx.clock() - started_at)
