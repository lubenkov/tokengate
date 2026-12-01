from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from tests.helpers import (
    AUTH_HEADERS,
    SECOND_KEY_HEADERS,
    RecordingLimiter,
    build_app,
    completion_payload,
    gateway_client,
    sse_chunks,
)
from tokengate.resilience.cache import TTLCache

REQUEST_BODY: dict[str, Any] = {
    "model": "test-model",
    "messages": [{"role": "user", "content": "hello"}],
    "temperature": 0,
}


class FixedStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        return None


def _counting_handler(calls: list[str]) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(200, json=completion_payload())

    return handler


async def test_cache_hit_avoids_second_upstream_call() -> None:
    calls: list[str] = []
    app = build_app(_counting_handler(calls))
    async with gateway_client(app) as client:
        first = await client.post("/v1/chat/completions", json=REQUEST_BODY, headers=AUTH_HEADERS)
        second = await client.post("/v1/chat/completions", json=REQUEST_BODY, headers=AUTH_HEADERS)
    assert first.headers["X-TokenGate-Cache"] == "MISS"
    assert second.headers["X-TokenGate-Cache"] == "HIT"
    assert len(calls) == 1


async def test_cache_is_shared_across_virtual_keys() -> None:
    calls: list[str] = []
    app = build_app(_counting_handler(calls))
    async with gateway_client(app) as client:
        first = await client.post("/v1/chat/completions", json=REQUEST_BODY, headers=AUTH_HEADERS)
        second = await client.post(
            "/v1/chat/completions", json=REQUEST_BODY, headers=SECOND_KEY_HEADERS
        )
    assert first.headers["X-TokenGate-Cache"] == "MISS"
    assert second.headers["X-TokenGate-Cache"] == "HIT"
    assert len(calls) == 1


async def test_temperature_bypasses_cache() -> None:
    calls: list[str] = []
    app = build_app(_counting_handler(calls))
    body = {**REQUEST_BODY, "temperature": 0.7}
    async with gateway_client(app) as client:
        first = await client.post("/v1/chat/completions", json=body, headers=AUTH_HEADERS)
        second = await client.post("/v1/chat/completions", json=body, headers=AUTH_HEADERS)
    assert first.headers["X-TokenGate-Cache"] == "BYPASS"
    assert second.headers["X-TokenGate-Cache"] == "BYPASS"
    assert len(calls) == 2


async def test_streaming_bypasses_cache() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(
            200,
            stream=FixedStream(sse_chunks()),
            headers={"content-type": "text/event-stream"},
        )

    app = build_app(handler)
    async with gateway_client(app) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={**REQUEST_BODY, "stream": True},
            headers=AUTH_HEADERS,
        )
    assert response.status_code == 200
    assert response.headers["X-TokenGate-Cache"] == "BYPASS"
    assert len(calls) == 1


async def test_concurrent_identical_requests_are_coalesced() -> None:
    calls = 0
    limiter = RecordingLimiter()

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.1)
        return httpx.Response(200, json=completion_payload())

    app = build_app(slow_handler, limiter=limiter)
    async with gateway_client(app) as client:
        responses = await asyncio.gather(
            *(
                client.post("/v1/chat/completions", json=REQUEST_BODY, headers=AUTH_HEADERS)
                for _ in range(20)
            )
        )
        metrics = app.state.ctx.metrics.render().decode()
    assert calls == 1
    assert all(response.status_code == 200 for response in responses)
    assert 'tokengate_cache_events_total{result="coalesced"} 19.0' in metrics


def test_ttl_cache_expires_and_evicts() -> None:
    now = [0.0]
    cache = TTLCache(max_entries=2, ttl_seconds=10, clock=lambda: now[0])
    cache.set("a", status_code=200, body=b"a", content_type="application/json", provider="p")
    assert cache.get("a") is not None
    now[0] = 11.0
    assert cache.get("a") is None
    cache.set("b", status_code=200, body=b"b", content_type="application/json", provider="p")
    cache.set("c", status_code=200, body=b"c", content_type="application/json", provider="p")
    cache.set("d", status_code=200, body=b"d", content_type="application/json", provider="p")
    assert len(cache) == 2
    assert cache.get("b") is None
    assert cache.get("d") is not None


async def test_leader_cancellation_still_charges_tokens_once() -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        started.set()
        await release.wait()
        return httpx.Response(200, json=completion_payload())

    limiter = RecordingLimiter()
    app = build_app(slow_handler, limiter=limiter)
    async with gateway_client(app) as client:
        leader = asyncio.create_task(
            client.post("/v1/chat/completions", json=REQUEST_BODY, headers=AUTH_HEADERS)
        )
        await started.wait()
        follower = asyncio.create_task(
            client.post("/v1/chat/completions", json=REQUEST_BODY, headers=AUTH_HEADERS)
        )
        await asyncio.sleep(0.05)
        leader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await leader
        release.set()
        response = await follower
    assert response.status_code == 200
    charged = [entry for entry in limiter.reconciles if entry[1] + entry[2] > 0]
    assert len(charged) == 1
    assert charged[0][1] == 10
    assert charged[0][2] == 5
    assert charged[0][3] == pytest.approx(20e-6)
