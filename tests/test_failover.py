from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from tests.helpers import (
    AUTH_HEADERS,
    build_app,
    completion_payload,
    gateway_client,
    make_config,
    sse_chunks,
)
from tokengate.resilience.circuit_breaker import BreakerRegistry
from tokengate.upstream.failover import OpenUpstream, UpstreamRouter


class FixedStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


REQUEST = {"model": "test-model", "messages": [{"role": "user", "content": "hello"}]}


def _recording_calls(calls: list[str]) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "primary.local":
            return httpx.Response(503, json={"error": {"message": "busy"}})
        return httpx.Response(200, json=completion_payload())

    return handler


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
async def test_non_stream_failover_on_retryable_status(status: int) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "primary.local":
            return httpx.Response(status, json={"error": {"message": "unavailable"}})
        return httpx.Response(200, json=completion_payload())

    app = build_app(handler)
    async with gateway_client(app) as client:
        response = await client.post("/v1/chat/completions", json=REQUEST, headers=AUTH_HEADERS)
    assert response.status_code == 200
    assert response.headers["X-TokenGate-Provider"] == "backup"
    assert calls == ["primary.local", "backup.local"]


async def test_non_stream_failover_on_connect_timeout() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "primary.local":
            raise httpx.ConnectTimeout("connect timeout", request=request)
        return httpx.Response(200, json=completion_payload())

    app = build_app(handler)
    async with gateway_client(app) as client:
        response = await client.post("/v1/chat/completions", json=REQUEST, headers=AUTH_HEADERS)
    assert response.status_code == 200
    assert calls == ["primary.local", "backup.local"]


async def test_client_error_is_not_retried() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    app = build_app(handler)
    async with gateway_client(app) as client:
        response = await client.post("/v1/chat/completions", json=REQUEST, headers=AUTH_HEADERS)
    assert response.status_code == 400
    assert response.json() == {"error": {"message": "bad request"}}
    assert calls == ["primary.local"]


async def test_all_providers_failing_returns_502() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(500, json={"error": {"message": "down"}})

    app = build_app(handler)
    async with gateway_client(app) as client:
        response = await client.post("/v1/chat/completions", json=REQUEST, headers=AUTH_HEADERS)
    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "upstream_unavailable"
    assert calls == ["primary.local", "backup.local"]
    assert "sk-" not in json.dumps(response.json())


async def test_streaming_failover_preserves_bytes() -> None:
    calls: list[str] = []
    chunks = sse_chunks(usage=(4, 2))

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "primary.local":
            return httpx.Response(503, json={"error": {"message": "busy"}})
        return httpx.Response(
            200,
            stream=FixedStream(chunks),
            headers={"content-type": "text/event-stream"},
        )

    app = build_app(handler)
    async with gateway_client(app) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={**REQUEST, "stream": True},
            headers=AUTH_HEADERS,
        )
    assert response.status_code == 200
    assert response.headers["X-TokenGate-Provider"] == "backup"
    assert response.content == b"".join(chunks)
    assert calls == ["primary.local", "backup.local"]


class FailingBodyStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'{"error":'
        raise httpx.ReadError("connection reset while reading error body")

    async def aclose(self) -> None:
        self.closed = True


async def test_error_body_read_failure_fails_over_and_closes() -> None:
    calls: list[str] = []
    primary_stream = FailingBodyStream()

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "primary.local":
            return httpx.Response(503, stream=primary_stream)
        return httpx.Response(200, json=completion_payload())

    app = build_app(handler)
    async with gateway_client(app) as client:
        response = await client.post("/v1/chat/completions", json=REQUEST, headers=AUTH_HEADERS)
    assert response.status_code == 200
    assert response.headers["X-TokenGate-Provider"] == "backup"
    assert primary_stream.closed is True
    assert calls == ["primary.local", "backup.local"]


async def test_stream_options_injected_once() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        assert request.headers["authorization"] == "Bearer sk-primary"
        return httpx.Response(200, json=completion_payload())

    config = make_config()
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        router = UpstreamRouter(config, client, BreakerRegistry(config.circuit_breaker))
        outcome = await router.send_chat(
            config.models["test-model"], {**REQUEST, "stream": True}
        )
        assert isinstance(outcome, OpenUpstream)
        await outcome.response.aclose()
    finally:
        await client.aclose()
    assert captured[0]["stream_options"] == {"include_usage": True}


async def test_stream_options_respected_when_present() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json=completion_payload())

    config = make_config()
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        router = UpstreamRouter(config, client, BreakerRegistry(config.circuit_breaker))
        outcome = await router.send_chat(
            config.models["test-model"],
            {**REQUEST, "stream": True, "stream_options": {"include_usage": False}},
        )
        assert isinstance(outcome, OpenUpstream)
        await outcome.response.aclose()
    finally:
        await client.aclose()
    assert captured[0]["stream_options"] == {"include_usage": False}


async def test_stream_options_not_injected_for_non_stream() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json=completion_payload())

    config = make_config()
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        router = UpstreamRouter(config, client, BreakerRegistry(config.circuit_breaker))
        outcome = await router.send_chat(config.models["test-model"], REQUEST)
        assert isinstance(outcome, OpenUpstream)
        await outcome.response.aclose()
    finally:
        await client.aclose()
    assert "stream_options" not in captured[0]


async def test_open_breaker_skips_provider() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "primary.local":
            return httpx.Response(503, json={"error": {"message": "busy"}})
        return httpx.Response(200, json=completion_payload())

    config = make_config(
        circuit_breaker={
            "failure_threshold": 1,
            "cooldown_seconds": 60,
            "failure_ratio": 1.0,
            "min_requests": 1,
            "window_seconds": 30,
        }
    )
    app = build_app(handler, config=config)
    async with gateway_client(app) as client:
        first = await client.post("/v1/chat/completions", json=REQUEST, headers=AUTH_HEADERS)
        second = await client.post("/v1/chat/completions", json=REQUEST, headers=AUTH_HEADERS)
    assert first.status_code == 200
    assert second.status_code == 200
    assert calls == ["primary.local", "backup.local", "backup.local"]
