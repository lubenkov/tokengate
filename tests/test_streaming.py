from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from tests.helpers import (
    AUTH_HEADERS,
    RecordingLimiter,
    build_app,
    gateway_client,
    sse_chunks,
)

REQUEST = {"model": "test-model", "messages": [{"role": "user", "content": "hello"}]}


class SlowStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False
        self.sent = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.sent += 1
        yield b'data: {"choices":[{"delta":{"content":"first chunk"}}]}\n\n'
        await asyncio.sleep(1.0)
        self.sent += 1
        yield b'data: {"choices":[{"delta":{"content":"late"}}]}\n\n'

    async def aclose(self) -> None:
        self.closed = True


def _sse_app(chunks: list[bytes], limiter: RecordingLimiter | None = None) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_FixedStream(chunks),
            headers={"content-type": "text/event-stream"},
        )

    return build_app(handler, limiter=limiter)


class _FixedStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        return None


async def test_stream_passes_bytes_through_unchanged() -> None:
    chunks = sse_chunks(("a", "b", "c"), usage=(7, 3))
    app = _sse_app(chunks)
    async with gateway_client(app) as client:
        response = await client.post(
            "/v1/chat/completions", json={**REQUEST, "stream": True}, headers=AUTH_HEADERS
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.content == b"".join(chunks)


async def test_stream_usage_is_reconciled() -> None:
    limiter = RecordingLimiter()
    chunks = sse_chunks(("hello", " world"), usage=(11, 3))
    app = _sse_app(chunks, limiter)
    async with gateway_client(app) as client:
        response = await client.post(
            "/v1/chat/completions", json={**REQUEST, "stream": True}, headers=AUTH_HEADERS
        )
    assert response.status_code == 200
    assert limiter.reconciles
    _, prompt_tokens, completion_tokens, cost = limiter.reconciles[0]
    assert (prompt_tokens, completion_tokens) == (11, 3)
    assert cost == pytest.approx(17e-6)


async def test_stream_without_usage_uses_fallback_estimate() -> None:
    limiter = RecordingLimiter()
    chunks = sse_chunks(("abcdefgh", "ijkl"), usage=None)
    app = _sse_app(chunks, limiter)
    async with gateway_client(app) as client:
        response = await client.post(
            "/v1/chat/completions", json={**REQUEST, "stream": True}, headers=AUTH_HEADERS
        )
    assert response.status_code == 200
    _, prompt_tokens, completion_tokens, _ = limiter.reconciles[0]
    assert prompt_tokens > 0
    assert completion_tokens == 3


async def test_client_disconnect_closes_upstream_and_refunds() -> None:
    stream = SlowStream()
    limiter = RecordingLimiter()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=stream,
            headers={"content-type": "text/event-stream"},
        )

    app = build_app(handler, limiter=limiter)
    async with app.router.lifespan_context(app):
        await _drive_disconnect(app, {**REQUEST, "stream": True})
        assert stream.closed
        assert len(limiter.reconciles) == 1
        _, prompt_tokens, completion_tokens, _ = limiter.reconciles[0]
        assert prompt_tokens > 0
        assert 0 < completion_tokens < 64
        assert app.state.ctx.inflight == 0
        metrics = app.state.ctx.metrics.render().decode()
        expected = (
            'tokengate_requests_total{model="test-model",provider="primary",'
            'status="client_disconnect",stream="true"} 1.0'
        )
        assert expected in metrics


async def _drive_disconnect(app: Any, body: dict[str, Any]) -> None:
    payload = json.dumps(body).encode("utf-8")
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "root_path": "",
        "scheme": "http",
        "headers": [
            (b"authorization", b"Bearer sk-client-1"),
            (b"content-type", b"application/json"),
            (b"host", b"test"),
        ],
        "client": ("127.0.0.1", 1234),
        "server": ("test", 80),
    }
    request_sent = False
    disconnected = asyncio.Event()

    async def receive() -> dict[str, Any]:
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.body" and message.get("body"):
            disconnected.set()

    task = asyncio.create_task(app(scope, receive, send))
    await asyncio.wait_for(task, timeout=5.0)
