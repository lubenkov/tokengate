from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable, Coroutine, Sequence
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI

from tokengate.app import create_app
from tokengate.config import Config
from tokengate.limiter.base import Lease, Limits, RateLimiter, Snapshot
from tokengate.limiter.memory import MemoryRateLimiter

AUTH_HEADERS = {"Authorization": "Bearer sk-client-1"}
SECOND_KEY_HEADERS = {"Authorization": "Bearer sk-client-2"}

Handler = (
    Callable[[httpx.Request], httpx.Response]
    | Callable[[httpx.Request], Coroutine[Any, Any, httpx.Response]]
)


class ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks: Sequence[bytes], delay: float = 0.0) -> None:
        self.chunks = list(chunks)
        self.delay = delay
        self.closed = False
        self.sent = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            if self.delay:
                await asyncio.sleep(self.delay)
            self.sent += 1
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


class RecordingLimiter:
    def __init__(self, inner: RateLimiter | None = None) -> None:
        self.inner: RateLimiter = inner if inner is not None else MemoryRateLimiter()
        self.acquires: list[tuple[str, int, float]] = []
        self.reconciles: list[tuple[str, int, int, float]] = []

    async def acquire(
        self,
        key_id: str,
        limits: Limits,
        estimated_tokens: int,
        estimated_cost_usd: float,
    ) -> Lease:
        lease = await self.inner.acquire(key_id, limits, estimated_tokens, estimated_cost_usd)
        self.acquires.append((key_id, estimated_tokens, estimated_cost_usd))
        return lease

    async def reconcile(
        self,
        lease: Lease,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> Snapshot:
        self.reconciles.append((lease.key_id, prompt_tokens, completion_tokens, cost_usd))
        return await self.inner.reconcile(lease, prompt_tokens, completion_tokens, cost_usd)

    async def ping(self) -> bool:
        return await self.inner.ping()

    async def close(self) -> None:
        await self.inner.close()


class FailingPingLimiter(RecordingLimiter):
    async def ping(self) -> bool:
        return False


def default_config_dict() -> dict[str, Any]:
    return {
        "server": {"shutdown_timeout_seconds": 2},
        "keys": [
            {"id": "alpha", "key": "sk-client-1", "rpm": 100, "tpm": 100_000},
            {"id": "beta", "key": "sk-client-2", "rpm": 100, "tpm": 100_000},
        ],
        "providers": [
            {"name": "primary", "base_url": "http://primary.local", "api_key": "sk-primary"},
            {"name": "backup", "base_url": "http://backup.local", "api_key": "sk-backup"},
        ],
        "models": {
            "test-model": {
                "providers": ["primary", "backup"],
                "owned_by": "test",
                "default_max_tokens": 64,
                "pricing": {"input_per_1m": 1.0, "output_per_1m": 2.0},
            }
        },
    }


def make_config(**overrides: Any) -> Config:
    data = default_config_dict()
    data.update(overrides)
    return Config.model_validate(data)


def completion_payload(prompt_tokens: int = 10, completion_tokens: int = 5) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def sse_chunks(
    deltas: Sequence[str] = ("hello", " world"),
    usage: tuple[int, int] | None = None,
) -> list[bytes]:
    chunks: list[bytes] = []
    for delta in deltas:
        event = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": delta}}],
        }
        chunks.append(b"data: " + json.dumps(event).encode("utf-8") + b"\n\n")
    if usage is not None:
        prompt, completion = usage
        usage_event: dict[str, Any] = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "choices": [],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
        }
        chunks.append(b"data: " + json.dumps(usage_event).encode("utf-8") + b"\n\n")
    chunks.append(b"data: [DONE]\n\n")
    return chunks


def build_app(
    handler: Handler,
    *,
    config: Config | None = None,
    limiter: RateLimiter | None = None,
    clock: Callable[[], float] | None = None,
) -> FastAPI:
    cfg = config if config is not None else make_config()
    return create_app(
        cfg,
        transport=httpx.MockTransport(handler),
        limiter=limiter,
        clock=clock if clock is not None else time.monotonic,
    )


@asynccontextmanager
async def gateway_client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client

