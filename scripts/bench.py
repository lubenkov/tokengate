from __future__ import annotations

import asyncio
import ctypes
import gc
import json
import os
import platform
import socket
import statistics
import sys
import threading
import time
import tracemalloc
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from tokengate.app import create_app
from tokengate.config import Config

MOCK_TTFT_SECONDS = 0.02
MOCK_CHUNKS = 8
MOCK_CHUNK_INTERVAL = 0.005
CONCURRENCY = 16
LOAD_SECONDS = 3.0
TTFT_SAMPLES = 50
DISCONNECT_CLIENTS = 50
LAG_SAMPLE_SECONDS = 0.01
AUTH_HEADERS = {"Authorization": "Bearer sk-bench-key"}
MODEL = "bench-model"


@dataclass
class ServerHandle:
    port: int
    server: uvicorn.Server | None = None
    thread: threading.Thread | None = None
    monitor: LagMonitor | None = None


@dataclass
class LagMonitor:
    interval: float = 0.01
    samples: list[float] = field(default_factory=list)
    _loop: asyncio.AbstractEventLoop | None = None
    _handle: asyncio.TimerHandle | None = None
    _expected: float = 0.0

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._expected = time.perf_counter() + self.interval
        self._handle = loop.call_later(self.interval, self._tick)

    def _tick(self) -> None:
        loop = self._loop
        if loop is None:
            return
        now = time.perf_counter()
        self.samples.append(max(0.0, (now - self._expected) * 1000.0))
        self._expected += self.interval
        delay = max(0.0, self._expected - now)
        self._handle = loop.call_later(delay, self._tick)

    def stop(self) -> None:
        if self._handle is not None:
            self._handle.cancel()
            self._handle = None


def enable_high_resolution_timer() -> None:
    if sys.platform == "win32":
        ctypes.windll.winmm.timeBeginPeriod(1)


def disable_high_resolution_timer() -> None:
    if sys.platform == "win32":
        ctypes.windll.winmm.timeEndPeriod(1)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def create_mock_app() -> FastAPI:
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def completions(request: Request) -> Response:
        body = await request.json()
        if body.get("stream"):
            return StreamingResponse(
                _mock_stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache"},
            )
        await asyncio.sleep(MOCK_TTFT_SECONDS)
        return JSONResponse(
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "model": body.get("model", MODEL),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
            }
        )

    return app


async def _mock_stream() -> AsyncIterator[bytes]:
    await asyncio.sleep(MOCK_TTFT_SECONDS)
    for index in range(MOCK_CHUNKS):
        event = {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": f"token-{index}"}}],
        }
        yield b"data: " + json.dumps(event).encode("utf-8") + b"\n\n"
        if index < MOCK_CHUNKS - 1:
            await asyncio.sleep(MOCK_CHUNK_INTERVAL)
    usage = {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "choices": [],
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": MOCK_CHUNKS,
            "total_tokens": 12 + MOCK_CHUNKS,
        },
    }
    yield b"data: " + json.dumps(usage).encode("utf-8") + b"\n\n"
    yield b"data: [DONE]\n\n"


def _run_server(app: FastAPI, handle: ServerHandle, monitor: LagMonitor | None) -> None:
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=handle.port,
        log_level="error",
        access_log=False,
        lifespan="on",
        loop="asyncio",
    )
    server = uvicorn.Server(config)
    handle.server = server

    async def serve() -> None:
        if monitor is not None:
            monitor.start(asyncio.get_running_loop())
        try:
            await server.serve()
        finally:
            if monitor is not None:
                monitor.stop()

    asyncio.run(serve())


def start_server(
    app: FastAPI, *, port: int | None = None, monitor: LagMonitor | None = None
) -> ServerHandle:
    handle = ServerHandle(
        port=port if port is not None else _free_port(), monitor=monitor
    )
    handle.thread = threading.Thread(
        target=_run_server, args=(app, handle, monitor), daemon=True
    )
    handle.thread.start()
    return handle


async def wait_ready(port: int, timeout_seconds: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            _reader, writer = await asyncio.open_connection("127.0.0.1", port)
        except OSError:
            await asyncio.sleep(0.05)
            continue
        writer.close()
        await writer.wait_closed()
        return
    raise RuntimeError(f"server on port {port} did not start")


def stop_server(handle: ServerHandle) -> None:
    if handle.server is not None:
        handle.server.should_exit = True
    if handle.thread is not None:
        handle.thread.join(timeout=15)


def build_gateway_config(mock_port: int, gateway_port: int) -> Config:
    return Config.model_validate(
        {
            "server": {
                "host": "127.0.0.1",
                "port": gateway_port,
                "shutdown_timeout_seconds": 5,
                "timeouts": {"connect": 5, "read": 60, "write": 30, "pool": 5},
                "pool": {"max_connections": 200, "max_keepalive_connections": 100},
            },
            "storage": {"backend": "memory"},
            "cache": {"enabled": False},
            "logging": {"level": "WARNING", "format": "json"},
            "keys": [
                {"id": "bench", "key": "sk-bench-key", "rpm": 1_000_000, "tpm": 10_000_000_000}
            ],
            "providers": [
                {
                    "name": "mock",
                    "base_url": f"http://127.0.0.1:{mock_port}",
                    "api_key": "sk-mock-upstream",
                }
            ],
            "models": {
                MODEL: {
                    "providers": ["mock"],
                    "owned_by": "bench",
                    "default_max_tokens": 32,
                    "pricing": {"input_per_1m": 0.0, "output_per_1m": 0.0},
                }
            },
        }
    )


def payload(stream: bool) -> dict[str, Any]:
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": "benchmark request"}],
        "stream": stream,
        "max_tokens": 32,
        "temperature": 1,
    }


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[rank]


def distribution(values: list[float]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values),
        "mean": statistics.fmean(values),
    }


async def _time_to_first_byte(
    client: httpx.AsyncClient, url: str
) -> float | None:
    started = time.perf_counter()
    async with client.stream("POST", url, json=payload(True), headers=AUTH_HEADERS) as response:
        if response.status_code != 200:
            return None
        async for chunk in response.aiter_bytes():
            if chunk:
                return (time.perf_counter() - started) * 1000.0
    return None


async def measure_ttft_overhead(
    client: httpx.AsyncClient, direct_url: str, gateway_url: str, samples: int
) -> tuple[list[float], list[float], list[float], int]:
    direct: list[float] = []
    gateway: list[float] = []
    overhead: list[float] = []
    attempts = 0
    while len(direct) < samples and attempts < samples * 4:
        attempts += 1
        direct_value = await _time_to_first_byte(client, direct_url)
        gateway_value = await _time_to_first_byte(client, gateway_url)
        if direct_value is None or gateway_value is None:
            continue
        direct.append(direct_value)
        gateway.append(gateway_value)
        overhead.append(gateway_value - direct_value)
    return direct, gateway, overhead, attempts


async def run_load(
    client: httpx.AsyncClient,
    url: str,
    stream: bool,
    concurrency: int,
    duration: float,
) -> dict[str, float]:
    deadline = time.perf_counter() + duration
    requests = 0
    chunks = 0
    errors = 0
    lock = asyncio.Lock()

    async def worker() -> None:
        nonlocal requests, chunks, errors
        while time.perf_counter() < deadline:
            try:
                if stream:
                    async with client.stream(
                        "POST", url, json=payload(True), headers=AUTH_HEADERS
                    ) as response:
                        if response.status_code != 200:
                            async with lock:
                                errors += 1
                            continue
                        async for chunk in response.aiter_bytes():
                            chunks += chunk.count(b"data: ")
                else:
                    response = await client.post(
                        url, json=payload(False), headers=AUTH_HEADERS
                    )
                    if response.status_code != 200:
                        async with lock:
                            errors += 1
                        continue
                async with lock:
                    requests += 1
            except httpx.HTTPError:
                async with lock:
                    errors += 1

    started = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    elapsed = time.perf_counter() - started
    return {
        "requests": float(requests),
        "chunks": float(chunks),
        "errors": float(errors),
        "elapsed_seconds": elapsed,
        "requests_per_second": requests / elapsed if elapsed else 0.0,
        "chunks_per_second": chunks / elapsed if elapsed else 0.0,
    }


async def disconnect_storm(client: httpx.AsyncClient, url: str, count: int) -> int:
    completed = 0

    async def one() -> None:
        nonlocal completed
        try:
            async with client.stream(
                "POST", url, json=payload(True), headers=AUTH_HEADERS
            ) as response:
                async for chunk in response.aiter_bytes():
                    if chunk:
                        break
            completed += 1
        except httpx.HTTPError:
            completed += 1

    await asyncio.gather(*(one() for _ in range(count)))
    return completed


def environment() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu": platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "timer_resolution_ms": 1 if sys.platform == "win32" else 0,
    }


async def benchmark() -> dict[str, Any]:
    mock_handle = start_server(create_mock_app())
    monitor = LagMonitor(interval=LAG_SAMPLE_SECONDS)
    gateway_port = _free_port()
    config = build_gateway_config(mock_handle.port, gateway_port)
    gateway_handle = start_server(create_app(config), port=gateway_port, monitor=monitor)
    gateway_url = f"http://127.0.0.1:{gateway_port}/v1/chat/completions"
    mock_url = f"http://127.0.0.1:{mock_handle.port}/v1/chat/completions"
    try:
        await wait_ready(mock_handle.port)
        await wait_ready(gateway_port)
        limits = httpx.Limits(
            max_connections=CONCURRENCY * 2, max_keepalive_connections=CONCURRENCY
        )
        async with httpx.AsyncClient(limits=limits, timeout=30.0) as client:
            await client.post(gateway_url, json=payload(False), headers=AUTH_HEADERS)
            (
                direct_ttft,
                gateway_ttft,
                overhead_ttft,
                ttft_attempts,
            ) = await measure_ttft_overhead(client, mock_url, gateway_url, TTFT_SAMPLES)
            monitor.samples.clear()
            await run_load(client, gateway_url, False, CONCURRENCY, 1.0)
            monitor.samples.clear()
            non_stream = await run_load(
                client, gateway_url, False, CONCURRENCY, LOAD_SECONDS
            )
            stream_load = await run_load(
                client, gateway_url, True, CONCURRENCY, LOAD_SECONDS
            )
            monitor.stop()
            await disconnect_storm(client, gateway_url, DISCONNECT_CLIENTS)
            await asyncio.sleep(1.0)
            gc.collect()
            tracemalloc.start(10)
            try:
                before = tracemalloc.take_snapshot()
                await run_load(client, gateway_url, True, CONCURRENCY, 1.0)
                disconnected = await disconnect_storm(
                    client, gateway_url, DISCONNECT_CLIENTS
                )
                await asyncio.sleep(1.0)
                gc.collect()
                middle = tracemalloc.take_snapshot()
                await disconnect_storm(client, gateway_url, DISCONNECT_CLIENTS)
                await asyncio.sleep(1.0)
                gc.collect()
                after = tracemalloc.take_snapshot()
                current, peak = tracemalloc.get_traced_memory()
                delta = sum(
                    stat.size_diff for stat in middle.compare_to(before, "filename")
                )
                steady_delta = sum(
                    stat.size_diff for stat in after.compare_to(middle, "filename")
                )
                growth = [
                    f"{stat.traceback.format()[-1]}: {stat.size_diff / 1024:.1f}KB"
                    for stat in after.compare_to(before, "lineno")[:5]
                ]
            finally:
                tracemalloc.stop()
    finally:
        stop_server(gateway_handle)
        stop_server(mock_handle)

    direct_stats = distribution(direct_ttft)
    gateway_stats = distribution(gateway_ttft)
    overhead = distribution(overhead_ttft)
    return {
        "environment": environment(),
        "settings": {
            "mock_ttft_ms": MOCK_TTFT_SECONDS * 1000,
            "mock_chunks": MOCK_CHUNKS,
            "mock_chunk_interval_ms": MOCK_CHUNK_INTERVAL * 1000,
            "concurrency": CONCURRENCY,
            "load_seconds": LOAD_SECONDS,
            "ttft_samples": TTFT_SAMPLES,
            "ttft_attempts": ttft_attempts,
            "disconnect_clients": DISCONNECT_CLIENTS,
        },
        "ttft_ms": {
            "direct": direct_stats,
            "gateway": gateway_stats,
            "overhead": overhead,
        },
        "throughput": {
            "non_stream": non_stream,
            "stream": stream_load,
        },
        "event_loop_lag_ms": {
            "samples": len(monitor.samples),
            **distribution(monitor.samples),
        },
        "memory": {
            "traced_peak_mb": peak / (1024 * 1024),
            "traced_current_mb": current / (1024 * 1024),
            "disconnect_storm_delta_kb": delta / 1024,
            "disconnect_storm_steady_delta_kb": steady_delta / 1024,
            "disconnect_storm_requests": disconnected,
            "top_growth": growth,
        },
    }


def print_report(result: dict[str, Any]) -> None:
    environment_info = result["environment"]
    settings = result["settings"]
    print("tokengate benchmark")
    print(
        f"environment: {environment_info['platform']} | Python {environment_info['python']}"
        f" | {environment_info['logical_cpus']} logical CPUs"
    )
    print(
        f"mock: ttft={settings['mock_ttft_ms']:.0f}ms chunks={settings['mock_chunks']}"
        f" interval={settings['mock_chunk_interval_ms']:.0f}ms"
    )
    ttft = result["ttft_ms"]
    print(
        "ttft direct:  p50={p50:.2f} p95={p95:.2f} p99={p99:.2f} ms".format(**ttft["direct"])
    )
    print(
        "ttft gateway: p50={p50:.2f} p95={p95:.2f} p99={p99:.2f} ms".format(**ttft["gateway"])
    )
    print(
        "ttft overhead: p50={p50:.2f} p95={p95:.2f} p99={p99:.2f} ms".format(**ttft["overhead"])
    )
    non_stream = result["throughput"]["non_stream"]
    print(
        f"non-stream: {non_stream['requests_per_second']:.1f} req/s"
        f" ({int(non_stream['requests'])} requests, {int(non_stream['errors'])} errors)"
    )
    stream = result["throughput"]["stream"]
    print(
        f"stream: {stream['requests_per_second']:.1f} req/s,"
        f" {stream['chunks_per_second']:.1f} chunks/s"
        f" ({int(stream['requests'])} requests, {int(stream['errors'])} errors)"
    )
    lag = result["event_loop_lag_ms"]
    print(
        f"event loop lag: p50={lag['p50']:.4f} p99={lag['p99']:.4f}"
        f" max={lag['max']:.4f} ms over {lag['samples']} samples"
    )
    memory = result["memory"]
    print(
        f"memory: peak={memory['traced_peak_mb']:.1f}MB"
        f" storm-delta={memory['disconnect_storm_delta_kb']:.1f}KB"
        f" steady-delta={memory['disconnect_storm_steady_delta_kb']:.1f}KB"
        f" ({memory['disconnect_storm_requests']} disconnects)"
    )


def main() -> None:
    enable_high_resolution_timer()
    try:
        result = asyncio.run(benchmark())
    finally:
        disable_high_resolution_timer()
    print_report(result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
