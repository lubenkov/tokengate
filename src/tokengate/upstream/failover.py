from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import httpx

from tokengate.config import Config, ModelRoute, ProviderConfig
from tokengate.errors import UpstreamUnavailableError
from tokengate.resilience.circuit_breaker import BreakerRegistry
from tokengate.upstream.sse import merge_stream_options

__all__ = [
    "OpenUpstream",
    "ProviderRejection",
    "UpstreamOutcome",
    "UpstreamRouter",
]

CHAT_COMPLETIONS_PATH = "/v1/chat/completions"
RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class OpenUpstream:
    provider: str
    response: httpx.Response
    started_at: float
    headers_at: float


@dataclass(frozen=True, slots=True)
class ProviderRejection:
    provider: str
    status_code: int
    body: bytes
    content_type: str
    started_at: float
    headers_at: float


UpstreamOutcome = OpenUpstream | ProviderRejection


class UpstreamRouter:
    """Routes chat completions across providers with pre-first-byte failover."""

    def __init__(
        self,
        config: Config,
        client: httpx.AsyncClient,
        breakers: BreakerRegistry,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._client = client
        self._breakers = breakers
        self._clock = clock

    async def send_chat(
        self, route: ModelRoute, payload: Mapping[str, Any]
    ) -> UpstreamOutcome:
        failures: list[str] = []
        skipped: list[str] = []
        stream = payload.get("stream") is True
        for provider_name in route.providers:
            provider = self._config.provider(provider_name)
            breaker = self._breakers.get(provider_name)
            if not await breaker.allow():
                skipped.append(provider_name)
                continue
            try:
                request = self._build_request(provider, payload, stream)
                started_at = self._clock()
                response = await self._client.send(request, stream=True)
            except asyncio.CancelledError:
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                await breaker.record_failure()
                failures.append(f"{provider_name}: {type(exc).__name__}")
                continue
            headers_at = self._clock()

            if response.status_code == 200:
                await breaker.record_success()
                return OpenUpstream(
                    provider=provider_name,
                    response=response,
                    started_at=started_at,
                    headers_at=headers_at,
                )

            if response.status_code in RETRYABLE_STATUS:
                try:
                    await self._read_capped(response, provider.max_error_body_bytes)
                except (httpx.TimeoutException, httpx.TransportError):
                    pass
                finally:
                    await self._close(response)
                await breaker.record_failure()
                failures.append(f"{provider_name}: HTTP {response.status_code}")
                continue

            try:
                body = await self._read_capped(response, provider.max_error_body_bytes)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                await self._close(response)
                await breaker.record_failure()
                failures.append(
                    f"{provider_name}: {type(exc).__name__} while reading error body"
                )
                continue
            content_type = response.headers.get("content-type", "application/json")
            await self._close(response)
            await breaker.record_success()
            return ProviderRejection(
                provider=provider_name,
                status_code=response.status_code,
                body=body,
                content_type=content_type,
                started_at=started_at,
                headers_at=headers_at,
            )

        if not failures and skipped:
            raise UpstreamUnavailableError(
                "All upstream providers are temporarily unavailable; retry later"
            )
        details = failures + [f"{name}: circuit open" for name in skipped]
        raise UpstreamUnavailableError(
            "All upstream providers failed: " + ", ".join(details)
        )

    def _build_request(
        self, provider: ProviderConfig, payload: Mapping[str, Any], stream: bool
    ) -> httpx.Request:
        body: Mapping[str, Any] = payload
        if stream and provider.inject_stream_options:
            body = merge_stream_options(payload)
        headers = {
            "Authorization": f"Bearer {provider.api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        for name, value in provider.headers.items():
            headers[name] = value.get_secret_value()
        kwargs: dict[str, Any] = {}
        if provider.timeout_seconds is not None:
            kwargs["timeout"] = httpx.Timeout(provider.timeout_seconds)
        return self._client.build_request(
            "POST",
            f"{provider.base_url}{CHAT_COMPLETIONS_PATH}",
            json=body,
            headers=headers,
            **kwargs,
        )

    @staticmethod
    async def _close(response: httpx.Response) -> None:
        with contextlib.suppress(Exception):
            await response.aclose()

    @staticmethod
    async def _read_capped(response: httpx.Response, limit: int) -> bytes:
        buffer = bytearray()
        async for chunk in response.aiter_bytes():
            remaining = limit - len(buffer)
            if remaining <= 0:
                break
            buffer.extend(chunk[:remaining])
            if len(buffer) >= limit:
                break
        return bytes(buffer)
