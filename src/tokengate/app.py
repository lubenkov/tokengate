from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response

from tokengate import __version__
from tokengate.api import chat, meta
from tokengate.api.middleware import RequestContextMiddleware
from tokengate.api.state import AppState
from tokengate.auth import KeyAuthenticator
from tokengate.config import Config
from tokengate.errors import GatewayError
from tokengate.limiter import build_limiter
from tokengate.limiter.base import RateLimiter
from tokengate.logging import configure_logging, get_logger, log_event
from tokengate.metrics import Metrics
from tokengate.resilience.cache import TTLCache
from tokengate.resilience.circuit_breaker import BreakerRegistry
from tokengate.resilience.singleflight import SingleFlight
from tokengate.upstream.client import build_http_client
from tokengate.upstream.failover import UpstreamRouter

__all__ = ["create_app"]

logger = get_logger("tokengate.app")


async def _drain(ctx: AppState, timeout_seconds: float) -> None:
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(ctx.idle.wait(), timeout_seconds)


def create_app(
    config: Config,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    limiter: RateLimiter | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    configure_logging(config.logging.level, config.logging.format)
    metrics = Metrics()
    breakers = BreakerRegistry(
        config.circuit_breaker,
        clock=clock,
        on_state_change=lambda provider, state: metrics.set_breaker_state(
            provider, int(state)
        ),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        client = build_http_client(config, transport=transport)
        active_limiter = limiter if limiter is not None else build_limiter(config)
        cache = (
            TTLCache(
                max_entries=config.cache.max_entries,
                ttl_seconds=config.cache.ttl_seconds,
            )
            if config.cache.enabled
            else None
        )
        ctx = AppState(
            config=config,
            client=client,
            limiter=active_limiter,
            authenticator=KeyAuthenticator(config.keys),
            router=UpstreamRouter(config, client, breakers, clock=clock),
            breakers=breakers,
            cache=cache,
            singleflight=SingleFlight(),
            metrics=metrics,
            logger=logger,
            clock=clock,
            started_at=time.time(),
        )
        app.state.ctx = ctx
        log_event(
            logger,
            logging.INFO,
            "gateway_started",
            storage=config.storage.backend,
            models=len(config.models),
            providers=len(config.providers),
        )
        try:
            yield
        finally:
            await _drain(ctx, config.server.shutdown_timeout_seconds)
            await client.aclose()
            if limiter is None:
                await active_limiter.close()
            log_event(logger, logging.INFO, "gateway_stopped")

    app = FastAPI(
        title="tokengate",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(RequestContextMiddleware)
    app.include_router(chat.router)
    app.include_router(meta.router)

    @app.exception_handler(GatewayError)
    async def _handle_gateway_error(request: Request, exc: Exception) -> Response:
        if not isinstance(exc, GatewayError):
            return JSONResponse({"error": {"message": "Internal server error"}}, status_code=500)
        log_event(
            logger,
            logging.WARNING,
            "gateway_error",
            status=exc.status_code,
            code=exc.code,
            path=request.url.path,
        )
        return exc.to_response()

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request, exc: Exception
    ) -> Response:
        detail = "Invalid request body"
        if isinstance(exc, RequestValidationError) and exc.errors():
            first = exc.errors()[0]
            location = ".".join(str(part) for part in first.get("loc", ()))
            detail = f"{location}: {first.get('msg', 'invalid value')}"
        log_event(logger, logging.WARNING, "request_validation_failed", detail=detail)
        return JSONResponse(
            {
                "error": {
                    "message": detail,
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "invalid_request",
                }
            },
            status_code=400,
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> Response:
        log_event(
            logger,
            logging.ERROR,
            "unhandled_error",
            error=type(exc).__name__,
            path=request.url.path,
        )
        return JSONResponse(
            {
                "error": {
                    "message": "Internal server error",
                    "type": "server_error",
                    "param": None,
                    "code": "internal_error",
                }
            },
            status_code=500,
        )

    return app
