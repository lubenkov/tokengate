from __future__ import annotations

import logging
import time
import uuid

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from tokengate.logging import get_logger, log_event, request_id_var

__all__ = ["RequestContextMiddleware"]

logger = get_logger("tokengate.access")


def _request_id(scope: Scope) -> str:
    headers: dict[bytes, bytes] = dict(scope.get("headers") or [])
    raw = headers.get(b"x-request-id")
    if raw:
        try:
            candidate = raw.decode("ascii").strip()
        except UnicodeDecodeError:
            candidate = ""
        if candidate and len(candidate) <= 64:
            allowed = all(character.isalnum() or character in "-_." for character in candidate)
            if allowed:
                return candidate
    return uuid.uuid4().hex


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = _request_id(scope)
        token = request_id_var.set(request_id)
        status = 500
        started = time.perf_counter()

        async def send_wrapper(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            log_event(
                logger,
                logging.INFO,
                "request_completed",
                method=scope.get("method", ""),
                path=scope.get("path", ""),
                status=status,
                duration_ms=duration_ms,
            )
            request_id_var.reset(token)
