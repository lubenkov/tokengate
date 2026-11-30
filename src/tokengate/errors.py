from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from fastapi.responses import JSONResponse

if TYPE_CHECKING:
    from tokengate.limiter.base import Limits, RateLimitReason, Snapshot

__all__ = [
    "AuthenticationError",
    "BadRequestError",
    "GatewayError",
    "ModelNotFoundError",
    "RateLimitExceeded",
    "UpstreamUnavailableError",
]


class GatewayError(Exception):
    status_code: int = 500
    error_type: str = "server_error"
    code: str | None = None

    def __init__(
        self,
        message: str,
        *,
        param: str | None = None,
        headers: Mapping[str, str] | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.param = param
        self.headers: dict[str, str] = dict(headers or {})
        if retry_after is not None:
            self.headers.setdefault("Retry-After", str(max(1, math.ceil(retry_after))))

    def payload(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": self.param,
                "code": self.code,
            }
        }

    def to_response(self) -> JSONResponse:
        return JSONResponse(self.payload(), status_code=self.status_code, headers=self.headers)


class AuthenticationError(GatewayError):
    status_code = 401
    error_type = "invalid_request_error"
    code = "invalid_api_key"

    def __init__(self, message: str = "Invalid API key provided") -> None:
        super().__init__(message, headers={"WWW-Authenticate": "Bearer"})


class ModelNotFoundError(GatewayError):
    status_code = 404
    error_type = "invalid_request_error"
    code = "model_not_found"

    def __init__(self, model: str) -> None:
        super().__init__(f"The model '{model}' does not exist or is not configured", param="model")


class BadRequestError(GatewayError):
    status_code = 400
    error_type = "invalid_request_error"
    code = "invalid_request"

    def __init__(self, message: str, *, param: str | None = None) -> None:
        super().__init__(message, param=param)


class UpstreamUnavailableError(GatewayError):
    status_code = 502
    error_type = "server_error"
    code = "upstream_unavailable"

    def __init__(self, message: str) -> None:
        super().__init__(message, headers={"Retry-After": "5"})


class RateLimitExceeded(GatewayError):
    status_code = 429

    def __init__(
        self,
        *,
        key_id: str,
        reason: RateLimitReason,
        retry_after: float,
        limits: Limits,
        snapshot: Snapshot,
    ) -> None:
        self.reason = reason
        self.retry_after = max(0.0, retry_after)
        self.limits = limits
        self.snapshot = snapshot
        self.key_id = key_id
        if reason == "budget":
            self.error_type = "insufficient_quota"
            self.code = "insufficient_quota"
            message = "The API key has exceeded its configured spending budget"
        else:
            self.error_type = "rate_limit_error"
            self.code = "rate_limit_exceeded"
            dimension = "requests per minute" if reason == "rpm" else "tokens per minute"
            message = f"Rate limit exceeded for {dimension}"
        headers = {
            "Retry-After": str(max(1, math.ceil(self.retry_after))),
            "X-RateLimit-Limit-Requests": str(limits.rpm),
            "X-RateLimit-Limit-Tokens": str(limits.tpm),
            "X-RateLimit-Remaining-Requests": str(snapshot.remaining_requests),
            "X-RateLimit-Remaining-Tokens": str(snapshot.remaining_tokens),
        }
        super().__init__(message, headers=headers)
