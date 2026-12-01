from __future__ import annotations

import json
from typing import Any

import httpx

from tests.helpers import (
    AUTH_HEADERS,
    FailingPingLimiter,
    build_app,
    completion_payload,
    gateway_client,
    make_config,
)

REQUEST: dict[str, Any] = {
    "model": "test-model",
    "messages": [{"role": "user", "content": "hello"}],
    "temperature": 1,
}


def _handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json=completion_payload())


async def test_health_endpoints() -> None:
    app = build_app(_handler)
    async with gateway_client(app) as client:
        health = await client.get("/healthz")
        ready = await client.get("/readyz")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready"}


async def test_readyz_reports_unavailable_storage() -> None:
    app = build_app(_handler, limiter=FailingPingLimiter())
    async with gateway_client(app) as client:
        ready = await client.get("/readyz")
    assert ready.status_code == 503
    assert ready.json()["status"] == "unavailable"


async def test_models_endpoint_requires_auth() -> None:
    app = build_app(_handler)
    async with gateway_client(app) as client:
        unauthorized = await client.get("/v1/models")
        authorized = await client.get("/v1/models", headers=AUTH_HEADERS)
    assert unauthorized.status_code == 401
    assert unauthorized.headers["WWW-Authenticate"] == "Bearer"
    payload = authorized.json()
    assert payload["object"] == "list"
    assert payload["data"][0]["id"] == "test-model"
    assert payload["data"][0]["object"] == "model"
    assert payload["data"][0]["owned_by"] == "test"


async def test_unknown_model_returns_404() -> None:
    app = build_app(_handler)
    async with gateway_client(app) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={**REQUEST, "model": "absent"},
            headers=AUTH_HEADERS,
        )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"


async def test_invalid_body_returns_openai_error() -> None:
    app = build_app(_handler)
    async with gateway_client(app) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={"model": "test-model"},
            headers=AUTH_HEADERS,
        )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["code"] == "invalid_request"


async def test_rate_limit_response_headers() -> None:
    config = make_config(keys=[{"id": "alpha", "key": "sk-client-1", "rpm": 1, "tpm": 100_000}])
    app = build_app(_handler, config=config)
    async with gateway_client(app) as client:
        first = await client.post("/v1/chat/completions", json=REQUEST, headers=AUTH_HEADERS)
        second = await client.post("/v1/chat/completions", json=REQUEST, headers=AUTH_HEADERS)
    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json()["error"]["code"] == "rate_limit_exceeded"
    assert second.headers["Retry-After"] == "60"
    assert second.headers["X-RateLimit-Limit-Requests"] == "1"
    assert second.headers["X-RateLimit-Limit-Tokens"] == "100000"
    assert second.headers["X-RateLimit-Remaining-Requests"] == "0"


async def test_request_id_is_echoed_and_generated() -> None:
    app = build_app(_handler)
    async with gateway_client(app) as client:
        echoed = await client.get("/healthz", headers={"X-Request-ID": "req-abc.123"})
        generated = await client.get("/healthz")
    assert echoed.headers["X-Request-ID"] == "req-abc.123"
    assert len(generated.headers["X-Request-ID"]) == 32


async def test_metrics_exposition_contains_all_names() -> None:
    app = build_app(_handler)
    async with gateway_client(app) as client:
        await client.post("/v1/chat/completions", json=REQUEST, headers=AUTH_HEADERS)
        response = await client.get("/metrics")
    text = response.text
    assert response.status_code == 200
    for name in (
        "tokengate_requests_total",
        "tokengate_ttft_seconds",
        "tokengate_upstream_duration_seconds",
        "tokengate_tokens_total",
        "tokengate_cost_usd_total",
        "tokengate_rate_limit_rejected_total",
        "tokengate_cache_events_total",
        "tokengate_circuit_breaker_state",
        "tokengate_inflight_requests",
    ):
        assert name in text
    assert "tokengate_inflight_requests 0.0" in text


async def test_missing_auth_header_returns_401() -> None:
    app = build_app(_handler)
    async with gateway_client(app) as client:
        response = await client.post("/v1/chat/completions", json=REQUEST)
    assert response.status_code == 401
    assert "sk-client" not in response.text


async def test_nested_null_values_are_forwarded() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=completion_payload())

    app = build_app(handler)
    body: dict[str, Any] = {
        "model": "test-model",
        "temperature": 0,
        "messages": [
            {"role": "user", "content": "hello"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{}"},
                    }
                ],
            },
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": "string", "default": None}},
                    },
                },
            }
        ],
    }
    async with gateway_client(app) as client:
        response = await client.post("/v1/chat/completions", json=body, headers=AUTH_HEADERS)
    assert response.status_code == 200
    forwarded = captured["body"]
    message = forwarded["messages"][1]
    assert "content" in message
    assert message["content"] is None
    schema = forwarded["tools"][0]["function"]["parameters"]["properties"]["x"]
    assert "default" in schema
    assert schema["default"] is None
