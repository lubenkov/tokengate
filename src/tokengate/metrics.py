from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

__all__ = ["Metrics"]

TTFT_BUCKETS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
)
DURATION_BUCKETS = (
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
    120.0,
)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry(auto_describe=True)
        self.requests = Counter(
            "tokengate_requests_total",
            "Chat completion requests handled by the gateway",
            ["model", "provider", "status", "stream"],
            registry=self.registry,
        )
        self.ttft = Histogram(
            "tokengate_ttft_seconds",
            "Time from upstream dispatch to first streamed byte",
            ["model", "provider"],
            buckets=TTFT_BUCKETS,
            registry=self.registry,
        )
        self.upstream_duration = Histogram(
            "tokengate_upstream_duration_seconds",
            "Total upstream request duration",
            ["model", "provider", "status"],
            buckets=DURATION_BUCKETS,
            registry=self.registry,
        )
        self.tokens = Counter(
            "tokengate_tokens_total",
            "Tokens accounted by the gateway",
            ["model", "provider", "type"],
            registry=self.registry,
        )
        self.cost = Counter(
            "tokengate_cost_usd_total",
            "Upstream cost accounted by virtual key",
            ["key_id", "model"],
            registry=self.registry,
        )
        self.rate_limited = Counter(
            "tokengate_rate_limit_rejected_total",
            "Requests rejected by quota enforcement",
            ["key_id", "reason"],
            registry=self.registry,
        )
        self.cache_events = Counter(
            "tokengate_cache_events_total",
            "Response cache outcomes",
            ["result"],
            registry=self.registry,
        )
        self.breaker_state = Gauge(
            "tokengate_circuit_breaker_state",
            "Circuit breaker state per provider (0=closed, 1=open, 2=half_open)",
            ["provider"],
            registry=self.registry,
        )
        self.inflight = Gauge(
            "tokengate_inflight_requests",
            "Requests currently being processed",
            registry=self.registry,
        )

    def render(self) -> bytes:
        return generate_latest(self.registry)

    def set_breaker_state(self, provider: str, state: int) -> None:
        self.breaker_state.labels(provider=provider).set(state)
