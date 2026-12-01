# tokengate

[![CI](https://github.com/lubenkov/tokengate/actions/workflows/ci.yml/badge.svg)](https://github.com/lubenkov/tokengate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)

OpenAI-compatible LLM API gateway on async Python: virtual keys, GCRA rate limiting with
two-phase token accounting, zero-buffer SSE, pre-first-byte failover, response cache with
SingleFlight coalescing, and Prometheus metrics.

## Architecture

```
client -> request_id -> key auth -> cache / SingleFlight
       -> limiter.acquire (RPM + TPM + USD)
       -> router (alias -> providers, circuit breaker)
            200 -> StreamingResponse (bytes pass through)
            429/5xx/timeout -> aclose + breaker failure + next provider
            4xx -> passthrough
       -> reconcile actual usage (JSON or final SSE chunk)
```

The upstream connection is opened with `stream=True` before any `StreamingResponse` exists,
so failover only happens before the first byte. TPM is reserved as
`prompt_estimate + max_tokens` and reconciled to real usage, including client disconnects.

## Design notes

- Async Python fits an I/O-bound proxy; Go or Rust pay off above ~10k req/s per replica or
  when tokenization moves into the gateway.
- Memory state is dependency-free for one process; Redis Lua GCRA gives atomic shared quotas.
- Failover must happen before the response starts, because the status cannot change afterwards.
- Two-phase TPM reservation bounds concurrent usage instead of counting tokens after the fact.

## Quick start

```bash
cp config.example.yaml config.yaml
export TOKENGATE_KEY_ALPHA=sk-local-alpha
export TOKENGATE_KEY_BETA=sk-local-beta
export OPENAI_API_KEY=sk-...
export OPENAI_BACKUP_API_KEY=sk-...
tokengate --check-config config.yaml
tokengate --config config.yaml
```

```bash
curl -s localhost:8080/v1/models -H "Authorization: Bearer sk-local-alpha"

curl -s localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer sk-local-alpha" -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hello"}]}'

curl -N localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer sk-local-alpha" -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","stream":true,"messages":[{"role":"user","content":"hello"}]}'
```

Docker: `docker compose up --build` for memory mode,
`docker compose --profile redis up --build` for Redis-backed state on `:8081`.

## Configuration

Every string supports `${ENV_VAR}`; a missing variable aborts startup with its YAML path.
Secrets use `SecretStr` and never appear in logs, metrics or error responses.

| Section | Keys |
| --- | --- |
| `server` | `host`, `port`, `timeouts`, `pool`, `shutdown_timeout_seconds` |
| `storage` | `backend` (`memory` \| `redis`), `redis.{url,prefix,socket_timeout_seconds,state_ttl_seconds}` |
| `keys[]` | `id`, `key`, `rpm`, `tpm`, `daily_cost_usd`, `total_cost_usd` |
| `providers[]` | `name`, `base_url`, `api_key`, `inject_stream_options`, `timeout_seconds`, `headers` |
| `models.<alias>` | `providers[]`, `owned_by`, `default_max_tokens`, `pricing` |
| `cache`, `circuit_breaker`, `logging` | see `config.example.yaml` |

Endpoints: `POST /v1/chat/completions`, `GET /v1/models`, `GET /healthz`, `GET /readyz`,
`GET /metrics`. Metrics: `tokengate_requests_total`, `tokengate_ttft_seconds`,
`tokengate_upstream_duration_seconds`, `tokengate_tokens_total`, `tokengate_cost_usd_total`,
`tokengate_rate_limit_rejected_total`, `tokengate_cache_events_total`,
`tokengate_circuit_breaker_state`, `tokengate_inflight_requests`.

## Benchmark

`python scripts/bench.py` runs a mock SSE upstream and a real gateway over localhost.
Median of 3 runs: Windows 10, 8 logical CPUs, Python 3.11.9, concurrency 16.

| Metric | Value |
| --- | --- |
| TTFT p50, direct / through gateway | 26.8 / 31.0 ms |
| Gateway TTFT overhead p50 / p95 / p99 | 4.3 / 6.8 / 7.8 ms |
| Non-stream throughput | 97.3 req/s |
| Stream throughput | 81.0 req/s, 810 chunks/s |
| Event-loop lag p99 | 4.2 ms |
| Peak traced memory (1 s load + 50 disconnects) | 12.8 MB |

Windows asyncio timers run on a ~15.6 ms clock, so absolute latency is not comparable to
Linux loopback runs.

## Testing

```bash
ruff check .
mypy --strict src tests
pytest -v
REDIS_URL=redis://localhost:6379/0 pytest -v tests/test_redis_integration.py
```

## Known limitations

- Token reservation uses a character-based estimate; non-Latin prompts can under-reserve.
- Memory backend and cache are per process; use Redis for shared quotas across replicas.
- HTTP/1.1 only toward upstreams; the gateway enforces no request body size limit.

MIT, see [LICENSE](LICENSE).
