# tokengate

[![CI](https://github.com/lubenkov/tokengate/actions/workflows/ci.yml/badge.svg)](https://github.com/lubenkov/tokengate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)

OpenAI-compatible LLM API gateway on async Python. Virtual keys, two-phase token accounting,
GCRA rate limiting, streaming with pre-first-byte failover, and Prometheus metrics.

## Architecture

```
                         +----------------------------------------------------+
  client  -------------> | request_id middleware -> constant-time key auth   |
  Authorization: Bearer  |                                                    |
                         | chat handler                                       |
                         |   cache lookup (temperature == 0, non-stream)      |
                         |   SingleFlight on cache miss                       |
                         |   limiter.acquire   RPM + TPM reservation + budget |
                         +------------------------+---------------------------+
                                                  |
                         +------------------------v---------------------------+
                         | router: model alias -> [provider A, provider B]    |
                         |   breaker.allow() -> client.send(stream=True)      |
                         |   200            -> StreamingResponse (no buffer)  |
                         |   429/5xx/timeout -> aclose, breaker failure, next |
                         |   4xx            -> passthrough, no failover       |
                         +------------------------+---------------------------+
                                                  |
                         +------------------------v---------------------------+
                         | SSE tracker: usage + fallback token estimate       |
                         | finally: aclose upstream, reconcile, inflight--    |
                         +----------------------------------------------------+
```

Request lifecycle:

1. `Authorization: Bearer <virtual key>` is checked against every configured key with
   `hmac.compare_digest`; no key list is exposed in errors or logs.
2. The model alias is resolved to an ordered provider chain. The estimated cost is
   `estimate(messages) + max_tokens`; RPM, TPM and the USD budget are reserved atomically.
3. The upstream request is opened with `stream=True` before any `StreamingResponse` exists.
   Retryable failures move to the next provider; 4xx responses are passed through unchanged.
4. On `200 OK` the body is proxied byte-for-byte. A passive SSE parser observes `usage`
   without buffering or rewriting chunks.
5. On completion, client disconnect, or stream error the reservation is reconciled against
   the real usage. Unused TPM is refunded, overruns are charged.

Two-phase accounting:

```
reserve: estimate = prompt_estimate + max_tokens
         tpm_tat += estimate * interval      cost += estimate_cost
request: upstream call (non-stream or SSE)
settle:  actual = usage.total_tokens | fallback estimate
         tpm_tat += (actual - estimate) * interval
         cost    += actual_cost - estimate_cost
```

## Architecture & Trade-offs

**Async Python instead of Go or Rust.** The gateway is I/O-bound: its job is to hold
thousands of mostly idle HTTP connections and copy bytes. Python's event loop handles that
with a small operational surface and a mature FastAPI/httpx ecosystem. Go or Rust become the
right choice above roughly 10k requests/second per replica, or when tokenization and prompt
transformation move into the gateway and the workload becomes CPU-bound.

**Memory by default, Redis when state must be shared.** The memory backend has zero external
dependencies and fits a single-process personal deployment. Multi-worker or multi-replica
setups need shared quotas, so the Redis backend keeps GCRA state in one hash per key and
performs admission in a single Lua script (`EVALSHA`, reloaded on `NOSCRIPT`). One round trip
per decision, no read-modify-write races.

**Failover before `StreamingResponse`.** Once the first byte reaches the client the status
code is final and the response cannot be retried. The router therefore opens the upstream
connection first, decides failover on connection errors and retryable statuses, and only then
constructs the streaming response. Client errors are never retried because they are
deterministic.

**Two-phase TPM reservation.** Counting tokens after the response allows concurrent requests
to oversubscribe the quota by an arbitrary amount. Reserving `prompt + max_tokens`, then
reconciling to `usage`, bounds in-flight usage while refunding unused capacity, including on
client disconnect.

**SingleFlight cancellation.** Concurrent identical cacheable requests share one upstream
call. Each waiter awaits a shielded future; the upstream task is cancelled only when the last
waiter leaves.

## Quick Start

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
curl -s http://localhost:8080/v1/models \
  -H "Authorization: Bearer sk-local-alpha"

curl -s http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer sk-local-alpha" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hello"}]}'

curl -N http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer sk-local-alpha" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","stream":true,"messages":[{"role":"user","content":"hello"}]}'
```

Docker:

```bash
docker compose up --build
docker compose --profile redis up --build   # gateway on :8081 with Redis state
```

## Configuration

`config.example.yaml` is the full schema. Every string supports `${ENV_VAR}` substitution;
a missing variable aborts startup with the variable name and its YAML path. Secrets use
`SecretStr` and are masked in summaries and logs.

| Section | Keys |
| --- | --- |
| `server` | `host`, `port`, `shutdown_timeout_seconds`, `timeouts.{connect,read,write,pool}`, `pool.{max_connections,max_keepalive_connections}` |
| `storage` | `backend` (`memory` \| `redis`), `redis.{url,prefix,socket_timeout_seconds,state_ttl_seconds}` |
| `keys[]` | `id`, `key`, `rpm`, `tpm`, `daily_cost_usd`, `total_cost_usd` |
| `providers[]` | `name`, `base_url`, `api_key`, `inject_stream_options`, `timeout_seconds`, `headers`, `max_error_body_bytes` |
| `models.<alias>` | `providers[]`, `owned_by`, `default_max_tokens`, `pricing.{input_per_1m,output_per_1m}` |
| `cache` | `enabled`, `ttl_seconds`, `max_entries` |
| `circuit_breaker` | `failure_threshold`, `failure_ratio`, `min_requests`, `window_seconds`, `cooldown_seconds` |
| `logging` | `level`, `format` (`json` \| `text`) |

## Metrics

| Metric | Type | Labels |
| --- | --- | --- |
| `tokengate_requests_total` | counter | `model`, `provider`, `status`, `stream` |
| `tokengate_ttft_seconds` | histogram | `model`, `provider` |
| `tokengate_upstream_duration_seconds` | histogram | `model`, `provider`, `status` |
| `tokengate_tokens_total` | counter | `model`, `provider`, `type` |
| `tokengate_cost_usd_total` | counter | `key_id`, `model` |
| `tokengate_rate_limit_rejected_total` | counter | `key_id`, `reason` |
| `tokengate_cache_events_total` | counter | `result` |
| `tokengate_circuit_breaker_state` | gauge | `provider` |
| `tokengate_inflight_requests` | gauge | - |

`/healthz` is liveness, `/readyz` pings the configured storage, `/metrics` is Prometheus
text exposition.

## Benchmark

```bash
python scripts/bench.py
```

The script starts a mock OpenAI SSE server (20 ms TTFT, 8 chunks, 5 ms apart) and a real
`tokengate` instance over localhost TCP, then measures TTFT overhead, throughput, event-loop
lag and memory. Results below are the median of 3 runs on a Windows 10 machine
(8 logical CPUs, Python 3.11.9, loopback networking), concurrency 16, 3 s per load phase.

| Metric | Value |
| --- | --- |
| TTFT, direct to mock, p50 | 26.8 ms |
| TTFT through gateway, p50 | 31.0 ms |
| Gateway TTFT overhead p50 / p95 / p99 | 4.3 / 6.8 / 7.8 ms |
| Non-stream throughput | 97.3 req/s |
| Stream throughput | 81.0 req/s, 810 chunks/s |
| Event-loop lag p99 / max | 4.2 / 11.4 ms |
| `tracemalloc` peak (1 s stream load + 50 disconnects) | 12.8 MB |
| Memory delta after repeated disconnect storms | -0.6 MB (no growth) |

Windows schedules asyncio timers on a ~15.6 ms clock, so absolute latency and lag numbers
include OS timer granularity; they are not comparable to Linux loopback runs.

## Testing

```bash
ruff check .
mypy --strict src tests
pytest -v

REDIS_URL=redis://localhost:6379/0 pytest -v tests/test_redis_integration.py
```

The suite covers GCRA bursts and refill, two-phase refunds and budget caps, constant-time
auth, breaker transitions with a single half-open probe, SingleFlight cancellation, SSE
pass-through, client disconnect refunds, cache HIT/MISS/BYPASS, and pre-first-byte failover
for both JSON and SSE.

## Known Limitations

- Token reservation uses a character-based estimate; non-Latin prompts can under-reserve.
- The memory backend and the response cache are per process; use Redis plus more replicas
  for shared quotas, and accept per-replica caches.
- Cache entries are shared across virtual keys for identical deterministic prompts.
- `stream_options.include_usage` is injected only for providers marked OpenAI-compatible.
- HTTP/1.1 only toward upstreams; no request body size limit is enforced by the gateway.

## License

MIT, see [LICENSE](LICENSE).
