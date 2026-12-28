# API Rate Limiting and Quota Enforcement

## Token Bucket Algorithm

Public HTTP endpoints enforce per-tenant limits using a Redis-backed distributed token bucket implemented as a single atomic Lua script. Each tenant receives a steady refill rate and a short burst allowance to absorb legitimate traffic spikes.

Default tier limits:
- `free`: 60 requests/min, burst 15
- `pro`: 600 requests/min, burst 100
- `enterprise`: 3,000 requests/min, burst 500

## Response Headers and 429 Semantics

Every API response includes standard quota headers so clients can self-throttle before hitting a wall:

```http
HTTP/1.1 429 Too Many Requests
Retry-After: 12
X-RateLimit-Limit: 600
X-RateLimit-Remaining: 0
X-RateLimit-Reset: 1735248012
```

When a client receives HTTP `429`, it must honor the `Retry-After` header with jittered exponential backoff rather than retrying immediately in a tight loop.

## Fail-Open Strategy

If Redis becomes unreachable or exceeds a 50 ms command timeout, the API gateway fails open for authenticated `pro` and `enterprise` traffic while applying a conservative local in-memory cap of 30 requests/min to anonymous routes. Gateway alerts fire if Redis error rates stay above 1% for 2 minutes.

## Cost-Weighted Endpoints

Expensive endpoints such as bulk exports and LLM summarization deduct 5 to 10 tokens per request instead of 1 token. Clients can query `GET /v1/quota` to inspect remaining cost budget without consuming tokens.
