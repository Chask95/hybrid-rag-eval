# Caching Strategy and Invalidation

## Cache Tiers

Services use a two-tier read-through caching model:
- **L1 (In-Process LRU)**: Maximum 1,000 entries with a 15-second TTL for hot immutable lookups such as plan definitions and feature flag snapshots.
- **L2 (Redis Cluster)**: Shared across pods with key prefixes formatted as `{service}:{env}:{schema_version}:{entity}:{id}`.

Always include `schema_version` in Redis keys so rolling deploys never crash when deserializing an incompatible payload written by an older pod.

## Stampede Protection

Hot keys whose TTL expires under heavy traffic can trigger a thundering herd against PostgreSQL. Prevent cache stampedes with:

- **Request coalescing (singleflight)** so only one worker recomputes a missing key per pod.
- **TTL jitter** adding random +/-15% variance to expiration times.
- **Soft TTL refresh** triggering background recomputation when less than 20% of the hard TTL remains.

```python
def jittered_ttl(base_seconds: int, rng) -> int:
    spread = int(base_seconds * 0.15)
    return base_seconds + rng.randint(-spread, spread)
```

## Negative Caching and Eviction

Missing entity lookups (`404` results) are cached for 30 seconds to shield the database from repeated bad ID scans. Redis clusters run with `maxmemory-policy allkeys-lru` for pure caches and `noeviction` for durable rate-limit or queue state.
