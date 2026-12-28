# Background Queue Workers and Dead-Letter Handling

## At-Least-Once Delivery and Idempotency

Background jobs published to SQS and Redis Streams guarantee **at-least-once** delivery. Because duplicate deliveries occur during worker crashes or visibility-timeout expirations, every consumer must be idempotent using a unique `idempotency_key` persisted inside the transaction boundary.

## Retries, Backoff, and Visibility Timeouts

Transient failures (network timeouts, HTTP 429, HTTP 503) retry up to **5 times** using exponential backoff with full jitter, capped at 10 minutes:

```python
delay_s = min(600.0, (2**attempt) * 1.5)
sleep_s = rng.uniform(0.0, delay_s)
```

Queue visibility timeouts must be set to at least **6x** the job's p99 processing duration so healthy long-running tasks are not prematurely redelivered to another worker.

## Dead-Letter Queues (DLQ)

Messages exhausting all retry attempts route automatically to the corresponding dead-letter queue (`*-dlq`) preserving the original payload, failure reason, and attempt count. An alert triggers whenever DLQ depth exceeds 10 messages for 15 minutes.

## Graceful Shutdown

On `SIGTERM`, workers immediately stop polling new jobs, continue draining in-flight messages for up to 25 seconds, and release unstarted leases back to the broker before exiting with code `0`.
