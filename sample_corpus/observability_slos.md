# Observability, SLIs, and Error Budgets

## Core Service Level Objectives

Tier-1 customer APIs commit to two primary SLOs evaluated over a rolling 30-day window:
- **Availability**: 99.95% of non-healthcheck requests return a non-5xx status code (error budget: **21.6 minutes** of downtime per 30 days).
- **Latency**: 99% of `GET` requests complete under **250 ms**, and 95% of `POST` write requests complete under **450 ms**.

## Multi-Window Burn Rate Alerts

Instead of paging on transient 1-minute error spikes, Prometheus alerts trigger on multi-window error budget burn rates:
- **Page immediately (Fast Burn)**: 14.4x burn rate sustained over both 5-minute and 1-hour windows (consumes 2% of monthly budget in 1 hour).
- **Ticket (Slow Burn)**: 3x burn rate sustained over both 6-hour and 3-day windows.

## Structured Logging and Trace Correlation

Emit one JSON object per log line to `stdout` containing `timestamp`, `level`, `service`, `trace_id`, `span_id`, and `event`. Never log authorization headers, raw API keys, cookies, or customer payment details.

OpenTelemetry propagates W3C `traceparent` headers across HTTP and queue boundaries. Head-based sampling captures 100% of error traces, 100% of traces slower than 1 second, and 5% of nominal fast requests.
