# API Versioning and Deprecation Policy

## URL Path Versioning

Breaking contract changes require a new major path prefix (`/v1`, `/v2`). Minor additive updates—such as adding optional query parameters or new response JSON fields—ship in place without bumping the major version. Clients must ignore unknown response fields.

Examples of breaking changes:
- Removing or renaming an existing JSON field
- Changing a field type or nullability contract
- Tightening enum values or altering HTTP status semantics

## Deprecation Timeline and Headers

Once a replacement version is generally available, deprecated endpoints remain operational for a minimum of **6 months**. Every response from a deprecated route attaches RFC 8594 headers:

```http
Deprecation: true
Sunset: Wed, 30 Jun 2027 00:00:00 GMT
Link: <https://docs.example.com/migrations/v2>; rel="deprecation"
```

## Sunset Gate Criteria

Before returning HTTP `410 Gone` on a retired route, traffic telemetry must confirm fewer than 0.05% of weekly requests hit the endpoint, or every remaining enterprise tenant has received at least 60 days of direct notice and a migration guide.
