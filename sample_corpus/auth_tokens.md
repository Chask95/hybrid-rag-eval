# Authentication Tokens and Session Lifecycle

## Short-Lived Access Tokens

All user-facing APIs authenticate requests with RS256-signed JWT access tokens issued by the identity gateway. Access tokens expire after **15 minutes** (`exp - iat = 900s`) and must never be persisted to `localStorage`.

Required claims:
- `sub`: immutable account UUID
- `aud`: target service identifier (rejected on mismatch)
- `jti`: unique token identifier used for emergency revocation lists
- `scope`: space-delimited capability grants

## Refresh Token Rotation

Refresh tokens live for 14 days inside `HttpOnly`, `Secure`, `SameSite=Lax` cookies. Every call to `POST /v1/auth/refresh` rotates the token and invalidates the predecessor atomically inside PostgreSQL.

```yaml
auth:
  access_token_ttl_seconds: 900
  refresh_token_ttl_days: 14
  clock_skew_leeway_seconds: 30
  jwks_cache_ttl_seconds: 300
```

If a revoked refresh token is presented again, reuse detection immediately terminates the entire token family and writes an audit alert (`auth.refresh_reuse_detected`).

## JWKS Key Verification

Downstream services fetch public signing keys from `/.well-known/jwks.json` and cache them for 5 minutes. On an unknown `kid`, a service performs a single coalesced refresh before returning HTTP `401`. Never disable signature verification during local integration testing.

## Clock Skew Handling

Token validators allow a maximum clock skew of **30 seconds** (`clock_skew_leeway_seconds`). Hosts drifting beyond 60 seconds trigger an alert from the node NTP exporter.
