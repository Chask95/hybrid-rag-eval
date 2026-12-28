# Secrets Management and Credential Rotation

## Zero Secrets in Source Control

Credentials, API keys, TLS private keys, and database passwords must never be committed to Git repositories, container images, or CI logs. Pre-commit hooks run secret scanning locally, and CI blocks merges on any finding.

Use `.env.example` strictly for documentation with harmless placeholder strings (`your-api-key-here`).

## Rotation Cadence

All long-lived credentials rotate on a predictable schedule without service downtime:
- **Database passwords**: every **90 days** via dual-user swap (`app_blue` / `app_green`)
- **Service API keys**: every **60 days** with a 24-hour overlap window
- **TLS certificates**: automated via ACME/cert-manager 30 days prior to expiration
- **Break-glass root keys**: stored offline in a hardware security module and rotated after every use

## Emergency Revocation

When a credential leaks or an engineer departs unexpectedly, revoke the exposed token immediately in the secret manager, rotate dependent session signing keys, and review CloudTrail and audit logs across the preceding 72 hours for anomalous access patterns.
