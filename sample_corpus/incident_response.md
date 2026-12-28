# Incident Response Runbook

## Severity Classification

Incidents are assigned a severity level at declaration and can be upgraded at any time:

- **SEV1 (Critical)**: Total outage or data loss affecting more than 25% of active users. Acknowledge within **5 minutes**. Status updates every 15 minutes.
- **SEV2 (High)**: Major feature degraded, elevated 5xx rate above 5%, or workaround unavailable. Acknowledge within **15 minutes**. Status updates every 30 minutes.
- **SEV3 (Medium)**: Partial degradation with a viable workaround or single-tenant impact. Acknowledge within 4 business hours.

## Command Roles

Every SEV1 and SEV2 incident assigns three explicit roles before deep debugging begins:
- **Incident Commander (IC)**: Owns coordination, timeline decisions, and escalation. Does not push code fixes directly.
- **Operations Lead**: Executes mitigations, rollbacks, and traffic shifts.
- **Communications Lead**: Publishes customer status page updates and executive summaries.

## Mitigation First

Prioritize restoring service stability over finding the exact root cause. Preferred fast mitigations include rolling back the latest deployment, flipping a kill-switch feature flag, shifting traffic away from an unhealthy availability zone, or scaling worker pools.

## Blameless Postmortems

SEV1 and SEV2 incidents require a blameless postmortem published within **3 business days**. Each document includes a UTC timeline, contributing factors, detection gap analysis, and concrete action items with owners and due dates.
