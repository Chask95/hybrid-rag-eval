# Deployment Pipeline and Automated Rollbacks

## Progressive Canary Rollouts

Production services deploy via progressive canary releases managed by Argo Rollouts. New container images never jump directly to 100% of user traffic:

1. **5% traffic** for 5 minutes (smoke verification and startup errors)
2. **25% traffic** for 10 minutes (p99 latency and error-budget checks)
3. **50% traffic** for 10 minutes (downstream saturation checks)
4. **100% promotion** only if every metric stays green

## Automated Rollback Triggers

A canary automatically aborts and reverts to the previous stable ReplicaSet when any of the following hold over two consecutive 1-minute windows:
- HTTP 5xx error ratio exceeds **1.0%**
- Request p99 latency increases by more than **35%** over baseline
- Pod crash-loop restarts reach 2 or more

```yaml
analysis:
  metrics:
    - name: error-rate-5xx
      successCondition: result[0] <= 0.01
      failureLimit: 2
    - name: latency-p99-ratio
      successCondition: result[0] <= 1.35
      failureLimit: 2
```

## Feature Flags and Emergency Kill Switches

Risky business logic changes must ship behind server-side feature flags decoupled from deployment artifacts. If a bug surfaces hours after full promotion, operators disable the flag in under 30 seconds without waiting for a container rebuild.
