# Database Migrations Policy

## Expand-and-Contract Pattern

Production PostgreSQL schema changes must remain backward-compatible with the currently deployed application version. Use a three-release expand-and-contract workflow:

1. **Expand**: Add nullable columns, new tables, or shadow indexes without dropping existing columns.
2. **Backfill and Dual-Write**: Deploy application code that writes both old and new schemas, then backfill historical rows in throttled batches of 2,000 rows.
3. **Contract**: After reads fully cut over and one full release cycle completes cleanly, remove the deprecated column in a dedicated migration.

## Locking and Safety Guards

Always set conservative timeouts at the top of DDL scripts so blocked migrations fail fast instead of queueing production traffic behind an `ACCESS EXCLUSIVE` lock:

```sql
SET lock_timeout = '3s';
SET statement_timeout = '60s';

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_orders_created_at
    ON orders (created_at DESC);
```

Never run `CREATE INDEX` without `CONCURRENTLY` on tables exceeding 100,000 rows. `CREATE INDEX CONCURRENTLY` cannot execute inside an explicit transaction block.

## Rollback Rules

Destructive migrations (`DROP TABLE`, `DROP COLUMN`, `TRUNCATE`) require explicit sign-off from a database owner and a verified point-in-time recovery snapshot from the last 24 hours. Down migrations are only executed in staging; production recovery prefers forward-fix migrations or PITR restore.
