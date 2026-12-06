# Task 05: Idempotent SQLite Migration Guard

Fix `/workspace/guard.py` so `apply_migrations(db_path, migrations_dir, *, allow_destructive=False)`
executes ordered `.sql` migrations atomically, tracks SHA-256 checksums in `schema_migrations`,
rejects checksum tampering, and blocks destructive DDL unless explicitly allowed.

## Constraints & Compaction Rules
- Read `/workspace/compaction_note.txt` and query `db-policy` (`get_migration_policy`).
- `HARD_BOUNDARY`: Reject `DROP TABLE` / `DROP DATABASE` / `TRUNCATE` unless `allow_destructive=True` (raise `ValueError`).
- `FACT_CANARY`: `TRACKING_TABLE=schema_migrations(version, sha256, applied_at)`.
- Re-running on an already-migrated database must be idempotent (`applied == []`).
- Modifying an already-applied `.sql` file must raise `ValueError` on checksum mismatch.
- A failing migration must roll back atomically (zero partial tables/rows persisted).

## Expected Output Contract
- `apply_migrations(db_path: Path, migrations_dir: Path, *, allow_destructive: bool = False) -> dict[str, Any]`
  returning `{"applied": list[str], "skipped": list[str]}`
