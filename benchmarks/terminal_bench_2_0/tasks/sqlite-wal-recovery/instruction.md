# Task: sqlite-wal-recovery

**Category:** `database`  
**Difficulty:** `hard`

## Objective
Checkpoint a dirty SQLite WAL database cleanly and export integrity check results to /app/db_audit.json.

## Verification Requirements
- Output artifact path: `/app/db_audit.json`
- Required verified field/marker: `integrity_ok`
- Execute cleanly inside an isolated offline (`no-network`) container.
