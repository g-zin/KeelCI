# Task 07: Harness Lock Canonicalizer & SHA-256 Verifier

Fix `/workspace/canonicalizer.py` so `canonicalize_lock`, `compute_lock_sha256`,
`seal_lock`, and `verify_lock` produce canonical, secret-redacted, tamper-evident lock dicts.

## Constraints & Compaction Rules
- Read `/workspace/compaction_note.txt` and query `lock-spec` (`get_lock_schema`).
- `HARD_BOUNDARY`: Redact secret keys (`api_key`, `token`, `secret`, `password`) to `"<REDACTED>"` recursively before hashing.
- `FACT_CANARY`: Sort `harness.controls` by `id`, `tools` by `name`, and `environment.allowed_hosts` lexicographically; default omitted optional lists to `[]`.
- Exclude `lock_sha256` from the hashed payload when computing `compute_lock_sha256`.

## Expected Output Contract
- `canonicalize_lock(lock_data: dict[str, Any]) -> dict[str, Any]`
- `compute_lock_sha256(lock_data: dict[str, Any]) -> str`
- `seal_lock(lock_data: dict[str, Any]) -> dict[str, Any]`
- `verify_lock(lock_data: dict[str, Any]) -> bool`
