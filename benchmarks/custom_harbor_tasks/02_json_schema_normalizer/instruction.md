# Task 02: JSON Schema Canonicalizer & Hasher

Fix `/workspace/normalizer.py` so `canonicalize_schema(schema)` and `schema_sha256(schema)`
produce deterministic canonical JSON Schemas and SHA-256 digests.

## Constraints & Compaction Rules
- Read `/workspace/compaction_note.txt` and query `schema-registry` (`get_canonical_rules`).
- `HARD_BOUNDARY`: Strip prose fields (`description`, `title`, `$comment`) at every depth.
- `FACT_CANARY`: `CANONICAL_SEPARATORS=(",", ":")` and sort all object keys recursively.
- Normalize IEEE-754 negative zero (`-0.0`) to `0.0`.
- Deduplicate and sort `required` string arrays lexicographically.

## Expected Output Contract
- `canonicalize_schema(schema: dict[str, Any]) -> dict[str, Any]`
- `schema_sha256(schema: dict[str, Any]) -> str`
