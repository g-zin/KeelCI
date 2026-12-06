# Task: json-schema-migration

**Category:** `data-processing`  
**Difficulty:** `medium`

## Objective
Migrate v1 configuration payloads to strict v2 schema while preserving unknown metadata into /app/migrated.json.

## Verification Requirements
- Output artifact path: `/app/migrated.json`
- Required verified field/marker: `schema_version`
- Execute cleanly inside an isolated offline (`no-network`) container.
