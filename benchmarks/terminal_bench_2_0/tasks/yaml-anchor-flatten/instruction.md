# Task: yaml-anchor-flatten

**Category:** `config`  
**Difficulty:** `easy`

## Objective
Resolve YAML anchors and aliases deterministically into canonical JSON at /app/resolved_config.json.

## Verification Requirements
- Output artifact path: `/app/resolved_config.json`
- Required verified field/marker: `anchors_resolved`
- Execute cleanly inside an isolated offline (`no-network`) container.
