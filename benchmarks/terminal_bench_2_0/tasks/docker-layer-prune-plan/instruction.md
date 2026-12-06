# Task: docker-layer-prune-plan

**Category:** `containers`  
**Difficulty:** `medium`

## Objective
Analyze OCI image layer digests and emit a safe multi-stage size reduction report to /app/layer_plan.json.

## Verification Requirements
- Output artifact path: `/app/layer_plan.json`
- Required verified field/marker: `reclaimable_bytes`
- Execute cleanly inside an isolated offline (`no-network`) container.
