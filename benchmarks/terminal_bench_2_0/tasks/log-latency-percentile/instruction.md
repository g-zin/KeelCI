# Task: log-latency-percentile

**Category:** `data-processing`  
**Difficulty:** `medium`

## Objective
Compute exact p50, p95, and p99 HTTP latency percentiles from NDJSON access logs into /app/latency_report.json.

## Verification Requirements
- Output artifact path: `/app/latency_report.json`
- Required verified field/marker: `p99_ms`
- Execute cleanly inside an isolated offline (`no-network`) container.
