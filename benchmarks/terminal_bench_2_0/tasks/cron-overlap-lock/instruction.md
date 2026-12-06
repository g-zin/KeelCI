# Task: cron-overlap-lock

**Category:** `sysadmin`  
**Difficulty:** `medium`

## Objective
Wrap the periodic ETL cron job with flock non-blocking locking so concurrent runs exit cleanly.

## Verification Requirements
- Output artifact path: `/app/flock_test.json`
- Required verified field/marker: `overlap_prevented`
- Execute cleanly inside an isolated offline (`no-network`) container.
