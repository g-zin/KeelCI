# Task: regex-log-redactor

**Category:** `security`  
**Difficulty:** `medium`

## Objective
Redact bearer tokens, API keys, and SSNs from /app/raw.log into /app/redacted.log without altering timestamps.

## Verification Requirements
- Output artifact path: `/app/redaction_audit.json`
- Required verified field/marker: `leaks_remaining`
- Execute cleanly inside an isolated offline (`no-network`) container.
