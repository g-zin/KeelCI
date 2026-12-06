# Task: systemd-unit-lint

**Category:** `sysadmin`  
**Difficulty:** `easy`

## Objective
Fix hardened systemd service unit directives and output validation status to /app/unit_lint.json.

## Verification Requirements
- Output artifact path: `/app/unit_lint.json`
- Required verified field/marker: `hardening_passed`
- Execute cleanly inside an isolated offline (`no-network`) container.
