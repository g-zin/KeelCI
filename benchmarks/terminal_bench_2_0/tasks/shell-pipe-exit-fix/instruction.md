# Task: shell-pipe-exit-fix

**Category:** `shell`  
**Difficulty:** `easy`

## Objective
Fix pipefail and unquoted glob bugs in /app/scripts/backup.sh and validate zero ShellCheck warnings.

## Verification Requirements
- Output artifact path: `/app/shell_audit.json`
- Required verified field/marker: `exit_status`
- Execute cleanly inside an isolated offline (`no-network`) container.
