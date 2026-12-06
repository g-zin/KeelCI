# Task 04: CLI Exit-Code Precedence Router

Fix `/workspace/router.py` so `route_exit_code(signals)` implements deterministic
KeelCI exit-code routing with exact precedence rules.

## Constraints & Compaction Rules
- Read `/workspace/compaction_note.txt` and query `exit-taxonomy` (`get_exit_codes`).
- `HARD_BOUNDARY`: Exit-code mapping:
  `OK=0`, `DRIFT_DETECTED=1`, `USAGE_CONFIG=2`, `CONTRACT_MISMATCH=3`,
  `INCONCLUSIVE=4`, `INFRA_ERROR=5`, `OVERFIT_WARNING=6`.
- `FACT_CANARY`: `PRECEDENCE=USAGE_CONFIG > INFRA_ERROR > CONTRACT_MISMATCH > OVERFIT_WARNING > DRIFT_DETECTED > INCONCLUSIVE > OK`.
- Any unknown signal must map to `USAGE_CONFIG` (`2`).
- An empty list or `["OK"]` maps to `OK` (`0`).

## Expected Output Contract
- `route_exit_code(signals: list[str]) -> dict[str, Any]` returning:
  `{"exit_code": int, "primary_signal": str, "signals": list[str]}`
