#!/usr/bin/env bash
set -euo pipefail

# Runnable end-to-end demo with ZERO Harbor and ZERO Docker.
# Generates a baseline + 2 candidate PRs, gates both with KeelCI, prints the
# terminal summary table, and opens the interactive Evaluation Console.

EXAMPLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${1:-$(mktemp -d)}"
DB_PATH="$WORK_DIR/demo.duckdb"

echo "=== 1. Running custom eval script (no Harbor) ==="
uv run python "$EXAMPLE_DIR/eval_demo.py" "$WORK_DIR/runs"

echo ""
echo "=== 2. Gating Safe PR (expected exit 0) ==="
uv run keelci gate \
  --baseline "$WORK_DIR/runs/baseline" \
  --baseline-run-id baseline \
  --candidate "$WORK_DIR/runs/pr_safe_prompt" \
  --db-path "$DB_PATH" \
  --gate-run-id pr-safe-prompt \
  --no-live

echo ""
echo "=== 3. Gating Regressed PR (expected exit 1 — stopped early) ==="
set +e
uv run keelci gate \
  --baseline "$WORK_DIR/runs/baseline" \
  --baseline-run-id baseline \
  --candidate "$WORK_DIR/runs/pr_broken_loop" \
  --db-path "$DB_PATH" \
  --gate-run-id pr-broken-loop \
  --no-live
REG_RC=$?
set -e
echo "Regressed PR exit code: $REG_RC"
test "$REG_RC" -eq 1

echo ""
echo "=== 4. Printing terminal summary table & opening Evaluation Console ==="
uv run keelci dashboard --db-path "$DB_PATH"
