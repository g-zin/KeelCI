#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && (pwd -W 2>/dev/null || pwd))"
export WORK_DIR="${WORK_DIR:-/workspace}"
export REWARD_FILE="${REWARD_FILE:-${REWARD_PATH:-/logs/verifier/reward.json}}"

PY_BIN="${PYTHON_BIN:-}"
if [ -z "$PY_BIN" ]; then
  if command -v python3 >/dev/null 2>&1 && python3 -c "import sys" >/dev/null 2>&1; then
    PY_BIN="python3"
  else
    PY_BIN="python"
  fi
fi

exec "$PY_BIN" "$SCRIPT_DIR/verify.py" --workspace "$WORK_DIR" --reward-out "$REWARD_FILE"
