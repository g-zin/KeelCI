#!/usr/bin/env bash
set -euo pipefail

# Real GitHub Agent Repo PR Workflow Demo using SWE-agent/mini-swe-agent.
# Clones https://github.com/SWE-agent/mini-swe-agent.git into a temporary
# working directory (or uses --repo-dir / --offline-fixture), seals
# baseline.lock.yaml, simulates 4 PR branches/scenarios (Safe mini.yaml edit,
# Retry-Loop Regression, HARD_BOUNDARY /etc/shadow violation, and Pre-Flight
# Exit 3 bash tool contract drift), and generates PR cards + SARIF + HTML console.

EXAMPLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${1:-$(mktemp -d)}"

if [ $# -ge 1 ]; then
  shift
fi

uv run python "$EXAMPLE_DIR/demo_mini_swe_agent.py" --work-dir "$WORK_DIR" "$@"
