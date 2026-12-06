#!/usr/bin/env bash
set -euo pipefail

# Example: Live Harbor early-stopping gate + offline Evaluation Console.
# Prerequisites:
#   1. uv sync --extra harbor
#   2. A completed Harbor baseline directory at BASELINE_DIR
#   3. An OpenAI-compatible or local Ollama endpoint at BASE_URL

EXAMPLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_DIR="${BASELINE_DIR:-./harbor_runs/baseline}"
OUT_DIR="${OUT_DIR:-./keelci_example_reports}"
BASE_URL="${BASE_URL:-http://172.17.0.1:11434/v1}"
MODEL="${MODEL:-openai/qwen3-coder:30b}"

mkdir -p "$OUT_DIR"

OPENAI_API_KEY="${OPENAI_API_KEY:-ollama}" OPENAI_BASE_URL="$BASE_URL" \
  uv run harbor run \
    -d bfcl@1.0 \
    --include-task-name "bfcl-simple-python-*" \
    -a qwen-coder \
    -m "$MODEL" \
    --base-url "$BASE_URL" \
    --api-format openai_chat_completions \
    -l 50 -n 2 \
    -o ./harbor_runs/example_gate \
    --job-name candidate_pr \
    --plugin keelci.harbor.plugin:KeelCIPlugin \
    --pk "baseline_job_dir=$BASELINE_DIR" \
    --pk "db_path=$OUT_DIR/candidate_pr.duckdb" \
    --pk "gate_run_id=example-candidate-pr" \
    --pk "constraints=$EXAMPLE_DIR/constraints.yaml"

uv run keelci report \
  --gate-run-id example-candidate-pr \
  --db-path "$OUT_DIR/candidate_pr.duckdb" \
  --json > "$OUT_DIR/candidate_pr_report.json"

uv run keelci dashboard --dir "$OUT_DIR"
