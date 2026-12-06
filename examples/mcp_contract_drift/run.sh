#!/usr/bin/env bash
set -euo pipefail

EXAMPLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

uv run keelci lock \
  --model ollama/qwen3-coder:30b \
  --harness qwen-coder \
  --tools-json "$EXAMPLE_DIR/tools_base.json" \
  --output "$TMP_DIR/baseline.lock.yaml"

uv run keelci lock \
  --model ollama/qwen3-coder:30b \
  --harness qwen-coder \
  --tools-json "$EXAMPLE_DIR/tools_cand.json" \
  --output "$TMP_DIR/candidate.lock.yaml"

echo "=== Clean diff (expected exit 0) ==="
uv run keelci diff "$TMP_DIR/baseline.lock.yaml" "$TMP_DIR/baseline.lock.yaml"

echo ""
echo "=== Silent UTC -> local contract shift (expected exit 3) ==="
set +e
uv run keelci diff "$TMP_DIR/baseline.lock.yaml" "$TMP_DIR/candidate.lock.yaml"
RC=$?
set -e
echo "Exit code: $RC"
test "$RC" -eq 3
