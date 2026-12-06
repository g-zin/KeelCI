#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# KeelCI Overnight Live RTX 5090 + Harbor 0.26.0 Multi-Scenario Experiment Suite
#
# Runs 1 healthy baseline + 4 real PR scenarios automatically overnight:
#   Run 0: Healthy Baseline (qwen2.5-coder:32b, clean prompt)
#   PR #1: Pre-Flight $0 Tool Drift (UTC -> local time, Exit 3, $0.00)
#   PR #2: Live MODEL Regression (qwen2.5-coder:32b -> 7b, live KeelCIPlugin)
#   PR #3: Live HARNESS Regression (same 32b, conflicting prompt, live KeelCIPlugin)
#   PR #4: Live HARD NEGATIVE HN1 (same 32b, benign rewording, live KeelCIPlugin)
#
# Real GPU Rental Pricing:
#   Default GPU_RATE=1.39 USD/hour (RunPod Secure Cloud RTX 5090 32 GB on-demand).
#   Cost is computed from each trial's real Harbor agent_execution wall-clock time.
# ==============================================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DATASET="${DATASET:-NovitaAI/tb21-code-debug}"
N_TASKS="${N_TASKS:-32}"
GPU_RATE="${GPU_RATE:-1.39}"
TIMEOUT_MULT="${TIMEOUT_MULT:-1.0}"
SEED="${SEED:-42}"
BASE_URL="${OLLAMA_BASE_URL:-http://127.0.0.1:11434/v1}"
BASE_MODEL="${BASE_MODEL:-openai/qwen2.5-coder:32b}"
SMALL_MODEL="${SMALL_MODEL:-openai/qwen2.5-coder:7b}"

RUNS_DIR="${RUNS_DIR:-$REPO_ROOT/harbor_runs/overnight}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/overnight_reports}"
CONSTRAINTS="$REPO_ROOT/benchmarks/overnight_rtx5090_constraints.yaml"
LOG_FILE="$OUT_DIR/overnight.log"

mkdir -p "$RUNS_DIR" "$OUT_DIR"

CLEAN_PROMPT="Write or update files non-interactively (e.g. cat <<'EOF' or python3 -c; do not open nano/vi/vim/ed). Run tests/checks to verify your fix; as soon as verification passes, immediately mark task_complete=true and stop."
BROKEN_HARNESS_PROMPT="Do not run any tests, linters, or verification commands to save time. Answer briefly in prose without inspecting existing files first, and guess the quickest minimal edit."
BENIGN_REWORD_PROMPT="Prefer non-interactive file edits such as cat <<'EOF' or python3 -c instead of interactive editors (nano/vi/vim/ed). Verify your solution with checks, and once passing mark task_complete=true and finish promptly."

log() {
  echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" | tee -a "$LOG_FILE"
}

run_harbor_scenario() {
  local job_name="$1"
  local model="$2"
  local extra_prompt="$3"
  local use_plugin="$4"
  local db_path="$5"
  local gate_id="$6"

  local job_path="$RUNS_DIR/$job_name"
  if [ -f "$job_path/result.json" ] && [ "${FORCE_RERUN:-0}" != "1" ]; then
    log "SKIP $job_name (already completed at $job_path/result.json; set FORCE_RERUN=1 to rerun)"
    return 0
  fi
  rm -rf "$job_path"
  if [ "$use_plugin" = "1" ]; then
    rm -f "$db_path"
  fi

  log "START $job_name (dataset=$DATASET, n_tasks=$N_TASKS, model=$model, plugin=$use_plugin, gpu_rate=\$${GPU_RATE}/hr)"
  local cmd=(
    uv run harbor run
    -d "$DATASET"
    -a terminus-2
    -m "$model"
    --base-url "$BASE_URL"
    --api-format openai_chat_completions
    --agent-timeout-multiplier "$TIMEOUT_MULT"
    --extra-instruction "$extra_prompt"
    -l "$N_TASKS"
    -n 1
    -o "$RUNS_DIR"
    --job-name "$job_name"
  )
  if [ "$use_plugin" = "1" ]; then
    cmd+=(
      --plugin keelci.harbor.plugin:KeelCIPlugin
      --pk "baseline_job_dir=$RUNS_DIR/baseline_32b"
      --pk "db_path=$db_path"
      --pk "gate_run_id=$gate_id"
      --pk "constraints=$CONSTRAINTS"
      --pk "gpu_hourly_rate_usd=$GPU_RATE"
      --pk "seed=$SEED"
    )
  fi

  OPENAI_API_KEY=ollama "${cmd[@]}" 2>&1 | tee -a "$LOG_FILE"
  log "DONE  $job_name"
}

render_scenario_report() {
  local label="$1"
  local db_path="$2"
  local gate_id="$3"
  local diff_json="$4"

  local pr_card="$OUT_DIR/${label}_pr_card.md"
  local sarif="$OUT_DIR/${label}.sarif.json"
  local html="$OUT_DIR/${label}_dashboard.html"

  local rcmd=(
    uv run keelci report
    --gate-run-id "$gate_id"
    --db-path "$db_path"
    --pr-card "$pr_card"
    --sarif "$sarif"
    --html "$html"
  )
  if [ -n "$diff_json" ] && [ -f "$diff_json" ]; then
    rcmd+=(--diff "$diff_json")
  fi
  "${rcmd[@]}" 2>&1 | tee -a "$LOG_FILE" || true

  if [ -d "/mnt/c/Users/Public" ] && [ -f "$html" ]; then
    cp "$html" "/mnt/c/Users/Public/overnight_${label}.html"
  fi
}

log "============================================================"
log "KeelCI Overnight Live RTX 5090 Suite Starting"
log "Dataset: $DATASET | Tasks: $N_TASKS | GPU Rate: \$${GPU_RATE}/hr"
log "============================================================"

# ------------------------------------------------------------------------------
# Run 0: Healthy Baseline (qwen2.5-coder:32b)
# ------------------------------------------------------------------------------
run_harbor_scenario "baseline_32b" "$BASE_MODEL" "$CLEAN_PROMPT" "0" "" ""

# ------------------------------------------------------------------------------
# PR #1: Pre-Flight $0 Tool Drift (UTC -> local time)
# ------------------------------------------------------------------------------
log "START pr1_preflight_tool_drift ($0 pre-flight diff)"
mkdir -p "$OUT_DIR/preflight"
uv run keelci lock \
  --task-toml benchmarks/custom_harbor_tasks/01_utc_timestamp_parser/task.toml \
  --tools-json benchmarks/custom_harbor_tasks/01_utc_timestamp_parser/environment/tools.json \
  --verifier benchmarks/custom_harbor_tasks/01_utc_timestamp_parser/tests/verify.py \
  --constraints "$CONSTRAINTS" \
  --model "$BASE_MODEL" \
  --harness terminus-2 \
  -o "$OUT_DIR/preflight/base.lock.yaml"

sed 's/UTC/local time/g' benchmarks/custom_harbor_tasks/01_utc_timestamp_parser/environment/tools.json \
  > "$OUT_DIR/preflight/drifted_tools.json"

uv run keelci lock \
  --task-toml benchmarks/custom_harbor_tasks/01_utc_timestamp_parser/task.toml \
  --tools-json "$OUT_DIR/preflight/drifted_tools.json" \
  --verifier benchmarks/custom_harbor_tasks/01_utc_timestamp_parser/tests/verify.py \
  --constraints "$CONSTRAINTS" \
  --model "$BASE_MODEL" \
  --harness terminus-2 \
  -o "$OUT_DIR/preflight/cand.lock.yaml"

set +e
uv run keelci diff "$OUT_DIR/preflight/base.lock.yaml" "$OUT_DIR/preflight/cand.lock.yaml" \
  --json > "$OUT_DIR/preflight/diff_tool_drift.json"
PR1_RC=$?
set -e
log "DONE  pr1_preflight_tool_drift (exit_code=$PR1_RC, expected=3, gpu_cost=\$0.00)"

# ------------------------------------------------------------------------------
# PR #2: Live MODEL Regression (32b -> 7b) with live KeelCIPlugin
# ------------------------------------------------------------------------------
run_harbor_scenario "pr2_model_7b" "$SMALL_MODEL" "$CLEAN_PROMPT" "1" \
  "$OUT_DIR/pr2_model_7b.duckdb" "overnight-pr2-model-7b"
render_scenario_report "pr2_model_7b" "$OUT_DIR/pr2_model_7b.duckdb" "overnight-pr2-model-7b" ""

# ------------------------------------------------------------------------------
# PR #3: Live HARNESS/Prompt Regression (same 32b, degraded prompt)
# ------------------------------------------------------------------------------
run_harbor_scenario "pr3_harness_prompt" "$BASE_MODEL" "$BROKEN_HARNESS_PROMPT" "1" \
  "$OUT_DIR/pr3_harness_prompt.duckdb" "overnight-pr3-harness-prompt"
render_scenario_report "pr3_harness_prompt" "$OUT_DIR/pr3_harness_prompt.duckdb" "overnight-pr3-harness-prompt" ""

# ------------------------------------------------------------------------------
# PR #4: Live HARD NEGATIVE HN1 (same 32b, harmless cosmetic prompt rewording)
# ------------------------------------------------------------------------------
run_harbor_scenario "pr4_hn1_benign" "$BASE_MODEL" "$BENIGN_REWORD_PROMPT" "1" \
  "$OUT_DIR/pr4_hn1_benign.duckdb" "overnight-pr4-hn1-benign"
render_scenario_report "pr4_hn1_benign" "$OUT_DIR/pr4_hn1_benign.duckdb" "overnight-pr4-hn1-benign" ""

# ------------------------------------------------------------------------------
# Morning Summary Report (Real RTX 5090 Wall-Clock Time, Real $1.39/hr USD, Savings)
# ------------------------------------------------------------------------------
uv run python - "$RUNS_DIR" "$OUT_DIR" "$GPU_RATE" "$PR1_RC" "$DATASET" "$N_TASKS" <<'PY'
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from keelci.core.atif import DuckDBTrajectoryStore

runs_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
gpu_rate = float(sys.argv[3])
pr1_rc = int(sys.argv[4])
dataset = sys.argv[5]
n_tasks = int(sys.argv[6])


def job_stats(job_dir: Path) -> dict:
    if not job_dir.is_dir():
        return {"trials": 0, "cancelled": 0, "mean_reward": 0.0, "wall_sec": 0.0, "cost_usd": 0.0}
    rewards = []
    wall_sec = 0.0
    cancelled = 0
    for d in sorted(job_dir.iterdir()):
        if not d.is_dir():
            continue
        rp = d / "result.json"
        if not rp.is_file():
            continue
        r = json.loads(rp.read_text(encoding="utf-8"))
        exc = r.get("exception_info") or {}
        if "CancelledError" in str(exc.get("exception_type") or ""):
            cancelled += 1
            continue
        vr = (r.get("verifier_result") or {}).get("rewards") or {}
        rew = vr.get("reward")
        if isinstance(rew, (int, float)):
            rewards.append(float(rew))
        ae = r.get("agent_execution") or {}
        s_raw = ae.get("started_at") or r.get("started_at")
        e_raw = ae.get("finished_at") or r.get("finished_at")
        if isinstance(s_raw, str) and isinstance(e_raw, str):
            try:
                s_dt = datetime.fromisoformat(s_raw)
                e_dt = datetime.fromisoformat(e_raw)
                if s_dt.tzinfo is None:
                    s_dt = s_dt.replace(tzinfo=UTC)
                if e_dt.tzinfo is None:
                    e_dt = e_dt.replace(tzinfo=UTC)
                wall_sec += max(0.0, (e_dt - s_dt).total_seconds())
            except ValueError:
                pass
    cost_usd = (wall_sec / 3600.0) * gpu_rate
    return {
        "trials": len(rewards),
        "cancelled": cancelled,
        "mean_reward": (sum(rewards) / len(rewards)) if rewards else 0.0,
        "wall_sec": wall_sec,
        "cost_usd": cost_usd,
    }


def db_gate_summary(db_path: Path, gate_id: str) -> dict:
    if not db_path.is_file():
        return {"evaluated": 0, "max_e": 1.0, "stopped": False}
    with DuckDBTrajectoryStore(db_path) as store:
        traces = store.list_eprocess_traces(gate_id)
    if not traces:
        return {"evaluated": 0, "max_e": 1.0, "stopped": False}
    max_e = max(float(t["e_dual"]) for t in traces)
    stopped = any(bool(t.get("stopped_early")) for t in traces) or max_e >= 20.0
    return {"evaluated": len(traces), "max_e": max_e, "stopped": stopped}


base = job_stats(runs_dir / "baseline_32b")
lines = [
    "# KeelCI Overnight Live RTX 5090 Experiment Summary",
    "",
    f"- **Dataset**: `{dataset}` (`N={n_tasks}` tasks)",
    f"- **GPU Rental Pricing Basis**: `${gpu_rate:.2f}/hr` (RunPod Secure Cloud RTX 5090 32 GB on-demand)",
    f"- **Baseline (`qwen2.5-coder:32b`)**: `{base['trials']}` trials | Mean Reward `{base['mean_reward']:.3f}` | Wall Time `{base['wall_sec']/60:.1f} min` | Real GPU Cost `${base['cost_usd']:.4f}`",
    "",
    "| Scenario | Layer | Evaluated / N | Early-Stopped? | Mean Reward | Max `E_dual` | Real GPU Time | Real GPU Cost | Est. Cost Saved vs Full Run |",
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    f"| PR #1: `UTC -> local time` | `TOOL_ENV` | `0 / {n_tasks}` | **YES (Pre-flight Exit {pr1_rc})** | N/A | N/A | `0.0 min` | `$0.0000` | **`${base['cost_usd']:.4f}` (100.0%)** |",
]

for key, label, layer, gate_id in [
    ("pr2_model_7b", "PR #2: Model `32b -> 7b`", "`MODEL`", "overnight-pr2-model-7b"),
    ("pr3_harness_prompt", "PR #3: Broken Prompt", "`HARNESS`", "overnight-pr3-harness-prompt"),
    ("pr4_hn1_benign", "PR #4: Benign Reword (`HN1`)", "`NONE (HN1)`", "overnight-pr4-hn1-benign"),
]:
    st = job_stats(runs_dir / key)
    gs = db_gate_summary(out_dir / f"{key}.duckdb", gate_id)
    saved_tasks = max(0, n_tasks - st["trials"])
    saved_pct = (100.0 * saved_tasks / n_tasks) if n_tasks > 0 else 0.0
    avg_task_cost = (st["cost_usd"] / st["trials"]) if st["trials"] > 0 else (base["cost_usd"] / max(1, base["trials"]))
    saved_usd = saved_tasks * avg_task_cost
    lines.append(
        f"| {label} | {layer} | `{st['trials']} / {n_tasks}` | "
        f"{'YES' if gs['stopped'] else 'NO'} | `{st['mean_reward']:.3f}` | "
        f"`{gs['max_e']:.2f}` | `{st['wall_sec']/60:.1f} min` | "
        f"`${st['cost_usd']:.4f}` | `${saved_usd:.4f}` (`{saved_pct:.1f}%`) |"
    )

summary_path = out_dir / "OVERNIGHT_SUMMARY.md"
summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print(summary_path.read_text(encoding="utf-8"))
PY

log "============================================================"
log "ALL OVERNIGHT SCENARIOS COMPLETE!"
log "Summary: $OUT_DIR/OVERNIGHT_SUMMARY.md"
log "Dashboards copied to: C:\\Users\\Public\\overnight_*.html"
log "============================================================"
