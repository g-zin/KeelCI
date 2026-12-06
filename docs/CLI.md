# KeelCI CLI Reference

Complete reference for all 10 KeelCI commands, exit codes, and CI workflows.

---

## `git diff` vs. `keelci diff`

`git diff` reports textual source changes, whereas `keelci diff` inspects behavioral and contract invariants across all 5 evaluation layers (Model, Harness, Tools/MCP, Environment, Scorer):

| Change Type | `git diff` | **KeelCI** |
|---|---|---|
| Silent MCP tool wording change (`UTC` → `local`) | Appears as a minor documentation edit | **Blocked by drift check** (`keelci diff`, Exit `3`) before launching containers |
| Model upgrade or prompt regression | Passes unit tests; runs full 320-task suite | **Halts early in ~15–30 tasks**, saves **90%+ GPU compute**, isolates tool-call diff |
| Unsafe action (e.g., reading `/etc/shadow`) | Not detected | **Halted immediately at Task #1** via deterministic safety boundaries |
| Accurate output with 6× redundant tool calls | Missed by accuracy-only benchmarks | **Blocked on Cost Spike** before exhausting compute budget |
| Non-functional prompt refinement (Safe PR) | No empirical regression guarantee | **Passes all tasks cleanly** (`0.0%` false alarms across 960 control tasks) |

---

## Commands

| Command | Summary | Common Options |
|---|---|---|
| `keelci version` | Print installed package version (`keelci 0.2.0`). | — |
| `keelci lock` | Seal model, harness, MCP tools, sandbox, and verifier into a tamper-evident `harness.lock.yaml` (auto-redacts secrets). | `--task-toml`, `--job-config`, `--prompts`, `--tools-json`, `--verifier`, `--constraints`, `--output` |
| `keelci diff` | Tamper-verify and compare two lockfiles across all 5 layers, catching wire-schema, NL contract, and verifier drift. | `--json`, `--strict-probes/--no-strict-probes` |
| `keelci baseline` | Push and pull immutable versioned baselines across `local`, `github`, or `oci` backends. | `push --tag`, `pull --expected-sha256`, `--backend` |
| `keelci gate` | Run the anytime-valid early-stopping gate on saved Harbor runs (or live via `harbor run --plugin keelci`). | `--baseline`, `--candidate`, `--db-path`, `--gate-run-id`, `--sarif`, `--pr-card`, `--json` |
| `keelci dashboard` | Generate and auto-open the offline multi-PR HTML5/SVG Evaluation Console from a DuckDB store or report directory. | `--db-path`, `--dir`, `--manifest`, `--html`, `--open/--no-open`, `--json` |
| `keelci report` | Export single-PR HTML dashboard, GitHub Markdown PR card, OASIS SARIF 2.1.0, and Harbor `metric.py`. | `--gate-run-id`, `--db-path`, `--html`, `--sarif`, `--pr-card`, `--harbor-metric`, `--json` |
| `keelci calibrate` | Run Monte Carlo calibration confirming Dual-Anchor false-alarm rate remains `<= alpha`. | `--trials` (`10000`), `--tasks` (`50`), `--seed` (`42`), `--alpha` (`0.05`) |
| `keelci blame` | Isolate scorer drift (`harbor job regrade`), compute 2nd-order Shapley–Taylor attribution, and run EWMA/CUSUM turn-onset detection. | `--regrade-only`, `--cells-json`, `--changepoint-json`, `--detector`, `--json` |
| `keelci prune` | Evaluate harness control removal under a locked 50/30/20 `SuiteLock` partition (Mode-A binary or Mode-B continuous non-inferiority). | `--control-id`, `--suite-lock`, `--mode`, `--use-canary`, `--json` |

---

## Exit Codes (`src/keelci/protocols.py`)

| Code | Name | Meaning |
|---:|---|---|
| `0` | `OK` | Clean pass — safe to merge (`no drift`). |
| `1` | `DRIFT_DETECTED` | Regression or hard safety rule violation blocked the candidate run. |
| `2` | `USAGE_CONFIG` | Invalid CLI/config input, tampered lockfile, or underpowered sample-size floor. |
| `3` | `CONTRACT_MISMATCH` | Blocking MCP tool contract shift or verifier/scorer drift detected by `keelci diff`. |
| `4` | `INCONCLUSIVE` | Insufficient overlapping task pairs or budget cap reached without crossing boundary. |
| `5` | `INFRA_ERROR` | Harbor/Docker/OOM infrastructure or baseline I/O failure outside agent behavior. |
| `6` | `OVERFIT_OR_STALE` | Holdout audit budget exhausted (`K_max = 5`) or overfitting gap detected during pruning. |

---

## Common Workflows

### Configuration Lock & Drift Check
```bash
uv run keelci lock --model ollama/qwen3-coder:30b --harness qwen-coder \
  --tools-json examples/mcp_contract_drift/tools_base.json \
  --output baseline.lock.yaml

uv run keelci diff baseline.lock.yaml candidate.lock.yaml --json
```

### Live Early-Stopping Gate in Harbor
```bash
uv sync --extra harbor
harbor run \
  -d bfcl@1.0 -a qwen-coder -m openai/qwen3-coder:30b \
  --plugin keelci.harbor.plugin:KeelCIPlugin \
  --pk baseline_job_dir=./harbor_runs/baseline \
  --pk db_path=./reports/pr_run.duckdb \
  --pk gate_run_id=pr-42 \
  --pk constraints=./examples/harbor_live_gate/constraints.yaml
```

### Offline Replay & Evaluation Console
```bash
uv run keelci gate \
  --baseline ./harbor_runs/baseline \
  --candidate ./harbor_runs/candidate \
  --db-path ./reports/pr_run.duckdb \
  --gate-run-id pr-42

uv run keelci dashboard --dir ./reports
```

### Calibration Verification
```bash
uv run keelci calibrate --trials 10000 --tasks 50 --seed 42 --json
```
