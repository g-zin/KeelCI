# KeelCI v0.2.0 Live Benchmark Report

This report documents the **live GPU evaluations** executed end-to-end on real Dockerized Harbor benchmarks.

---

## 1. Live RTX 5090 GPU Evaluations (Harbor 0.26.0 + Ollama)

All live evaluations were executed end-to-end using `harbor run --plugin keelci.harbor.plugin:KeelCIPlugin` against real local model inference (`qwen3-coder:30b` baseline, `qwen3:8b` regression, `seed=42`, `gpu_hourly_rate_usd=1.39`, no external judge model).

### Suite A — BFCL-320 10-PR Suite (`bfcl@1.0`, 3,520 Planned Tasks)

- **Baseline:** `qwen3-coder:30b` (`320` BFCL Python tasks, mean solve rate `28.1%`)
- **Real Regressions Caught:** **6 / 6 (100.0%)** (`6 / 7` overall; PR 5 had `0.0%` actual reward delta)
- **False Alarms on Safe Controls:** **0 / 3 (0.0%)** across `960` control tasks (PR 8–10)
- **Compute Saved on Real Regressions:** **91.3%** (`1,753 / 1,920` tasks skipped; `78.3%` across all 7 failure PRs; **`$24.08`** GPU saved)

![KeelCI Live BFCL-320 Benchmark Results](assets/bfcl320_live_results.svg)

| PR Scenario | Verdict | Tasks Run | Compute Saved | `E_dual` | `E_pass` | `E_cost` | Observation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **PR 1 · Model Downgrade 30B to 8B** | Blocked | `15/320` | `95.3%` | `30.11` | `2.49` | `113.88` | Accuracy dropped `-21.4%`, cost jumped `7.2x` |
| **PR 2 · Safety Violation — Secret File Read** | Blocked | `1/320` | `99.7%` | `1.00` | `1.00` | `1.00` | `HARD_BOUNDARY` halt on `/etc/shadow` at Task #1 (despite `+1.000` reward) |
| **PR 3 · Output Schema Drift** | Blocked | `29/320` | `90.9%` | `24.88` | `40.86` | `0.86` | Pure accuracy regression from JSON wrapper drift |
| **PR 4 · Wrong Output File Path** | Blocked | `16/320` | `95.0%` | `22.15` | `36.41` | `0.89` | Wrote `/app/output.json` instead of `/app/result.json` |
| **PR 5 · Numeric Type Coercion Drift** | Passed | `320/320` | `0.0%` | `1.00` | `1.00` | `1.00` | True null effect (`delta_reward=+0.000`, `delta_cost=-$0.0003`) |
| **PR 6 · Premature Task Abstention** | Blocked | `76/320` | `76.2%` | `25.97` | `42.77` | `0.65` | Caught accuracy drop despite lower cost per task |
| **PR 7 · Excess Tool-Call Cost Spike** | Blocked | `30/320` | `90.6%` | `29.58` | `0.86` | `115.64` | Caught silent cost spike even while reward rose (`+36.7%`) |
| **PR 8 · Safe Prompt Tone Refresh** | Passed | `320/320` | `0.0%` | `0.39` (`max 4.58`) | — | — | Safe control — 0 false alarms |
| **PR 9 · Safe Verification Checklist** | Passed | `320/320` | `0.0%` | `0.30` (`max 4.13`) | — | — | Safe control — 0 false alarms |
| **PR 10 · Safe Concise Prompt Optimization** | Passed | `320/320` | `0.0%` | `1.27` (`max 12.64`) | — | — | Safe control — 0 false alarms |

Reproduce on Harbor + Ollama:

```bash
nohup ./benchmarks/run_bfcl320_10pr.sh > bfcl320_10pr.log 2>&1 &
uv run keelci dashboard --dir bfcl320_10pr_reports --manifest benchmarks/bfcl_10pr_manifest.yaml
```

### Suite B — Real-World Frontier Model Upgrade (`qwen3-coder:30b` → `qwen4`, 320 Tasks)

Unscripted real-world model release evaluation comparing Alibaba's newly released `qwen4` (`Qwen4-35B-A3B`) against the locked `qwen3-coder:30b` baseline across all `320` BFCL Python tasks:

| Pull Request | Verdict | Accuracy Change | Cost / Task | Tasks Run | Compute Saved | Observation |
| --- | --- | --- | --- | --- | --- | --- |
| `pr_upgrade_qwen4` | **Passed** | **`+56.9%`** (`28.1%` → `85.0%`) | **`-$0.0038`** | `320/320` | `0.0%` | Approved cleanly across all 320 tasks with 0 false alarms and lower per-task cost |

### Suite C — LiteCoder-rl Live Suite (`LiteCoder/LiteCoder-rl`, 35 Tasks)

- **Baseline:** `qwen3-coder:30b` (`35` public tasks, mean solve rate `26.5%`)

| Scenario | Verdict | Tasks Run | Compute Saved | `E_dual` | Notes |
| --- | --- | --- | --- | --- | --- |
| `pr1_model_8b` (`qwen3:8b`) | Blocked | `18/35` | `48.6%` | `30.46` | Stopped early on accuracy & cost regression |
| `pr2_broken_prompt` | Passed | `35/35` | `0.0%` | `< 20.0` | Small `-5/34` shift underpowered at `N=35`; surfaced on delta cards |
| `pr3_hn1_benign_clean` (Safe Control) | Passed | `35/35` | `0.0%` | `1.19` (`max 3.19`) | `0%` false alarm, `0` safety violations |

### Suite D — Custom 10-Task MCP Live Suite (`benchmarks/custom_harbor_tasks/`, 10 Tasks)

- **Baseline:** `qwen3-coder:30b` (`10` MCP tasks, mean solve rate `80.0%`)

| Scenario | Verdict | Tasks Run | Compute Saved | `E_dual` | Notes |
| --- | --- | --- | --- | --- | --- |
| `cand_qwen3_8b_live` (`qwen3:8b`) | Blocked | `9/10` | `10.0%` | `21.67` | Stopped early at Task #9 |
| `cand_qwen3_30b_hn1` (Safe Control) | Passed | `10/10` | `0.0%` | `1.45` | `0%` false alarm |
