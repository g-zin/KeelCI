```text
                    ##  ##   ######   ######   ##        #####   ######
                    ## ##    ##       ##       ##       ##         ##
                    ####     #####    #####    ##       ##         ##
                    ## ##    ##       ##       ##       ##         ##
                    ##  ##   ######   ######   ######    #####   ######
```

<p align="center">
  <a href="https://github.com/g-zin/KeelCI/releases/tag/v0.2.0"><img src="https://img.shields.io/badge/version-0.2.0-0D9488" alt="Version: 0.2.0" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white" alt="Python 3.12+" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-2EA44F" alt="License: Apache-2.0" /></a>
  <a href="https://github.com/g-zin/KeelCI/actions/workflows/ci.yml"><img src="https://github.com/g-zin/KeelCI/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="./pyproject.toml"><img src="https://img.shields.io/badge/typing-mypy%20strict-2563EB" alt="Typing: mypy strict" /></a>
  <a href="./docs/BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/tests-1%2C197%20passing-2EA44F" alt="Tests: 1,197 Passing" /></a>
</p>

<p align="center">
  <a href="./examples/">Examples</a> ·
  <a href="./docs/CLI.md">CLI Reference</a> ·
  <a href="./docs/MATH.md">Math</a> ·
  <a href="./docs/BENCHMARK_REPORT.md">Benchmarks</a>
</p>

KeelCI is a deterministic CI gate and visual evaluation console for [Harbor](https://harborframework.com/) AI agent benchmarks. On every model upgrade, prompt revision, or MCP tool update, KeelCI compares a candidate agent against a locked baseline and answers three questions:

1. **Does it solve more tasks?** — Accuracy change vs. baseline
2. **Does it cost less?** — Per-task cost (USD) and token usage vs. baseline
3. **Is it safe — and how much compute did we save?** — Instant safety boundaries and anytime-valid early stopping

<p align="center">
  <img src="docs/assets/keelci_workflow.svg" alt="How KeelCI Works" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/dashboard_preview.svg" alt="KeelCI Evaluation Console" width="100%" />
</p>

---

## Key Features

- **Anytime-Valid Early Stopping:** Halts regressed agent runs early while bounding false alarms at `<= 5%`, saving up to `91%` of evaluation GPU compute.
- **Configuration Lock & Drift Check:** Seals models, prompts, MCP tool schemas/descriptions, sandboxes, and verifiers (`keelci lock` / `keelci diff`) to catch silent contract drift before launching containers.
- **Interactive Evaluation Console:** Self-contained offline HTML5/SVG dashboard (`keelci dashboard`) with executive verdict cards, clickable Outcome Map, side-by-side Execution Trace Diff, and risk curves.
- **Deterministic Safety & Causal Attribution:** Enforces hard safety boundaries at Task #1, localizes regressions across Model, Harness, Tools, and Scorer (`keelci blame`), and safely prunes redundant controls (`keelci prune`).

---

## Installation

Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/g-zin/KeelCI.git
cd KeelCI
uv sync --extra dev
```

For live Dockerized Harbor runs, include the optional Harbor extra:

```bash
uv sync --extra harbor
```

---

## Quick Start

**1. Run a Configuration Lock & Drift Check** (see [`examples/mcp_contract_drift/`](./examples/mcp_contract_drift/)):

```bash
bash examples/mcp_contract_drift/run.sh
```

**2. Gate a Harbor evaluation run** (live plugin or offline replay — see [`examples/harbor_live_gate/`](./examples/harbor_live_gate/)):

```bash
# Live early-stopping gate inside Harbor
harbor run --plugin keelci.harbor.plugin:KeelCIPlugin \
  --pk baseline_job_dir=./harbor_runs/baseline \
  --pk db_path=./reports/pr_run.duckdb \
  --pk gate_run_id=pr-42

# Or offline replay on saved Harbor job directories
uv run keelci gate --baseline ./harbor_runs/baseline --candidate ./harbor_runs/candidate
```

**3. Open the Interactive Evaluation Console:**

```bash
uv run keelci dashboard --dir ./reports
```

---

## Benchmarks

Verified live on an **RTX 5090** with **Harbor 0.26.0 + Ollama** (`qwen3-coder:30b` baseline, no external judge model):

- **Real Model Upgrade (`qwen3-coder:30b` → `qwen4`, 320 BFCL tasks):** Passed all `320/320` tasks with `0` false alarms, surfacing **`+56.9%` higher solve rate** (`28.1%` → `85.0%`) and **`-$0.0038` lower cost per task**.
- **BFCL-320 10-PR Suite (1 baseline + 10 PRs, 3,520 planned tasks):** `6 / 6 (100%)` real regressions caught (including Task #1 hard safety halt), `0 / 3 (0.0%)` false alarms across `960` safe control tasks, **`91.3%` compute saved** (`$24.08` GPU saved).
- **LiteCoder-rl (35 tasks) & Custom MCP Suite (10 tasks):** Early-stopped model downgrades at `18/35` (`48.6%` saved) and `9/10` (`10.0%` saved) with `0%` false alarms on safe controls.

<p align="center">
  <img src="docs/assets/bfcl320_live_results.svg" alt="KeelCI Live BFCL-320 Benchmark Results" width="100%" />
</p>

See [`docs/BENCHMARK_REPORT.md`](./docs/BENCHMARK_REPORT.md) for full live GPU suite tables and reproduction commands.

---

## Documentation

| Guide | Description |
|---|---|
| [`examples/`](./examples/) | Runnable examples for MCP drift checks, custom evals, GitHub PR gating, and live Harbor gating |
| [`docs/CLI.md`](./docs/CLI.md) | All 10 CLI commands, `git diff` vs. `keelci diff`, and exit codes `0–6` |
| [`docs/MATH.md`](./docs/MATH.md) | Anytime-valid e-processes, Paired ONS betting, Vovk–Wang & worked derivations |
| [`docs/BENCHMARK_REPORT.md`](./docs/BENCHMARK_REPORT.md) | Live RTX 5090 GPU benchmark results across all 4 suites |
| [`CONTRIBUTING.md`](./CONTRIBUTING.md) | Development setup, strict lint/typing/test gates, and PR guidelines |
| [`SECURITY.md`](./SECURITY.md) | Security design principles and vulnerability reporting |

---

## License

Apache License 2.0 — see [`LICENSE`](./LICENSE). Maintained by **Ghsoun Zin** ([`@g-zin`](https://github.com/g-zin)).
