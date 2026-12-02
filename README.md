# KeelCI

**Open-source CI prototype for AI coding agents: canonical setup locking, anytime-valid early stopping, and causal attribution.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-2EA44F)](./LICENSE)
[![CI](https://github.com/g-zin/KeelCI/actions/workflows/ci.yml/badge.svg)](https://github.com/g-zin/KeelCI/actions/workflows/ci.yml)
[![Typing: mypy strict](https://img.shields.io/badge/typing-mypy%20strict-blue)](./pyproject.toml)
[![Tests: 925 Passing](https://img.shields.io/badge/tests-925%20passing-brightgreen)](#seeded-simulation--calibration-results)

---

## Motivation

Continuous integration gives software teams a fast, dependable quality signal on code changes. For AI coding agents, that signal breaks down because agent behavior depends on far more than source code—it depends on the model, system prompts, tool specifications, runtime environment, and evaluation benchmark:

$$Y_t = f(M_t, H_t, E_t, S_t)$$

A small non-code edit to any one of those components can degrade behavior while every unit test still passes. For example, changing a single MCP tool description from `"Return times in UTC."` to `"Return times in local time."` leaves schemas and unit tests untouched, yet causes downstream agents to emit wrong timestamps across tasks.

**KeelCI** (`keelci`) is an open-source prototype exploring how CI can deliver a trustworthy, cost-conscious signal for AI coding agents without relying on LLM-as-a-judge calls. It targets [Harbor](https://harborframework.com/) (`ATIF-v1.8` trajectories and `task.toml` v1.4 environments), with a pure-Python core that runs offline in CI and an optional `keelci[harbor]` adapter for live container runs.

---

## How KeelCI Works

KeelCI is organized around three CI questions for AI coding agents:

```mermaid
flowchart LR
    subgraph Q1["1. What Changed Before Running? ($0 Offline)"]
        A["task.toml · job.yaml<br/>tools.json · prompts · tests/"] --> B["keelci lock<br/>RFC 8785 JCS + SHA-256"]
        B --> C["harness.lock.yaml (v2.0)<br/>5-Layer Canonical Seal"]
        C --> D["keelci diff<br/>3-Way MCP Guard · Exit 0 / 2 / 3"]
    end

    subgraph Q2["2. When Can CI Stop a Failing Run Early?"]
        E["ATIF-v1.8 + TrialResult<br/>DuckDB 6-Table Store"] --> F["6-Axis Behavioral Fingerprint<br/>+ ConstraintRot FSA"]
        F --> G["Paired ONS Betting (η=2.2188)<br/>Vovk–Wang + Dual-Anchor (E≥20)"]
        G --> H["keelci gate / KeelCIPlugin<br/>Early Stop · Radar · SARIF 2.1.0"]
    end

    subgraph Q3["3. What Caused a Multi-Change Regression?"]
        I["$0 Scorer Regrade Bridge<br/>+ Interleaved Counterfactuals"] --> J["2nd-Order Shapley–Taylor<br/>+ CUSUM / EWMA Onset"]
        K["50/30/20 SuiteLock<br/>+ Holdout Ledger (K≤5/qtr)"] --> L["Dual-Mode Non-Inferiority<br/>+ 5-Gate Safe Rule Pruner"]
        J --> M["keelci blame · keelci prune<br/>PR Card · Static HTML/SVG Report"]
        L --> M
    end

    D --> E
    H --> I
    H --> K
```

### 1. Pre-Flight Canonical Locking & Change Flagging (`keelci lock`, `keelci diff`, `keelci baseline`)
- **Canonical 5-Layer Lockfile (`keelci.manifest`)**: Seals model config, harness prompts/rules, MCP tool contracts, container environment (`task.toml`), and verifier `tests/` into `harness.lock.yaml` (v2.0) using RFC 8785 (JCS) canonical JSON and POSIX-normalized SHA-256 hashing. Automatically redacts credentials in `base_url` and sensitive parameters.
- **3-Way MCP Tool Contract Guard (`keelci.manifest.tool_contract`, `probe_runner`)**:
  1. **Wire schema** (`wire_schema_sha256`): prose-stripped `inputSchema`/`outputSchema` + `MCPAnnotations`.
  2. **Natural-language contract** (`nl_desc_sha256`): ordered scanner for timezone, unit, negation, numeric-bound, and clause-order shifts (e.g., `"UTC"` → `"local"`), paired with token-Jaccard scope classification.
  3. **Read-only behavioral probe** (`golden_probe_sha256`): enforces a pre-call safety invariant (`fixture_server` or `readOnlyHint=true` with `destructiveHint!=true`; blocks unsafe mutating tools with exit code `2`) and hashes scrubbed return-shape ASTs.
- **Constraints & Immutable Baselines (`keelci.manifest.constraints`, `keelci.core.baseline_store`)**: Parses 3-tier `constraints.yaml` rules (`HARD_BOUNDARY`, `SOFT_ORG_POLICY`, `FACT_CANARY`) and pushes/pulls `lock_sha256`-verified baselines across local, GitHub Releases, and OCI/GHCR backends.

### 2. Sequential Anytime-Valid Early Stopping (`keelci gate`, `keelci calibrate`, `KeelCIPlugin`)
- **Trajectory Flight Recorder (`keelci.core.atif`)**: Ingests strict Pydantic `ATIF-v1.8` trajectories and `TrialResult` records into a 6-table local DuckDB store (`.keelci/keelci.duckdb`).
- **6-Axis Zero-Judge Behavioral Fingerprint (`keelci.stats.fingerprint`)**: Extracts `pass^k`, semantic patch/action metrics, `file_thrash_entropy`, `tool_error_recovery_rate`, token/cost ratios, and a thread-scoped `(session_id, trajectory_id)` `ConstraintRot` finite-state automaton tracking post-compaction rule retention (`CRR_i`).
- **Anytime-Valid Sequential E-Process (`keelci.stats.eprocess`)**: Evaluates tasks sequentially using Paired ONS Betting ($\eta = \frac{2}{2 - \ln 3} \approx 2.21880$), Vovk–Wang weighted merging ($0.60 / 0.25 / 0.15$), and Dual-Anchor averaging ($E_{\text{dual}} \ge 20.0$) so CI can peek after every task while keeping false alarms bounded at $\alpha \le 0.05$.
- **Live Early Stopping & CI Reporting (`keelci.harbor.plugin`, `keelci.cli`)**: `KeelCIPlugin` enforces deterministic $\pi$-order task evaluation and cancels remaining rollouts via Harbor `0.26.0` when $E_{\text{dual}} \ge 20.0$ or a `HARD_BOUNDARY` rule triggers. Outputs a live terminal radar, GitHub PR summary card, Harbor metric JSON, and OASIS **SARIF 2.1.0**.

### 3. Root-Cause Attribution & Overfit-Guarded Pruning (`keelci blame`, `keelci prune`, `keelci report`)
- **`$0` Scorer-Drift Isolation & Counterfactual Reruns (`keelci.harbor.regrade_bridge`, `scheduler`)**: Checks whether verifier changes alone explain a reward shift via `harbor job regrade` (`SCORER_DRIFT`, exit code `3`) before scheduling paired interleaved counterfactual cells over changed axes $N_\Delta \subseteq \{M, H, E, S\}$.
- **2nd-Order Shapley–Taylor Attribution & Onset Detection (`keelci.stats.attribution`, `changepoint`)**: Computes exact 2nd-order Shapley–Taylor attributions ($n \in \{2, 3, 4\}$, efficiency error $\le 10^{-12}$), flags destructive `MODEL × HARNESS` interactions ($\Phi_{\{M,H\}} < -2 \cdot \text{SE}$), and localizes step-onset regressions via standardized two-sided CUSUM ($k=0.5, h=4.77$) and EWMA ($\lambda=0.2, L=2.86$).
- **Dual-Mode Non-Inferiority & Safe Rule Pruning (`keelci.stats.noninferiority`, `keelci.pruner`)**: Evaluates whether legacy harness rules can be removed using Tango / Tang–Tang–Chan score bounds with hard sample-size floors (Mode-A binary) or replicate-averaged Paired Student-$t$ / Maurer–Pontil Empirical-Bernstein bounds (Mode-B continuous), guarded by a locked 50/30/20 `suite.lock.yaml` split, a hash-chained holdout audit ledger ($K_{\max}=5$/quarter), and a generalization-gap check ($|\hat{\Delta}_{\text{dev}} - \hat{\Delta}_{\text{val}}| \le 0.05$).
- **Static HTML/SVG Dashboard (`keelci.cli.html_report`)**: `keelci report --html` generates a zero-server, single-file HTML5/SVG report (no external scripts or CDNs) showing the ONS wealth curve with shaded cancelled rollouts, 6-axis health cards, Shapley–Taylor blame waterfall, and holdout burn-down meter.

---

## Seeded Simulation & Calibration Results

All statistical engines are implemented in pure Python 3.12 stdlib (no `numpy` or `scipy` runtime dependency). The current prototype is validated on deterministic offline fixtures and seeded synthetic Monte Carlo simulations—evaluating these methods empirically on historical real-world CI and agent traces is ongoing research work.

| Verification Check (Synthetic / Seeded Simulation) | Metric | Observed Result | Bound / Target |
|---|---|---:|---:|
| **Exact ONS Reference Vector** (`19/22 vs 12/22`) | $E_{\text{pass}}$ | `23.347410` | `23.347410 ± 1e-5` |
| **Vovk–Wang Composite** (concurrent cost + CRR drift) | $E_{\text{comp}}$ | `25.63` (`25.6280`) | `>= 20.0` (`25.63 ± 1e-2`) |
| **10,000-Trial MC** — Rademacher Null (`seed=42`) | `vw_fwer` | **`0.0252`** *(naive max: `0.0531`)* | `<= 0.05` |
| **10,000-Trial MC** — Heavy-Tailed Cost Null | `vw_fwer` | **`0.0187`** | `<= 0.05` |
| **10,000-Trial MC** — Correlated Clustered Null | `vw_fwer` | **`0.0132`** | `<= 0.05` |
| **10,000-Trial MC** — Seeded Regressed Alternative | Power / Compute Saved | **`1.000` / `61.59%`** | `40–70%` |
| **Shapley–Taylor Property Tests** (`Hypothesis`, $n \in \{2,3,4\}$) | Efficiency Error | **`<= 1e-12`** | `<= 1e-12` |
| **Offline Verification Suite** (`ruff` + `mypy --strict` + `pytest`) | Pass Count | **`925 / 925` passing** | `100%` |

Reproduce the 10,000-trial Monte Carlo calibration locally:

```bash
uv sync --extra dev
uv run keelci calibrate --trials 10000 --tasks 50 --seed 42 --json
```

---

## Quick Start

### Install

```bash
# Offline core + dev tools (no Harbor or Docker required)
uv sync --extra dev

# Optional: Harbor 0.26.0 adapter for live container / GPU runs
uv sync --extra dev --extra harbor
```

### 30-Second Example: Catching a Silent `"UTC"` → `"local"` Tool Edit

```bash
TMP_DIR=$(mktemp -d)
cat <<'EOF' > "$TMP_DIR/tools_base.json"
[
  {
    "name": "mcp://repo-search/query_symbols",
    "transport": "mcp-stdio",
    "description": "Query repository symbols. Return times in UTC.",
    "annotations": {"readOnlyHint": true, "destructiveHint": false},
    "inputSchema": {
      "type": "object",
      "properties": {"symbol": {"type": "string", "description": "Symbol name"}},
      "required": ["symbol"]
    }
  }
]
EOF

sed 's/Return times in UTC\./Return times in local time./' \
  "$TMP_DIR/tools_base.json" > "$TMP_DIR/tools_cand.json"

uv run keelci lock --model ollama/qwen2.5-coder:32b --harness terminus-2 \
  --tools-json "$TMP_DIR/tools_base.json" --output "$TMP_DIR/baseline.lock.yaml"

uv run keelci lock --model ollama/qwen2.5-coder:32b --harness terminus-2 \
  --tools-json "$TMP_DIR/tools_cand.json" --output "$TMP_DIR/candidate.lock.yaml"

# Flags silent UTC -> local prose drift and exits 3 (CONTRACT_MISMATCH)
uv run keelci diff "$TMP_DIR/baseline.lock.yaml" "$TMP_DIR/candidate.lock.yaml"
echo "Exit code: $?"

# Machine-readable JSON output for CI scripts
uv run keelci diff "$TMP_DIR/baseline.lock.yaml" "$TMP_DIR/candidate.lock.yaml" --json
rm -rf "$TMP_DIR"
```

### CLI Commands

| Command | Purpose |
|---|---|
| `keelci version` | Print installed KeelCI version |
| `keelci lock` | Seal `task.toml`, `job.yaml`, prompts, MCP `tools.json`, verifier `tests/`, and read-only probes into `harness.lock.yaml` |
| `keelci diff` | Compare two lockfiles with 5-layer summary cards, 3-way MCP contract diffs, probe status table, and `--json` output |
| `keelci baseline push\|pull` | Push or pull `lock_sha256`-verified baseline snapshots (`local`, `github`, `oci` / GHCR backends) |
| `keelci gate` | Run the sequential Paired ONS + Dual-Anchor drift gate with 6-axis behavioral fingerprinting & `ConstraintRot` FSA |
| `keelci report` | Generate a GitHub PR card (`--pr-card`), OASIS SARIF 2.1.0 (`--sarif`), Harbor metric JSON (`--harbor-metric`), or single-file HTML/SVG dashboard (`--html`) |
| `keelci calibrate` | Run seeded Monte Carlo FWER and early-stop savings simulations (`--trials`, `--tasks`, `--seed`, `--json`) |
| `keelci blame` | Isolate `$0` scorer drift, compute 2nd-order Shapley–Taylor attributions, and detect CUSUM/EWMA onset changepoints |
| `keelci prune` | Test rule ablations with Dual-Mode non-inferiority, locked 50/30/20 `suite.lock.yaml`, and holdout budget checks |

### Deterministic Exit Codes (`src/keelci/protocols.py`)

| Code | Name | Meaning |
|---:|---|---|
| `0` | `OK` | No blocking contract, scorer, behavioral, or holdout violation |
| `1` | `DRIFT_DETECTED` | Sequential gate crossed $E_{\text{dual}} \ge 20.0$ or a `HARD_BOUNDARY` rule fired |
| `2` | `USAGE_CONFIG` | Missing/malformed input, lockfile tamper, unsafe mutating probe, or underpowered binary split |
| `3` | `CONTRACT_MISMATCH` | Blocking 3-way MCP contract shift (`CRITICAL_*`) or `SCORER_DRIFT` |
| `4` | `INCONCLUSIVE` | Sequential gate hit budget cap without crossing threshold, or prune candidate failed a non-overfit gate |
| `5` | `INFRA_ERROR` | Container, Docker/CUDA OOM, Harbor runtime, or baseline transport I/O error |
| `6` | `OVERFIT_OR_STALE` | `SuiteLock` tamper, quarterly holdout budget exhausted ($K > 5$), or generalization gap breach ($|\hat{\Delta}_{\text{dev}} - \hat{\Delta}_{\text{val}}| > 0.05$) |

---

## Architecture & Module Map

Core modules maintain a zero-`harbor` import boundary enforced by AST tests; `harbor` is an optional extra isolated inside `src/keelci/harbor/`.

```text
src/keelci/
├── protocols.py               # KeelCIError, ExitCode (0–6), @runtime_checkable Protocol interfaces
├── manifest/
│   ├── canonical.py           # RFC 8785 JCS canonicalization, SHA-256 hashing, schema prose stripping
│   ├── schema.py              # HarnessLock v2.0 Pydantic models & 5-layer specifications
│   ├── tool_contract.py       # 3-way MCP contract diffing, 2-stage NL guard, return-shape AST
│   ├── probe_runner.py        # Pre-call read-only MCP probe safety gate, fixture & stdio runners
│   ├── constraints.py         # 3-tier behavioral constraints.yaml parser (HARD/SOFT/CANARY)
│   └── lockfile.py            # Harbor config ingestion, secret redaction, sealing & 5-axis diffing
├── core/
│   ├── atif.py                # 6-table DuckDB ATIF-v1.8 & TrialResult flight data store
│   └── baseline_store.py      # Atomic baseline push/pull (LocalDir, GitHubRelease, OCIGHCR)
├── stats/
│   ├── fingerprint.py         # 6-axis zero-judge behavioral fingerprint & thread-scoped ConstraintRot FSA
│   ├── eprocess.py            # Paired ONS Betting (η=2.21880), Vovk–Wang & Dual-Anchor sequential gate
│   ├── attribution.py         # Exact 2nd-order Shapley–Taylor interaction attribution (n ∈ {2,3,4})
│   ├── changepoint.py         # Task/step-standardized two-sided CUSUM (k=0.5,h=4.77) & EWMA (λ=0.2,L=2.86)
│   └── noninferiority.py      # Dual-Mode NI: Tango / Tang–Tang–Chan (Mode-A) & Student-t / EB (Mode-B)
├── pruner/
│   ├── partition.py           # Locked 50/30/20 SuiteLock partition & hash-chained holdout_audit.jsonl
│   └── ablator.py             # 5-gate safe rule pruner with overfit & matched-budget checks
├── harbor/
│   ├── plugin.py              # Harbor 0.26.0 KeelCIPlugin, AsyncHarbor & Local early-stop controllers
│   ├── regrade_bridge.py      # $0 harbor job regrade scorer-drift isolation bridge
│   └── scheduler.py           # Paired interleaved counterfactual cell scheduler
└── cli/
    ├── main.py                # Typer CLI (version, lock, diff, baseline, gate, report, calibrate, blame, prune)
    ├── ui.py                  # Rich 5-layer cards, Golden Probe table, Live Terminal Radar & diagnostics
    ├── reporters.py           # GitHub PR Comment Card, OASIS SARIF 2.1.0 & Harbor metric payloads
    └── html_report.py         # Zero-server single-file static HTML5/SVG dashboard renderer
benchmarks/
└── monte_carlo_calibration.py # 10,000-trial FWER & early-stop compute-savings calibration suite
```

---

## Running Checks Locally

```bash
uv sync --extra dev
uv run ruff check src tests benchmarks
uv run mypy src --strict
uv run mypy benchmarks/monte_carlo_calibration.py --strict
uv run pytest -v
```

---

## Author & License

- **Author:** **Ghsoun Zin** — [GitHub (`@g-zin`)](https://github.com/g-zin) · [LinkedIn](https://www.linkedin.com/in/ghsoun-zin)
- **License:** [Apache License 2.0](./LICENSE)
