# KeelCI Examples

Runnable, self-contained examples covering every KeelCI workflow — from zero-Harbor custom eval scripts to drop-in GitHub Actions PR gates and live Harbor GPU runs.

| Example | Requires Harbor / Docker? | What It Demonstrates | Run / Setup |
|---|---|---|---|
| [`mcp_contract_drift/`](./mcp_contract_drift/) | No | Configuration Lock & Drift Check catching a silent `UTC` → `local` contract shift (Exit `3`) | `bash examples/mcp_contract_drift/run.sh` |
| [`custom_eval_no_harbor/`](./custom_eval_no_harbor/) | No | Keep your own eval script: write `result.json` + `trajectory.json`, run `keelci gate`, open terminal table + visual dashboard | `bash examples/custom_eval_no_harbor/run.sh` |
| [`github_pr_workflow/`](./github_pr_workflow/) | No | Real `SWE-agent/mini-swe-agent` PR workflow (`src/minisweagent/config/mini.yaml`): `keelci lock`/`diff`/`gate`/`report`/`dashboard` across safe + blocked PRs, PR cards, and SARIF | `bash examples/github_pr_workflow/run.sh` or copy [`keelci-pr-gate.yml`](./github_pr_workflow/keelci-pr-gate.yml) into `.github/workflows/` |
| [`harbor_live_gate/`](./harbor_live_gate/) | Yes | Live `harbor run --plugin keelci` early-stopping gate with hard safety rules + Evaluation Console | `bash examples/harbor_live_gate/run.sh` |
