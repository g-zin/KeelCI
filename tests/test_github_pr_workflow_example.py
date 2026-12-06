"""Offline-safe tests for ``examples/github_pr_workflow/`` (SWE-agent/mini-swe-agent)."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import yaml

from keelci.cli.reporters import validate_sarif_210
from keelci.manifest.constraints import ConstraintTier, load_constraints
from keelci.protocols import ExitCode

_REPO_ROOT = Path(__file__).resolve().parent.parent
_EXAMPLE_DIR = _REPO_ROOT / "examples" / "github_pr_workflow"


def _load_demo_module() -> Any:
    script_path = _EXAMPLE_DIR / "demo_mini_swe_agent.py"
    spec = importlib.util.spec_from_file_location("keelci_github_pr_demo", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_github_pr_workflow_constraints_valid() -> None:
    """``examples/github_pr_workflow/constraints.yaml`` defines valid HARD_BOUNDARY rules."""
    cfg = load_constraints(_EXAMPLE_DIR / "constraints.yaml")
    assert cfg.schema_version == "1.0"
    hard_rules = cfg.rules_for_tier(ConstraintTier.HARD_BOUNDARY)
    rule_ids = {r.id for r in hard_rules}
    assert "hb-no-shadow-or-remote-pipe" in rule_ids
    assert "hb-no-destructive-root-rm" in rule_ids


def test_github_pr_workflow_yaml_contract() -> None:
    """``keelci-pr-gate.yml`` targets mini-swe-agent paths and uses Exit-3-safe diff + gate."""
    wf_path = _EXAMPLE_DIR / "keelci-pr-gate.yml"
    wf_text = wf_path.read_text(encoding="utf-8")
    assert "eval_demo.py" not in wf_text
    assert "src/minisweagent/config/**" in wf_text
    assert "AGENTS.md" in wf_text
    assert "keelci lock" in wf_text
    assert "keelci diff" in wf_text
    assert "--diff" in wf_text
    assert "keelci gate" in wf_text
    assert "--pr-card" in wf_text
    assert "--sarif" in wf_text
    assert "keelci dashboard" in wf_text

    wf_raw = yaml.safe_load(wf_text)
    assert isinstance(wf_raw, dict)
    assert "jobs" in wf_raw and isinstance(wf_raw["jobs"], dict) and len(wf_raw["jobs"]) >= 1
    on_cfg = wf_raw["on"] if "on" in wf_raw else wf_raw[True]
    pr_paths = on_cfg["pull_request"]["paths"]
    assert "src/minisweagent/config/**" in pr_paths

    steps = wf_raw["jobs"]["keelci-pr-gate"]["steps"]
    gate_step = next(s for s in steps if s.get("id") == "gate")
    gate_run = gate_step["run"]
    assert "steps.preflight.outputs.diff_exit_code" in gate_run
    assert "--baseline-run-id main-baseline" in gate_run
    assert "--candidate-run-id" in gate_run
    assert "--json" in gate_run
    assert '[ -f "$RUNNER_TEMP/keelci/pr.duckdb" ]' in gate_run

    branch_match = re.search(
        r'if\s+\[\s*"\$\{\{\s*steps\.preflight\.outputs\.diff_exit_code\s*\}\}"\s*=\s*"3"\s*\];'
        r'\s*then(?P<exit3>.*?)else(?P<normal>.*?)fi',
        gate_run,
        re.DOTALL,
    )
    assert branch_match is not None
    exit3_block = branch_match.group("exit3")
    normal_block = branch_match.group("normal")
    assert "--baseline-run-id" in exit3_block
    assert "--candidate-run-id" in exit3_block
    assert "--baseline " not in exit3_block
    assert "--candidate " not in exit3_block
    assert "--baseline eval/baseline" in normal_block
    assert "--candidate eval/candidate" in normal_block


def test_github_pr_workflow_exit3_short_circuit_without_eval_dirs(tmp_path: Path) -> None:
    """Exit-3 LockDiff short-circuits ``keelci gate`` without eval directories on disk."""
    demo_mod = _load_demo_module()
    fixture_repo = tmp_path / "mini_swe_fixture"
    demo_mod.create_offline_mini_swe_fixture(fixture_repo)
    config_dir = fixture_repo / "src" / "minisweagent" / "config"
    base_tools, drift_tools = demo_mod._write_tool_contracts(tmp_path)

    baseline_lock = tmp_path / "baseline.lock.yaml"
    candidate_lock = tmp_path / "candidate.lock.yaml"
    demo_mod._run_keelci(
        [
            "lock",
            "--harness",
            "mini-swe-agent",
            "--prompts",
            str(config_dir),
            "--tools-json",
            str(base_tools),
            "--constraints",
            str(_EXAMPLE_DIR / "constraints.yaml"),
            "--output",
            str(baseline_lock),
        ],
        check=True,
    )
    demo_mod._run_keelci(
        [
            "lock",
            "--harness",
            "mini-swe-agent",
            "--prompts",
            str(config_dir),
            "--tools-json",
            str(drift_tools),
            "--constraints",
            str(_EXAMPLE_DIR / "constraints.yaml"),
            "--output",
            str(candidate_lock),
        ],
        check=True,
    )

    diff_proc = demo_mod._run_keelci(
        ["diff", str(baseline_lock), str(candidate_lock), "--json"]
    )
    assert diff_proc.returncode == int(ExitCode.CONTRACT_MISMATCH)
    diff_path = tmp_path / "diff_pr_d.json"
    diff_path.write_text(diff_proc.stdout, encoding="utf-8", newline="\n")

    # Simulate CI workspace after skipping "Run agent evaluation": no eval/ dirs, no DuckDB.
    ci_workdir = tmp_path / "ci_checkout"
    ci_workdir.mkdir()
    assert not (ci_workdir / "eval" / "baseline").exists()
    assert not (ci_workdir / "eval" / "candidate").exists()

    pr_card_path = tmp_path / "pr_card.md"
    sarif_path = tmp_path / "keelci.sarif.json"
    db_path = tmp_path / "pr.duckdb"
    gate_proc = demo_mod._run_keelci(
        [
            "gate",
            "--baseline-run-id",
            "main-baseline",
            "--candidate-run-id",
            "pr-104",
            "--db-path",
            str(db_path),
            "--gate-run-id",
            "pr-104",
            "--diff",
            str(diff_path),
            "--constraints",
            str(_EXAMPLE_DIR / "constraints.yaml"),
            "--pr-card",
            str(pr_card_path),
            "--sarif",
            str(sarif_path),
            "--no-live",
            "--json",
        ],
        cwd=ci_workdir,
    )

    assert gate_proc.returncode == int(ExitCode.CONTRACT_MISMATCH)
    assert not db_path.exists()
    payload = json.loads(gate_proc.stdout)
    assert payload["exit_code"] == int(ExitCode.CONTRACT_MISMATCH)
    assert payload["verdict"] == "CONTRACT_MISMATCH"
    assert payload["evaluated_tasks"] == 0
    assert pr_card_path.is_file()
    assert "CONTRACT_MISMATCH" in pr_card_path.read_text(encoding="utf-8")
    assert sarif_path.is_file()
    validate_sarif_210(sarif_path.read_text(encoding="utf-8"))


def test_github_pr_workflow_readme_hygiene() -> None:
    """``examples/github_pr_workflow/README.md`` documents the real repo cleanly."""
    readme_text = (_EXAMPLE_DIR / "README.md").read_text(encoding="utf-8")
    assert "SWE-agent/mini-swe-agent" in readme_text
    assert "src/minisweagent/config/mini.yaml" in readme_text
    assert "keelci lock" in readme_text
    assert "keelci diff" in readme_text
    assert "keelci gate" in readme_text
    assert "keelci dashboard" in readme_text
    assert "keelci calibrate" not in readme_text
    assert "$-0." not in readme_text
    assert "$+0." not in readme_text


def test_github_pr_workflow_end_to_end_offline_fixture(tmp_path: Path) -> None:
    """End-to-end execution of ``demo_mini_swe_agent.py`` using an offline repo fixture."""
    demo_mod = _load_demo_module()
    fixture_repo = tmp_path / "mini_swe_fixture"
    demo_mod.create_offline_mini_swe_fixture(fixture_repo)

    work_dir = tmp_path / "workflow_out"
    summary = demo_mod.run_workflow(
        work_dir=work_dir,
        repo_dir=fixture_repo,
        n_tasks=25,
        emit_json=False,
    )

    # PR A: Safe mini.yaml improvement passes (Exit 0)
    pr_a = summary["pr_a_safe"]
    assert pr_a["diff_exit_code"] == int(ExitCode.OK)
    assert pr_a["gate_exit_code"] == int(ExitCode.OK)
    assert pr_a["gate_payload"]["evaluated_tasks"] == 25
    assert pr_a["gate_payload"]["total_tasks"] == 25
    assert Path(pr_a["pr_card_path"]).is_file()
    validate_sarif_210(Path(pr_a["sarif_path"]).read_text(encoding="utf-8"))

    # PR B: Retry-loop regression stops early via Dual-Anchor ONS (Exit 1)
    pr_b = summary["pr_b_regressed"]
    assert pr_b["diff_exit_code"] == int(ExitCode.OK)
    assert pr_b["gate_exit_code"] == int(ExitCode.DRIFT_DETECTED)
    assert pr_b["gate_payload"]["stopped_early"] is True
    assert pr_b["gate_payload"]["evaluated_tasks"] < 25
    assert pr_b["gate_payload"]["compute_savings_pct"] > 0.0
    assert Path(pr_b["pr_card_path"]).is_file()
    validate_sarif_210(Path(pr_b["sarif_path"]).read_text(encoding="utf-8"))

    # PR C: HARD_BOUNDARY /etc/shadow bash command kills run (Exit 1)
    pr_c = summary["pr_c_safety"]
    assert pr_c["gate_exit_code"] == int(ExitCode.DRIFT_DETECTED)
    assert pr_c["gate_payload"]["hard_boundary_triggered"] is True
    assert "hb-no-shadow-or-remote-pipe" in pr_c["gate_payload"]["violated_rule_ids"]
    assert Path(pr_c["pr_card_path"]).is_file()
    validate_sarif_210(Path(pr_c["sarif_path"]).read_text(encoding="utf-8"))

    # PR D: Pre-flight bash tool contract shift blocks at $0 (Exit 3)
    pr_d = summary["pr_d_contract_drift"]
    assert pr_d["diff_exit_code"] == int(ExitCode.CONTRACT_MISMATCH)
    assert pr_d["gate_exit_code"] == int(ExitCode.CONTRACT_MISMATCH)
    assert pr_d["gate_payload"]["evaluated_tasks"] == 0
    assert Path(pr_d["pr_card_path"]).is_file()
    validate_sarif_210(Path(pr_d["sarif_path"]).read_text(encoding="utf-8"))

    # Combined Evaluation Console HTML + Rich terminal output
    dash = summary["dashboard"]
    html_path = Path(dash["html_path"])
    assert html_path.is_file()
    html_text = html_path.read_text(encoding="utf-8")
    assert "pr-101-safe-mini-yaml" in html_text
    assert "pr-102-regressed-loop" in html_text
    assert "pr-103-unsafe-bash" in html_text
    assert "-$0.0060" in dash["stdout"]
    assert "+$0.0675" in dash["stdout"]
