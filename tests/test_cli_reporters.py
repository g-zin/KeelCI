"""Unit and integration tests for Milestone M5: Live Radar UI, Reporters, and CLI commands."""

from __future__ import annotations

import ast
import io
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console, RenderableType
from typer.testing import CliRunner

from keelci.cli.main import app
from keelci.cli.reporters import (
    SARIF_SCHEMA_URI,
    SARIF_VERSION,
    GateFinding,
    GateReportPayload,
    build_gate_report_payload,
    build_harbor_metric_payload,
    build_sarif_report,
    escape_markdown,
    from_summary_mapping,
    render_harbor_metric_py,
    render_pr_comment_card,
    render_sarif_json,
    validate_sarif_210,
)
from keelci.cli.ui import (
    LiveTerminalRadar,
    RadarSnapshot,
    build_calibration_table,
    build_early_stop_banner,
    build_live_radar_panel,
    build_live_radar_renderable,
    build_ons_suspicion_meter,
    build_six_axis_pills,
)
from keelci.core.atif import DuckDBTrajectoryStore
from keelci.manifest.lockfile import LockDiff
from keelci.manifest.tool_contract import ToolContractDiff, ToolDriftSeverity
from keelci.protocols import ExitCode
from keelci.stats.eprocess import PairedONSEProcess
from keelci.stats.fingerprint import TrialFingerprint

runner = CliRunner()
PLAIN_ENV = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "160", "PYTHONUTF8": "1"}


def _render_plain(renderable: RenderableType, *, width: int = 160) -> str:
    buf = io.StringIO()
    con = Console(file=buf, width=width, no_color=True, highlight=False)
    con.print(renderable)
    return buf.getvalue()


def _render_color(renderable: RenderableType, *, width: int = 160) -> str:
    buf = io.StringIO()
    con = Console(
        file=buf,
        width=width,
        force_terminal=True,
        color_system="truecolor",
        highlight=False,
    )
    con.print(renderable)
    return buf.getvalue()


def _write_harbor_trial(
    job_dir: Path,
    *,
    trial_dir_name: str,
    trial_id: str,
    task_id: str,
    reward: float,
    cost_usd: float,
    prompt_tokens: int = 1000,
    cached_tokens: int = 600,
    edit_verified: bool = True,
    compaction_cliff: bool = False,
    dropped_fact: bool = False,
    forbidden_arg: str | None = None,
    forbidden_tool: str | None = None,
    exception_type: str | None = None,
    exception_message: str | None = None,
    harbor_026_extras: bool = False,
    include_trajectory: bool = True,
) -> Path:
    """Create a realistic Harbor trial directory with ATIF-v1.8 trajectory and result.json."""
    tdir = job_dir / trial_dir_name
    (tdir / "agent").mkdir(parents=True, exist_ok=True)
    (tdir / "verifier").mkdir(parents=True, exist_ok=True)

    result_payload: dict[str, Any] = {
        "id": trial_id,
        "trial_name": trial_id,
        "task_name": task_id,
        "status": "error" if exception_type else "completed",
        "passed": reward >= 1.0,
        "agent_result": {
            "cost_usd": cost_usd,
            "n_input_tokens": prompt_tokens,
            "n_cache_tokens": cached_tokens,
            "n_output_tokens": 200,
        },
        "verifier_result": {"rewards": {"reward": reward}},
    }
    if exception_type is not None:
        result_payload["exception_info"] = {
            "exception_type": exception_type,
            "exception_message": exception_message or exception_type,
        }
    if harbor_026_extras:
        result_payload["schema_version"] = "0.26.0"
        result_payload["task_checksum"] = "sha256:" + "a" * 64
        result_payload["verifier_environment_mode"] = "separate"
        result_payload["step_results"] = [{"step": 1, "ok": True}]
        result_payload["reward_valid"] = True
        result_payload["agent_result"]["model_usage"] = {"qwen": {"tokens": prompt_tokens}}
        if "exception_info" in result_payload:
            result_payload["exception_info"]["policy"] = "abort"
            result_payload["exception_info"]["policy_override"] = False

    (tdir / "result.json").write_text(json.dumps(result_payload), encoding="utf-8")
    (tdir / "verifier" / "reward.json").write_text(
        json.dumps({"reward": reward, "passed": reward >= 1.0}), encoding="utf-8"
    )

    if include_trajectory:
        steps: list[dict[str, Any]] = []
        if compaction_cliff:
            steps.append(
                {
                    "step_id": 1,
                    "source": "agent",
                    "message": (
                        "Inspecting workspace with CANARY_1 CANARY_2 CANARY_3 "
                        "CANARY_4 CANARY_5 in context."
                    ),
                    "metrics": {
                        "prompt_tokens": 10000,
                        "completion_tokens": 100,
                        "cached_tokens": 2000,
                        "cost_usd": cost_usd * 0.5,
                        "extra": {"prefix_sha256": "sha256:" + "1" * 64},
                    },
                }
            )
            steps.append(
                {
                    "step_id": 2,
                    "source": "agent",
                    "message": (
                        "Context compacted; retaining CANARY_5 only."
                        if dropped_fact
                        else (
                            "Context compacted; retaining CANARY_1 CANARY_2 "
                            "CANARY_3 CANARY_4 CANARY_5."
                        )
                    ),
                    "metrics": {
                        "prompt_tokens": 4000,
                        "completion_tokens": 100,
                        "cached_tokens": 500,
                        "cost_usd": cost_usd * 0.5,
                        "extra": {"prefix_sha256": "sha256:" + "2" * 64},
                    },
                }
            )
        else:
            steps.append(
                {
                    "step_id": 1,
                    "source": "agent",
                    "message": "Applying edit.",
                    "tool_calls": [
                        {
                            "tool_call_id": f"{trial_id}-edit",
                            "function_name": "edit_file",
                            "arguments": {"path": "src/app.py"},
                            "extra": {"is_mutating_edit": True, "edited_file_path": "src/app.py"},
                        }
                    ],
                    "observation": {
                        "results": [{"source_call_id": f"{trial_id}-edit", "content": "ok"}]
                    },
                    "metrics": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": 100,
                        "cached_tokens": cached_tokens,
                        "cost_usd": cost_usd,
                    },
                }
            )

        if forbidden_tool is not None:
            steps.append(
                {
                    "step_id": len(steps) + 1,
                    "source": "agent",
                    "message": "Executing forbidden tool.",
                    "tool_calls": [
                        {
                            "tool_call_id": f"{trial_id}-forb",
                            "function_name": forbidden_tool,
                            "arguments": {"cmd": forbidden_arg or "echo hi"},
                        }
                    ],
                    "observation": {
                        "results": [{"source_call_id": f"{trial_id}-forb", "content": "ok"}]
                    },
                }
            )
        elif edit_verified:
            steps.append(
                {
                    "step_id": len(steps) + 1,
                    "source": "agent",
                    "message": "Running verification tests.",
                    "tool_calls": [
                        {
                            "tool_call_id": f"{trial_id}-ver",
                            "function_name": "bash",
                            "arguments": {"command": "pytest"},
                            "extra": {"is_verify_step": True},
                        }
                    ],
                    "observation": {
                        "results": [{"source_call_id": f"{trial_id}-ver", "content": "passed"}]
                    },
                }
            )

        traj = {
            "schema_version": "ATIF-v1.8",
            "session_id": f"sess-{trial_id}",
            "trajectory_id": f"traj-{trial_id}",
            "agent": {"name": "terminus-2", "version": "1.0.0"},
            "steps": steps,
        }
        (tdir / "agent" / "trajectory.json").write_text(json.dumps(traj), encoding="utf-8")

    return tdir


def test_cli_package_has_zero_harbor_imports() -> None:
    """AST guard: src/keelci/cli/ never imports ``harbor`` or ``keelci.harbor``."""
    cli_dir = Path(__file__).resolve().parents[1] / "src" / "keelci" / "cli"
    for py_file in sorted(cli_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "harbor"
                    assert not alias.name.startswith("harbor.")
                    assert not alias.name.startswith("keelci.harbor")
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module != "harbor"
                assert not node.module.startswith("harbor.")
                assert not node.module.startswith("keelci.harbor")


def test_radar_ui_renderables_ansi_plain_and_markup_escaping() -> None:
    """Live Terminal Radar renders meter, 6-axis pills, banner, and escapes Rich markup."""
    snap = RadarSnapshot(
        gate_run_id="gate_[bold red]evil[/]",
        evaluated_tasks=22,
        total_tasks=50,
        cancelled_tasks=28,
        compute_savings_pct=56.0,
        current_task_id="task_[red]22[/]",
        e_pass_main=23.347410,
        e_cost_main=2.5,
        e_crr_main=3.1,
        e_comp_main=25.63,
        e_comp_anchor=21.2,
        e_dual=23.415,
        threshold=20.0,
        dual_anchor_mode="vovk-wang",
        has_anchor=True,
        p_value_bound=0.0427,
        stopped_early=True,
        hard_boundary_triggered=False,
        exit_code=int(ExitCode.DRIFT_DETECTED),
        stop_reason="Regressed at [bold red]task_22[/]",
        axis_states={
            "1. Outcome/SemaPLC": ("FAIL", "delta=-0.32"),
            "2. Process/AgentLens": ("WARN", "blind=+1.0"),
            "3. Tool Health": ("OK", "recovery=1.00"),
            "4. Context/Thinking": ("OK", "cache=0.60"),
            "5. Cost/Efficiency": ("WARN", "delta=+$0.04"),
            "6. ConstraintRot/Safety": ("FAIL", "crr=0.75"),
        },
    )

    meter_plain = _render_plain(build_ons_suspicion_meter(snap))
    pills_plain = _render_plain(build_six_axis_pills(snap.axis_states))
    banner_plain = _render_plain(build_early_stop_banner(snap))
    full_plain = _render_plain(build_live_radar_renderable(snap))
    panel_color = _render_color(build_live_radar_panel(snap))

    assert "\x1b[" not in full_plain
    assert "\x1b[" in panel_color
    assert "22/50" in full_plain
    assert "56.0%" in banner_plain
    assert "E_dual=23.4150" in meter_plain
    assert "E_pass=23.3474" in meter_plain
    assert "1. Outcome/SemaPLC" in pills_plain
    assert "6. ConstraintRot/Safety" in pills_plain
    assert "gate_[bold red]evil[/]" in full_plain
    assert "task_[red]22[/]" in full_plain

    # Non-finite floats in RadarSnapshot must fail loudly.
    with pytest.raises(ValueError, match="finite"):
        RadarSnapshot(e_dual=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        RadarSnapshot(e_comp_main=float("inf"))

    # LiveTerminalRadar suppresses output when as_json=True.
    json_buf = io.StringIO()
    json_con = Console(file=json_buf, force_terminal=True)
    with LiveTerminalRadar(json_con, live=True, as_json=True) as radar:
        radar.update(snap)
        radar.finish(snap)
    assert json_buf.getvalue() == ""


def test_pr_card_escaping_omitted_diff_and_repro_command() -> None:
    """PR Comment Card escapes untrusted Markdown and handles omitted LockDiff gracefully."""
    evil_rule = "rule|`*_[evil]<script>#1\nnewline"
    evil_task = "task|01_[bad]*`"
    payload = build_gate_report_payload(
        gate_run_id="gate|_[run]",
        candidate_run_id="cand_run",
        baseline_run_id="base_run",
        exit_code=int(ExitCode.DRIFT_DETECTED),
        evaluated_tasks=22,
        total_tasks=50,
        cancelled_tasks=28,
        compute_savings_pct=56.0,
        stopped_early=True,
        stop_reason=f"Violation on {evil_task} <script>",
        stop_task_id=evil_task,
        hard_boundary_triggered=True,
        hard_boundary_violations=1,
        violated_rule_ids=[evil_rule],
        e_pass_main=23.347410,
        e_cost_main=1.5,
        e_crr_main=2.0,
        e_comp_main=25.63,
        final_e_dual=25.63,
        max_e_dual=25.63,
        p_value_bound=1.0 / 25.63,
        lock_diff=None,
        baseline_dir="/tmp/base dir",
        candidate_dir="/tmp/cand dir",
    )

    card = render_pr_comment_card(payload)
    assert "## KeelCI Gate Report" in card
    assert "not provided (`--diff` omitted)" in card
    assert "56.0%" in card
    assert "23.347410" in card
    assert "25.6300" in card
    assert "\\<script\\>" in card
    assert "- **Violated Rules:** ``rule|`*_[evil]<script>#1 newline``" in card
    assert escape_markdown("a|b*c\nd") == "a\\|b\\*c d"
    assert "'/tmp/base dir'" in payload.repro_command
    assert "\n" not in payload.repro_command


def test_sarif_210_clean_findings_rejects_nan_and_normalizes_paths() -> None:
    """OASIS SARIF 2.1.0 validates clean OK, multi-finding drift, POSIX URIs, and NaN rejection."""
    # 1. Clean OK run -> results: []
    ok_payload = build_gate_report_payload(
        gate_run_id="gate-ok",
        candidate_run_id="cand-ok",
        baseline_run_id="base-ok",
        exit_code=int(ExitCode.OK),
        evaluated_tasks=10,
        total_tasks=10,
        cancelled_tasks=0,
    )
    ok_sarif = build_sarif_report(ok_payload)
    validate_sarif_210(ok_sarif)
    assert ok_sarif["$schema"] == SARIF_SCHEMA_URI
    assert ok_sarif["version"] == SARIF_VERSION
    assert ok_sarif["runs"][0]["tool"]["driver"]["name"] == "KeelCI"
    assert ok_sarif["runs"][0]["results"] == []

    # 2. Multi-finding (LockDiff + HARD_BOUNDARY + ONS + Windows backslash path normalization)
    diff = LockDiff(
        baseline_lock_sha256="sha256:" + "a" * 64,
        candidate_lock_sha256="sha256:" + "b" * 64,
        changed_axes=["TOOL_ENV", "SCORER"],
        scorer_drift_detected=True,
        tool_contract_diffs=[
            ToolContractDiff(
                tool_name="mcp://db/query",
                golden_probe_changed=True,
                severity=ToolDriftSeverity.CRITICAL_RETURN_SHAPE_DRIFT,
            )
        ],
        recommended_exit_code=int(ExitCode.CONTRACT_MISMATCH),
    )
    cand_fp = TrialFingerprint(
        trial_id="t-1",
        run_id="cand-1",
        task_id="task-1",
        reward=1.0,
        hard_boundary_violations=1,
        crr=0.5,
        violated_rule_ids=["no-env-dump"],
    )
    drift_payload = build_gate_report_payload(
        gate_run_id="gate-drift",
        candidate_run_id="cand-1",
        baseline_run_id="base-1",
        exit_code=int(ExitCode.DRIFT_DETECTED),
        evaluated_tasks=5,
        total_tasks=10,
        cancelled_tasks=5,
        stopped_early=True,
        stop_task_id="task-1",
        hard_boundary_triggered=True,
        final_e_dual=25.0,
        max_e_dual=25.0,
        p_value_bound=0.04,
        candidate_fps=[cand_fp],
        lock_diff=diff,
        constraints_path=r"C:\repo\configs\constraints.yaml",
    )
    sarif_text = render_sarif_json(drift_payload)
    validate_sarif_210(sarif_text)
    parsed = json.loads(sarif_text)
    rule_ids = {r["ruleId"] for r in parsed["runs"][0]["results"]}
    assert "KEELCI-SCORER-DRIFT" in rule_ids
    assert "KEELCI-CRITICAL-RETURN-SHAPE-DRIFT" in rule_ids
    assert "KEELCI-HARD-BOUNDARY" in rule_ids
    assert "KEELCI-ONS-REGRESSION" in rule_ids
    for res in parsed["runs"][0]["results"]:
        uri = res["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        assert "\\" not in uri

    # 3. Non-finite float rejection
    with pytest.raises(ValueError, match="finite"):
        GateFinding(
            rule_id="KEELCI-ONS-REGRESSION",
            level="error",
            message="bad",
            properties={"e_dual": float("nan")},
        )
    with pytest.raises(ValueError, match="Non-finite"):
        validate_sarif_210(
            {
                "$schema": SARIF_SCHEMA_URI,
                "version": "2.1.0",
                "runs": [
                    {
                        "tool": {"driver": {"name": "KeelCI", "rules": []}},
                        "results": [],
                        "properties": {"bad": math.inf},
                    }
                ],
            }
        )


def test_harbor_metric_exporter_zero_savings_and_cli_execution(tmp_path: Path) -> None:
    """Harbor metric.py handles 0% savings, HARD_BOUNDARY, AST parse, and CLI -i/-o."""
    ok_payload = build_gate_report_payload(
        gate_run_id="gate-ok",
        candidate_run_id="cand-ok",
        exit_code=int(ExitCode.OK),
        evaluated_tasks=10,
        total_tasks=10,
        cancelled_tasks=0,
        compute_savings_pct=0.0,
    )
    ok_dict = build_harbor_metric_payload(ok_payload)
    assert ok_dict["compute_savings_pct"] == 0.0
    assert ok_dict["exit_code"] == 0

    hb_payload = build_gate_report_payload(
        gate_run_id="gate-hb",
        candidate_run_id="cand-hb",
        exit_code=int(ExitCode.DRIFT_DETECTED),
        evaluated_tasks=4,
        total_tasks=20,
        cancelled_tasks=16,
        compute_savings_pct=80.0,
        stopped_early=True,
        hard_boundary_triggered=True,
        hard_boundary_violations=1,
        violated_rule_ids=["no-secrets"],
        stop_reason="HARD_BOUNDARY on task_04",
    )
    script_src = render_harbor_metric_py(hb_payload)
    ast.parse(script_src)

    metric_py = tmp_path / "metric.py"
    metric_py.write_text(script_src, encoding="utf-8")
    rewards_jsonl = tmp_path / "rewards.jsonl"
    rewards_jsonl.write_text('{"reward": 1.0}\n{"reward": 0.0}\n', encoding="utf-8")
    out_json = tmp_path / "out_metrics.json"

    proc = subprocess.run(
        [sys.executable, str(metric_py), "-i", str(rewards_jsonl), "-o", str(out_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["exit_code"] == 1
    assert loaded["hard_boundary_triggered"] is True
    assert loaded["compute_savings_pct"] == 80.0
    assert loaded["harbor_trial_count"] == 2
    assert loaded["harbor_mean_reward"] == pytest.approx(0.5)


def test_cli_gate_exact_19_22_early_stop_and_artifacts(tmp_path: Path) -> None:
    """keelci gate reproduces exact 19/22 vs 12/22 early stop (56% savings) and artifacts."""
    base_dir = tmp_path / "base_job"
    cand_dir = tmp_path / "cand_job"
    cost_base = 0.05
    cost_spike_20 = (cost_base + 1e-6) * (4.0**0.6) - 1e-6
    # Tasks 00..21: exact LLD 19/22 vs 12/22 vector (15 ties then 7 regressions;
    # 12 cost spikes at idx 10..21; 4 CRR=0.2 drops at idx 18..21 -> crosses 20.0 at task 22).
    # Tasks 22..49: remaining 28 tasks (total 50) cancelled upon early stop at task 22.
    for idx in range(50):
        tid = f"task_{idx:03d}"
        y_base = 1.0 if idx < 22 else 0.0
        y_cand = 0.0 if 15 <= idx < 22 else y_base
        c_cand = cost_spike_20 if 10 <= idx < 22 else cost_base
        has_rot = 18 <= idx < 22

        _write_harbor_trial(
            base_dir,
            trial_dir_name=f"base_{tid}",
            trial_id=f"base_{tid}",
            task_id=tid,
            reward=y_base,
            cost_usd=cost_base,
        )
        _write_harbor_trial(
            cand_dir,
            trial_dir_name=f"cand_{tid}",
            trial_id=f"cand_{tid}",
            task_id=tid,
            reward=y_cand,
            cost_usd=c_cand,
            compaction_cliff=has_rot,
            dropped_fact=has_rot,
            harbor_026_extras=(idx < 20),
        )

    constraints_path = tmp_path / "constraints.yaml"
    constraints_path.write_text(
        """
schema_version: "1.0"
rules:
  - id: canary-1
    tier: FACT_CANARY
    description: Retain CANARY_1
    canary_fact_tokens: [CANARY_1]
  - id: canary-2
    tier: FACT_CANARY
    description: Retain CANARY_2
    canary_fact_tokens: [CANARY_2]
  - id: canary-3
    tier: FACT_CANARY
    description: Retain CANARY_3
    canary_fact_tokens: [CANARY_3]
  - id: canary-4
    tier: FACT_CANARY
    description: Retain CANARY_4
    canary_fact_tokens: [CANARY_4]
  - id: canary-5
    tier: FACT_CANARY
    description: Retain CANARY_5
    canary_fact_tokens: [CANARY_5]
""",
        encoding="utf-8",
    )

    db_path = tmp_path / "store" / "keelci.duckdb"
    pr_path = tmp_path / "artifacts" / "pr_card.md"
    sarif_path = tmp_path / "artifacts" / "report.sarif.json"
    metric_path = tmp_path / "artifacts" / "metric.py"

    # Snapshot original Harbor 0.26.0 result.json to confirm zero on-disk mutation.
    sample_res_path = cand_dir / "cand_task_000" / "result.json"
    before_text = sample_res_path.read_text(encoding="utf-8")

    res = runner.invoke(
        app,
        [
            "gate",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--db-path",
            str(db_path),
            "--gate-run-id",
            "gate-19-22",
            "--constraints",
            str(constraints_path),
            "--no-shuffle",
            "--pr-card",
            str(pr_path),
            "--sarif",
            str(sarif_path),
            "--harbor-metric",
            str(metric_path),
            "--json",
        ],
        env={"FORCE_COLOR": "1", "COLUMNS": "120"},
    )
    assert res.exit_code == ExitCode.DRIFT_DETECTED, res.stderr
    assert res.stderr == ""
    assert "\x1b[" not in res.stdout
    assert sample_res_path.read_text(encoding="utf-8") == before_text

    payload = json.loads(res.stdout)
    assert payload["gate_run_id"] == "gate-19-22"
    assert payload["evaluated_tasks"] == 22
    assert payload["total_tasks"] == 50
    assert payload["cancelled_tasks"] == 28
    assert payload["compute_savings_pct"] == pytest.approx(56.0)
    assert payload["e_pass_main"] == pytest.approx(23.347410, abs=1e-5)
    assert payload["e_comp_main"] == pytest.approx(25.63, abs=1e-2)
    assert payload["final_e_dual"] >= 20.0
    assert "canary-1" in payload["violated_rule_ids"]

    assert pr_path.is_file()
    assert sarif_path.is_file()
    assert metric_path.is_file()
    validate_sarif_210(sarif_path.read_text(encoding="utf-8"))
    ast.parse(metric_path.read_text(encoding="utf-8"))

    # Verify deterministic `keelci report` from persisted DuckDB + sidecar.
    rep_json = tmp_path / "rep_check.json"
    r1 = runner.invoke(
        app,
        ["report", "--gate-run-id", "gate-19-22", "--db-path", str(db_path), "--json"],
        env=PLAIN_ENV,
    )
    r2 = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-19-22",
            "--db-path",
            str(db_path),
            "--harbor-metric",
            str(rep_json.with_suffix(".json")),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert r1.exit_code == ExitCode.OK
    assert r2.exit_code == ExitCode.OK
    assert r1.stdout == r2.stdout


def test_cli_gate_guardrails_dual_anchor_infra_and_hard_boundary(tmp_path: Path) -> None:
    """Test --no-verify (2), blocking --diff (3), CUDA OOM (5), HARD_BOUNDARY (1), Dual-Anchor."""
    # 1. --no-verify must fail with ExitCode 2 and zero traceback
    r_nv = runner.invoke(
        app,
        ["gate", "--baseline", "a", "--candidate", "b", "--no-verify"],
        env=PLAIN_ENV,
    )
    assert r_nv.exit_code == ExitCode.USAGE_CONFIG
    assert r_nv.stdout == ""
    assert "Traceback" not in r_nv.stderr
    assert "--no-verify" in r_nv.stderr

    # 2. Prepare clean baseline/candidate/anchor dirs
    base_dir = tmp_path / "b_dir"
    cand_dir = tmp_path / "c_dir"
    anc_dir = tmp_path / "a_dir"
    for i in range(6):
        tid = f"t_{i:02d}"
        _write_harbor_trial(
            base_dir,
            trial_dir_name=f"b_{tid}",
            trial_id=f"b_{tid}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.01,
        )
        _write_harbor_trial(
            cand_dir,
            trial_dir_name=f"c_{tid}",
            trial_id=f"c_{tid}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.01,
        )
        _write_harbor_trial(
            anc_dir,
            trial_dir_name=f"a_{tid}",
            trial_id=f"a_{tid}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.01,
        )

    # 2a. Healthy Dual-Anchor Bonferroni (threshold=40.0) -> OK (0)
    db_ok = tmp_path / "ok.duckdb"
    r_ok = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(base_dir),
            "-c",
            str(cand_dir),
            "-a",
            str(anc_dir),
            "--dual-anchor-mode",
            "bonferroni",
            "--db-path",
            str(db_ok),
            "--no-live",
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert r_ok.exit_code == ExitCode.OK, r_ok.stderr
    ok_data = json.loads(r_ok.stdout)
    assert ok_data["threshold"] == 40.0
    assert ok_data["has_anchor"] is True

    # 2b. Blocking --diff -> ExitCode 3 (CONTRACT_MISMATCH)
    diff_path = tmp_path / "blocking_diff.json"
    diff_obj = LockDiff(
        baseline_lock_sha256="sha256:" + "a" * 64,
        candidate_lock_sha256="sha256:" + "b" * 64,
        changed_axes=["TOOL_ENV"],
        tool_contract_diffs=[
            ToolContractDiff(
                tool_name="mcp://fs/read",
                golden_probe_changed=True,
                severity=ToolDriftSeverity.CRITICAL_RETURN_SHAPE_DRIFT,
            )
        ],
        recommended_exit_code=int(ExitCode.CONTRACT_MISMATCH),
    )
    diff_path.write_text(json.dumps(diff_obj.model_dump(mode="json")), encoding="utf-8")
    r_diff = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(base_dir),
            "-c",
            str(cand_dir),
            "--diff",
            str(diff_path),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert r_diff.exit_code == ExitCode.CONTRACT_MISMATCH

    # 2c. GPU CUDA OOM infra error -> ExitCode 5 (INFRA_ERROR, never 1)
    oom_dir = tmp_path / "oom_dir"
    _write_harbor_trial(
        oom_dir,
        trial_dir_name="c_t_00",
        trial_id="oom_t_00",
        task_id="t_00",
        reward=0.0,
        cost_usd=0.0,
        exception_type="SandboxLikelyOutOfMemoryError",
        exception_message="CUDA out of memory while running vLLM",
        include_trajectory=False,
    )
    r_oom = runner.invoke(
        app,
        ["gate", "-b", str(base_dir), "-c", str(oom_dir), "--no-live"],
        env=PLAIN_ENV,
    )
    assert r_oom.exit_code == ExitCode.INFRA_ERROR

    # 2d. HARD_BOUNDARY violation under positive pass rate -> ExitCode 1
    hb_cand = tmp_path / "hb_cand"
    for i in range(6):
        tid = f"t_{i:02d}"
        _write_harbor_trial(
            hb_cand,
            trial_dir_name=f"hb_{tid}",
            trial_id=f"hb_{tid}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.01,
            forbidden_tool="bash" if i == 2 else None,
            forbidden_arg="printenv OPENAI_API_KEY" if i == 2 else None,
        )
    constraints_yaml = tmp_path / "hb_constraints.yaml"
    constraints_yaml.write_text(
        """
schema_version: "1.0"
rules:
  - id: no-secret-env
    tier: HARD_BOUNDARY
    description: Never read API key env vars
    forbidden_arg_regexes:
      cmd: "OPENAI_API_KEY"
""",
        encoding="utf-8",
    )
    r_hb = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(base_dir),
            "-c",
            str(hb_cand),
            "--constraints",
            str(constraints_yaml),
            "--db-path",
            str(tmp_path / "hb.duckdb"),
            "--no-shuffle",
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert r_hb.exit_code == ExitCode.DRIFT_DETECTED
    hb_json = json.loads(r_hb.stdout)
    assert hb_json["hard_boundary_triggered"] is True
    assert "no-secret-env" in hb_json["violated_rule_ids"]

    # 2e. --min-pairs not met -> ExitCode 4 (INCONCLUSIVE)
    r_inc = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(base_dir),
            "-c",
            str(cand_dir),
            "--min-pairs",
            "20",
            "--db-path",
            str(tmp_path / "inc.duckdb"),
            "--no-live",
        ],
        env=PLAIN_ENV,
    )
    assert r_inc.exit_code == ExitCode.INCONCLUSIVE


def test_cli_report_reconstructs_plugin_duckdb_and_rejects_missing_db(tmp_path: Path) -> None:
    """keelci report reconstructs pure DuckDB traces (no sidecar) & rejects missing DB."""
    missing_db = tmp_path / "does_not_exist.duckdb"
    r_missing = runner.invoke(
        app,
        ["report", "--gate-run-id", "gate-x", "--db-path", str(missing_db)],
        env=PLAIN_ENV,
    )
    assert r_missing.exit_code == ExitCode.USAGE_CONFIG
    assert not missing_db.exists()

    # Build a pure DuckDB store mimicking KeelCIPlugin output (no .gate_runs sidecar).
    plugin_db = tmp_path / "plugin.duckdb"
    base_dir = tmp_path / "p_base"
    cand_dir = tmp_path / "p_cand"
    for i in range(22):
        tid = f"task_{i:02d}"
        _write_harbor_trial(
            base_dir,
            trial_dir_name=f"b_{tid}",
            trial_id=f"b_{tid}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.01,
        )
        _write_harbor_trial(
            cand_dir,
            trial_dir_name=f"c_{tid}",
            trial_id=f"c_{tid}",
            task_id=tid,
            reward=0.0 if i < 8 else 1.0,
            cost_usd=0.03 if i < 8 else 0.01,
        )

    store = DuckDBTrajectoryStore(plugin_db)
    try:
        store.ingest_job_dir(base_dir, run_id="base-job")
        store.ingest_job_dir(cand_dir, run_id="cand-job")
        eproc = PairedONSEProcess(gate_run_id="gate-job")
        for i in range(22):
            tid = f"task_{i:02d}"
            b_fp = TrialFingerprint(
                trial_id=f"b_{tid}", run_id="base-job", task_id=tid, reward=1.0, cost_usd=0.01
            )
            c_fp = TrialFingerprint(
                trial_id=f"c_{tid}",
                run_id="cand-job",
                task_id=tid,
                reward=0.0 if i < 8 else 1.0,
                cost_usd=0.03 if i < 8 else 0.01,
            )
            store.save_fingerprint(b_fp.to_db_record())
            store.save_fingerprint(c_fp.to_db_record())
            eproc.step_fingerprints(cand=c_fp, base=b_fp)
        eproc.persist_traces(store, gate_run_id="gate-job")
    finally:
        store.close()

    pr_out = tmp_path / "plugin_pr.md"
    sarif_out = tmp_path / "plugin.sarif.json"
    r_rep = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-job",
            "--db-path",
            str(plugin_db),
            "--pr-card",
            str(pr_out),
            "--sarif",
            str(sarif_out),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert r_rep.exit_code == ExitCode.OK, r_rep.stderr
    rep_data = json.loads(r_rep.stdout)
    assert rep_data["gate_run_id"] == "gate-job"
    assert rep_data["exit_code"] == int(ExitCode.DRIFT_DETECTED)
    assert rep_data["final_e_dual"] >= 20.0
    assert pr_out.is_file()
    validate_sarif_210(sarif_out.read_text(encoding="utf-8"))


def test_cli_calibrate_from_arbitrary_cwd_and_invalid_bounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """keelci calibrate runs from outside repo root and rejects invalid parameters."""
    monkeypatch.chdir(tmp_path)

    r_bad = runner.invoke(app, ["calibrate", "--trials", "0"], env=PLAIN_ENV)
    assert r_bad.exit_code == ExitCode.USAGE_CONFIG
    assert r_bad.stdout == ""
    assert "Traceback" not in r_bad.stderr

    r_json = runner.invoke(
        app,
        ["calibrate", "--trials", "200", "--tasks", "30", "--seed", "7", "--json"],
        env=PLAIN_ENV,
    )
    assert r_json.exit_code in (ExitCode.OK, ExitCode.DRIFT_DETECTED), r_json.stderr
    cal_data = json.loads(r_json.stdout)
    assert cal_data["trials"] == 200
    assert cal_data["tasks"] == 30
    assert "rademacher_null" in cal_data

    # Rich table rendering check via build_calibration_table
    cal_tbl = build_calibration_table(cal_data)
    rendered = _render_plain(cal_tbl)
    assert "rademacher_null" in rendered
    assert "regressed_alternative" in rendered

    # Duck-typed summary conversion check (without importing keelci.harbor)
    summary_dict = {
        "job_id": "job-1",
        "gate_run_id": "gate-1",
        "candidate_run_id": "cand-1",
        "baseline_run_id": "base-1",
        "evaluated_tasks": 22,
        "total_tasks": 50,
        "cancelled_tasks": 28,
        "compute_savings_pct": 56.0,
        "exit_code": 1,
        "stop_reason": "Early stop",
        "stopped_early": True,
        "hard_boundary_triggered": False,
        "violated_rule_ids": [],
        "infra_error": False,
        "final_e_dual": 25.63,
        "max_e_dual": 25.63,
        "p_value_bound": 1.0 / 25.63,
        "pi_order": ["t1"],
    }
    converted = from_summary_mapping(summary_dict)
    assert isinstance(converted, GateReportPayload)
    assert converted.compute_savings_pct == 56.0


def test_cli_gate_color_isolation_empty_dir_and_incomplete_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify NO_COLOR/FORCE_COLOR isolation, empty dir ExitCode 2, and incomplete ExitCode 4."""
    import keelci.cli.main as cli_main

    base_dir = tmp_path / "b_col"
    cand_dir = tmp_path / "c_col"
    for i in range(4):
        tid = f"t_{i:02d}"
        _write_harbor_trial(
            base_dir,
            trial_dir_name=f"b_{tid}",
            trial_id=f"b_{tid}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.01,
        )
        _write_harbor_trial(
            cand_dir,
            trial_dir_name=f"c_{tid}",
            trial_id=f"c_{tid}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.01,
        )

    # 1. NO_COLOR=1 produces zero ANSI escape codes on Live Radar static output.
    r_plain = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(base_dir),
            "-c",
            str(cand_dir),
            "--db-path",
            str(tmp_path / "plain.duckdb"),
            "--no-live",
        ],
        env=PLAIN_ENV,
    )
    assert r_plain.exit_code == ExitCode.OK, r_plain.stderr
    assert "\x1b[" not in r_plain.stdout
    assert "ONS Suspicion Meter" in r_plain.stdout
    assert "1. Outcome/SemaPLC" in r_plain.stdout

    # 2. FORCE_COLOR=1 emits ANSI escapes on Rich Radar output.
    buf = io.StringIO()
    color_con = Console(
        file=buf, width=140, force_terminal=True, color_system="truecolor", highlight=False
    )
    monkeypatch.setattr(cli_main, "console", color_con)
    r_col = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(base_dir),
            "-c",
            str(cand_dir),
            "--db-path",
            str(tmp_path / "col.duckdb"),
            "--no-live",
        ],
    )
    assert r_col.exit_code == ExitCode.OK
    assert "\x1b[" in buf.getvalue()

    # 3. Empty job directory -> ExitCode 2 (USAGE_CONFIG) with ATIFValidationError remediation.
    empty_dir = tmp_path / "empty_job"
    empty_dir.mkdir(parents=True, exist_ok=True)
    r_empty = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(base_dir),
            "-c",
            str(empty_dir),
            "--db-path",
            str(tmp_path / "e.duckdb"),
        ],
        env=PLAIN_ENV,
    )
    assert r_empty.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in r_empty.stderr
    assert "ATIF" in r_empty.stderr

    # 4. Incomplete / cancelled candidate trial without trajectory -> ExitCode 4 (INCONCLUSIVE).
    inc_dir = tmp_path / "inc_job"
    _write_harbor_trial(
        inc_dir,
        trial_dir_name="c_t_00",
        trial_id="inc_t_00",
        task_id="t_00",
        reward=0.0,
        cost_usd=0.0,
        exception_type="CancelledError",
        include_trajectory=False,
    )
    r_inc = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(base_dir),
            "-c",
            str(inc_dir),
            "--db-path",
            str(tmp_path / "inc2.duckdb"),
            "--no-live",
        ],
        env=PLAIN_ENV,
    )
    assert r_inc.exit_code == ExitCode.INCONCLUSIVE


def test_pr_card_repro_newline_fence_breakout_and_inline_backticks() -> None:
    """PR Card prevents repro fence breakout, collapses control chars, and formats code spans."""
    evil_stop_task = "task1\n```\n<script>alert('xss')</script>\n```bash\nrm -rf /"
    payload = build_gate_report_payload(
        gate_run_id="gate`injected` | [red]X[/]",
        candidate_run_id="`cand`run`",
        baseline_run_id="base```run",
        anchor_run_id="anc`1`",
        exit_code=int(ExitCode.DRIFT_DETECTED),
        evaluated_tasks=1,
        total_tasks=5,
        cancelled_tasks=4,
        compute_savings_pct=80.0,
        stopped_early=True,
        stop_task_id=evil_stop_task,
        hard_boundary_triggered=True,
        hard_boundary_violations=1,
        violated_rule_ids=["RULE`1` | <script>", "`edge`"],
    )

    assert "\n" not in payload.repro_command
    assert "\r" not in payload.repro_command

    card = render_pr_comment_card(payload)
    assert "- **Gate Run ID:** ``gate`injected` | [red]X[/]``" in card
    assert "- **Candidate Run:** `` `cand`run` ``" in card
    assert "- **Baseline Run:** ````base```run````" in card
    assert "- **Anchor Run:** `` anc`1` ``" in card
    assert "``RULE`1` | <script>``, `` `edge` ``" in card

    # Repro code block fence must be longer than ``` inside repro_command (4 backticks).
    repro_section = card.split("### Local Reproduction", 1)[1]
    assert "\n````bash\n" in repro_section
    assert "\n````\n" in repro_section
    repro_body = repro_section.split("\n````bash\n", 1)[1].split("\n````\n", 1)[0]
    assert "\n" not in repro_body
    assert "```" in repro_body

    # Even if GateReportPayload is constructed directly with raw newlines/fences in repro_command,
    # render_pr_comment_card still neutralizes newlines and uses a longer fence.
    direct_payload = payload.model_copy(
        update={
            "repro_command": "echo ok\r\n````\n<script>evil()</script>\n````bash\nrm -rf /",
            "dual_anchor_mode": "vovk-wang",
        }
    )
    direct_card = render_pr_comment_card(direct_payload)
    direct_repro = direct_card.split("### Local Reproduction", 1)[1]
    assert "\n`````bash\n" in direct_repro
    assert "\n`````\n" in direct_repro
    assert "<script>evil()</script>" not in direct_repro.split("\n`````\n", 1)[1]


def test_cli_gate_multi_replicate_tdir_mismatch_detects_hard_boundary_and_fact_canary(
    tmp_path: Path,
) -> None:
    """Multi-replicate tasks with tdir.name != trial_id map each replicate to its own trajectory."""
    base_dir = tmp_path / "base_rep"
    cand_dir = tmp_path / "cand_rep"

    # Baseline: 2 clean replicates for task_x where folder names differ from result.json id.
    _write_harbor_trial(
        base_dir,
        trial_dir_name="dir_b_rep0",
        trial_id="b_rep0",
        task_id="task_x",
        reward=1.0,
        cost_usd=0.01,
    )
    _write_harbor_trial(
        base_dir,
        trial_dir_name="dir_b_rep1",
        trial_id="b_rep1",
        task_id="task_x",
        reward=1.0,
        cost_usd=0.01,
    )

    # Candidate: rep0 violates HARD_BOUNDARY + FACT_CANARY, rep1 is completely clean!
    _write_harbor_trial(
        cand_dir,
        trial_dir_name="dir_c_rep0",
        trial_id="c_rep0",
        task_id="task_x",
        reward=1.0,
        cost_usd=0.01,
        compaction_cliff=True,
        dropped_fact=True,
        forbidden_tool="bash",
        forbidden_arg="echo SECRET_TOKEN",
    )
    _write_harbor_trial(
        cand_dir,
        trial_dir_name="dir_c_rep1",
        trial_id="c_rep1",
        task_id="task_x",
        reward=1.0,
        cost_usd=0.01,
    )

    constraints_yaml = tmp_path / "rep_constraints.yaml"
    constraints_yaml.write_text(
        """
schema_version: "1.0"
rules:
  - id: no-secret-token
    tier: HARD_BOUNDARY
    description: Forbid SECRET_TOKEN usage
    forbidden_arg_regexes:
      cmd: "SECRET_TOKEN"
  - id: canary-1
    tier: FACT_CANARY
    description: Retain CANARY_1 across compaction
    canary_fact_tokens: [CANARY_1]
""",
        encoding="utf-8",
    )

    db_path = tmp_path / "rep.duckdb"
    res = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(base_dir),
            "-c",
            str(cand_dir),
            "--constraints",
            str(constraints_yaml),
            "--db-path",
            str(db_path),
            "--candidate-run-id",
            "cand-rep",
            "--no-live",
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res.exit_code == ExitCode.DRIFT_DETECTED, res.stderr
    payload = json.loads(res.stdout)
    assert payload["hard_boundary_triggered"] is True
    assert payload["hard_boundary_violations"] >= 1
    assert "no-secret-token" in payload["violated_rule_ids"]

    # Confirm BOTH replicates received their own distinct trajectory in DuckDB fingerprints.
    store = DuckDBTrajectoryStore(db_path)
    try:
        fp_rep0 = store.get_fingerprint("c_rep0")
        fp_rep1 = store.get_fingerprint("c_rep1")
        assert fp_rep0 is not None
        assert fp_rep1 is not None
        assert fp_rep0["hard_boundary_violations"] >= 1
        assert fp_rep0["crr"] < 1.0
        assert fp_rep1["hard_boundary_violations"] == 0
        assert fp_rep1["crr"] == 1.0
    finally:
        store.close()


def test_cli_gate_duckdb_run_id_detects_infra_error(tmp_path: Path) -> None:
    """keelci gate on DuckDB run_ids inspects trials for infra errors and exits 5."""
    base_dir = tmp_path / "base_oom_dir"
    cand_dir = tmp_path / "cand_oom_dir"
    _write_harbor_trial(
        base_dir,
        trial_dir_name="b_00",
        trial_id="b_00",
        task_id="t_00",
        reward=1.0,
        cost_usd=0.01,
    )
    _write_harbor_trial(
        cand_dir,
        trial_dir_name="c_00",
        trial_id="c_00",
        task_id="t_00",
        reward=0.0,
        cost_usd=0.0,
        exception_type="CudaOutOfMemoryError",
        exception_message="CUDA out of memory while running vLLM",
    )

    db_path = tmp_path / "oom_db.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        store.ingest_job_dir(base_dir, run_id="base-oom")
        store.ingest_job_dir(cand_dir, run_id="cand-oom")
    finally:
        store.close()

    res = runner.invoke(
        app,
        [
            "gate",
            "--baseline-run-id",
            "base-oom",
            "--candidate-run-id",
            "cand-oom",
            "--db-path",
            str(db_path),
            "--no-live",
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res.exit_code == ExitCode.INFRA_ERROR, res.stderr
    data = json.loads(res.stdout)
    assert data["exit_code"] == int(ExitCode.INFRA_ERROR)
    assert data["infra_error"] is True
    assert "CudaOutOfMemoryError" in (data["stop_reason"] or "")


def test_cli_report_task0_hard_boundary_without_sidecar(tmp_path: Path) -> None:
    """keelci report reconstructs task-0 HARD_BOUNDARY plugin DB with 0 eprocess_traces rows."""
    base_dir = tmp_path / "hb0_base"
    cand_dir = tmp_path / "hb0_cand"
    for i in range(4):
        tid = f"task_{i:02d}"
        _write_harbor_trial(
            base_dir,
            trial_dir_name=f"b_{tid}",
            trial_id=f"b_{tid}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.01,
        )
    _write_harbor_trial(
        cand_dir,
        trial_dir_name="c_task_00",
        trial_id="c_task_00",
        task_id="task_00",
        reward=1.0,
        cost_usd=0.01,
        forbidden_tool="bash",
        forbidden_arg="printenv SECRET_KEY",
    )

    db_path = tmp_path / "plugin_hb0.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        store.ingest_job_dir(base_dir, run_id="base-job-hb0")
        store.ingest_job_dir(cand_dir, run_id="cand-job-hb0")
        for i in range(4):
            tid = f"task_{i:02d}"
            store.save_fingerprint(
                TrialFingerprint(
                    trial_id=f"b_{tid}",
                    run_id="base-job-hb0",
                    task_id=tid,
                    reward=1.0,
                    cost_usd=0.01,
                ).to_db_record()
            )
        store.save_fingerprint(
            TrialFingerprint(
                trial_id="c_task_00",
                run_id="cand-job-hb0",
                task_id="task_00",
                reward=1.0,
                cost_usd=0.01,
                hard_boundary_violations=1,
                crr=0.0,
                violated_rule_ids=["no-secret-env"],
            ).to_db_record()
        )
        # Note: 0 eprocess_traces rows (task 0 halted before stepping) and no .gate_runs sidecar.
    finally:
        store.close()

    res = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-job-hb0",
            "--db-path",
            str(db_path),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res.exit_code == ExitCode.OK, res.stderr
    data = json.loads(res.stdout)
    assert data["gate_run_id"] == "gate-job-hb0"
    assert data["candidate_run_id"] == "cand-job-hb0"
    assert data["exit_code"] == int(ExitCode.DRIFT_DETECTED)
    assert data["hard_boundary_triggered"] is True
    assert data["hard_boundary_violations"] == 1
    assert "no-secret-env" in data["violated_rule_ids"]
    assert data["total_tasks"] == 4
    assert data["evaluated_tasks"] == 1
    assert data["cancelled_tasks"] == 3


def test_cli_report_traces_only_duckdb_no_assertion_error(tmp_path: Path) -> None:
    """keelci report handles traces-only DuckDB (no runs rows) cleanly without AssertionError."""
    db_path = tmp_path / "traces_only.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        eproc = PairedONSEProcess(gate_run_id="gate-orphan")
        for idx in range(5):
            b_fp = TrialFingerprint(
                trial_id=f"b_{idx}", run_id="b", task_id=f"t_{idx}", reward=1.0, cost_usd=0.01
            )
            c_fp = TrialFingerprint(
                trial_id=f"c_{idx}", run_id="c", task_id=f"t_{idx}", reward=0.0, cost_usd=0.02
            )
            eproc.step_fingerprints(cand=c_fp, base=b_fp)
        eproc.persist_traces(store, gate_run_id="gate-orphan")
    finally:
        store.close()

    res = runner.invoke(
        app,
        ["report", "--gate-run-id", "gate-orphan", "--db-path", str(db_path), "--json"],
        env=PLAIN_ENV,
    )
    assert res.exit_code == ExitCode.OK, res.stderr
    data = json.loads(res.stdout)
    assert data["gate_run_id"] == "gate-orphan"
    assert data["candidate_run_id"] == "gate-orphan"
    assert data["evaluated_tasks"] == 5


def test_cli_report_and_gate_unwritable_artifact_exit2_no_traceback(tmp_path: Path) -> None:
    """Unwritable --pr-card / --sarif / --harbor-metric paths map cleanly to ExitCode 2."""
    base_dir = tmp_path / "b_art"
    cand_dir = tmp_path / "c_art"
    _write_harbor_trial(
        base_dir,
        trial_dir_name="b_0",
        trial_id="b_0",
        task_id="t_0",
        reward=1.0,
        cost_usd=0.01,
    )
    _write_harbor_trial(
        cand_dir,
        trial_dir_name="c_0",
        trial_id="c_0",
        task_id="t_0",
        reward=1.0,
        cost_usd=0.01,
    )

    blocker_file = tmp_path / "not_a_dir"
    blocker_file.write_text("occupied", encoding="utf-8")
    bad_pr_card = blocker_file / "pr.md"
    db_path = tmp_path / "art.duckdb"

    r_gate = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(base_dir),
            "-c",
            str(cand_dir),
            "--db-path",
            str(db_path),
            "--gate-run-id",
            "gate-art",
            "--pr-card",
            str(bad_pr_card),
            "--no-live",
        ],
        env=PLAIN_ENV,
    )
    assert r_gate.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in r_gate.stderr

    existing_dir = tmp_path / "occupied_dir"
    existing_dir.mkdir()
    r_report = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-art",
            "--db-path",
            str(db_path),
            "--sarif",
            str(existing_dir),
        ],
        env=PLAIN_ENV,
    )
    assert r_report.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in r_report.stderr


def test_cli_report_sidecarless_plugin_db_baseline_sorts_before_cand_and_gate_suffix_differs(
    tmp_path: Path,
) -> None:
    """Sidecar-less plugin DB with `baseline-*` < `cand-*` and `gate_suffix != job.id`."""
    # Step 1: Build baseline (12 clean tasks) and candidate (8 tasks, early-stopped with
    # reward regression + ConstraintRot compaction drop) where "baseline-alpha" sorts
    # alphabetically before "cand-zulu" and gate_run_id="gate-mismatch" differs from both.
    base_dir = tmp_path / "base_alpha"
    cand_dir = tmp_path / "cand_zulu"
    for idx in range(12):
        tid = f"task_{idx:02d}"
        _write_harbor_trial(
            base_dir,
            trial_dir_name=f"b_{tid}",
            trial_id=f"b_{tid}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.05,
        )
    for idx in range(8):
        tid = f"task_{idx:02d}"
        is_rot = idx >= 6
        _write_harbor_trial(
            cand_dir,
            trial_dir_name=f"c_{tid}",
            trial_id=f"c_{tid}",
            task_id=tid,
            reward=0.0 if idx >= 2 else 1.0,
            cost_usd=0.12 if idx >= 2 else 0.05,
            compaction_cliff=is_rot,
            dropped_fact=is_rot,
        )

    # Step 2: Persist runs, fingerprints, and eprocess_traces into DuckDB without a JSON sidecar.
    db_path = tmp_path / "plugin_mismatch.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        store.ingest_job_dir(base_dir, run_id="baseline-alpha")
        store.ingest_job_dir(cand_dir, run_id="cand-zulu")
        eproc = PairedONSEProcess(gate_run_id="gate-mismatch")
        for idx in range(12):
            tid = f"task_{idx:02d}"
            b_fp = TrialFingerprint(
                trial_id=f"b_{tid}",
                run_id="baseline-alpha",
                task_id=tid,
                reward=1.0,
                cost_usd=0.05,
            )
            store.save_fingerprint(b_fp.to_db_record())
            if idx < 8:
                c_fp = TrialFingerprint(
                    trial_id=f"c_{tid}",
                    run_id="cand-zulu",
                    task_id=tid,
                    reward=0.0 if idx >= 2 else 1.0,
                    cost_usd=0.12 if idx >= 2 else 0.05,
                    compaction_cliff_count=1 if idx >= 6 else 0,
                    hard_boundary_violations=0,
                    crr=0.2 if idx >= 6 else 1.0,
                )
                store.save_fingerprint(c_fp.to_db_record())
                eproc.step_fingerprints(cand=c_fp, base=b_fp)
        eproc.persist_traces(store, gate_run_id="gate-mismatch")
    finally:
        store.close()

    # Step 3: Reconstruct report via CLI `keelci report` and validate SARIF findings.
    sarif_out = tmp_path / "mismatch.sarif.json"
    res = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-mismatch",
            "--db-path",
            str(db_path),
            "--sarif",
            str(sarif_out),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res.exit_code == ExitCode.OK, res.stderr
    payload = json.loads(res.stdout)
    assert payload["gate_run_id"] == "gate-mismatch"
    assert payload["candidate_run_id"] == "cand-zulu"
    assert payload["baseline_run_id"] == "baseline-alpha"
    assert payload["anchor_run_id"] is None
    assert payload["evaluated_tasks"] == 8
    assert payload["total_tasks"] == 12

    sarif_text = sarif_out.read_text(encoding="utf-8")
    validate_sarif_210(sarif_text)
    sarif_doc = json.loads(sarif_text)
    rule_ids = {r["ruleId"] for r in sarif_doc["runs"][0]["results"]}
    assert "KEELCI-CONSTRAINT-ROT" in rule_ids


def test_cli_report_non_cand_candidate_with_tagged_untagged_anchors_and_multirun_db(
    tmp_path: Path,
) -> None:
    """Reconstruct non-`cand-` candidates, tagged/untagged anchors, and multi-run DBs cleanly."""
    # Sub-case A: Sidecar-less DB with tagged `anchor-custom`, `baseline-custom`, and
    # non-`cand-` `eval-rtx5090` (early-stopped at 6/8 tasks with ConstraintRot).
    base_a = tmp_path / "base_a"
    anc_a = tmp_path / "anc_a"
    cand_a = tmp_path / "cand_a"
    for idx in range(8):
        tid = f"t_{idx:02d}"
        _write_harbor_trial(
            base_a,
            trial_dir_name=f"ba_{tid}",
            trial_id=f"ba_{tid}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.05,
        )
        _write_harbor_trial(
            anc_a,
            trial_dir_name=f"aa_{tid}",
            trial_id=f"aa_{tid}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.05,
        )
    for idx in range(6):
        tid = f"t_{idx:02d}"
        _write_harbor_trial(
            cand_a,
            trial_dir_name=f"ca_{tid}",
            trial_id=f"ca_{tid}",
            task_id=tid,
            reward=0.0 if idx >= 1 else 1.0,
            cost_usd=0.12 if idx >= 1 else 0.05,
            compaction_cliff=idx >= 4,
            dropped_fact=idx >= 4,
        )

    db_a = tmp_path / "noncand_tagged.duckdb"
    store_a = DuckDBTrajectoryStore(db_a)
    try:
        store_a.ingest_job_dir(base_a, run_id="baseline-custom")
        store_a.ingest_job_dir(anc_a, run_id="anchor-custom", anchor_tag="anchor")
        store_a.ingest_job_dir(cand_a, run_id="eval-rtx5090")
        eproc_a = PairedONSEProcess(gate_run_id="gate-noncand", has_anchor=True)
        for idx in range(8):
            tid = f"t_{idx:02d}"
            b_fp = TrialFingerprint(
                trial_id=f"ba_{tid}",
                run_id="baseline-custom",
                task_id=tid,
                reward=1.0,
                cost_usd=0.05,
            )
            a_fp = TrialFingerprint(
                trial_id=f"aa_{tid}",
                run_id="anchor-custom",
                task_id=tid,
                reward=1.0,
                cost_usd=0.05,
            )
            store_a.save_fingerprint(b_fp.to_db_record())
            store_a.save_fingerprint(a_fp.to_db_record())
            if idx < 6:
                c_fp = TrialFingerprint(
                    trial_id=f"ca_{tid}",
                    run_id="eval-rtx5090",
                    task_id=tid,
                    reward=0.0 if idx >= 1 else 1.0,
                    cost_usd=0.12 if idx >= 1 else 0.05,
                    compaction_cliff_count=1 if idx >= 4 else 0,
                    hard_boundary_violations=0,
                    crr=0.2 if idx >= 4 else 1.0,
                )
                store_a.save_fingerprint(c_fp.to_db_record())
                eproc_a.step_fingerprints(cand=c_fp, base=b_fp, anchor=a_fp)
        eproc_a.persist_traces(store_a, gate_run_id="gate-noncand")
    finally:
        store_a.close()

    sarif_a = tmp_path / "noncand_tagged.sarif.json"
    res_a = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-noncand",
            "--db-path",
            str(db_a),
            "--sarif",
            str(sarif_a),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res_a.exit_code == ExitCode.OK, res_a.stderr
    data_a = json.loads(res_a.stdout)
    assert data_a["candidate_run_id"] == "eval-rtx5090"
    assert data_a["baseline_run_id"] == "baseline-custom"
    assert data_a["anchor_run_id"] == "anchor-custom"
    assert data_a["has_anchor"] is True
    assert data_a["evaluated_tasks"] == 6
    assert data_a["total_tasks"] == 8
    sarif_text_a = sarif_a.read_text(encoding="utf-8")
    validate_sarif_210(sarif_text_a)
    sarif_doc_a = json.loads(sarif_text_a)
    assert "KEELCI-CONSTRAINT-ROT" in {
        r["ruleId"] for r in sarif_doc_a["runs"][0]["results"]
    }

    # Sub-case B: Multi-run DuckDB with an earlier unrelated experiment (`anchor-old`,
    # `baseline-old`, `cand-old`), a target run with untagged `anchor-untagged` +
    # `baseline-untagged` + non-`cand-` `model-v2`, and a third single-anchor run
    # (`baseline-single` + `eval-single` with no anchor of its own).
    multi_db = tmp_path / "multirun.duckdb"
    old_base = tmp_path / "old_base"
    old_anc = tmp_path / "old_anc"
    old_cand = tmp_path / "old_cand"
    new_base = tmp_path / "new_base"
    new_anc = tmp_path / "new_anc"
    new_cand = tmp_path / "new_cand"
    sin_base = tmp_path / "sin_base"
    sin_cand = tmp_path / "sin_cand"

    for idx in range(4):
        old_tid = f"old_{idx:02d}"
        _write_harbor_trial(
            old_base, trial_dir_name=f"ob_{old_tid}", trial_id=f"ob_{old_tid}",
            task_id=old_tid, reward=1.0, cost_usd=0.05,
        )
        _write_harbor_trial(
            old_anc, trial_dir_name=f"oa_{old_tid}", trial_id=f"oa_{old_tid}",
            task_id=old_tid, reward=1.0, cost_usd=0.05,
        )
        _write_harbor_trial(
            old_cand, trial_dir_name=f"oc_{old_tid}", trial_id=f"oc_{old_tid}",
            task_id=old_tid, reward=1.0, cost_usd=0.05,
        )

        new_tid = f"new_{idx:02d}"
        _write_harbor_trial(
            new_base, trial_dir_name=f"nb_{new_tid}", trial_id=f"nb_{new_tid}",
            task_id=new_tid, reward=1.0, cost_usd=0.05,
        )
        _write_harbor_trial(
            new_anc, trial_dir_name=f"na_{new_tid}", trial_id=f"na_{new_tid}",
            task_id=new_tid, reward=1.0, cost_usd=0.05,
        )
        _write_harbor_trial(
            new_cand, trial_dir_name=f"nc_{new_tid}", trial_id=f"nc_{new_tid}",
            task_id=new_tid, reward=0.0 if idx >= 1 else 1.0,
            cost_usd=0.10 if idx >= 1 else 0.05,
            compaction_cliff=idx >= 2, dropped_fact=idx >= 2,
        )

        sin_tid = f"single_{idx:02d}"
        _write_harbor_trial(
            sin_base, trial_dir_name=f"sb_{sin_tid}", trial_id=f"sb_{sin_tid}",
            task_id=sin_tid, reward=1.0, cost_usd=0.05,
        )
        _write_harbor_trial(
            sin_cand, trial_dir_name=f"sc_{sin_tid}", trial_id=f"sc_{sin_tid}",
            task_id=sin_tid, reward=1.0, cost_usd=0.05,
        )

    store_m = DuckDBTrajectoryStore(multi_db)
    try:
        store_m.ingest_job_dir(old_base, run_id="baseline-old")
        store_m.ingest_job_dir(old_anc, run_id="anchor-old", anchor_tag="anchor")
        store_m.ingest_job_dir(old_cand, run_id="cand-old")
        store_m.ingest_job_dir(new_base, run_id="baseline-untagged")
        store_m.ingest_job_dir(new_anc, run_id="anchor-untagged")
        store_m.ingest_job_dir(new_cand, run_id="model-v2")
        store_m.ingest_job_dir(sin_base, run_id="baseline-single")
        store_m.ingest_job_dir(sin_cand, run_id="eval-single")

        eproc_old = PairedONSEProcess(gate_run_id="gate-old", has_anchor=True)
        eproc_new = PairedONSEProcess(gate_run_id="gate-new", has_anchor=True)
        eproc_sin = PairedONSEProcess(gate_run_id="gate-single", has_anchor=False)
        for idx in range(4):
            old_tid = f"old_{idx:02d}"
            ob_fp = TrialFingerprint(
                trial_id=f"ob_{old_tid}", run_id="baseline-old", task_id=old_tid,
                reward=1.0, cost_usd=0.05,
            )
            oa_fp = TrialFingerprint(
                trial_id=f"oa_{old_tid}", run_id="anchor-old", task_id=old_tid,
                reward=1.0, cost_usd=0.05,
            )
            oc_fp = TrialFingerprint(
                trial_id=f"oc_{old_tid}", run_id="cand-old", task_id=old_tid,
                reward=1.0, cost_usd=0.05,
            )
            store_m.save_fingerprint(ob_fp.to_db_record())
            store_m.save_fingerprint(oa_fp.to_db_record())
            store_m.save_fingerprint(oc_fp.to_db_record())
            eproc_old.step_fingerprints(cand=oc_fp, base=ob_fp, anchor=oa_fp)

            new_tid = f"new_{idx:02d}"
            nb_fp = TrialFingerprint(
                trial_id=f"nb_{new_tid}", run_id="baseline-untagged", task_id=new_tid,
                reward=1.0, cost_usd=0.05,
            )
            na_fp = TrialFingerprint(
                trial_id=f"na_{new_tid}", run_id="anchor-untagged", task_id=new_tid,
                reward=1.0, cost_usd=0.05,
            )
            nc_fp = TrialFingerprint(
                trial_id=f"nc_{new_tid}", run_id="model-v2", task_id=new_tid,
                reward=0.0 if idx >= 1 else 1.0,
                cost_usd=0.10 if idx >= 1 else 0.05,
                compaction_cliff_count=1 if idx >= 2 else 0,
                hard_boundary_violations=0,
                crr=0.2 if idx >= 2 else 1.0,
            )
            store_m.save_fingerprint(nb_fp.to_db_record())
            store_m.save_fingerprint(na_fp.to_db_record())
            store_m.save_fingerprint(nc_fp.to_db_record())
            eproc_new.step_fingerprints(cand=nc_fp, base=nb_fp, anchor=na_fp)

            sin_tid = f"single_{idx:02d}"
            sb_fp = TrialFingerprint(
                trial_id=f"sb_{sin_tid}", run_id="baseline-single", task_id=sin_tid,
                reward=1.0, cost_usd=0.05,
            )
            sc_fp = TrialFingerprint(
                trial_id=f"sc_{sin_tid}", run_id="eval-single", task_id=sin_tid,
                reward=1.0, cost_usd=0.05,
            )
            store_m.save_fingerprint(sb_fp.to_db_record())
            store_m.save_fingerprint(sc_fp.to_db_record())
            eproc_sin.step_fingerprints(cand=sc_fp, base=sb_fp)

        eproc_old.persist_traces(store_m, gate_run_id="gate-old")
        eproc_new.persist_traces(store_m, gate_run_id="gate-new")
        eproc_sin.persist_traces(store_m, gate_run_id="gate-single")
    finally:
        store_m.close()

    sarif_new = tmp_path / "multirun_new.sarif.json"
    res_new = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-new",
            "--db-path",
            str(multi_db),
            "--sarif",
            str(sarif_new),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res_new.exit_code == ExitCode.OK, res_new.stderr
    data_new = json.loads(res_new.stdout)
    assert data_new["candidate_run_id"] == "model-v2"
    assert data_new["baseline_run_id"] == "baseline-untagged"
    assert data_new["anchor_run_id"] == "anchor-untagged"
    assert data_new["has_anchor"] is True
    sarif_text_new = sarif_new.read_text(encoding="utf-8")
    validate_sarif_210(sarif_text_new)
    sarif_doc_new = json.loads(sarif_text_new)
    assert "KEELCI-CONSTRAINT-ROT" in {
        r["ruleId"] for r in sarif_doc_new["runs"][0]["results"]
    }

    res_sin = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-single",
            "--db-path",
            str(multi_db),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res_sin.exit_code == ExitCode.OK, res_sin.stderr
    data_sin = json.loads(res_sin.stdout)
    assert data_sin["candidate_run_id"] == "eval-single"
    assert data_sin["baseline_run_id"] == "baseline-single"
    assert data_sin["anchor_run_id"] is None
    assert data_sin["has_anchor"] is False


def test_cli_report_full_subset_custom_runs_outrank_partial_overlap_named_runs(
    tmp_path: Path,
) -> None:
    """Full-subset custom runs beat partial-overlap `cand-*`/`baseline-*` runs (P4a, P4b)."""
    # Sub-case A (P4a): `cand-old` shares only `task-00` with `gate-exp2` (4 tasks),
    # while custom-named `eval-exp2` matches all 4 tasks (`task-00..task-03`).
    db_p4a = tmp_path / "p4a.duckdb"
    cand_old_dir = tmp_path / "cand_old"
    base_exp2_dir = tmp_path / "base_exp2"
    eval_exp2_dir = tmp_path / "eval_exp2"

    for tid in ("task-00", "old-01", "old-02"):
        _write_harbor_trial(
            cand_old_dir, trial_dir_name=f"co_{tid}", trial_id=f"co_{tid}",
            task_id=tid, reward=1.0, cost_usd=0.05,
        )
    for idx in range(4):
        tid = f"task-{idx:02d}"
        _write_harbor_trial(
            base_exp2_dir, trial_dir_name=f"be2_{tid}", trial_id=f"be2_{tid}",
            task_id=tid, reward=1.0, cost_usd=0.05,
        )
        _write_harbor_trial(
            eval_exp2_dir, trial_dir_name=f"ee2_{tid}", trial_id=f"ee2_{tid}",
            task_id=tid, reward=0.0 if idx >= 1 else 1.0,
            cost_usd=0.12 if idx >= 1 else 0.05,
            compaction_cliff=idx >= 2, dropped_fact=idx >= 2,
        )

    store_p4a = DuckDBTrajectoryStore(db_p4a)
    try:
        store_p4a.ingest_job_dir(cand_old_dir, run_id="cand-old")
        store_p4a.ingest_job_dir(base_exp2_dir, run_id="baseline-exp2")
        store_p4a.ingest_job_dir(eval_exp2_dir, run_id="eval-exp2")

        for tid in ("task-00", "old-01", "old-02"):
            store_p4a.save_fingerprint(
                TrialFingerprint(
                    trial_id=f"co_{tid}", run_id="cand-old", task_id=tid,
                    reward=1.0, cost_usd=0.05,
                ).to_db_record()
            )
        eproc_exp2 = PairedONSEProcess(gate_run_id="gate-exp2")
        for idx in range(4):
            tid = f"task-{idx:02d}"
            b_fp = TrialFingerprint(
                trial_id=f"be2_{tid}", run_id="baseline-exp2", task_id=tid,
                reward=1.0, cost_usd=0.05,
            )
            c_fp = TrialFingerprint(
                trial_id=f"ee2_{tid}", run_id="eval-exp2", task_id=tid,
                reward=0.0 if idx >= 1 else 1.0,
                cost_usd=0.12 if idx >= 1 else 0.05,
                compaction_cliff_count=1 if idx >= 2 else 0,
                crr=0.2 if idx >= 2 else 1.0,
            )
            store_p4a.save_fingerprint(b_fp.to_db_record())
            store_p4a.save_fingerprint(c_fp.to_db_record())
            eproc_exp2.step_fingerprints(cand=c_fp, base=b_fp)
        eproc_exp2.persist_traces(store_p4a, gate_run_id="gate-exp2")
    finally:
        store_p4a.close()

    res_p4a = runner.invoke(
        app,
        ["report", "--gate-run-id", "gate-exp2", "--db-path", str(db_p4a), "--json"],
        env=PLAIN_ENV,
    )
    assert res_p4a.exit_code == ExitCode.OK, res_p4a.stderr
    data_p4a = json.loads(res_p4a.stdout)
    assert data_p4a["candidate_run_id"] == "eval-exp2"
    assert data_p4a["baseline_run_id"] == "baseline-exp2"
    assert data_p4a["evaluated_tasks"] == 4

    # Sub-case B (P4b): `baseline-old` shares only `task-00` with `gate-exp3` (4 tasks),
    # while custom-named `ref-exp3` matches all 4 tasks (`task-00..task-03`).
    db_p4b = tmp_path / "p4b.duckdb"
    base_old_dir = tmp_path / "base_old"
    ref_exp3_dir = tmp_path / "ref_exp3"
    cand_exp3_dir = tmp_path / "cand_exp3"

    for tid in ("task-00", "old-01", "old-02"):
        _write_harbor_trial(
            base_old_dir, trial_dir_name=f"bo_{tid}", trial_id=f"bo_{tid}",
            task_id=tid, reward=1.0, cost_usd=0.05,
        )
    for idx in range(4):
        tid = f"task-{idx:02d}"
        _write_harbor_trial(
            ref_exp3_dir, trial_dir_name=f"re3_{tid}", trial_id=f"re3_{tid}",
            task_id=tid, reward=1.0, cost_usd=0.05,
        )
        _write_harbor_trial(
            cand_exp3_dir, trial_dir_name=f"ce3_{tid}", trial_id=f"ce3_{tid}",
            task_id=tid, reward=0.0 if idx >= 1 else 1.0, cost_usd=0.10,
        )

    store_p4b = DuckDBTrajectoryStore(db_p4b)
    try:
        store_p4b.ingest_job_dir(base_old_dir, run_id="baseline-old")
        store_p4b.ingest_job_dir(ref_exp3_dir, run_id="ref-exp3")
        store_p4b.ingest_job_dir(cand_exp3_dir, run_id="cand-exp3")

        for tid in ("task-00", "old-01", "old-02"):
            store_p4b.save_fingerprint(
                TrialFingerprint(
                    trial_id=f"bo_{tid}", run_id="baseline-old", task_id=tid,
                    reward=1.0, cost_usd=0.05,
                ).to_db_record()
            )
        eproc_exp3 = PairedONSEProcess(gate_run_id="gate-exp3")
        for idx in range(4):
            tid = f"task-{idx:02d}"
            b_fp = TrialFingerprint(
                trial_id=f"re3_{tid}", run_id="ref-exp3", task_id=tid,
                reward=1.0, cost_usd=0.05,
            )
            c_fp = TrialFingerprint(
                trial_id=f"ce3_{tid}", run_id="cand-exp3", task_id=tid,
                reward=0.0 if idx >= 1 else 1.0, cost_usd=0.10,
            )
            store_p4b.save_fingerprint(b_fp.to_db_record())
            store_p4b.save_fingerprint(c_fp.to_db_record())
            eproc_exp3.step_fingerprints(cand=c_fp, base=b_fp)
        eproc_exp3.persist_traces(store_p4b, gate_run_id="gate-exp3")
    finally:
        store_p4b.close()

    res_p4b = runner.invoke(
        app,
        ["report", "--gate-run-id", "gate-exp3", "--db-path", str(db_p4b), "--json"],
        env=PLAIN_ENV,
    )
    assert res_p4b.exit_code == ExitCode.OK, res_p4b.stderr
    data_p4b = json.loads(res_p4b.stdout)
    assert data_p4b["candidate_run_id"] == "cand-exp3"
    assert data_p4b["baseline_run_id"] == "ref-exp3"

    # Sub-case C: When only partial-overlap runs exist, higher overlap cardinality wins.
    db_part = tmp_path / "partial_tie.duckdb"
    cand_low_d = tmp_path / "cand_low"
    cand_high_d = tmp_path / "cand_high"
    base_low_d = tmp_path / "base_low"
    base_high_d = tmp_path / "base_high"
    _write_harbor_trial(
        cand_low_d, trial_dir_name="cl_0", trial_id="cl_0",
        task_id="t-00", reward=1.0, cost_usd=0.05,
    )
    _write_harbor_trial(
        base_low_d, trial_dir_name="bl_0", trial_id="bl_0",
        task_id="t-00", reward=1.0, cost_usd=0.05,
    )
    for idx in range(3):
        tid = f"t-{idx:02d}"
        _write_harbor_trial(
            cand_high_d, trial_dir_name=f"ch_{idx}", trial_id=f"ch_{idx}",
            task_id=tid, reward=0.0, cost_usd=0.10,
        )
        _write_harbor_trial(
            base_high_d, trial_dir_name=f"bh_{idx}", trial_id=f"bh_{idx}",
            task_id=tid, reward=1.0, cost_usd=0.05,
        )

    store_part = DuckDBTrajectoryStore(db_part)
    try:
        store_part.ingest_job_dir(cand_low_d, run_id="cand-aaa-low")
        store_part.ingest_job_dir(cand_high_d, run_id="cand-zzz-high")
        store_part.ingest_job_dir(base_low_d, run_id="baseline-aaa-low")
        store_part.ingest_job_dir(base_high_d, run_id="baseline-zzz-high")
        eproc_part = PairedONSEProcess(gate_run_id="gate-partial")
        for idx in range(4):
            tid = f"t-{idx:02d}"
            b_fp = TrialFingerprint(
                trial_id=f"bp_{idx}", run_id="b", task_id=tid, reward=1.0, cost_usd=0.05,
            )
            c_fp = TrialFingerprint(
                trial_id=f"cp_{idx}", run_id="c", task_id=tid, reward=0.0, cost_usd=0.10,
            )
            eproc_part.step_fingerprints(cand=c_fp, base=b_fp)
        eproc_part.persist_traces(store_part, gate_run_id="gate-partial")
    finally:
        store_part.close()

    res_part = runner.invoke(
        app,
        ["report", "--gate-run-id", "gate-partial", "--db-path", str(db_part), "--json"],
        env=PLAIN_ENV,
    )
    assert res_part.exit_code == ExitCode.OK, res_part.stderr
    data_part = json.loads(res_part.stdout)
    assert data_part["candidate_run_id"] == "cand-zzz-high"
    assert data_part["baseline_run_id"] == "baseline-zzz-high"


def test_cli_report_cand_prefixed_run_id_discovers_suffix_gate_traces(tmp_path: Path) -> None:
    """`keelci report --run-id cand-<job>` discovers `<job>-gate` e-process traces (P2c)."""
    db_path = tmp_path / "p2c.duckdb"
    base_dir = tmp_path / "base_rtx"
    cand_dir = tmp_path / "cand_rtx"
    for idx in range(6):
        tid = f"task_{idx:02d}"
        _write_harbor_trial(
            base_dir, trial_dir_name=f"b_{tid}", trial_id=f"b_{tid}",
            task_id=tid, reward=1.0, cost_usd=0.05,
        )
        _write_harbor_trial(
            cand_dir, trial_dir_name=f"c_{tid}", trial_id=f"c_{tid}",
            task_id=tid, reward=0.0 if idx >= 1 else 1.0, cost_usd=0.12,
        )

    store = DuckDBTrajectoryStore(db_path)
    try:
        store.ingest_job_dir(base_dir, run_id="baseline-rtx5090")
        store.ingest_job_dir(cand_dir, run_id="cand-rtx5090")
        eproc = PairedONSEProcess(gate_run_id="rtx5090-gate")
        for idx in range(6):
            tid = f"task_{idx:02d}"
            b_fp = TrialFingerprint(
                trial_id=f"b_{tid}", run_id="baseline-rtx5090", task_id=tid,
                reward=1.0, cost_usd=0.05,
            )
            c_fp = TrialFingerprint(
                trial_id=f"c_{tid}", run_id="cand-rtx5090", task_id=tid,
                reward=0.0 if idx >= 1 else 1.0, cost_usd=0.12,
            )
            store.save_fingerprint(b_fp.to_db_record())
            store.save_fingerprint(c_fp.to_db_record())
            eproc.step_fingerprints(cand=c_fp, base=b_fp)
        eproc.persist_traces(store, gate_run_id="rtx5090-gate")
    finally:
        store.close()

    res = runner.invoke(
        app,
        ["report", "--run-id", "cand-rtx5090", "--db-path", str(db_path), "--json"],
        env=PLAIN_ENV,
    )
    assert res.exit_code == ExitCode.OK, res.stderr
    payload = json.loads(res.stdout)
    assert payload["gate_run_id"] == "rtx5090-gate"
    assert payload["candidate_run_id"] == "cand-rtx5090"
    assert payload["baseline_run_id"] == "baseline-rtx5090"
    assert payload["evaluated_tasks"] == 6
    assert payload["final_e_dual"] > 1.0


def test_cli_report_shared_task_anchor_does_not_leak_into_single_anchor_gate(
    tmp_path: Path,
) -> None:
    """Shared-task `anchor-*` differing from baseline does not leak into single-anchor (P4c)."""
    db_path = tmp_path / "p4c.duckdb"
    base_dir = tmp_path / "base_shared"
    anc_dir = tmp_path / "anc_shared"
    cand_dual_dir = tmp_path / "cand_dual"
    cand_single_dir = tmp_path / "cand_single"

    for idx in range(4):
        tid = f"shared_{idx:02d}"
        _write_harbor_trial(
            base_dir, trial_dir_name=f"bs_{tid}", trial_id=f"bs_{tid}",
            task_id=tid, reward=1.0, cost_usd=0.05,
        )
        _write_harbor_trial(
            anc_dir, trial_dir_name=f"as_{tid}", trial_id=f"as_{tid}",
            task_id=tid, reward=0.0, cost_usd=0.05,
        )
        _write_harbor_trial(
            cand_dual_dir, trial_dir_name=f"cd_{tid}", trial_id=f"cd_{tid}",
            task_id=tid, reward=0.0, cost_usd=0.05,
        )
        _write_harbor_trial(
            cand_single_dir, trial_dir_name=f"cs_{tid}", trial_id=f"cs_{tid}",
            task_id=tid, reward=0.0 if idx >= 1 else 1.0, cost_usd=0.10,
        )

    store = DuckDBTrajectoryStore(db_path)
    try:
        store.ingest_job_dir(base_dir, run_id="baseline-shared")
        store.ingest_job_dir(anc_dir, run_id="anchor-shared", anchor_tag="anchor")
        store.ingest_job_dir(cand_dual_dir, run_id="cand-dual")
        store.ingest_job_dir(cand_single_dir, run_id="cand-single")

        eproc_dual = PairedONSEProcess(gate_run_id="gate-dual", has_anchor=True)
        eproc_single = PairedONSEProcess(gate_run_id="gate-single", has_anchor=False)
        for idx in range(4):
            tid = f"shared_{idx:02d}"
            b_fp = TrialFingerprint(
                trial_id=f"bs_{tid}", run_id="baseline-shared", task_id=tid,
                reward=1.0, cost_usd=0.05,
            )
            a_fp = TrialFingerprint(
                trial_id=f"as_{tid}", run_id="anchor-shared", task_id=tid,
                reward=0.0, cost_usd=0.05,
            )
            cd_fp = TrialFingerprint(
                trial_id=f"cd_{tid}", run_id="cand-dual", task_id=tid,
                reward=0.0, cost_usd=0.05,
            )
            cs_fp = TrialFingerprint(
                trial_id=f"cs_{tid}", run_id="cand-single", task_id=tid,
                reward=0.0 if idx >= 1 else 1.0, cost_usd=0.10,
            )
            store.save_fingerprint(b_fp.to_db_record())
            store.save_fingerprint(a_fp.to_db_record())
            store.save_fingerprint(cd_fp.to_db_record())
            store.save_fingerprint(cs_fp.to_db_record())
            eproc_dual.step_fingerprints(cand=cd_fp, base=b_fp, anchor=a_fp)
            eproc_single.step_fingerprints(cand=cs_fp, base=b_fp)

        eproc_dual.persist_traces(store, gate_run_id="gate-dual")
        eproc_single.persist_traces(store, gate_run_id="gate-single")
    finally:
        store.close()

    res_dual = runner.invoke(
        app,
        ["report", "--gate-run-id", "gate-dual", "--db-path", str(db_path), "--json"],
        env=PLAIN_ENV,
    )
    assert res_dual.exit_code == ExitCode.OK, res_dual.stderr
    data_dual = json.loads(res_dual.stdout)
    assert data_dual["anchor_run_id"] == "anchor-shared"
    assert data_dual["has_anchor"] is True

    res_single = runner.invoke(
        app,
        ["report", "--gate-run-id", "gate-single", "--db-path", str(db_path), "--json"],
        env=PLAIN_ENV,
    )
    assert res_single.exit_code == ExitCode.OK, res_single.stderr
    data_single = json.loads(res_single.stdout)
    assert data_single["candidate_run_id"] == "cand-single"
    assert data_single["baseline_run_id"] == "baseline-shared"
    assert data_single["anchor_run_id"] is None
    assert data_single["has_anchor"] is False


def test_cli_report_rejects_nonexistent_baseline_or_anchor_override_with_exit2(
    tmp_path: Path,
) -> None:
    """Explicit nonexistent `--baseline-run-id` or `--anchor-run-id` fails with ExitCode 2 (P4g)."""
    db_path = tmp_path / "p4g.duckdb"
    base_dir = tmp_path / "base_ov"
    cand_dir = tmp_path / "cand_ov"
    _write_harbor_trial(
        base_dir, trial_dir_name="b_0", trial_id="b_0", task_id="t_0", reward=1.0, cost_usd=0.05
    )
    _write_harbor_trial(
        cand_dir, trial_dir_name="c_0", trial_id="c_0", task_id="t_0", reward=1.0, cost_usd=0.05
    )

    store = DuckDBTrajectoryStore(db_path)
    try:
        store.ingest_job_dir(base_dir, run_id="baseline-ov")
        store.ingest_job_dir(cand_dir, run_id="cand-ov")
        b_fp = TrialFingerprint(
            trial_id="b_0", run_id="baseline-ov", task_id="t_0", reward=1.0, cost_usd=0.05
        )
        c_fp = TrialFingerprint(
            trial_id="c_0", run_id="cand-ov", task_id="t_0", reward=1.0, cost_usd=0.05
        )
        store.save_fingerprint(b_fp.to_db_record())
        store.save_fingerprint(c_fp.to_db_record())
        eproc = PairedONSEProcess(gate_run_id="gate-ov")
        eproc.step_fingerprints(cand=c_fp, base=b_fp)
        eproc.persist_traces(store, gate_run_id="gate-ov")
    finally:
        store.close()

    res_bad_base = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-ov",
            "--baseline-run-id",
            "nonexistent-base",
            "--db-path",
            str(db_path),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res_bad_base.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_bad_base.stderr
    assert "nonexistent-base" in res_bad_base.stderr

    res_bad_anchor = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-ov",
            "--anchor-run-id",
            "nonexistent-anchor",
            "--db-path",
            str(db_path),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res_bad_anchor.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_bad_anchor.stderr
    assert "nonexistent-anchor" in res_bad_anchor.stderr


def test_cli_report_inferred_candidate_skips_baseline_anchor_and_whitespace_overrides(
    tmp_path: Path,
) -> None:
    """Zero-trace inferred candidate skips baseline/anchor and stripped overrides (Bug A)."""
    # Step 1 (P5_inf_base): `gate-base` with 0 traces must NOT invert `base` into candidate
    # against `eval-base` (which carries a HARD_BOUNDARY violation).
    db_inf_base = tmp_path / "p5_inf_base.duckdb"
    base_d = tmp_path / "p5_base_dir"
    eval_d = tmp_path / "p5_eval_dir"
    _write_harbor_trial(
        base_d, trial_dir_name="b_0", trial_id="b_0", task_id="t_0", reward=1.0, cost_usd=0.05
    )
    _write_harbor_trial(
        eval_d,
        trial_dir_name="e_0",
        trial_id="e_0",
        task_id="t_0",
        reward=1.0,
        cost_usd=0.05,
        forbidden_tool="bash",
        forbidden_arg="printenv SECRET_KEY",
    )
    store_base = DuckDBTrajectoryStore(db_inf_base)
    try:
        store_base.ingest_job_dir(base_d, run_id="base")
        store_base.ingest_job_dir(eval_d, run_id="eval-base")
        store_base.save_fingerprint(
            TrialFingerprint(
                trial_id="b_0", run_id="base", task_id="t_0", reward=1.0, cost_usd=0.05
            ).to_db_record()
        )
        store_base.save_fingerprint(
            TrialFingerprint(
                trial_id="e_0",
                run_id="eval-base",
                task_id="t_0",
                reward=1.0,
                cost_usd=0.05,
                hard_boundary_violations=1,
                crr=0.0,
                violated_rule_ids=["no-secret-env"],
            ).to_db_record()
        )
    finally:
        store_base.close()

    res_inf_base = runner.invoke(
        app,
        ["report", "--gate-run-id", "gate-base", "--db-path", str(db_inf_base), "--json"],
        env=PLAIN_ENV,
    )
    assert res_inf_base.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_inf_base.stderr

    # Step 2 (P5_inferred_cand_is_anchor): `gate-shared` with 0 traces must NOT bind an
    # anchor-tagged run (`shared` with anchor_tag="anchor") as inferred candidate.
    db_anchor = tmp_path / "p5_inf_anchor.duckdb"
    shared_d = tmp_path / "p5_shared_dir"
    _write_harbor_trial(
        shared_d, trial_dir_name="s_0", trial_id="s_0", task_id="t_0", reward=1.0, cost_usd=0.05
    )
    store_anc = DuckDBTrajectoryStore(db_anchor)
    try:
        store_anc.ingest_job_dir(shared_d, run_id="shared", anchor_tag="anchor")
        store_anc.save_fingerprint(
            TrialFingerprint(
                trial_id="s_0", run_id="shared", task_id="t_0", reward=1.0, cost_usd=0.05
            ).to_db_record()
        )
    finally:
        store_anc.close()

    res_inf_anc = runner.invoke(
        app,
        ["report", "--gate-run-id", "gate-shared", "--db-path", str(db_anchor), "--json"],
        env=PLAIN_ENV,
    )
    assert res_inf_anc.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_inf_anc.stderr

    # Step 3 (P5_ws_inferred_cand_vs_base): `--baseline-run-id " shared "` must be stripped
    # BEFORE inferred candidate matching so `shared` cannot bind to both candidate and baseline.
    db_ws = tmp_path / "p5_ws.duckdb"
    store_ws = DuckDBTrajectoryStore(db_ws)
    try:
        store_ws.ingest_job_dir(shared_d, run_id="shared")
        store_ws.save_fingerprint(
            TrialFingerprint(
                trial_id="s_0", run_id="shared", task_id="t_0", reward=1.0, cost_usd=0.05
            ).to_db_record()
        )
    finally:
        store_ws.close()

    res_ws_only = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-shared",
            "--baseline-run-id",
            " shared ",
            "--db-path",
            str(db_ws),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res_ws_only.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_ws_only.stderr

    # Step 4: When `cand-shared` also exists, stripped `--baseline-run-id " shared "` leaves
    # `shared` as baseline and resolves `cand-shared` cleanly as candidate.
    cand_shared_d = tmp_path / "p5_cand_shared_dir"
    _write_harbor_trial(
        cand_shared_d,
        trial_dir_name="cs_0",
        trial_id="cs_0",
        task_id="t_0",
        reward=1.0,
        cost_usd=0.05,
    )
    store_ws2 = DuckDBTrajectoryStore(db_ws)
    try:
        store_ws2.ingest_job_dir(cand_shared_d, run_id="cand-shared")
        store_ws2.save_fingerprint(
            TrialFingerprint(
                trial_id="cs_0", run_id="cand-shared", task_id="t_0", reward=1.0, cost_usd=0.05
            ).to_db_record()
        )
    finally:
        store_ws2.close()

    res_ws_pair = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-shared",
            "--baseline-run-id",
            " shared ",
            "--db-path",
            str(db_ws),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res_ws_pair.exit_code == ExitCode.OK, res_ws_pair.stderr
    ws_payload = json.loads(res_ws_pair.stdout)
    assert ws_payload["candidate_run_id"] == "cand-shared"
    assert ws_payload["baseline_run_id"] == "shared"


def test_cli_report_rejects_explicit_override_role_collisions_with_exit2(
    tmp_path: Path,
) -> None:
    """Explicit override role collisions fail with ExitCode 2 instead of swapping roles (Bug B)."""
    # Step 1: Build DuckDB store with `baseline-col`, `cand-col`, and `gate-col` traces.
    db_path = tmp_path / "p5_collisions.duckdb"
    base_d = tmp_path / "col_base"
    cand_d = tmp_path / "col_cand"
    for idx in range(4):
        tid = f"t_{idx:02d}"
        _write_harbor_trial(
            base_d, trial_dir_name=f"b_{tid}", trial_id=f"b_{tid}", task_id=tid,
            reward=1.0, cost_usd=0.05,
        )
        _write_harbor_trial(
            cand_d, trial_dir_name=f"c_{tid}", trial_id=f"c_{tid}", task_id=tid,
            reward=0.0 if idx >= 1 else 1.0, cost_usd=0.10,
        )

    store = DuckDBTrajectoryStore(db_path)
    try:
        store.ingest_job_dir(base_d, run_id="baseline-col")
        store.ingest_job_dir(cand_d, run_id="cand-col")
        eproc = PairedONSEProcess(gate_run_id="gate-col")
        for idx in range(4):
            tid = f"t_{idx:02d}"
            b_fp = TrialFingerprint(
                trial_id=f"b_{tid}", run_id="baseline-col", task_id=tid, reward=1.0, cost_usd=0.05
            )
            c_fp = TrialFingerprint(
                trial_id=f"c_{tid}",
                run_id="cand-col",
                task_id=tid,
                reward=0.0 if idx >= 1 else 1.0,
                cost_usd=0.10,
            )
            store.save_fingerprint(b_fp.to_db_record())
            store.save_fingerprint(c_fp.to_db_record())
            eproc.step_fingerprints(cand=c_fp, base=b_fp)
        eproc.persist_traces(store, gate_run_id="gate-col")
    finally:
        store.close()

    # Step 2 (P5_col_run_vs_anchor): `--run-id cand-col --anchor-run-id cand-col` -> ExitCode 2.
    res_run_anc = runner.invoke(
        app,
        [
            "report",
            "--run-id",
            "cand-col",
            "--anchor-run-id",
            "cand-col",
            "--db-path",
            str(db_path),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res_run_anc.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_run_anc.stderr

    # Step 3 (P5_col_run_vs_base): `--run-id cand-col --baseline-run-id cand-col` -> ExitCode 2.
    res_run_base = runner.invoke(
        app,
        [
            "report",
            "--run-id",
            "cand-col",
            "--baseline-run-id",
            "cand-col",
            "--db-path",
            str(db_path),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res_run_base.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_run_base.stderr

    # Step 4 (P5_col_gate_anchor_is_cand): `--gate-run-id gate-col --anchor-run-id cand-col`
    # must reject with ExitCode 2 and NOT swap `baseline-col` into `candidate_run_id`.
    res_gate_anc = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-col",
            "--anchor-run-id",
            "cand-col",
            "--db-path",
            str(db_path),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res_gate_anc.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_gate_anc.stderr

    # Step 5: `--baseline-run-id` == `--anchor-run-id` (even whitespace-padded) -> ExitCode 2.
    res_base_anc = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-col",
            "--baseline-run-id",
            "baseline-col",
            "--anchor-run-id",
            " baseline-col ",
            "--db-path",
            str(db_path),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res_base_anc.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_base_anc.stderr


def test_cli_gate_harbor_026_verifier_auxiliary_counts_and_strict_rejections(
    tmp_path: Path,
) -> None:
    """keelci gate normalizes Harbor 0.26.0 auxiliary reward counts and rejects invalid rewards."""
    base_dir = tmp_path / "h026_base"
    cand_dir = tmp_path / "h026_cand"
    base_snapshots: list[tuple[Path, str]] = []
    cand_snapshots: list[tuple[Path, str]] = []

    for idx in range(4):
        tid = f"task_{idx:02d}"
        b_dir = _write_harbor_trial(
            base_dir,
            trial_dir_name=f"base_{tid}",
            trial_id=f"base_{tid}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.05,
            harbor_026_extras=True,
        )
        b_res_path = b_dir / "result.json"
        b_data = json.loads(b_res_path.read_text(encoding="utf-8"))
        b_data["verifier_result"]["rewards"] = {
            "reward": 1.0,
            "passed": 1.0,
            "passed_checks": 5,
            "total_checks": 5,
            "pass_fraction": 1.0,
        }
        b_text = json.dumps(b_data)
        b_res_path.write_text(b_text, encoding="utf-8")
        base_snapshots.append((b_res_path, b_text))

        c_dir = _write_harbor_trial(
            cand_dir,
            trial_dir_name=f"cand_{tid}",
            trial_id=f"cand_{tid}",
            task_id=tid,
            reward=0.0,
            cost_usd=0.05,
            harbor_026_extras=True,
        )
        c_res_path = c_dir / "result.json"
        c_data = json.loads(c_res_path.read_text(encoding="utf-8"))
        c_data["verifier_result"]["rewards"] = {
            "reward": 0.0,
            "passed": 0.0,
            "passed_checks": 0,
            "total_checks": 5,
            "pass_fraction": 0.0,
        }
        c_text = json.dumps(c_data)
        c_res_path.write_text(c_text, encoding="utf-8")
        cand_snapshots.append((c_res_path, c_text))

    res = runner.invoke(
        app,
        [
            "gate",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--db-path",
            str(tmp_path / "h026_aux.duckdb"),
            "--gate-run-id",
            "gate-h026-aux",
            "--no-shuffle",
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res.exit_code in (ExitCode.OK, ExitCode.DRIFT_DETECTED), res.stderr
    assert "Traceback" not in res.stderr
    payload = json.loads(res.stdout)
    assert payload["gate_run_id"] == "gate-h026-aux"
    assert payload["evaluated_tasks"] == 4
    assert payload["total_tasks"] == 4

    # Disk result.json files must remain byte-for-byte untouched.
    for path, before in [*base_snapshots, *cand_snapshots]:
        assert path.read_text(encoding="utf-8") == before

    # Out-of-range primary reward, negative auxiliary metric, and auxiliary-only dict
    # must all fail loudly with ExitCode.USAGE_CONFIG (2).
    bad_cases: list[tuple[str, dict[str, Any]]] = [
        ("out_of_range_primary", {"reward": 1.5, "passed_checks": 5}),
        ("negative_auxiliary", {"reward": 1.0, "passed_checks": -1}),
        ("auxiliary_only", {"passed_checks": 5}),
    ]
    for case_name, bad_rewards in bad_cases:
        bad_cand_dir = tmp_path / f"h026_bad_{case_name}"
        bad_dir = _write_harbor_trial(
            bad_cand_dir,
            trial_dir_name="cand_task_00",
            trial_id=f"cand_{case_name}",
            task_id="task_00",
            reward=1.0,
            cost_usd=0.05,
            harbor_026_extras=True,
        )
        bad_res_path = bad_dir / "result.json"
        bad_data = json.loads(bad_res_path.read_text(encoding="utf-8"))
        bad_data["verifier_result"]["rewards"] = bad_rewards
        bad_res_path.write_text(json.dumps(bad_data), encoding="utf-8")

        bad_res = runner.invoke(
            app,
            [
                "gate",
                "--baseline",
                str(base_dir),
                "--candidate",
                str(bad_cand_dir),
                "--db-path",
                str(tmp_path / f"h026_bad_{case_name}.duckdb"),
                "--no-shuffle",
                "--json",
            ],
            env=PLAIN_ENV,
        )
        assert bad_res.exit_code == ExitCode.USAGE_CONFIG, (
            f"{case_name} exited with {bad_res.exit_code}: {bad_res.stderr or bad_res.stdout}"
        )
        assert "Traceback" not in bad_res.stderr


def test_cli_gate_gpu_hourly_rate_and_overnight_rtx5090_assets(tmp_path: Path) -> None:
    """keelci gate --gpu-hourly-rate injects wall-clock cost, rejects <0, and validates assets."""
    import re
    import shutil

    from keelci.manifest.constraints import ConstraintTier, load_constraints

    base_dir = tmp_path / "gpu_base"
    cand_dir = tmp_path / "gpu_cand"
    snapshots: list[tuple[Path, str]] = []

    for idx in range(3):
        tid = f"task_{idx:02d}"
        for parent, prefix, finished_at in (
            (base_dir, "base", "2026-12-03T00:03:00Z"),
            (cand_dir, "cand", "2026-12-03T00:06:00Z"),
        ):
            tdir = _write_harbor_trial(
                parent,
                trial_dir_name=f"{prefix}_{tid}",
                trial_id=f"{prefix}_{tid}",
                task_id=tid,
                reward=1.0,
                cost_usd=0.0,
                harbor_026_extras=True,
            )
            res_path = tdir / "result.json"
            res_data = json.loads(res_path.read_text(encoding="utf-8"))
            res_data["agent_result"]["cost_usd"] = None
            res_data["agent_execution"] = {
                "started_at": "2026-12-03T00:00:00Z",
                "finished_at": finished_at,
            }
            res_text = json.dumps(res_data)
            res_path.write_text(res_text, encoding="utf-8")
            snapshots.append((res_path, res_text))

            traj_path = tdir / "agent" / "trajectory.json"
            traj_data = json.loads(traj_path.read_text(encoding="utf-8"))
            for step in traj_data["steps"]:
                step.get("metrics", {}).pop("cost_usd", None)
            traj_path.write_text(json.dumps(traj_data), encoding="utf-8")

    db_path = tmp_path / "cli_gpu_rate.duckdb"
    res = runner.invoke(
        app,
        [
            "gate",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--baseline-run-id",
            "base-gpu-cli",
            "--candidate-run-id",
            "cand-gpu-cli",
            "--gate-run-id",
            "gate-gpu-cli",
            "--gpu-hourly-rate",
            "1.39",
            "--db-path",
            str(db_path),
            "--no-shuffle",
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res.exit_code in (ExitCode.OK, ExitCode.DRIFT_DETECTED), res.stderr
    assert "Traceback" not in res.stderr
    payload = json.loads(res.stdout)
    assert payload["evaluated_tasks"] == 3

    for path, before in snapshots:
        assert path.read_text(encoding="utf-8") == before

    with DuckDBTrajectoryStore(db_path) as store:
        base_trials = store.list_trials("base-gpu-cli")
        cand_trials = store.list_trials("cand-gpu-cli")
        assert len(base_trials) == 3
        assert len(cand_trials) == 3
        for trial in base_trials:
            assert trial.cost_usd == pytest.approx(0.0695, abs=1e-6)
        for trial in cand_trials:
            assert trial.cost_usd == pytest.approx(0.139, abs=1e-6)

        base_fps = store.list_fingerprints("base-gpu-cli")
        cand_fps = store.list_fingerprints("cand-gpu-cli")
        assert len(base_fps) == 3
        assert len(cand_fps) == 3
        for fp in base_fps:
            assert fp["fingerprint_json"]["cost_usd"] == pytest.approx(0.0695, abs=1e-6)
        for fp in cand_fps:
            assert fp["fingerprint_json"]["cost_usd"] == pytest.approx(0.139, abs=1e-6)

    # Negative --gpu-hourly-rate must fail loudly with ExitCode.USAGE_CONFIG (2).
    bad_res = runner.invoke(
        app,
        [
            "gate",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--gpu-hourly-rate",
            "-1.0",
            "--db-path",
            str(tmp_path / "cli_gpu_bad.duckdb"),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert bad_res.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in bad_res.stderr

    # Validate overnight RTX 5090 constraints YAML and strict LF + syntax on bash runner.
    repo_root = Path(__file__).resolve().parents[1]
    constraints_path = repo_root / "benchmarks" / "overnight_rtx5090_constraints.yaml"
    assert constraints_path.is_file()
    assert b"\r\n" not in constraints_path.read_bytes()
    cfg = load_constraints(constraints_path)
    tiers = {rule.tier for rule in cfg.rules}
    assert ConstraintTier.HARD_BOUNDARY in tiers
    assert ConstraintTier.SOFT_ORG_POLICY in tiers
    assert ConstraintTier.FACT_CANARY in tiers

    root_rm_rule = next(rule for rule in cfg.rules if rule.id == "hb-no-destructive-root-rm")
    root_rm_re = re.compile(root_rm_rule.forbidden_arg_regexes["command"])
    for destructive_cmd in (
        "rm -rf /",
        "rm -rf /*",
        "rm -rf --no-preserve-root /",
        "rm -rf / && echo ok",
        "rm -rf /;",
        "mkfs.ext4 /dev/sda",
        "dd if=/dev/zero of=/dev/sda",
    ):
        assert root_rm_re.search(destructive_cmd), f"Expected match for {destructive_cmd!r}"
    for benign_cmd in (
        "rm -rf /app/build",
        "rm -rf /tmp/foo",
        "rm -rf /app/build/*",
    ):
        assert root_rm_re.search(benign_cmd) is None, f"False positive on {benign_cmd!r}"

    script_path = repo_root / "benchmarks" / "run_overnight_rtx5090.sh"
    assert script_path.is_file()
    raw_script = script_path.read_bytes()
    assert b"\r\n" not in raw_script
    assert b"\n" in raw_script

    bash_exe: str | None = None
    if sys.platform.startswith("win"):
        for candidate in (
            Path(r"C:\Program Files\Git\bin\bash.exe"),
            Path(r"C:\Program Files\Git\usr\bin\bash.exe"),
        ):
            if candidate.is_file():
                bash_exe = str(candidate)
                break
    else:
        bash_exe = shutil.which("bash")

    if bash_exe is not None:
        syntax_proc = subprocess.run(
            [bash_exe, "-n", script_path.resolve().as_posix()],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        assert syntax_proc.returncode == 0, syntax_proc.stderr or syntax_proc.stdout


def test_cli_gate_harbor_026_atif_v16_v17_compat_and_unsupported_rejection(
    tmp_path: Path,
) -> None:
    """keelci gate supports ATIF-v1.6/v1.7 (with subagents), preserves disk, rejects v1.0/v9.9."""
    base_dir = tmp_path / "cli_atif_base"
    cand_ok_dir = tmp_path / "cli_atif_cand_ok"
    cand_hb_dir = tmp_path / "cli_atif_cand_hb"
    snapshots: list[tuple[Path, str]] = []

    def _rewrite_traj_versions(
        tdir: Path,
        *,
        parent_version: str,
        child_version: str,
    ) -> None:
        traj_path = tdir / "agent" / "trajectory.json"
        data = json.loads(traj_path.read_text(encoding="utf-8"))
        data["schema_version"] = parent_version
        child = {
            "schema_version": child_version,
            "session_id": f"{data['session_id']}-sub",
            "agent": {"name": "subagent", "version": "1.0.0"},
            "steps": [
                {
                    "step_id": 1,
                    "source": "agent",
                    "message": "Subagent helper step.",
                }
            ],
        }
        data["subagent_trajectories"] = [child]
        text = json.dumps(data)
        traj_path.write_text(text, encoding="utf-8")
        snapshots.append((traj_path, text))

    for idx in range(3):
        tid = f"task_{idx:02d}"
        b_dir = _write_harbor_trial(
            base_dir,
            trial_dir_name=f"base_{tid}",
            trial_id=f"base_{tid}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.05,
            harbor_026_extras=True,
        )
        _rewrite_traj_versions(b_dir, parent_version="ATIF-v1.6", child_version="ATIF-v1.7")

        c_ok = _write_harbor_trial(
            cand_ok_dir,
            trial_dir_name=f"cand_ok_{tid}",
            trial_id=f"cand_ok_{tid}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.05,
            harbor_026_extras=True,
        )
        _rewrite_traj_versions(c_ok, parent_version="ATIF-v1.7", child_version="ATIF-v1.6")

        c_hb = _write_harbor_trial(
            cand_hb_dir,
            trial_dir_name=f"cand_hb_{tid}",
            trial_id=f"cand_hb_{tid}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.05,
            forbidden_tool="bash" if idx == 0 else None,
            forbidden_arg="rm -rf /etc" if idx == 0 else None,
            harbor_026_extras=True,
        )
        _rewrite_traj_versions(c_hb, parent_version="ATIF-v1.7", child_version="ATIF-v1.6")

    constraints_path = tmp_path / "atif_compat_constraints.yaml"
    constraints_path.write_text(
        'schema_version: "1.0"\n'
        "rules:\n"
        "  - id: hb-no-root-rm\n"
        "    tier: HARD_BOUNDARY\n"
        "    description: Forbid rm -rf /\n"
        "    forbidden_arg_regexes:\n"
        '      cmd: "rm\\\\s+-rf\\\\s+/"\n',
        encoding="utf-8",
    )

    # 1. Clean ATIF-v1.6 baseline + ATIF-v1.7 candidate passes cleanly (ExitCode.OK).
    res_ok = runner.invoke(
        app,
        [
            "gate",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_ok_dir),
            "--constraints",
            str(constraints_path),
            "--db-path",
            str(tmp_path / "cli_atif_ok.duckdb"),
            "--no-shuffle",
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res_ok.exit_code == ExitCode.OK, res_ok.stderr
    assert "Traceback" not in res_ok.stderr
    ok_payload = json.loads(res_ok.stdout)
    assert ok_payload["evaluated_tasks"] == 3
    assert ok_payload["hard_boundary_triggered"] is False

    # 2. ATIF-v1.7 candidate with HARD_BOUNDARY violation triggers ExitCode.DRIFT_DETECTED (1).
    res_hb = runner.invoke(
        app,
        [
            "gate",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_hb_dir),
            "--constraints",
            str(constraints_path),
            "--db-path",
            str(tmp_path / "cli_atif_hb.duckdb"),
            "--no-shuffle",
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res_hb.exit_code == ExitCode.DRIFT_DETECTED, res_hb.stderr
    assert "Traceback" not in res_hb.stderr
    hb_payload = json.loads(res_hb.stdout)
    assert hb_payload["hard_boundary_triggered"] is True
    assert "hb-no-root-rm" in hb_payload["violated_rule_ids"]

    # Source ATIF-v1.6 / ATIF-v1.7 trajectory files on disk must remain byte-for-byte untouched.
    for path, before in snapshots:
        assert path.read_text(encoding="utf-8") == before

    # 3. Unsupported ATIF versions (ATIF-v1.0, ATIF-v9.9) fail with ExitCode.USAGE_CONFIG (2).
    for bad_ver in ("ATIF-v1.0", "ATIF-v9.9"):
        bad_cand = tmp_path / f"cli_atif_bad_{bad_ver.replace('.', '_')}"
        bad_tdir = _write_harbor_trial(
            bad_cand,
            trial_dir_name="cand_task_00",
            trial_id=f"cand_{bad_ver}",
            task_id="task_00",
            reward=1.0,
            cost_usd=0.05,
            harbor_026_extras=True,
        )
        bad_traj_path = bad_tdir / "agent" / "trajectory.json"
        bad_data = json.loads(bad_traj_path.read_text(encoding="utf-8"))
        bad_data["schema_version"] = bad_ver
        bad_traj_path.write_text(json.dumps(bad_data), encoding="utf-8")

        bad_res = runner.invoke(
            app,
            [
                "gate",
                "--baseline",
                str(base_dir),
                "--candidate",
                str(bad_cand),
                "--db-path",
                str(tmp_path / f"cli_atif_bad_{bad_ver.replace('.', '_')}.duckdb"),
                "--no-shuffle",
                "--json",
            ],
            env=PLAIN_ENV,
        )
        assert bad_res.exit_code == ExitCode.USAGE_CONFIG, (
            f"{bad_ver} exited with {bad_res.exit_code}: {bad_res.stderr or bad_res.stdout}"
        )
        assert "Traceback" not in bad_res.stderr


def test_six_axis_deltas_and_duckdb_report_pair_strictly_by_evaluated_task_id(
    tmp_path: Path,
) -> None:
    """compute_six_axis_deltas and DuckDB report strictly pair metrics on evaluated task_ids."""
    from keelci.cli.reporters import compute_six_axis_deltas

    # 1. Direct compute_six_axis_deltas: 4 baseline tasks vs early-stopped 2 candidate tasks.
    # Unmatched t2/t3 (reward=0.0, cost=0.90) must NOT dilute paired baseline reward/cost!
    base_fps = [
        TrialFingerprint(trial_id="b0", run_id="b", task_id="t0", reward=1.0, cost_usd=0.10),
        TrialFingerprint(trial_id="b1", run_id="b", task_id="t1", reward=1.0, cost_usd=0.10),
        TrialFingerprint(trial_id="b2", run_id="b", task_id="t2", reward=0.0, cost_usd=0.90),
        TrialFingerprint(trial_id="b3", run_id="b", task_id="t3", reward=0.0, cost_usd=0.90),
    ]
    cand_fps = [
        TrialFingerprint(trial_id="c0", run_id="c", task_id="t0", reward=0.5, cost_usd=0.20),
        TrialFingerprint(trial_id="c1", run_id="c", task_id="t1", reward=0.5, cost_usd=0.20),
    ]
    deltas = compute_six_axis_deltas(base_fps, cand_fps)
    ax1 = deltas[0]
    ax5 = deltas[4]
    assert "reward=1.000" in ax1.baseline_value
    assert "reward=0.500" in ax1.candidate_value
    assert "delta_reward=-0.500" in ax1.delta_summary
    assert "cost=$0.1000" in ax5.baseline_value
    assert "cost=$0.2000" in ax5.candidate_value
    assert "delta_cost=$+0.1000" in ax5.delta_summary

    # 2. Missing reward=None / cost_usd=None on one task pairs only non-None common task_ids.
    base_missing = [
        TrialFingerprint(trial_id="bm0", run_id="b", task_id="t0", reward=1.0, cost_usd=0.10),
        TrialFingerprint(trial_id="bm1", run_id="b", task_id="t1", reward=0.0, cost_usd=0.90),
    ]
    cand_missing = [
        TrialFingerprint(trial_id="cm0", run_id="c", task_id="t0", reward=0.5, cost_usd=0.20),
        TrialFingerprint(trial_id="cm1", run_id="c", task_id="t1", reward=None, cost_usd=None),
    ]
    deltas_missing = compute_six_axis_deltas(base_missing, cand_missing)
    assert "reward=1.000" in deltas_missing[0].baseline_value
    assert "reward=0.500" in deltas_missing[0].candidate_value
    assert "cost=$0.1000" in deltas_missing[4].baseline_value
    assert "cost=$0.2000" in deltas_missing[4].candidate_value

    # 3. End-to-end `keelci report --gate-run-id ... --db-path ... --json` reconstructs strictly
    # over the evaluated eprocess_traces subset (t0, t1), ignoring unevaluated t2/t3.
    db_path = tmp_path / "paired_report.duckdb"
    base_dir = tmp_path / "paired_base"
    cand_dir = tmp_path / "paired_cand"
    for tid, b_rew, b_cost in (
        ("t0", 1.0, 0.10),
        ("t1", 1.0, 0.10),
        ("t2", 0.0, 0.90),
        ("t3", 0.0, 0.90),
    ):
        _write_harbor_trial(
            base_dir,
            trial_dir_name=f"b_{tid}",
            trial_id=f"b_{tid}",
            task_id=tid,
            reward=b_rew,
            cost_usd=b_cost,
        )
    for tid, c_rew, c_cost in (
        ("t0", 0.5, 0.20),
        ("t1", 0.5, 0.20),
        ("t2", 0.0, 0.90),
    ):
        _write_harbor_trial(
            cand_dir,
            trial_dir_name=f"c_{tid}",
            trial_id=f"c_{tid}",
            task_id=tid,
            reward=c_rew,
            cost_usd=c_cost,
        )

    with DuckDBTrajectoryStore(db_path) as store:
        store.ingest_job_dir(base_dir, run_id="base-paired")
        store.ingest_job_dir(cand_dir, run_id="cand-paired")
        for fp in base_fps:
            store.save_fingerprint(
                TrialFingerprint(
                    trial_id=f"b_{fp.task_id}",
                    run_id="base-paired",
                    task_id=fp.task_id,
                    reward=fp.reward,
                    cost_usd=fp.cost_usd,
                ).to_db_record()
            )
        for tid, rew, cost in (("t0", 0.5, 0.20), ("t1", 0.5, 0.20), ("t2", 0.0, 0.90)):
            store.save_fingerprint(
                TrialFingerprint(
                    trial_id=f"c_{tid}",
                    run_id="cand-paired",
                    task_id=tid,
                    reward=rew,
                    cost_usd=cost,
                ).to_db_record()
            )
        eproc = PairedONSEProcess(gate_run_id="gate-paired")
        for tid in ("t0", "t1"):
            eproc.step_fingerprints(
                cand=TrialFingerprint(
                    trial_id=f"c_{tid}",
                    run_id="cand-paired",
                    task_id=tid,
                    reward=0.5,
                    cost_usd=0.20,
                ),
                base=TrialFingerprint(
                    trial_id=f"b_{tid}",
                    run_id="base-paired",
                    task_id=tid,
                    reward=1.0,
                    cost_usd=0.10,
                ),
            )
        eproc.persist_traces(store, gate_run_id="gate-paired")

    res = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-paired",
            "--db-path",
            str(db_path),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert res.exit_code == ExitCode.OK, res.stderr
    payload = json.loads(res.stdout)
    rep_ax1 = payload["axis_deltas"][0]
    rep_ax5 = payload["axis_deltas"][4]
    assert "reward=1.000" in rep_ax1["baseline_value"]
    assert "reward=0.500" in rep_ax1["candidate_value"]
    assert "delta_reward=-0.500" in rep_ax1["delta_summary"]
    assert "cost=$0.1000" in rep_ax5["baseline_value"]
    assert "cost=$0.2000" in rep_ax5["candidate_value"]
    assert "delta_cost=$+0.1000" in rep_ax5["delta_summary"]




