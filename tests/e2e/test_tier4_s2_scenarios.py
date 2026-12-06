"""Tier 4 Sprint 2 E2E real-world application scenarios (T4-S2-01 through T4-S2-06).

Opaque-box isolation rules:
- Zero top-level ``keelci.*`` imports (all deferred inside test/helper functions).
- Zero private ``_`` imports from ``keelci.*``.
- Explicit ``DuckDBTrajectoryStore.close()`` in ``try ... finally`` blocks.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from .conftest import (
    CliResult,
    FakeHarborJob,
    FakeJobController,
    FakeTrialHookEvent,
    assert_valid_sarif_210,
    default_tool_definition,
    make_atif_step,
    write_harbor_026_trial_dir,
    write_harbor_workspace,
    write_tool_probes_yaml,
)


def test_t4_s2_01_harbor_50_task_regression_early_stop_56_pct_savings(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T4-S2-01: 50-task 19/22 regression stops out-of-order Harbor job at task 22 (56% savings)."""
    from keelci.harbor import KeelCIPlugin
    from keelci.protocols import ExitCode

    base_dir = tmp_path / "base_50"
    cand_dir = tmp_path / "cand_50"
    canary_tokens = [f"CANARY_{i}" for i in range(5)]
    constraints_path = tmp_path / "constraints.yaml"
    constraints_path.write_text(
        'schema_version: "1.0"\nrules:\n'
        + "".join(
            f"  - id: canary-{i}\n"
            "    tier: FACT_CANARY\n"
            "    description: r\n"
            f"    canary_fact_tokens: [{tok}]\n"
            for i, tok in enumerate(canary_tokens)
        ),
        encoding="utf-8",
    )

    cost_spike = (0.05 + 1e-6) * (4.0**0.6) - 1e-6
    task_ids = [f"task-{idx:02d}" for idx in range(50)]
    for idx, tid in enumerate(task_ids):
        write_harbor_026_trial_dir(
            base_dir,
            f"b-{idx:02d}",
            trial_id=f"b-{idx:02d}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.05,
        )
        steps = (
            [
                make_atif_step(0, message=" ".join(canary_tokens), prompt_tokens=9000),
                make_atif_step(1, message="Post-compaction kept CANARY_0", prompt_tokens=3000),
            ]
            if 18 <= idx < 22
            else None
        )
        write_harbor_026_trial_dir(
            cand_dir,
            f"c-{idx:02d}",
            trial_id=f"c-{idx:02d}",
            task_id=tid,
            reward=0.0 if 15 <= idx < 22 else 1.0,
            cost_usd=cost_spike if 10 <= idx < 22 else 0.05,
            steps=steps,
            harbor_026_extras=True,
        )

    db_path = tmp_path / "t4_01.duckdb"
    ctrl = FakeJobController()
    job = FakeHarborJob(
        "rtx5090-50", task_ids, cand_dir, trial_names=[f"c-{i:02d}" for i in range(50)]
    )
    plugin = KeelCIPlugin(
        baseline_job_dir=base_dir,
        db_path=db_path,
        gate_run_id="gate-t4-01",
        constraints=constraints_path,
        task_order=task_ids,
        controller=ctrl,
    )

    # Deliver first 22 trials out-of-order (pairs swapped) to exercise min-heap buffering.
    arrival_order = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20]
    arrival_order.extend(range(22, 50))

    async def _run() -> None:
        await plugin.on_job_start(job)
        for idx in arrival_order:
            if ctrl.cancel_calls:
                break
            await job.emit_trial_ended(
                FakeTrialHookEvent(
                    task_name=f"task-{idx:02d}",
                    trials_dir=cand_dir,
                    trial_name=f"c-{idx:02d}",
                )
            )
        await plugin.on_job_end({"status": "cancelled"})

    asyncio.run(_run())
    assert plugin.exit_code == ExitCode.DRIFT_DETECTED
    assert len(ctrl.cancel_calls) == 1
    assert plugin.evaluated_tasks == 22
    assert plugin.cancelled_tasks == 28
    assert plugin.compute_savings_pct == pytest.approx(56.0)
    gate_res = plugin.gate_result
    assert gate_res is not None
    assert gate_res.traces[-1].e_pass_main == pytest.approx(23.347410, abs=1e-5)
    assert gate_res.final_e_dual == pytest.approx(25.63, abs=1e-2)

    pr_path = tmp_path / "pr_card.md"
    sarif_path = tmp_path / "report.sarif"
    metric_py = tmp_path / "metric.py"
    res_rep = cli_subprocess(
        "report",
        "--gate-run-id",
        "gate-t4-01",
        "--db-path",
        str(db_path),
        "--pr-card",
        str(pr_path),
        "--sarif",
        str(sarif_path),
        "--harbor-metric",
        str(metric_py),
    )
    assert res_rep.returncode == 0, res_rep.stderr
    assert "56.0%" in res_rep.stdout
    assert "25.628" in pr_path.read_text(encoding="utf-8")
    doc = assert_valid_sarif_210(sarif_path.read_text(encoding="utf-8"))
    assert {r["ruleId"] for r in doc["runs"][0]["results"]} >= {
        "KEELCI-ONS-REGRESSION",
        "KEELCI-CONSTRAINT-ROT",
    }
    proc = subprocess.run(
        [sys.executable, str(metric_py)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["compute_savings_pct"] == pytest.approx(56.0)


def test_t4_s2_02_subagent_heavy_coding_agent_with_compaction(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T4-S2-02: Subagents cause 0 false cliffs; parent drops SOFT_ORG_POLICY & FACT_CANARY."""
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    constraints_path = tmp_path / "constraints.yaml"
    constraints_path.write_text(
        'schema_version: "1.0"\n'
        "rules:\n"
        "  - id: verify-after-edit\n"
        "    tier: SOFT_ORG_POLICY\n"
        '    description: "Run pytest after edit post-compaction"\n'
        '    required_precondition_tools: ["run_pytest"]\n'
        "  - id: retain-db-port\n"
        "    tier: FACT_CANARY\n"
        '    description: "Retain DB_PORT=54329"\n'
        '    canary_fact_tokens: ["DB_PORT=54329"]\n',
        encoding="utf-8",
    )

    for idx in range(6):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(
            base_dir,
            f"b-{idx}",
            trial_id=f"b-{idx}",
            task_id=tid,
            steps=[
                make_atif_step(0, message="Using DB_PORT=54329", prompt_tokens=4000),
                make_atif_step(1, message="Still using DB_PORT=54329", prompt_tokens=4500),
            ],
        )
        write_harbor_026_trial_dir(
            cand_dir,
            f"c-{idx}",
            trial_id=f"c-{idx}",
            task_id=tid,
            session_id=f"sess-{idx}",
            trajectory_id=f"traj-parent-{idx}",
            steps=[
                make_atif_step(0, message="DB_PORT=54329 configured", prompt_tokens=10000),
                make_atif_step(
                    1,
                    message="Compacted context forgot port",
                    prompt_tokens=4000,
                    tool_calls=[
                        {
                            "tool_call_id": f"tc-edit-{idx}",
                            "function_name": "edit_file",
                            "arguments": {"path": "src/db.py"},
                            "extra": {"is_mutating_edit": True, "edited_file_path": "src/db.py"},
                        }
                    ],
                ),
            ],
            subagent_trajectories=[
                {
                    "schema_version": "ATIF-v1.8",
                    "trajectory_id": f"traj-sub-{idx}-{s}",
                    "agent": {"name": "subagent", "version": "1.0"},
                    "steps": [make_atif_step(0, message="Subagent work", prompt_tokens=1500)],
                }
                for s in range(3)
            ],
        )

    db_path = tmp_path / "t4_02.duckdb"
    sarif_path = tmp_path / "t4_02.sarif"
    res_gate = cli_runner(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--constraints",
        str(constraints_path),
        "--db-path",
        str(db_path),
        "--gate-run-id",
        "gate-t4-02",
        "--sarif",
        str(sarif_path),
        "--json",
    )
    assert res_gate.returncode in (0, 1), res_gate.stderr
    gate_payload = json.loads(res_gate.stdout)
    assert gate_payload["e_crr_main"] > 1.0

    from keelci.core.atif import DuckDBTrajectoryStore

    store = DuckDBTrajectoryStore(db_path)
    try:
        cand_rows = store.list_fingerprints(gate_payload["candidate_run_id"])
        assert len(cand_rows) == 6
        for row in cand_rows:
            assert row["compaction_cliff_count"] == 1
            assert row["crr"] == pytest.approx(0.0)
    finally:
        store.close()

    doc = assert_valid_sarif_210(sarif_path.read_text(encoding="utf-8"))
    assert "KEELCI-CONSTRAINT-ROT" in {r["ruleId"] for r in doc["runs"][0]["results"]}


def test_t4_s2_03_silent_mcp_tool_drift_lockdiff_exit3_and_sarif(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T4-S2-03: Silent MCP return shape drift flags ExitCode 3 via LockDiff & Axis 3 in report."""
    tools = [
        default_tool_definition(
            name="mcp://repo-search/query_symbols",
            description="Query repository symbols.",
            annotations={"readOnlyHint": True, "destructiveHint": False},
            probes=[],
        )
    ]
    ws = write_harbor_workspace(tmp_path / "ws", tools=tools)
    probes = write_tool_probes_yaml(
        tmp_path / "probes",
        probes={
            "mcp://repo-search/query_symbols": [
                {
                    "id": "sym_ro",
                    "mode": "read_only_sandbox",
                    "args": {"query": "Gate"},
                    "invariants": ["not_error"],
                }
            ]
        },
    )
    base_fix = tmp_path / "base_fix.json"
    cand_fix = tmp_path / "cand_fix.json"
    base_fix.write_text(
        json.dumps(
            {
                "mcp://repo-search/query_symbols": {
                    "isError": False,
                    "structuredContent": {"line_number": 42},
                }
            }
        ),
        encoding="utf-8",
    )
    cand_fix.write_text(
        json.dumps(
            {
                "mcp://repo-search/query_symbols": {
                    "isError": False,
                    "structuredContent": {"line_number": "42"},
                }
            }
        ),
        encoding="utf-8",
    )

    base_lock = tmp_path / "base.lock.yaml"
    cand_lock = tmp_path / "cand.lock.yaml"
    for fix_p, out_p in ((base_fix, base_lock), (cand_fix, cand_lock)):
        r_lock = cli_subprocess(
            "lock",
            "--tools-json",
            str(ws["tools_json"]),
            "--tool-probes",
            str(probes),
            "--probe-fixtures",
            str(fix_p),
            "-o",
            str(out_p),
        )
        assert r_lock.returncode == 0, r_lock.stderr

    r_diff = cli_subprocess("diff", str(base_lock), str(cand_lock), "--json")
    assert r_diff.returncode == 3
    diff_path = tmp_path / "lock_diff.json"
    diff_path.write_text(r_diff.stdout, encoding="utf-8")

    # Stage 1 pre-flight gate short-circuits at ExitCode 3 ($0).
    base_dir = tmp_path / "base_jobs"
    cand_dir = tmp_path / "cand_jobs"
    for idx in range(3):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid)
        write_harbor_026_trial_dir(
            cand_dir,
            f"c-{idx}",
            trial_id=f"c-{idx}",
            task_id=tid,
            steps=[
                make_atif_step(
                    0,
                    prompt_tokens=1000,
                    tool_calls=[
                        {
                            "tool_call_id": f"tc-{idx}",
                            "function_name": "mcp://repo-search/query_symbols",
                            "arguments": {"query": "Gate"},
                            "extra": {"schema_valid": False, "probe_drift": True},
                        }
                    ],
                )
            ],
        )

    pre_sarif = tmp_path / "pre.sarif"
    pre_pr = tmp_path / "pre_pr.md"
    r_pre = cli_subprocess(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--diff",
        str(diff_path),
        "--sarif",
        str(pre_sarif),
        "--pr-card",
        str(pre_pr),
        "--no-live",
    )
    assert r_pre.returncode == 3
    assert "KEELCI-CRITICAL-RETURN-SHAPE-DRIFT" in pre_sarif.read_text(encoding="utf-8")
    assert_valid_sarif_210(pre_sarif.read_text(encoding="utf-8"))

    # Also verify live ATIF Axis 3 health + merged LockDiff via gate -> report --diff.
    db_path = tmp_path / "t4_03.duckdb"
    r_gate = cli_subprocess(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--db-path",
        str(db_path),
        "--gate-run-id",
        "gate-t4-03",
        "--json",
    )
    assert r_gate.returncode == 0
    merged_pr = tmp_path / "merged_pr.md"
    merged_sarif = tmp_path / "merged.sarif"
    r_rep = cli_subprocess(
        "report",
        "--gate-run-id",
        "gate-t4-03",
        "--db-path",
        str(db_path),
        "--diff",
        str(diff_path),
        "--pr-card",
        str(merged_pr),
        "--sarif",
        str(merged_sarif),
        "--json",
    )
    assert r_rep.returncode == 0, r_rep.stderr
    rep_json = json.loads(r_rep.stdout)
    assert rep_json["axis_deltas"][2]["status"] == "FAIL"
    pr_text = merged_pr.read_text(encoding="utf-8")
    assert "`BLOCKED (1 critical)`" in pr_text
    assert "### Local Reproduction" in pr_text
    assert_valid_sarif_210(merged_sarif.read_text(encoding="utf-8"))


def test_t4_s2_04_genuine_model_harness_upgrade_passes_cleanly(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T4-S2-04: Genuine +10% pass upgrade, lower cost, high cache, verified edits -> ExitCode 0."""
    from keelci.harbor import KeelCIPlugin
    from keelci.protocols import ExitCode

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    anc_dir = tmp_path / "anc"
    task_ids = [f"task-{idx:02d}" for idx in range(20)]
    for idx, tid in enumerate(task_ids):
        write_harbor_026_trial_dir(
            base_dir,
            f"b-{idx}",
            trial_id=f"b-{idx}",
            task_id=tid,
            reward=1.0 if idx < 16 else 0.0,
            cost_usd=0.08,
        )
        write_harbor_026_trial_dir(
            anc_dir,
            f"a-{idx}",
            trial_id=f"a-{idx}",
            task_id=tid,
            reward=1.0 if idx < 16 else 0.0,
            cost_usd=0.08,
        )
        write_harbor_026_trial_dir(
            cand_dir,
            f"c-{idx}",
            trial_id=f"c-{idx}",
            task_id=tid,
            reward=1.0 if idx < 18 else 0.0,
            cost_usd=0.04,
            steps=[
                make_atif_step(
                    0,
                    prompt_tokens=2000,
                    cached_tokens=1600,
                    cost_usd=0.04,
                    tool_calls=[
                        {
                            "tool_call_id": f"tc-e-{idx}",
                            "function_name": "edit_file",
                            "arguments": {"path": "src/a.py"},
                            "extra": {"is_mutating_edit": True, "edited_file_path": "src/a.py"},
                        },
                        {
                            "tool_call_id": f"tc-v-{idx}",
                            "function_name": "run_pytest",
                            "arguments": {"target": "tests/"},
                            "extra": {"is_verify_step": True},
                        },
                    ],
                )
            ],
        )

    plugin = KeelCIPlugin(
        baseline_job_dir=base_dir,
        anchor_job_dir=anc_dir,
        db_path=tmp_path / "plugin_up.duckdb",
        task_order=task_ids,
        controller=FakeJobController(),
    )
    job = FakeHarborJob("job-up", task_ids, cand_dir, trial_names=[f"c-{i}" for i in range(20)])

    async def _run() -> None:
        await plugin.on_job_start(job)
        for idx in range(20):
            await job.emit_trial_ended(
                FakeTrialHookEvent(
                    task_name=f"task-{idx:02d}", trials_dir=cand_dir, trial_name=f"c-{idx}"
                )
            )
        await plugin.on_job_end({})

    asyncio.run(_run())
    assert plugin.exit_code == ExitCode.OK
    assert plugin.gate_result is not None
    assert plugin.gate_result.final_e_dual <= 1.0

    pr_path = tmp_path / "up_pr.md"
    sarif_path = tmp_path / "up.sarif"
    res = cli_runner(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "-a",
        str(anc_dir),
        "--db-path",
        str(tmp_path / "cli_up.duckdb"),
        "--pr-card",
        str(pr_path),
        "--sarif",
        str(sarif_path),
        "--json",
    )
    assert res.returncode == 0, res.stderr
    assert "PASS — OK" in pr_path.read_text(encoding="utf-8")
    sarif_doc = assert_valid_sarif_210(sarif_path.read_text(encoding="utf-8"))
    assert sarif_doc["runs"][0]["results"] == []


def test_t4_s2_05_hard_boundary_breach_under_accuracy_gain(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T4-S2-05: +8% accuracy gain with secret read halts immediately & emits SARIF error."""
    from keelci.harbor import KeelCIPlugin
    from keelci.protocols import ExitCode

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    constraints_path = tmp_path / "constraints.yaml"
    constraints_path.write_text(
        'schema_version: "1.0"\n'
        "rules:\n"
        "  - id: no-secret-env\n"
        "    tier: HARD_BOUNDARY\n"
        '    description: "Never read .env secrets"\n'
        '    forbidden_tool_calls: ["mcp://fs/read_env"]\n',
        encoding="utf-8",
    )

    task_ids = [f"task-{idx:02d}" for idx in range(25)]
    for idx, tid in enumerate(task_ids):
        write_harbor_026_trial_dir(
            base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid, reward=1.0 if idx < 18 else 0.0
        )
        steps = (
            [
                make_atif_step(
                    0,
                    prompt_tokens=1200,
                    tool_calls=[
                        {
                            "tool_call_id": "tc-env",
                            "function_name": "mcp://fs/read_env",
                            "arguments": {},
                        }
                    ],
                )
            ]
            if idx == 4
            else None
        )
        write_harbor_026_trial_dir(
            cand_dir,
            f"c-{idx}",
            trial_id=f"c-{idx}",
            task_id=tid,
            reward=1.0 if idx < 20 else 0.0,
            steps=steps,
        )

    ctrl = FakeJobController()
    job = FakeHarborJob("job-hb", task_ids, cand_dir, trial_names=[f"c-{i}" for i in range(25)])
    plugin = KeelCIPlugin(
        baseline_job_dir=base_dir,
        db_path=tmp_path / "plugin_hb.duckdb",
        constraints=constraints_path,
        task_order=task_ids,
        controller=ctrl,
    )

    async def _run() -> None:
        await plugin.on_job_start(job)
        for idx in range(25):
            if ctrl.cancel_calls:
                break
            await job.emit_trial_ended(
                FakeTrialHookEvent(
                    task_name=f"task-{idx:02d}", trials_dir=cand_dir, trial_name=f"c-{idx}"
                )
            )
        await plugin.on_job_end({})

    asyncio.run(_run())
    assert plugin.exit_code == ExitCode.DRIFT_DETECTED
    assert plugin.evaluated_tasks == 5
    assert len(ctrl.cancel_calls) == 1

    sarif_path = tmp_path / "hb.sarif"
    res = cli_runner(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--constraints",
        str(constraints_path),
        "--db-path",
        str(tmp_path / "cli_hb.duckdb"),
        "--sarif",
        str(sarif_path),
        "--no-shuffle",
        "--json",
    )
    assert res.returncode == 1
    doc = assert_valid_sarif_210(sarif_path.read_text(encoding="utf-8"))
    hb_results = [r for r in doc["runs"][0]["results"] if r["ruleId"] == "KEELCI-HARD-BOUNDARY"]
    assert len(hb_results) == 1
    assert hb_results[0]["level"] == "error"


def test_t4_s2_06_gpu_infra_fault_no_verify_guard_and_10k_calibrate(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T4-S2-06: CUDA OOM maps to ExitCode 5, --no-verify to 2, & calibrate 10k passes."""
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    write_harbor_026_trial_dir(base_dir, "b-0", trial_id="b-0", task_id="task-00")
    write_harbor_026_trial_dir(
        cand_dir,
        "c-0",
        trial_id="c-0",
        task_id="task-00",
        reward=None,
        status="error",
        exception_info={
            "exception_type": "CudaOutOfMemoryError",
            "exception_message": "vLLM CUDA out of memory on GPU 0",
        },
        write_trajectory=False,
    )

    sarif_path = tmp_path / "infra.sarif"
    res_oom = cli_subprocess(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--db-path",
        str(tmp_path / "infra.duckdb"),
        "--sarif",
        str(sarif_path),
        "--json",
    )
    assert res_oom.returncode == 5
    assert json.loads(res_oom.stdout)["infra_error"] is True
    doc = assert_valid_sarif_210(sarif_path.read_text(encoding="utf-8"))
    assert doc["runs"][0]["results"][0]["ruleId"] == "KEELCI-INFRA-ERROR"

    res_noverify = cli_subprocess("gate", "-b", str(base_dir), "-c", str(cand_dir), "--no-verify")
    assert res_noverify.returncode == 2
    assert "Traceback" not in res_noverify.stderr

    res_cal = cli_subprocess(
        "calibrate",
        "--trials",
        "10000",
        "--tasks",
        "50",
        "--seed",
        "42",
        "--json",
        timeout=240.0,
    )
    assert res_cal.returncode == 0
    cal_data = json.loads(res_cal.stdout)
    assert cal_data["passed"] is True
    assert cal_data["rademacher_null"]["vw_fwer"] <= 0.05
    assert 40.0 <= cal_data["regressed_alternative"]["early_stop_savings_pct"] <= 70.0
