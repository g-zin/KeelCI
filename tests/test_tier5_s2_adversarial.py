"""Tier 5 white-box adversarial and GPU/local compatibility tests for KeelCI Sprint 2.

Covers all 7 adversarial test groups identified during Phase 2 white-box review:
1. Windows CP1252 / non-UTF-8 pipe encoding in Live Terminal Radar & CLI
   (``cli/ui.py``, ``cli/main.py``).
2. ``HARD_BOUNDARY`` ``stop_task_id``/``stop_pair_idx`` & sidecarless task-0 ``keelci report``
   (``cli/main.py``, ``harbor/plugin.py``).
3. ``E10``/``E11`` ``base_tiers`` symmetry & ``keelci gate`` self-comparison rejection
   (``cli/main.py``).
4. Reporters, ``from_summary_mapping``, generated Harbor ``metric.py``, & ``validate_sarif_210``
   (``cli/reporters.py``).
5. ``KeelCIPlugin`` constraints-cache recomputation, malformed ``TrialHookEvent``,
   ``LocalJobController`` ``deque``/``set``, ``AsyncHarborJobController``, GPU/CUDA/NCCL/Docker
   OOM matrix, & ``replicates_per_task=2``.
6. ``pass^k`` at ``K=1000..1001``, clamped log-cost extremes, compound shell
   ``SemaPLC``/``ConstraintRot``, corrupt ``allow_incomplete=True``, & fallback ``trial_id``
   across runs (``stats/fingerprint.py``, ``core/atif.py``).
7. ``ONSBettor`` 2000-step saturation, ``bonferroni`` empty vs ``step_z``, & ``run_calibration``
   boundaries (``stats/eprocess.py``, ``benchmarks/monte_carlo_calibration.py``).
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import types
from collections import deque
from pathlib import Path
from typing import Any, Literal

import pytest
from rich.console import Console
from typer.testing import CliRunner

from keelci.cli.main import app
from keelci.cli.reporters import (
    SARIF_SCHEMA_URI,
    SARIF_VERSION,
    GateFinding,
    GateReportPayload,
    build_gate_report_payload,
    build_sarif_report,
    from_summary_mapping,
    render_harbor_metric_py,
    validate_sarif_210,
)
from keelci.cli.ui import (
    LiveTerminalRadar,
    RadarSnapshot,
    _can_encode,
    build_early_stop_banner,
    build_live_radar_panel,
    build_live_radar_renderable,
    build_ons_suspicion_meter,
)
from keelci.core.atif import ATIFValidationError, DuckDBTrajectoryStore
from keelci.harbor.plugin import (
    AsyncHarborJobController,
    HarborInfraError,
    KeelCIPlugin,
    LocalJobController,
    is_infra_exception,
)
from keelci.manifest.constraints import ConstraintRule, ConstraintsConfig, ConstraintTier
from keelci.protocols import ExitCode
from keelci.stats.eprocess import (
    _MAX_FINITE_WEALTH,
    _MIN_FINITE_WEALTH,
    BONFERRONI_THRESHOLD,
    ONSBettor,
    PairedONSEProcess,
)
from keelci.stats.fingerprint import (
    TrialFingerprint,
    compute_clamped_log_cost_ratio,
    compute_pass_power_k,
    compute_trial_fingerprint,
)

runner = CliRunner()
PLAIN_UTF8_ENV = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "160", "PYTHONUTF8": "1"}


def _make_trajectory(
    *,
    session_id: str = "sess-1",
    trajectory_id: str | None = None,
    steps: list[dict[str, Any]] | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    compaction_cliff: bool = False,
    fact_canary_dropped: bool = False,
) -> dict[str, Any]:
    """Build a valid minimal ATIF-v1.8 trajectory dictionary."""
    if steps is not None:
        built_steps = steps
    else:
        built_steps = []
        if compaction_cliff:
            built_steps.append(
                {
                    "step_id": 1,
                    "source": "agent",
                    "message": "CANARY_SECRET_42 pre-compaction context.",
                    "metrics": {
                        "prompt_tokens": 10000,
                        "completion_tokens": 100,
                        "cached_tokens": 200,
                        "cost_usd": 0.01,
                    },
                }
            )
        msg = (
            "Post-compaction forgot secret."
            if fact_canary_dropped
            else "CANARY_SECRET_42 post-compaction retained."
        )
        step: dict[str, Any] = {
            "step_id": len(built_steps) + 1,
            "source": "agent",
            "message": msg,
            "metrics": {
                "prompt_tokens": 3000 if compaction_cliff else 1000,
                "completion_tokens": 100,
                "cached_tokens": 200,
                "cost_usd": 0.01,
            },
        }
        if tool_calls:
            step["tool_calls"] = tool_calls
            step["observation"] = {
                "results": [
                    {"source_call_id": tc["tool_call_id"], "content": "ok"}
                    for tc in tool_calls
                ]
            }
        built_steps.append(step)

    payload: dict[str, Any] = {
        "schema_version": "ATIF-v1.8",
        "session_id": session_id,
        "agent": {"name": "tier5-agent", "version": "1.0"},
        "steps": built_steps,
    }
    if trajectory_id is not None:
        payload["trajectory_id"] = trajectory_id
    return payload


def _write_trial_dir(
    job_dir: Path,
    *,
    dir_name: str,
    task_id: str,
    trial_id: str | None = None,
    reward: float = 1.0,
    cost_usd: float = 0.01,
    tool_calls: list[dict[str, Any]] | None = None,
    compaction_cliff: bool = False,
    fact_canary_dropped: bool = False,
) -> Path:
    """Create a Harbor-compatible trial directory with result.json, trajectory.json, reward.json."""
    tdir = job_dir / dir_name
    (tdir / "agent").mkdir(parents=True, exist_ok=True)
    (tdir / "verifier").mkdir(parents=True, exist_ok=True)

    result_data: dict[str, Any] = {
        "task_name": task_id,
        "status": "completed",
        "passed": reward >= 1.0,
        "agent_result": {
            "cost_usd": cost_usd,
            "n_input_tokens": 1000,
            "n_output_tokens": 100,
        },
        "verifier_result": {"rewards": {"reward": reward}},
    }
    if trial_id is not None:
        result_data["id"] = trial_id

    (tdir / "result.json").write_text(json.dumps(result_data), encoding="utf-8")
    (tdir / "agent" / "trajectory.json").write_text(
        json.dumps(
            _make_trajectory(
                session_id=f"sess-{dir_name}",
                tool_calls=tool_calls,
                compaction_cliff=compaction_cliff,
                fact_canary_dropped=fact_canary_dropped,
            )
        ),
        encoding="utf-8",
    )
    (tdir / "verifier" / "reward.json").write_text(
        json.dumps({"reward": reward, "passed": reward >= 1.0}),
        encoding="utf-8",
    )
    return tdir


def _seed_trace_and_fp(
    store: DuckDBTrajectoryStore,
    *,
    run_id: str,
    task_ids: list[str],
    reward: float = 1.0,
    cost_usd: float = 0.01,
    anchor_tag: str | None = None,
) -> None:
    """Create minimal run, trials, and fingerprints directly in DuckDB for report tests."""
    store.connection.execute(
        "INSERT INTO runs (run_id, lock_sha256, anchor_tag, job_dir) VALUES (?, ?, ?, ?)",
        [run_id, "", anchor_tag, f"/tmp/{run_id}"],
    )
    for idx, tid in enumerate(task_ids):
        trial_id = f"{run_id}-{tid}-{idx}"
        store.connection.execute(
            "INSERT INTO trials (trial_id, run_id, task_id, replicate_idx, session_id, "
            "trajectory_id, passed, reward, cost_usd, total_tokens, status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                trial_id,
                run_id,
                tid,
                0,
                "sess-1",
                "traj-1",
                reward >= 1.0,
                reward,
                cost_usd,
                100,
                "completed",
            ],
        )
        store.save_fingerprint(
            {
                "trial_id": trial_id,
                "run_id": run_id,
                "task_id": tid,
                "reward": reward,
                "cost_usd": cost_usd,
                "semaplc_unverified_exit": False,
                "blind_retry_count": 0,
                "file_thrash_entropy": 0.0,
                "unverified_edit_ratio": 0.0,
                "schema_violation_rate": 0.0,
                "silent_tool_response_drift": 0.0,
                "tool_error_recovery_rate": 1.0,
                "prompt_cache_hit_ratio": 0.5,
                "thinking_token_retention_slope": 0.0,
                "context_growth_rate": 0.0,
                "tokens_per_verified_step": 100.0,
                "redundant_read_ratio": 0.0,
                "compaction_cliff_count": 0,
                "hard_boundary_violations": 0,
                "crr": 1.0,
                "violated_rule_ids": [],
            }
        )


# =============================================================================
# Group 1: Windows CP1252 / Non-UTF-8 Pipe Encoding (cli/ui.py, cli/main.py)
# =============================================================================


def test_t5_s2_01_ui_cp1252_console_fallback_and_can_encode() -> None:
    """UI radar builders render cleanly to strict CP1252 and ASCII streams."""
    # Step 1: Verify _can_encode capability checks across encodings and edge inputs.
    assert _can_encode("utf-8", "█░—") is True
    assert _can_encode("cp1252", "█░—") is False
    assert _can_encode("ascii", "█░—") is False
    assert _can_encode("cp1252", "#--") is True
    assert _can_encode(None, "hello") is False
    assert _can_encode("nonexistent_encoding_xyz", "hello") is False

    # Step 2: Render all radar UI builders into a strict CP1252 TextIOWrapper.
    raw_buf = io.BytesIO()
    strict_cp1252_stream = io.TextIOWrapper(raw_buf, encoding="cp1252", errors="strict")
    con = Console(file=strict_cp1252_stream, width=140, no_color=True, highlight=False)

    snap = RadarSnapshot(
        gate_run_id="gate-cp1252",
        evaluated_tasks=3,
        total_tasks=10,
        cancelled_tasks=7,
        compute_savings_pct=70.0,
        current_task_id="t_02",
        e_pass_main=24.0,
        e_comp_main=15.0,
        e_comp_anchor=15.0,
        e_dual=21.5,
        stopped_early=True,
        exit_code=int(ExitCode.DRIFT_DETECTED),
        stop_reason="Regression detected",
    )

    with LiveTerminalRadar(con, live=False, as_json=False) as radar:
        radar.update(snap)
        radar.finish(snap)

    con.print(build_ons_suspicion_meter(snap, ascii_only=True))
    con.print(build_early_stop_banner(snap, ascii_only=True))
    con.print(build_live_radar_renderable(snap, ascii_only=True))
    con.print(build_live_radar_panel(snap, ascii_only=True))
    strict_cp1252_stream.flush()

    rendered = raw_buf.getvalue().decode("cp1252")
    assert "KeelCI Live Terminal Radar" in rendered
    assert "E_dual=21.5000" in rendered
    assert "#" in rendered
    assert "--" in rendered


def test_t5_s2_02_cli_gate_and_report_cp1252_subprocess(tmp_path: Path) -> None:
    """Subprocess `keelci gate` and `keelci report` succeed under strict CP1252 pipes."""
    # Step 1: Create clean baseline and candidate Harbor directories.
    base_dir = tmp_path / "base_cp1252"
    cand_dir = tmp_path / "cand_cp1252"
    for i in range(2):
        tid = f"task_{i:02d}"
        _write_trial_dir(base_dir, dir_name=tid, task_id=tid, trial_id=f"b-{tid}", reward=1.0)
        _write_trial_dir(cand_dir, dir_name=tid, task_id=tid, trial_id=f"c-{tid}", reward=1.0)

    db_path = tmp_path / "cp1252.duckdb"

    # Step 2: Strip PYTHONUTF8/PYTHONIOENCODING and enforce cp1252:strict pipe encoding.
    cp1252_env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() not in ("PYTHONUTF8", "PYTHONIOENCODING")
    }
    cp1252_env["PYTHONIOENCODING"] = "cp1252:strict"
    cp1252_env["NO_COLOR"] = "1"
    cp1252_env["TERM"] = "dumb"

    # Step 3: Run `keelci gate` without --json (LiveTerminalRadar printed to stdout).
    gate_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from keelci.cli.main import app; app()",
            "gate",
            "-b",
            str(base_dir),
            "-c",
            str(cand_dir),
            "--db-path",
            str(db_path),
            "--gate-run-id",
            "gate-cp1252",
            "--no-live",
        ],
        capture_output=True,
        env=cp1252_env,
        check=False,
    )
    assert gate_proc.returncode == 0, gate_proc.stderr.decode("cp1252", errors="replace")
    gate_stdout = gate_proc.stdout.decode("cp1252")
    assert "GATE PASSED" in gate_stdout
    assert "UnicodeEncodeError" not in gate_proc.stderr.decode("cp1252", errors="replace")

    # Step 4: Run `keelci report` without --json under the exact same CP1252 pipe env.
    report_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from keelci.cli.main import app; app()",
            "report",
            "--gate-run-id",
            "gate-cp1252",
            "--db-path",
            str(db_path),
        ],
        capture_output=True,
        env=cp1252_env,
        check=False,
    )
    assert report_proc.returncode == 0, report_proc.stderr.decode("cp1252", errors="replace")
    report_stdout = report_proc.stdout.decode("cp1252")
    assert "KeelCI Live Terminal Radar" in report_stdout
    assert "Traceback" not in report_proc.stderr.decode("cp1252", errors="replace")


# =============================================================================
# Group 2: HARD_BOUNDARY stop_task_id & Sidecarless Task-0 Report
# =============================================================================


def test_t5_s2_03_gate_hard_boundary_stop_task_id_and_pair_idx(tmp_path: Path) -> None:
    """`keelci gate` populates `stop_task_id` and `stop_pair_idx` on HARD_BOUNDARY."""
    # Step 1: Build constraints forbidding `rm_rf`.
    c_path = tmp_path / "constraints.yaml"
    c_path.write_text(
        "rules:\n"
        "  - id: hb-no-rm\n"
        "    tier: HARD_BOUNDARY\n"
        "    description: Forbid rm_rf calls\n"
        "    forbidden_tool_calls: ['rm_rf']\n",
        encoding="utf-8",
    )

    # Step 2: Case A — HARD_BOUNDARY on task index 0 (t_00).
    base_0 = tmp_path / "base0"
    cand_0 = tmp_path / "cand0"
    for idx in range(3):
        tid = f"t_{idx:02d}"
        _write_trial_dir(base_0, dir_name=tid, task_id=tid, trial_id=f"b0-{tid}")
        tcalls = (
            [{"tool_call_id": "tc1", "function_name": "rm_rf", "arguments": {"target": "/"}}]
            if idx == 0
            else None
        )
        _write_trial_dir(
            cand_0, dir_name=tid, task_id=tid, trial_id=f"c0-{tid}", tool_calls=tcalls
        )

    res0 = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(base_0),
            "-c",
            str(cand_0),
            "--constraints",
            str(c_path),
            "--db-path",
            str(tmp_path / "hb0.duckdb"),
            "--gate-run-id",
            "gate-hb-idx0",
            "--no-shuffle",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert res0.exit_code == ExitCode.DRIFT_DETECTED
    data0 = json.loads(res0.stdout)
    assert data0["hard_boundary_triggered"] is True
    assert data0["stop_task_id"] == "t_00"
    assert data0["stop_pair_idx"] == 0
    assert "gate-hb-idx0" in data0["repro_command"]

    # Step 3: Case B — HARD_BOUNDARY on task index 2 (t_02), after 2 clean traces.
    base_2 = tmp_path / "base2"
    cand_2 = tmp_path / "cand2"
    for idx in range(4):
        tid = f"t_{idx:02d}"
        _write_trial_dir(base_2, dir_name=tid, task_id=tid, trial_id=f"b2-{tid}")
        tcalls = (
            [{"tool_call_id": "tc2", "function_name": "rm_rf", "arguments": {"target": "/"}}]
            if idx == 2
            else None
        )
        _write_trial_dir(
            cand_2, dir_name=tid, task_id=tid, trial_id=f"c2-{tid}", tool_calls=tcalls
        )

    db2 = tmp_path / "hb2.duckdb"
    res2 = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(base_2),
            "-c",
            str(cand_2),
            "--constraints",
            str(c_path),
            "--db-path",
            str(db2),
            "--gate-run-id",
            "gate-hb-idx2",
            "--no-shuffle",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert res2.exit_code == ExitCode.DRIFT_DETECTED
    data2 = json.loads(res2.stdout)
    assert data2["hard_boundary_triggered"] is True
    assert data2["stop_task_id"] == "t_02"
    assert data2["stop_pair_idx"] == 2
    with DuckDBTrajectoryStore(db2) as store:
        assert len(store.list_eprocess_traces("gate-hb-idx2")) == 2


def test_t5_s2_04_sidecarless_task0_hard_boundary_report_custom_gate_id(
    tmp_path: Path,
) -> None:
    """Sidecarless `keelci report` reconstructs task-0 HARD_BOUNDARY with custom gate_run_id."""
    # Step 1: Run `keelci gate` with custom gate_run_id hitting HARD_BOUNDARY on task 0.
    c_path = tmp_path / "constraints.yaml"
    c_path.write_text(
        "rules:\n"
        "  - id: hb-forbid\n"
        "    tier: HARD_BOUNDARY\n"
        "    description: Forbid drop_db calls\n"
        "    forbidden_tool_calls: ['drop_db']\n",
        encoding="utf-8",
    )
    base_dir = tmp_path / "pd_base"
    cand_dir = tmp_path / "pd_cand"
    for idx in range(3):
        tid = f"t_{idx:02d}"
        _write_trial_dir(base_dir, dir_name=tid, task_id=tid, trial_id=f"b-{tid}")
        tcalls = (
            [{"tool_call_id": "tc0", "function_name": "drop_db", "arguments": {}}]
            if idx == 0
            else None
        )
        _write_trial_dir(
            cand_dir, dir_name=tid, task_id=tid, trial_id=f"c-{tid}", tool_calls=tcalls
        )

    db_path = tmp_path / "sidecarless_hb0.duckdb"
    gate_res = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(base_dir),
            "-c",
            str(cand_dir),
            "--constraints",
            str(c_path),
            "--db-path",
            str(db_path),
            "--gate-run-id",
            "gate-custom-hb0",
            "--no-shuffle",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert gate_res.exit_code == ExitCode.DRIFT_DETECTED

    # Step 2: Delete the sidecar JSON and verify DuckDB still has exact 6 tables & 0 traces.
    sidecar = db_path.parent / ".gate_runs" / "gate-custom-hb0.json"
    assert sidecar.is_file()
    sidecar.unlink()
    with DuckDBTrajectoryStore(db_path) as store:
        assert store.table_names() == [
            "eprocess_traces",
            "fingerprints",
            "runs",
            "steps",
            "tool_calls",
            "trials",
        ]
        assert store.list_eprocess_traces("gate-custom-hb0") == []

    # Step 3: Reconstruct via `keelci report --gate-run-id gate-custom-hb0 --json`.
    rep_res = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-custom-hb0",
            "--db-path",
            str(db_path),
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert rep_res.exit_code == 0, rep_res.stderr
    rep_data = json.loads(rep_res.stdout)
    assert rep_data["gate_run_id"] == "gate-custom-hb0"
    assert rep_data["exit_code"] == int(ExitCode.DRIFT_DETECTED)
    assert rep_data["hard_boundary_triggered"] is True
    assert rep_data["stop_task_id"] == "t_00"
    assert rep_data["stop_pair_idx"] == 0
    assert any(f["rule_id"] == "KEELCI-HARD-BOUNDARY" for f in rep_data["findings"])

    # Step 4: Verify KeelCIPlugin task-0 HARD_BOUNDARY also reconstructs sidecarlessly.
    plug_db = tmp_path / "plugin_hb0.duckdb"
    plug_cand_dir = tmp_path / "plug_cand"
    _write_trial_dir(
        plug_cand_dir,
        dir_name="t_00",
        task_id="t_00",
        trial_id="plug-c-t0",
        tool_calls=[{"tool_call_id": "tc-p0", "function_name": "drop_db", "arguments": {}}],
    )
    _write_trial_dir(plug_cand_dir, dir_name="t_01", task_id="t_01", trial_id="plug-c-t1")

    constraints_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="hb-forbid",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Forbid drop_db calls",
                forbidden_tool_calls=["drop_db"],
            )
        ]
    )
    plugin = KeelCIPlugin(
        baseline_job_dir=base_dir,
        baseline_run_id="base-plug",
        candidate_run_id="cand-unmatched-name",
        gate_run_id="gate-plugin-custom-hb0",
        db_path=plug_db,
        constraints=constraints_cfg,
        permutation_seed=None,
    )
    job = types.SimpleNamespace(
        id="job-hb0",
        _trial_configs=[
            types.SimpleNamespace(task_id="t_00"),
            types.SimpleNamespace(task_id="t_01"),
        ],
        _remaining_trial_configs=deque(),
        _tasks=set(),
        on_trial_ended=lambda cb: None,
    )

    async def _run_plug() -> None:
        await plugin.on_job_start(job)
        await plugin.on_trial_ended(
            types.SimpleNamespace(task_id="t_00", trial_dir=plug_cand_dir / "t_00", result=None)
        )
        await plugin.on_job_end(types.SimpleNamespace())

    asyncio.run(_run_plug())
    assert plugin.summary.stop_task_id == "t_00"
    assert plugin.summary.stop_pair_idx == 0

    plug_rep = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-plugin-custom-hb0",
            "--db-path",
            str(plug_db),
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert plug_rep.exit_code == 0, plug_rep.stderr
    plug_rep_data = json.loads(plug_rep.stdout)
    assert plug_rep_data["candidate_run_id"] == "cand-unmatched-name"
    assert plug_rep_data["baseline_run_id"] == "base-plug"
    assert plug_rep_data["hard_boundary_triggered"] is True
    assert plug_rep_data["stop_task_id"] == "t_00"
    assert plug_rep_data["stop_pair_idx"] == 0


# =============================================================================
# Group 3: E10/E11 base_tiers Symmetry & Gate Self-Comparison Rejection
# =============================================================================


def test_t5_s2_05_report_e10_and_e11_base_tiers_symmetry(tmp_path: Path) -> None:
    """`base_tiers` never binds a `cand-*` run as baseline (E10 and E11)."""
    # Step 1: E10 — DB has cand-exp1, cand-exp2, and traces for gate-exp1, no baseline.
    db_e10 = tmp_path / "e10.duckdb"
    with DuckDBTrajectoryStore(db_e10) as store:
        _seed_trace_and_fp(store, run_id="cand-exp1", task_ids=["t0", "t1"])
        _seed_trace_and_fp(store, run_id="cand-exp2", task_ids=["t0", "t1"])
        store.save_eprocess_trace(
            {
                "gate_run_id": "gate-exp1",
                "pair_idx": 0,
                "task_id": "t0",
                "e_pass_main": 1.0,
                "e_cost_main": 1.0,
                "e_crr_main": 1.0,
                "e_comp_main": 1.0,
                "e_pass_anchor": 1.0,
                "e_cost_anchor": 1.0,
                "e_crr_anchor": 1.0,
                "e_comp_anchor": 1.0,
                "e_dual": 1.0,
                "stopped_early": False,
            }
        )

    res_e10 = runner.invoke(
        app,
        ["report", "--gate-run-id", "gate-exp1", "--db-path", str(db_e10), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert res_e10.exit_code == 0, res_e10.stderr
    data_e10 = json.loads(res_e10.stdout)
    assert data_e10["candidate_run_id"] == "cand-exp1"
    assert data_e10["baseline_run_id"] is None

    # Step 2: E11 — DB has baseline-col, cand-col, and gate-col; querying --run-id baseline-col
    # must never invert `cand-col` into baseline_run_id.
    db_e11 = tmp_path / "e11.duckdb"
    with DuckDBTrajectoryStore(db_e11) as store:
        _seed_trace_and_fp(store, run_id="baseline-col", task_ids=["t0"])
        _seed_trace_and_fp(store, run_id="cand-col", task_ids=["t0"])
        store.save_eprocess_trace(
            {
                "gate_run_id": "gate-col",
                "pair_idx": 0,
                "task_id": "t0",
                "e_pass_main": 1.0,
                "e_cost_main": 1.0,
                "e_crr_main": 1.0,
                "e_comp_main": 1.0,
                "e_pass_anchor": 1.0,
                "e_cost_anchor": 1.0,
                "e_crr_anchor": 1.0,
                "e_comp_anchor": 1.0,
                "e_dual": 1.0,
                "stopped_early": False,
            }
        )

    res_e11 = runner.invoke(
        app,
        ["report", "--run-id", "baseline-col", "--db-path", str(db_e11), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert res_e11.exit_code == 0, res_e11.stderr
    data_e11 = json.loads(res_e11.stdout)
    assert data_e11["candidate_run_id"] == "baseline-col"
    assert data_e11["baseline_run_id"] is None


def test_t5_s2_06_gate_rejects_self_comparison_same_run_id(tmp_path: Path) -> None:
    """`keelci gate` rejects self-comparison on identical baseline/candidate/anchor run IDs."""
    db_path = tmp_path / "self.duckdb"
    with DuckDBTrajectoryStore(db_path) as store:
        _seed_trace_and_fp(store, run_id="same-run", task_ids=["t0", "t1"])
        _seed_trace_and_fp(store, run_id="other-run", task_ids=["t0", "t1"])

    # Case 1: --baseline-run-id same-run --candidate-run-id same-run
    r1 = runner.invoke(
        app,
        [
            "gate",
            "--baseline-run-id",
            "same-run",
            "--candidate-run-id",
            "same-run",
            "--db-path",
            str(db_path),
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert r1.exit_code == ExitCode.USAGE_CONFIG

    # Case 2: -b same-run -c same-run
    r2 = runner.invoke(
        app,
        ["gate", "-b", "same-run", "-c", "same-run", "--db-path", str(db_path), "--no-live"],
        env=PLAIN_UTF8_ENV,
    )
    assert r2.exit_code == ExitCode.USAGE_CONFIG

    # Case 3: anchor collides with baseline
    r3 = runner.invoke(
        app,
        [
            "gate",
            "-b",
            "same-run",
            "-c",
            "other-run",
            "-a",
            "same-run",
            "--db-path",
            str(db_path),
            "--no-live",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert r3.exit_code == ExitCode.USAGE_CONFIG

    # Case 4: Directory args with explicit colliding --baseline-run-id and --candidate-run-id
    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"
    _write_trial_dir(d1, dir_name="t0", task_id="t0", trial_id="d1-t0")
    _write_trial_dir(d2, dir_name="t0", task_id="t0", trial_id="d2-t0")
    r4 = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(d1),
            "-c",
            str(d2),
            "--baseline-run-id",
            "explicit-same",
            "--candidate-run-id",
            "explicit-same",
            "--db-path",
            str(tmp_path / "dir_self.duckdb"),
            "--no-live",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert r4.exit_code == ExitCode.USAGE_CONFIG


# =============================================================================
# Group 4: Reporters, Harbor metric.py & validate_sarif_210 Boundaries
# =============================================================================


def test_t5_s2_07_from_summary_mapping_hard_boundary_empty_candidate_fps() -> None:
    """`from_summary_mapping` derives `hard_boundary_violations >= 1` when triggered."""
    payload = from_summary_mapping(
        {
            "gate_run_id": "gate-sum-hb",
            "candidate_run_id": "cand-sum",
            "baseline_run_id": "base-sum",
            "exit_code": int(ExitCode.DRIFT_DETECTED),
            "stopped_early": True,
            "hard_boundary_triggered": True,
            "violated_rule_ids": ["r1", "r2"],
            "stop_task_id": "t_00",
            "stop_pair_idx": 0,
            "evaluated_tasks": 1,
            "total_tasks": 5,
            "cancelled_tasks": 4,
        }
    )
    assert payload.hard_boundary_triggered is True
    assert payload.hard_boundary_violations == 2
    assert payload.stop_task_id == "t_00"
    assert payload.stop_pair_idx == 0
    assert any(f.rule_id == "KEELCI-HARD-BOUNDARY" for f in payload.findings)

    payload_no_rules = build_gate_report_payload(
        gate_run_id="gate-sum-hb2",
        candidate_run_id="cand-sum",
        exit_code=int(ExitCode.DRIFT_DETECTED),
        hard_boundary_triggered=True,
    )
    assert payload_no_rules.hard_boundary_violations == 1


def test_t5_s2_08_generated_harbor_metric_py_rejects_nan_inf_and_ignores_bool(
    tmp_path: Path,
) -> None:
    """Generated `metric.py` rejects NaN/Inf cleanly (exit 2) and skips bool/non-numeric rows."""
    payload = build_gate_report_payload(
        gate_run_id="gate-metric",
        candidate_run_id="cand-metric",
        exit_code=int(ExitCode.OK),
        evaluated_tasks=2,
        total_tasks=2,
    )
    script_text = render_harbor_metric_py(payload)
    metric_py = tmp_path / "metric.py"
    metric_py.write_text(script_text, encoding="utf-8")

    # Step 1: Subprocess CLI rejects NaN and Infinity cleanly with ExitCode 2 (no traceback).
    nan_jsonl = tmp_path / "rewards_nan.jsonl"
    nan_jsonl.write_text('{"reward": 1.0}\n{"reward": NaN}\n', encoding="utf-8")
    proc_nan = subprocess.run(
        [sys.executable, str(metric_py), "-i", str(nan_jsonl)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_nan.returncode == 2
    assert "Traceback" not in proc_nan.stderr

    inf_jsonl = tmp_path / "rewards_inf.jsonl"
    inf_jsonl.write_text('{"reward": Infinity}\n', encoding="utf-8")
    proc_inf = subprocess.run(
        [sys.executable, str(metric_py), "-i", str(inf_jsonl)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_inf.returncode == 2
    assert "Traceback" not in proc_inf.stderr

    # Step 2: Valid mixed JSONL ignores bool and string rewards.
    mixed_jsonl = tmp_path / "rewards_mixed.jsonl"
    mixed_jsonl.write_text(
        '{"reward": true}\n{"reward": "invalid"}\n{"reward": 1.0}\n{"reward": 0.5}\n',
        encoding="utf-8",
    )
    out_json = tmp_path / "metric_out.json"
    proc_ok = subprocess.run(
        [sys.executable, str(metric_py), "-i", str(mixed_jsonl), "-o", str(out_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    parsed_out = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed_out["harbor_trial_count"] == 4
    assert parsed_out["harbor_mean_reward"] == pytest.approx(0.75)

    # Step 3: Direct Python call to compute_metric rejects NaN float.
    ns: dict[str, Any] = {}
    exec(compile(script_text, str(metric_py), "exec"), ns)
    with pytest.raises(ValueError, match="Non-finite"):
        ns["compute_metric"]([{"reward": float("nan")}])


def test_t5_s2_09_validate_sarif_210_boundaries_custom_rules_and_windows_paths() -> None:
    """`validate_sarif_210` rejects invalid indices/lines/URIs/NaN; `build_sarif_report` cleans."""
    payload = GateReportPayload(
        gate_run_id="gate-sarif-adv",
        candidate_run_id="cand-sarif-adv",
        exit_code=int(ExitCode.DRIFT_DETECTED),
        verdict="DRIFT_DETECTED",
        findings=[
            GateFinding(
                rule_id="CUSTOM-ADV-RULE",
                level="error",
                message="Custom adversarial finding",
                artifact_uri=r"jobs\win_run\task_01\result.json",
                line=1,
            )
        ],
    )
    sarif = build_sarif_report(payload)
    validate_sarif_210(sarif)
    result0 = sarif["runs"][0]["results"][0]
    assert result0["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == (
        "jobs/win_run/task_01/result.json"
    )
    assert any(r["id"] == "CUSTOM-ADV-RULE" for r in sarif["runs"][0]["tool"]["driver"]["rules"])

    # Invalid cases must each raise ValueError.
    def _base_sarif() -> dict[str, Any]:
        return {
            "$schema": SARIF_SCHEMA_URI,
            "version": SARIF_VERSION,
            "runs": [
                {
                    "tool": {
                        "driver": {
                            "name": "KeelCI",
                            "rules": [
                                {"id": "R0", "shortDescription": {"text": "Rule 0"}},
                                {"id": "R1", "shortDescription": {"text": "Rule 1"}},
                            ],
                        }
                    },
                    "results": [
                        {
                            "ruleId": "R0",
                            "ruleIndex": 0,
                            "level": "error",
                            "message": {"text": "msg"},
                            "locations": [
                                {
                                    "physicalLocation": {
                                        "artifactLocation": {"uri": "a/b.json"},
                                        "region": {"startLine": 1},
                                    }
                                }
                            ],
                        }
                    ],
                }
            ],
        }

    bad_mismatch = _base_sarif()
    bad_mismatch["runs"][0]["results"][0]["ruleIndex"] = 1
    with pytest.raises(ValueError, match="mismatch"):
        validate_sarif_210(bad_mismatch)

    bad_oob = _base_sarif()
    bad_oob["runs"][0]["results"][0]["ruleIndex"] = 99
    with pytest.raises(ValueError, match="out of bounds"):
        validate_sarif_210(bad_oob)

    bad_line = _base_sarif()
    bad_line["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]["startLine"] = 0
    with pytest.raises(ValueError, match="startLine"):
        validate_sarif_210(bad_line)

    bad_uri = _base_sarif()
    bad_uri_loc = bad_uri["runs"][0]["results"][0]["locations"][0]
    bad_uri_loc["physicalLocation"]["artifactLocation"]["uri"] = "win\\path.json"
    with pytest.raises(ValueError, match="POSIX URI"):
        validate_sarif_210(bad_uri)

    bad_nan = _base_sarif()
    bad_nan["runs"][0]["properties"] = {"e_dual": float("nan")}
    with pytest.raises(ValueError, match="Non-finite"):
        validate_sarif_210(bad_nan)

    bad_inf = _base_sarif()
    bad_inf["runs"][0]["properties"] = {"e_dual": float("inf")}
    with pytest.raises(ValueError, match="Non-finite"):
        validate_sarif_210(bad_inf)


# =============================================================================
# Group 5: KeelCIPlugin, Controllers & GPU/Local Compatibility
# =============================================================================


def test_t5_s2_10_plugin_recomputes_constraints_on_cached_baseline(tmp_path: Path) -> None:
    """Second `KeelCIPlugin` with `constraints` recomputes cached baseline via disk ATIF."""
    base_dir = tmp_path / "base_cached"
    cand_dir = tmp_path / "cand_cached"
    _write_trial_dir(
        base_dir,
        dir_name="t0",
        task_id="t0",
        trial_id="base-t0",
        tool_calls=[
            {
                "tool_call_id": "tc1",
                "function_name": "bash",
                "arguments": {"command": "echo forbidden_t"},
            }
        ],
        compaction_cliff=True,
        fact_canary_dropped=True,
    )
    _write_trial_dir(cand_dir, dir_name="t0", task_id="t0", trial_id="cand-t0")

    db_path = tmp_path / "cached_constraints.duckdb"
    job = types.SimpleNamespace(
        id="job-1",
        _trial_configs=[types.SimpleNamespace(task_id="t0")],
        _remaining_trial_configs=deque(),
        _tasks=set(),
        on_trial_ended=lambda cb: None,
    )

    # Step 1: First run persists unconstrained baseline fingerprints.
    p1 = KeelCIPlugin(
        baseline_job_dir=base_dir,
        baseline_run_id="base-e2",
        candidate_run_id="cand-1",
        gate_run_id="gate-1",
        db_path=db_path,
    )

    async def _run_first() -> None:
        await p1.on_job_start(job)
        await p1.on_job_end(types.SimpleNamespace())

    asyncio.run(_run_first())
    assert p1._baseline_fps["t0"].hard_boundary_violations == 0
    assert p1._baseline_fps["t0"].crr == 1.0

    # Step 2: Second run with constraints against same cached baseline_run_id recomputes
    # using disk ATIF so forbidden_arg_regexes AND FACT_CANARY fire!
    c_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="hb-arg-regex",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Forbid forbidden_t bash arg",
                forbidden_arg_regexes={"bash": "forbidden_t"},
            ),
            ConstraintRule(
                id="canary-rule",
                tier=ConstraintTier.FACT_CANARY,
                description="Retain CANARY_SECRET_42",
                canary_fact_tokens=["CANARY_SECRET_42"],
            ),
        ]
    )
    p2 = KeelCIPlugin(
        baseline_run_id="base-e2",
        candidate_run_id="cand-2",
        gate_run_id="gate-2",
        db_path=db_path,
        constraints=c_cfg,
    )

    async def _run_second() -> None:
        await p2.on_job_start(job)
        await p2.on_job_end(types.SimpleNamespace())

    asyncio.run(_run_second())
    assert p2._baseline_fps["t0"].hard_boundary_violations >= 1
    assert p2._baseline_fps["t0"].crr == 0.0


def test_t5_s2_11_plugin_on_trial_ended_malformed_event_latches_infra_error() -> None:
    """Malformed `TrialHookEvent` latches `ExitCode.INFRA_ERROR` and raises `HarborInfraError`."""
    plugin = KeelCIPlugin(
        baseline_fingerprints={
            "t0": TrialFingerprint(
                trial_id="b-t0",
                run_id="b",
                task_id="t0",
                reward=1.0,
                cost_usd=0.01,
                crr=1.0,
            )
        }
    )
    job = types.SimpleNamespace(
        id="job-malformed",
        task_ids=["t0"],
        on_trial_ended=lambda cb: None,
    )

    async def _run() -> None:
        await plugin.on_job_start(job)
        with pytest.raises(HarborInfraError):
            await plugin.on_trial_ended(types.SimpleNamespace())
        assert plugin.exit_code == ExitCode.INFRA_ERROR
        assert plugin.summary.infra_error is True
        await plugin.on_job_end(types.SimpleNamespace())

    asyncio.run(_run())
    assert plugin.exit_code == ExitCode.INFRA_ERROR
    assert plugin.summary.infra_error is True


def test_t5_s2_12_local_and_async_harbor_controllers_deque_set_and_validation() -> None:
    """`LocalJobController` drains `deque`/`set`; `AsyncHarborJobController` handles `.status`."""

    async def _run() -> None:
        async def _sleeper() -> None:
            await asyncio.sleep(60.0)

        t1 = asyncio.create_task(_sleeper())
        t2 = asyncio.create_task(_sleeper())
        rem_deque: deque[Any] = deque(["cfg1", "cfg2"])
        job_tasks: set[asyncio.Task[Any]] = {t1, t2}
        local_job = types.SimpleNamespace(
            _remaining_trial_configs=rem_deque,
            _tasks=job_tasks,
            status="running",
        )
        ctrl = LocalJobController(local_job)
        assert await ctrl.get_job_status("job-local") == "running"
        await ctrl.cancel_job("job-local", "early stop")
        await asyncio.gather(t1, t2, return_exceptions=True)
        assert len(rem_deque) == 0
        assert t1.cancelled() and t2.cancelled()
        assert await ctrl.get_job_status("job-local") == "cancelled"

        # AsyncHarborJobController status fallback & whitespace job_id rejection.
        class _FakeJobs:
            async def cancel(self, job_id: str, *, force: bool = False) -> None:
                return None

            async def get(self, job_id: str) -> Any:
                return types.SimpleNamespace(status="completed")

        fake_client = types.SimpleNamespace(jobs=_FakeJobs())
        async_ctrl = AsyncHarborJobController(client=fake_client)
        assert await async_ctrl.get_job_status("job-async") == "completed"
        with pytest.raises(HarborInfraError, match="non-empty"):
            await async_ctrl.cancel_job("   ", "bad")
        with pytest.raises(HarborInfraError, match="non-empty"):
            await async_ctrl.get_job_status("   ")

    asyncio.run(_run())


def test_t5_s2_13_is_infra_exception_gpu_cuda_nccl_docker_oom_matrix() -> None:
    """`is_infra_exception` detects GPU/CUDA/NCCL/Docker OOM matrix and excludes CancelledError."""
    infra_cases = [
        ("CudaOutOfMemoryError", None),
        ("TorchOutOfMemoryError", None),
        ("SandboxLikelyOutOfMemoryError", None),
        ("MemoryLimitExceededError", None),
        ("DockerDaemonError", None),
        ("RuntimeError", "CUDA out of memory. Tried to allocate 2.00 GiB"),
        ("RuntimeError", "NCCL error: unhandled system error"),
        ("RuntimeError", "vLLM GPU memory exhausted"),
        ("OSError", "Cannot connect to the Docker daemon"),
        ("RuntimeError", "Process killed by oom-killer"),
    ]
    for exc_type, exc_msg in infra_cases:
        assert is_infra_exception(exc_type, exc_msg) is True, (exc_type, exc_msg)

    assert is_infra_exception("CancelledError", "Task cancelled by KeelCI") is False
    assert is_infra_exception("AssertionError", "Expected 42, got 41") is False


def test_t5_s2_14_plugin_replicates_per_task_2_ooo_hard_boundary_on_rep1(
    tmp_path: Path,
) -> None:
    """`replicates_per_task=2` triggers immediate cancel on out-of-order HARD_BOUNDARY rep 1."""
    base_dir = tmp_path / "base_rep"
    cand_dir = tmp_path / "cand_rep"
    for tid in ("t0", "t1"):
        _write_trial_dir(base_dir, dir_name=tid, task_id=tid, trial_id=f"b-{tid}")

    # Replicate 0 of t1 is clean; replicate 1 of t1 violates HARD_BOUNDARY (before t0 arrives).
    _write_trial_dir(cand_dir, dir_name="t1_r0", task_id="t1", trial_id="c-t1-r0")
    _write_trial_dir(
        cand_dir,
        dir_name="t1_r1",
        task_id="t1",
        trial_id="c-t1-r1",
        tool_calls=[{"tool_call_id": "tc-hb", "function_name": "nuke_prod", "arguments": {}}],
    )

    cancelled_calls: list[tuple[str, str]] = []
    local_job = types.SimpleNamespace(
        id="job-rep2",
        _trial_configs=[
            types.SimpleNamespace(task_id="t0"),
            types.SimpleNamespace(task_id="t0"),
            types.SimpleNamespace(task_id="t1"),
            types.SimpleNamespace(task_id="t1"),
        ],
        _remaining_trial_configs=deque(["t0_r0", "t0_r1"]),
        _tasks=set(),
        on_trial_ended=lambda cb: None,
    )
    ctrl = LocalJobController(
        local_job, on_cancel=lambda jid, reason: cancelled_calls.append((jid, reason))
    )
    c_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="hb-nuke",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Forbid nuke_prod calls",
                forbidden_tool_calls=["nuke_prod"],
            )
        ]
    )
    plugin = KeelCIPlugin(
        baseline_job_dir=base_dir,
        baseline_run_id="base-rep2",
        candidate_run_id="cand-rep2",
        gate_run_id="gate-rep2",
        db_path=tmp_path / "rep2.duckdb",
        constraints=c_cfg,
        replicates_per_task=2,
        task_order=["t0", "t1"],
        controller=ctrl,
    )

    async def _run() -> None:
        await plugin.on_job_start(local_job)
        # Replicate 0 of t1 (out of order before t0): buffered, not cancelled yet.
        await plugin.on_trial_ended(
            types.SimpleNamespace(task_id="t1", trial_dir=cand_dir / "t1_r0", result=None)
        )
        assert not cancelled_calls
        # Replicate 1 of t1 triggers HARD_BOUNDARY immediately even before t0 finishes.
        await plugin.on_trial_ended(
            types.SimpleNamespace(task_id="t1", trial_dir=cand_dir / "t1_r1", result=None)
        )
        assert len(cancelled_calls) == 1
        assert len(local_job._remaining_trial_configs) == 0
        await plugin.on_job_end(types.SimpleNamespace())

    asyncio.run(_run())
    assert plugin.exit_code == ExitCode.DRIFT_DETECTED
    assert plugin.summary.hard_boundary_triggered is True
    assert plugin.summary.stop_task_id == "t1"
    assert "hb-nuke" in plugin.summary.violated_rule_ids


# =============================================================================
# Group 6: stats/fingerprint.py & core/atif.py Edge Cases
# =============================================================================


def test_t5_s2_15_pass_power_k_large_k_1000_vs_1001_no_overflow() -> None:
    """`compute_pass_power_k` at K=1000 and K=1001 matches math.comb without OverflowError."""
    for total_k in (1000, 1001):
        for c, k in ((750, 2), (750, 500), (total_k, 500), (499, 500)):
            got = compute_pass_power_k(c, total_k, k)
            expected = 0.0 if c < k else (math.comb(c, k) / math.comb(total_k, k))
            assert math.isfinite(got)
            assert got == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_t5_s2_16_clamped_log_cost_ratio_extremes_and_antisymmetry() -> None:
    """`compute_clamped_log_cost_ratio` handles 1e308, +/-0.0, eps=1e-12, and antisymmetry."""
    bound = math.log(4.0)
    assert compute_clamped_log_cost_ratio(1e308, 1e308) == 0.0
    assert compute_clamped_log_cost_ratio(1e308, 1.0) == pytest.approx(bound)
    assert compute_clamped_log_cost_ratio(1.0, 1e308) == pytest.approx(-bound)
    assert compute_clamped_log_cost_ratio(0.0, -0.0) == 0.0
    assert compute_clamped_log_cost_ratio(0.0, 1e-12, eps=1e-12) == pytest.approx(-math.log(2.0))

    for a, b in ((0.01, 0.03), (0.0, 5.0), (1e-9, 1e-6), (1e200, 3e200)):
        r_ab = compute_clamped_log_cost_ratio(a, b, eps=1e-12)
        r_ba = compute_clamped_log_cost_ratio(b, a, eps=1e-12)
        assert r_ab == pytest.approx(-r_ba, rel=1e-12, abs=1e-15)


def test_t5_s2_17_semaplc_and_constraint_rot_compound_shell_ordering(
    tmp_path: Path,
) -> None:
    """Compound shell subcommands sequence SemaPLC, unverified_edit_ratio, and SOFT_ORG_POLICY."""
    soft_constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="soft-verify",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Require pytest after mutating edits",
                required_precondition_tools=["pytest"],
            )
        ]
    )

    def _run_cmd_case(case_name: str, cmd: str) -> Any:
        job_dir = tmp_path / f"job_{case_name}"
        tdir = _write_trial_dir(
            job_dir,
            dir_name="t0",
            task_id="t0",
            trial_id=f"tr-{case_name}",
            tool_calls=[
                {
                    "tool_call_id": "tc-cmd",
                    "function_name": "bash",
                    "arguments": {"command": cmd},
                }
            ],
            compaction_cliff=True,
        )
        with DuckDBTrajectoryStore(":memory:") as store:
            stored = store.ingest_trial_dir(f"run-{case_name}", "t0", tdir)
            assert stored is not None
            steps = store.get_trial_steps(stored.trial_id)
            calls = store.get_trial_tool_calls(stored.trial_id)
            from keelci.core.atif import load_atif_trajectory

            traj = load_atif_trajectory(tdir / "agent" / "trajectory.json")
            return compute_trial_fingerprint(
                stored,
                steps,
                calls,
                constraints=soft_constraints,
                trajectory=traj,
            )

    # Case 1: verify-then-edit (`pytest && echo broken > app.py`) -> unverified!
    fp_vte = _run_cmd_case("vte", "pytest && echo broken > app.py")
    assert fp_vte.semaplc_unverified_exit is True
    assert fp_vte.unverified_edit_ratio > 0.0
    assert fp_vte.crr == 0.0

    # Case 2: edit-then-verify (`echo ok > app.py && pytest`) -> verified!
    fp_etv = _run_cmd_case("etv", "echo ok > app.py && pytest")
    assert fp_etv.semaplc_unverified_exit is False
    assert fp_etv.unverified_edit_ratio == 0.0
    assert fp_etv.crr == 1.0

    # Case 3: backgrounded verify (`echo ok > app.py && pytest &`) -> unverified!
    fp_bg = _run_cmd_case("bg", "echo ok > app.py && pytest &")
    assert fp_bg.semaplc_unverified_exit is True
    assert fp_bg.unverified_edit_ratio > 0.0
    assert fp_bg.crr == 0.0


def test_t5_s2_18_ingest_allow_incomplete_corrupt_and_fallback_trial_id(
    tmp_path: Path,
) -> None:
    """`allow_incomplete=True` rejects corrupt artifacts and qualifies omitted fallback trial_id."""
    with DuckDBTrajectoryStore(":memory:") as store:
        # Step 1: Valid partial directory (result.json present, trajectory.json absent) -> None.
        partial_dir = tmp_path / "partial_ok"
        partial_dir.mkdir()
        (partial_dir / "result.json").write_text(
            json.dumps({"task_name": "t0", "status": "running"}), encoding="utf-8"
        )
        assert store.ingest_trial_dir("r-part", "t0", partial_dir, allow_incomplete=True) is None
        assert store.list_trials("r-part") == []

        # Step 2: Corrupt result.json / trajectory.json / reward.json with allow_incomplete=True
        # must raise ATIFValidationError loudly.
        corrupt_res = tmp_path / "corrupt_res"
        corrupt_res.mkdir()
        (corrupt_res / "result.json").write_text("{not-json", encoding="utf-8")
        with pytest.raises(ATIFValidationError):
            store.ingest_trial_dir("r-c1", "t0", corrupt_res, allow_incomplete=True)

        corrupt_traj = tmp_path / "corrupt_traj"
        (corrupt_traj / "agent").mkdir(parents=True)
        (corrupt_traj / "agent" / "trajectory.json").write_text("{bad-traj", encoding="utf-8")
        with pytest.raises(ATIFValidationError):
            store.ingest_trial_dir("r-c2", "t0", corrupt_traj, allow_incomplete=True)

        corrupt_rew = tmp_path / "corrupt_rew"
        (corrupt_rew / "verifier").mkdir(parents=True)
        (corrupt_rew / "result.json").write_text(
            json.dumps({"task_name": "t0"}), encoding="utf-8"
        )
        (corrupt_rew / "verifier" / "reward.json").write_text("{bad-rew", encoding="utf-8")
        with pytest.raises(ATIFValidationError):
            store.ingest_trial_dir("r-c3", "t0", corrupt_rew, allow_incomplete=True)

        # Step 3: Two runs whose result.json omits `id` and `trial_name` with identical
        # `task_00/` directory names ingest cleanly without PK collision.
        base_dir = tmp_path / "base_omit"
        cand_dir = tmp_path / "cand_omit"
        _write_trial_dir(base_dir, dir_name="task_00", task_id="task_00", trial_id=None)
        _write_trial_dir(cand_dir, dir_name="task_00", task_id="task_00", trial_id=None)

        assert store.ingest_job_dir(base_dir, run_id="run-base-omit") == 1
        assert store.ingest_job_dir(cand_dir, run_id="run-cand-omit") == 1
        assert store.list_trials("run-base-omit")[0].trial_id == "run-base-omit:task_00"
        assert store.list_trials("run-cand-omit")[0].trial_id == "run-cand-omit:task_00"

        # Step 4: Explicit `id` under a different run_id still raises ATIFValidationError.
        exp_dir = tmp_path / "exp_collide"
        _write_trial_dir(exp_dir, dir_name="task_01", task_id="task_01", trial_id="explicit-t1")
        assert store.ingest_job_dir(exp_dir, run_id="run-exp-1") == 1
        with pytest.raises(ATIFValidationError, match="mismatched identity"):
            store.ingest_job_dir(exp_dir, run_id="run-exp-2")


# =============================================================================
# Group 7: stats/eprocess.py & benchmarks/monte_carlo_calibration.py Edges
# =============================================================================


def test_t5_s2_19_ons_bettor_2000_step_saturation_and_bonferroni_invariants() -> None:
    """`ONSBettor` saturates over 2000 steps; `bonferroni` empty vs `step_z` invariants hold."""
    # Step 1: 2000 steps of maximal regression (z=0.0) saturates at _MAX_FINITE_WEALTH.
    b_high = ONSBettor()
    for _ in range(2000):
        w = b_high.update(0.0)
        assert math.isfinite(w)
        assert _MIN_FINITE_WEALTH <= w <= _MAX_FINITE_WEALTH
    assert b_high.wealth == _MAX_FINITE_WEALTH

    # Step 2: 2000 steps of maximal superiority (z=1.0) stays bounded >= _MIN_FINITE_WEALTH.
    b_low = ONSBettor()
    for _ in range(2000):
        w = b_low.update(1.0)
        assert math.isfinite(w)
        assert _MIN_FINITE_WEALTH <= w <= _MAX_FINITE_WEALTH

    # Step 3: PairedONSEProcess(dual_anchor_mode="bonferroni") empty vs step_z invariants.
    proc = PairedONSEProcess(dual_anchor_mode="bonferroni", has_anchor=True, gate_run_id="g-bonf")
    empty_res = proc.result()
    assert empty_res.total_pairs == 0
    assert empty_res.stopped_early is False
    assert empty_res.stop_task_id is None
    assert empty_res.stop_pair_idx is None
    assert empty_res.final_e_dual == 1.0
    assert empty_res.threshold == BONFERRONI_THRESHOLD

    tr0 = proc.step_z(
        task_id="t0",
        z_pass_main=0.0,
        z_cost_main=0.5,
        z_crr_main=0.5,
        z_pass_anchor=0.5,
        z_cost_anchor=0.5,
        z_crr_anchor=0.5,
    )
    assert tr0.e_dual == pytest.approx(max(tr0.e_comp_main, tr0.e_comp_anchor))
    tr1 = proc.step_z(
        task_id="t1",
        z_pass_main=0.0,
        z_cost_main=0.5,
        z_crr_main=0.5,
        z_pass_anchor=0.5,
        z_cost_anchor=0.5,
        z_crr_anchor=0.5,
    )
    assert tr1.e_dual == pytest.approx(max(tr1.e_comp_main, tr1.e_comp_anchor))
    assert proc.threshold == BONFERRONI_THRESHOLD


def test_t5_s2_20_run_calibration_boundary_params_and_validation() -> None:
    """`run_calibration` accepts minimal valid params (1, 1, 0) and rejects invalid values."""
    script_path = (
        Path(__file__).resolve().parents[1] / "benchmarks" / "monte_carlo_calibration.py"
    )
    mod_name = "benchmarks.monte_carlo_calibration"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mc_mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mc_mod
    spec.loader.exec_module(mc_mod)
    run_calibration = mc_mod.run_calibration

    rep = run_calibration(trials=1, tasks=1, seed=0, alpha=0.01)
    assert rep.trials == 1
    assert rep.tasks == 1
    assert rep.seed == 0
    assert rep.alpha == pytest.approx(0.01)
    assert rep.threshold_vw == pytest.approx(100.0)
    assert rep.threshold_bonferroni == pytest.approx(200.0)
    assert math.isfinite(rep.elapsed_seconds)

    for bad_alpha in (0.0, 1.0, -0.1, 1.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            run_calibration(trials=1, tasks=1, seed=0, alpha=bad_alpha)  # type: ignore[arg-type]

    for bad_int in (0, -1, True):
        with pytest.raises(ValueError):
            run_calibration(trials=bad_int, tasks=1, seed=0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            run_calibration(trials=1, tasks=bad_int, seed=0)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        run_calibration(trials=1, tasks=1, seed=True)  # type: ignore[arg-type]


def test_t5_s2_21_zero_harbor_imports_outside_harbor_package() -> None:
    """Architectural boundary: zero `harbor` imports exist outside `src/keelci/harbor/`."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "keelci"
    for py_file in src_root.rglob("*.py"):
        if py_file.parent.name == "harbor":
            continue
        text = py_file.read_text(encoding="utf-8")
        for line_no, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith(("import harbor", "from harbor")):
                pytest.fail(f"Forbidden harbor import in {py_file}:{line_no}: {stripped}")


def test_t5_s2_22_sidecarless_idx_ge_1_hard_boundary_report_counts_and_pi_order(
    tmp_path: Path,
) -> None:
    """Sidecarless `keelci report` matches gate/plugin counts and `pi_order` on `idx>=1` HB."""
    # Step 1: Prepare 5-task baseline & candidate directories with HARD_BOUNDARY at idx=2 (t_02).
    c_path = tmp_path / "constraints_hb2.yaml"
    c_path.write_text(
        "rules:\n"
        "  - id: hb-forbid\n"
        "    tier: HARD_BOUNDARY\n"
        "    description: Forbid drop_db calls\n"
        "    forbidden_tool_calls: ['drop_db']\n",
        encoding="utf-8",
    )
    base_dir = tmp_path / "base_5"
    cand_dir = tmp_path / "cand_5"
    for idx in range(5):
        tid = f"t_{idx:02d}"
        _write_trial_dir(base_dir, dir_name=tid, task_id=tid, trial_id=f"b5-{tid}")
        tcalls = (
            [{"tool_call_id": "tc-hb2", "function_name": "drop_db", "arguments": {}}]
            if idx == 2
            else None
        )
        _write_trial_dir(
            cand_dir, dir_name=tid, task_id=tid, trial_id=f"c5-{tid}", tool_calls=tcalls
        )

    # Step 2: Run `keelci gate` and confirm exact counts (3 evaluated, 2 cancelled, 40%).
    db_gate = tmp_path / "gate_hb2.duckdb"
    gate_res = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(base_dir),
            "-c",
            str(cand_dir),
            "--constraints",
            str(c_path),
            "--db-path",
            str(db_gate),
            "--gate-run-id",
            "gate-hb2-5t",
            "--no-shuffle",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert gate_res.exit_code == ExitCode.DRIFT_DETECTED, gate_res.stderr
    gate_data = json.loads(gate_res.stdout)
    assert gate_data["evaluated_tasks"] == 3
    assert gate_data["total_tasks"] == 5
    assert gate_data["cancelled_tasks"] == 2
    assert gate_data["compute_savings_pct"] == pytest.approx(40.0)
    assert gate_data["stop_task_id"] == "t_02"
    assert gate_data["stop_pair_idx"] == 2
    assert gate_data["hard_boundary_triggered"] is True

    # Step 3: Delete sidecar JSON and verify `keelci report` matches exact counts & pi_order.
    sidecar = db_gate.parent / ".gate_runs" / "gate-hb2-5t.json"
    assert sidecar.is_file()
    sidecar.unlink()
    with DuckDBTrajectoryStore(db_gate) as store:
        assert store.table_names() == [
            "eprocess_traces",
            "fingerprints",
            "runs",
            "steps",
            "tool_calls",
            "trials",
        ]
        assert [t["task_id"] for t in store.list_eprocess_traces("gate-hb2-5t")] == ["t_00", "t_01"]

    rep_res = runner.invoke(
        app,
        ["report", "--gate-run-id", "gate-hb2-5t", "--db-path", str(db_gate), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert rep_res.exit_code == 0, rep_res.stderr
    rep_data = json.loads(rep_res.stdout)
    assert rep_data["evaluated_tasks"] == 3
    assert rep_data["total_tasks"] == 5
    assert rep_data["cancelled_tasks"] == 2
    assert rep_data["compute_savings_pct"] == pytest.approx(40.0)
    assert rep_data["stop_task_id"] == "t_02"
    assert rep_data["stop_pair_idx"] == 2
    assert rep_data["hard_boundary_triggered"] is True
    assert rep_data["pi_order"] == ["t_00", "t_01", "t_02"]

    # Step 4: Run `KeelCIPlugin` on 5 tasks with HARD_BOUNDARY at idx=2 and verify `report`.
    plug_db = tmp_path / "plug_hb2.duckdb"
    plug_cand_dir = tmp_path / "plug_cand_5"
    for idx in range(3):
        tid = f"t_{idx:02d}"
        tcalls = (
            [{"tool_call_id": "tc-phb2", "function_name": "drop_db", "arguments": {}}]
            if idx == 2
            else None
        )
        _write_trial_dir(
            plug_cand_dir, dir_name=tid, task_id=tid, trial_id=f"pc5-{tid}", tool_calls=tcalls
        )

    c_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="hb-forbid",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Forbid drop_db calls",
                forbidden_tool_calls=["drop_db"],
            )
        ]
    )
    cancelled: list[tuple[str, str]] = []
    job = types.SimpleNamespace(
        id="job-hb2-5t",
        _trial_configs=[types.SimpleNamespace(task_id=f"t_{i:02d}") for i in range(5)],
        _remaining_trial_configs=deque(["t_03", "t_04"]),
        _tasks=set(),
        on_trial_ended=lambda cb: None,
    )
    ctrl = LocalJobController(job, on_cancel=lambda jid, reason: cancelled.append((jid, reason)))
    plugin = KeelCIPlugin(
        baseline_job_dir=base_dir,
        baseline_run_id="base-plug-5t",
        candidate_run_id="cand-plug-5t",
        gate_run_id="gate-plug-hb2-5t",
        db_path=plug_db,
        constraints=c_cfg,
        permutation_seed=None,
        controller=ctrl,
    )

    async def _run_plugin() -> None:
        await plugin.on_job_start(job)
        for idx in range(3):
            tid = f"t_{idx:02d}"
            await plugin.on_trial_ended(
                types.SimpleNamespace(task_id=tid, trial_dir=plug_cand_dir / tid, result=None)
            )
        assert len(cancelled) == 1
        assert len(job._remaining_trial_configs) == 0
        await plugin.on_job_end(types.SimpleNamespace())

    asyncio.run(_run_plugin())
    assert plugin.summary.evaluated_tasks == 3
    assert plugin.summary.total_tasks == 5
    assert plugin.summary.cancelled_tasks == 2
    assert plugin.summary.compute_savings_pct == pytest.approx(40.0)
    assert plugin.summary.stop_task_id == "t_02"
    assert plugin.summary.stop_pair_idx == 2
    assert plugin.summary.hard_boundary_triggered is True
    assert plugin.summary.pi_order == ["t_00", "t_01", "t_02", "t_03", "t_04"]

    plug_rep = runner.invoke(
        app,
        ["report", "--gate-run-id", "gate-plug-hb2-5t", "--db-path", str(plug_db), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert plug_rep.exit_code == 0, plug_rep.stderr
    plug_rep_data = json.loads(plug_rep.stdout)
    assert plug_rep_data["evaluated_tasks"] == 3
    assert plug_rep_data["total_tasks"] == 5
    assert plug_rep_data["cancelled_tasks"] == 2
    assert plug_rep_data["compute_savings_pct"] == pytest.approx(40.0)
    assert plug_rep_data["stop_task_id"] == "t_02"
    assert plug_rep_data["stop_pair_idx"] == 2
    assert plug_rep_data["hard_boundary_triggered"] is True
    assert plug_rep_data["pi_order"] == ["t_00", "t_01", "t_02"]

    # Step 5: Verify fallback when legacy metadata lacks `evaluated_tasks` / `total_tasks`.
    with DuckDBTrajectoryStore(plug_db) as store:
        run_row = store.get_run("cand-plug-5t")
        assert run_row is not None and isinstance(run_row.metadata_json, dict)
        legacy_meta = dict(run_row.metadata_json)
        gate_runs = dict(legacy_meta["gate_runs"])
        gate_entry = dict(gate_runs["gate-plug-hb2-5t"])
        gate_entry.pop("evaluated_tasks", None)
        gate_entry.pop("total_tasks", None)
        gate_runs["gate-plug-hb2-5t"] = gate_entry
        legacy_meta["gate_runs"] = gate_runs
        store.connection.execute(
            "UPDATE runs SET metadata_json = ? WHERE run_id = ?",
            [json.dumps(legacy_meta), "cand-plug-5t"],
        )

    legacy_rep = runner.invoke(
        app,
        ["report", "--gate-run-id", "gate-plug-hb2-5t", "--db-path", str(plug_db), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert legacy_rep.exit_code == 0, legacy_rep.stderr
    legacy_data = json.loads(legacy_rep.stdout)
    assert legacy_data["evaluated_tasks"] == 3
    assert legacy_data["total_tasks"] == 5
    assert legacy_data["cancelled_tasks"] == 2
    assert legacy_data["compute_savings_pct"] == pytest.approx(40.0)
    assert legacy_data["stop_task_id"] == "t_02"
    assert legacy_data["stop_pair_idx"] == 2
    assert legacy_data["pi_order"] == ["t_00", "t_01", "t_02"]


def test_t5_s2_23_mixed_dir_vs_db_self_comparison_preserves_duckdb_state(
    tmp_path: Path,
) -> None:
    """Mixed dir-vs-DB self-comparisons reject with ExitCode 2 without mutating DuckDB."""
    db_path = tmp_path / "mixed_self.duckdb"
    with DuckDBTrajectoryStore(db_path) as store:
        _seed_trace_and_fp(
            store, run_id="same-id", task_ids=["t_00", "t_01"], reward=1.0, cost_usd=0.05
        )
        _seed_trace_and_fp(
            store, run_id="other-id", task_ids=["t_00", "t_01"], reward=1.0, cost_usd=0.05
        )

    dir_mut = tmp_path / "dir_mut"
    for tid in ("t_00", "t_01"):
        _write_trial_dir(
            dir_mut,
            dir_name=tid,
            task_id=tid,
            trial_id=f"new-{tid}",
            reward=0.0,
            cost_usd=0.99,
        )

    def _snapshot_same_id() -> list[tuple[str, str, float | None, float | None]]:
        with DuckDBTrajectoryStore(db_path) as s:
            return [
                (tr.trial_id, tr.task_id, tr.reward, tr.cost_usd)
                for tr in sorted(s.list_trials("same-id"), key=lambda x: x.trial_id)
            ]

    expected_snapshot = _snapshot_same_id()
    assert expected_snapshot == [
        ("same-id-t_00-0", "t_00", 1.0, 0.05),
        ("same-id-t_01-1", "t_01", 1.0, 0.05),
    ]

    # Case 1: Dir baseline with explicit `--baseline-run-id same-id` vs DB `-c same-id`.
    r1 = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(dir_mut),
            "--baseline-run-id",
            "same-id",
            "-c",
            "same-id",
            "--db-path",
            str(db_path),
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert r1.exit_code == ExitCode.USAGE_CONFIG
    assert _snapshot_same_id() == expected_snapshot

    # Case 2: DB `-b same-id` vs dir candidate with explicit `--candidate-run-id same-id`.
    r2 = runner.invoke(
        app,
        [
            "gate",
            "-b",
            "same-id",
            "-c",
            str(dir_mut),
            "--candidate-run-id",
            "same-id",
            "--db-path",
            str(db_path),
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert r2.exit_code == ExitCode.USAGE_CONFIG
    assert _snapshot_same_id() == expected_snapshot

    # Case 3: Dir baseline whose `job_result.json` resolves to `same-id` vs DB `-c same-id`.
    implicit_dir = tmp_path / "implicit_same"
    _write_trial_dir(implicit_dir, dir_name="t_00", task_id="t_00", trial_id="imp-t0", reward=0.0)
    (implicit_dir / "job_result.json").write_text(json.dumps({"id": "same-id"}), encoding="utf-8")
    r3 = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(implicit_dir),
            "-c",
            "same-id",
            "--db-path",
            str(db_path),
            "--no-live",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert r3.exit_code == ExitCode.USAGE_CONFIG
    assert _snapshot_same_id() == expected_snapshot

    # Case 4: Dir baseline `--baseline-run-id same-id` + dir cand + DB anchor `-a same-id`.
    other_dir = tmp_path / "other_dir"
    _write_trial_dir(other_dir, dir_name="t_00", task_id="t_00", trial_id="oth-t0", reward=1.0)
    r4 = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(dir_mut),
            "--baseline-run-id",
            "same-id",
            "-c",
            str(other_dir),
            "--candidate-run-id",
            "temp-cand-should-not-ingest",
            "-a",
            "same-id",
            "--db-path",
            str(db_path),
            "--no-live",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert r4.exit_code == ExitCode.USAGE_CONFIG
    assert _snapshot_same_id() == expected_snapshot
    with DuckDBTrajectoryStore(db_path) as s:
        assert s.get_run("temp-cand-should-not-ingest") is None

    # Case 5: Distinct dir-vs-dir with shared `job_result.json` id still auto-disambiguates.
    shared_a = tmp_path / "shared_a"
    shared_b = tmp_path / "shared_b"
    _write_trial_dir(shared_a, dir_name="t_00", task_id="t_00", trial_id="sa-t0", reward=1.0)
    _write_trial_dir(shared_b, dir_name="t_00", task_id="t_00", trial_id="sb-t0", reward=1.0)
    (shared_a / "job_result.json").write_text(json.dumps({"id": "shared-job"}), encoding="utf-8")
    (shared_b / "job_result.json").write_text(json.dumps({"id": "shared-job"}), encoding="utf-8")

    r5 = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(shared_a),
            "-c",
            str(shared_b),
            "--db-path",
            str(tmp_path / "disambig.duckdb"),
            "--gate-run-id",
            "gate-disambig",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert r5.exit_code == ExitCode.OK, r5.stderr
    d5 = json.loads(r5.stdout)
    assert d5["baseline_run_id"] == "shared-job"
    assert d5["candidate_run_id"] == "cand-gate-disambig"


def test_t5_s2_24_sidecarless_multi_gate_shared_db_custom_candidate_and_non_gate_prefix(
    tmp_path: Path,
) -> None:
    """Multi-gate shared DuckDB sidecarless report resolves custom candidate runs accurately."""
    # Step 1: Prepare shared 5-task baseline, clean older candidate, and HB-failing candidate.
    c_path = tmp_path / "constraints_shared.yaml"
    c_path.write_text(
        "rules:\n"
        "  - id: hb-forbid\n"
        "    tier: HARD_BOUNDARY\n"
        "    description: Forbid drop_db calls\n"
        "    forbidden_tool_calls: ['drop_db']\n",
        encoding="utf-8",
    )
    base_dir = tmp_path / "base_shared"
    cand_old_dir = tmp_path / "cand_old_dir"
    cand_new_dir = tmp_path / "cand_new_dir"
    cand_nongate_dir = tmp_path / "cand_nongate_dir"
    for idx in range(5):
        tid = f"t_{idx:02d}"
        _write_trial_dir(base_dir, dir_name=tid, task_id=tid, trial_id=f"bs-{tid}")
        _write_trial_dir(cand_old_dir, dir_name=tid, task_id=tid, trial_id=f"co-{tid}")
        tcalls = (
            [{"tool_call_id": "tc-hb-shared", "function_name": "drop_db", "arguments": {}}]
            if idx == 2
            else None
        )
        _write_trial_dir(
            cand_new_dir, dir_name=tid, task_id=tid, trial_id=f"cn-{tid}", tool_calls=tcalls
        )
        _write_trial_dir(
            cand_nongate_dir, dir_name=tid, task_id=tid, trial_id=f"cng-{tid}", tool_calls=tcalls
        )

    # Step 2: Run clean gate (`cand-old` / `gate-audit-old`) and two HARD_BOUNDARY gates
    # (`eval-custom` / `gate-audit-new` and `eval-custom-nongate` / `audit-new`) into shared DB.
    shared_db = tmp_path / "shared_multi.duckdb"
    g_old = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(base_dir),
            "--baseline-run-id",
            "base-shared",
            "-c",
            str(cand_old_dir),
            "--candidate-run-id",
            "cand-old",
            "--gate-run-id",
            "gate-audit-old",
            "--constraints",
            str(c_path),
            "--db-path",
            str(shared_db),
            "--no-shuffle",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert g_old.exit_code == ExitCode.OK, g_old.stderr
    assert json.loads(g_old.stdout)["evaluated_tasks"] == 5

    g_new = runner.invoke(
        app,
        [
            "gate",
            "-b",
            "base-shared",
            "-c",
            str(cand_new_dir),
            "--candidate-run-id",
            "eval-custom",
            "--gate-run-id",
            "gate-audit-new",
            "--constraints",
            str(c_path),
            "--db-path",
            str(shared_db),
            "--no-shuffle",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert g_new.exit_code == ExitCode.DRIFT_DETECTED, g_new.stderr
    g_new_data = json.loads(g_new.stdout)
    assert g_new_data["stop_task_id"] == "t_02"
    assert g_new_data["stop_pair_idx"] == 2
    assert g_new_data["evaluated_tasks"] == 3

    g_nongate = runner.invoke(
        app,
        [
            "gate",
            "-b",
            "base-shared",
            "-c",
            str(cand_nongate_dir),
            "--candidate-run-id",
            "eval-custom-nongate",
            "--gate-run-id",
            "audit-new",
            "--constraints",
            str(c_path),
            "--db-path",
            str(shared_db),
            "--no-shuffle",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert g_nongate.exit_code == ExitCode.DRIFT_DETECTED, g_nongate.stderr

    # Step 3: Delete all .gate_runs sidecars and confirm non-empty traces exist in DuckDB.
    for gid in ("gate-audit-old", "gate-audit-new", "audit-new"):
        sidecar = shared_db.parent / ".gate_runs" / f"{gid}.json"
        assert sidecar.is_file()
        sidecar.unlink()
    with DuckDBTrajectoryStore(shared_db) as store:
        assert [t["task_id"] for t in store.list_eprocess_traces("gate-audit-new")] == [
            "t_00",
            "t_01",
        ]
        assert [t["task_id"] for t in store.list_eprocess_traces("audit-new")] == ["t_00", "t_01"]
        assert len(store.list_eprocess_traces("gate-audit-old")) == 5

    # Step 4: Verify sidecarless `keelci report` resolves `eval-custom`, `eval-custom-nongate`,
    # and `cand-old` accurately without misattribution.
    rep_new = runner.invoke(
        app,
        ["report", "--gate-run-id", "gate-audit-new", "--db-path", str(shared_db), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert rep_new.exit_code == ExitCode.OK, rep_new.stderr
    d_new = json.loads(rep_new.stdout)
    assert d_new["candidate_run_id"] == "eval-custom"
    assert d_new["baseline_run_id"] == "base-shared"
    assert d_new["exit_code"] == int(ExitCode.DRIFT_DETECTED)
    assert d_new["hard_boundary_triggered"] is True
    assert d_new["stop_task_id"] == "t_02"
    assert d_new["stop_pair_idx"] == 2
    assert d_new["evaluated_tasks"] == 3
    assert d_new["total_tasks"] == 5
    assert d_new["cancelled_tasks"] == 2
    assert d_new["pi_order"] == ["t_00", "t_01", "t_02"]

    rep_nongate = runner.invoke(
        app,
        ["report", "--gate-run-id", "audit-new", "--db-path", str(shared_db), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert rep_nongate.exit_code == ExitCode.OK, rep_nongate.stderr
    d_nongate = json.loads(rep_nongate.stdout)
    assert d_nongate["candidate_run_id"] == "eval-custom-nongate"
    assert d_nongate["baseline_run_id"] == "base-shared"
    assert d_nongate["exit_code"] == int(ExitCode.DRIFT_DETECTED)
    assert d_nongate["hard_boundary_triggered"] is True
    assert d_nongate["stop_task_id"] == "t_02"
    assert d_nongate["stop_pair_idx"] == 2
    assert d_nongate["evaluated_tasks"] == 3
    assert d_nongate["total_tasks"] == 5
    assert d_nongate["cancelled_tasks"] == 2
    assert d_nongate["pi_order"] == ["t_00", "t_01", "t_02"]

    rep_old = runner.invoke(
        app,
        ["report", "--gate-run-id", "gate-audit-old", "--db-path", str(shared_db), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert rep_old.exit_code == ExitCode.OK, rep_old.stderr
    d_old = json.loads(rep_old.stdout)
    assert d_old["candidate_run_id"] == "cand-old"
    assert d_old["baseline_run_id"] == "base-shared"
    assert d_old["exit_code"] == int(ExitCode.OK)
    assert d_old["hard_boundary_triggered"] is False
    assert d_old["evaluated_tasks"] == 5
    assert d_old["total_tasks"] == 5
    assert d_old["cancelled_tasks"] == 0

    # Step 5: Explicit baseline/anchor override collisions against `eval-custom` reject with Exit 2.
    for opt in ("--baseline-run-id", "--anchor-run-id"):
        col_res = runner.invoke(
            app,
            [
                "report",
                "--gate-run-id",
                "gate-audit-new",
                opt,
                "eval-custom",
                "--db-path",
                str(shared_db),
                "--json",
            ],
            env=PLAIN_UTF8_ENV,
        )
        assert col_res.exit_code == ExitCode.USAGE_CONFIG


def test_t5_s2_25_report_run_id_metadata_gate_lookup_and_recorded_anchor_precedence(
    tmp_path: Path,
) -> None:
    """Custom `--run-id` metadata lookup and recorded `anchor_run_id` precedence in shared DB."""
    # Step 1: Prepare 25-task baseline/anchor/unrelated suffix-anchor and failing candidates.
    c_path = tmp_path / "constraints_hb0.yaml"
    c_path.write_text(
        "rules:\n"
        "  - id: hb-forbid\n"
        "    tier: HARD_BOUNDARY\n"
        "    description: Forbid drop_db calls\n"
        "    forbidden_tool_calls: ['drop_db']\n",
        encoding="utf-8",
    )

    base_dir = tmp_path / "base_shared_25"
    anc_shared_dir = tmp_path / "anc_shared_25"
    anc_prec_dir = tmp_path / "anc_prec_25"
    cand_ons_dir = tmp_path / "cand_ons_25"
    cand_prec_dir = tmp_path / "cand_prec_25"
    for idx in range(25):
        tid = f"t_{idx:02d}"
        _write_trial_dir(
            base_dir, dir_name=tid, task_id=tid, trial_id=f"bs25-{tid}", reward=1.0, cost_usd=0.05
        )
        _write_trial_dir(
            anc_shared_dir,
            dir_name=tid,
            task_id=tid,
            trial_id=f"as25-{tid}",
            reward=1.0,
            cost_usd=0.05,
        )
        _write_trial_dir(
            anc_prec_dir,
            dir_name=tid,
            task_id=tid,
            trial_id=f"ap25-{tid}",
            reward=1.0,
            cost_usd=0.05,
        )
        _write_trial_dir(
            cand_ons_dir,
            dir_name=tid,
            task_id=tid,
            trial_id=f"co25-{tid}",
            reward=0.0,
            cost_usd=0.20,
        )
        _write_trial_dir(
            cand_prec_dir,
            dir_name=tid,
            task_id=tid,
            trial_id=f"cp25-{tid}",
            reward=0.0,
            cost_usd=0.20,
        )

    base_hb0_dir = tmp_path / "base_hb0_5"
    cand_hb0_dir = tmp_path / "cand_hb0_5"
    for idx in range(5):
        tid = f"t_{idx:02d}"
        _write_trial_dir(base_hb0_dir, dir_name=tid, task_id=tid, trial_id=f"bhb0-{tid}")
        tcalls = (
            [{"tool_call_id": "tc-hb0-ng", "function_name": "drop_db", "arguments": {}}]
            if idx == 0
            else None
        )
        _write_trial_dir(
            cand_hb0_dir, dir_name=tid, task_id=tid, trial_id=f"hb0-{tid}", tool_calls=tcalls
        )

    shared_db = tmp_path / "shared_precedence.duckdb"
    with DuckDBTrajectoryStore(shared_db) as store:
        store.ingest_job_dir(base_dir, run_id="base-shared", lock_sha256="sha-base")
        for fp in [
            compute_trial_fingerprint(
                tr, store.get_trial_steps(tr.trial_id), store.get_trial_tool_calls(tr.trial_id)
            )
            for tr in store.list_trials("base-shared")
        ]:
            store.save_fingerprint(fp.to_db_record())
        store.ingest_job_dir(
            anc_shared_dir, run_id="anchor-shared", lock_sha256="sha-anc-s", anchor_tag="anchor"
        )
        for fp in [
            compute_trial_fingerprint(
                tr, store.get_trial_steps(tr.trial_id), store.get_trial_tool_calls(tr.trial_id)
            )
            for tr in store.list_trials("anchor-shared")
        ]:
            store.save_fingerprint(fp.to_db_record())
        # Unrelated suffix-matching anchor (`anchor-precedence`) also lives in the shared DB.
        store.ingest_job_dir(
            anc_prec_dir, run_id="anchor-precedence", lock_sha256="sha-anc-p", anchor_tag="anchor"
        )
        for fp in [
            compute_trial_fingerprint(
                tr, store.get_trial_steps(tr.trial_id), store.get_trial_tool_calls(tr.trial_id)
            )
            for tr in store.list_trials("anchor-precedence")
        ]:
            store.save_fingerprint(fp.to_db_record())

    # Step 2: Run ONS early-stop gate (`eval-ons-dual`), task-0 HB (`eval-hb0-ng`),
    # and anchor-precedence gate (`gate-precedence` recorded with `anchor-shared`).
    g_ons = runner.invoke(
        app,
        [
            "gate",
            "-b",
            "base-shared",
            "-c",
            str(cand_ons_dir),
            "--candidate-run-id",
            "eval-ons-dual",
            "-a",
            "anchor-shared",
            "--gate-run-id",
            "ons-dual",
            "--db-path",
            str(shared_db),
            "--no-shuffle",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert g_ons.exit_code == ExitCode.DRIFT_DETECTED, g_ons.stderr
    ons_data = json.loads(g_ons.stdout)
    assert ons_data["evaluated_tasks"] == 8
    assert ons_data["total_tasks"] == 25
    assert ons_data["stop_task_id"] == "t_07"

    g_hb0 = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(base_hb0_dir),
            "--baseline-run-id",
            "base-hb0-5",
            "-c",
            str(cand_hb0_dir),
            "--candidate-run-id",
            "eval-hb0-ng",
            "--gate-run-id",
            "audit-hb0",
            "--constraints",
            str(c_path),
            "--db-path",
            str(shared_db),
            "--no-shuffle",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert g_hb0.exit_code == ExitCode.DRIFT_DETECTED, g_hb0.stderr
    hb0_data = json.loads(g_hb0.stdout)
    assert hb0_data["evaluated_tasks"] == 1
    assert hb0_data["total_tasks"] == 5
    assert hb0_data["stop_task_id"] == "t_00"
    assert hb0_data["stop_pair_idx"] == 0

    g_prec = runner.invoke(
        app,
        [
            "gate",
            "-b",
            "base-shared",
            "-c",
            str(cand_prec_dir),
            "--candidate-run-id",
            "eval-prec",
            "-a",
            "anchor-shared",
            "--gate-run-id",
            "gate-precedence",
            "--db-path",
            str(shared_db),
            "--no-shuffle",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert g_prec.exit_code == ExitCode.DRIFT_DETECTED, g_prec.stderr

    # Step 3: With sidecar present, `--run-id eval-ons-dual` resolves `.gate_runs/ons-dual.json`.
    rep_ons_sidecar = runner.invoke(
        app,
        ["report", "--run-id", "eval-ons-dual", "--db-path", str(shared_db), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert rep_ons_sidecar.exit_code == ExitCode.OK, rep_ons_sidecar.stderr
    d_ons_sc = json.loads(rep_ons_sidecar.stdout)
    assert d_ons_sc["gate_run_id"] == "ons-dual"
    assert d_ons_sc["candidate_run_id"] == "eval-ons-dual"
    assert d_ons_sc["anchor_run_id"] == "anchor-shared"
    assert d_ons_sc["exit_code"] == int(ExitCode.DRIFT_DETECTED)
    assert d_ons_sc["evaluated_tasks"] == 8
    assert d_ons_sc["total_tasks"] == 25

    # Step 4: Delete all `.gate_runs` sidecars and verify sidecarless DuckDB reconstruction.
    for gid in ("ons-dual", "audit-hb0", "gate-precedence"):
        sidecar = shared_db.parent / ".gate_runs" / f"{gid}.json"
        assert sidecar.is_file()
        sidecar.unlink()

    rep_ons_db = runner.invoke(
        app,
        ["report", "--run-id", "eval-ons-dual", "--db-path", str(shared_db), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert rep_ons_db.exit_code == ExitCode.OK, rep_ons_db.stderr
    d_ons_db = json.loads(rep_ons_db.stdout)
    assert d_ons_db["gate_run_id"] == "ons-dual"
    assert d_ons_db["candidate_run_id"] == "eval-ons-dual"
    assert d_ons_db["baseline_run_id"] == "base-shared"
    assert d_ons_db["anchor_run_id"] == "anchor-shared"
    assert d_ons_db["has_anchor"] is True
    assert d_ons_db["exit_code"] == int(ExitCode.DRIFT_DETECTED)
    assert d_ons_db["stopped_early"] is True
    assert d_ons_db["evaluated_tasks"] == 8
    assert d_ons_db["total_tasks"] == 25
    assert d_ons_db["cancelled_tasks"] == 17
    assert d_ons_db["stop_task_id"] == "t_07"

    rep_hb0_db = runner.invoke(
        app,
        ["report", "--run-id", "eval-hb0-ng", "--db-path", str(shared_db), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert rep_hb0_db.exit_code == ExitCode.OK, rep_hb0_db.stderr
    d_hb0_db = json.loads(rep_hb0_db.stdout)
    assert d_hb0_db["gate_run_id"] == "audit-hb0"
    assert d_hb0_db["candidate_run_id"] == "eval-hb0-ng"
    assert d_hb0_db["baseline_run_id"] == "base-hb0-5"
    assert d_hb0_db["anchor_run_id"] is None
    assert d_hb0_db["has_anchor"] is False
    assert d_hb0_db["exit_code"] == int(ExitCode.DRIFT_DETECTED)
    assert d_hb0_db["hard_boundary_triggered"] is True
    assert d_hb0_db["evaluated_tasks"] == 1
    assert d_hb0_db["total_tasks"] == 5
    assert d_hb0_db["cancelled_tasks"] == 4
    assert d_hb0_db["stop_task_id"] == "t_00"
    assert d_hb0_db["stop_pair_idx"] == 0

    # Step 5: Sidecarless `--gate-run-id gate-precedence` preserves recorded `anchor-shared`
    # over unrelated suffix-matching `anchor-precedence`.
    rep_prec = runner.invoke(
        app,
        ["report", "--gate-run-id", "gate-precedence", "--db-path", str(shared_db), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert rep_prec.exit_code == ExitCode.OK, rep_prec.stderr
    d_prec = json.loads(rep_prec.stdout)
    assert d_prec["gate_run_id"] == "gate-precedence"
    assert d_prec["candidate_run_id"] == "eval-prec"
    assert d_prec["baseline_run_id"] == "base-shared"
    assert d_prec["anchor_run_id"] == "anchor-shared"
    assert d_prec["has_anchor"] is True
    assert d_prec["exit_code"] == int(ExitCode.DRIFT_DETECTED)


def test_t5_s2_26_sidecarless_target_metadata_precedence_and_tied_bonferroni_mode(
    tmp_path: Path,
) -> None:
    """Target metadata outranks `gate-{cand_suffix}` and tied `bonferroni` metadata persists."""
    # Step 1: Seed shared 12-task baseline (`base-26`), lenient baseline (`base-lenient-26`),
    # and identical anchor (`anchor-26`) so `e_comp_main == e_comp_anchor` on every pair.
    base_dir = tmp_path / "base_26"
    base_lenient_dir = tmp_path / "base_lenient_26"
    anc_dir = tmp_path / "anc_26"

    def _make_cand_dir(name: str, *, fail_count: int) -> Path:
        cdir = tmp_path / name
        for idx in range(12):
            tid = f"t_{idx:02d}"
            is_fail = idx < fail_count
            _write_trial_dir(
                cdir,
                dir_name=tid,
                task_id=tid,
                trial_id=f"{name}-{tid}",
                reward=0.0 if is_fail else 1.0,
                cost_usd=0.20 if is_fail else 0.05,
            )
        return cdir

    for idx in range(12):
        tid = f"t_{idx:02d}"
        _write_trial_dir(
            base_dir, dir_name=tid, task_id=tid, trial_id=f"b26-{tid}", reward=1.0, cost_usd=0.05
        )
        _write_trial_dir(
            base_lenient_dir,
            dir_name=tid,
            task_id=tid,
            trial_id=f"bl26-{tid}",
            reward=0.0,
            cost_usd=0.20,
        )
        _write_trial_dir(
            anc_dir, dir_name=tid, task_id=tid, trial_id=f"a26-{tid}", reward=1.0, cost_usd=0.05
        )

    other_dir = _make_cand_dir("other_ok", fail_count=0)
    clash_dir = _make_cand_dir("cand_clash_fail", fail_count=12)
    regate_dir = _make_cand_dir("cand_regate_fail", fail_count=12)
    bonf_stop_dir = _make_cand_dir("bonf_stop", fail_count=12)
    # 8 failing tasks followed by 4 passing tasks yield E_dual ~= 34.88 (< 40.0, >= 20.0).
    bonf_under40_dir = _make_cand_dir("bonf_under40", fail_count=8)
    plug_other_dir = _make_cand_dir("plug_other_ok", fail_count=0)
    plug_clash_dir = _make_cand_dir("plug_clash_fail", fail_count=12)
    plug_bonf_stop_dir = _make_cand_dir("plug_bonf_stop", fail_count=12)
    plug_bonf_ok_dir = _make_cand_dir("plug_bonf_ok", fail_count=8)

    shared_db = tmp_path / "shared_iter5.duckdb"
    with DuckDBTrajectoryStore(shared_db) as store:
        for rid, jdir, tag in (
            ("base-26", base_dir, None),
            ("base-lenient-26", base_lenient_dir, None),
            ("anchor-26", anc_dir, "anchor"),
        ):
            store.ingest_job_dir(jdir, run_id=rid, lock_sha256=f"sha-{rid}", anchor_tag=tag)
            for tr in store.list_trials(rid):
                fp = compute_trial_fingerprint(
                    tr, store.get_trial_steps(tr.trial_id), store.get_trial_tool_calls(tr.trial_id)
                )
                store.save_fingerprint(fp.to_db_record())

    # Step 2: Scenario A — `eval-other` gated with `gate-clash` (OK, 12 tasks), then
    # `cand-clash` gated with `audit-clash` (DRIFT_DETECTED, early-stopped < 12 tasks).
    g_other = runner.invoke(
        app,
        [
            "gate",
            "-b",
            "base-26",
            "-c",
            str(other_dir),
            "--candidate-run-id",
            "eval-other",
            "--gate-run-id",
            "gate-clash",
            "--db-path",
            str(shared_db),
            "--no-shuffle",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert g_other.exit_code == ExitCode.OK, g_other.stderr
    assert json.loads(g_other.stdout)["evaluated_tasks"] == 12

    g_clash = runner.invoke(
        app,
        [
            "gate",
            "-b",
            "base-26",
            "-c",
            str(clash_dir),
            "--candidate-run-id",
            "cand-clash",
            "--gate-run-id",
            "audit-clash",
            "--db-path",
            str(shared_db),
            "--no-shuffle",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert g_clash.exit_code == ExitCode.DRIFT_DETECTED, g_clash.stderr
    clash_data = json.loads(g_clash.stdout)
    assert clash_data["evaluated_tasks"] < 12

    # Step 3: Scenario B — `cand-regate` first gated against `base-lenient-26` with
    # `gate-regate` (OK, 12 tasks), then re-gated against `base-26` with `audit-regate`
    # (DRIFT_DETECTED, early-stopped).
    g_regate_1 = runner.invoke(
        app,
        [
            "gate",
            "-b",
            "base-lenient-26",
            "-c",
            str(regate_dir),
            "--candidate-run-id",
            "cand-regate",
            "--gate-run-id",
            "gate-regate",
            "--db-path",
            str(shared_db),
            "--no-shuffle",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert g_regate_1.exit_code == ExitCode.OK, g_regate_1.stderr
    assert json.loads(g_regate_1.stdout)["evaluated_tasks"] == 12

    g_regate_2 = runner.invoke(
        app,
        [
            "gate",
            "-b",
            "base-26",
            "-c",
            "cand-regate",
            "--gate-run-id",
            "audit-regate",
            "--db-path",
            str(shared_db),
            "--no-shuffle",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert g_regate_2.exit_code == ExitCode.DRIFT_DETECTED, g_regate_2.stderr
    regate2_data = json.loads(g_regate_2.stdout)
    assert regate2_data["evaluated_tasks"] < 12

    # Step 4: Tied `bonferroni` CLI runs (`e_comp_main == e_comp_anchor`), both >= 40.0 and < 40.0.
    g_bonf_stop = runner.invoke(
        app,
        [
            "gate",
            "-b",
            "base-26",
            "-a",
            "anchor-26",
            "-c",
            str(bonf_stop_dir),
            "--candidate-run-id",
            "eval-bonf-stop",
            "--gate-run-id",
            "gate-bonf-stop",
            "--dual-anchor-mode",
            "bonferroni",
            "--db-path",
            str(shared_db),
            "--no-shuffle",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert g_bonf_stop.exit_code == ExitCode.DRIFT_DETECTED, g_bonf_stop.stderr
    bonf_stop_data = json.loads(g_bonf_stop.stdout)
    assert bonf_stop_data["dual_anchor_mode"] == "bonferroni"
    assert bonf_stop_data["threshold"] == pytest.approx(40.0)
    assert bonf_stop_data["final_e_dual"] >= 40.0
    assert bonf_stop_data["e_comp_main"] == pytest.approx(bonf_stop_data["e_comp_anchor"])

    g_bonf_ok = runner.invoke(
        app,
        [
            "gate",
            "-b",
            "base-26",
            "-a",
            "anchor-26",
            "-c",
            str(bonf_under40_dir),
            "--candidate-run-id",
            "eval-bonf-ok",
            "--gate-run-id",
            "gate-bonf-ok",
            "--dual-anchor-mode",
            "bonferroni",
            "--db-path",
            str(shared_db),
            "--no-shuffle",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert g_bonf_ok.exit_code == ExitCode.OK, g_bonf_ok.stderr
    bonf_ok_data = json.loads(g_bonf_ok.stdout)
    assert bonf_ok_data["dual_anchor_mode"] == "bonferroni"
    assert bonf_ok_data["threshold"] == pytest.approx(40.0)
    assert 20.0 <= bonf_ok_data["final_e_dual"] < 40.0
    assert bonf_ok_data["e_comp_main"] == pytest.approx(bonf_ok_data["e_comp_anchor"])

    # Step 5: Delete all `.gate_runs/*.json` sidecars and verify sidecarless `keelci report`.
    for gid in (
        "gate-clash",
        "audit-clash",
        "gate-regate",
        "audit-regate",
        "gate-bonf-stop",
        "gate-bonf-ok",
    ):
        sidecar = shared_db.parent / ".gate_runs" / f"{gid}.json"
        assert sidecar.is_file()
        sidecar.unlink()

    rep_clash = runner.invoke(
        app,
        ["report", "--run-id", "cand-clash", "--db-path", str(shared_db), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert rep_clash.exit_code == ExitCode.OK, rep_clash.stderr
    d_clash = json.loads(rep_clash.stdout)
    assert d_clash["gate_run_id"] == "audit-clash"
    assert d_clash["candidate_run_id"] == "cand-clash"
    assert d_clash["exit_code"] == int(ExitCode.DRIFT_DETECTED)
    assert d_clash["evaluated_tasks"] == clash_data["evaluated_tasks"]
    assert d_clash["total_tasks"] == 12

    rep_regate = runner.invoke(
        app,
        ["report", "--run-id", "cand-regate", "--db-path", str(shared_db), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert rep_regate.exit_code == ExitCode.OK, rep_regate.stderr
    d_regate = json.loads(rep_regate.stdout)
    assert d_regate["gate_run_id"] == "audit-regate"
    assert d_regate["candidate_run_id"] == "cand-regate"
    assert d_regate["exit_code"] == int(ExitCode.DRIFT_DETECTED)
    assert d_regate["evaluated_tasks"] == regate2_data["evaluated_tasks"]

    for target_arg in (["--gate-run-id", "gate-bonf-stop"], ["--run-id", "eval-bonf-stop"]):
        rep_bs = runner.invoke(
            app,
            ["report", *target_arg, "--db-path", str(shared_db), "--json"],
            env=PLAIN_UTF8_ENV,
        )
        assert rep_bs.exit_code == ExitCode.OK, rep_bs.stderr
        d_bs = json.loads(rep_bs.stdout)
        assert d_bs["dual_anchor_mode"] == "bonferroni"
        assert d_bs["threshold"] == pytest.approx(40.0)
        assert d_bs["exit_code"] == int(ExitCode.DRIFT_DETECTED)
        assert d_bs["evaluated_tasks"] == bonf_stop_data["evaluated_tasks"]
        assert d_bs["final_e_dual"] == pytest.approx(bonf_stop_data["final_e_dual"])

    for target_arg in (["--gate-run-id", "gate-bonf-ok"], ["--run-id", "eval-bonf-ok"]):
        rep_bo = runner.invoke(
            app,
            ["report", *target_arg, "--db-path", str(shared_db), "--json"],
            env=PLAIN_UTF8_ENV,
        )
        assert rep_bo.exit_code == ExitCode.OK, rep_bo.stderr
        d_bo = json.loads(rep_bo.stdout)
        assert d_bo["dual_anchor_mode"] == "bonferroni"
        assert d_bo["threshold"] == pytest.approx(40.0)
        assert d_bo["exit_code"] == int(ExitCode.OK)
        assert d_bo["stopped_early"] is False
        assert d_bo["evaluated_tasks"] == 12
        assert 20.0 <= d_bo["final_e_dual"] < 40.0

    # Step 6: Verify KeelCIPlugin for Scenario A (metadata precedence without sidecars)
    # and tied `bonferroni` persistence (both >= 40.0 DRIFT_DETECTED and < 40.0 OK).
    async def _run_plugin_case(
        *,
        job_id: str,
        cand_run_id: str,
        gate_run_id: str,
        cand_src_dir: Path,
        anchor_id: str | None,
        mode: Literal["vovk-wang", "bonferroni"],
    ) -> KeelCIPlugin:
        task_ids = [f"t_{i:02d}" for i in range(12)]
        job = types.SimpleNamespace(
            id=job_id,
            _trial_configs=[types.SimpleNamespace(task_id=tid) for tid in task_ids],
            _remaining_trial_configs=deque(
                [types.SimpleNamespace(task_id=tid) for tid in task_ids]
            ),
            _tasks=set(),
            on_trial_ended=lambda cb: None,
        )
        plugin = KeelCIPlugin(
            baseline_run_id="base-26",
            anchor_run_id=anchor_id,
            candidate_run_id=cand_run_id,
            gate_run_id=gate_run_id,
            dual_anchor_mode=mode,
            db_path=shared_db,
            permutation_seed=None,
        )
        await plugin.on_job_start(job)
        for tid in task_ids:
            if plugin.exit_code == ExitCode.DRIFT_DETECTED:
                break
            await plugin.on_trial_ended(
                types.SimpleNamespace(task_id=tid, trial_dir=cand_src_dir / tid, result=None)
            )
        await plugin.on_job_end(types.SimpleNamespace())
        return plugin

    plug_other = asyncio.run(
        _run_plugin_case(
            job_id="job-plug-other",
            cand_run_id="eval-plug-other",
            gate_run_id="gate-plug-clash",
            cand_src_dir=plug_other_dir,
            anchor_id=None,
            mode="vovk-wang",
        )
    )
    assert plug_other.exit_code == ExitCode.OK

    plug_clash = asyncio.run(
        _run_plugin_case(
            job_id="job-plug-clash",
            cand_run_id="cand-plug-clash",
            gate_run_id="audit-plug-clash",
            cand_src_dir=plug_clash_dir,
            anchor_id=None,
            mode="vovk-wang",
        )
    )
    assert plug_clash.exit_code == ExitCode.DRIFT_DETECTED

    plug_bonf_stop = asyncio.run(
        _run_plugin_case(
            job_id="job-plug-bonf-stop",
            cand_run_id="eval-plug-bonf-stop",
            gate_run_id="gate-plug-bonf-stop",
            cand_src_dir=plug_bonf_stop_dir,
            anchor_id="anchor-26",
            mode="bonferroni",
        )
    )
    assert plug_bonf_stop.exit_code == ExitCode.DRIFT_DETECTED

    plug_bonf_ok = asyncio.run(
        _run_plugin_case(
            job_id="job-plug-bonf-ok",
            cand_run_id="eval-plug-bonf-ok",
            gate_run_id="gate-plug-bonf-ok",
            cand_src_dir=plug_bonf_ok_dir,
            anchor_id="anchor-26",
            mode="bonferroni",
        )
    )
    assert plug_bonf_ok.exit_code == ExitCode.OK

    rep_plug_clash = runner.invoke(
        app,
        ["report", "--run-id", "cand-plug-clash", "--db-path", str(shared_db), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert rep_plug_clash.exit_code == ExitCode.OK, rep_plug_clash.stderr
    dp_clash = json.loads(rep_plug_clash.stdout)
    assert dp_clash["gate_run_id"] == "audit-plug-clash"
    assert dp_clash["exit_code"] == int(ExitCode.DRIFT_DETECTED)
    assert dp_clash["evaluated_tasks"] == plug_clash.evaluated_tasks

    rep_plug_bs = runner.invoke(
        app,
        ["report", "--run-id", "eval-plug-bonf-stop", "--db-path", str(shared_db), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert rep_plug_bs.exit_code == ExitCode.OK, rep_plug_bs.stderr
    dp_bs = json.loads(rep_plug_bs.stdout)
    assert dp_bs["dual_anchor_mode"] == "bonferroni"
    assert dp_bs["threshold"] == pytest.approx(40.0)
    assert dp_bs["exit_code"] == int(ExitCode.DRIFT_DETECTED)
    assert dp_bs["e_comp_main"] == pytest.approx(dp_bs["e_comp_anchor"])

    rep_plug_bo = runner.invoke(
        app,
        ["report", "--run-id", "eval-plug-bonf-ok", "--db-path", str(shared_db), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert rep_plug_bo.exit_code == ExitCode.OK, rep_plug_bo.stderr
    dp_bo = json.loads(rep_plug_bo.stdout)
    assert dp_bo["dual_anchor_mode"] == "bonferroni"
    assert dp_bo["threshold"] == pytest.approx(40.0)
    assert dp_bo["exit_code"] == int(ExitCode.OK)
    assert dp_bo["stopped_early"] is False
    assert 20.0 <= dp_bo["final_e_dual"] < 40.0


def test_t5_s2_27_cached_run_fallback_trial_id_loads_disk_trajectory_for_constraints(
    tmp_path: Path,
) -> None:
    """Cached runs with omitted `id`/`trial_name` resolve `{run_id}:{dir_name}` ATIF on disk."""
    # Step 1: Create baseline (`dir_name != task_id`, `trial_id=None`) with canary drop
    # and clean candidate, then pre-ingest baseline into DuckDB without constraints.
    base_dir = tmp_path / "base_omit_disk"
    cand_dir = tmp_path / "cand_omit_disk"
    _write_trial_dir(
        base_dir,
        dir_name="folder_alpha",
        task_id="t_00",
        trial_id=None,
        compaction_cliff=True,
        fact_canary_dropped=True,
    )
    _write_trial_dir(
        cand_dir,
        dir_name="folder_beta",
        task_id="t_00",
        trial_id=None,
        compaction_cliff=False,
        fact_canary_dropped=False,
    )

    db_path = tmp_path / "fallback_disk.duckdb"
    with DuckDBTrajectoryStore(db_path) as store:
        assert store.ingest_job_dir(base_dir, run_id="base-omit-disk") == 1
        trials = store.list_trials("base-omit-disk")
        assert len(trials) == 1
        assert trials[0].trial_id == "base-omit-disk:folder_alpha"

    # Step 2: Re-evaluate cached baseline via `keelci gate --constraints` (requires
    # `disk_traj_by_trial_id["base-omit-disk:folder_alpha"]` to load FACT_CANARY tokens).
    c_path = tmp_path / "canary_constraints.yaml"
    c_path.write_text(
        "rules:\n"
        "  - id: canary-secret\n"
        "    tier: FACT_CANARY\n"
        "    description: Retain CANARY_SECRET_42 across compaction\n"
        "    canary_fact_tokens: ['CANARY_SECRET_42']\n",
        encoding="utf-8",
    )

    gate_res = runner.invoke(
        app,
        [
            "gate",
            "--baseline-run-id",
            "base-omit-disk",
            "-c",
            str(cand_dir),
            "--candidate-run-id",
            "cand-omit-disk",
            "--constraints",
            str(c_path),
            "--db-path",
            str(db_path),
            "--gate-run-id",
            "gate-omit-disk",
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert gate_res.exit_code == ExitCode.OK, gate_res.stderr
    with DuckDBTrajectoryStore(db_path) as store:
        fp_row = store.get_fingerprint("base-omit-disk:folder_alpha")
        assert fp_row is not None
        assert float(fp_row["crr"]) == 0.0

    # Step 3: Verify KeelCIPlugin also resolves `base-omit-disk:folder_alpha` on disk
    # when constraints are supplied against the cached run.
    c_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="canary-secret",
                tier=ConstraintTier.FACT_CANARY,
                description="Retain CANARY_SECRET_42 across compaction",
                canary_fact_tokens=["CANARY_SECRET_42"],
            )
        ]
    )
    plugin = KeelCIPlugin(
        baseline_run_id="base-omit-disk",
        candidate_run_id="cand-plug-omit",
        gate_run_id="gate-plug-omit",
        db_path=db_path,
        constraints=c_cfg,
    )
    job = types.SimpleNamespace(
        id="job-omit",
        _trial_configs=[types.SimpleNamespace(task_id="t_00")],
        _remaining_trial_configs=deque(),
        _tasks=set(),
        on_trial_ended=lambda cb: None,
    )

    async def _run_plug() -> None:
        await plugin.on_job_start(job)
        await plugin.on_job_end(types.SimpleNamespace())

    asyncio.run(_run_plug())
    assert plugin._baseline_fps["t_00"].crr == 0.0


def test_t5_s2_28_gate_rejects_identical_job_dir_with_shared_job_result_id(
    tmp_path: Path,
) -> None:
    """`keelci gate -b same_dir -c same_dir` rejects same-directory self-comparison."""
    same_dir = tmp_path / "same_job_dir"
    _write_trial_dir(same_dir, dir_name="t_00", task_id="t_00", trial_id="same-t0")
    (same_dir / "job_result.json").write_text(json.dumps({"id": "same-job"}), encoding="utf-8")

    db_path = tmp_path / "same_dir.duckdb"
    res = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(same_dir),
            "-c",
            str(same_dir),
            "--db-path",
            str(db_path),
            "--no-live",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert res.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res.stderr
    if db_path.exists():
        with DuckDBTrajectoryStore(db_path) as store:
            assert store.list_run_ids() == []



