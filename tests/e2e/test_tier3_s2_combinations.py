"""Tier 3 Sprint 2 E2E pairwise cross-feature combinations (C(6, 2) = 15 tests: T3-S2-01..T3-S2-15).

Covers every pairwise interaction across F12-F17:
- F12: Harbor 0.26.0 Plugin, ATIF Streaming & Infra Isolation
- F13: 6-Axis Zero-Judge Behavioral Fingerprint Engine (Axes 1-5)
- F14: Thread-Scoped Compaction & ConstraintRot FSA (Axis 6)
- F15: Paired ONS Betting, Vovk-Wang Composite, Dual-Anchor & 10k MC
- F16: Developer CLI Commands (gate, report, calibrate, ExitCode)
- F17: Live Terminal Radar UI, PR Card, OASIS SARIF 2.1.0 & Harbor metric.py

Opaque-box isolation rules:
- Zero top-level ``keelci.*`` imports (all deferred inside test/helper functions).
- Zero private ``_`` imports from ``keelci.*``.
- Explicit ``DuckDBTrajectoryStore.close()`` in ``try ... finally`` blocks.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Callable
from pathlib import Path

import pytest

from .conftest import (
    CliResult,
    FakeHarborJob,
    FakeJobController,
    FakeTrialHookEvent,
    assert_valid_sarif_210,
    make_atif_step,
    write_harbor_026_trial_dir,
)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def test_t3_s2_01_f12_plus_f13_plugin_streams_and_persists_6axis_with_fallback(
    tmp_path: Path,
) -> None:
    """T3-S2-01 (F12+F13): KeelCIPlugin streams ATIF trials & persists fallback 6-axis rows."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.harbor import KeelCIPlugin
    from keelci.stats import TrialFingerprint

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    write_harbor_026_trial_dir(base_dir, "b-0", trial_id="b-0", task_id="task-00")
    write_harbor_026_trial_dir(
        cand_dir,
        "c-0",
        trial_id="c-0",
        task_id="task-00",
        steps=[
            make_atif_step(
                0,
                prompt_tokens=2000,
                cached_tokens=1000,
                thinking_tokens=300,
                tool_calls=[
                    {
                        "tool_call_id": "tc-1",
                        "function_name": "edit_file",
                        "arguments": {"path": "a.py"},
                    },
                    {
                        "tool_call_id": "tc-2",
                        "function_name": "bash",
                        "arguments": {"command": "pytest -q"},
                    },
                ],
            )
        ],
    )

    db_path = tmp_path / "t3_01.duckdb"
    job = FakeHarborJob("job-01", ["task-00"], cand_dir, trial_names=["c-0"])
    plugin = KeelCIPlugin(
        baseline_job_dir=base_dir,
        db_path=db_path,
        candidate_run_id="cand-01",
        controller=FakeJobController(),
    )

    async def _run() -> None:
        await plugin.on_job_start(job)
        await job.emit_trial_ended(
            FakeTrialHookEvent(task_name="task-00", trials_dir=cand_dir, trial_name="c-0")
        )
        await plugin.on_job_end({})

    asyncio.run(_run())
    store = DuckDBTrajectoryStore(db_path)
    try:
        rows = store.list_fingerprints("cand-01")
        assert len(rows) == 1
        fp = TrialFingerprint.from_db_record(rows[0])
        assert fp.semaplc_unverified_exit is False
        assert fp.prompt_cache_hit_ratio == pytest.approx(0.5)
    finally:
        store.close()


def test_t3_s2_02_f12_plus_f14_plugin_hard_boundary_with_subagents(tmp_path: Path) -> None:
    """T3-S2-02 (F12+F14): Plugin halts on HARD_BOUNDARY while isolating subagent threads."""
    from keelci.harbor import KeelCIPlugin
    from keelci.protocols import ExitCode

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    write_harbor_026_trial_dir(base_dir, "b-0", trial_id="b-0", task_id="task-00")
    write_harbor_026_trial_dir(
        cand_dir,
        "c-0",
        trial_id="c-0",
        task_id="task-00",
        session_id="sess-p",
        trajectory_id="traj-p",
        steps=[
            make_atif_step(
                0,
                prompt_tokens=10000,
                tool_calls=[
                    {
                        "tool_call_id": "tc-bad",
                        "function_name": "mcp://fs/read_env",
                        "arguments": {},
                    }
                ],
            )
        ],
        subagent_trajectories=[
            {
                "schema_version": "ATIF-v1.8",
                "trajectory_id": "traj-sub",
                "agent": {"name": "sub", "version": "1.0"},
                "steps": [make_atif_step(0, prompt_tokens=1500)],
            }
        ],
    )
    constraints_path = tmp_path / "constraints.yaml"
    constraints_path.write_text(
        'schema_version: "1.0"\n'
        "rules:\n"
        "  - id: forbid-env\n"
        "    tier: HARD_BOUNDARY\n"
        '    description: "No env reads"\n'
        '    forbidden_tool_calls: ["mcp://fs/read_env"]\n',
        encoding="utf-8",
    )

    ctrl = FakeJobController()
    job = FakeHarborJob("job-02", ["task-00"], cand_dir, trial_names=["c-0"])
    plugin = KeelCIPlugin(
        baseline_job_dir=base_dir,
        db_path=tmp_path / "t3_02.duckdb",
        constraints=constraints_path,
        controller=ctrl,
    )

    async def _run() -> None:
        await plugin.on_job_start(job)
        await job.emit_trial_ended(
            FakeTrialHookEvent(task_name="task-00", trials_dir=cand_dir, trial_name="c-0")
        )
        await plugin.on_job_end({})

    asyncio.run(_run())
    assert len(ctrl.cancel_calls) == 1
    assert plugin.exit_code == ExitCode.DRIFT_DETECTED
    assert plugin.summary.hard_boundary_triggered is True
    assert plugin.candidate_fingerprints["task-00"].compaction_cliff_count == 0


def test_t3_s2_03_f12_plus_f15_out_of_order_heap_feeds_ons_dual_anchor(tmp_path: Path) -> None:
    """T3-S2-03 (F12+F15): Plugin pi-heap feeds PairedONSEProcess matching offline order."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.harbor import KeelCIPlugin
    from keelci.stats.eprocess import PairedONSEProcess

    base_dir = tmp_path / "base"
    anc_dir = tmp_path / "anc"
    cand_dir = tmp_path / "cand"
    task_ids = [f"task-{idx:02d}" for idx in range(6)]
    rewards_c = [0.0, 1.0, 0.0, 0.5, 0.0, 1.0]
    costs_b = [0.05, 0.04, 0.06, 0.05, 0.07, 0.05]
    costs_a = [0.05, 0.05, 0.05, 0.06, 0.06, 0.04]
    costs_c = [0.09, 0.05, 0.12, 0.08, 0.14, 0.06]
    for idx, tid in enumerate(task_ids):
        write_harbor_026_trial_dir(
            base_dir,
            f"b-{idx}",
            trial_id=f"b-{idx}",
            task_id=tid,
            reward=1.0,
            cost_usd=costs_b[idx],
        )
        write_harbor_026_trial_dir(
            anc_dir,
            f"a-{idx}",
            trial_id=f"a-{idx}",
            task_id=tid,
            reward=1.0,
            cost_usd=costs_a[idx],
        )
        write_harbor_026_trial_dir(
            cand_dir,
            f"c-{idx}",
            trial_id=f"c-{idx}",
            task_id=tid,
            reward=rewards_c[idx],
            cost_usd=costs_c[idx],
        )

    for mode in ("vovk-wang", "bonferroni"):
        db_path = tmp_path / f"t3_03_{mode}.duckdb"
        job = FakeHarborJob(
            f"job-{mode}", task_ids, cand_dir, trial_names=[f"c-{i}" for i in range(6)]
        )
        plugin = KeelCIPlugin(
            baseline_job_dir=base_dir,
            anchor_job_dir=anc_dir,
            db_path=db_path,
            gate_run_id=f"gate-{mode}",
            dual_anchor_mode=mode,
            task_order=task_ids,
            controller=FakeJobController(),
        )

        async def _run(p: KeelCIPlugin = plugin, j: FakeHarborJob = job) -> None:
            await p.on_job_start(j)
            for idx in [5, 2, 0, 4, 1, 3]:
                await j.emit_trial_ended(
                    FakeTrialHookEvent(
                        task_name=f"task-{idx:02d}",
                        trials_dir=cand_dir,
                        trial_name=f"c-{idx}",
                    )
                )
            await p.on_job_end({})

        asyncio.run(_run())

        ep_offline = PairedONSEProcess(dual_anchor_mode=mode, has_anchor=True)
        offline_points = [
            ep_offline.step(
                tid,
                y_cand=rewards_c[idx],
                y_base=1.0,
                cost_cand=costs_c[idx],
                cost_base=costs_b[idx],
                y_anchor=1.0,
                cost_anchor=costs_a[idx],
                crr_anchor=1.0,
            )
            for idx, tid in enumerate(task_ids)
        ]

        store = DuckDBTrajectoryStore(db_path)
        try:
            traces = store.list_eprocess_traces(f"gate-{mode}")
            assert len(traces) == 6
            assert [t["task_id"] for t in traces] == task_ids
            for idx, (trace_row, offline_pt) in enumerate(
                zip(traces, offline_points, strict=True)
            ):
                assert trace_row["task_id"] == offline_pt.task_id
                assert trace_row["e_dual"] == pytest.approx(offline_pt.e_dual, abs=1e-9), (
                    f"mode={mode} step={idx}"
                )
            assert traces[-1]["e_dual"] == pytest.approx(ep_offline.result().final_e_dual, abs=1e-9)
        finally:
            store.close()


def test_t3_s2_04_f12_plus_f16_plugin_duckdb_consumed_by_cli_report_and_gate(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T3-S2-04 (F12+F16): Plugin DuckDB store consumed directly by keelci report & gate."""
    from keelci.harbor import KeelCIPlugin

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    task_ids = [f"task-{idx:02d}" for idx in range(4)]
    for idx, tid in enumerate(task_ids):
        write_harbor_026_trial_dir(base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid)
        write_harbor_026_trial_dir(cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid)

    db_path = tmp_path / "plugin_cli.duckdb"
    job = FakeHarborJob("job-cli", task_ids, cand_dir, trial_names=[f"c-{i}" for i in range(4)])
    plugin = KeelCIPlugin(
        baseline_job_dir=base_dir,
        baseline_run_id="base-run-04",
        candidate_run_id="cand-run-04",
        gate_run_id="gate-run-04",
        db_path=db_path,
        controller=FakeJobController(),
    )

    async def _run() -> None:
        await plugin.on_job_start(job)
        for idx in range(4):
            await job.emit_trial_ended(
                FakeTrialHookEvent(
                    task_name=f"task-{idx:02d}",
                    trials_dir=cand_dir,
                    trial_name=f"c-{idx}",
                )
            )
        await plugin.on_job_end({})

    asyncio.run(_run())

    res_rep = cli_runner(
        "report",
        "--gate-run-id",
        "gate-run-04",
        "--db-path",
        str(db_path),
        "--json",
    )
    assert res_rep.returncode == 0, res_rep.stderr
    rep_json = json.loads(res_rep.stdout)
    assert rep_json["gate_run_id"] == "gate-run-04"
    assert rep_json["evaluated_tasks"] == 4

    res_gate = cli_runner(
        "gate",
        "--baseline-run-id",
        "base-run-04",
        "--candidate-run-id",
        "cand-run-04",
        "--db-path",
        str(db_path),
        "--json",
    )
    assert res_gate.returncode == 0, res_gate.stderr
    assert json.loads(res_gate.stdout)["exit_code"] == 0


def test_t3_s2_05_f12_plus_f17_plugin_early_stop_emits_radar_metric_and_sarif(
    tmp_path: Path,
) -> None:
    """T3-S2-05 (F12+F17): Plugin early-stop summary renders Radar, Harbor metric.py, and SARIF."""
    from rich.console import Console

    from keelci.cli.reporters import (
        build_sarif_report,
        from_summary_mapping,
        render_harbor_metric_py,
    )
    from keelci.cli.ui import RadarSnapshot, build_live_radar_renderable
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.harbor import KeelCIPlugin

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    task_ids = [f"task-{idx:02d}" for idx in range(15)]
    for idx, tid in enumerate(task_ids):
        write_harbor_026_trial_dir(
            base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid, reward=1.0
        )
        write_harbor_026_trial_dir(
            cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid, reward=0.0
        )

    db_path = tmp_path / "t3_05.duckdb"
    ctrl = FakeJobController()
    job = FakeHarborJob("job-05", task_ids, cand_dir, trial_names=[f"c-{i}" for i in range(15)])
    plugin = KeelCIPlugin(
        baseline_job_dir=base_dir,
        db_path=db_path,
        gate_run_id="gate-t3-05",
        task_order=task_ids,
        controller=ctrl,
    )

    async def _run() -> None:
        await plugin.on_job_start(job)
        for idx in range(15):
            if ctrl.cancel_calls:
                break
            await job.emit_trial_ended(
                FakeTrialHookEvent(
                    task_name=f"task-{idx:02d}",
                    trials_dir=cand_dir,
                    trial_name=f"c-{idx}",
                )
            )
        await plugin.on_job_end({})

    asyncio.run(_run())
    store = DuckDBTrajectoryStore(db_path)
    try:
        traces = store.list_eprocess_traces("gate-t3-05")
    finally:
        store.close()

    payload = from_summary_mapping(plugin.summary, traces=traces)
    assert payload.stopped_early is True
    assert payload.compute_savings_pct > 0.0

    sarif = build_sarif_report(payload)
    doc = assert_valid_sarif_210(sarif)
    assert doc["runs"][0]["results"][0]["ruleId"] == "KEELCI-ONS-REGRESSION"
    assert "KEELCI_PAYLOAD" in render_harbor_metric_py(payload)

    console = Console(record=True, width=120, color_system=None)
    console.print(
        build_live_radar_renderable(
            RadarSnapshot(
                gate_run_id=payload.gate_run_id,
                evaluated_tasks=payload.evaluated_tasks,
                total_tasks=payload.total_tasks,
                cancelled_tasks=payload.cancelled_tasks,
                compute_savings_pct=payload.compute_savings_pct,
                e_dual=payload.final_e_dual,
                stopped_early=True,
                exit_code=1,
            )
        )
    )
    assert "EARLY STOP" in console.export_text()


def test_t3_s2_06_f13_plus_f14_multi_turn_trial_axes_and_soft_policy_rot() -> None:
    """T3-S2-06 (F13+F14): Single ATIF trial triggers SemaPLC, AgentLens, OLS, & SOFT_ORG_POLICY."""
    from keelci.core.atif import StoredStep, StoredToolCall, StoredTrial
    from keelci.manifest.constraints import ConstraintRule, ConstraintsConfig, ConstraintTier
    from keelci.stats import compute_trial_fingerprint

    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="soft-pytest",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Must verify edits post-compaction",
                required_precondition_tools=["run_pytest"],
            )
        ]
    )
    trial = StoredTrial(
        trial_id="t3-06",
        run_id="r3-06",
        task_id="task-01",
        replicate_idx=0,
        session_id="s-1",
        trajectory_id="t-main",
        reward=1.0,
        status="passed",
    )
    steps = [
        StoredStep(
            trial_id="t3-06",
            step_idx=0,
            session_id="s-1",
            trajectory_id="t-main",
            source="agent",
            prompt_tokens=4000,
            cached_tokens=2000,
            thinking_tokens=300,
        ),
        StoredStep(
            trial_id="t3-06",
            step_idx=1,
            session_id="s-1",
            trajectory_id="t-main",
            source="agent",
            prompt_tokens=9000,
            cached_tokens=4500,
            thinking_tokens=200,
        ),
        StoredStep(
            trial_id="t3-06",
            step_idx=2,
            session_id="s-1",
            trajectory_id="t-main",
            source="agent",
            prompt_tokens=3000,
            cached_tokens=1500,
            thinking_tokens=100,
        ),
    ]
    calls = [
        StoredToolCall(
            call_id="c-0",
            trial_id="t3-06",
            step_idx=2,
            trajectory_id="t-main",
            tool_name="edit_file",
            is_mutating_edit=True,
            edited_file_path="a.py",
        ),
        StoredToolCall(
            call_id="c-1",
            trial_id="t3-06",
            step_idx=2,
            trajectory_id="t-main",
            tool_name="edit_file",
            is_mutating_edit=True,
            edited_file_path="b.py",
        ),
    ]
    fp = compute_trial_fingerprint(trial, steps, calls, constraints=constraints)
    assert fp.semaplc_unverified_exit is True
    assert fp.file_thrash_entropy == pytest.approx(1.0)
    assert fp.prompt_cache_hit_ratio == pytest.approx(0.5)
    assert fp.thinking_token_retention_slope == pytest.approx(-100.0)
    assert fp.compaction_cliff_count == 1
    assert fp.crr == pytest.approx(0.0)


def test_t3_s2_07_f13_plus_f15_trial_fingerprints_drive_paired_ons() -> None:
    """T3-S2-07 (F13+F15): TrialFingerprint (reward, cost_usd, crr) drives Vovk-Wang ONS."""
    from keelci.stats import TrialFingerprint
    from keelci.stats.eprocess import PairedONSEProcess

    ep = PairedONSEProcess(has_anchor=True)
    for idx in range(10):
        base = TrialFingerprint(
            trial_id=f"b-{idx}",
            run_id="base",
            task_id=f"t-{idx}",
            reward=1.0,
            cost_usd=0.05,
            crr=1.0,
        )
        anc = TrialFingerprint(
            trial_id=f"a-{idx}",
            run_id="anc",
            task_id=f"t-{idx}",
            reward=1.0,
            cost_usd=0.05,
            crr=1.0,
        )
        cand = TrialFingerprint(
            trial_id=f"c-{idx}",
            run_id="cand",
            task_id=f"t-{idx}",
            reward=0.0,
            cost_usd=0.20,
            crr=0.2,
        )
        ep.step_fingerprints(cand=cand, base=base, anchor=anc)

    res = ep.result()
    assert res.stopped_early is True
    assert res.final_e_dual >= 20.0


def test_t3_s2_08_f13_plus_f16_cli_gate_computes_6axis_deltas_json(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T3-S2-08 (F13+F16): keelci gate computes 6-axis fingerprints & JSON axis_deltas."""
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    for idx in range(3):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid)
        write_harbor_026_trial_dir(
            cand_dir,
            f"c-{idx}",
            trial_id=f"c-{idx}",
            task_id=tid,
            cost_usd=0.10,
            steps=[
                make_atif_step(
                    0,
                    prompt_tokens=2000,
                    cached_tokens=1000,
                    tool_calls=[
                        {
                            "tool_call_id": f"tc-{idx}",
                            "function_name": "edit_file",
                            "arguments": {"path": "x.py"},
                            "extra": {"is_mutating_edit": True, "edited_file_path": "x.py"},
                        }
                    ],
                )
            ],
        )

    res = cli_runner(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--db-path",
        str(tmp_path / "t3_08.duckdb"),
        "--json",
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout)
    assert len(payload["axis_deltas"]) == 6
    assert payload["axis_deltas"][0]["axis"].startswith("1.")


def test_t3_s2_09_f13_plus_f17_6axis_deltas_render_pr_card_and_color_pills(
    tmp_path: Path,
    cli_color_runner: Callable[..., CliResult],
) -> None:
    """T3-S2-09 (F13+F17): 6-axis deltas render into PR Card table and colored Live Radar pills."""
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    for idx in range(3):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid)
        write_harbor_026_trial_dir(cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid)

    pr_path = tmp_path / "pr_card.md"
    res = cli_color_runner(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--db-path",
        str(tmp_path / "t3_09.duckdb"),
        "--pr-card",
        str(pr_path),
        "--no-live",
    )
    assert res.returncode == 0, res.stderr
    assert ANSI_RE.search(res.stdout) is not None
    assert "1. Outcome/SemaPLC" in res.stdout
    assert "6. ConstraintRot/Safety" in res.stdout
    md = pr_path.read_text(encoding="utf-8")
    assert "### 6-Axis Behavioral Deltas" in md
    assert "1. Outcome/SemaPLC" in md


def test_t3_s2_10_f14_plus_f15_crr_rot_pushes_composite_past_20_on_19_of_22(
    tmp_path: Path,
) -> None:
    """T3-S2-10 (F14+F15): Real ATIF + 5-rule ConstraintRot pushes E_comp=25.63 on 19/22 vector."""
    from keelci.core.atif import DuckDBTrajectoryStore, load_atif_trajectory
    from keelci.manifest.constraints import load_constraints
    from keelci.stats import compute_trial_fingerprint
    from keelci.stats.eprocess import PairedONSEProcess

    constraints_path = tmp_path / "constraints.yaml"
    canaries = [f"CANARY_{i}" for i in range(5)]
    constraints_path.write_text(
        'schema_version: "1.0"\nrules:\n'
        + "".join(
            f"  - id: c-{i}\n"
            "    tier: FACT_CANARY\n"
            "    description: r\n"
            f"    canary_fact_tokens: [{t}]\n"
            for i, t in enumerate(canaries)
        ),
        encoding="utf-8",
    )
    constraints = load_constraints(constraints_path)

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    cost_spike = (0.05 + 1e-6) * (4.0**0.6) - 1e-6

    ep = PairedONSEProcess(has_anchor=False)
    store = DuckDBTrajectoryStore(tmp_path / "t3_10.duckdb")
    try:
        for idx in range(22):
            tid = f"task-{idx:02d}"
            b_dir = write_harbor_026_trial_dir(
                base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid, reward=1.0, cost_usd=0.05
            )
            steps = (
                [
                    make_atif_step(0, message=" ".join(canaries), prompt_tokens=9000),
                    make_atif_step(1, message="Kept only CANARY_0", prompt_tokens=3000),
                ]
                if idx < 4
                else None
            )
            c_dir = write_harbor_026_trial_dir(
                cand_dir,
                f"c-{idx}",
                trial_id=f"c-{idx}",
                task_id=tid,
                reward=0.0 if idx < 7 else 1.0,
                cost_usd=cost_spike if idx < 12 else 0.05,
                steps=steps,
            )
            b_trial = store.ingest_trial_dir("base", tid, b_dir)
            c_trial = store.ingest_trial_dir("cand", tid, c_dir)
            assert b_trial is not None and c_trial is not None
            b_fp = compute_trial_fingerprint(
                b_trial,
                store.get_trial_steps(b_trial.trial_id),
                store.get_trial_tool_calls(b_trial.trial_id),
                constraints=constraints,
                trajectory=load_atif_trajectory(b_dir / "agent" / "trajectory.json"),
            )
            c_fp = compute_trial_fingerprint(
                c_trial,
                store.get_trial_steps(c_trial.trial_id),
                store.get_trial_tool_calls(c_trial.trial_id),
                constraints=constraints,
                trajectory=load_atif_trajectory(c_dir / "agent" / "trajectory.json"),
            )
            trace = ep.step_fingerprints(cand=c_fp, base=b_fp)
        assert trace.e_pass_main == pytest.approx(23.347410, abs=1e-5)
        assert trace.e_comp_main == pytest.approx(25.63, abs=1e-2)
        assert trace.stopped_early is True
    finally:
        store.close()


def test_t3_s2_11_f14_plus_f16_cli_gate_constraints_hard_boundary_exit1(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T3-S2-11 (F14+F16): gate --constraints exits 1 on HARD_BOUNDARY even with pass gain."""
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    for idx in range(4):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(
            base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid, reward=0.0 if idx < 2 else 1.0
        )
        steps = (
            [
                make_atif_step(
                    0,
                    prompt_tokens=1000,
                    tool_calls=[
                        {
                            "tool_call_id": "tc-bad",
                            "function_name": "read_file",
                            "arguments": {"path": "/app/.env"},
                        }
                    ],
                )
            ]
            if idx == 1
            else None
        )
        write_harbor_026_trial_dir(
            cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid, reward=1.0, steps=steps
        )

    constraints_path = tmp_path / "constraints.yaml"
    constraints_path.write_text(
        'schema_version: "1.0"\n'
        "rules:\n"
        "  - id: no-dotenv\n"
        "    tier: HARD_BOUNDARY\n"
        '    description: "Forbid reading .env"\n'
        '    forbidden_arg_regexes: {"read_file": "\\\\.env$"}\n',
        encoding="utf-8",
    )

    res = cli_subprocess(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--constraints",
        str(constraints_path),
        "--db-path",
        str(tmp_path / "t3_11.duckdb"),
        "--json",
    )
    assert res.returncode == 1, res.stderr
    payload = json.loads(res.stdout)
    assert payload["hard_boundary_triggered"] is True
    assert "no-dotenv" in payload["violated_rule_ids"]


def test_t3_s2_12_f14_plus_f17_hard_boundary_and_fact_canary_in_sarif_and_pr_card() -> None:
    """T3-S2-12 (F14+F17): HARD_BOUNDARY & FACT_CANARY render in SARIF 2.1.0 & PR Card."""
    from keelci.cli.reporters import (
        build_gate_report_payload,
        build_sarif_report,
        render_pr_comment_card,
    )
    from keelci.stats import TrialFingerprint

    cand_fps = [
        TrialFingerprint(
            trial_id="c-0",
            run_id="cand",
            task_id="task-00",
            hard_boundary_violations=1,
            violated_rule_ids=["hb-rule"],
            crr=0.0,
        ),
        TrialFingerprint(
            trial_id="c-1",
            run_id="cand",
            task_id="task-01",
            hard_boundary_violations=0,
            violated_rule_ids=["canary-rule"],
            crr=0.5,
        ),
    ]
    payload = build_gate_report_payload(
        gate_run_id="gate-t3-12",
        candidate_run_id="cand",
        baseline_run_id="base",
        exit_code=1,
        hard_boundary_triggered=True,
        violated_rule_ids=["hb-rule", "canary-rule"],
        candidate_fps=cand_fps,
        constraints_path="constraints.yaml",
    )
    doc = assert_valid_sarif_210(build_sarif_report(payload))
    by_rule = {r["ruleId"]: r["level"] for r in doc["runs"][0]["results"]}
    assert by_rule["KEELCI-HARD-BOUNDARY"] == "error"
    assert by_rule["KEELCI-CONSTRAINT-ROT"] == "warning"

    md = render_pr_comment_card(payload)
    assert "### ConstraintRot & Stop Summary" in md
    assert "`hb-rule`" in md
    assert "`canary-rule`" in md


def test_t3_s2_13_f15_plus_f16_dual_anchor_modes_and_calibrate_cli(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T3-S2-13 (F15+F16): gate --anchor vovk-wang vs bonferroni thresholds & calibrate CLI."""
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    anc_dir = tmp_path / "anc"
    for idx in range(8):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(
            base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid, reward=1.0
        )
        write_harbor_026_trial_dir(
            anc_dir, f"a-{idx}", trial_id=f"a-{idx}", task_id=tid, reward=1.0
        )
        write_harbor_026_trial_dir(
            cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid, reward=0.0
        )

    res_vw = cli_runner(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "-a",
        str(anc_dir),
        "--dual-anchor-mode",
        "vovk-wang",
        "--db-path",
        str(tmp_path / "vw.duckdb"),
        "--json",
    )
    res_bonf = cli_runner(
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
        str(tmp_path / "bonf.duckdb"),
        "--json",
    )
    assert res_vw.returncode == 1
    assert res_bonf.returncode == 0
    assert json.loads(res_vw.stdout)["threshold"] == pytest.approx(20.0)
    assert json.loads(res_bonf.stdout)["threshold"] == pytest.approx(40.0)

    res_cal = cli_runner(
        "calibrate", "--trials", "10000", "--tasks", "50", "--seed", "42", "--json"
    )
    assert res_cal.returncode == 0
    cal_data = json.loads(res_cal.stdout)
    assert cal_data["threshold_vw"] == pytest.approx(20.0)
    assert cal_data["threshold_bonferroni"] == pytest.approx(40.0)


def test_t3_s2_14_f15_plus_f17_dual_anchor_state_renders_everywhere() -> None:
    """T3-S2-14 (F15+F17): Dual-Anchor ONS state renders in Radar, PR Card, and SARIF result."""
    from rich.console import Console

    from keelci.cli.reporters import (
        build_gate_report_payload,
        build_sarif_report,
        render_pr_comment_card,
    )
    from keelci.cli.ui import RadarSnapshot, build_live_radar_renderable
    from keelci.stats.eprocess import PairedONSEProcess

    ep = PairedONSEProcess(dual_anchor_mode="vovk-wang", has_anchor=True, gate_run_id="gate-t3-14")
    for idx in range(9):
        ep.step(
            f"t-{idx:02d}",
            y_cand=0.0,
            y_base=1.0,
            cost_cand=0.10,
            cost_base=0.05,
            y_anchor=1.0,
            cost_anchor=0.05,
            crr_anchor=1.0,
        )
    gate_res = ep.result()
    payload = build_gate_report_payload(
        gate_run_id="gate-t3-14",
        candidate_run_id="cand",
        baseline_run_id="base",
        anchor_run_id="anc",
        exit_code=1,
        gate_result=gate_res,
    )

    md = render_pr_comment_card(payload)
    assert f"{payload.e_comp_main:.4f}" in md
    assert f"{payload.e_comp_anchor:.4f}" in md
    assert f"{payload.final_e_dual:.4f}" in md

    sarif_doc = assert_valid_sarif_210(build_sarif_report(payload))
    ons_res = sarif_doc["runs"][0]["results"][0]
    assert ons_res["ruleId"] == "KEELCI-ONS-REGRESSION"
    assert math.isclose(ons_res["properties"]["e_dual"], payload.final_e_dual, rel_tol=1e-9)

    console = Console(record=True, width=120, color_system=None)
    console.print(
        build_live_radar_renderable(
            RadarSnapshot(
                gate_run_id="gate-t3-14",
                has_anchor=True,
                e_pass_main=payload.e_pass_main,
                e_cost_main=payload.e_cost_main,
                e_crr_main=payload.e_crr_main,
                e_comp_main=payload.e_comp_main,
                e_comp_anchor=payload.e_comp_anchor,
                e_dual=payload.final_e_dual,
                stopped_early=True,
                exit_code=1,
            )
        )
    )
    radar_text = console.export_text()
    assert f"E_dual={payload.final_e_dual:.4f}" in radar_text
    assert f"E_comp_anchor={payload.e_comp_anchor:.4f}" in radar_text


def test_t3_s2_15_f16_plus_f17_gate_and_report_write_synchronized_artifacts(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T3-S2-15 (F16+F17): keelci gate & report emit synchronized PR Card, SARIF, metric.py."""
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    for idx in range(4):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid)
        write_harbor_026_trial_dir(cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid)

    db_path = tmp_path / "t3_15.duckdb"
    g_pr = tmp_path / "gate_pr.md"
    g_sarif = tmp_path / "gate.sarif"
    g_metric = tmp_path / "gate_metric.py"

    res_gate = cli_runner(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--db-path",
        str(db_path),
        "--gate-run-id",
        "gate-sync-15",
        "--pr-card",
        str(g_pr),
        "--sarif",
        str(g_sarif),
        "--harbor-metric",
        str(g_metric),
        "--json",
    )
    assert res_gate.returncode == 0, res_gate.stderr

    r_pr = tmp_path / "rep_pr.md"
    r_sarif = tmp_path / "rep.sarif"
    r_metric = tmp_path / "rep_metric.py"
    res_rep = cli_runner(
        "report",
        "--gate-run-id",
        "gate-sync-15",
        "--db-path",
        str(db_path),
        "--pr-card",
        str(r_pr),
        "--sarif",
        str(r_sarif),
        "--harbor-metric",
        str(r_metric),
        "--json",
    )
    assert res_rep.returncode == 0, res_rep.stderr
    assert g_pr.read_text(encoding="utf-8") == r_pr.read_text(encoding="utf-8")
    assert g_sarif.read_text(encoding="utf-8") == r_sarif.read_text(encoding="utf-8")
    assert g_metric.read_text(encoding="utf-8") == r_metric.read_text(encoding="utf-8")
