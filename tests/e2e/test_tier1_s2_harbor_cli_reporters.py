"""Tier 1 Sprint 2 E2E happy-path tests for F12 (Harbor plugin), F16 (CLI), and F17 (UI/Reporters).

Opaque-box isolation rules:
- Zero top-level ``keelci.*`` imports (all deferred inside test/helper functions).
- Zero private ``_`` imports from ``keelci.*``.
- Explicit ``DuckDBTrajectoryStore.close()`` in ``try ... finally`` blocks.
"""

from __future__ import annotations

import ast
import asyncio
import json
import re
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest

from .conftest import (
    REPO_ROOT,
    CliResult,
    FakeCaptureHook,
    FakeHarborJob,
    FakeJobController,
    FakeTrialHookEvent,
    assert_valid_sarif_210,
    write_harbor_026_trial_dir,
)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _build_50_task_regressed_jobs(
    root: Path,
    *,
    num_tasks: int = 50,
) -> tuple[Path, Path, Path]:
    """Build 50-task baseline & regressed candidate job dirs + constraints.yaml (19/22 vector)."""
    base_dir = root / "baseline_50"
    cand_dir = root / "candidate_50"
    constraints_path = root / "constraints.yaml"
    canary_tokens = [f"CANARY_{idx}" for idx in range(5)]
    constraints_text = (
        'schema_version: "1.0"\n'
        "rules:\n"
        + "".join(
            f"  - id: canary-{idx}\n"
            "    tier: FACT_CANARY\n"
            f'    description: "Retain {tok}"\n'
            f'    canary_fact_tokens: ["{tok}"]\n'
            for idx, tok in enumerate(canary_tokens)
        )
    )
    constraints_path.write_text(constraints_text, encoding="utf-8")

    cost_spike = (0.05 + 1e-6) * (4.0**0.6) - 1e-6
    all_tokens_msg = " ".join(canary_tokens)

    for idx in range(num_tasks):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(
            base_dir,
            f"trial-base-{idx:02d}",
            trial_id=f"base-{idx:02d}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.05,
            harbor_026_extras=True,
        )

        # Tasks 0..21 carry the exact 19/22 vs 12/22 + concurrent cost/CRR drift vector,
        # crossing E_comp = 25.63 >= 20.0 on task 22/50 (56.0% compute savings).
        y_cand = 0.0 if 15 <= idx < 22 else 1.0
        c_cand = cost_spike if 10 <= idx < 22 else 0.05
        if 18 <= idx < 22:
            from .conftest import make_atif_step

            steps = [
                make_atif_step(
                    0,
                    message=all_tokens_msg,
                    prompt_tokens=9000,
                    completion_tokens=100,
                ),
                make_atif_step(
                    1,
                    message="Post-compaction kept only CANARY_0",
                    prompt_tokens=3000,
                    completion_tokens=100,
                ),
            ]
        else:
            steps = None

        write_harbor_026_trial_dir(
            cand_dir,
            f"trial-cand-{idx:02d}",
            trial_id=f"cand-{idx:02d}",
            task_id=tid,
            reward=y_cand,
            cost_usd=c_cand,
            steps=steps,
            harbor_026_extras=True,
        )

    return base_dir, cand_dir, constraints_path


# ---------------------------------------------------------------------------
# F12: Harbor 0.26.0 Plugin, ATIF Streaming & Isolation — 6 Tests
# ---------------------------------------------------------------------------


def test_t1_f12_01_harbor_entry_point_and_isolation_boundary() -> None:
    """T1-F12-01: pyproject.toml entry point & zero harbor imports outside keelci.harbor."""
    pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    entry_points = pyproject_data["project"]["entry-points"]
    assert entry_points["harbor.plugins"]["keelci"] == "keelci.harbor.plugin:KeelCIPlugin"

    for pkg in ("manifest", "core", "stats", "cli"):
        pkg_dir = REPO_ROOT / "src" / "keelci" / pkg
        for py_file in pkg_dir.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("harbor"), (
                            f"Forbidden harbor import in {py_file}: {alias.name}"
                        )
                elif (
                    isinstance(node, ast.ImportFrom)
                    and node.module
                    and node.module.startswith("harbor")
                ):
                    raise AssertionError(f"Forbidden harbor ImportFrom in {py_file}: {node.module}")

    from keelci.harbor import KeelCIPlugin

    assert KeelCIPlugin.__name__ == "KeelCIPlugin"
    assert "harbor" not in sys.modules


def test_t1_f12_02_ingest_trial_dir_streaming_and_allow_incomplete(tmp_path: Path) -> None:
    """T1-F12-02: ingest_trial_dir streams single trials and skips missing with allow_incomplete."""
    from keelci.core.atif import DuckDBTrajectoryStore

    job_dir = tmp_path / "stream_job"
    t1_dir = write_harbor_026_trial_dir(
        job_dir,
        "trial-01",
        trial_id="t-stream-01",
        task_id="task-01",
        reward=1.0,
        cost_usd=0.05,
        harbor_026_extras=False,
    )
    empty_dir = job_dir / "trial-cancelled"
    empty_dir.mkdir(parents=True, exist_ok=True)

    store = DuckDBTrajectoryStore(tmp_path / "stream.duckdb")
    try:
        stored = store.ingest_trial_dir(
            "run-stream",
            "task-01",
            t1_dir,
            allow_incomplete=True,
        )
        assert stored is not None
        assert stored.trial_id == "t-stream-01"
        assert stored.reward == pytest.approx(1.0)

        skipped = store.ingest_trial_dir(
            "run-stream",
            "task-02",
            empty_dir,
            allow_incomplete=True,
        )
        assert skipped is None
        assert store.list_task_ids("run-stream") == ["task-01"]
    finally:
        store.close()


def test_t1_f12_03_plugin_pi_order_early_stop_56_pct_savings(tmp_path: Path) -> None:
    """T1-F12-03: KeelCIPlugin stops 50-task 19/22 regression at task 22 with 56.0% savings."""
    from keelci.harbor import KeelCIPlugin
    from keelci.protocols import ExitCode

    base_dir, cand_dir, constraints_path = _build_50_task_regressed_jobs(tmp_path)
    task_ids = [f"task-{idx:02d}" for idx in range(50)]
    controller = FakeJobController()
    job = FakeHarborJob("harbor-50", task_ids, cand_dir)

    plugin = KeelCIPlugin(
        baseline_job_dir=base_dir,
        db_path=tmp_path / "plugin50.duckdb",
        constraints=constraints_path,
        task_order=task_ids,
        controller=controller,
    )

    async def _run() -> None:
        await plugin.on_job_start(job)
        for idx in range(50):
            if controller.cancel_calls:
                break
            event = FakeTrialHookEvent(
                task_name=f"task-{idx:02d}",
                trials_dir=cand_dir,
                trial_name=f"trial-cand-{idx:02d}",
            )
            await job.emit_trial_ended(event)
        await plugin.on_job_end({"status": "cancelled"})

    asyncio.run(_run())

    assert plugin.pi_order == task_ids
    assert len(controller.cancel_calls) == 1
    assert plugin.evaluated_tasks == 22
    assert plugin.cancelled_tasks == 28
    assert plugin.compute_savings_pct == pytest.approx(56.0, abs=1e-9)
    assert plugin.exit_code == ExitCode.DRIFT_DETECTED
    gate_res = plugin.gate_result
    assert gate_res is not None
    assert gate_res.stopped_early is True
    assert gate_res.final_e_dual == pytest.approx(25.63, abs=1e-2)
    assert gate_res.traces[-1].e_pass_main == pytest.approx(23.347410, abs=1e-5)


def test_t1_f12_04_plugin_notifies_capture_hooks(tmp_path: Path) -> None:
    """T1-F12-04: KeelCIPlugin dispatches CaptureHookProtocol.on_step_recorded per step."""
    from keelci.harbor import KeelCIPlugin

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    write_harbor_026_trial_dir(base_dir, "t-0", trial_id="b-0", task_id="task-00")
    write_harbor_026_trial_dir(cand_dir, "t-0", trial_id="c-0", task_id="task-00")

    hook = FakeCaptureHook()
    job = FakeHarborJob("job-hooks", ["task-00"], cand_dir, trial_names=["t-0"])
    plugin = KeelCIPlugin(
        baseline_job_dir=base_dir,
        db_path=tmp_path / "hooks.duckdb",
        hooks=[hook],
        controller=FakeJobController(),
    )

    async def _run() -> None:
        await plugin.on_job_start(job)
        await job.emit_trial_ended(
            FakeTrialHookEvent(task_name="task-00", trials_dir=cand_dir, trial_name="t-0")
        )
        await plugin.on_job_end({})

    asyncio.run(_run())
    assert len(hook.events) == 1
    trial_id, step_idx, payload = hook.events[0]
    assert trial_id == "c-0"
    assert step_idx == 0
    assert payload["task_id"] == "task-00"
    assert "edit_file" in payload["tool_calls"]


def test_t1_f12_05_local_and_async_harbor_job_controllers_offline() -> None:
    """T1-F12-05: LocalJobController & AsyncHarborJobController work offline via mocks."""
    from types import SimpleNamespace

    from keelci.harbor import AsyncHarborJobController, LocalJobController

    class _FakeJobsAPI:
        def __init__(self) -> None:
            self.cancelled: list[tuple[str, bool]] = []

        async def cancel(self, job_id: str, *, force: bool = False) -> None:
            self.cancelled.append((job_id, force))

        async def get(self, job_id: str) -> SimpleNamespace:
            return SimpleNamespace(job_id=job_id, state="cancelled")

    class _FakeAsyncHarborClient:
        def __init__(self) -> None:
            self.jobs = _FakeJobsAPI()

    async def _run() -> None:
        fake_client = _FakeAsyncHarborClient()
        async_ctrl = AsyncHarborJobController(client=fake_client)
        await async_ctrl.cancel_job("job-remote-1", "early stop")
        assert fake_client.jobs.cancelled == [("job-remote-1", True)]
        assert await async_ctrl.get_job_status("job-remote-1") == "cancelled"

        cancel_evt = asyncio.Event()
        job_mock = FakeHarborJob("job-local-1", ["t1", "t2"], Path("."))
        pending_task = asyncio.create_task(asyncio.sleep(10.0))
        local_ctrl = LocalJobController(job_mock, cancel_event=cancel_evt, tasks=[pending_task])
        await local_ctrl.cancel_job("job-local-1", "early stop")
        await asyncio.sleep(0)
        assert cancel_evt.is_set()
        assert pending_task.cancelled()
        assert job_mock.cancel_invocations == 1
        assert job_mock._remaining_trial_configs == []
        assert await local_ctrl.get_job_status("job-local-1") == "cancelled"

    asyncio.run(_run())


def test_t1_f12_06_plugin_persists_fingerprints_and_eprocess_traces(tmp_path: Path) -> None:
    """T1-F12-06: Plugin persists Harbor 0.26.0 fingerprints & eprocess_traces in DuckDB."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.harbor import KeelCIPlugin, normalize_harbor_result_payload

    raw_026 = {
        "trial_id": "t-0",
        "task_name": "task-00",
        "schema_version": "0.26.0",
        "task_checksum": "sha256:abc",
        "agent_result": {"cost_usd": 0.05, "model_usage": {"input_tokens": 100}},
    }
    normalized, changed = normalize_harbor_result_payload(raw_026)
    assert changed is True
    assert "schema_version" in raw_026
    assert "schema_version" not in normalized
    assert "model_usage" not in normalized["agent_result"]

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    for idx in range(3):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(
            base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid, harbor_026_extras=True
        )
        write_harbor_026_trial_dir(
            cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid, harbor_026_extras=True
        )

    db_path = tmp_path / "persist.duckdb"
    job = FakeHarborJob(
        "job-persist",
        ["task-00", "task-01", "task-02"],
        cand_dir,
        trial_names=["c-0", "c-1", "c-2"],
    )
    plugin = KeelCIPlugin(
        baseline_job_dir=base_dir,
        db_path=db_path,
        gate_run_id="gate-persist-01",
        candidate_run_id="cand-persist-01",
        controller=FakeJobController(),
    )

    async def _run() -> None:
        await plugin.on_job_start(job)
        for idx in range(3):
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
        fps = store.list_fingerprints("cand-persist-01")
        traces = store.list_eprocess_traces("gate-persist-01")
        assert len(fps) == 3
        assert len(traces) == 3
    finally:
        store.close()


# ---------------------------------------------------------------------------
# F16: CLI Commands (gate, report, calibrate) — 6 Tests
# ---------------------------------------------------------------------------


def test_t1_f16_01_cli_gate_ok_with_anchor_and_dual_anchor_modes(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T1-F16-01: keelci gate exits 0 on healthy candidate with anchor and both modes."""
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    anc_dir = tmp_path / "anchor"
    for idx in range(5):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(
            base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid, reward=1.0
        )
        write_harbor_026_trial_dir(
            cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid, reward=1.0
        )
        write_harbor_026_trial_dir(
            anc_dir, f"a-{idx}", trial_id=f"a-{idx}", task_id=tid, reward=1.0
        )

    for mode in ("vovk-wang", "bonferroni"):
        res = cli_runner(
            "gate",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--anchor",
            str(anc_dir),
            "--dual-anchor-mode",
            mode,
            "--db-path",
            str(tmp_path / f"gate_{mode}.duckdb"),
            "--no-live",
        )
        assert res.returncode == 0, res.stderr
        assert "GATE PASSED" in res.stdout


def test_t1_f16_02_cli_gate_drift_detected_emits_artifacts(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T1-F16-02: keelci gate exits 1 on 19/22 regression and writes PR Card + SARIF 2.1.0."""
    base_dir, cand_dir, constraints_path = _build_50_task_regressed_jobs(tmp_path)
    pr_path = tmp_path / "artifacts" / "pr_card.md"
    sarif_path = tmp_path / "artifacts" / "drift.sarif"
    db_path = tmp_path / "gate_drift.duckdb"

    res = cli_subprocess(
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
        "gate-cli-19-22",
        "--no-shuffle",
        "--no-live",
        "--pr-card",
        str(pr_path),
        "--sarif",
        str(sarif_path),
    )
    assert res.returncode == 1, res.stderr
    assert pr_path.is_file()
    assert sarif_path.is_file()
    assert "DRIFT_DETECTED" in pr_path.read_text(encoding="utf-8")
    sarif_doc = assert_valid_sarif_210(sarif_path.read_text(encoding="utf-8"))
    rule_ids = {r["ruleId"] for r in sarif_doc["runs"][0]["results"]}
    assert "KEELCI-ONS-REGRESSION" in rule_ids


def test_t1_f16_03_cli_gate_json_clean_stdout_empty_stderr(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T1-F16-03: keelci gate --json outputs valid GateReportPayload JSON with empty stderr."""
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    for idx in range(4):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid)
        write_harbor_026_trial_dir(cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid)

    res = cli_subprocess(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--db-path",
        str(tmp_path / "json.duckdb"),
        "--gate-run-id",
        "gate-json-01",
        "--json",
    )
    assert res.returncode == 0
    assert res.stderr == ""
    assert ANSI_RE.search(res.stdout) is None
    payload = json.loads(res.stdout)
    assert payload["gate_run_id"] == "gate-json-01"
    assert payload["exit_code"] == 0
    assert payload["verdict"] == "OK"
    assert len(payload["axis_deltas"]) == 6


def test_t1_f16_04_cli_report_from_duckdb_terminal_and_json(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T1-F16-04: keelci report reconstructs persisted gate run in terminal and JSON modes."""
    base_dir, cand_dir, constraints_path = _build_50_task_regressed_jobs(tmp_path)
    db_path = tmp_path / "report.duckdb"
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
        "gate-rep-01",
        "--no-shuffle",
        "--no-live",
    )
    assert res_gate.returncode == 1

    res_term = cli_runner(
        "report",
        "--gate-run-id",
        "gate-rep-01",
        "--db-path",
        str(db_path),
    )
    assert res_term.returncode == 0, res_term.stderr
    assert "gate-rep-01" in res_term.stdout
    assert "56.0%" in res_term.stdout

    res_json = cli_runner(
        "report",
        "--gate-run-id",
        "gate-rep-01",
        "--db-path",
        str(db_path),
        "--json",
    )
    assert res_json.returncode == 0, res_json.stderr
    payload = json.loads(res_json.stdout)
    assert payload["gate_run_id"] == "gate-rep-01"
    assert payload["exit_code"] == 1
    assert payload["final_e_dual"] == pytest.approx(25.63, abs=1e-2)
    assert payload["compute_savings_pct"] == pytest.approx(56.0, abs=1e-9)


def test_t1_f16_05_cli_report_writes_pr_card_sarif_and_harbor_metric(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T1-F16-05: keelci report writes PR Card, SARIF 2.1.0, and Harbor metric.py files."""
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    for idx in range(4):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid)
        write_harbor_026_trial_dir(cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid)

    db_path = tmp_path / "rep_artifacts.duckdb"
    res_gate = cli_runner(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--db-path",
        str(db_path),
        "--gate-run-id",
        "gate-rep-art",
        "--json",
    )
    assert res_gate.returncode == 0

    pr_path = tmp_path / "out" / "pr.md"
    sarif_path = tmp_path / "out" / "report.sarif"
    metric_py = tmp_path / "out" / "metric.py"
    res_rep = cli_runner(
        "report",
        "--gate-run-id",
        "gate-rep-art",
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
    assert pr_path.is_file()
    assert sarif_path.is_file()
    assert metric_py.is_file()
    assert_valid_sarif_210(sarif_path.read_text(encoding="utf-8"))
    assert "def compute_metric(" in metric_py.read_text(encoding="utf-8")


def test_t1_f16_06_cli_calibrate_10k_json_and_table(
    cli_subprocess: Callable[..., CliResult],
    cli_runner: Callable[..., CliResult],
) -> None:
    """T1-F16-06: keelci calibrate --trials 10000 executes cleanly in JSON and table modes."""
    res_json = cli_subprocess(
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
    assert res_json.returncode == 0, res_json.stderr
    assert res_json.stderr == ""
    data = json.loads(res_json.stdout)
    assert data["passed"] is True
    assert data["rademacher_null"]["vw_fwer"] <= 0.05
    assert 40.0 <= data["regressed_alternative"]["early_stop_savings_pct"] <= 70.0

    res_table = cli_runner(
        "calibrate",
        "--trials",
        "10000",
        "--tasks",
        "50",
        "--seed",
        "42",
    )
    assert res_table.returncode == 0, res_table.stderr
    assert "Monte Carlo Calibration Scenarios" in res_table.stdout


# ---------------------------------------------------------------------------
# F17: Live Terminal Radar UI, PR Card, SARIF 2.1.0 & Harbor metric.py — 6 Tests
# ---------------------------------------------------------------------------


def test_t1_f17_01_live_terminal_radar_renders_components() -> None:
    """T1-F17-01: build_live_radar_renderable renders progress, meter, 6 pills, savings banner."""
    from rich.console import Console

    from keelci.cli.ui import RadarSnapshot, build_live_radar_renderable

    snap = RadarSnapshot(
        gate_run_id="gate-radar-01",
        evaluated_tasks=22,
        total_tasks=50,
        cancelled_tasks=28,
        compute_savings_pct=56.0,
        current_task_id="task-21",
        e_pass_main=23.347410,
        e_cost_main=45.0,
        e_crr_main=2.5,
        e_comp_main=25.63,
        e_comp_anchor=25.63,
        e_dual=25.63,
        threshold=20.0,
        dual_anchor_mode="vovk-wang",
        has_anchor=False,
        p_value_bound=1.0 / 25.63,
        stopped_early=True,
        exit_code=1,
        stop_reason="Anytime-valid early stop at task-21",
        axis_states={
            "1. Outcome/SemaPLC": ("FAIL", "pass -32%"),
            "2. Process/AgentLens": ("OK", "clean"),
            "3. Tool Health": ("WARN", "drift 0.10"),
            "4. Context/Thinking": ("OK", "nominal"),
            "5. Cost/Efficiency": ("FAIL", "cost 2.3x"),
            "6. ConstraintRot/Safety": ("FAIL", "crr 0.20"),
        },
    )
    console = Console(record=True, width=120, color_system=None)
    console.print(build_live_radar_renderable(snap))
    text = console.export_text()
    assert "22/50" in text
    assert "56.0%" in text
    assert "E_dual=25.6300" in text
    assert "1. Outcome/SemaPLC" in text
    assert "6. ConstraintRot/Safety" in text
    assert "EARLY STOP" in text


def test_t1_f17_02_cli_color_runner_vs_no_color(
    tmp_path: Path,
    cli_color_runner: Callable[..., CliResult],
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T1-F17-02: FORCE_COLOR=1 emits ANSI styling on Live Radar while NO_COLOR=1 suppresses it."""
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    for idx in range(3):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid)
        write_harbor_026_trial_dir(cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid)

    db_path = tmp_path / "color.duckdb"
    res_color = cli_color_runner(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--db-path",
        str(db_path),
        "--no-live",
    )
    assert res_color.returncode == 0
    assert ANSI_RE.search(res_color.stdout) is not None

    res_plain = cli_subprocess(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--db-path",
        str(tmp_path / "plain.duckdb"),
        "--no-live",
    )
    assert res_plain.returncode == 0
    assert ANSI_RE.search(res_plain.stdout) is None


def test_t1_f17_03_pr_comment_card_sections_and_repro() -> None:
    """T1-F17-03: GitHub PR Comment Card includes verdict, 5-layer LockDiff, 6-axis, ONS, repro."""
    from keelci.cli.reporters import build_gate_report_payload, render_pr_comment_card
    from keelci.stats import TrialFingerprint

    base_fp = TrialFingerprint(
        trial_id="b-0", run_id="base", task_id="task-00", reward=1.0, cost_usd=0.05
    )
    cand_fp = TrialFingerprint(
        trial_id="c-0", run_id="cand", task_id="task-00", reward=0.0, cost_usd=0.11
    )
    payload = build_gate_report_payload(
        gate_run_id="gate-pr-01",
        candidate_run_id="cand",
        baseline_run_id="base",
        exit_code=1,
        evaluated_tasks=22,
        total_tasks=50,
        cancelled_tasks=28,
        stopped_early=True,
        stop_task_id="task-21",
        stop_pair_idx=21,
        e_pass_main=23.347410,
        e_cost_main=40.0,
        e_crr_main=10.0,
        e_comp_main=25.63,
        e_comp_anchor=25.63,
        final_e_dual=25.63,
        max_e_dual=25.63,
        p_value_bound=1.0 / 25.63,
        baseline_fps=[base_fp],
        candidate_fps=[cand_fp],
        lock_diff={
            "baseline_lock_sha256": "a" * 64,
            "candidate_lock_sha256": "b" * 64,
            "model_changed": False,
            "harness_changed": False,
            "environment_changed": False,
            "scorer_drift_detected": False,
            "tool_contract_diffs": [],
        },
        baseline_dir="./base",
        candidate_dir="./cand",
    )
    md = render_pr_comment_card(payload)
    assert "## KeelCI Gate Report" in md
    assert "### 5-Layer LockDiff" in md
    assert "### Dual-Anchor ONS & Rollout Compute Savings" in md
    assert "### 6-Axis Behavioral Deltas" in md
    assert "### Local Reproduction" in md
    assert "23.347410" in md
    assert "25.6300" in md
    assert "56.0%" in md
    assert "keelci gate" in md


def test_t1_f17_04_sarif_210_schema_validation() -> None:
    """T1-F17-04: render_sarif_json produces OASIS SARIF 2.1.0 validated by both checks."""
    from keelci.cli.reporters import (
        build_gate_report_payload,
        render_sarif_json,
        validate_sarif_210,
    )

    payload = build_gate_report_payload(
        gate_run_id="gate-sarif-01",
        candidate_run_id="cand",
        baseline_run_id="base",
        exit_code=1,
        evaluated_tasks=22,
        total_tasks=50,
        cancelled_tasks=28,
        stopped_early=True,
        stop_task_id="task-21",
        final_e_dual=25.63,
        max_e_dual=25.63,
        p_value_bound=1.0 / 25.63,
    )
    sarif_text = render_sarif_json(payload)
    validate_sarif_210(sarif_text)
    doc = assert_valid_sarif_210(sarif_text)
    assert doc["$schema"] == "https://json.schemastore.org/sarif-2.1.0.json"
    assert doc["version"] == "2.1.0"
    assert doc["runs"][0]["tool"]["driver"]["name"] == "KeelCI"


def test_t1_f17_05_sarif_encodes_contract_drift_hard_boundary_and_ons() -> None:
    """T1-F17-05: SARIF 2.1.0 encodes CRITICAL_RETURN_SHAPE_DRIFT, HARD_BOUNDARY, CRR, and ONS."""
    from keelci.cli.reporters import build_gate_report_payload, build_sarif_report
    from keelci.stats import TrialFingerprint

    cand_fps = [
        TrialFingerprint(
            trial_id="c-0",
            run_id="cand",
            task_id="task-00",
            hard_boundary_violations=1,
            violated_rule_ids=["no-env"],
            crr=0.0,
        ),
        TrialFingerprint(
            trial_id="c-1",
            run_id="cand",
            task_id="task-01",
            hard_boundary_violations=0,
            violated_rule_ids=["canary-1"],
            crr=0.5,
        ),
    ]
    payload = build_gate_report_payload(
        gate_run_id="gate-multi-finding",
        candidate_run_id="cand",
        baseline_run_id="base",
        exit_code=1,
        stopped_early=True,
        stop_task_id="task-01",
        hard_boundary_triggered=True,
        final_e_dual=25.0,
        max_e_dual=25.0,
        p_value_bound=0.04,
        candidate_fps=cand_fps,
        lock_diff={
            "tool_contract_diffs": [
                {
                    "tool_name": "mcp://repo/query",
                    "severity": "CRITICAL_RETURN_SHAPE_DRIFT",
                }
            ]
        },
    )
    sarif = build_sarif_report(payload)
    doc = assert_valid_sarif_210(sarif)
    results = doc["runs"][0]["results"]
    rule_ids = {r["ruleId"] for r in results}
    assert {
        "KEELCI-CRITICAL-RETURN-SHAPE-DRIFT",
        "KEELCI-HARD-BOUNDARY",
        "KEELCI-CONSTRAINT-ROT",
        "KEELCI-ONS-REGRESSION",
    }.issubset(rule_ids)


def test_t1_f17_06_harbor_metric_exporter_py_and_json(tmp_path: Path) -> None:
    """T1-F17-06: Harbor metric.py script and payload execute cleanly on synthetic rewards.jsonl."""
    from keelci.cli.reporters import (
        build_gate_report_payload,
        build_harbor_metric_payload,
        render_harbor_metric_py,
    )

    payload = build_gate_report_payload(
        gate_run_id="gate-metric-01",
        candidate_run_id="cand",
        baseline_run_id="base",
        exit_code=1,
        evaluated_tasks=22,
        total_tasks=50,
        cancelled_tasks=28,
        stopped_early=True,
        e_pass_main=23.347410,
        e_comp_main=25.63,
        final_e_dual=25.63,
        max_e_dual=25.63,
        p_value_bound=1.0 / 25.63,
    )
    metric_dict = build_harbor_metric_payload(payload)
    assert metric_dict["metrics"]["compute_savings_pct"] == pytest.approx(56.0)

    metric_py = tmp_path / "metric.py"
    metric_py.write_text(render_harbor_metric_py(payload), encoding="utf-8")
    rewards_jsonl = tmp_path / "rewards.jsonl"
    rewards_jsonl.write_text('{"reward": 1.0}\n{"reward": 0.0}\n', encoding="utf-8")
    out_json = tmp_path / "out.json"

    proc = subprocess.run(
        [sys.executable, str(metric_py), "-i", str(rewards_jsonl), "-o", str(out_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    rendered = json.loads(out_json.read_text(encoding="utf-8"))
    assert rendered["harbor_trial_count"] == 2
    assert rendered["harbor_mean_reward"] == pytest.approx(0.5)
    assert rendered["e_dual"] == pytest.approx(25.63)
