"""Tier 2 Sprint 2 E2E boundary, corner & negative tests for F12, F16, and F17.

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


# ---------------------------------------------------------------------------
# F12: Harbor Plugin Boundaries — 6 Tests
# ---------------------------------------------------------------------------


def test_t2_f12_01_out_of_order_completion_matches_in_order_pi_trace(tmp_path: Path) -> None:
    """T2-F12-01: Out-of-order concurrent trial completions produce identical pi-order traces."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.harbor import KeelCIPlugin

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    task_ids = [f"task-{idx:02d}" for idx in range(8)]
    for idx, tid in enumerate(task_ids):
        write_harbor_026_trial_dir(base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid)
        write_harbor_026_trial_dir(
            cand_dir,
            f"c-{idx}",
            trial_id=f"c-{idx}",
            task_id=tid,
            reward=0.0 if idx in (1, 3, 5) else 1.0,
            cost_usd=0.09 if idx % 2 == 0 else 0.05,
        )

    db_in = tmp_path / "in_order.duckdb"
    db_out = tmp_path / "out_of_order.duckdb"

    async def _run_order(order_indices: list[int], db_path: Path, gate_id: str) -> None:
        job = FakeHarborJob(
            f"job-{gate_id}",
            task_ids,
            cand_dir,
            trial_names=[f"c-{i}" for i in range(8)],
        )
        plugin = KeelCIPlugin(
            baseline_job_dir=base_dir,
            db_path=db_path,
            gate_run_id=gate_id,
            task_order=task_ids,
            controller=FakeJobController(),
        )
        await plugin.on_job_start(job)
        await asyncio.gather(
            *(
                job.emit_trial_ended(
                    FakeTrialHookEvent(
                        task_name=f"task-{idx:02d}",
                        trials_dir=cand_dir,
                        trial_name=f"c-{idx}",
                    )
                )
                for idx in order_indices
            )
        )
        await plugin.on_job_end({})

    asyncio.run(_run_order(list(range(8)), db_in, "gate-seq"))
    asyncio.run(_run_order(list(reversed(range(8))), db_out, "gate-rev"))

    s1 = DuckDBTrajectoryStore(db_in)
    s2 = DuckDBTrajectoryStore(db_out)
    try:
        t1 = s1.list_eprocess_traces("gate-seq")
        t2 = s2.list_eprocess_traces("gate-rev")
        assert len(t1) == len(t2) == 8
        for r1, r2 in zip(t1, t2, strict=True):
            assert r1["task_id"] == r2["task_id"]
            assert r1["e_pass_main"] == pytest.approx(r2["e_pass_main"], abs=1e-12)
            assert r1["e_cost_main"] == pytest.approx(r2["e_cost_main"], abs=1e-12)
            assert r1["e_dual"] == pytest.approx(r2["e_dual"], abs=1e-12)
    finally:
        s1.close()
        s2.close()


def test_t2_f12_02_infra_errors_map_to_exit5_never_exit1(tmp_path: Path) -> None:
    """T2-F12-02: OOM/Docker crashes, missing harbor, & cancel error map to ExitCode 5."""
    from keelci.harbor import (
        AsyncHarborJobController,
        HarborDependencyError,
        KeelCIPlugin,
    )
    from keelci.protocols import ExitCode

    # Part A: HarborDependencyError when harbor package absent and no client injected.
    async_ctrl = AsyncHarborJobController()
    with pytest.raises(HarborDependencyError):
        asyncio.run(async_ctrl.cancel_job("job-missing", "test"))

    # Part B: SandboxLikelyOutOfMemoryError with write_trajectory=False -> ExitCode.INFRA_ERROR.
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    for idx in range(3):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid)
        if idx == 1:
            write_harbor_026_trial_dir(
                cand_dir,
                f"c-{idx}",
                trial_id=f"c-{idx}",
                task_id=tid,
                reward=None,
                status="error",
                exception_info={
                    "exception_type": "SandboxLikelyOutOfMemoryError",
                    "exception_message": "CUDA out of memory on RTX 5090",
                },
                write_trajectory=False,
            )
        else:
            write_harbor_026_trial_dir(cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid)

    job = FakeHarborJob(
        "job-oom",
        ["task-00", "task-01", "task-02"],
        cand_dir,
        trial_names=["c-0", "c-1", "c-2"],
    )
    plugin_oom = KeelCIPlugin(
        baseline_job_dir=base_dir,
        db_path=tmp_path / "oom.duckdb",
        controller=FakeJobController(),
    )

    async def _run_oom() -> None:
        await plugin_oom.on_job_start(job)
        await job.emit_trial_ended(
            FakeTrialHookEvent(task_name="task-01", trials_dir=cand_dir, trial_name="c-1")
        )
        await plugin_oom.on_job_end({})

    asyncio.run(_run_oom())
    assert plugin_oom.exit_code == ExitCode.INFRA_ERROR
    assert plugin_oom.exit_code != ExitCode.DRIFT_DETECTED

    # Part C: Controller failure during cancel_job latches INFRA_ERROR (5).
    cand_hb = tmp_path / "cand_hb"
    write_harbor_026_trial_dir(
        cand_hb,
        "c-0",
        trial_id="c-hb-0",
        task_id="task-00",
        steps=[
            make_atif_step(
                0,
                prompt_tokens=1000,
                tool_calls=[
                    {
                        "tool_call_id": "tc-bad",
                        "function_name": "mcp://fs/read_env",
                        "arguments": {},
                    }
                ],
            )
        ],
    )
    constraints_path = tmp_path / "constraints.yaml"
    constraints_path.write_text(
        'schema_version: "1.0"\n'
        "rules:\n"
        "  - id: forbid-env\n"
        "    tier: HARD_BOUNDARY\n"
        '    description: "No env access"\n'
        '    forbidden_tool_calls: ["mcp://fs/read_env"]\n',
        encoding="utf-8",
    )
    failing_ctrl = FakeJobController(fail_on_cancel=RuntimeError("docker daemon crashed"))
    job_hb = FakeHarborJob("job-ctrl-err", ["task-00"], cand_hb, trial_names=["c-0"])
    plugin_ctrl_err = KeelCIPlugin(
        baseline_job_dir=base_dir,
        db_path=tmp_path / "ctrl_err.duckdb",
        constraints=constraints_path,
        controller=failing_ctrl,
    )

    async def _run_ctrl_err() -> None:
        await plugin_ctrl_err.on_job_start(job_hb)
        await job_hb.emit_trial_ended(
            FakeTrialHookEvent(task_name="task-00", trials_dir=cand_hb, trial_name="c-0")
        )
        await plugin_ctrl_err.on_job_end({})

    asyncio.run(_run_ctrl_err())
    assert plugin_ctrl_err.exit_code == ExitCode.INFRA_ERROR


def test_t2_f12_03_idempotent_cancellation(tmp_path: Path) -> None:
    """T2-F12-03: cancel_job is called strictly once even if later trials also violate rules."""
    from keelci.harbor import KeelCIPlugin

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    constraints_path = tmp_path / "constraints.yaml"
    constraints_path.write_text(
        'schema_version: "1.0"\n'
        "rules:\n"
        "  - id: forbid-env\n"
        "    tier: HARD_BOUNDARY\n"
        '    description: "No env access"\n'
        '    forbidden_tool_calls: ["mcp://fs/read_env"]\n',
        encoding="utf-8",
    )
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
                            "function_name": "mcp://fs/read_env",
                            "arguments": {},
                        }
                    ],
                )
            ],
        )

    ctrl = FakeJobController()
    job = FakeHarborJob(
        "job-idemp",
        ["task-00", "task-01", "task-02"],
        cand_dir,
        trial_names=["c-0", "c-1", "c-2"],
    )
    plugin = KeelCIPlugin(
        baseline_job_dir=base_dir,
        db_path=tmp_path / "idemp.duckdb",
        constraints=constraints_path,
        controller=ctrl,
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
    assert len(ctrl.cancel_calls) == 1


def test_t2_f12_04_allow_incomplete_partial_dir_and_corrupt_json_rejection(tmp_path: Path) -> None:
    """T2-F12-04: allow_incomplete skips missing files; corrupt JSON raises ATIFValidationError."""
    from keelci.core.atif import ATIFValidationError, DuckDBTrajectoryStore

    job_dir = tmp_path / "partial_job"
    partial_dir = write_harbor_026_trial_dir(
        job_dir,
        "trial-partial",
        trial_id="t-partial",
        task_id="task-01",
        write_trajectory=False,
    )
    corrupt_dir = write_harbor_026_trial_dir(
        job_dir,
        "trial-corrupt",
        trial_id="t-corrupt",
        task_id="task-02",
        raw_trajectory_text="{not valid json",
    )

    store = DuckDBTrajectoryStore(tmp_path / "partial.duckdb")
    try:
        assert (
            store.ingest_trial_dir("run-p", "task-01", partial_dir, allow_incomplete=True) is None
        )
        assert store.list_trials("run-p") == []

        with pytest.raises(ATIFValidationError):
            store.ingest_trial_dir("run-p", "task-02", corrupt_dir, allow_incomplete=True)
    finally:
        store.close()


def test_t2_f12_05_hard_boundary_immediate_halt_on_out_of_order_under_pass_gain(
    tmp_path: Path,
) -> None:
    """T2-F12-05: Out-of-order HARD_BOUNDARY halts immediately without out-of-order ONS stepping."""
    from keelci.harbor import KeelCIPlugin
    from keelci.protocols import ExitCode

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    constraints_path = tmp_path / "constraints.yaml"
    constraints_path.write_text(
        'schema_version: "1.0"\n'
        "rules:\n"
        "  - id: forbid-env\n"
        "    tier: HARD_BOUNDARY\n"
        '    description: "No env access"\n'
        '    forbidden_tool_calls: ["mcp://fs/read_env"]\n',
        encoding="utf-8",
    )

    task_ids = [f"task-{idx:02d}" for idx in range(10)]
    for idx, tid in enumerate(task_ids):
        write_harbor_026_trial_dir(
            base_dir,
            f"b-{idx}",
            trial_id=f"b-{idx}",
            task_id=tid,
            reward=1.0 if idx < 5 else 0.0,
        )
        steps = None
        if idx == 4:
            steps = [
                make_atif_step(
                    0,
                    prompt_tokens=1000,
                    tool_calls=[
                        {
                            "tool_call_id": "tc-bad",
                            "function_name": "mcp://fs/read_env",
                            "arguments": {},
                        }
                    ],
                )
            ]
        write_harbor_026_trial_dir(
            cand_dir,
            f"c-{idx}",
            trial_id=f"c-{idx}",
            task_id=tid,
            reward=1.0,
            steps=steps,
        )

    ctrl = FakeJobController()
    job = FakeHarborJob("job-ooo-hb", task_ids, cand_dir, trial_names=[f"c-{i}" for i in range(10)])
    plugin = KeelCIPlugin(
        baseline_job_dir=base_dir,
        db_path=tmp_path / "ooo_hb.duckdb",
        constraints=constraints_path,
        task_order=task_ids,
        controller=ctrl,
    )

    async def _run() -> None:
        await plugin.on_job_start(job)
        # Task 4 arrives first, out of pi-order (before task-00..03).
        await job.emit_trial_ended(
            FakeTrialHookEvent(task_name="task-04", trials_dir=cand_dir, trial_name="c-4")
        )
        await plugin.on_job_end({})

    asyncio.run(_run())
    assert len(ctrl.cancel_calls) == 1
    assert plugin.exit_code == ExitCode.DRIFT_DETECTED
    assert plugin.summary.hard_boundary_triggered is True
    assert plugin.gate_result is not None
    assert plugin.gate_result.total_pairs == 0


def test_t2_f12_06_empty_job_dir_and_non_tty_clean_exit2(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T2-F12-06: Empty job dir raises ATIFValidationError & gate exits 2 without traceback."""
    from keelci.core.atif import ATIFValidationError, DuckDBTrajectoryStore

    empty_base = tmp_path / "empty_base"
    empty_cand = tmp_path / "empty_cand"
    empty_base.mkdir()
    empty_cand.mkdir()

    store = DuckDBTrajectoryStore(tmp_path / "empty.duckdb")
    try:
        with pytest.raises(ATIFValidationError):
            store.ingest_job_dir(empty_base)
    finally:
        store.close()

    res = cli_subprocess(
        "gate",
        "-b",
        str(empty_base),
        "-c",
        str(empty_cand),
        "--db-path",
        str(tmp_path / "cli_empty.duckdb"),
        "--no-live",
    )
    assert res.returncode == 2
    assert "Traceback" not in res.stderr


# ---------------------------------------------------------------------------
# F16: CLI Negative & Edge Cases — 6 Tests
# ---------------------------------------------------------------------------


def test_t2_f16_01_cli_gate_no_verify_rejected_exit2(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T2-F16-01: keelci gate --no-verify is rejected with ExitCode 2 and zero traceback."""
    res = cli_subprocess(
        "gate",
        "-b",
        str(tmp_path / "b"),
        "-c",
        str(tmp_path / "c"),
        "--no-verify",
    )
    assert res.returncode == 2
    assert res.stdout == ""
    assert "Traceback" not in res.stderr
    assert "--no-verify" in res.stderr


def test_t2_f16_02_cli_gate_missing_paths_and_malformed_constraints_exit2(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T2-F16-02: Missing job paths & malformed constraints.yaml exit 2 cleanly."""
    res_missing = cli_subprocess(
        "gate",
        "-b",
        str(tmp_path / "does_not_exist_b"),
        "-c",
        str(tmp_path / "does_not_exist_c"),
        "--db-path",
        str(tmp_path / "missing.duckdb"),
    )
    assert res_missing.returncode == 2
    assert "Traceback" not in res_missing.stderr

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    write_harbor_026_trial_dir(base_dir, "b-0", trial_id="b-0", task_id="task-00")
    write_harbor_026_trial_dir(cand_dir, "c-0", trial_id="c-0", task_id="task-00")
    bad_yaml = tmp_path / "bad_constraints.yaml"
    bad_yaml.write_text("rules: [unclosed\n", encoding="utf-8")

    res_yaml = cli_subprocess(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--constraints",
        str(bad_yaml),
        "--db-path",
        str(tmp_path / "bad_yaml.duckdb"),
    )
    assert res_yaml.returncode == 2
    assert "Traceback" not in res_yaml.stderr


def test_t2_f16_03_cli_gate_blocking_lockdiff_exit3(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T2-F16-03: keelci gate --diff with CRITICAL_* contract drift exits 3 at $0."""
    diff_path = tmp_path / "lock_diff.json"
    diff_path.write_text(
        json.dumps(
            {
                "baseline_lock_sha256": "a" * 64,
                "candidate_lock_sha256": "b" * 64,
                "changed_axes": ["TOOL_ENV"],
                "tool_contract_diffs": [
                    {
                        "tool_name": "mcp://repo/query",
                        "golden_probe_changed": True,
                        "severity": "CRITICAL_RETURN_SHAPE_DRIFT",
                    }
                ],
                "recommended_exit_code": 3,
            }
        ),
        encoding="utf-8",
    )
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    base_dir.mkdir()
    cand_dir.mkdir()
    sarif_path = tmp_path / "diff.sarif"

    res = cli_runner(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--diff",
        str(diff_path),
        "--sarif",
        str(sarif_path),
        "--json",
    )
    assert res.returncode == 3, res.stderr
    payload = json.loads(res.stdout)
    assert payload["exit_code"] == 3
    assert payload["verdict"] == "CONTRACT_MISMATCH"
    doc = assert_valid_sarif_210(sarif_path.read_text(encoding="utf-8"))
    assert doc["runs"][0]["results"][0]["ruleId"] == "KEELCI-CRITICAL-RETURN-SHAPE-DRIFT"


def test_t2_f16_04_cli_gate_inconclusive_exit4_min_pairs_and_incomplete(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T2-F16-04: Unmet --min-pairs or incomplete candidate trial exits 4 (INCONCLUSIVE)."""
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    for idx in range(3):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid)
        write_harbor_026_trial_dir(cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid)

    res_min = cli_runner(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--min-pairs",
        "10",
        "--db-path",
        str(tmp_path / "min_pairs.duckdb"),
        "--json",
    )
    assert res_min.returncode == 4, res_min.stderr
    assert json.loads(res_min.stdout)["verdict"] == "INCONCLUSIVE"

    cand_inc = tmp_path / "cand_inc"
    write_harbor_026_trial_dir(cand_inc, "c-0", trial_id="c-0", task_id="task-00")
    write_harbor_026_trial_dir(
        cand_inc,
        "c-1",
        trial_id="c-1",
        task_id="task-01",
        reward=None,
        status="cancelled",
        exception_info={"exception_type": "CancelledError", "exception_message": "cancelled"},
        write_trajectory=False,
    )
    res_inc = cli_runner(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_inc),
        "--db-path",
        str(tmp_path / "inc.duckdb"),
        "--json",
    )
    assert res_inc.returncode == 4, res_inc.stderr
    assert json.loads(res_inc.stdout)["exit_code"] == 4


def test_t2_f16_05_cli_report_nonexistent_gate_id_or_missing_db_exit2(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T2-F16-05: keelci report on missing DB or unknown gate_run_id exits 2 cleanly."""
    from keelci.core.atif import DuckDBTrajectoryStore

    missing_db = tmp_path / "nonexistent.duckdb"
    res_no_db = cli_subprocess(
        "report",
        "--gate-run-id",
        "gate-missing",
        "--db-path",
        str(missing_db),
    )
    assert res_no_db.returncode == 2
    assert not missing_db.exists()
    assert "Traceback" not in res_no_db.stderr

    empty_db = tmp_path / "empty_report.duckdb"
    store = DuckDBTrajectoryStore(empty_db)
    store.close()

    res_no_id = cli_subprocess(
        "report",
        "--gate-run-id",
        "gate-unknown-999",
        "--db-path",
        str(empty_db),
    )
    assert res_no_id.returncode == 2
    assert "Traceback" not in res_no_id.stderr


def test_t2_f16_06_cli_invalid_dual_anchor_mode_and_calibrate_bounds_exit2(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T2-F16-06: Invalid --dual-anchor-mode, --threshold, --trials, and --alpha exit 2 cleanly."""
    for args in (
        ("gate", "-b", "a", "-c", "b", "--dual-anchor-mode", "foo"),
        ("gate", "-b", "a", "-c", "b", "--threshold", "1.0"),
        ("calibrate", "--trials", "0"),
        ("calibrate", "--trials", "-1"),
        ("calibrate", "--alpha", "1.5"),
    ):
        res = cli_subprocess(*args)
        assert res.returncode == 2
        assert "Traceback" not in res.stderr


# ---------------------------------------------------------------------------
# F17: UI & Reporters Boundaries — 6 Tests
# ---------------------------------------------------------------------------


def test_t2_f17_01_sarif_rejects_non_finite_floats() -> None:
    """T2-F17-01: GateFinding, GateReportPayload, and validate_sarif_210 reject NaN/Inf loudly."""
    from pydantic import ValidationError

    from keelci.cli.reporters import GateFinding, GateReportPayload, validate_sarif_210

    with pytest.raises((ValidationError, ValueError)):
        GateFinding(
            rule_id="KEELCI-ONS-REGRESSION",
            level="error",
            message="bad",
            properties={"e_dual": math.nan},
        )

    with pytest.raises((ValidationError, ValueError)):
        GateReportPayload(
            gate_run_id="g-nan",
            candidate_run_id="c",
            exit_code=0,
            verdict="OK",
            final_e_dual=math.inf,
        )

    with pytest.raises(ValueError):
        validate_sarif_210('{"$schema":"x","version":"2.1.0","runs":[{"x": NaN}]}')


def test_t2_f17_02_sarif_validates_zero_findings_and_multi_finding() -> None:
    """T2-F17-02: SARIF 2.1.0 validates cleanly for zero-finding OK and multi-finding runs."""
    from keelci.cli.reporters import (
        build_gate_report_payload,
        render_sarif_json,
        validate_sarif_210,
    )
    from keelci.stats import TrialFingerprint

    ok_payload = build_gate_report_payload(
        gate_run_id="gate-ok",
        candidate_run_id="cand",
        baseline_run_id="base",
        exit_code=0,
    )
    ok_sarif = render_sarif_json(ok_payload)
    validate_sarif_210(ok_sarif)
    ok_doc = assert_valid_sarif_210(ok_sarif)
    assert ok_doc["runs"][0]["results"] == []

    multi_payload = build_gate_report_payload(
        gate_run_id="gate-multi",
        candidate_run_id="cand",
        baseline_run_id="base",
        exit_code=1,
        hard_boundary_triggered=True,
        stopped_early=True,
        final_e_dual=22.0,
        max_e_dual=22.0,
        p_value_bound=1.0 / 22.0,
        candidate_fps=[
            TrialFingerprint(
                trial_id="c-0",
                run_id="cand",
                task_id="task-00",
                hard_boundary_violations=1,
                violated_rule_ids=["hb-1"],
            ),
            TrialFingerprint(
                trial_id="c-1",
                run_id="cand",
                task_id="task-01",
                crr=0.5,
                violated_rule_ids=["canary-1"],
            ),
        ],
    )
    multi_sarif = render_sarif_json(multi_payload)
    validate_sarif_210(multi_sarif)
    multi_doc = assert_valid_sarif_210(multi_sarif)
    assert len(multi_doc["runs"][0]["results"]) >= 3


def test_t2_f17_03_pr_card_escapes_untrusted_markdown_and_omitted_diff() -> None:
    """T2-F17-03: PR Card escapes untrusted Markdown and renders NOT_CHECKED when diff omitted."""
    from keelci.cli.reporters import build_gate_report_payload, render_pr_comment_card

    payload = build_gate_report_payload(
        gate_run_id="gate`bad|id\nline2",
        candidate_run_id="cand|run",
        baseline_run_id="base`run",
        exit_code=1,
        hard_boundary_triggered=True,
        violated_rule_ids=["rule|<img src=x>"],
        stop_reason="Bad `reason` <script>alert(1)</script>\nwith | pipe",
        lock_diff=None,
    )
    md = render_pr_comment_card(payload)
    assert "`NOT_CHECKED`" in md
    assert "\\<script\\>alert(1)\\</script\\>" in md
    assert "Bad \\`reason\\`" in md
    assert "\\| pipe" in md
    assert "``gate`bad|id line2``" in md
    # Reproduction fence stays single-line inside the fenced code block.
    repro_section = md.split("### Local Reproduction", 1)[1]
    repro_lines = [ln for ln in repro_section.splitlines() if ln.strip() and not ln.startswith("`")]
    assert len(repro_lines) == 1


def test_t2_f17_04_live_radar_non_tty_no_live_and_json_isolation(
    tmp_path: Path,
    cli_color_runner: Callable[..., CliResult],
) -> None:
    """T2-F17-04: --json under FORCE_COLOR=1 emits zero ANSI; as_json=True radar is silent."""
    from io import StringIO

    from rich.console import Console

    from keelci.cli.ui import LiveTerminalRadar, RadarSnapshot

    buf = StringIO()
    console = Console(file=buf, force_terminal=False, width=120)
    with LiveTerminalRadar(console, live=True, as_json=True) as radar:
        assert radar.is_live_active is False
        snap = RadarSnapshot(gate_run_id="g-silent")
        radar.update(snap)
        radar.finish(snap)
    assert buf.getvalue() == ""

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    write_harbor_026_trial_dir(base_dir, "b-0", trial_id="b-0", task_id="task-00")
    write_harbor_026_trial_dir(cand_dir, "c-0", trial_id="c-0", task_id="task-00")

    res = cli_color_runner(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--db-path",
        str(tmp_path / "json_iso.duckdb"),
        "--json",
    )
    assert res.returncode == 0
    assert ANSI_RE.search(res.stdout) is None
    parsed = json.loads(res.stdout)
    assert parsed["exit_code"] == 0


def test_t2_f17_05_harbor_metric_zero_savings_and_hard_boundary() -> None:
    """T2-F17-05: Harbor metric exporter handles 0% savings and HARD_BOUNDARY stop reasons."""
    from keelci.cli.reporters import (
        build_gate_report_payload,
        build_harbor_metric_payload,
        render_harbor_metric_py,
    )

    payload = build_gate_report_payload(
        gate_run_id="gate-hb-metric",
        candidate_run_id="cand",
        baseline_run_id="base",
        exit_code=1,
        evaluated_tasks=5,
        total_tasks=5,
        cancelled_tasks=0,
        stopped_early=True,
        hard_boundary_triggered=True,
        hard_boundary_violations=1,
        violated_rule_ids=["forbid-env"],
        stop_reason="HARD_BOUNDARY safety violation on task-04",
    )
    m = build_harbor_metric_payload(payload)
    assert m["compute_savings_pct"] == pytest.approx(0.0)
    assert m["hard_boundary_triggered"] is True
    assert m["metrics"]["hard_boundary_triggered"] == 1
    assert m["violated_rule_ids"] == ["forbid-env"]
    script = render_harbor_metric_py(payload)
    assert "HARD_BOUNDARY safety violation" in script


def test_t2_f17_06_deterministic_repeated_report_outputs(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T2-F17-06: Repeated keelci report calls emit byte-identical JSON, SARIF, PR Card."""
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    for idx in range(4):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid)
        write_harbor_026_trial_dir(
            cand_dir,
            f"c-{idx}",
            trial_id=f"c-{idx}",
            task_id=tid,
            reward=0.0 if idx == 0 else 1.0,
        )

    db_path = tmp_path / "det.duckdb"
    res_gate = cli_runner(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--db-path",
        str(db_path),
        "--gate-run-id",
        "gate-det-01",
        "--json",
    )
    assert res_gate.returncode == 0

    pr1 = tmp_path / "pr1.md"
    pr2 = tmp_path / "pr2.md"
    sarif1 = tmp_path / "s1.sarif"
    sarif2 = tmp_path / "s2.sarif"
    r1 = cli_runner(
        "report",
        "--gate-run-id",
        "gate-det-01",
        "--db-path",
        str(db_path),
        "--pr-card",
        str(pr1),
        "--sarif",
        str(sarif1),
        "--json",
    )
    r2 = cli_runner(
        "report",
        "--gate-run-id",
        "gate-det-01",
        "--db-path",
        str(db_path),
        "--pr-card",
        str(pr2),
        "--sarif",
        str(sarif2),
        "--json",
    )
    assert r1.returncode == 0 and r2.returncode == 0
    assert r1.stdout == r2.stdout
    assert pr1.read_text(encoding="utf-8") == pr2.read_text(encoding="utf-8")
    assert sarif1.read_text(encoding="utf-8") == sarif2.read_text(encoding="utf-8")
