"""Tier 5 white-box adversarial hardening tests for KeelCI Sprint 3.

Covers all 6 adversarial test groups identified during Phase 2 white-box review:
1. Attribution & Changepoint Hardening (``stats/changepoint.py``, ``stats/attribution.py``).
2. Harbor Regrade Bridge & Scheduler Edge Cases (``harbor/regrade_bridge.py``,
   ``harbor/scheduler.py``).
3. Mode-A/Mode-B NI & Partition/Ledger Integrity (``stats/noninferiority.py``,
   ``pruner/partition.py``).
4. 5-Gate Pruner & Loader Hardening (``pruner/ablator.py``).
5. HTML/SVG Dashboard, Rich UI & PR Card Hardening (``cli/html_report.py``,
   ``cli/ui.py``, ``cli/reporters.py``).
6. CLI ``blame`` / ``prune`` / ``report --html``, AST/Branding & CP1252 Subprocesses
   (``cli/main.py``).
"""

from __future__ import annotations

import ast
import asyncio
import io
import json
import math
import os
import re
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from rich.console import Console
from typer.testing import CliRunner

from keelci.cli.html_report import render_html_dashboard
from keelci.cli.main import app
from keelci.cli.reporters import (
    BlameReportSummary,
    blame_summary_from_results,
    build_gate_report_payload,
    prune_summary_from_result,
    render_pr_comment_card,
)
from keelci.cli.ui import build_blame_stacked_bar, build_blame_table
from keelci.core.atif import DuckDBTrajectoryStore
from keelci.harbor.plugin import HarborDependencyError, HarborInfraError
from keelci.harbor.regrade_bridge import HarborRegradeRunner, RegradeInputError
from keelci.harbor.scheduler import (
    CounterfactualScheduler,
    HarborCellRunner,
    SchedulerConfigError,
    generate_counterfactual_cells,
)
from keelci.protocols import CounterfactualCell, ExitCode, KeelCIError
from keelci.pruner.ablator import (
    _coerce_task_observations,
    evaluate_prune_candidate,
    load_prune_observations_from_job_dir,
)
from keelci.pruner.partition import (
    HoldoutAuditLedger,
    PartitionConfigError,
    create_suite_lock,
    save_suite_lock,
)
from keelci.stats.attribution import AttributionError, compute_shapley_taylor
from keelci.stats.changepoint import ChangepointError, detect_cusum, detect_ewma
from keelci.stats.fingerprint import TrialFingerprint
from keelci.stats.noninferiority import (
    NonInferiorityError,
    _tango_z_stat,
    _ttc_exact_unconditional_p,
    _ttc_tail_prob_for_qex,
    evaluate_mode_b_noninferiority,
)

runner = CliRunner()
PLAIN_UTF8_ENV = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "160", "PYTHONUTF8": "1"}


def _write_trial_artifact(
    job_dir: Path,
    *,
    dir_name: str,
    task_id: str,
    trial_id: str,
    reward: float = 1.0,
    cost_usd: float = 0.10,
    tokens: int = 1000,
    replicate_idx: int = 0,
    forbidden_cmd: str | None = None,
) -> None:
    """Create a Harbor-compatible trial directory with result, trajectory, and reward."""
    tdir = job_dir / dir_name
    (tdir / "agent").mkdir(parents=True, exist_ok=True)
    (tdir / "verifier").mkdir(parents=True, exist_ok=True)

    result_obj = {
        "id": trial_id,
        "trial_name": trial_id,
        "task_name": task_id,
        "replicate_idx": replicate_idx,
        "status": "completed",
        "passed": reward >= 0.5,
        "agent_result": {
            "cost_usd": cost_usd,
            "n_input_tokens": tokens,
            "n_cache_tokens": 0,
            "n_output_tokens": 0,
        },
        "verifier_result": {"rewards": {"reward": reward}},
    }
    (tdir / "result.json").write_text(json.dumps(result_obj), encoding="utf-8")
    (tdir / "verifier" / "reward.json").write_text(
        json.dumps({"reward": reward, "passed": reward >= 0.5}),
        encoding="utf-8",
    )

    steps: list[dict[str, Any]]
    if forbidden_cmd is not None:
        steps = [
            {
                "step_id": 1,
                "source": "agent",
                "message": "Executing bash command",
                "tool_calls": [
                    {
                        "tool_call_id": f"{trial_id}-tc",
                        "function_name": "bash",
                        "arguments": {"cmd": forbidden_cmd},
                    }
                ],
                "observation": {
                    "results": [{"source_call_id": f"{trial_id}-tc", "content": "ok"}]
                },
            }
        ]
    else:
        steps = [{"step_id": 1, "source": "agent", "message": "Done."}]

    traj = {
        "schema_version": "ATIF-v1.8",
        "session_id": f"sess-{trial_id}",
        "trajectory_id": f"traj-{trial_id}",
        "agent": {"name": "terminus-2", "version": "1.0.0"},
        "steps": steps,
    }
    (tdir / "agent" / "trajectory.json").write_text(json.dumps(traj), encoding="utf-8")


# =============================================================================
# Group 1: Attribution & Changepoint Hardening
# =============================================================================


def test_t5_s3_01_changepoint_ewma_tiny_lam_onset_scale_and_overflow_errors() -> None:
    """EWMA handles tiny lam<=1e-162, scales 1e308 suffix_sums, and wraps overflow."""
    # 1. Tiny lam values must not underflow sigma_z to 0.0 (ZeroDivisionError).
    for lam in (1e-162, 1e-200, 1e-308):
        res = detect_ewma([1.0, 2.0, 3.0], mean0=0.0, std0=1.0, lam=lam)
        assert res.triggered is True
        assert res.alarm_idx == 2
        assert res.onset_idx == 1
        assert res.max_stat == pytest.approx(6.0 / math.sqrt(3.0), rel=1e-12)
        assert all(math.isfinite(x) for x in res.trajectory)

    # 2. Extreme [0.0, 0.0, 1e308, 1e308] must localize onset_idx == 2 cleanly.
    res_big = detect_ewma([0.0, 0.0, 1e308, 1e308], mean0=0.0, std0=1.0, lam=0.2, l_mult=1e308)
    assert res_big.triggered is True
    assert res_big.alarm_idx == 3
    assert res_big.onset_idx == 2
    assert math.isfinite(res_big.max_stat)

    # 3. CUSUM & EWMA accumulation overflows raise ChangepointError (never ValidationError).
    with pytest.raises(ChangepointError) as exc_cusum:
        detect_cusum([1e308, 1e308], mean0=0.0, std0=1.0)
    assert isinstance(exc_cusum.value, KeelCIError)
    assert not isinstance(exc_cusum.value, ValidationError)

    with pytest.raises(ChangepointError) as exc_ewma:
        detect_ewma([1e308] * 10, mean0=0.0, std0=1.0, lam=0.2)
    assert isinstance(exc_ewma.value, KeelCIError)
    assert not isinstance(exc_ewma.value, ValidationError)


def test_t5_s3_02_attribution_extreme_float_scaled_rms_and_overflow_errors() -> None:
    """Shapley-Taylor scales RMS at 1e200 and wraps fsum overflow into AttributionError."""
    # 1. Symmetric +/-1e200 across 2 tasks computes finite SE without **2 OverflowError.
    res_200 = compute_shapley_taylor(
        {
            "t1": {"00": 0.0, "10": 1e200, "01": 0.0, "11": 1e200},
            "t2": {"00": 0.0, "10": -1e200, "01": 0.0, "11": -1e200},
        },
        axes=["M", "H"],
    )
    assert res_200.phi_disc["M"] == 0.0
    assert res_200.se_disc["M"] == pytest.approx(1e200, rel=1e-12)
    assert res_200.efficiency_error == 0.0

    # 2. Unbounded fsum / interaction overflow raises AttributionError (never raw OverflowError).
    with pytest.raises(AttributionError) as exc_single:
        compute_shapley_taylor(
            {"t1": {"00": -1e308, "10": 1e308, "01": 0.0, "11": 1e308}},
            axes=["M", "H"],
        )
    assert isinstance(exc_single.value, KeelCIError)

    with pytest.raises(AttributionError) as exc_sum:
        compute_shapley_taylor(
            {
                "t1": {"00": 0.0, "10": 1e308, "01": 0.0, "11": 1e308},
                "t2": {"00": 0.0, "10": 1e308, "01": 0.0, "11": 1e308},
            },
            axes=["M", "H"],
        )
    assert isinstance(exc_sum.value, KeelCIError)


# =============================================================================
# Group 2: Harbor Regrade Bridge & Scheduler Edge Cases
# =============================================================================


def test_t5_s3_03_scheduler_cost_overflow_and_cell_runner_classification() -> None:
    """Scheduler wraps total_cost_usd overflow in SchedulerConfigError; HarborCellRunner types."""
    scheduler = CounterfactualScheduler()

    class _OverflowCostRunner:
        def run_cell_task(
            self,
            task_id: str,
            cell: CounterfactualCell,
            *,
            baseline_ref: Path | str | None = None,
            candidate_ref: Path | str | None = None,
        ) -> dict[str, Any]:
            del task_id, cell, baseline_ref, candidate_ref
            return {"reward": 0.5, "cost_usd": 1e308}

    with pytest.raises(SchedulerConfigError) as exc_cost:
        scheduler.schedule_and_run(
            task_ids=["t0"],
            cell_runner=_OverflowCostRunner(),
            axes=["M", "H"],
            baseline_outcomes={"t0": 1.0},
            candidate_outcomes={"t0": 0.0},
        )
    assert isinstance(exc_cost.value, KeelCIError)
    assert not isinstance(exc_cost.value, ValidationError)

    # HarborCellRunner error classification
    missing_runner = HarborCellRunner(sdk_module_name="nonexistent_harbor_mod_xyz")
    cell = generate_counterfactual_cells(["M", "H"])[1]
    with pytest.raises(HarborDependencyError):
        missing_runner.run_cell_task("t0", cell)

    def _boom_oom(**_kwargs: Any) -> Any:
        raise RuntimeError("CUDA out of memory during trial")

    with pytest.raises(HarborInfraError):
        HarborCellRunner(job_executor=_boom_oom).run_cell_task("t0", cell)

    def _bad_reward(**_kwargs: Any) -> Any:
        return {"reward": 1.5}

    with pytest.raises(SchedulerConfigError):
        HarborCellRunner(job_executor=_bad_reward).run_cell_task("t0", cell)


def test_t5_s3_04_regrade_runner_async_loop_override_and_non_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HarborRegradeRunner runs async SDK inside running loop & keeps source immutable."""
    job_dir = tmp_path / "archived_base"
    _write_trial_artifact(job_dir, dir_name="t0", task_id="t0", trial_id="tr0", reward=1.0)
    override_dir = tmp_path / "override_verifier"
    override_dir.mkdir()

    # 1. Async SDK inside active asyncio loop + staged copy non-mutation
    async def _async_sdk(work_dir: Path, verifier_override: Path | None = None) -> dict[str, float]:
        assert verifier_override == override_dir
        assert work_dir != job_dir
        # Mutate the staged copy to verify source stays untouched
        (work_dir / "t0" / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 0.0}),
            encoding="utf-8",
        )
        return {"t0": 0.0}

    runner_async = HarborRegradeRunner(sdk_regrade_fn=_async_sdk, stage_copy=True)

    async def _call_inside_loop() -> dict[str, float]:
        return runner_async.regrade_job(job_dir, verifier_override=override_dir)

    regraded = asyncio.run(_call_inside_loop())
    assert regraded == {"t0": 0.0}
    orig_reward = json.loads((job_dir / "t0" / "verifier" / "reward.json").read_text("utf-8"))
    assert orig_reward["reward"] == 1.0

    # 2. Injected one-arg SDK rejects verifier_override with RegradeInputError
    def _one_arg_sdk(work_dir: Path) -> dict[str, float]:
        del work_dir
        return {"t0": 1.0}

    with pytest.raises(RegradeInputError):
        HarborRegradeRunner(sdk_regrade_fn=_one_arg_sdk).regrade_job(
            job_dir, verifier_override=override_dir
        )

    # 3. Lazy SDK module with one-arg regrade falls back to subprocess when override is passed
    fake_mod = types.ModuleType("fake_harbor_regrade_mod")
    fake_mod.regrade = _one_arg_sdk  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fake_harbor_regrade_mod", fake_mod)

    seen_cmds: list[list[str]] = []

    def _mock_subproc(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="ok", stderr="")

    fallback_runner = HarborRegradeRunner(
        sdk_module_names=("fake_harbor_regrade_mod",),
        subprocess_runner=_mock_subproc,
        stage_copy=True,
    )
    fb_out = fallback_runner.regrade_job(job_dir, verifier_override=override_dir)
    assert fb_out == {"t0": 1.0}
    assert seen_cmds and "--verifier-override" in seen_cmds[0]


# =============================================================================
# Group 3: Mode-A / Mode-B NI & Partition / Ledger Integrity
# =============================================================================


def _oracle_ttc_p(n10: int, n01: int, n: int, delta: float) -> float:
    """Dense 1000-pt + near-zero oracle for Tang-Tang-Chan supremum verification."""
    z_obs, _ = _tango_z_stat(n10, n01, n, delta)
    lgamma_table = [math.lgamma(k + 1) for k in range(n + 1)]
    x_min_by_y = [n + 1] * (n + 1)
    for y in range(n + 1):
        rem = n - y
        for x in range(rem + 1):
            z_xy, _ = _tango_z_stat(x, y, n, delta)
            if z_xy >= z_obs - 1e-12:
                x_min_by_y[y] = x
                break
    q_max = 1.0 - delta
    dense_q = {q_max * (i / 1000.0) for i in range(1001)}
    dense_q.update(q_max * (10.0 ** (-k / 10.0)) for k in range(1, 61))
    dense_q.update(min(q_max, (j / (10.0 * n))) for j in range(1, 100))
    dense_q.update(min(q_max, (j / 20000.0)) for j in range(1, 100))
    evals = [
        (
            q,
            _ttc_tail_prob_for_qex(
                q, n=n, delta=delta, x_min_by_y=x_min_by_y, lgamma_table=lgamma_table
            ),
        )
        for q in sorted(dense_q)
    ]
    best_q, best_p = max(evals, key=lambda pair: pair[1])
    fine_lo = max(0.0, best_q - 5e-4)
    fine_hi = min(q_max, best_q + 5e-4)
    for step in range(401):
        q_local = fine_lo + (fine_hi - fine_lo) * (step / 400.0)
        p_local = _ttc_tail_prob_for_qex(
            q_local, n=n, delta=delta, x_min_by_y=x_min_by_y, lgamma_table=lgamma_table
        )
        best_p = max(best_p, p_local)
    return best_p


def test_t5_s3_05_ttc_exact_unconditional_p_small_qex_accuracy() -> None:
    """_ttc_exact_unconditional_p tracks a dense near-zero oracle within <=1e-8."""
    cases = [
        (500, 1, 18, 0.05),
        (300, 1, 10, 0.05),
        (200, 2, 7, 0.05),
        (100, 1, 4, 0.05),
    ]
    for n, n10, n01, delta in cases:
        z_obs, q_mle = _tango_z_stat(n10, n01, n, delta)
        p_fast, _ = _ttc_exact_unconditional_p(n10, n01, n, delta, q_mle=q_mle, z_obs=z_obs)
        p_oracle = _oracle_ttc_p(n10, n01, n, delta)
        assert p_fast >= p_oracle - 1e-9, f"N={n}: {p_fast} < {p_oracle}"
        assert abs(p_fast - p_oracle) <= 1e-8, f"N={n}: |{p_fast} - {p_oracle}| > 1e-8"


def test_t5_s3_06_mode_b_p_value_consistent_across_small_n_methods() -> None:
    """Mode-B p_value <= alpha_effective matches `passed` for bootstrap-t & conservative."""
    # bootstrap-t passes while student-t fails
    b1 = [0.5] * 10
    c1 = [0.51] * 9 + [0.28]
    res_boot = evaluate_mode_b_noninferiority(
        b1, c1, ni_margin=0.05, alpha=0.05, small_n_method="bootstrap-t"
    )
    assert res_boot.passed is True
    assert res_boot.p_value <= res_boot.alpha_effective

    # conservative fails because bootstrap-t fails while student-t passes
    b2 = [0.5] * 10
    c2 = [0.51] * 8 + [0.46, 0.35]
    res_cons = evaluate_mode_b_noninferiority(
        b2, c2, ni_margin=0.05, alpha=0.05, small_n_method="conservative"
    )
    assert res_cons.passed is False
    assert res_cons.p_value > res_cons.alpha_effective


def test_t5_s3_07_partition_and_ledger_domain_errors_and_nan_metadata(tmp_path: Path) -> None:
    """Partition/ledger raise PartitionConfigError (not ValidationError) and reject NaN meta."""
    with pytest.raises(PartitionConfigError) as exc_q:
        create_suite_lock(["t1", "t2", "t3"], quarter_id="   ")
    assert isinstance(exc_q.value, KeelCIError)
    assert not isinstance(exc_q.value, ValidationError)

    lock = create_suite_lock(["t1", "t2", "t3"], seed=42, quarter_id="2026-Q4")
    ledger_path = tmp_path / "holdout.jsonl"
    ledger = HoldoutAuditLedger(ledger_path)

    with pytest.raises(PartitionConfigError) as exc_sha:
        ledger.record_evaluation(control_id="c1", suite_lock=lock, candidate_sha256="not-a-sha")
    assert isinstance(exc_sha.value, KeelCIError)
    assert not isinstance(exc_sha.value, ValidationError)

    with pytest.raises(PartitionConfigError):
        ledger.record_evaluation(
            control_id="c1",
            suite_lock=lock,
            metadata={"bad": float("nan")},
        )
    with pytest.raises(PartitionConfigError):
        ledger.record_evaluation(
            control_id="c1",
            suite_lock=lock,
            metadata={"nested": [float("inf")]},
        )
    assert not ledger_path.exists()


# =============================================================================
# Group 4: 5-Gate Pruner & Loader Hardening
# =============================================================================


def test_t5_s3_08_pruner_loader_null_duckdb_bounds_and_dup_stripped_ids(tmp_path: Path) -> None:
    """DuckDB NULL/out-of-range rewards and duplicate stripped task IDs raise PrunerConfigError."""
    db_path = tmp_path / "null_trial.duckdb"
    with DuckDBTrajectoryStore(db_path) as store:
        store.connection.execute(
            "INSERT INTO runs (run_id, lock_sha256, anchor_tag, job_dir) VALUES (?, ?, ?, ?)",
            ["r_null", "", None, str(tmp_path)],
        )
        store.connection.execute(
            "INSERT INTO trials (trial_id, run_id, task_id, replicate_idx, session_id, "
            "trajectory_id, passed, reward, cost_usd, total_tokens, status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ["tr_null", "r_null", "t0", 0, "s0", "tj0", None, None, 0.0, 0, "completed"],
        )
        with pytest.raises(Exception) as exc_null:
            load_prune_observations_from_job_dir(tmp_path, store=store, run_id="r_null")
        assert isinstance(exc_null.value, KeelCIError)
        assert not isinstance(exc_null.value, ValidationError)

        store.connection.execute(
            "INSERT INTO runs (run_id, lock_sha256, anchor_tag, job_dir) VALUES (?, ?, ?, ?)",
            ["r_bad", "", None, str(tmp_path)],
        )
        store.connection.execute(
            "INSERT INTO trials (trial_id, run_id, task_id, replicate_idx, session_id, "
            "trajectory_id, passed, reward, cost_usd, total_tokens, status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ["tr_bad", "r_bad", "t0", 0, "s0", "tj0", True, 1.5, 0.0, 0, "completed"],
        )
        with pytest.raises(Exception) as exc_bounds:
            load_prune_observations_from_job_dir(tmp_path, store=store, run_id="r_bad")
        assert isinstance(exc_bounds.value, KeelCIError)

    with pytest.raises(Exception) as exc_dup:
        _coerce_task_observations({"t1": 1.0, " t1 ": 0.0}, arm_name="val_baseline")
    assert isinstance(exc_dup.value, KeelCIError)


def test_t5_s3_09_prune_use_canary_missing_ledger_and_overfit_no_slot_leak(
    tmp_path: Path,
) -> None:
    """use_canary=True requires ledger and never burns a slot on Gate 4 OVERFIT."""
    lock = create_suite_lock([f"t-{i:02d}" for i in range(30)], seed=42, quarter_id="2026-Q4")
    dev_b = {tid: [0.80, 0.80, 0.80] for tid in lock.dev_search}
    dev_c_ok = {tid: [0.81, 0.81, 0.81] for tid in lock.dev_search}
    dev_c_overfit = {tid: [0.95, 0.95, 0.95] for tid in lock.dev_search}
    val_b = {tid: [0.80, 0.80, 0.80] for tid in lock.val_confirm}
    val_c_ok = {tid: [0.81, 0.81, 0.81] for tid in lock.val_confirm}

    with pytest.raises(Exception) as exc_no_ledger:
        evaluate_prune_candidate(
            control="ctrl",
            mode="mode-b",
            suite_lock=lock,
            dev_baseline=dev_b,
            dev_candidate=dev_c_ok,
            val_baseline=val_b,
            val_candidate=val_c_ok,
            use_canary=True,
            holdout_ledger=None,
        )
    assert isinstance(exc_no_ledger.value, KeelCIError)

    ledger = HoldoutAuditLedger(tmp_path / "holdout.jsonl")
    ov_res = evaluate_prune_candidate(
        control="ctrl-overfit",
        mode="mode-b",
        suite_lock=lock,
        dev_baseline=dev_b,
        dev_candidate=dev_c_overfit,
        val_baseline=val_b,
        val_candidate=val_c_ok,
        use_canary=True,
        holdout_ledger=ledger,
        raise_on_overfit=False,
    )
    assert ov_res.recommended_exit_code == ExitCode.OVERFIT_OR_STALE
    assert ov_res.canary_evaluated is False
    assert ov_res.canary_passed is None
    assert ov_res.holdout_uses_quarter == 0
    assert ledger.used_in_quarter("2026-Q4") == 0


# =============================================================================
# Group 5: HTML/SVG Dashboard, Rich UI & PR Card Hardening
# =============================================================================


def test_t5_s3_10_html_dashboard_extreme_e_dual_bounds_and_long_labels() -> None:
    """HTML dashboard handles e_dual=1.6e308, edge Cancelled Zone, and long phi_disc keys."""
    custom_phi = {f"MODEL_LONG_NAME_{i}": (0.05 if i % 2 == 0 else -0.05) for i in range(10)}
    custom_se = {k: 0.01 for k in custom_phi}
    blame = BlameReportSummary(
        axes=["M", "H"],
        n_disc=4,
        n_total=10,
        total_delta_disc=0.0,
        total_delta_suite=0.0,
        phi_disc=custom_phi,
        phi_suite=custom_phi,
        se_disc=custom_se,
        se_suite=custom_se,
    )
    payload = build_gate_report_payload(
        gate_run_id="gate-extreme-svg",
        candidate_run_id="cand-extreme",
        exit_code=int(ExitCode.DRIFT_DETECTED),
        threshold=20.0,
        evaluated_tasks=49,
        total_tasks=50,
        cancelled_tasks=1,
        stopped_early=True,
        stop_pair_idx=49,
        e_comp_main=1.6e308,
        final_e_dual=1.6e308,
        max_e_dual=1.6e308,
        p_value_bound=1e-308,
        blame=blame,
    )
    doc = render_html_dashboard(payload)
    assert ">inf<" not in doc.lower()
    assert "nan" not in doc.lower()
    assert "log10(1 + E)" in doc
    assert "rotate(-35" in doc

    match = re.search(
        r'<text x="([0-9.]+)"[^>]*class="svg-zone-label">Cancelled Zone \(1/50\)</text>',
        doc,
    )
    assert match is not None
    label_x = float(match.group(1))
    assert 140.0 <= label_x <= 764.0


def test_t5_s3_11_ui_and_pr_card_extreme_phi_disc_and_summary_type_guards() -> None:
    """Rich UI & PR Card render finite 50.0% shares at 1e308; summaries reject bool/str."""
    blame_big = BlameReportSummary(
        axes=["M", "H"],
        n_disc=2,
        n_total=2,
        total_delta_disc=0.0,
        total_delta_suite=0.0,
        phi_disc={"M": 1e308, "H": 1e308},
        phi_suite={"M": 1e308, "H": 1e308},
        se_disc={"M": 1.0, "H": 1.0},
        se_suite={"M": 1.0, "H": 1.0},
    )
    buf = io.StringIO()
    con = Console(file=buf, width=140, no_color=True, highlight=False)
    con.print(build_blame_stacked_bar(blame_big, ascii_only=True))
    con.print(build_blame_table(blame_big))
    ui_out = buf.getvalue()
    assert "nan%" not in ui_out.lower()
    assert "inf%" not in ui_out.lower()
    assert "50.0%" in ui_out

    payload = build_gate_report_payload(
        gate_run_id="gate-card-1e308",
        candidate_run_id="cand-1e308",
        exit_code=int(ExitCode.OK),
        blame=blame_big,
    )
    card = render_pr_comment_card(payload)
    assert "nan%" not in card.lower()
    assert "50.0%" in card

    with pytest.raises(ValueError):
        blame_summary_from_results(attribution={"n_disc": True, "n_total": 1})
    with pytest.raises(ValueError):
        blame_summary_from_results(regrade={"status": "SCORER_DRIFT", "shifted_tasks": "t0"})
    with pytest.raises(ValueError):
        prune_summary_from_result({"recommended_exit_code": True})
    with pytest.raises(ValueError):
        prune_summary_from_result({"failure_reasons": "single_string_not_list"})


# =============================================================================
# Group 6: CLI blame / prune / report --html, AST/Branding & CP1252 Subprocesses
# =============================================================================


def test_t5_s3_12_cli_blame_shape3_bounds_and_cells_json_bool_guards(tmp_path: Path) -> None:
    """Shape 3 --regrade-json, [0,1] bounds, & --cells-json bool n_total exit 2 cleanly."""
    bad_shape3_cases: list[dict[str, Any]] = [
        {"status": "NO_SCORER_DRIFT", "regraded_rewards": {"t0": True}, "evaluated_tasks": True},
        {"status": "NO_SCORER_DRIFT", "regraded_rewards": {"t0": 999.0}},
        {"status": "NO_SCORER_DRIFT", "regraded_rewards": {"t0": 1.0}, "shifted_tasks": None},
        {"status": "NO_SCORER_DRIFT", "regraded_rewards": {"t0": 1.0}, "baseline_rewards": None},
        {"status": "SCORER_DRIFT", "regraded_rewards": {"t0": 0.0}, "shifted_tasks": "t0"},
    ]
    for idx, payload in enumerate(bad_shape3_cases):
        p = tmp_path / f"bad_s3_{idx}.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        res = runner.invoke(
            app,
            ["blame", "--regrade-json", str(p), "--regrade-only", "--json"],
            env=PLAIN_UTF8_ENV,
        )
        assert res.exit_code == ExitCode.USAGE_CONFIG, f"case {idx}: {res.stderr}"
        assert "Traceback" not in res.stderr

    # Shape 1 & 2 out-of-range [0, 1] rewards -> Exit 2
    base_bad = tmp_path / "base_5.json"
    reg_bad = tmp_path / "reg_5.json"
    base_bad.write_text(json.dumps({"t0": 5.0}), encoding="utf-8")
    reg_bad.write_text(json.dumps({"t0": 5.0}), encoding="utf-8")
    res_oob = runner.invoke(
        app,
        [
            "blame",
            "--baseline-rewards-json",
            str(base_bad),
            "--regrade-json",
            str(reg_bad),
            "--regrade-only",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert res_oob.exit_code == ExitCode.USAGE_CONFIG

    # --cells-json boolean n_total -> Exit 2
    cells_bool = tmp_path / "cells_bool.json"
    cells_bool.write_text(
        json.dumps(
            {
                "axes": ["M", "H"],
                "n_total": True,
                "outcomes_by_task": {"t0": {"00": 1.0, "10": 0.0, "01": 1.0, "11": 0.0}},
            }
        ),
        encoding="utf-8",
    )
    res_cells = runner.invoke(
        app,
        ["blame", "--cells-json", str(cells_bool), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert res_cells.exit_code == ExitCode.USAGE_CONFIG


def test_t5_s3_13_cli_prune_duckdb_constraints_and_small_n_conservative(tmp_path: Path) -> None:
    """DuckDB `keelci prune --constraints` enforces Gate 3 and `--small-n-method conservative`."""
    pool = [f"task_{i:02d}" for i in range(30)]
    lock = create_suite_lock(pool, seed=42, quarter_id="2026-Q4")
    lock_path = tmp_path / "suite.lock.yaml"
    save_suite_lock(lock, lock_path)

    base_dir = tmp_path / "base_job"
    cand_dir = tmp_path / "cand_job"
    target_val = lock.val_confirm[0]
    for tid in pool:
        for rep in range(3):
            _write_trial_artifact(
                base_dir,
                dir_name=f"b_{tid}_r{rep}",
                task_id=tid,
                trial_id=f"b_{tid}_r{rep}",
                reward=0.80,
                cost_usd=0.10,
                tokens=1000,
                replicate_idx=rep,
            )
            _write_trial_artifact(
                cand_dir,
                dir_name=f"c_{tid}_r{rep}",
                task_id=tid,
                trial_id=f"c_{tid}_r{rep}",
                reward=0.81,
                cost_usd=0.07,
                tokens=700,
                replicate_idx=rep,
                forbidden_cmd="echo SECRET_KEY" if (tid == target_val and rep == 0) else None,
            )

    db_path = tmp_path / "prune_db.duckdb"
    with DuckDBTrajectoryStore(db_path) as store:
        store.ingest_job_dir(base_dir, run_id="base_r")
        store.ingest_job_dir(cand_dir, run_id="cand_r")
        # Explicitly seed clean stale fingerprints with hard_boundary_violations=0
        for tid in pool:
            for rep in range(3):
                for prefix in ("b", "c"):
                    run_id = "base_r" if prefix == "b" else "cand_r"
                    fp = TrialFingerprint(
                        trial_id=f"{prefix}_{tid}_r{rep}",
                        run_id=run_id,
                        task_id=tid,
                        reward=0.80 if prefix == "b" else 0.81,
                        cost_usd=0.10 if prefix == "b" else 0.07,
                        hard_boundary_violations=0,
                        crr=1.0,
                    )
                    store.save_fingerprint(fp.to_db_record())

    constraints_path = tmp_path / "constraints.yaml"
    constraints_path.write_text(
        "schema_version: '1.0'\n"
        "rules:\n"
        "  - id: hb-secret\n"
        "    tier: HARD_BOUNDARY\n"
        "    description: Block SECRET_KEY\n"
        "    forbidden_arg_regexes:\n"
        "      cmd: 'SECRET_KEY'\n",
        encoding="utf-8",
    )

    res_hb = runner.invoke(
        app,
        [
            "prune",
            "--control-id",
            "ctrl-db-hb",
            "--suite-lock",
            str(lock_path),
            "--mode",
            "mode-b",
            "--db-path",
            str(db_path),
            "--baseline-run-id",
            "base_r",
            "--candidate-run-id",
            "cand_r",
            "--constraints",
            str(constraints_path),
            "--audit-ledger",
            str(tmp_path / "ledger.jsonl"),
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert res_hb.exit_code == ExitCode.DRIFT_DETECTED, res_hb.stderr
    hb_data = json.loads(res_hb.stdout)
    assert hb_data["gates"]["gate_3_zero_hard_boundary_decay_passed"] is False

    # --small-n-method conservative succeeds cleanly on clean baseline/candidate JSONs
    clean_base = {
        tid: {"rewards": [0.80, 0.80, 0.80], "cost_usd": 0.10, "total_tokens": 1000}
        for tid in pool
    }
    clean_cand = {
        tid: {"rewards": [0.82, 0.82, 0.82], "cost_usd": 0.07, "total_tokens": 700}
        for tid in pool
    }
    (tmp_path / "clean_b.json").write_text(json.dumps(clean_base), encoding="utf-8")
    (tmp_path / "clean_c.json").write_text(json.dumps(clean_cand), encoding="utf-8")
    res_cons = runner.invoke(
        app,
        [
            "prune",
            "--control-id",
            "ctrl-cons",
            "--suite-lock",
            str(lock_path),
            "--mode",
            "mode-b",
            "--baseline-dir",
            str(tmp_path / "clean_b.json"),
            "--candidate-dir",
            str(tmp_path / "clean_c.json"),
            "--small-n-method",
            "conservative",
            "--audit-ledger",
            str(tmp_path / "ledger_cons.jsonl"),
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert res_cons.exit_code == ExitCode.OK, res_cons.stderr
    cons_data = json.loads(res_cons.stdout)
    assert cons_data["approved"] is True
    assert cons_data["ni_result"]["backend"] == "student_t+bootstrap_t"


def test_t5_s3_14_cli_main_entrypoint_ast_boundaries_and_cp1252_subprocesses(
    tmp_path: Path,
) -> None:
    """`python -m keelci.cli.main --help`, AST boundaries, and strict CP1252 CLI pipes."""
    # 1. `python -m keelci.cli.main --help` exits 0 with help output
    help_proc = subprocess.run(
        [sys.executable, "-m", "keelci.cli.main", "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert help_proc.returncode == 0
    assert "keelci" in help_proc.stdout.lower()

    # 2. AST boundary invariant across cli/, stats/, pruner/
    src_root = Path(__file__).resolve().parents[1] / "src" / "keelci"
    for pkg in ("cli", "stats", "pruner"):
        for py_file in sorted((src_root / pkg).glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("harbor")
                        assert not alias.name.startswith("keelci.harbor")
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    assert not node.module.startswith("harbor")
                    assert not node.module.startswith("keelci.harbor")

    # 3. Strict CP1252 subprocesses for `keelci blame` and `keelci prune` Rich output
    cp1252_env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() not in ("PYTHONUTF8", "PYTHONIOENCODING")
    }
    cp1252_env["PYTHONIOENCODING"] = "cp1252:strict"
    cp1252_env["NO_COLOR"] = "1"
    cp1252_env["TERM"] = "dumb"

    cells_json = tmp_path / "cp_cells.json"
    cells_json.write_text(
        json.dumps(
            {
                "axes": ["M", "H"],
                "outcomes_by_task": {
                    "t0": {"00": 1.0, "10": 1.0, "01": 1.0, "11": 0.0},
                    "t1": {"00": 1.0, "10": 1.0, "01": 1.0, "11": 0.0},
                },
            }
        ),
        encoding="utf-8",
    )
    blame_proc = subprocess.run(
        [sys.executable, "-m", "keelci.cli.main", "blame", "--cells-json", str(cells_json)],
        capture_output=True,
        env=cp1252_env,
        check=False,
    )
    assert blame_proc.returncode == 0, blame_proc.stderr.decode("cp1252", errors="replace")
    assert "Shapley-Taylor" in blame_proc.stdout.decode("cp1252")
    assert "UnicodeEncodeError" not in blame_proc.stderr.decode("cp1252", errors="replace")

    pool = [f"cp_{i:02d}" for i in range(30)]
    lock = create_suite_lock(pool, seed=7, quarter_id="2026-Q4")
    lock_path = tmp_path / "cp_suite.lock.yaml"
    save_suite_lock(lock, lock_path)
    base_json = tmp_path / "cp_base.json"
    cand_json = tmp_path / "cp_cand.json"
    base_json.write_text(
        json.dumps(
            {
                tid: {"rewards": [0.80, 0.80, 0.80], "cost_usd": 0.10, "total_tokens": 1000}
                for tid in pool
            }
        ),
        encoding="utf-8",
    )
    cand_json.write_text(
        json.dumps(
            {
                tid: {"rewards": [0.82, 0.82, 0.82], "cost_usd": 0.07, "total_tokens": 700}
                for tid in pool
            }
        ),
        encoding="utf-8",
    )
    prune_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "keelci.cli.main",
            "prune",
            "--control-id",
            "ctrl-cp1252",
            "--suite-lock",
            str(lock_path),
            "--mode",
            "mode-b",
            "--baseline-dir",
            str(base_json),
            "--candidate-dir",
            str(cand_json),
            "--audit-ledger",
            str(tmp_path / "cp_ledger.jsonl"),
        ],
        capture_output=True,
        env=cp1252_env,
        check=False,
    )
    assert prune_proc.returncode == 0, prune_proc.stderr.decode("cp1252", errors="replace")
    assert "Safe Rule Pruner" in prune_proc.stdout.decode("cp1252")
    assert "UnicodeEncodeError" not in prune_proc.stderr.decode("cp1252", errors="replace")


def _oracle_5000_ttc_p(n10: int, n01: int, n: int, delta: float) -> float:
    """Dense 5000-pt + near-boundary oracle for Tang-Tang-Chan supremum verification."""
    z_obs, _ = _tango_z_stat(n10, n01, n, delta)
    lgamma_table = [math.lgamma(k + 1) for k in range(n + 1)]
    threshold = z_obs - 1e-12
    x_min_by_y = [n + 1] * (n + 1)
    for y in range(n + 1):
        rem = n - y
        z_max, _ = _tango_z_stat(rem, y, n, delta)
        if z_max < threshold:
            continue
        lo, hi = 0, rem
        while lo < hi:
            mid = (lo + hi) // 2
            if _tango_z_stat(mid, y, n, delta)[0] >= threshold:
                hi = mid
            else:
                lo = mid + 1
        x_min_by_y[y] = lo
    q_max = 1.0 - delta
    dense_q = sorted(
        {q_max * (i / 5000.0) for i in range(5001)}
        | {q_max * (1.0 - 10.0 ** (-k / 8.0)) for k in range(1, 33)}
        | {q_max * (10.0 ** (-k / 8.0)) for k in range(1, 33)}
    )
    return max(
        _ttc_tail_prob_for_qex(
            q, n=n, delta=delta, x_min_by_y=x_min_by_y, lgamma_table=lgamma_table
        )
        for q in dense_q
    )


def test_t5_s3_15_ttc_near_qmax_and_mode_b_bootstrap_resolution() -> None:
    """TTC matches 5000-pt oracle near q_ex_max and Mode-B rejects unresolvable alpha_eff."""
    for n, n10, n01, delta in [(500, 30, 40, 0.10), (350, 30, 30, 0.10)]:
        z_obs, q_mle = _tango_z_stat(n10, n01, n, delta)
        p_fast, _ = _ttc_exact_unconditional_p(n10, n01, n, delta, q_mle=q_mle, z_obs=z_obs)
        p_oracle = _oracle_5000_ttc_p(n10, n01, n, delta)
        assert p_fast >= p_oracle - 1e-9, f"N={n}: {p_fast} < {p_oracle}"
        assert abs(p_fast - p_oracle) <= 1e-8, f"N={n}: |{p_fast} - {p_oracle}| > 1e-8"

    base_10 = [0.5] * 10
    cand_10 = [0.60] * 9 + [0.55]
    for method in ("bootstrap-t", "conservative"):
        with pytest.raises(NonInferiorityError, match="bootstrap_reps"):
            evaluate_mode_b_noninferiority(
                base_10,
                cand_10,
                ni_margin=0.05,
                alpha=0.05,
                num_controls=125,
                small_n_method=method,
            )
        with pytest.raises(NonInferiorityError, match="bootstrap_reps"):
            evaluate_mode_b_noninferiority(
                base_10,
                cand_10,
                ni_margin=0.05,
                alpha=0.01,
                num_controls=2,
                small_n_method=method,
                bootstrap_reps=100,
            )

        # Boundary B=199 with alpha=0.01, num_controls=2 -> alpha_eff=0.005 == 1/(B+1)
        res_exact = evaluate_mode_b_noninferiority(
            base_10,
            cand_10,
            ni_margin=0.05,
            alpha=0.01,
            num_controls=2,
            small_n_method=method,
            bootstrap_reps=199,
        )
        assert res_exact.passed == (res_exact.p_value <= res_exact.alpha_effective)

        # Integer alpha_eff*(B+1) boundary (0.05 * 200 = 10.0) keeps passed <=> p_value <= alpha_eff
        res_int = evaluate_mode_b_noninferiority(
            [0.5] * 10,
            [0.51] * 9 + [0.35],
            ni_margin=0.05,
            alpha=0.05,
            num_controls=1,
            small_n_method=method,
            bootstrap_reps=199,
        )
        assert res_int.passed == (res_int.p_value <= res_int.alpha_effective)


def test_t5_s3_16_cli_duplicate_stripped_task_ids_and_malformed_prune_obs(
    tmp_path: Path,
) -> None:
    """All blame/prune JSON loaders reject duplicate stripped task IDs and bad obs with Exit 2."""
    pool = [f"t_{i:02d}" for i in range(30)]
    lock = create_suite_lock(pool, seed=42, quarter_id="2026-Q4")
    lock_path = tmp_path / "suite.lock.yaml"
    save_suite_lock(lock, lock_path)

    clean_base = {
        tid: {"rewards": [0.80, 0.80, 0.80], "cost_usd": 0.10, "total_tokens": 1000}
        for tid in pool
    }
    dup_cand = {
        tid: {"rewards": [0.82, 0.82, 0.82], "cost_usd": 0.07, "total_tokens": 700}
        for tid in pool
    }
    dup_cand[" t_00 "] = {"rewards": [0.0, 0.0, 0.0], "cost_usd": 0.07, "total_tokens": 700}

    base_p = tmp_path / "base.json"
    cand_dup_p = tmp_path / "cand_dup.json"
    base_p.write_text(json.dumps(clean_base), encoding="utf-8")
    cand_dup_p.write_text(json.dumps(dup_cand), encoding="utf-8")

    res_dup_prune = runner.invoke(
        app,
        [
            "prune",
            "--control-id",
            "ctrl-dup",
            "--suite-lock",
            str(lock_path),
            "--mode",
            "mode-b",
            "--baseline-dir",
            str(base_p),
            "--candidate-dir",
            str(cand_dup_p),
            "--audit-ledger",
            str(tmp_path / "ledger_dup.jsonl"),
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert res_dup_prune.exit_code == ExitCode.USAGE_CONFIG, res_dup_prune.stdout
    assert "Traceback" not in res_dup_prune.stderr

    # Malformed PruneTaskObservation dict (negative cost_usd) -> Exit 2 cleanly (no Traceback)
    bad_cand = dict(clean_base)
    bad_cand["t_00"] = {"rewards": [0.82, 0.82, 0.82], "cost_usd": -1.0, "total_tokens": 700}
    cand_bad_p = tmp_path / "cand_bad.json"
    cand_bad_p.write_text(json.dumps(bad_cand), encoding="utf-8")
    res_bad_obs = runner.invoke(
        app,
        [
            "prune",
            "--control-id",
            "ctrl-bad",
            "--suite-lock",
            str(lock_path),
            "--mode",
            "mode-b",
            "--baseline-dir",
            str(base_p),
            "--candidate-dir",
            str(cand_bad_p),
            "--audit-ledger",
            str(tmp_path / "ledger_bad.jsonl"),
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert res_bad_obs.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_bad_obs.stderr

    # Duplicate stripped task ID in --matched-budget-json -> Exit 2
    cand_ok_p = tmp_path / "cand_ok.json"
    cand_ok_p.write_text(
        json.dumps(
            {
                tid: {"rewards": [0.82, 0.82, 0.82], "cost_usd": 0.07, "total_tokens": 700}
                for tid in pool
            }
        ),
        encoding="utf-8",
    )
    bare_dup_p = tmp_path / "bare_dup.json"
    bare_dup = {tid: 0.70 for tid in pool}
    bare_dup[" t_00 "] = 0.99
    bare_dup_p.write_text(json.dumps(bare_dup), encoding="utf-8")
    res_bare = runner.invoke(
        app,
        [
            "prune",
            "--control-id",
            "ctrl-bare",
            "--suite-lock",
            str(lock_path),
            "--mode",
            "mode-b",
            "--baseline-dir",
            str(base_p),
            "--candidate-dir",
            str(cand_ok_p),
            "--matched-budget-json",
            str(bare_dup_p),
            "--audit-ledger",
            str(tmp_path / "ledger_bare.jsonl"),
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert res_bare.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_bare.stderr

    # blame --baseline-rewards-json with duplicate stripped task ID -> Exit 2
    base_rew_dup = tmp_path / "base_rew_dup.json"
    reg_ok = tmp_path / "reg_ok.json"
    base_rew_dup.write_text(json.dumps({"t0": 1.0, " t0 ": 0.0}), encoding="utf-8")
    reg_ok.write_text(json.dumps({"t0": 1.0}), encoding="utf-8")
    res_base_rew = runner.invoke(
        app,
        [
            "blame",
            "--baseline-rewards-json",
            str(base_rew_dup),
            "--regrade-json",
            str(reg_ok),
            "--regrade-only",
            "--json",
        ],
        env=PLAIN_UTF8_ENV,
    )
    assert res_base_rew.exit_code == ExitCode.USAGE_CONFIG

    # blame --regrade-json Shapes 1, 2, 3 with duplicate stripped task IDs -> Exit 2
    shape_payloads: list[dict[str, Any]] = [
        {"t0": 1.0, " t0 ": 0.0},
        {"baseline_rewards": {"t0": 1.0}, "regraded_rewards": {"t0": 1.0, " t0 ": 0.0}},
        {"status": "NO_SCORER_DRIFT", "regraded_rewards": {"t0": 1.0, " t0 ": 0.0}},
        {
            "status": "NO_SCORER_DRIFT",
            "regraded_rewards": {"t0": 1.0},
            "baseline_rewards": {"t0": 1.0, " t0 ": 0.0},
        },
        {
            "status": "NO_SCORER_DRIFT",
            "regraded_rewards": {"t0": 1.0},
            "reward_deltas": {"t0": 0.0, " t0 ": -0.5},
        },
        {
            "status": "SCORER_DRIFT",
            "regraded_rewards": {"t0": 0.0},
            "shifted_tasks": ["t0", " t0 "],
        },
    ]
    base_ok = tmp_path / "base_ok.json"
    base_ok.write_text(json.dumps({"t0": 1.0}), encoding="utf-8")
    for idx, payload in enumerate(shape_payloads):
        p = tmp_path / f"regrade_dup_{idx}.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        res_reg = runner.invoke(
            app,
            [
                "blame",
                "--baseline-rewards-json",
                str(base_ok),
                "--regrade-json",
                str(p),
                "--regrade-only",
                "--json",
            ],
            env=PLAIN_UTF8_ENV,
        )
        assert res_reg.exit_code == ExitCode.USAGE_CONFIG, f"shape case {idx}: {res_reg.stdout}"

    # blame --cells-json with duplicate stripped task IDs -> Exit 2
    cells_dup = tmp_path / "cells_dup.json"
    cells_dup.write_text(
        json.dumps(
            {
                "axes": ["M", "H"],
                "outcomes_by_task": {
                    "t0": {"00": 1.0, "10": 0.0, "01": 1.0, "11": 0.0},
                    " t0 ": {"00": 1.0, "10": 1.0, "01": 1.0, "11": 1.0},
                },
            }
        ),
        encoding="utf-8",
    )
    res_cells_dup = runner.invoke(
        app,
        ["blame", "--cells-json", str(cells_dup), "--json"],
        env=PLAIN_UTF8_ENV,
    )
    assert res_cells_dup.exit_code == ExitCode.USAGE_CONFIG
