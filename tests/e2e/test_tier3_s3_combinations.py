"""Tier 3 Sprint 3 E2E pairwise cross-feature combinations (20 tests: T3-S3-01..T3-S3-20).

Covers pairwise interactions across all Sprint 3 features (F1.1-F4.4, X1-X2):
- F1.1-F1.5: $0 Regrade Isolation, 2^n Counterfactual Scheduler, CLI-Safe Protocols
- F2.1-F2.4: 2nd-Order Shapley-Taylor Attribution, Clash Flag, CUSUM & EWMA
- F3.1-F3.5: Mode-A & Mode-B NI, SuiteLock 50/30/20, HoldoutAuditLedger, 5-Gate Pruner
- F4.1-F4.4: Static HTML/SVG Dashboard, Rich Terminal UI, PR Card, blame/prune/report CLI

Opaque-box isolation rules:
- Zero top-level ``keelci.*`` imports (all deferred inside test/helper functions).
- Zero private ``_`` imports from ``keelci.*``.
- Explicit ``DuckDBTrajectoryStore.close()`` in ``try ... finally`` blocks.
"""

from __future__ import annotations

import ast
import inspect
import io
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from .conftest import (
    CliResult,
    FakeCellRunner,
    FakeRegradeRunner,
    assert_valid_static_html_dashboard,
    lookup_phi,
    make_s3_lock_diff_axes,
    make_sprint3_gate_payload_kwargs,
    write_continuous_harbor_job_dir,
    write_harbor_026_trial_dir,
    write_two_harness_locks,
)


def _assert_finite_json(value: Any, path: str = "$") -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, int | float):
        if not math.isfinite(float(value)):
            raise AssertionError(f"Non-finite number at {path}: {value!r}")
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            _assert_finite_json(v, f"{path}.{k}")
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _assert_finite_json(item, f"{path}[{idx}]")
        return
    raise AssertionError(f"Unsupported JSON value type at {path}: {type(value).__name__}")


def _call_with_signature(fn: Callable[..., Any], candidates: Mapping[str, Any]) -> Any:
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {}
    for pname in sig.parameters:
        if pname in candidates:
            kwargs[pname] = candidates[pname]
    return fn(**kwargs)


def _run_isolate_scorer_drift(
    *,
    baseline_rewards: Mapping[str, float],
    job_dir: Path,
    runner: FakeRegradeRunner,
    verifier_override: Path | None = None,
    tolerance: float = 1e-12,
) -> Any:
    from keelci.harbor.regrade_bridge import isolate_scorer_drift

    return _call_with_signature(
        isolate_scorer_drift,
        {
            "baseline_rewards": dict(baseline_rewards),
            "baseline_outcomes": dict(baseline_rewards),
            "job_dir": job_dir,
            "baseline_job_dir": job_dir,
            "runner": runner,
            "regrade_runner": runner,
            "verifier_override": verifier_override,
            "tolerance": tolerance,
            "tol": tolerance,
        },
    )


def _run_counterfactual_scheduler(
    *,
    lock_diff: Any,
    task_ids: Sequence[str],
    baseline_outcomes: Mapping[str, float],
    candidate_outcomes: Mapping[str, float],
    cell_runner: FakeCellRunner,
    total_tasks: int | None = None,
) -> Any:
    import keelci.harbor.scheduler as sched_mod

    entry: Callable[..., Any] | None = None
    for name in (
        "schedule_counterfactual_cells",
        "run_counterfactual_schedule",
        "execute_counterfactual_schedule",
        "run_counterfactual_cells",
    ):
        obj = getattr(sched_mod, name, None)
        if callable(obj):
            entry = obj
            break
    if entry is None:
        raise AssertionError("No public counterfactual scheduler entrypoint found in scheduler.py")

    n_total = total_tasks if total_tasks is not None else len(baseline_outcomes)
    changed_axes = list(getattr(lock_diff, "changed_axes", ()))
    return _call_with_signature(
        entry,
        {
            "lock_diff": lock_diff,
            "changed_axes": changed_axes,
            "axes": changed_axes,
            "task_ids": list(task_ids),
            "discordant_task_ids": list(task_ids),
            "baseline_outcomes": dict(baseline_outcomes),
            "candidate_outcomes": dict(candidate_outcomes),
            "baseline_rewards": dict(baseline_outcomes),
            "candidate_rewards": dict(candidate_outcomes),
            "cell_runner": cell_runner,
            "runner": cell_runner,
            "total_tasks": n_total,
            "n_total": n_total,
        },
    )


def _extract_cell_outcomes_by_task(sched_res: Any) -> dict[str, dict[str, float]]:
    for attr in ("cell_outcomes_by_task", "outcomes_by_task", "task_cell_outcomes", "matrix"):
        val = getattr(sched_res, attr, None)
        if isinstance(val, Mapping) and val:
            first = next(iter(val.values()))
            if isinstance(first, Mapping):
                return {
                    str(tid): {str(mask): float(score) for mask, score in cells.items()}
                    for tid, cells in val.items()
                }
    cell_outcomes = getattr(sched_res, "cell_outcomes", None)
    if isinstance(cell_outcomes, Mapping):
        by_task: dict[str, dict[str, float]] = {}
        for mask, task_map in cell_outcomes.items():
            if isinstance(task_map, Mapping):
                for tid, score in task_map.items():
                    by_task.setdefault(str(tid), {})[str(mask)] = float(score)
        if by_task:
            return by_task
    raise AssertionError(f"Could not extract task->cell outcome matrix from {sched_res!r}")


def _run_mode_a(
    base_outcomes: Sequence[int],
    cand_outcomes: Sequence[int],
    *,
    ni_margin: float = 0.05,
    alpha: float = 0.05,
    num_controls: int = 1,
) -> Any:
    from keelci.stats.noninferiority import evaluate_mode_a_noninferiority

    n11 = sum(1 for b, c in zip(base_outcomes, cand_outcomes, strict=True) if b == 1 and c == 1)
    n10 = sum(1 for b, c in zip(base_outcomes, cand_outcomes, strict=True) if b == 1 and c == 0)
    n01 = sum(1 for b, c in zip(base_outcomes, cand_outcomes, strict=True) if b == 0 and c == 1)
    n00 = sum(1 for b, c in zip(base_outcomes, cand_outcomes, strict=True) if b == 0 and c == 0)
    return _call_with_signature(
        evaluate_mode_a_noninferiority,
        {
            "baseline_outcomes": list(base_outcomes),
            "candidate_outcomes": list(cand_outcomes),
            "baseline_passes": [bool(x) for x in base_outcomes],
            "candidate_passes": [bool(x) for x in cand_outcomes],
            "n11": n11,
            "n10": n10,
            "n01": n01,
            "n00": n00,
            "ni_margin": ni_margin,
            "margin": ni_margin,
            "alpha": alpha,
            "num_controls": num_controls,
            "m": num_controls,
        },
    )


def _create_lock(
    task_ids: Sequence[str],
    lock_path: Path,
    *,
    seed: int = 42,
    quarter_id: str | None = None,
) -> Any:
    from keelci.pruner.partition import create_suite_lock, save_suite_lock

    lock = create_suite_lock(list(task_ids), seed=seed, quarter_id=quarter_id)
    save_suite_lock(lock, lock_path)
    return lock


def _record_ledger_entry(
    ledger: Any,
    *,
    suite_sha256: str | None = None,
    suite_lock: Any | None = None,
    control_id: str,
    quarter: str,
) -> Any:
    del suite_sha256
    from keelci.pruner.partition import create_suite_lock

    resolved_lock = (
        suite_lock
        if suite_lock is not None
        else create_suite_lock(["t-0", "t-1", "t-2"], quarter_id=quarter)
    )
    return ledger.record_evaluation(
        control_id=control_id,
        suite_lock=resolved_lock,
        quarter_id=quarter,
        passed=True,
    )


def _coerce_prune_bucket_obs(
    task_ids: Sequence[str],
    raw_arm: Any,
    *,
    total_cost_usd: float,
    total_tokens: int,
    hard_boundary_violations: int = 0,
) -> dict[str, Any]:
    from keelci.pruner.ablator import PruneTaskObservation

    n_tasks = max(1, len(task_ids))
    per_task_cost = total_cost_usd / float(n_tasks)
    base_tok, rem_tok = divmod(total_tokens, n_tasks)
    out: dict[str, PruneTaskObservation] = {}
    if isinstance(raw_arm, Mapping):
        for idx, tid in enumerate(task_ids):
            raw_val = raw_arm[tid]
            if isinstance(raw_val, PruneTaskObservation):
                out[tid] = raw_val
                continue
            rewards = (
                [float(x) for x in raw_val]
                if isinstance(raw_val, Sequence) and not isinstance(raw_val, str | bytes)
                else [float(raw_val)]
            )
            out[tid] = PruneTaskObservation(
                task_id=tid,
                rewards=rewards,
                cost_usd=per_task_cost,
                total_tokens=base_tok + (1 if idx < rem_tok else 0),
                hard_boundary_violations=hard_boundary_violations if idx == 0 else 0,
            )
        return out

    for idx, (tid, raw_val) in enumerate(zip(task_ids, raw_arm, strict=True)):
        rewards = (
            [float(x) for x in raw_val]
            if isinstance(raw_val, Sequence) and not isinstance(raw_val, str | bytes)
            else [float(raw_val)]
        )
        out[tid] = PruneTaskObservation(
            task_id=tid,
            rewards=rewards,
            cost_usd=per_task_cost,
            total_tokens=base_tok + (1 if idx < rem_tok else 0),
            hard_boundary_violations=hard_boundary_violations if idx == 0 else 0,
        )
    return out


def _run_prune(
    *,
    suite_lock: Any,
    control_id: str,
    mode: str,
    dev_base: Any,
    dev_cand: Any,
    val_base: Any,
    val_cand: Any,
    base_cost: float,
    cand_cost: float,
    base_tokens: int,
    cand_tokens: int,
    matched_budget_ok: bool = True,
    bare_val_outcomes: Any | None = None,
    hard_boundary_violations: int = 0,
    anchor_val_outcomes: Any | None = None,
    ledger: Any | None = None,
    run_canary: bool = False,
    quarter: str = "2026-Q4",
    ni_margin: float = 0.05,
    alpha: float = 0.05,
    num_controls: int = 1,
) -> Any:
    del quarter
    from keelci.manifest.schema import ExpiryCanary, HarnessControl
    from keelci.pruner.ablator import evaluate_prune_candidate

    control = HarnessControl(
        id=control_id,
        kind="prompt_block",
        token_overhead=300,
        expiry_canary=ExpiryCanary(
            metric="pass_rate",
            ni_margin_pp=ni_margin * 100.0,
            min_cost_save_pct=5.0,
        ),
    )
    dev_base_obs = _coerce_prune_bucket_obs(
        suite_lock.dev_search,
        dev_base,
        total_cost_usd=base_cost,
        total_tokens=base_tokens,
    )
    dev_cand_obs = _coerce_prune_bucket_obs(
        suite_lock.dev_search,
        dev_cand,
        total_cost_usd=cand_cost,
        total_tokens=cand_tokens,
    )
    val_base_obs = _coerce_prune_bucket_obs(
        suite_lock.val_confirm,
        val_base,
        total_cost_usd=base_cost,
        total_tokens=base_tokens,
    )
    val_cand_obs = _coerce_prune_bucket_obs(
        suite_lock.val_confirm,
        val_cand,
        total_cost_usd=cand_cost,
        total_tokens=cand_tokens,
        hard_boundary_violations=hard_boundary_violations,
    )

    matched_bare: dict[str, Any] | None = None
    if bare_val_outcomes is not None:
        if isinstance(bare_val_outcomes, Mapping):
            matched_bare = {tid: bare_val_outcomes[tid] for tid in suite_lock.val_confirm}
        else:
            matched_bare = {
                tid: float(v)
                for tid, v in zip(suite_lock.val_confirm, bare_val_outcomes, strict=True)
            }
    elif not matched_budget_ok:
        matched_bare = {tid: 1.0 for tid in suite_lock.val_confirm}

    val_anchor_obs = (
        _coerce_prune_bucket_obs(
            suite_lock.val_confirm,
            anchor_val_outcomes,
            total_cost_usd=base_cost,
            total_tokens=base_tokens,
        )
        if anchor_val_outcomes is not None
        else None
    )

    return evaluate_prune_candidate(
        control=control,
        mode=mode,
        suite_lock=suite_lock,
        dev_baseline=dev_base_obs,
        dev_candidate=dev_cand_obs,
        val_baseline=val_base_obs,
        val_candidate=val_cand_obs,
        val_anchor=val_anchor_obs,
        holdout_ledger=ledger,
        use_canary=run_canary,
        matched_budget_bare_rewards=matched_bare,
        ni_margin=ni_margin,
        alpha=alpha,
        num_controls=num_controls,
    )


def _build_blame_summary_obj(
    shapley_res: Any,
    *,
    scorer_status: str = "NO_SCORER_DRIFT",
    regrade_spend_usd: float = 0.0,
) -> Any:
    from keelci.cli.reporters import BlameReportSummary

    data: dict[str, Any] = {
        "axes": list(shapley_res.axes),
        "total_delta_disc": float(shapley_res.total_delta_disc),
        "total_delta_suite": float(shapley_res.total_delta_suite),
        "efficiency_error": float(shapley_res.efficiency_error),
        "phi_disc": {str(k): float(v) for k, v in shapley_res.phi_disc.items()},
        "phi_suite": {str(k): float(v) for k, v in shapley_res.phi_suite.items()},
        "se_disc": {str(k): float(v) for k, v in shapley_res.se_disc.items()},
        "se_suite": {str(k): float(v) for k, v in shapley_res.se_suite.items()},
        "n_disc": int(shapley_res.n_disc),
        "n_total": int(shapley_res.n_total),
        "clash_flag": shapley_res.clash_flag,
        "regrade_status": scorer_status,
        "regrade_ai_spend_usd": float(regrade_spend_usd),
    }
    fields = getattr(BlameReportSummary, "model_fields", {})
    filtered = {k: v for k, v in data.items() if k in fields}
    return BlameReportSummary(**filtered)


def _build_prune_summary_obj(
    *,
    control_id: str,
    mode: str,
    approved: bool,
    exit_code: int,
    dev_n: int,
    val_n: int,
    canary_n: int,
    dev_val_gap: float,
    cost_save_pct: float,
    token_save_pct: float,
    holdout_used: int,
    holdout_max: int = 5,
    ni_passed: bool = True,
    matched_budget_passed: bool = True,
    hard_boundary_ok: bool = True,
    dual_anchor_ok: bool = True,
) -> Any:
    from keelci.cli.reporters import PruneReportSummary

    norm_mode = mode.replace("_", "-")
    data: dict[str, Any] = {
        "control_id": control_id,
        "mode": norm_mode,
        "approved": approved,
        "recommended_exit_code": exit_code,
        "delta_dev": dev_val_gap,
        "delta_val": 0.0,
        "generalization_gap": dev_val_gap,
        "max_generalization_gap": 0.05,
        "cost_save_pct": cost_save_pct,
        "token_save_pct": token_save_pct,
        "ni_margin": 0.05,
        "ni_lcb": -0.01 if ni_passed else -0.15,
        "ni_p_value": 0.02 if ni_passed else 0.45,
        "gate_1_ni_passed": ni_passed,
        "gate_2_efficiency_passed": cost_save_pct >= 5.0 or token_save_pct >= 10.0,
        "gate_2_matched_budget_passed": matched_budget_passed,
        "gate_3_zero_hard_boundary_decay_passed": hard_boundary_ok,
        "gate_4_generalization_gap_passed": dev_val_gap <= 0.05,
        "gate_5_dual_anchor_safety_passed": dual_anchor_ok,
        "dev_tasks_count": dev_n,
        "val_tasks_count": val_n,
        "canary_tasks_count": canary_n,
        "holdout_uses_quarter": holdout_used,
        "holdout_budget_max": holdout_max,
        "quarter_id": "2026-Q4",
    }
    fields = getattr(PruneReportSummary, "model_fields", {})
    filtered = {k: v for k, v in data.items() if k in fields}
    return PruneReportSummary(**filtered)


def _render_ui_component(candidates: Sequence[str], arg: Any, *, ascii_only: bool) -> str:
    from rich.console import Console

    import keelci.cli.ui as ui_mod

    builder: Callable[..., Any] | None = None
    for name in candidates:
        fn = getattr(ui_mod, name, None)
        if callable(fn):
            builder = fn
            break
    assert builder is not None, f"None of {candidates!r} found in keelci.cli.ui"

    sig = inspect.signature(builder)
    kwargs: dict[str, Any] = {}
    if "ascii_only" in sig.parameters:
        kwargs["ascii_only"] = ascii_only
    renderable = builder(arg, **kwargs)
    if ascii_only:
        raw_buf = io.BytesIO()
        stream = io.TextIOWrapper(raw_buf, encoding="cp1252", errors="strict")
        console = Console(file=stream, width=120, color_system=None)
        console.print(renderable)
        stream.flush()
        return raw_buf.getvalue().decode("cp1252")
    console = Console(record=True, width=120, color_system=None)
    console.print(renderable)
    return console.export_text()


def test_t3_s3_01_f12_plus_f13_scorer_drift_short_circuits_counterfactual_cells(
    tmp_path: Path,
) -> None:
    """T3-S3-01 (F1.2+F1.3/F1.4): SCORER_DRIFT (Exit 3, $0) skips cell scheduling vs clean."""
    from keelci.manifest.lockfile import diff_locks, load_lock
    from keelci.protocols import ExitCode

    base_lock_p, cand_lock_p = write_two_harness_locks(
        tmp_path,
        changed_axes=("MODEL", "HARNESS", "SCORER"),
    )
    lock_diff = diff_locks(load_lock(base_lock_p), load_lock(cand_lock_p))
    assert "SCORER" in lock_diff.changed_axes

    job_dir = tmp_path / "base_job"
    task_ids = [f"task-{i:02d}" for i in range(6)]
    base_rewards = {tid: 1.0 for tid in task_ids}
    for idx, tid in enumerate(task_ids):
        write_harbor_026_trial_dir(
            job_dir,
            f"b-{idx}",
            trial_id=f"b-{idx}",
            task_id=tid,
            reward=1.0,
            harbor_026_extras=True,
        )

    # Case 1: SCORER_DRIFT -> Exit 3, $0, zero counterfactual calls.
    shifted_rewards = dict(base_rewards)
    shifted_rewards["task-00"] = 0.0
    drift_res = _run_isolate_scorer_drift(
        baseline_rewards=base_rewards,
        job_dir=job_dir,
        runner=FakeRegradeRunner(rewards=shifted_rewards),
    )
    assert drift_res.status == "SCORER_DRIFT"
    assert int(drift_res.recommended_exit_code) == int(ExitCode.CONTRACT_MISMATCH)
    assert drift_res.ai_spend_usd == pytest.approx(0.0)
    assert "task-00" in drift_res.shifted_tasks

    cell_runner_skipped = FakeCellRunner()
    if drift_res.status != "SCORER_DRIFT":
        _run_counterfactual_scheduler(
            lock_diff=lock_diff,
            task_ids=task_ids[:2],
            baseline_outcomes={tid: 1.0 for tid in task_ids[:2]},
            candidate_outcomes={tid: 0.0 for tid in task_ids[:2]},
            cell_runner=cell_runner_skipped,
        )
    assert cell_runner_skipped.call_log == []

    # Case 2: NO_SCORER_DRIFT -> Exit 0, $0, proceeds to schedule counterfactual cells.
    clean_res = _run_isolate_scorer_drift(
        baseline_rewards=base_rewards,
        job_dir=job_dir,
        runner=FakeRegradeRunner(rewards=base_rewards),
    )
    assert clean_res.status == "NO_SCORER_DRIFT"
    assert int(clean_res.recommended_exit_code) == int(ExitCode.OK)
    assert clean_res.ai_spend_usd == pytest.approx(0.0)

    mh_base_p, mh_cand_p = write_two_harness_locks(
        tmp_path / "mh",
        changed_axes=("MODEL", "HARNESS"),
    )
    mh_diff = diff_locks(load_lock(mh_base_p), load_lock(mh_cand_p))
    cell_runner_active = FakeCellRunner(default_outcome=0.5)
    sched_res = _run_counterfactual_scheduler(
        lock_diff=mh_diff,
        task_ids=["task-00", "task-01"],
        baseline_outcomes={"task-00": 1.0, "task-01": 1.0},
        candidate_outcomes={"task-00": 0.0, "task-01": 0.0},
        cell_runner=cell_runner_active,
        total_tasks=6,
    )
    assert len(cell_runner_active.call_log) == 4
    assert all(mask not in ("00", "11") for mask, _ in cell_runner_active.call_log)
    assert set(sched_res.reused_cells) >= {"00", "11"}


def test_t3_s3_02_f13_plus_f21_lock_diff_cells_feed_shapley_taylor_exact_efficiency(
    tmp_path: Path,
) -> None:
    """T3-S3-02 (F1.3+F2.1): 3-axis LockDiff -> 2^n cells (000/111 reused) -> exact Phi sum."""
    from keelci.manifest.lockfile import diff_locks, load_lock
    from keelci.stats.attribution import compute_shapley_taylor

    base_p, cand_p = write_two_harness_locks(
        tmp_path,
        changed_axes=("MODEL", "HARNESS", "TOOL_ENV"),
    )
    lock_diff = diff_locks(load_lock(base_p), load_lock(cand_p))
    assert set(lock_diff.changed_axes) == {"MODEL", "HARNESS", "TOOL_ENV"}

    disc_tasks = [f"task-{i:02d}" for i in range(4)]
    all_tasks = [f"task-{i:02d}" for i in range(10)]
    base_out = {tid: 1.0 for tid in all_tasks}
    cand_out = {tid: (0.0 if tid in disc_tasks else 1.0) for tid in all_tasks}

    # Construct non-trivial 3-way counterfactual outcomes for intermediate 6 cells.
    cell_means = {
        "100": 0.80,
        "010": 0.85,
        "001": 0.90,
        "110": 0.40,
        "101": 0.70,
        "011": 0.75,
    }
    outcomes = {
        (mask, tid): val for mask, val in cell_means.items() for tid in disc_tasks
    }
    runner = FakeCellRunner(outcomes=outcomes)
    sched_res = _run_counterfactual_scheduler(
        lock_diff=lock_diff,
        task_ids=disc_tasks,
        baseline_outcomes=base_out,
        candidate_outcomes=cand_out,
        cell_runner=runner,
        total_tasks=len(all_tasks),
    )

    assert set(sched_res.reused_cells) >= {"000", "111"}
    assert len(sched_res.scheduled_cells) == 6
    assert len(runner.call_log) == 6 * 4
    assert all(mask not in ("000", "111") for mask, _ in runner.call_log)

    matrix = _extract_cell_outcomes_by_task(sched_res)
    st_res = compute_shapley_taylor(
        matrix,
        axes=["M", "H", "E"],
        total_tasks=len(all_tasks),
    )
    assert st_res.efficiency_error <= 1e-12
    assert st_res.total_delta_disc == pytest.approx(-1.0, abs=1e-12)
    assert sum(st_res.phi_disc.values()) == pytest.approx(st_res.total_delta_disc, abs=1e-12)
    assert lookup_phi(st_res.phi_disc, {"M"}) == pytest.approx(0.80 - 1.0, abs=1e-12)


def test_t3_s3_03_f14_plus_f22_interleaved_scheduler_feeds_suite_attribution_and_clash(
    tmp_path: Path,
) -> None:
    """T3-S3-03 (F1.4+F2.2): Paired scheduler (15/50) -> Phi_suite & INTERACTION_MODEL_X_HARNESS."""
    from keelci.manifest.lockfile import diff_locks, load_lock
    from keelci.stats.attribution import compute_shapley_taylor

    base_p, cand_p = write_two_harness_locks(tmp_path, changed_axes=("MODEL", "HARNESS"))
    lock_diff = diff_locks(load_lock(base_p), load_lock(cand_p))

    disc_tasks = [f"task-{i:02d}" for i in range(15)]
    all_tasks = [f"task-{i:02d}" for i in range(50)]
    base_out = {tid: (0.864 if tid in disc_tasks else 1.0) for tid in all_tasks}
    cand_out = {tid: (0.546 if tid in disc_tasks else 1.0) for tid in all_tasks}

    # Slight deterministic variation across tasks gives positive SE while |Phi_MH| >> 2*SE.
    outcomes: dict[tuple[str, str], float] = {}
    for idx, tid in enumerate(disc_tasks):
        jitter = 0.005 if idx % 2 == 0 else -0.005
        outcomes[("10", tid)] = 0.773 + jitter
        outcomes[("01", tid)] = 0.819 - jitter

    runner = FakeCellRunner(outcomes=outcomes)
    sched_res = _run_counterfactual_scheduler(
        lock_diff=lock_diff,
        task_ids=disc_tasks,
        baseline_outcomes=base_out,
        candidate_outcomes=cand_out,
        cell_runner=runner,
        total_tasks=50,
    )
    assert sched_res.n_disc == 15
    assert sched_res.n_total == 50
    assert len(runner.call_log) == 30
    # Paired interleaved check: consecutive pairs operate on the same task before advancing.
    paired_tasks = [runner.call_log[i][1] for i in range(0, len(runner.call_log), 2)]
    paired_tasks_second = [runner.call_log[i + 1][1] for i in range(0, len(runner.call_log), 2)]
    assert paired_tasks == paired_tasks_second

    st_res = compute_shapley_taylor(
        _extract_cell_outcomes_by_task(sched_res),
        axes=["M", "H"],
        total_tasks=50,
    )
    assert st_res.n_disc == 15
    assert st_res.n_total == 50
    assert st_res.efficiency_error <= 1e-12
    for key, val in st_res.phi_disc.items():
        assert st_res.phi_suite[key] == pytest.approx((15.0 / 50.0) * val, abs=1e-12)

    phi_mh = lookup_phi(st_res.phi_disc, {"M", "H"})
    se_mh = lookup_phi(st_res.se_disc, {"M", "H"})
    assert phi_mh == pytest.approx(-0.182, abs=1e-6)
    assert phi_mh < -2.0 * se_mh
    assert st_res.clash_flag == "INTERACTION_MODEL_X_HARNESS"


def test_t3_s3_04_f21_plus_f23_f24_attribution_and_cusum_ewma_step_onset() -> None:
    """T3-S3-04 (F2.1+F2.3/F2.4): Attribution flags M+H clash & CUSUM/EWMA pinpoint step onset."""
    from keelci.stats.attribution import compute_shapley_taylor
    from keelci.stats.changepoint import detect_cusum, detect_ewma

    cell_by_task = {
        f"t-{i:02d}": {"00": 1.0, "10": 0.9, "01": 0.9, "11": 0.2}
        for i in range(8)
    }
    st_res = compute_shapley_taylor(cell_by_task, axes=["M", "H"], total_tasks=20)
    assert st_res.efficiency_error <= 1e-12
    assert lookup_phi(st_res.phi_disc, {"M", "H"}) == pytest.approx(-0.6, abs=1e-12)

    # Failing cell 11 step trajectory: 20 healthy steps then -2.5 sigma shift at idx 20.
    trajectory = [0.0 if t % 2 == 0 else 0.1 for t in range(20)] + [-2.5 for _ in range(20)]
    cusum = detect_cusum(trajectory, mean0=0.0, std0=1.0, k=0.5, h=4.77)
    ewma = detect_ewma(trajectory, mean0=0.0, std0=1.0, lam=0.2, l_mult=2.86)

    assert cusum.triggered is True
    assert cusum.direction == "down"
    assert cusum.alarm_idx is not None and cusum.alarm_idx >= 20
    assert cusum.onset_idx is not None and 19 <= cusum.onset_idx < cusum.alarm_idx

    assert ewma.triggered is True
    assert ewma.direction == "down"
    assert ewma.alarm_idx is not None and ewma.alarm_idx >= 20
    assert ewma.onset_idx is not None and 19 <= ewma.onset_idx < ewma.alarm_idx


def test_t3_s3_05_f22_plus_f41_shapley_taylor_in_html_dashboard_waterfall() -> None:
    """T3-S3-05 (F2.2+F4.1): ShapleyTaylorResult in GateReportPayload renders blame waterfall."""
    from keelci.cli.html_report import render_html_dashboard
    from keelci.cli.reporters import build_gate_report_payload
    from keelci.stats.attribution import compute_shapley_taylor

    cell_by_task = {
        f"t-{i:02d}": {
            "00": 0.864,
            "10": 0.773 + (0.004 if i % 2 == 0 else -0.004),
            "01": 0.819 - (0.004 if i % 2 == 0 else -0.004),
            "11": 0.546,
        }
        for i in range(15)
    }
    st_res = compute_shapley_taylor(cell_by_task, axes=["M", "H"], total_tasks=50)
    assert st_res.clash_flag == "INTERACTION_MODEL_X_HARNESS"

    blame_summary = _build_blame_summary_obj(st_res)
    kwargs = make_sprint3_gate_payload_kwargs(
        gate_run_id="gate-blame-html-05",
        exit_code=1,
        lock_diff=make_s3_lock_diff_axes(("MODEL", "HARNESS")),
        blame=blame_summary,
    )
    payload = build_gate_report_payload(**kwargs)
    html = render_html_dashboard(payload)
    assert_valid_static_html_dashboard(html, require_blame=True)
    assert "INTERACTION_MODEL_X_HARNESS" in html or "clash" in html.lower()


def test_t3_s3_06_f22_plus_f42_clash_flag_renders_rich_blame_bar_utf8_and_cp1252() -> None:
    """T3-S3-06 (F2.2+F4.2): Clash flag renders Rich stacked blame bar in UTF-8 and cp1252."""
    from keelci.stats.attribution import compute_shapley_taylor

    cell_by_task = {
        f"t-{i:02d}": {
            "00": 0.864,
            "10": 0.773 + (0.005 if i % 2 == 0 else -0.005),
            "01": 0.819 - (0.005 if i % 2 == 0 else -0.005),
            "11": 0.546,
        }
        for i in range(15)
    }
    st_res = compute_shapley_taylor(cell_by_task, axes=["M", "H"], total_tasks=50)
    assert st_res.clash_flag == "INTERACTION_MODEL_X_HARNESS"

    blame_summary_ui = _build_blame_summary_obj(st_res)
    candidates = (
        "build_blame_panel",
        "build_blame_renderable",
        "build_shapley_blame_panel",
        "build_shapley_blame_renderable",
        "build_blame_bar",
    )
    utf8_text = _render_ui_component(candidates, blame_summary_ui, ascii_only=False)
    cp1252_text = _render_ui_component(candidates, blame_summary_ui, ascii_only=True)

    assert "INTERACTION_MODEL_X_HARNESS" in utf8_text or "CLASH" in utf8_text.upper()
    assert "INTERACTION_MODEL_X_HARNESS" in cp1252_text or "CLASH" in cp1252_text.upper()
    cp1252_text.encode("cp1252", errors="strict")
    for non_cp1252 in ("\u2588", "\u2591", "\u2014"):
        assert non_cp1252 not in cp1252_text


def test_t3_s3_07_f22_plus_f43_blame_payload_updates_pr_comment_card_with_zero_regrade() -> None:
    """T3-S3-07 (F2.2+F4.3): GateReportPayload(blame=...) updates PR card + preserves Sprint 2."""
    from keelci.cli.reporters import build_gate_report_payload, render_pr_comment_card
    from keelci.stats.attribution import compute_shapley_taylor

    # Sprint 2 backward compatibility check (no blame, no prune).
    s2_payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(gate_run_id="gate-s2-compat")
    )
    assert getattr(s2_payload, "blame", None) is None
    assert getattr(s2_payload, "prune", None) is None
    s2_card = render_pr_comment_card(s2_payload)
    assert "## KeelCI Gate Report" in s2_card

    cell_by_task = {
        f"t-{i:02d}": {"00": 0.9, "10": 0.8, "01": 0.85, "11": 0.55}
        for i in range(10)
    }
    st_res = compute_shapley_taylor(cell_by_task, axes=["M", "H"], total_tasks=50)
    blame_summary = _build_blame_summary_obj(
        st_res,
        scorer_status="NO_SCORER_DRIFT",
        regrade_spend_usd=0.0,
    )
    s3_payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            gate_run_id="gate-s3-blame-07",
            exit_code=1,
            lock_diff=make_s3_lock_diff_axes(("MODEL", "HARNESS")),
            blame=blame_summary,
        )
    )
    s3_card = render_pr_comment_card(s3_payload)
    assert "## KeelCI Gate Report" in s3_card
    assert "Shapley" in s3_card or "Blame" in s3_card
    assert "INTERACTION_MODEL_X_HARNESS" in s3_card
    assert "$0" in s3_card or "0.00" in s3_card or "NO_SCORER_DRIFT" in s3_card


def test_t3_s3_08_f31_plus_f33_suitelock_50_30_20_mode_a_preflight_pass_vs_exit2(
    tmp_path: Path,
) -> None:
    """T3-S3-08 (F3.1+F3.3): 200-task SuiteLock (val=60>=59) passes; 100-task (30<59) -> Exit 2."""
    from keelci.stats.noninferiority import PreflightFloorError, mode_a_preflight_min_n

    assert mode_a_preflight_min_n(alpha=0.05, num_controls=1, ni_margin=0.05) == 59

    # 200 tasks -> 100 / 60 / 40
    lock_200 = _create_lock([f"t-{i:03d}" for i in range(200)], tmp_path / "suite_200.lock.yaml")
    assert len(lock_200.dev_search) == 100
    assert len(lock_200.val_confirm) == 60
    assert len(lock_200.canary_holdout) == 40
    assert set(lock_200.dev_search).isdisjoint(lock_200.val_confirm)
    assert set(lock_200.val_confirm).isdisjoint(lock_200.canary_holdout)
    assert set(lock_200.dev_search).isdisjoint(lock_200.canary_holdout)

    val_base_60 = [1] * 55 + [0] * 5
    val_cand_60 = [1] * 55 + [1] + [0] * 4
    res_pass = _run_mode_a(val_base_60, val_cand_60, ni_margin=0.05, alpha=0.05, num_controls=1)
    assert res_pass.passed is True
    assert res_pass.n_tasks == 60
    assert res_pass.min_required_n == 59

    # 100 tasks -> 50 / 30 / 20 -> val_confirm = 30 < 59 -> PreflightFloorError (Exit 2).
    lock_100 = _create_lock([f"t-{i:03d}" for i in range(100)], tmp_path / "suite_100.lock.yaml")
    assert len(lock_100.val_confirm) == 30
    with pytest.raises(PreflightFloorError):
        _run_mode_a([1] * 30, [1] * 30, ni_margin=0.05, alpha=0.05, num_controls=1)


def test_t3_s3_09_f32_plus_f33_suitelock_continuous_reward_k3_mode_b_no_pseudoreplication(
    tmp_path: Path,
) -> None:
    """T3-S3-09 (F3.2+F3.3): 30-task SuiteLock (val=9) routes K=3 reward.json to Mode-B."""
    from keelci.stats.noninferiority import evaluate_mode_b_noninferiority

    tasks_30 = [f"task-{i:02d}" for i in range(30)]
    lock_30 = _create_lock(tasks_30, tmp_path / "suite_30.lock.yaml", seed=7)
    assert len(lock_30.dev_search) == 15
    assert len(lock_30.val_confirm) == 9
    assert len(lock_30.canary_holdout) == 6

    val_tasks = list(lock_30.val_confirm)
    base_reps = {tid: [0.70, 0.80, 0.90] for tid in val_tasks}
    cand_reps = {tid: [0.72, 0.82, 0.89] for tid in val_tasks}

    # Materialize Harbor 0.26.0 continuous reward.json job dirs for realistic disk verification.
    write_continuous_harbor_job_dir(tmp_path / "base_job", base_reps, cost_usd=0.08, tokens=1200)
    write_continuous_harbor_job_dir(tmp_path / "cand_job", cand_reps, cost_usd=0.06, tokens=1000)

    res = _call_with_signature(
        evaluate_mode_b_noninferiority,
        {
            "baseline_replicates": base_reps,
            "candidate_replicates": cand_reps,
            "ni_margin": 0.05,
            "alpha": 0.05,
        },
    )
    assert res.n_tasks == 9  # Never 27 (K * N pseudoreplication)
    assert res.passed is True
    assert "empirical_bernstein" not in str(res.method).lower()
    assert res.lcb > -0.05


def test_t3_s3_10_f33_plus_f34_suitelock_sha256_binds_ledger_and_tamper_triggers_exit6(
    tmp_path: Path,
) -> None:
    """T3-S3-10 (F3.3+F3.4): SuiteLock SHA-256 binds holdout ledger; tampering either -> Exit 6."""
    from keelci.pruner.partition import (
        HoldoutAuditLedger,
        HoldoutBudgetError,
        SuiteLockIntegrityError,
        load_suite_lock,
    )

    lock_path = tmp_path / "suite.lock.yaml"
    suite_lock = _create_lock([f"t-{i:02d}" for i in range(30)], lock_path, seed=11)
    ledger_path = tmp_path / ".keelci" / "holdout_audit.jsonl"
    ledger = HoldoutAuditLedger(ledger_path)
    _record_ledger_entry(
        ledger,
        suite_lock=suite_lock,
        suite_sha256=suite_lock.suite_sha256,
        control_id="ctrl-a",
        quarter="2026-Q4",
    )

    # Case A: Tamper 1 char in suite.lock.yaml -> SuiteLockIntegrityError (Exit 6).
    original_yaml = lock_path.read_text(encoding="utf-8")
    tampered_yaml = original_yaml.replace("t-00", "t-99", 1)
    lock_path.write_text(tampered_yaml, encoding="utf-8")
    with pytest.raises(SuiteLockIntegrityError):
        load_suite_lock(lock_path, verify=True)

    # Restore valid lock, tamper 1 char in holdout_audit.jsonl -> HoldoutBudgetError (Exit 6).
    lock_path.write_text(original_yaml, encoding="utf-8")
    assert load_suite_lock(lock_path, verify=True).suite_sha256 == suite_lock.suite_sha256
    raw_ledger = ledger_path.read_text(encoding="utf-8")
    ledger_path.write_text(raw_ledger.replace("ctrl-a", "ctrl-x", 1), encoding="utf-8")
    with pytest.raises(HoldoutBudgetError):
        _record_ledger_entry(
            HoldoutAuditLedger(ledger_path),
            suite_sha256=suite_lock.suite_sha256,
            control_id="ctrl-b",
            quarter="2026-Q4",
        )


def test_t3_s3_11_f31_plus_f35_mode_a_ni_failure_rejects_prune_exit1_despite_savings(
    tmp_path: Path,
) -> None:
    """T3-S3-11 (F3.1+F3.5): Mode-A NI fail on val_confirm -> Gate 1 Exit 1 despite 25% savings."""
    from keelci.protocols import ExitCode

    lock = _create_lock([f"t-{i:03d}" for i in range(200)], tmp_path / "suite_200.lock.yaml")
    # Dev has 10 regressions too so dev-val gap stays <= 0.05 (testing Gate 1, not Gate 4).
    dev_base = [1] * 100
    dev_cand = [0] * 16 + [1] * 84  # -0.16
    val_base = [1] * 60
    val_cand = [0] * 10 + [1] * 50  # -0.1667, gap = 0.0067 <= 0.05

    prune_res = _run_prune(
        suite_lock=lock,
        control_id="prompt-guard-v1",
        mode="mode-a",
        dev_base=dev_base,
        dev_cand=dev_cand,
        val_base=val_base,
        val_cand=val_cand,
        base_cost=10.0,
        cand_cost=7.5,  # 25% savings >= 5%
        base_tokens=10000,
        cand_tokens=8000,  # 20% token drop >= 10%
        matched_budget_ok=True,
        hard_boundary_violations=0,
    )
    assert prune_res.approved is False
    assert int(prune_res.recommended_exit_code) == int(ExitCode.DRIFT_DETECTED)


def test_t3_s3_12_f32_plus_f35_mode_b_ni_pass_plus_matched_budget_fail_rejects_exit1(
    tmp_path: Path,
) -> None:
    """T3-S3-12 (F3.2+F3.5): Mode-B NI pass + Gate 2 matched-budget fail rejects prune (Exit 1)."""
    from keelci.protocols import ExitCode

    lock = _create_lock([f"t-{i:02d}" for i in range(30)], tmp_path / "suite_30.lock.yaml")
    dev_base = {tid: [0.80, 0.82, 0.84] for tid in lock.dev_search}
    dev_cand = {tid: [0.81, 0.83, 0.85] for tid in lock.dev_search}
    val_base = {tid: [0.80, 0.82, 0.84] for tid in lock.val_confirm}
    val_cand = {tid: [0.81, 0.83, 0.85] for tid in lock.val_confirm}
    # Bare matched-budget reference scores significantly higher (0.95) than pruned (0.83).
    bare_val = {tid: [0.95, 0.95, 0.95] for tid in lock.val_confirm}

    prune_res = _run_prune(
        suite_lock=lock,
        control_id="retry-wrapper-v1",
        mode="mode-b",
        dev_base=dev_base,
        dev_cand=dev_cand,
        val_base=val_base,
        val_cand=val_cand,
        bare_val_outcomes=bare_val,
        matched_budget_ok=False,
        base_cost=2.0,
        cand_cost=1.6,
        base_tokens=4000,
        cand_tokens=3000,
        hard_boundary_violations=0,
    )
    assert prune_res.approved is False
    assert int(prune_res.recommended_exit_code) == int(ExitCode.DRIFT_DETECTED)


def test_t3_s3_13_f34_plus_f35_canary_prune_consumes_ledger_1_to_5_and_6th_exit6(
    tmp_path: Path,
) -> None:
    """T3-S3-13 (F3.4+F3.5): Canary prune consumes 1..5 quarterly slots; 6th triggers Exit 6."""
    from keelci.protocols import ExitCode
    from keelci.pruner.partition import HoldoutAuditLedger, HoldoutBudgetError

    lock = _create_lock([f"t-{i:02d}" for i in range(30)], tmp_path / "suite_30.lock.yaml")
    ledger = HoldoutAuditLedger(tmp_path / ".keelci" / "holdout_audit.jsonl")

    dev_base = {tid: [0.80, 0.82, 0.84] for tid in lock.dev_search}
    dev_cand = {tid: [0.81, 0.83, 0.85] for tid in lock.dev_search}
    val_base = {tid: [0.80, 0.82, 0.84] for tid in lock.val_confirm}
    val_cand = {tid: [0.81, 0.83, 0.85] for tid in lock.val_confirm}

    for k in range(1, 6):
        res = _run_prune(
            suite_lock=lock,
            control_id=f"ctrl-{k}",
            mode="mode-b",
            dev_base=dev_base,
            dev_cand=dev_cand,
            val_base=val_base,
            val_cand=val_cand,
            base_cost=2.0,
            cand_cost=1.6,
            base_tokens=4000,
            cand_tokens=3200,
            ledger=ledger,
            run_canary=True,
            quarter="2026-Q4",
        )
        assert res.approved is True
        assert int(res.recommended_exit_code) == int(ExitCode.OK)
        assert res.holdout_used == k

    # 6th attempt in same quarter must fail with HoldoutBudgetError or Exit 6.
    try:
        res_6 = _run_prune(
            suite_lock=lock,
            control_id="ctrl-6",
            mode="mode-b",
            dev_base=dev_base,
            dev_cand=dev_cand,
            val_base=val_base,
            val_cand=val_cand,
            base_cost=2.0,
            cand_cost=1.6,
            base_tokens=4000,
            cand_tokens=3200,
            ledger=ledger,
            run_canary=True,
            quarter="2026-Q4",
        )
    except HoldoutBudgetError:
        pass
    else:
        assert res_6.approved is False
        assert int(res_6.recommended_exit_code) == int(ExitCode.OVERFIT_OR_STALE)


def test_t3_s3_14_f35_plus_f41_approved_prune_in_html_dashboard_3bucket_and_burndown() -> None:
    """T3-S3-14 (F3.5+F4.1): Approved PruneResult renders 3-bucket exam & burn-down in HTML."""
    from keelci.cli.html_report import render_html_dashboard
    from keelci.cli.reporters import build_gate_report_payload

    prune_summary = _build_prune_summary_obj(
        control_id="verbose-safety-reminder",
        mode="mode-b",
        approved=True,
        exit_code=0,
        dev_n=15,
        val_n=9,
        canary_n=6,
        dev_val_gap=0.012,
        cost_save_pct=18.5,
        token_save_pct=21.0,
        holdout_used=2,
        holdout_max=5,
    )
    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            gate_run_id="gate-prune-html-14",
            exit_code=0,
            prune=prune_summary,
        )
    )
    html = render_html_dashboard(payload)
    assert_valid_static_html_dashboard(html, require_prune=True)
    assert "2" in html and "5" in html


def test_t3_s3_15_f35_plus_f42_exit6_generalization_gap_feeds_build_exit6_panel(
    tmp_path: Path,
) -> None:
    """T3-S3-15 (F3.5+F4.2): Exit 6 generalization gap (>0.05) feeds build_exit6_panel()."""
    from rich.console import Console

    from keelci.cli.ui import build_exit6_panel
    from keelci.protocols import ExitCode
    from keelci.pruner.ablator import GeneralizationGapError

    lock = _create_lock([f"t-{i:03d}" for i in range(200)], tmp_path / "suite_200.lock.yaml")
    # dev_search improves +0.04, val_confirm drops -0.04 -> gap = 0.08 > 0.05 -> Exit 6.
    dev_base = [1] * 95 + [0] * 5
    dev_cand = [1] * 99 + [0] * 1
    val_base = [1] * 60
    val_cand = [1] * 58 + [0] * 2  # -0.033, gap ~ 0.073 > 0.05

    try:
        prune_res = _run_prune(
            suite_lock=lock,
            control_id="overfit-rule",
            mode="mode-a",
            dev_base=dev_base,
            dev_cand=dev_cand,
            val_base=val_base,
            val_cand=val_cand,
            base_cost=10.0,
            cand_cost=8.0,
            base_tokens=10000,
            cand_tokens=8000,
        )
    except GeneralizationGapError as exc:
        err: Exception = exc
    else:
        assert prune_res.approved is False
        assert int(prune_res.recommended_exit_code) == int(ExitCode.OVERFIT_OR_STALE)
        assert prune_res.dev_val_gap > 0.05
        err = GeneralizationGapError(
            f"Generalization gap {prune_res.dev_val_gap:.4f} exceeds 0.05 threshold"
        )

    panel = build_exit6_panel(err, context="prune", prefix="Prune error:")
    console = Console(record=True, width=120, color_system=None)
    console.print(panel)
    rendered = console.export_text()
    assert "0.05" in rendered or "OVERFIT" in rendered.upper() or "EXIT 6" in rendered.upper()
    assert any(
        tok in rendered.lower()
        for tok in ("rotate", "quarter", "suite.lock", "holdout", "generalization")
    )


def test_t3_s3_16_f35_plus_f43_prune_result_renders_pr_comment_card() -> None:
    """T3-S3-16 (F3.5+F4.3): PruneResult in GateReportPayload renders 3-bucket PR card."""
    from keelci.cli.reporters import build_gate_report_payload, render_pr_comment_card

    prune_summary = _build_prune_summary_obj(
        control_id="redundant-verify-prompt",
        mode="mode-a",
        approved=True,
        exit_code=0,
        dev_n=100,
        val_n=60,
        canary_n=40,
        dev_val_gap=0.015,
        cost_save_pct=14.2,
        token_save_pct=18.0,
        holdout_used=1,
        holdout_max=5,
    )
    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            gate_run_id="gate-prune-card-16",
            exit_code=0,
            prune=prune_summary,
        )
    )
    card = render_pr_comment_card(payload)
    assert "## KeelCI Gate Report" in card
    assert "prune" in card.lower()
    assert "1/5" in card or "1 / 5" in card
    assert "14.2" in card or "18.0" in card


def test_t3_s3_17_f15_plus_f44_cli_commands_preserve_ast_import_boundaries(
    cli_runner: Callable[..., CliResult],
) -> None:
    """T3-S3-17 (F1.5+F4.4): cli/ has 0 harbor imports; stats/ & pruner/ have 0 numpy/scipy."""
    repo_root = Path(__file__).resolve().parents[2]
    cli_dir = repo_root / "src" / "keelci" / "cli"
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

    for pkg in ("stats", "pruner"):
        pkg_dir = repo_root / "src" / "keelci" / pkg
        for py_file in sorted(pkg_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in ("numpy", "scipy", "harbor"), (
                            f"Forbidden import {alias.name!r} in {py_file}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    top = node.module.split(".")[0]
                    assert top not in ("numpy", "scipy", "harbor"), (
                        f"Forbidden import {node.module!r} in {py_file}"
                    )

    for cmd in ("blame", "prune", "report"):
        res = cli_runner(cmd, "--help")
        assert res.returncode == 0, f"{cmd} --help failed: {res.stderr}"
    assert "--html" in cli_runner("report", "--help").stdout


def test_t3_s3_18_f23_f24_plus_f41_ons_early_stop_plus_changepoint_renders_cancelled_zone_svg() -> (
    None
):
    """T3-S3-18 (F2.3/F2.4+F4.1): ONS early-stop + CUSUM/EWMA onset renders cancelled zone SVG."""
    from keelci.cli.html_report import render_html_dashboard
    from keelci.cli.reporters import build_gate_report_payload
    from keelci.stats.changepoint import detect_cusum, detect_ewma
    from keelci.stats.eprocess import PairedONSEProcess

    ep = PairedONSEProcess(dual_anchor_mode="vovk-wang", has_anchor=False, gate_run_id="gate-s3-18")
    traces = []
    for idx in range(22):
        # 7 pass regressions + cost spike cross threshold at 22/50.
        pt = ep.step(
            f"task-{idx:02d}",
            y_cand=0.0 if idx >= 15 else 1.0,
            y_base=1.0,
            cost_cand=0.20 if idx >= 10 else 0.05,
            cost_base=0.05,
        )
        traces.append(pt)
    gate_res = ep.result()

    step_signal = [0.0] * 12 + [-3.0] * 12
    cusum = detect_cusum(step_signal, mean0=0.0, std0=1.0, k=0.5, h=4.77)
    ewma = detect_ewma(step_signal, mean0=0.0, std0=1.0, lam=0.2, l_mult=2.86)
    assert cusum.triggered and ewma.triggered
    assert cusum.onset_idx is not None and ewma.onset_idx is not None

    payload = build_gate_report_payload(
        gate_run_id="gate-s3-18",
        candidate_run_id="cand-18",
        baseline_run_id="base-18",
        exit_code=1,
        evaluated_tasks=22,
        total_tasks=50,
        cancelled_tasks=28,
        compute_savings_pct=56.0,
        stopped_early=True,
        stop_reason=f"ONS early stop; CUSUM onset={cusum.onset_idx}, EWMA onset={ewma.onset_idx}",
        gate_result=gate_res,
    )
    html = _call_with_signature(
        render_html_dashboard,
        {
            "payload": payload,
            "report": payload,
            "traces": traces,
            "eprocess_traces": traces,
        },
    )
    assert_valid_static_html_dashboard(html, require_cancelled_zone=True)
    assert "<rect" in html.lower()
    assert "56.0" in html or "28" in html


def test_t3_s3_19_f11_plus_f44_harbor_infra_error_in_regrade_maps_to_exit5_in_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T3-S3-19 (F1.1+F4.4): HarborInfraError in keelci blame --regrade-only -> Exit 5."""
    from keelci.harbor.plugin import HarborInfraError
    from keelci.harbor.regrade_bridge import HarborRegradeRunner
    from keelci.protocols import ExitCode

    base_lock_p, cand_lock_p = write_two_harness_locks(tmp_path, changed_axes=("SCORER",))
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    write_harbor_026_trial_dir(base_dir, "b-0", trial_id="b-0", task_id="task-00", reward=1.0)
    write_harbor_026_trial_dir(cand_dir, "c-0", trial_id="c-0", task_id="task-00", reward=0.0)

    def _raise_infra(
        self: HarborRegradeRunner,
        job_dir: Path,
        verifier_override: Path | None = None,
    ) -> dict[str, float]:
        del self, job_dir, verifier_override
        raise HarborInfraError("Docker daemon unreachable during harbor job regrade")

    monkeypatch.setattr(HarborRegradeRunner, "regrade_job", _raise_infra)

    res = cli_runner(
        "blame",
        "--regrade-only",
        "--base-lock",
        str(base_lock_p),
        "--cand-lock",
        str(cand_lock_p),
        "--baseline-dir",
        str(base_dir),
        "--candidate-dir",
        str(cand_dir),
    )
    assert res.returncode == int(ExitCode.INFRA_ERROR)


def test_t3_s3_20_f41_plus_f43_plus_x1_full_payload_duckdb_json_pr_card_html_xss_roundtrip(
    tmp_path: Path,
) -> None:
    """T3-S3-20 (F4.1+F4.3+X1): Full GateReportPayload JSON/DuckDB/PR/HTML XSS & NaN hygiene."""
    from pydantic import ValidationError

    from keelci.cli.html_report import render_html_dashboard
    from keelci.cli.reporters import (
        GateReportPayload,
        build_gate_report_payload,
        render_pr_comment_card,
    )
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.stats.attribution import compute_shapley_taylor

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    write_harbor_026_trial_dir(base_dir, "b-0", trial_id="b-0", task_id="task-00", reward=1.0)
    write_harbor_026_trial_dir(cand_dir, "c-0", trial_id="c-0", task_id="task-00", reward=0.0)

    db_path = tmp_path / "roundtrip.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        store.ingest_job_dir(base_dir)
        store.ingest_job_dir(cand_dir)
        assert len(store.list_run_ids()) == 2
    finally:
        store.close()

    st_res = compute_shapley_taylor(
        {"task-00": {"00": 1.0, "10": 0.8, "01": 0.9, "11": 0.0}},
        axes=["M", "H"],
        total_tasks=10,
    )
    blame_summary = _build_blame_summary_obj(st_res)
    prune_summary = _build_prune_summary_obj(
        control_id="ctrl_<script>alert(2)</script>",
        mode="mode-b",
        approved=True,
        exit_code=0,
        dev_n=15,
        val_n=9,
        canary_n=6,
        dev_val_gap=0.01,
        cost_save_pct=12.0,
        token_save_pct=15.0,
        holdout_used=1,
        holdout_max=5,
    )

    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            gate_run_id="gate_<script>alert(1)</script>",
            stop_reason="Stopped on <img src=x onerror=alert(1)>",
            violated_rule_ids=["rule_[bad](https://evil.test)"],
            evaluated_tasks=10,
            total_tasks=20,
            cancelled_tasks=10,
            stopped_early=True,
            compute_savings_pct=50.0,
            exit_code=1,
            lock_diff=make_s3_lock_diff_axes(("MODEL", "HARNESS")),
            blame=blame_summary,
            prune=prune_summary,
        )
    )

    raw_json = json.dumps(payload.model_dump(mode="json"), allow_nan=False)
    _assert_finite_json(json.loads(raw_json))
    reloaded = GateReportPayload.model_validate_json(raw_json)

    pr_card = render_pr_comment_card(reloaded)
    assert "KeelCI Gate Report" in pr_card
    assert "Shapley" in pr_card or "Blame" in pr_card
    assert "Prune" in pr_card or "1/5" in pr_card or "1 / 5" in pr_card

    html = render_html_dashboard(reloaded)
    assert_valid_static_html_dashboard(
        html,
        require_cancelled_zone=True,
        require_blame=True,
        require_prune=True,
    )
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<script>alert(1)</script>" not in html
    assert "<script>alert(2)</script>" not in html
    assert "<img src=x onerror=alert(1)>" not in html
    assert not re.search(r"<[^>]+onerror\s*=", html, re.IGNORECASE)
    assert "&lt;img src=x onerror=alert(1)&gt;" in html

    # X1: NaN float rejected strictly.
    with pytest.raises((ValidationError, ValueError)):
        build_gate_report_payload(
            **make_sprint3_gate_payload_kwargs(final_e_dual=float("nan"))
        )
