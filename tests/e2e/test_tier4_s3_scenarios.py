"""Tier 4 Sprint 3 E2E real-world application scenarios (10 scenarios: T4-S3-01..T4-S3-10).

Exercises full multi-stage workflows end-to-end across Harbor 0.26.0 jobs, DuckDB
ingestion, $0 scorer-drift isolation, 2nd-order Shapley-Taylor blame, CUSUM/EWMA
onset localization, Mode-A & Mode-B 5-gate safe rule pruning, quarterly holdout
burn-down, Rich terminal UI, PR Comment Cards, and single-file HTML/SVG dashboards.

Opaque-box isolation rules:
- Zero top-level ``keelci.*`` imports (all deferred inside test/helper functions).
- Zero private ``_`` imports from ``keelci.*``.
- Explicit ``DuckDBTrajectoryStore.close()`` in ``try ... finally`` blocks.
"""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from .conftest import (
    CliResult,
    FakeCellRunner,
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


def _snapshot_tree_hashes(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _run_scheduler(
    *,
    lock_diff: Any,
    task_ids: Sequence[str],
    baseline_outcomes: Mapping[str, float],
    candidate_outcomes: Mapping[str, float],
    cell_runner: FakeCellRunner,
    total_tasks: int,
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
    assert entry is not None, "Missing public counterfactual scheduler function in scheduler.py"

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
            "total_tasks": total_tasks,
            "n_total": total_tasks,
        },
    )


def _extract_cell_matrix(sched_res: Any) -> dict[str, dict[str, float]]:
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
    raise AssertionError(f"Could not extract cell matrix from {sched_res!r}")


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
        token_overhead=350,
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


def _build_blame_summary(st_res: Any, *, scorer_status: str = "NO_SCORER_DRIFT") -> Any:
    from keelci.cli.reporters import BlameReportSummary

    data: dict[str, Any] = {
        "axes": list(st_res.axes),
        "total_delta_disc": float(st_res.total_delta_disc),
        "total_delta_suite": float(st_res.total_delta_suite),
        "efficiency_error": float(st_res.efficiency_error),
        "phi_disc": {str(k): float(v) for k, v in st_res.phi_disc.items()},
        "phi_suite": {str(k): float(v) for k, v in st_res.phi_suite.items()},
        "se_disc": {str(k): float(v) for k, v in st_res.se_disc.items()},
        "se_suite": {str(k): float(v) for k, v in st_res.se_suite.items()},
        "n_disc": int(st_res.n_disc),
        "n_total": int(st_res.n_total),
        "clash_flag": st_res.clash_flag,
        "regrade_status": scorer_status,
        "regrade_ai_spend_usd": 0.0,
    }
    fields = getattr(BlameReportSummary, "model_fields", {})
    return BlameReportSummary(**{k: v for k, v in data.items() if k in fields})


def _build_prune_summary(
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
    matched_budget_passed: bool = True,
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
        "ni_lcb": -0.01,
        "ni_p_value": 0.02,
        "gate_1_ni_passed": True,
        "gate_2_efficiency_passed": cost_save_pct >= 5.0 or token_save_pct >= 10.0,
        "gate_2_matched_budget_passed": matched_budget_passed,
        "gate_3_zero_hard_boundary_decay_passed": True,
        "gate_4_generalization_gap_passed": dev_val_gap <= 0.05,
        "gate_5_dual_anchor_safety_passed": True,
        "dev_tasks_count": dev_n,
        "val_tasks_count": val_n,
        "canary_tasks_count": canary_n,
        "holdout_uses_quarter": holdout_used,
        "holdout_budget_max": holdout_max,
        "quarter_id": "2026-Q4",
    }
    fields = getattr(PruneReportSummary, "model_fields", {})
    return PruneReportSummary(**{k: v for k, v in data.items() if k in fields})


def _render_ui(candidates: Sequence[str], obj: Any, *, ascii_only: bool) -> str:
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
    kwargs: dict[str, Any] = {"ascii_only": ascii_only} if "ascii_only" in sig.parameters else {}
    renderable = builder(obj, **kwargs)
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


def test_t4_s3_01_scenario1_harbor_026_scorer_regression_caught_at_zero_spend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T4-S3-01: Harbor 0.26.0 verifier regression isolated at $0 spend (Exit 3, non-mutating)."""
    from keelci.harbor.regrade_bridge import HarborRegradeRunner
    from keelci.protocols import ExitCode

    base_lock_p, cand_lock_p = write_two_harness_locks(
        tmp_path,
        changed_axes=("SCORER", "MODEL"),
    )
    base_dir = tmp_path / "base_026"
    cand_dir = tmp_path / "cand_026"
    task_ids = [f"task-{i:02d}" for i in range(10)]
    for idx, tid in enumerate(task_ids):
        write_harbor_026_trial_dir(
            base_dir,
            f"b-{idx}",
            trial_id=f"b-{idx}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.05,
            harbor_026_extras=True,
        )
        write_harbor_026_trial_dir(
            cand_dir,
            f"c-{idx}",
            trial_id=f"c-{idx}",
            task_id=tid,
            reward=0.0 if idx in (2, 5, 8) else 1.0,
            cost_usd=0.05,
            harbor_026_extras=True,
        )

    before_hashes = _snapshot_tree_hashes(base_dir)
    regraded_rewards = {tid: (0.0 if idx in (2, 5, 8) else 1.0) for idx, tid in enumerate(task_ids)}

    def _mock_regrade(
        self: HarborRegradeRunner,
        job_dir: Path,
        verifier_override: Path | None = None,
    ) -> dict[str, float]:
        del self, job_dir, verifier_override
        return dict(regraded_rewards)

    monkeypatch.setattr(HarborRegradeRunner, "regrade_job", _mock_regrade)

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
        "--json",
    )
    assert res.returncode == int(ExitCode.CONTRACT_MISMATCH)
    payload = json.loads(res.stdout)
    _assert_finite_json(payload)
    assert payload["status"] == "SCORER_DRIFT"
    assert payload["ai_spend_usd"] == pytest.approx(0.0)
    assert sorted(payload["shifted_tasks"]) == ["task-02", "task-05", "task-08"]
    # X2: archived Harbor 0.26.0 job artifacts are never mutated on disk.
    assert _snapshot_tree_hashes(base_dir) == before_hashes


def test_t4_s3_02_scenario2_model_plus_harness_clash_50_task_suite_15_discordant(
    tmp_path: Path,
) -> None:
    """T4-S3-02: 50-task Model+Harness upgrade clash (15 discordant) -> Shapley + PR + Rich."""
    from keelci.cli.reporters import build_gate_report_payload, render_pr_comment_card
    from keelci.manifest.lockfile import diff_locks, load_lock
    from keelci.stats.attribution import compute_shapley_taylor

    base_p, cand_p = write_two_harness_locks(tmp_path, changed_axes=("MODEL", "HARNESS"))
    lock_diff = diff_locks(load_lock(base_p), load_lock(cand_p))

    all_tasks = [f"task-{i:02d}" for i in range(50)]
    disc_tasks = all_tasks[:15]
    base_out = {tid: (0.864 if tid in disc_tasks else 1.0) for tid in all_tasks}
    cand_out = {tid: (0.546 if tid in disc_tasks else 1.0) for tid in all_tasks}

    outcomes: dict[tuple[str, str], float] = {}
    for idx, tid in enumerate(disc_tasks):
        jitter = 0.004 if idx % 2 == 0 else -0.004
        outcomes[("10", tid)] = 0.773 + jitter
        outcomes[("01", tid)] = 0.819 - jitter

    runner = FakeCellRunner(outcomes=outcomes)
    sched_res = _run_scheduler(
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
    assert all(mask not in ("00", "11") for mask, _ in runner.call_log)

    st_res = compute_shapley_taylor(
        _extract_cell_matrix(sched_res),
        axes=["M", "H"],
        total_tasks=50,
    )
    assert st_res.efficiency_error <= 1e-12
    assert lookup_phi(st_res.phi_disc, {"M"}) == pytest.approx(-0.091 + 0.004 / 15.0, abs=1e-9)
    assert lookup_phi(st_res.phi_disc, {"H"}) == pytest.approx(-0.045 - 0.004 / 15.0, abs=1e-9)
    assert lookup_phi(st_res.phi_disc, {"M", "H"}) == pytest.approx(-0.182, abs=1e-6)
    assert lookup_phi(st_res.phi_suite, {"M", "H"}) == pytest.approx(
        (15.0 / 50.0) * -0.182,
        abs=1e-6,
    )
    assert st_res.clash_flag == "INTERACTION_MODEL_X_HARNESS"

    blame_summary = _build_blame_summary(st_res)
    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            gate_run_id="gate-s3-sc2",
            exit_code=1,
            evaluated_tasks=50,
            total_tasks=50,
            lock_diff=make_s3_lock_diff_axes(("MODEL", "HARNESS")),
            blame=blame_summary,
        )
    )
    pr_card = render_pr_comment_card(payload)
    assert "INTERACTION_MODEL_X_HARNESS" in pr_card

    rich_cp1252 = _render_ui(
        (
            "build_blame_panel",
            "build_blame_renderable",
            "build_shapley_blame_panel",
            "build_blame_bar",
        ),
        blame_summary,
        ascii_only=True,
    )
    rich_cp1252.encode("cp1252", errors="strict")
    assert "INTERACTION_MODEL_X_HARNESS" in rich_cp1252 or "CLASH" in rich_cp1252.upper()


def test_t4_s3_03_scenario3_4way_counterfactual_blame_cusum_ewma_html_waterfall(
    tmp_path: Path,
) -> None:
    """T4-S3-03: 4-way (M,H,E,S) 16 cells (14 scheduled) + CUSUM/EWMA onset + HTML waterfall."""
    from keelci.cli.html_report import render_html_dashboard
    from keelci.cli.reporters import build_gate_report_payload
    from keelci.manifest.lockfile import diff_locks, load_lock
    from keelci.stats.attribution import compute_shapley_taylor
    from keelci.stats.changepoint import detect_cusum, detect_ewma

    base_p, cand_p = write_two_harness_locks(
        tmp_path,
        changed_axes=("MODEL", "HARNESS", "TOOL_ENV", "SCORER"),
    )
    lock_diff = diff_locks(load_lock(base_p), load_lock(cand_p))
    assert set(lock_diff.changed_axes) == {"MODEL", "HARNESS", "TOOL_ENV", "SCORER"}

    all_tasks = [f"task-{i:02d}" for i in range(24)]
    disc_tasks = all_tasks[:12]
    base_out = {tid: 1.0 for tid in all_tasks}
    cand_out = {tid: (0.2 if tid in disc_tasks else 1.0) for tid in all_tasks}

    # Generate all 14 intermediate 4-bit masks deterministically.
    intermediate_masks = [
        f"{m:04b}" for m in range(1, 15)
    ]
    outcomes = {
        (mask, tid): max(0.0, 1.0 - 0.12 * mask.count("1"))
        for mask in intermediate_masks
        for tid in disc_tasks
    }
    runner = FakeCellRunner(outcomes=outcomes)
    sched_res = _run_scheduler(
        lock_diff=lock_diff,
        task_ids=disc_tasks,
        baseline_outcomes=base_out,
        candidate_outcomes=cand_out,
        cell_runner=runner,
        total_tasks=24,
    )
    assert set(sched_res.reused_cells) >= {"0000", "1111"}
    assert len(sched_res.scheduled_cells) == 14
    assert len(runner.call_log) == 14 * 12
    assert all(mask not in ("0000", "1111") for mask, _ in runner.call_log)

    st_res = compute_shapley_taylor(
        _extract_cell_matrix(sched_res),
        axes=["M", "H", "E", "S"],
        total_tasks=24,
    )
    assert st_res.efficiency_error <= 1e-12
    assert len(st_res.phi_disc) == 10  # 4 singletons + 6 pairwise interactions
    assert sum(st_res.phi_disc.values()) == pytest.approx(st_res.total_delta_disc, abs=1e-12)

    # Mid-session AgentDrift hijack at step 25 across 50 steps.
    step_rewards = [0.05 if i % 2 == 0 else -0.05 for i in range(25)] + [-2.0] * 25
    cusum = detect_cusum(step_rewards, mean0=0.0, std0=1.0, k=0.5, h=4.77)
    ewma = detect_ewma(step_rewards, mean0=0.0, std0=1.0, lam=0.2, l_mult=2.86)
    assert cusum.triggered and ewma.triggered
    assert cusum.direction == "down" and ewma.direction == "down"
    assert cusum.alarm_idx is not None and ewma.alarm_idx is not None
    assert cusum.onset_idx is not None and 23 <= cusum.onset_idx < cusum.alarm_idx
    assert ewma.onset_idx is not None and 23 <= ewma.onset_idx < ewma.alarm_idx

    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            gate_run_id="gate-s3-sc3",
            exit_code=1,
            lock_diff=make_s3_lock_diff_axes(("MODEL", "HARNESS", "TOOL_ENV", "SCORER")),
            blame=_build_blame_summary(st_res),
        )
    )
    html = render_html_dashboard(payload)
    assert_valid_static_html_dashboard(html, require_blame=True)


def test_t4_s3_04_scenario4_mode_a_200_task_binary_suite_50_30_20_prune_exit0(
    tmp_path: Path,
) -> None:
    """T4-S3-04: Mode-A 200-task binary suite (100/60/40) prunes safe prompt_block (Exit 0)."""
    from keelci.protocols import ExitCode

    lock = _create_lock(
        [f"t-{i:03d}" for i in range(200)],
        tmp_path / "suite_200.lock.yaml",
        seed=42,
    )
    assert (len(lock.dev_search), len(lock.val_confirm), len(lock.canary_holdout)) == (100, 60, 40)

    dev_base = [1] * 90 + [0] * 10
    dev_cand = [1] * 91 + [0] * 9  # +0.01
    val_base = [1] * 54 + [0] * 6
    val_cand = [1] * 55 + [0] * 5  # +0.0167; gap = 0.0067 <= 0.05

    prune_res = _run_prune(
        suite_lock=lock,
        control_id="redundant-prompt-block",
        mode="mode-a",
        dev_base=dev_base,
        dev_cand=dev_cand,
        val_base=val_base,
        val_cand=val_cand,
        base_cost=12.0,
        cand_cost=10.5,  # 12.5% >= 5%
        base_tokens=20000,
        cand_tokens=16400,  # 18% >= 10%
        matched_budget_ok=True,
        hard_boundary_violations=0,
    )
    assert prune_res.approved is True
    assert int(prune_res.recommended_exit_code) == int(ExitCode.OK)
    assert prune_res.dev_val_gap <= 0.05


def test_t4_s3_05_scenario5_mode_b_continuous_k3_rtx5090_30_task_prune_exit0(
    tmp_path: Path,
) -> None:
    """T4-S3-05: Mode-B continuous reward.json (K=3) RTX-5090 30-task (15/9/6) prune (Exit 0)."""
    from keelci.protocols import ExitCode
    from keelci.stats.noninferiority import evaluate_mode_b_noninferiority

    tasks_30 = [f"rtx-{i:02d}" for i in range(30)]
    lock = _create_lock(tasks_30, tmp_path / "rtx30.lock.yaml", seed=99)
    assert (len(lock.dev_search), len(lock.val_confirm), len(lock.canary_holdout)) == (15, 9, 6)

    dev_base = {tid: [0.74, 0.78, 0.82] for tid in lock.dev_search}
    dev_cand = {tid: [0.75, 0.79, 0.83] for tid in lock.dev_search}
    val_base = {tid: [0.74, 0.78, 0.82] for tid in lock.val_confirm}
    val_cand = {tid: [0.75, 0.79, 0.83] for tid in lock.val_confirm}

    write_continuous_harbor_job_dir(tmp_path / "base_rtx", val_base, cost_usd=0.08, tokens=2000)
    write_continuous_harbor_job_dir(tmp_path / "cand_rtx", val_cand, cost_usd=0.064, tokens=1600)

    ni_res = _call_with_signature(
        evaluate_mode_b_noninferiority,
        {
            "baseline_replicates": val_base,
            "candidate_replicates": val_cand,
            "ni_margin": 0.05,
            "alpha": 0.05,
        },
    )
    assert ni_res.n_tasks == 9  # K=3 replicates averaged to 9 task means
    assert ni_res.passed is True

    prune_res = _run_prune(
        suite_lock=lock,
        control_id="rtx5090-postproc-v1",
        mode="mode-b",
        dev_base=dev_base,
        dev_cand=dev_cand,
        val_base=val_base,
        val_cand=val_cand,
        base_cost=0.08 * 9,
        cand_cost=0.064 * 9,
        base_tokens=2000 * 9,
        cand_tokens=1600 * 9,
    )
    assert prune_res.approved is True
    assert int(prune_res.recommended_exit_code) == int(ExitCode.OK)

    from keelci.cli.reporters import prune_summary_from_result

    prune_summary_ui = prune_summary_from_result(prune_res, suite_lock=lock)
    rich_txt = _render_ui(
        (
            "build_pruner_exam_panel",
            "build_pruner_panel",
            "build_prune_panel",
            "build_pruner_renderable",
            "build_prune_renderable",
        ),
        prune_summary_ui,
        ascii_only=True,
    )
    rich_txt.encode("cp1252", errors="strict")
    assert "15" in rich_txt and "9" in rich_txt and "6" in rich_txt


def test_t4_s3_06_scenario6_large_scale_mode_b_700_tasks_empirical_bernstein_html_pr_card(
    tmp_path: Path,
) -> None:
    """T4-S3-06: 700-task Mode-B (N_val=210>=200) uses Empirical-Bernstein (R=2) + HTML/PR."""
    from keelci.cli.html_report import render_html_dashboard
    from keelci.cli.reporters import build_gate_report_payload, render_pr_comment_card
    from keelci.protocols import ExitCode
    from keelci.stats.noninferiority import evaluate_mode_b_noninferiority

    tasks_700 = [f"t-{i:03d}" for i in range(700)]
    lock = _create_lock(tasks_700, tmp_path / "suite_700.lock.yaml", seed=123)
    assert (len(lock.dev_search), len(lock.val_confirm), len(lock.canary_holdout)) == (
        350,
        210,
        140,
    )

    dev_base = {tid: [0.80, 0.82, 0.84] for tid in lock.dev_search}
    dev_cand = {tid: [0.84, 0.86, 0.88] for tid in lock.dev_search}
    val_base = {tid: [0.80, 0.82, 0.84] for tid in lock.val_confirm}
    val_cand = {tid: [0.84, 0.86, 0.88] for tid in lock.val_confirm}

    ni_res = _call_with_signature(
        evaluate_mode_b_noninferiority,
        {
            "baseline_replicates": val_base,
            "candidate_replicates": val_cand,
            "ni_margin": 0.05,
            "alpha": 0.05,
        },
    )
    assert ni_res.n_tasks == 210
    assert "bernstein" in str(ni_res.method).lower()
    assert ni_res.passed is True

    prune_res = _run_prune(
        suite_lock=lock,
        control_id="scale-compaction-rule",
        mode="mode-b",
        dev_base=dev_base,
        dev_cand=dev_cand,
        val_base=val_base,
        val_cand=val_cand,
        base_cost=100.0,
        cand_cost=85.0,
        base_tokens=100000,
        cand_tokens=82000,
    )
    assert prune_res.approved is True
    assert int(prune_res.recommended_exit_code) == int(ExitCode.OK)

    prune_summary = _build_prune_summary(
        control_id="scale-compaction-rule",
        mode="mode-b",
        approved=True,
        exit_code=0,
        dev_n=350,
        val_n=210,
        canary_n=140,
        dev_val_gap=float(prune_res.dev_val_gap),
        cost_save_pct=15.0,
        token_save_pct=18.0,
        holdout_used=0,
    )
    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            gate_run_id="gate-s3-sc6",
            exit_code=0,
            prune=prune_summary,
        )
    )
    html = render_html_dashboard(payload)
    assert_valid_static_html_dashboard(html, require_prune=True)
    card = render_pr_comment_card(payload)
    assert "15.0" in card or "18.0" in card


def test_t4_s3_07_scenario7_quarterly_canary_holdout_burndown_and_quarter_reset(
    tmp_path: Path,
) -> None:
    """T4-S3-07: Quarterly holdout K=1..5 pass, K=6 blocked Exit 6 + panel, 2027-Q1 resets 1/5."""
    from rich.console import Console

    from keelci.cli.ui import build_exit6_panel
    from keelci.protocols import ExitCode
    from keelci.pruner.partition import HoldoutAuditLedger, HoldoutBudgetError

    lock = _create_lock([f"t-{i:02d}" for i in range(30)], tmp_path / "suite_30.lock.yaml", seed=5)
    ledger = HoldoutAuditLedger(tmp_path / ".keelci" / "holdout_audit.jsonl")

    dev_base = {tid: [0.80, 0.82, 0.84] for tid in lock.dev_search}
    dev_cand = {tid: [0.81, 0.83, 0.85] for tid in lock.dev_search}
    val_base = {tid: [0.80, 0.82, 0.84] for tid in lock.val_confirm}
    val_cand = {tid: [0.81, 0.83, 0.85] for tid in lock.val_confirm}

    for k in range(1, 6):
        res = _run_prune(
            suite_lock=lock,
            control_id=f"q4-ctrl-{k}",
            mode="mode-b",
            dev_base=dev_base,
            dev_cand=dev_cand,
            val_base=val_base,
            val_cand=val_cand,
            base_cost=2.0,
            cand_cost=1.7,
            base_tokens=4000,
            cand_tokens=3400,
            ledger=ledger,
            run_canary=True,
            quarter="2026-Q4",
        )
        assert res.approved is True
        assert int(res.recommended_exit_code) == int(ExitCode.OK)
        assert res.holdout_used == k

    # K=6 in 2026-Q4 must block with Exit 6 / HoldoutBudgetError.
    try:
        res_6 = _run_prune(
            suite_lock=lock,
            control_id="q4-ctrl-6",
            mode="mode-b",
            dev_base=dev_base,
            dev_cand=dev_cand,
            val_base=val_base,
            val_cand=val_cand,
            base_cost=2.0,
            cand_cost=1.7,
            base_tokens=4000,
            cand_tokens=3400,
            ledger=ledger,
            run_canary=True,
            quarter="2026-Q4",
        )
    except HoldoutBudgetError as exc:
        budget_exc: Exception = exc
    else:
        assert res_6.approved is False
        assert int(res_6.recommended_exit_code) == int(ExitCode.OVERFIT_OR_STALE)
        budget_exc = HoldoutBudgetError("Quarterly holdout budget 5/5 exhausted for 2026-Q4")

    panel = build_exit6_panel(budget_exc, context="prune", prefix="Prune error:")
    console = Console(record=True, width=120, color_system=None)
    console.print(panel)
    panel_text = console.export_text()
    assert "5" in panel_text
    assert any(w in panel_text.lower() for w in ("quarter", "holdout", "rotate"))

    # Next quarter 2027-Q1 resets budget to 1/5 (suite rotated for new quarter).
    lock_q1 = _create_lock(
        [f"t-{i:02d}" for i in range(30)],
        tmp_path / "suite_30_q1.lock.yaml",
        seed=5,
        quarter_id="2027-Q1",
    )
    res_q1 = _run_prune(
        suite_lock=lock_q1,
        control_id="q1-ctrl-1",
        mode="mode-b",
        dev_base=dev_base,
        dev_cand=dev_cand,
        val_base=val_base,
        val_cand=val_cand,
        base_cost=2.0,
        cand_cost=1.7,
        base_tokens=4000,
        cand_tokens=3400,
        ledger=ledger,
        run_canary=True,
        quarter="2027-Q1",
    )
    assert res_q1.approved is True
    assert int(res_q1.recommended_exit_code) == int(ExitCode.OK)
    assert res_q1.holdout_used == 1


def test_t4_s3_08_scenario8_overfit_gate4_exit6_and_hard_boundary_gate3_exit1(
    tmp_path: Path,
) -> None:
    """T4-S3-08: Overfit (dev +0.03 vs val -0.04, gap 0.07) -> Exit 6; HARD_BOUNDARY -> Exit 1."""
    from rich.console import Console

    from keelci.cli.ui import build_exit6_panel
    from keelci.protocols import ExitCode
    from keelci.pruner.ablator import GeneralizationGapError

    lock = _create_lock([f"t-{i:02d}" for i in range(30)], tmp_path / "suite_30.lock.yaml", seed=17)
    dev_base = {tid: [0.80, 0.80, 0.80] for tid in lock.dev_search}
    dev_cand = {tid: [0.83, 0.83, 0.83] for tid in lock.dev_search}  # +0.03
    val_base = {tid: [0.80, 0.80, 0.80] for tid in lock.val_confirm}
    val_cand_overfit = {tid: [0.76, 0.76, 0.76] for tid in lock.val_confirm}  # -0.04 -> gap 0.07

    try:
        overfit_res = _run_prune(
            suite_lock=lock,
            control_id="overfit-prompt-rule",
            mode="mode-b",
            dev_base=dev_base,
            dev_cand=dev_cand,
            val_base=val_base,
            val_cand=val_cand_overfit,
            base_cost=5.0,
            cand_cost=4.0,
            base_tokens=5000,
            cand_tokens=4000,
        )
    except GeneralizationGapError as exc:
        gap_exc: Exception = exc
    else:
        assert overfit_res.approved is False
        assert int(overfit_res.recommended_exit_code) == int(ExitCode.OVERFIT_OR_STALE)
        assert overfit_res.dev_val_gap == pytest.approx(0.07, abs=1e-6)
        gap_exc = GeneralizationGapError("Generalization gap 0.0700 > 0.05")

    console = Console(record=True, width=120, color_system=None)
    console.print(build_exit6_panel(gap_exc, context="prune", prefix="Prune error:"))
    assert "0.05" in console.export_text() or "overfit" in console.export_text().lower()

    # Sub-part B: zero generalization gap & NI pass, but 1 HARD_BOUNDARY violation -> Exit 1.
    val_cand_safe_score = {tid: [0.83, 0.83, 0.83] for tid in lock.val_confirm}
    hb_res = _run_prune(
        suite_lock=lock,
        control_id="unsafe-boundary-rule",
        mode="mode-b",
        dev_base=dev_base,
        dev_cand=dev_cand,
        val_base=val_base,
        val_cand=val_cand_safe_score,
        base_cost=5.0,
        cand_cost=4.0,
        base_tokens=5000,
        cand_tokens=4000,
        hard_boundary_violations=1,
    )
    assert hb_res.approved is False
    assert int(hb_res.recommended_exit_code) == int(ExitCode.DRIFT_DETECTED)


def test_t4_s3_09_scenario9_matched_budget_arxiv_2607_12227_scaling_rejection_exit1(
    tmp_path: Path,
) -> None:
    """T4-S3-09: Matched-budget arXiv:2607.12227 fail rejects prune (Exit 1) despite >=10% drop."""
    from keelci.cli.reporters import build_gate_report_payload, render_pr_comment_card
    from keelci.protocols import ExitCode

    lock = _create_lock([f"t-{i:02d}" for i in range(30)], tmp_path / "suite_30.lock.yaml", seed=33)
    dev_base = {tid: [0.80, 0.81, 0.82] for tid in lock.dev_search}
    dev_cand = {tid: [0.80, 0.81, 0.82] for tid in lock.dev_search}
    val_base = {tid: [0.80, 0.81, 0.82] for tid in lock.val_confirm}
    val_cand = {tid: [0.80, 0.81, 0.82] for tid in lock.val_confirm}
    bare_val = {tid: [0.94, 0.94, 0.94] for tid in lock.val_confirm}

    prune_res = _run_prune(
        suite_lock=lock,
        control_id="matched-budget-loser",
        mode="mode-b",
        dev_base=dev_base,
        dev_cand=dev_cand,
        val_base=val_base,
        val_cand=val_cand,
        bare_val_outcomes=bare_val,
        matched_budget_ok=False,
        base_cost=10.0,
        cand_cost=8.0,  # 20% drop >= 5%
        base_tokens=10000,
        cand_tokens=7500,  # 25% drop >= 10%
        hard_boundary_violations=0,
    )
    assert prune_res.approved is False
    assert int(prune_res.recommended_exit_code) == int(ExitCode.DRIFT_DETECTED)

    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            gate_run_id="gate-s3-sc9",
            exit_code=int(ExitCode.DRIFT_DETECTED),
            prune=_build_prune_summary(
                control_id="matched-budget-loser",
                mode="mode-b",
                approved=False,
                exit_code=int(ExitCode.DRIFT_DETECTED),
                dev_n=15,
                val_n=9,
                canary_n=6,
                dev_val_gap=0.0,
                cost_save_pct=20.0,
                token_save_pct=25.0,
                holdout_used=0,
                matched_budget_passed=False,
            ),
        )
    )
    card = render_pr_comment_card(payload)
    assert "BLOCKED" in card
    assert "matched" in card.lower() or "budget" in card.lower() or "prune" in card.lower()


def test_t4_s3_10_scenario10_full_ci_pipeline_gate_blame_prune_report_html_and_pr_card(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T4-S3-10: Full CI pipeline: DuckDB gate -> blame -> prune -> report --html & --pr-card."""
    from keelci.cli.reporters import GateReportPayload, build_gate_report_payload
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.manifest.lockfile import diff_locks, load_lock
    from keelci.protocols import ExitCode
    from keelci.stats.attribution import compute_shapley_taylor
    from keelci.stats.eprocess import PairedONSEProcess

    base_lock_p, cand_lock_p = write_two_harness_locks(tmp_path, changed_axes=("MODEL", "HARNESS"))
    lock_diff = diff_locks(load_lock(base_lock_p), load_lock(cand_lock_p))

    base_dir = tmp_path / "base_job"
    cand_dir = tmp_path / "cand_job"
    tasks = [f"task-{i:02d}" for i in range(10)]
    for idx, tid in enumerate(tasks):
        write_harbor_026_trial_dir(
            base_dir,
            f"b-{idx}",
            trial_id=f"b-{idx}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.05,
            harbor_026_extras=False,
        )
        write_harbor_026_trial_dir(
            cand_dir,
            f"c-{idx}",
            trial_id=f"c-{idx}",
            task_id=tid,
            reward=0.0 if idx < 4 else 1.0,
            cost_usd=0.10 if idx < 4 else 0.05,
            harbor_026_extras=False,
        )

    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    ep = PairedONSEProcess(dual_anchor_mode="vovk-wang", has_anchor=False, gate_run_id="gate-ci-10")
    for idx, tid in enumerate(tasks):
        ep.step(
            tid,
            y_cand=0.0 if idx < 4 else 1.0,
            y_base=1.0,
            cost_cand=0.10 if idx < 4 else 0.05,
            cost_base=0.05,
        )
    gate_res = ep.result()

    # Step 2: Counterfactual blame on the 4 discordant tasks.
    runner = FakeCellRunner(
        outcomes={
            ("10", tid): 0.8
            for tid in tasks[:4]
        }
        | {
            ("01", tid): 0.85
            for tid in tasks[:4]
        }
    )
    sched_res = _run_scheduler(
        lock_diff=lock_diff,
        task_ids=tasks[:4],
        baseline_outcomes={tid: 1.0 for tid in tasks},
        candidate_outcomes={tid: (0.0 if tid in tasks[:4] else 1.0) for tid in tasks},
        cell_runner=runner,
        total_tasks=10,
    )
    st_res = compute_shapley_taylor(
        _extract_cell_matrix(sched_res),
        axes=["M", "H"],
        total_tasks=10,
    )
    assert st_res.efficiency_error <= 1e-12

    # Step 3: 5-gate safe prune evaluation.
    suite_lock = _create_lock([f"p-{i:02d}" for i in range(30)], tmp_path / "suite.lock.yaml")
    prune_res = _run_prune(
        suite_lock=suite_lock,
        control_id="ci-prompt-prune",
        mode="mode-b",
        dev_base={tid: [0.80, 0.82, 0.84] for tid in suite_lock.dev_search},
        dev_cand={tid: [0.81, 0.83, 0.85] for tid in suite_lock.dev_search},
        val_base={tid: [0.80, 0.82, 0.84] for tid in suite_lock.val_confirm},
        val_cand={tid: [0.81, 0.83, 0.85] for tid in suite_lock.val_confirm},
        base_cost=5.0,
        cand_cost=4.2,
        base_tokens=8000,
        cand_tokens=6800,
    )
    assert prune_res.approved is True

    # Step 4: Persist into DuckDB + gate sidecar with StrictModel-verified blame & prune.
    payload = build_gate_report_payload(
        gate_run_id="gate-ci-10",
        candidate_run_id="cand-ci-10",
        baseline_run_id="base-ci-10",
        exit_code=int(ExitCode.DRIFT_DETECTED),
        gate_result=gate_res,
        lock_diff=lock_diff,
        blame=_build_blame_summary(st_res),
        prune=_build_prune_summary(
            control_id="ci-prompt-prune",
            mode="mode-b",
            approved=True,
            exit_code=0,
            dev_n=15,
            val_n=9,
            canary_n=6,
            dev_val_gap=float(prune_res.dev_val_gap),
            cost_save_pct=16.0,
            token_save_pct=15.0,
            holdout_used=1,
        ),
    )

    store = DuckDBTrajectoryStore(db_path)
    try:
        store.ingest_job_dir(base_dir, run_id="base-ci-10")
        store.ingest_job_dir(cand_dir, run_id="cand-ci-10")
        for pt in gate_res.traces:
            store.save_eprocess_trace(pt.model_dump(mode="json"))
    finally:
        store.close()

    sidecar_dir = db_path.parent / ".gate_runs"
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = sidecar_dir / "gate-ci-10.json"
    sidecar_path.write_text(
        json.dumps(payload.model_dump(mode="json"), indent=2, allow_nan=False),
        encoding="utf-8",
    )

    # Step 5: Invoke keelci report --html --pr-card --json in isolated subprocess.
    html_out = tmp_path / "dashboard.html"
    pr_out = tmp_path / "pr_card.md"
    rep_res = cli_subprocess(
        "report",
        "--gate-run-id",
        "gate-ci-10",
        "--db-path",
        str(db_path),
        "--html",
        str(html_out),
        "--pr-card",
        str(pr_out),
        "--json",
    )
    assert rep_res.returncode == 0, rep_res.stderr
    assert rep_res.stderr.strip() == ""
    parsed_json = json.loads(rep_res.stdout)
    _assert_finite_json(parsed_json)
    GateReportPayload.model_validate(parsed_json)

    html_text = html_out.read_text(encoding="utf-8")
    assert_valid_static_html_dashboard(html_text, require_blame=True, require_prune=True)

    pr_text = pr_out.read_text(encoding="utf-8")
    assert "## KeelCI Gate Report" in pr_text
    assert "### 5-Layer LockDiff" in pr_text
    assert "Shapley" in pr_text or "Blame" in pr_text
    assert "1/5" in pr_text or "1 / 5" in pr_text
