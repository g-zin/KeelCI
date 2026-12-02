"""Tier 1 Sprint 3 E2E happy-path tests for F3.1-F3.5 (Pruner) and F4.1-F4.4 (CLI/HTML/PR).

Opaque-box isolation rules:
- Zero top-level ``keelci.*`` imports (all deferred inside test/helper functions).
- Zero private ``_`` imports from ``keelci.*``.
- Explicit ``DuckDBTrajectoryStore.close()`` in ``try ... finally`` blocks.
"""

from __future__ import annotations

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
    assert_valid_static_html_dashboard,
    make_sprint3_gate_payload_kwargs,
    write_continuous_harbor_job_dir,
    write_harbor_026_trial_dir,
    write_two_harness_locks,
)

# ---------------------------------------------------------------------------
# Opaque-Box Runtime Helpers (Zero top-level keelci.* imports)
# ---------------------------------------------------------------------------


def _assert_finite_json(value: Any, *, path: str = "$") -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str | int):
        return
    if isinstance(value, float):
        assert math.isfinite(value), f"Non-finite float at {path}: {value!r}"
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _assert_finite_json(item, path=f"{path}.{key}")
        return
    if isinstance(value, list | tuple):
        for idx, item in enumerate(value):
            _assert_finite_json(item, path=f"{path}[{idx}]")
        return
    raise AssertionError(f"Unsupported JSON value type at {path}: {type(value).__name__}")


def _make_paired_binary(
    n11: int,
    n10: int,
    n01: int,
    n00: int,
) -> tuple[list[int], list[int]]:
    base = ([1] * n11) + ([1] * n10) + ([0] * n01) + ([0] * n00)
    cand = ([1] * n11) + ([0] * n10) + ([1] * n01) + ([0] * n00)
    return base, cand


def _call_mode_a_ni(
    base_outcomes: Sequence[int],
    cand_outcomes: Sequence[int],
    *,
    ni_margin: float = 0.05,
    alpha: float = 0.05,
    num_controls: int = 1,
) -> Any:
    from keelci.stats import noninferiority as ni_mod

    fn = ni_mod.evaluate_mode_a_noninferiority
    sig = inspect.signature(fn)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "ni_margin" in params:
        kwargs["ni_margin"] = ni_margin
    elif "delta_ni" in params:
        kwargs["delta_ni"] = ni_margin
    elif "ni_margin_pp" in params:
        kwargs["ni_margin_pp"] = ni_margin * 100.0
    if "alpha" in params:
        kwargs["alpha"] = alpha
    if "num_controls" in params:
        kwargs["num_controls"] = num_controls
    elif "m_controls" in params:
        kwargs["m_controls"] = num_controls
    return fn(list(base_outcomes), list(cand_outcomes), **kwargs)


def _call_mode_b_ni(
    base_replicates: Mapping[str, Sequence[float]],
    cand_replicates: Mapping[str, Sequence[float]],
    *,
    ni_margin: float = 0.05,
    alpha: float = 0.05,
    num_controls: int = 1,
) -> Any:
    from keelci.stats import noninferiority as ni_mod

    fn = ni_mod.evaluate_mode_b_noninferiority
    sig = inspect.signature(fn)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "ni_margin" in params:
        kwargs["ni_margin"] = ni_margin
    elif "delta_ni" in params:
        kwargs["delta_ni"] = ni_margin
    elif "ni_margin_pp" in params:
        kwargs["ni_margin_pp"] = ni_margin * 100.0
    if "alpha" in params:
        kwargs["alpha"] = alpha
    if "num_controls" in params:
        kwargs["num_controls"] = num_controls
    return fn(dict(base_replicates), dict(cand_replicates), **kwargs)


def _create_suite_lock(
    task_ids: Sequence[str],
    output_path: Path,
    *,
    seed: int = 42,
    quarter_id: str | None = None,
) -> Any:
    from keelci.pruner import partition as part_mod

    fn = part_mod.create_suite_lock
    sig = inspect.signature(fn)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "seed" in params:
        kwargs["seed"] = seed
    if "quarter_id" in params and quarter_id is not None:
        kwargs["quarter_id"] = quarter_id
    if "output_path" in params:
        kwargs["output_path"] = output_path
    elif "path" in params:
        kwargs["path"] = output_path
    lock = fn(list(task_ids), **kwargs)
    if not output_path.exists():
        save_fn = getattr(part_mod, "save_suite_lock", None)
        if save_fn is not None:
            save_fn(lock, output_path)
    return lock


def _ledger_append(
    ledger: Any,
    *,
    suite_sha256: str | None = None,
    suite_lock: Any | None = None,
    control_id: str,
    quarter: str,
) -> Any:
    from keelci.pruner.partition import create_suite_lock

    resolved_lock = (
        suite_lock
        if suite_lock is not None
        else create_suite_lock(["t-0", "t-1", "t-2"], quarter_id=quarter)
    )
    for name in ("record_evaluation", "append", "record", "log_evaluation"):
        method = getattr(ledger, name, None)
        if callable(method):
            sig = inspect.signature(method)
            kwargs: dict[str, Any] = {}
            if "suite_lock" in sig.parameters:
                kwargs["suite_lock"] = resolved_lock
            elif "suite_sha256" in sig.parameters and suite_sha256 is not None:
                kwargs["suite_sha256"] = suite_sha256
            if "control_id" in sig.parameters:
                kwargs["control_id"] = control_id
            if "quarter_id" in sig.parameters:
                kwargs["quarter_id"] = quarter
            elif "quarter" in sig.parameters:
                kwargs["quarter"] = quarter
            return method(**kwargs)
    raise AttributeError("HoldoutAuditLedger missing append/record method")


def _ledger_usage(ledger: Any, *, quarter: str) -> tuple[int, int]:
    used = None
    for name in ("used_in_quarter", "count_for_quarter", "quarter_usage", "usage_count"):
        attr = getattr(ledger, name, None)
        if callable(attr):
            used = int(attr(quarter))
            break
    if used is None:
        if hasattr(ledger, "read_entries"):
            entries = ledger.read_entries()
            used = sum(
                1
                for entry in entries
                if getattr(entry, "quarter_id", getattr(entry, "quarter", None)) == quarter
            )
        else:
            raise AttributeError("HoldoutAuditLedger missing quarter usage / read_entries method")
    max_q = int(getattr(ledger, "max_per_quarter", getattr(ledger, "k_max", 5)))
    return used, max_q - used


def _ledger_verify(ledger: Any) -> bool:
    for name in ("verify", "verify_chain", "verify_integrity"):
        method = getattr(ledger, name, None)
        if callable(method):
            res = method()
            return True if res is None else bool(res)
    raise AttributeError("HoldoutAuditLedger missing verify method")


def _make_blame_summary(**overrides: Any) -> Any:
    from keelci.cli.reporters import BlameReportSummary

    defaults: dict[str, Any] = {
        "axes": ["M", "H"],
        "phi_disc": {"M": -0.091, "H": -0.045, "M,H": -0.182},
        "phi_suite": {"M": -0.0273, "H": -0.0135, "M,H": -0.0546},
        "se_disc": {"M": 0.02, "H": 0.015, "M,H": 0.03},
        "se_suite": {"M": 0.006, "H": 0.0045, "M,H": 0.009},
        "total_delta_disc": -0.318,
        "total_delta_suite": -0.0954,
        "n_disc": 15,
        "n_total": 50,
        "clash_flag": "INTERACTION_MODEL_X_HARNESS",
        "regrade_status": "NO_SCORER_DRIFT",
        "regrade_ai_spend_usd": 0.0,
    }
    defaults.update(overrides)
    valid_fields = set(BlameReportSummary.model_fields)
    filtered = {k: v for k, v in defaults.items() if k in valid_fields}
    return BlameReportSummary(**filtered)


def _make_prune_summary(**overrides: Any) -> Any:
    from keelci.cli.reporters import PruneReportSummary

    alias_overrides = dict(overrides)
    if "mode" in alias_overrides:
        alias_overrides["mode"] = str(alias_overrides["mode"]).replace("_", "-")
    rename_map = {
        "dev_tasks": "dev_tasks_count",
        "val_tasks": "val_tasks_count",
        "canary_tasks": "canary_tasks_count",
        "dev_delta": "delta_dev",
        "val_delta": "delta_val",
        "dev_val_gap": "generalization_gap",
        "matched_budget_passed": "gate_2_matched_budget_passed",
        "hard_boundary_violations": "cand_hard_boundary_violations",
        "dual_anchor_passed": "gate_5_dual_anchor_safety_passed",
        "holdout_used": "holdout_uses_quarter",
        "holdout_max": "holdout_budget_max",
        "quarter": "quarter_id",
    }
    for old_k, new_k in rename_map.items():
        if old_k in alias_overrides and new_k not in alias_overrides:
            alias_overrides[new_k] = alias_overrides.pop(old_k)

    defaults: dict[str, Any] = {
        "control_id": "legacy-cot-guard",
        "mode": "mode-b",
        "approved": True,
        "recommended_exit_code": 0,
        "delta_dev": 0.01,
        "delta_val": 0.0,
        "generalization_gap": 0.01,
        "max_generalization_gap": 0.05,
        "cost_save_pct": 12.5,
        "token_save_pct": 14.0,
        "ni_margin": 0.05,
        "ni_lcb": -0.01,
        "ni_p_value": 0.02,
        "gate_1_ni_passed": True,
        "gate_2_efficiency_passed": True,
        "gate_2_matched_budget_passed": True,
        "gate_3_zero_hard_boundary_decay_passed": True,
        "gate_4_generalization_gap_passed": True,
        "gate_5_dual_anchor_safety_passed": True,
        "dev_tasks_count": 15,
        "val_tasks_count": 9,
        "canary_tasks_count": 6,
        "holdout_uses_quarter": 2,
        "holdout_budget_max": 5,
        "quarter_id": "2026-Q4",
    }
    defaults.update(alias_overrides)
    valid_fields = set(PruneReportSummary.model_fields)
    filtered = {k: v for k, v in defaults.items() if k in valid_fields}
    return PruneReportSummary(**filtered)


def _coerce_bucket_observations(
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


def _build_prune_candidate_kwargs(
    *,
    suite_lock: Any,
    control_id: str,
    mode: str,
    dev_base: Any,
    dev_cand: Any,
    val_base: Any,
    val_cand: Any,
    cost_save_pct: float = 12.0,
    token_save_pct: float = 15.0,
    matched_budget_cand: float = 0.80,
    matched_budget_bare: float = 0.78,
    hard_boundary_violations: int = 0,
    anchor_rewards: Sequence[float] | None = None,
    ledger: Any | None = None,
    quarter: str = "2026-Q4",
    run_canary: bool = False,
) -> dict[str, Any]:
    return {
        "suite_lock": suite_lock,
        "control_id": control_id,
        "mode": mode,
        "dev_base": dev_base,
        "dev_cand": dev_cand,
        "val_base": val_base,
        "val_cand": val_cand,
        "cost_save_pct": cost_save_pct,
        "token_save_pct": token_save_pct,
        "matched_budget_cand": matched_budget_cand,
        "matched_budget_bare": matched_budget_bare,
        "hard_boundary_violations": hard_boundary_violations,
        "anchor_rewards": list(anchor_rewards) if anchor_rewards is not None else None,
        "ledger": ledger,
        "quarter": quarter,
        "run_canary": run_canary,
    }


def _call_evaluate_prune(**kwargs: Any) -> Any:
    from keelci.pruner import ablator as ab_mod

    suite_lock = kwargs["suite_lock"]
    control_id = kwargs["control_id"]
    mode = kwargs["mode"]
    dev_base = kwargs["dev_base"]
    dev_cand = kwargs["dev_cand"]
    val_base = kwargs["val_base"]
    val_cand = kwargs["val_cand"]
    cost_save_pct = float(kwargs.get("cost_save_pct", 12.0))
    token_save_pct = float(kwargs.get("token_save_pct", 15.0))
    matched_budget_bare = float(kwargs.get("matched_budget_bare", 0.78))
    hard_violations = int(kwargs.get("hard_boundary_violations", 0))
    anchor_rewards = kwargs.get("anchor_rewards")
    ledger = kwargs.get("ledger")
    run_canary = bool(kwargs.get("run_canary", False))

    n_dev = len(suite_lock.dev_search)
    n_val = len(suite_lock.val_confirm)
    dev_base_obs = _coerce_bucket_observations(
        suite_lock.dev_search,
        dev_base,
        total_cost_usd=float(n_dev),
        total_tokens=1000 * n_dev,
    )
    dev_cand_obs = _coerce_bucket_observations(
        suite_lock.dev_search,
        dev_cand,
        total_cost_usd=float(n_dev) * (1.0 - cost_save_pct / 100.0),
        total_tokens=round(1000 * n_dev * (1.0 - token_save_pct / 100.0)),
    )
    val_base_obs = _coerce_bucket_observations(
        suite_lock.val_confirm,
        val_base,
        total_cost_usd=float(n_val),
        total_tokens=1000 * n_val,
    )
    val_cand_obs = _coerce_bucket_observations(
        suite_lock.val_confirm,
        val_cand,
        total_cost_usd=float(n_val) * (1.0 - cost_save_pct / 100.0),
        total_tokens=round(1000 * n_val * (1.0 - token_save_pct / 100.0)),
        hard_boundary_violations=hard_violations,
    )
    val_anchor_obs = (
        _coerce_bucket_observations(
            suite_lock.val_confirm,
            anchor_rewards,
            total_cost_usd=float(n_val),
            total_tokens=1000 * n_val,
        )
        if anchor_rewards is not None
        else None
    )
    matched_bare_map = {tid: matched_budget_bare for tid in suite_lock.val_confirm}

    return ab_mod.evaluate_prune_candidate(
        control=control_id,
        mode=mode,
        suite_lock=suite_lock,
        dev_baseline=dev_base_obs,
        dev_candidate=dev_cand_obs,
        val_baseline=val_base_obs,
        val_candidate=val_cand_obs,
        val_anchor=val_anchor_obs,
        holdout_ledger=ledger,
        use_canary=run_canary,
        matched_budget_bare_rewards=matched_bare_map,
    )


def _render_ui_to_text(
    renderable: Any,
    *,
    width: int = 120,
    legacy_windows: bool = False,
) -> str:
    from rich.console import Console

    if legacy_windows:
        raw_buf = io.BytesIO()
        stream = io.TextIOWrapper(raw_buf, encoding="cp1252", errors="strict")
        console = Console(file=stream, width=width, color_system=None)
        console.print(renderable)
        stream.flush()
        return raw_buf.getvalue().decode("cp1252")

    console = Console(record=True, width=width, color_system=None)
    console.print(renderable)
    return console.export_text()


def _resolve_ui_builder(candidates: Sequence[str]) -> Callable[..., Any]:
    from keelci.cli import ui as ui_mod

    for name in candidates:
        fn = getattr(ui_mod, name, None)
        if callable(fn):
            return fn
    raise AttributeError(f"None of {list(candidates)!r} found in keelci.cli.ui")


def _render_blame_ui(summary: Any, *, ascii_only: bool = False) -> str:
    builder = _resolve_ui_builder(
        (
            "build_blame_panel",
            "build_blame_renderable",
            "build_shapley_blame_panel",
            "build_shapley_taylor_panel",
        )
    )
    sig = inspect.signature(builder)
    kwargs: dict[str, Any] = {}
    if "ascii_only" in sig.parameters:
        kwargs["ascii_only"] = ascii_only
    return _render_ui_to_text(builder(summary, **kwargs), legacy_windows=ascii_only)


def _render_pruner_ui(summary: Any, *, ascii_only: bool = False) -> str:
    builder = _resolve_ui_builder(
        (
            "build_pruner_panel",
            "build_prune_panel",
            "build_pruner_renderable",
            "build_prune_exam_panel",
        )
    )
    sig = inspect.signature(builder)
    kwargs: dict[str, Any] = {}
    if "ascii_only" in sig.parameters:
        kwargs["ascii_only"] = ascii_only
    return _render_ui_to_text(builder(summary, **kwargs), legacy_windows=ascii_only)


# ---------------------------------------------------------------------------
# F3.1: Mode-A Binary Non-Inferiority (stats/noninferiority.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f31_01_mode_a_preflight_min_n_exact_formulas() -> None:
    """T1-F3.1-01: mode_a_preflight_min_n matches 29/59/149 (M=1) and 44/90/228 (M=5)."""
    from keelci.stats.noninferiority import mode_a_preflight_min_n

    assert mode_a_preflight_min_n(alpha=0.05, num_controls=1, ni_margin=0.10) == 29
    assert mode_a_preflight_min_n(alpha=0.05, num_controls=1, ni_margin=0.05) == 59
    assert mode_a_preflight_min_n(alpha=0.05, num_controls=1, ni_margin=0.02) == 149

    assert mode_a_preflight_min_n(alpha=0.05, num_controls=5, ni_margin=0.10) == 44
    assert mode_a_preflight_min_n(alpha=0.05, num_controls=5, ni_margin=0.05) == 90
    assert mode_a_preflight_min_n(alpha=0.05, num_controls=5, ni_margin=0.02) == 228


def test_t1_f31_02_mode_a_approves_zero_regressions_on_60_task_pool() -> None:
    """T1-F3.1-02: Tango + Tang-Tang-Chan approves >=60-task binary pool with zero regressions."""
    base, cand = _make_paired_binary(n11=50, n10=0, n01=2, n00=8)
    res = _call_mode_a_ni(base, cand, ni_margin=0.05, alpha=0.05, num_controls=1)

    assert res.passed is True
    assert res.n_tasks == 60
    assert res.min_required_n == 59
    assert res.delta_hat == pytest.approx(2.0 / 60.0, abs=1e-12)
    assert res.lcb > -0.05
    assert res.p_value <= 0.05


def test_t1_f31_03_mode_a_approves_minor_tolerated_regression_within_margin() -> None:
    """T1-F3.1-03: Mode-A approves minor tolerated regression inside -ni_margin on large pool."""
    base, cand = _make_paired_binary(n11=178, n10=2, n01=1, n00=19)
    res = _call_mode_a_ni(base, cand, ni_margin=0.05, alpha=0.05, num_controls=1)

    assert res.passed is True
    assert res.n_tasks == 200
    assert res.delta_hat == pytest.approx(-0.005, abs=1e-12)
    assert res.lcb > -0.05
    assert res.p_value <= 0.05


def test_t1_f31_04_mode_a_rejects_large_regression_beyond_ni_margin() -> None:
    """T1-F3.1-04: Mode-A rejects large paired regression exceeding -ni_margin."""
    base, cand = _make_paired_binary(n11=50, n10=12, n01=0, n00=18)
    res = _call_mode_a_ni(base, cand, ni_margin=0.05, alpha=0.05, num_controls=1)

    assert res.passed is False
    assert res.n_tasks == 80
    assert res.delta_hat == pytest.approx(-12.0 / 80.0, abs=1e-12)
    assert res.lcb <= -0.05
    assert res.p_value > 0.05


def test_t1_f31_05_mode_a_structured_noninferiority_result_fields() -> None:
    """T1-F3.1-05: NonInferiorityResult exposes StrictModel mode='mode_a' and finite fields."""
    from keelci.manifest.schema import StrictModel
    from keelci.stats.noninferiority import NonInferiorityResult

    base, cand = _make_paired_binary(n11=55, n10=0, n01=0, n00=5)
    res = _call_mode_a_ni(base, cand, ni_margin=0.05, alpha=0.05, num_controls=1)

    assert isinstance(res, NonInferiorityResult)
    assert isinstance(res, StrictModel)
    assert res.mode in ("mode-a", "mode_a")
    assert res.n_tasks == 60
    assert res.min_required_n == 59
    assert res.delta_hat == pytest.approx(0.0, abs=1e-12)
    assert math.isfinite(res.lcb)
    assert 0.0 <= res.p_value <= 1.0
    _assert_finite_json(res.model_dump(mode="json"))


# ---------------------------------------------------------------------------
# F3.2: Mode-B Continuous reward.json NI (stats/noninferiority.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f32_01_mode_b_averages_k3_replicates_to_task_means_first() -> None:
    """T1-F3.2-01: Mode-B averages K=3 replicates to per-task means before NI inference."""
    base_reps = {f"task-{i:02d}": [0.70, 0.80, 0.90] for i in range(10)}
    cand_reps = {f"task-{i:02d}": [0.75, 0.85, 0.86] for i in range(10)}

    res = _call_mode_b_ni(base_reps, cand_reps, ni_margin=0.05, alpha=0.05)

    assert res.mode in ("mode-b", "mode_b")
    assert res.n_tasks == 10
    expected_delta = (0.82 - 0.80)
    assert res.delta_hat == pytest.approx(expected_delta, abs=1e-9)
    assert res.passed is True


def test_t1_f32_02_mode_b_passes_valid_n9_paired_student_t_ni() -> None:
    """T1-F3.2-02: Mode-B passes valid N=9 (8 <= N < 200) Paired Student-t / bootstrap-t NI."""
    base_reps = {f"task-{i:02d}": [0.75, 0.78, 0.77] for i in range(9)}
    cand_reps = {
        f"task-{i:02d}": ([0.77, 0.80, 0.79] if i % 2 == 0 else [0.74, 0.77, 0.76])
        for i in range(9)
    }

    res = _call_mode_b_ni(base_reps, cand_reps, ni_margin=0.05, alpha=0.05)

    assert res.passed is True
    assert res.mode in ("mode-b", "mode_b")
    assert res.n_tasks == 9
    assert res.lcb > -0.05
    assert "bernstein" not in res.method.lower()


def test_t1_f32_03_mode_b_rejects_degraded_continuous_candidate() -> None:
    """T1-F3.2-03: Mode-B rejects continuous candidate degraded by -0.18 across tasks."""
    base_reps = {f"task-{i:02d}": [0.85, 0.86, 0.84] for i in range(12)}
    cand_reps = {f"task-{i:02d}": [0.67, 0.68, 0.66] for i in range(12)}

    res = _call_mode_b_ni(base_reps, cand_reps, ni_margin=0.05, alpha=0.05)

    assert res.passed is False
    assert res.n_tasks == 12
    assert res.delta_hat == pytest.approx(-0.18, abs=1e-6)
    assert res.lcb < -0.05


def test_t1_f32_04_mode_b_passes_n_ge_200_maurer_pontil_empirical_bernstein() -> None:
    """T1-F3.2-04: Mode-B uses Maurer-Pontil Empirical-Bernstein for N >= 200 and passes."""
    base_reps = {
        f"task-{i:03d}": [0.78, 0.80, 0.82] if i % 2 == 0 else [0.74, 0.75, 0.76]
        for i in range(220)
    }
    cand_reps = {
        f"task-{i:03d}": [0.84, 0.85, 0.86] if i % 2 == 0 else [0.78, 0.79, 0.80]
        for i in range(220)
    }

    res = _call_mode_b_ni(base_reps, cand_reps, ni_margin=0.05, alpha=0.05)

    assert res.passed is True
    assert res.n_tasks == 220
    assert res.lcb > -0.05
    assert "bernstein" in res.method.lower()


def test_t1_f32_05_mode_b_reads_continuous_harbor_job_dir_fixtures_cleanly(
    tmp_path: Path,
) -> None:
    """T1-F3.2-05: Mode-B consumes K=3 write_continuous_harbor_job_dir fixtures non-mutatingly."""
    from keelci.core.atif import DuckDBTrajectoryStore

    base_map = {f"task-{i:02d}": [0.72, 0.75, 0.78] for i in range(9)}
    cand_map = {f"task-{i:02d}": [0.74, 0.77, 0.80] for i in range(9)}

    base_dir = write_continuous_harbor_job_dir(
        tmp_path / "base_cont",
        base_map,
        cost_usd=0.08,
        tokens=1200,
        harbor_026_extras=False,
    )
    cand_dir = write_continuous_harbor_job_dir(
        tmp_path / "cand_cont",
        cand_map,
        cost_usd=0.06,
        tokens=900,
        harbor_026_extras=False,
    )

    sample_reward = base_dir / "task-00__rep0" / "verifier" / "reward.json"
    before_bytes = sample_reward.read_bytes()

    store = DuckDBTrajectoryStore(tmp_path / "mode_b.duckdb")
    try:
        assert store.ingest_job_dir(base_dir, run_id="base-cont") == 27
        assert store.ingest_job_dir(cand_dir, run_id="cand-cont") == 27

        loaded_base: dict[str, list[float]] = {tid: [] for tid in base_map}
        loaded_cand: dict[str, list[float]] = {tid: [] for tid in cand_map}
        for trial in store.list_trials("base-cont"):
            assert trial.reward is not None
            loaded_base[trial.task_id].append(float(trial.reward))
        for trial in store.list_trials("cand-cont"):
            assert trial.reward is not None
            loaded_cand[trial.task_id].append(float(trial.reward))
    finally:
        store.close()

    assert sample_reward.read_bytes() == before_bytes
    res = _call_mode_b_ni(loaded_base, loaded_cand, ni_margin=0.05, alpha=0.05)
    assert res.passed is True
    assert res.n_tasks == 9
    assert res.delta_hat == pytest.approx(0.02, abs=1e-9)


# ---------------------------------------------------------------------------
# F3.3: Locked 50/30/20 Partition (pruner/partition.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f33_01_create_suite_lock_50_30_20_bucket_proportions(tmp_path: Path) -> None:
    """T1-F3.3-01: create_suite_lock creates 50/30/20 dev_search/val_confirm/canary_holdout."""
    tasks = [f"task-{i:03d}" for i in range(100)]
    lock = _create_suite_lock(tasks, tmp_path / "suite100.lock.yaml", seed=42)

    assert len(lock.dev_search) == 50
    assert len(lock.val_confirm) == 30
    assert len(lock.canary_holdout) == 20


def test_t1_f33_02_suite_lock_buckets_strictly_disjoint_and_complete(tmp_path: Path) -> None:
    """T1-F3.3-02: SuiteLock buckets are pairwise disjoint and union equals all tasks."""
    tasks = [f"task-{i:02d}" for i in range(50)]
    lock = _create_suite_lock(tasks, tmp_path / "suite50.lock.yaml", seed=7)

    dev = set(lock.dev_search)
    val = set(lock.val_confirm)
    canary = set(lock.canary_holdout)
    assert dev.isdisjoint(val)
    assert dev.isdisjoint(canary)
    assert val.isdisjoint(canary)
    assert (dev | val | canary) == set(tasks)


def test_t1_f33_03_create_suite_lock_deterministic_for_same_seed(tmp_path: Path) -> None:
    """T1-F3.3-03: Same seed yields identical partition and digest; different seed permutes."""
    tasks = [f"task-{i:02d}" for i in range(30)]
    lock_a = _create_suite_lock(tasks, tmp_path / "a.lock.yaml", seed=123)
    lock_b = _create_suite_lock(tasks, tmp_path / "b.lock.yaml", seed=123)
    lock_c = _create_suite_lock(tasks, tmp_path / "c.lock.yaml", seed=999)

    assert lock_a.dev_search == lock_b.dev_search
    assert lock_a.val_confirm == lock_b.val_confirm
    assert lock_a.canary_holdout == lock_b.canary_holdout
    sha_a = getattr(lock_a, "suite_sha256", getattr(lock_a, "lock_sha256", ""))
    sha_b = getattr(lock_b, "suite_sha256", getattr(lock_b, "lock_sha256", ""))
    assert sha_a and sha_a == sha_b
    assert lock_a.dev_search != lock_c.dev_search


def test_t1_f33_04_suite_lock_persists_and_loads_with_sha256_verification(
    tmp_path: Path,
) -> None:
    """T1-F3.3-04: suite.lock.yaml persists cleanly and passes load_suite_lock(verify=True)."""
    from keelci.pruner.partition import load_suite_lock

    tasks = [f"task-{i:02d}" for i in range(30)]
    lock_path = tmp_path / "suite.lock.yaml"
    created = _create_suite_lock(tasks, lock_path, seed=42)

    assert lock_path.is_file()
    loaded = load_suite_lock(lock_path, verify=True)
    assert loaded.dev_search == created.dev_search
    assert loaded.val_confirm == created.val_confirm
    assert loaded.canary_holdout == created.canary_holdout


def test_t1_f33_05_suite_lock_preserves_strict_model(tmp_path: Path) -> None:
    """T1-F3.3-05: SuiteLock subclasses StrictModel with extra='forbid'."""
    from pydantic import ValidationError

    from keelci.manifest.schema import StrictModel
    from keelci.pruner.partition import SuiteLock

    tasks = [f"task-{i:02d}" for i in range(30)]
    lock = _create_suite_lock(tasks, tmp_path / "strict_suite.lock.yaml", seed=11)

    assert isinstance(lock, StrictModel)
    assert SuiteLock.model_config.get("extra") == "forbid"
    dumped = lock.model_dump(mode="json")
    _assert_finite_json(dumped)

    dumped["unexpected_rogue_field"] = "bad"
    with pytest.raises(ValidationError):
        SuiteLock.model_validate(dumped)


# ---------------------------------------------------------------------------
# F3.4: Holdout Audit Ledger (pruner/partition.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f34_01_holdout_ledger_creates_jsonl_and_appends_entry(tmp_path: Path) -> None:
    """T1-F3.4-01: HoldoutAuditLedger creates .keelci/holdout_audit.jsonl and appends entry."""
    from keelci.pruner.partition import HoldoutAuditLedger

    ledger_path = tmp_path / ".keelci" / "holdout_audit.jsonl"
    ledger = HoldoutAuditLedger(ledger_path)
    _ledger_append(
        ledger,
        suite_sha256="sha256:" + ("a" * 64),
        control_id="ctrl-1",
        quarter="2026-Q4",
    )

    assert ledger_path.is_file()
    lines = [ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["quarter_id"] == "2026-Q4"
    assert parsed["control_id"] == "ctrl-1"


def test_t1_f34_02_holdout_ledger_hash_chain_links_prev_and_entry_hash(tmp_path: Path) -> None:
    """T1-F3.4-02: Consecutive entries form a valid prev_hash -> entry_sha256 chain."""
    from keelci.pruner.partition import HoldoutAuditLedger

    ledger_path = tmp_path / ".keelci" / "holdout_audit.jsonl"
    ledger = HoldoutAuditLedger(ledger_path)
    for idx in range(3):
        _ledger_append(
            ledger,
            suite_sha256="sha256:" + ("b" * 64),
            control_id=f"ctrl-{idx}",
            quarter="2026-Q4",
        )

    rows = [
        json.loads(ln)
        for ln in ledger_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(rows) == 3
    assert rows[1]["prev_hash"] == rows[0]["entry_sha256"]
    assert rows[2]["prev_hash"] == rows[1]["entry_sha256"]
    assert rows[0]["entry_sha256"] != rows[1]["entry_sha256"]


def test_t1_f34_03_holdout_ledger_verifies_chain_integrity(tmp_path: Path) -> None:
    """T1-F3.4-03: HoldoutAuditLedger verifies intact hash-chain integrity."""
    from keelci.pruner.partition import HoldoutAuditLedger

    ledger_path = tmp_path / ".keelci" / "holdout_audit.jsonl"
    ledger = HoldoutAuditLedger(ledger_path)
    for idx in range(3):
        _ledger_append(
            ledger,
            suite_sha256="sha256:" + ("c" * 64),
            control_id=f"ctrl-{idx}",
            quarter="2026-Q4",
        )

    assert _ledger_verify(ledger) is True


def test_t1_f34_04_holdout_ledger_tracks_quarterly_usage_1_to_5(tmp_path: Path) -> None:
    """T1-F3.4-04: HoldoutAuditLedger tracks quarterly usage 1..5 out of 5."""
    from keelci.pruner.partition import HoldoutAuditLedger

    ledger = HoldoutAuditLedger(tmp_path / ".keelci" / "holdout_audit.jsonl")
    for idx in range(1, 6):
        _ledger_append(
            ledger,
            suite_sha256="sha256:" + ("d" * 64),
            control_id=f"ctrl-{idx}",
            quarter="2026-Q4",
        )
        used, remaining = _ledger_usage(ledger, quarter="2026-Q4")
        assert used == idx
        assert remaining == 5 - idx


def test_t1_f34_05_holdout_ledger_resets_budget_across_quarters(tmp_path: Path) -> None:
    """T1-F3.4-05: Exhausted 2026-Q4 budget resets cleanly to 0/5 in 2027-Q1."""
    from keelci.pruner.partition import HoldoutAuditLedger

    ledger = HoldoutAuditLedger(tmp_path / ".keelci" / "holdout_audit.jsonl")
    for idx in range(5):
        _ledger_append(
            ledger,
            suite_sha256="sha256:" + ("e" * 64),
            control_id=f"ctrl-q4-{idx}",
            quarter="2026-Q4",
        )

    used_q1, rem_q1 = _ledger_usage(ledger, quarter="2027-Q1")
    assert (used_q1, rem_q1) == (0, 5)

    _ledger_append(
        ledger,
        suite_sha256="sha256:" + ("e" * 64),
        control_id="ctrl-q1-0",
        quarter="2027-Q1",
    )
    used_q1_after, rem_q1_after = _ledger_usage(ledger, quarter="2027-Q1")
    assert (used_q1_after, rem_q1_after) == (1, 4)


# ---------------------------------------------------------------------------
# F3.5: 5-Gate Safe Rule Pruner (pruner/ablator.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f35_01_pruner_approves_valid_prune_when_all_5_gates_pass(tmp_path: Path) -> None:
    """T1-F3.5-01: evaluate_prune_candidate approves prune (ExitCode.OK) when all 5 gates pass."""
    from keelci.protocols import ExitCode

    tasks = [f"task-{i:03d}" for i in range(200)]
    lock = _create_suite_lock(tasks, tmp_path / "suite.lock.yaml", seed=42)
    dev_base = [1 if i < 85 else 0 for i in range(len(lock.dev_search))]
    dev_cand = [1 if i < 86 else 0 for i in range(len(lock.dev_search))]
    val_base = [1 if i < 51 else 0 for i in range(len(lock.val_confirm))]
    val_cand = [1 if i < 52 else 0 for i in range(len(lock.val_confirm))]

    res = _call_evaluate_prune(
        **_build_prune_candidate_kwargs(
            suite_lock=lock,
            control_id="legacy-prompt-block",
            mode="mode_a",
            dev_base=dev_base,
            dev_cand=dev_cand,
            val_base=val_base,
            val_cand=val_cand,
            cost_save_pct=12.0,
            token_save_pct=15.0,
            matched_budget_cand=0.86,
            matched_budget_bare=0.82,
            hard_boundary_violations=0,
            anchor_rewards=[float(x) for x in val_base],
        )
    )
    assert res.approved is True
    assert int(res.recommended_exit_code) == int(ExitCode.OK)


def test_t1_f35_02_pruner_evaluates_mode_a_and_mode_b_inputs(tmp_path: Path) -> None:
    """T1-F3.5-02: evaluate_prune_candidate handles both Mode-A binary and Mode-B K=3 inputs."""
    from keelci.protocols import ExitCode

    tasks_30 = [f"task-{i:02d}" for i in range(30)]
    lock_30 = _create_suite_lock(tasks_30, tmp_path / "suite30.lock.yaml", seed=42)
    dev_base_b = {tid: [0.75, 0.78, 0.77] for tid in lock_30.dev_search}
    dev_cand_b = {tid: [0.76, 0.79, 0.78] for tid in lock_30.dev_search}
    val_base_b = {tid: [0.75, 0.78, 0.77] for tid in lock_30.val_confirm}
    val_cand_b = {tid: [0.77, 0.80, 0.79] for tid in lock_30.val_confirm}

    res_b = _call_evaluate_prune(
        **_build_prune_candidate_kwargs(
            suite_lock=lock_30,
            control_id="ctrl-mode-b",
            mode="mode_b",
            dev_base=dev_base_b,
            dev_cand=dev_cand_b,
            val_base=val_base_b,
            val_cand=val_cand_b,
            cost_save_pct=8.0,
            token_save_pct=11.0,
            matched_budget_cand=0.79,
            matched_budget_bare=0.76,
            hard_boundary_violations=0,
        )
    )
    assert res_b.approved is True
    assert int(res_b.recommended_exit_code) == int(ExitCode.OK)


def test_t1_f35_03_pruner_checks_cost_token_savings_and_matched_budget_scaling(
    tmp_path: Path,
) -> None:
    """T1-F3.5-03: Pruner verifies >=5% cost / >=10% token drop and arXiv:2607.12227 scaling."""
    tasks = [f"task-{i:03d}" for i in range(200)]
    lock = _create_suite_lock(tasks, tmp_path / "suite.lock.yaml", seed=9)
    dev_base = [1] * len(lock.dev_search)
    dev_cand = [1] * len(lock.dev_search)
    val_base = [1] * len(lock.val_confirm)
    val_cand = [1] * len(lock.val_confirm)

    res = _call_evaluate_prune(
        **_build_prune_candidate_kwargs(
            suite_lock=lock,
            control_id="ctrl-savings",
            mode="mode_a",
            dev_base=dev_base,
            dev_cand=dev_cand,
            val_base=val_base,
            val_cand=val_cand,
            cost_save_pct=6.5,
            token_save_pct=12.0,
            matched_budget_cand=0.90,
            matched_budget_bare=0.84,
            hard_boundary_violations=0,
        )
    )
    assert res.approved is True
    assert res.cost_save_pct == pytest.approx(6.5)
    assert res.token_save_pct == pytest.approx(12.0)


def test_t1_f35_04_pruner_checks_hard_boundary_zero_and_generalization_gap(
    tmp_path: Path,
) -> None:
    """T1-F3.5-04: Pruner checks HARD_BOUNDARY == 0 and |dev - val| <= 0.05."""
    tasks = [f"task-{i:02d}" for i in range(30)]
    lock = _create_suite_lock(tasks, tmp_path / "suite30.lock.yaml", seed=5)
    dev_base_b = {tid: [0.80, 0.80, 0.80] for tid in lock.dev_search}
    dev_cand_b = {tid: [0.83, 0.83, 0.83] for tid in lock.dev_search}
    val_base_b = {tid: [0.80, 0.80, 0.80] for tid in lock.val_confirm}
    val_cand_b = {tid: [0.80, 0.80, 0.80] for tid in lock.val_confirm}

    res = _call_evaluate_prune(
        **_build_prune_candidate_kwargs(
            suite_lock=lock,
            control_id="ctrl-gap",
            mode="mode_b",
            dev_base=dev_base_b,
            dev_cand=dev_cand_b,
            val_base=val_base_b,
            val_cand=val_cand_b,
            cost_save_pct=10.0,
            token_save_pct=10.0,
            matched_budget_cand=0.81,
            matched_budget_bare=0.80,
            hard_boundary_violations=0,
        )
    )
    assert res.approved is True
    assert res.dev_val_gap == pytest.approx(0.03, abs=1e-6)
    assert res.dev_val_gap <= 0.05


def test_t1_f35_05_pruner_checks_gate5_dual_anchor_ons_safety(tmp_path: Path) -> None:
    """T1-F3.5-05: Pruner Gate 5 verifies Dual-Anchor PairedONSEProcess safety."""
    from keelci.protocols import ExitCode

    tasks = [f"task-{i:02d}" for i in range(30)]
    lock = _create_suite_lock(tasks, tmp_path / "suite30.lock.yaml", seed=13)
    dev_base_b = {tid: [0.80, 0.80, 0.80] for tid in lock.dev_search}
    dev_cand_b = {tid: [0.81, 0.81, 0.81] for tid in lock.dev_search}
    val_base_b = {tid: [0.80, 0.80, 0.80] for tid in lock.val_confirm}
    val_cand_b = {tid: [0.81, 0.81, 0.81] for tid in lock.val_confirm}
    anchor_rewards = [0.79 for _ in lock.val_confirm]

    res = _call_evaluate_prune(
        **_build_prune_candidate_kwargs(
            suite_lock=lock,
            control_id="ctrl-dual-anchor",
            mode="mode_b",
            dev_base=dev_base_b,
            dev_cand=dev_cand_b,
            val_base=val_base_b,
            val_cand=val_cand_b,
            cost_save_pct=11.0,
            token_save_pct=12.0,
            matched_budget_cand=0.81,
            matched_budget_bare=0.79,
            hard_boundary_violations=0,
            anchor_rewards=anchor_rewards,
        )
    )
    assert res.approved is True
    assert int(res.recommended_exit_code) == int(ExitCode.OK)


# ---------------------------------------------------------------------------
# F4.1: Static HTML/SVG Dashboard (cli/html_report.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f41_01_render_html_dashboard_emits_standalone_html5_svg() -> None:
    """T1-F4.1-01: render_html_dashboard emits valid standalone HTML5 with inline SVG."""
    from keelci.cli.html_report import render_html_dashboard
    from keelci.cli.reporters import build_gate_report_payload
    from keelci.stats import TrialFingerprint

    base_fp = TrialFingerprint(trial_id="b0", run_id="base", task_id="t0", reward=1.0)
    cand_fp = TrialFingerprint(trial_id="c0", run_id="cand", task_id="t0", reward=1.0)
    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            baseline_fps=[base_fp],
            candidate_fps=[cand_fp],
        )
    )
    html = render_html_dashboard(payload)
    assert_valid_static_html_dashboard(html)


def test_t1_f41_02_html_dashboard_renders_ons_wealth_curve_and_cancelled_zone() -> None:
    """T1-F4.1-02: HTML dashboard renders ONS wealth curve + shaded cancelled zone."""
    from keelci.cli.html_report import render_html_dashboard
    from keelci.cli.reporters import build_gate_report_payload

    traces = [
        {"pair_idx": i, "task_id": f"t-{i:02d}", "e_dual": 1.0 + i * 1.2}
        for i in range(22)
    ]
    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            exit_code=1,
            stopped_early=True,
            stop_reason="Dual-Anchor ONS crossed threshold at task 22/50",
            stop_task_id="t-21",
            stop_pair_idx=21,
            evaluated_tasks=22,
            total_tasks=50,
            cancelled_tasks=28,
            final_e_dual=26.2,
            max_e_dual=26.2,
            traces=traces,
        )
    )
    html = render_html_dashboard(payload)
    assert_valid_static_html_dashboard(html, require_cancelled_zone=True)


def test_t1_f41_03_html_dashboard_renders_six_axis_health_cards() -> None:
    """T1-F4.1-03: HTML dashboard renders all 6 behavioral axis health cards."""
    from keelci.cli.html_report import render_html_dashboard
    from keelci.cli.reporters import build_gate_report_payload
    from keelci.stats import TrialFingerprint

    base_fp = TrialFingerprint(
        trial_id="b0",
        run_id="base",
        task_id="t0",
        reward=1.0,
        cost_usd=0.05,
    )
    cand_fp = TrialFingerprint(
        trial_id="c0",
        run_id="cand",
        task_id="t0",
        reward=0.0,
        cost_usd=0.12,
        hard_boundary_violations=1,
        violated_rule_ids=["hb-1"],
        crr=0.0,
    )
    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            exit_code=1,
            baseline_fps=[base_fp],
            candidate_fps=[cand_fp],
            hard_boundary_triggered=True,
        )
    )
    html = render_html_dashboard(payload)
    assert_valid_static_html_dashboard(html)
    for ax in payload.axis_deltas:
        assert ax.axis.split(".", 1)[0] in html


def test_t1_f41_04_html_dashboard_renders_blame_waterfall_when_blame_present() -> None:
    """T1-F4.1-04: HTML dashboard renders Shapley-Taylor blame waterfall when blame is set."""
    from keelci.cli.html_report import render_html_dashboard
    from keelci.cli.reporters import build_gate_report_payload

    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            exit_code=1,
            blame=_make_blame_summary(),
        )
    )
    html = render_html_dashboard(payload)
    assert_valid_static_html_dashboard(html, require_blame=True)
    assert "INTERACTION_MODEL_X_HARNESS" in html


def test_t1_f41_05_html_dashboard_renders_pruner_exam_and_burndown_when_prune_present() -> None:
    """T1-F4.1-05: HTML dashboard renders 3-bucket pruner exam & burn-down when prune is set."""
    from keelci.cli.html_report import render_html_dashboard
    from keelci.cli.reporters import build_gate_report_payload

    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            exit_code=0,
            prune=_make_prune_summary(holdout_used=3, holdout_max=5),
        )
    )
    html = render_html_dashboard(payload)
    assert_valid_static_html_dashboard(html, require_prune=True)
    assert "legacy-cot-guard" in html


# ---------------------------------------------------------------------------
# F4.2: Rich Terminal Blame & Pruner UI (cli/ui.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f42_01_build_exit6_panel_renders_overfit_or_stale_diagnostic() -> None:
    """T1-F4.2-01: build_exit6_panel renders actionable diagnostic for OVERFIT_OR_STALE (6)."""
    from keelci.cli.ui import build_exit6_panel
    from keelci.pruner.partition import SuiteLockIntegrityError

    panel = build_exit6_panel(
        SuiteLockIntegrityError("suite.lock.yaml sha256 mismatch"),
        context="prune",
        prefix="Prune error:",
    )
    text = _render_ui_to_text(panel)
    assert "ExitCode 6" in text or "OVERFIT_OR_STALE" in text
    assert "suite.lock.yaml" in text


def test_t1_f42_02_rich_blame_stacked_bar_renders_axis_and_clash_contributions() -> None:
    """T1-F4.2-02: Rich blame stacked bar renders axis contributions and M x H clash flag."""
    text = _render_blame_ui(_make_blame_summary())
    assert "INTERACTION_MODEL_X_HARNESS" in text
    assert any(tok in text for tok in ("M", "MODEL"))
    assert any(tok in text for tok in ("H", "HARNESS"))


def test_t1_f42_03_rich_pruner_exam_card_and_burndown_meter_render() -> None:
    """T1-F4.2-03: Rich pruner 3-bucket exam card and burn-down meter render cleanly."""
    text = _render_pruner_ui(_make_prune_summary(holdout_used=2, holdout_max=5))
    lower = text.lower()
    assert "dev" in lower and "val" in lower and ("canary" in lower or "holdout" in lower)
    assert "2/5" in text or "2 / 5" in text


def test_t1_f42_04_ascii_only_true_renders_cp1252_safe_bars_without_unicode_blocks() -> None:
    """T1-F4.2-04: ascii_only=True renders cp1252-safe ASCII bars without block/em-dash chars."""
    blame_text = _render_blame_ui(_make_blame_summary(), ascii_only=True)
    prune_text = _render_pruner_ui(_make_prune_summary(), ascii_only=True)

    for text in (blame_text, prune_text):
        for forbidden in ("\u2588", "\u2591", "\u2014"):
            assert forbidden not in text
        text.encode("cp1252", errors="strict")


def test_t1_f42_05_rich_ui_markup_escaping_prevents_tag_injection() -> None:
    """T1-F4.2-05: Rich UI builders escape untrusted [red]...[/red] markup tags safely."""
    from keelci.cli.ui import build_exit6_panel

    evil = "[bold red]INJECTED[/bold red]"
    panel = build_exit6_panel(ValueError(evil), context=evil, prefix="Err:")
    exit6_text = _render_ui_to_text(panel)
    assert evil in exit6_text

    prune_text = _render_pruner_ui(_make_prune_summary(control_id=evil))
    assert evil in prune_text


# ---------------------------------------------------------------------------
# F4.3: PR Comment Card & Payload Updates (cli/reporters.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f43_01_gate_report_payload_accepts_optional_blame_and_prune() -> None:
    """T1-F4.3-01: GateReportPayload accepts optional blame and prune summary fields."""
    from keelci.cli.reporters import GateReportPayload, build_gate_report_payload

    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            blame=_make_blame_summary(),
            prune=_make_prune_summary(),
        )
    )
    assert isinstance(payload, GateReportPayload)
    assert payload.blame is not None
    assert payload.prune is not None
    _assert_finite_json(payload.model_dump(mode="json"))


def test_t1_f43_02_sprint2_payload_without_blame_or_prune_backward_compatible() -> None:
    """T1-F4.3-02: Sprint 2 GateReportPayload omitting blame/prune remains backward compatible."""
    from keelci.cli.reporters import build_gate_report_payload, render_pr_comment_card

    payload = build_gate_report_payload(
        gate_run_id="gate-s2-compat",
        candidate_run_id="cand-s2",
        baseline_run_id="base-s2",
        exit_code=0,
        evaluated_tasks=10,
        total_tasks=10,
    )
    assert payload.blame is None
    assert payload.prune is None
    md = render_pr_comment_card(payload)
    assert "## KeelCI Gate Report" in md
    assert "### Dual-Anchor ONS & Rollout Compute Savings" in md
    assert "### Local Reproduction" in md


def test_t1_f43_03_pr_comment_card_renders_blame_section_when_set() -> None:
    """T1-F4.3-03: render_pr_comment_card renders Shapley-Taylor Blame section when set."""
    from keelci.cli.reporters import build_gate_report_payload, render_pr_comment_card

    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            exit_code=1,
            blame=_make_blame_summary(),
        )
    )
    md = render_pr_comment_card(payload)
    assert "blame" in md.lower() or "shapley" in md.lower()
    assert "INTERACTION_MODEL_X_HARNESS" in md


def test_t1_f43_04_pr_comment_card_renders_pruner_section_when_set() -> None:
    """T1-F4.3-04: render_pr_comment_card renders Safe Rule Pruner section when set."""
    from keelci.cli.reporters import build_gate_report_payload, render_pr_comment_card

    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            exit_code=0,
            prune=_make_prune_summary(holdout_used=2, holdout_max=5),
        )
    )
    md = render_pr_comment_card(payload)
    assert "prune" in md.lower()
    assert "legacy-cot-guard" in md


def test_t1_f43_05_pr_comment_card_renders_overfit_or_stale_badge_for_exit6() -> None:
    """T1-F4.3-05: render_pr_comment_card renders OVERFIT_OR_STALE badge cleanly for exit_code=6."""
    from keelci.cli.reporters import build_gate_report_payload, render_pr_comment_card

    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            exit_code=6,
            stop_reason="dev-val generalization gap 0.070 > 0.050",
        )
    )
    assert payload.verdict == "OVERFIT_OR_STALE"
    md = render_pr_comment_card(payload)
    assert "OVERFIT_OR_STALE" in md
    assert "ExitCode `6`" in md


# ---------------------------------------------------------------------------
# F4.4: blame, prune, report --html CLI (cli/main.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f44_01_cli_help_exposes_blame_prune_and_report_html(
    cli_runner: Callable[..., CliResult],
) -> None:
    """T1-F4.4-01: blame --help, prune --help, and report --help expose Sprint 3 commands."""
    res_blame = cli_runner("blame", "--help")
    assert res_blame.returncode == 0, res_blame.stderr
    assert "--regrade-only" in res_blame.stdout

    res_prune = cli_runner("prune", "--help")
    assert res_prune.returncode == 0, res_prune.stderr
    for required_flag in ("--suite-lock", "--control-id", "--mode", "--audit-ledger"):
        assert required_flag in res_prune.stdout, (
            f"prune --help missing required flag {required_flag}: {res_prune.stdout}"
        )
    assert (
        ("--baseline-dir" in res_prune.stdout and "--candidate-dir" in res_prune.stdout)
        or ("--dev-base" in res_prune.stdout and "--dev-cand" in res_prune.stdout)
    ), f"prune --help missing baseline/candidate dir flags: {res_prune.stdout}"

    res_report = cli_runner("report", "--help")
    assert res_report.returncode == 0, res_report.stderr
    assert "--html" in res_report.stdout


def test_t1_f44_02_cli_blame_regrade_only_clean_on_archived_baseline(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T1-F4.4-02: keelci blame --regrade-only succeeds on matching archived baseline."""
    base_lock, cand_lock = write_two_harness_locks(tmp_path / "locks", changed_axes=("SCORER",))
    base_dir = tmp_path / "base_job"
    cand_dir = tmp_path / "cand_job"
    regrade_json = tmp_path / "regrade.json"
    rewards: dict[str, float] = {}
    for idx in range(4):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(
            base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid, reward=1.0
        )
        write_harbor_026_trial_dir(
            cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid, reward=1.0
        )
        rewards[tid] = 1.0
    regrade_json.write_text(json.dumps(rewards), encoding="utf-8")

    help_text = cli_runner("blame", "--help").stdout
    args = [
        "blame",
        "--base-lock",
        str(base_lock),
        "--cand-lock",
        str(cand_lock),
        "--baseline-dir",
        str(base_dir),
        "--candidate-dir",
        str(cand_dir),
        "--regrade-only",
    ]
    if "--regrade-json" in help_text:
        args.extend(["--regrade-json", str(regrade_json)])
    elif "--regraded-json" in help_text:
        args.extend(["--regraded-json", str(regrade_json)])
    else:
        pytest.fail(
            "keelci blame --help missing required --regrade-json / --regraded-json option"
        )

    res = cli_runner(*args)
    assert res.returncode == 0, res.stderr
    assert "NO_SCORER_DRIFT" in res.stdout


def test_t1_f44_03_cli_report_html_generates_standalone_dashboard_from_duckdb(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T1-F4.4-03: keelci report --html generates standalone HTML/SVG from DuckDB/sidecar."""
    base_dir = tmp_path / "base_rep"
    cand_dir = tmp_path / "cand_rep"
    for idx in range(5):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(
            base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid, reward=1.0
        )
        write_harbor_026_trial_dir(
            cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid, reward=1.0
        )

    db_path = tmp_path / "report_html.duckdb"
    gate_res = cli_runner(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--db-path",
        str(db_path),
        "--gate-run-id",
        "gate-html-01",
        "--json",
    )
    assert gate_res.returncode == 0, gate_res.stderr

    out_html = tmp_path / "dashboard.html"
    rep_res = cli_runner(
        "report",
        "--gate-run-id",
        "gate-html-01",
        "--db-path",
        str(db_path),
        "--html",
        str(out_html),
    )
    assert rep_res.returncode == 0, rep_res.stderr
    assert out_html.is_file()
    assert_valid_static_html_dashboard(out_html.read_text(encoding="utf-8"))


def test_t1_f44_04_cli_prune_invokes_pruner_end_to_end(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T1-F4.4-04: keelci prune executes end-to-end on valid continuous suite.lock.yaml."""
    tasks = [f"task-{i:02d}" for i in range(30)]
    suite_path = tmp_path / "suite.lock.yaml"
    lock = _create_suite_lock(tasks, suite_path, seed=42)

    base_reps = {tid: [0.76, 0.78, 0.77] for tid in tasks}
    cand_reps = {tid: [0.78, 0.80, 0.79] for tid in tasks}
    base_dir = write_continuous_harbor_job_dir(
        tmp_path / "base_prune",
        base_reps,
        cost_usd=0.10,
        tokens=1000,
    )
    cand_dir = write_continuous_harbor_job_dir(
        tmp_path / "cand_prune",
        cand_reps,
        cost_usd=0.08,
        tokens=800,
    )

    help_text = cli_runner("prune", "--help").stdout
    for required_flag in ("--suite-lock", "--control-id", "--mode", "--audit-ledger", "--json"):
        if required_flag not in help_text:
            pytest.fail(f"keelci prune --help missing required flag {required_flag}")

    args = [
        "prune",
        "--suite-lock",
        str(suite_path),
        "--control-id",
        "ctrl-e2e",
        "--mode",
        "mode_b",
        "--audit-ledger",
        str(tmp_path / ".keelci" / "holdout_audit.jsonl"),
        "--json",
    ]
    if "--baseline-dir" in help_text and "--candidate-dir" in help_text:
        args.extend(["--baseline-dir", str(base_dir), "--candidate-dir", str(cand_dir)])
    elif "--dev-base" in help_text and "--dev-cand" in help_text:
        args.extend(["--dev-base", str(base_dir), "--dev-cand", str(cand_dir)])
        if "--val-base" in help_text and "--val-cand" in help_text:
            args.extend(["--val-base", str(base_dir), "--val-cand", str(cand_dir)])
    else:
        pytest.fail(
            "keelci prune --help missing baseline/candidate directory flags "
            "(--baseline-dir/--candidate-dir or --dev-base/--dev-cand)"
        )

    res = cli_runner(*args)
    assert res.returncode == 0, f"prune failed (lock val={len(lock.val_confirm)}): {res.stderr}"
    parsed = json.loads(res.stdout)
    _assert_finite_json(parsed)
    assert parsed.get("approved") is True


def test_t1_f44_05_cli_commands_support_json_with_finite_json_tree(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T1-F4.4-05: blame, prune, and report --json emit finite JSON trees on stdout."""
    base_lock, cand_lock = write_two_harness_locks(tmp_path / "locks", changed_axes=("SCORER",))
    base_dir = tmp_path / "base_json"
    cand_dir = tmp_path / "cand_json"
    rewards: dict[str, float] = {}
    for idx in range(4):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(
            base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid, reward=1.0
        )
        write_harbor_026_trial_dir(
            cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid, reward=1.0
        )
        rewards[tid] = 1.0
    regrade_json = tmp_path / "regrade.json"
    regrade_json.write_text(json.dumps(rewards), encoding="utf-8")

    blame_help = cli_subprocess("blame", "--help").stdout
    blame_args = [
        "blame",
        "--base-lock",
        str(base_lock),
        "--cand-lock",
        str(cand_lock),
        "--baseline-dir",
        str(base_dir),
        "--candidate-dir",
        str(cand_dir),
        "--regrade-only",
        "--json",
    ]
    if "--regrade-json" in blame_help:
        blame_args.extend(["--regrade-json", str(regrade_json)])
    elif "--regraded-json" in blame_help:
        blame_args.extend(["--regraded-json", str(regrade_json)])
    else:
        pytest.fail(
            "keelci blame --help missing required --regrade-json / --regraded-json option"
        )

    blame_res = cli_subprocess(*blame_args)
    assert blame_res.returncode == 0, blame_res.stderr
    assert blame_res.stderr == ""
    _assert_finite_json(json.loads(blame_res.stdout))

    db_path = tmp_path / "json_check.duckdb"
    gate_res = cli_subprocess(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--db-path",
        str(db_path),
        "--gate-run-id",
        "gate-json-s3",
        "--json",
    )
    assert gate_res.returncode == 0, gate_res.stderr

    out_html = tmp_path / "out.html"
    rep_res = cli_subprocess(
        "report",
        "--gate-run-id",
        "gate-json-s3",
        "--db-path",
        str(db_path),
        "--html",
        str(out_html),
        "--json",
    )
    assert rep_res.returncode == 0, rep_res.stderr
    assert rep_res.stderr == ""
    data = json.loads(rep_res.stdout)
    _assert_finite_json(data)
    assert data["gate_run_id"] == "gate-json-s3"
    assert re.search(r"<!doctype html>", out_html.read_text(encoding="utf-8"), re.IGNORECASE)
