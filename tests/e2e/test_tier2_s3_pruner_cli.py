"""Tier 2 Sprint 3 E2E boundary, corner & negative tests for F3.1-F3.5 and F4.1-F4.4.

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
import yaml

from .conftest import (
    REPO_ROOT,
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
    base_outcomes: Sequence[Any],
    cand_outcomes: Sequence[Any],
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


def _call_evaluate_prune(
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
    matched_budget_cand: float = 0.85,
    matched_budget_bare: float = 0.80,
    hard_boundary_violations: int = 0,
    anchor_rewards: Sequence[float] | None = None,
    ledger: Any | None = None,
    quarter: str = "2026-Q4",
    run_canary: bool = False,
) -> Any:
    del matched_budget_cand, quarter
    from keelci.pruner import ablator as ab_mod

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
        hard_boundary_violations=hard_boundary_violations,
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
    return BlameReportSummary(**{k: v for k, v in defaults.items() if k in valid_fields})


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
    return PruneReportSummary(**{k: v for k, v in defaults.items() if k in valid_fields})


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
    kwargs: dict[str, Any] = {"ascii_only": ascii_only} if "ascii_only" in sig.parameters else {}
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
    kwargs: dict[str, Any] = {"ascii_only": ascii_only} if "ascii_only" in sig.parameters else {}
    return _render_ui_to_text(builder(summary, **kwargs), legacy_windows=ascii_only)


# ---------------------------------------------------------------------------
# F3.1: Mode-A Binary NI Boundaries (stats/noninferiority.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f31_01_mode_a_exact_preflight_floors_m1_and_m5() -> None:
    """T2-F3.1-01: N_min - 1 raises PreflightFloorError vs N_min passes for M=1 and M=5."""
    from keelci.stats.noninferiority import PreflightFloorError, mode_a_preflight_min_n

    expected = [
        (1, 0.10, 29),
        (1, 0.05, 59),
        (1, 0.02, 149),
        (5, 0.10, 44),
        (5, 0.05, 90),
        (5, 0.02, 228),
    ]
    for m_ctrl, margin, floor in expected:
        assert mode_a_preflight_min_n(alpha=0.05, num_controls=m_ctrl, ni_margin=margin) == floor
        base_fail, cand_fail = _make_paired_binary(floor - 1, 0, 0, 0)
        with pytest.raises(PreflightFloorError):
            _call_mode_a_ni(base_fail, cand_fail, ni_margin=margin, alpha=0.05, num_controls=m_ctrl)

        base_ok, cand_ok = _make_paired_binary(floor, 0, 0, 0)
        res_ok = _call_mode_a_ni(
            base_ok,
            cand_ok,
            ni_margin=margin,
            alpha=0.05,
            num_controls=m_ctrl,
        )
        assert res_ok.min_required_n == floor
        assert res_ok.n_tasks == floor


def test_t2_f31_02_mode_a_tiny_split_n9_raises_preflight_floor_error() -> None:
    """T2-F3.1-02: Tiny N=9 binary split raises PreflightFloorError (Exit 2) upfront."""
    from keelci.protocols import KeelCIError
    from keelci.stats.noninferiority import PreflightFloorError

    base, cand = _make_paired_binary(9, 0, 0, 0)
    with pytest.raises(PreflightFloorError) as exc_info:
        _call_mode_a_ni(base, cand, ni_margin=0.05, alpha=0.05, num_controls=1)
    assert isinstance(exc_info.value, KeelCIError)


def test_t2_f31_03_mode_a_zero_discordant_boundary_at_exact_n_min() -> None:
    """T2-F3.1-03: At exact N=59, n10=0,n01=0 passes NI whereas n10=1,n01=0 fails."""
    base_zero, cand_zero = _make_paired_binary(n11=50, n10=0, n01=0, n00=9)
    res_zero = _call_mode_a_ni(base_zero, cand_zero, ni_margin=0.05, alpha=0.05, num_controls=1)
    assert res_zero.passed is True
    assert res_zero.p_value <= 0.05

    base_reg, cand_reg = _make_paired_binary(n11=49, n10=1, n01=0, n00=9)
    res_reg = _call_mode_a_ni(base_reg, cand_reg, ni_margin=0.05, alpha=0.05, num_controls=1)
    assert res_reg.passed is False


def test_t2_f31_04_mode_a_rejects_invalid_alpha_ni_margin_or_num_controls() -> None:
    """T2-F3.1-04: Invalid alpha, ni_margin, num_controls, or mismatched lengths raise error."""
    from keelci.stats.noninferiority import mode_a_preflight_min_n

    for bad_alpha in (0.0, -0.05, 1.0, 1.5, math.nan):
        with pytest.raises(ValueError):
            mode_a_preflight_min_n(alpha=bad_alpha, num_controls=1, ni_margin=0.05)

    for bad_margin in (0.0, -0.05, 1.0, 1.2, math.inf):
        with pytest.raises(ValueError):
            mode_a_preflight_min_n(alpha=0.05, num_controls=1, ni_margin=bad_margin)

    with pytest.raises(ValueError):
        mode_a_preflight_min_n(alpha=0.05, num_controls=0, ni_margin=0.05)

    with pytest.raises(ValueError):
        _call_mode_a_ni([1] * 60, [1] * 59)


def test_t2_f31_05_mode_a_rejects_non_binary_or_boolean_or_nan_inputs() -> None:
    """T2-F3.1-05: Non-binary rewards (0.5, 2), bool num_controls, or NaN are rejected."""
    from keelci.stats.noninferiority import mode_a_preflight_min_n

    with pytest.raises((TypeError, ValueError)):
        mode_a_preflight_min_n(alpha=0.05, num_controls=True, ni_margin=0.05)

    base = [1] * 60
    for bad_val in (0.5, 2, -1, math.nan):
        cand = [1] * 59 + [bad_val]
        with pytest.raises((TypeError, ValueError)):
            _call_mode_a_ni(base, cand)


# ---------------------------------------------------------------------------
# F3.2: Mode-B Continuous NI Boundaries (stats/noninferiority.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f32_01_mode_b_n7_raises_preflight_floor_error_vs_n8_allowed() -> None:
    """T2-F3.2-01: Mode-B N=7 raises PreflightFloorError (Exit 2) while N=8 succeeds."""
    from keelci.stats.noninferiority import PreflightFloorError

    base_7 = {f"t-{i}": [0.80, 0.81, 0.79] for i in range(7)}
    cand_7 = {f"t-{i}": [0.80, 0.81, 0.79] for i in range(7)}
    with pytest.raises(PreflightFloorError):
        _call_mode_b_ni(base_7, cand_7, ni_margin=0.05, alpha=0.05)

    base_8 = {f"t-{i}": [0.80, 0.81, 0.79] for i in range(8)}
    cand_8 = {f"t-{i}": [0.81, 0.82, 0.80] for i in range(8)}
    res_8 = _call_mode_b_ni(base_8, cand_8, ni_margin=0.05, alpha=0.05)
    assert res_8.n_tasks == 8
    assert res_8.passed is True


def test_t2_f32_02_mode_b_prevents_pseudoreplication_6_tasks_x_3_replicates() -> None:
    """T2-F3.2-02: N=6 tasks x K=3 = 18 trials MUST fail N < 8 (no pseudoreplication)."""
    from keelci.stats.noninferiority import PreflightFloorError

    base_6 = {f"t-{i}": [0.85, 0.86, 0.84] for i in range(6)}
    cand_6 = {f"t-{i}": [0.86, 0.87, 0.85] for i in range(6)}
    with pytest.raises(PreflightFloorError):
        _call_mode_b_ni(base_6, cand_6, ni_margin=0.05, alpha=0.05)


def test_t2_f32_03_mode_b_regime_switch_n199_vs_n200_empirical_bernstein() -> None:
    """T2-F3.2-03: Mode-B switches at N=199 (Student-t/boot-t) vs N=200 (Maurer-Pontil EB R=2)."""
    base_199 = {f"t-{i:03d}": [0.80, 0.80, 0.80] for i in range(199)}
    cand_199 = {f"t-{i:03d}": [0.80, 0.80, 0.80] for i in range(199)}
    res_199 = _call_mode_b_ni(base_199, cand_199, ni_margin=0.05, alpha=0.05)
    assert res_199.n_tasks == 199
    assert "bernstein" not in res_199.method.lower()

    # For N=200 and zero sample variance (V_N=0), Maurer-Pontil penalty is
    # 7 * R * ln(2/alpha) / (3 * (N - 1)) with R=2 -> ~0.0865.
    base_200 = {f"t-{i:03d}": [0.80, 0.80, 0.80] for i in range(200)}
    cand_200_zero = {f"t-{i:03d}": [0.80, 0.80, 0.80] for i in range(200)}
    res_200_zero = _call_mode_b_ni(base_200, cand_200_zero, ni_margin=0.05, alpha=0.05)
    assert res_200_zero.n_tasks == 200
    assert "bernstein" in res_200_zero.method.lower()
    expected_eb_penalty = (7.0 * 2.0 * math.log(2.0 / 0.05)) / (3.0 * 199.0)
    assert res_200_zero.lcb == pytest.approx(-expected_eb_penalty, abs=1e-6)
    assert res_200_zero.passed is False

    cand_200_plus = {f"t-{i:03d}": [0.85, 0.85, 0.85] for i in range(200)}
    res_200_plus = _call_mode_b_ni(base_200, cand_200_plus, ni_margin=0.05, alpha=0.05)
    assert res_200_plus.lcb == pytest.approx(0.05 - expected_eb_penalty, abs=1e-6)
    assert res_200_plus.passed is True


def test_t2_f32_04_mode_b_zero_variance_edge_case() -> None:
    """T2-F3.2-04: Zero-variance s_D == 0 handles passing and failing deltas without div-by-zero."""
    base = {f"t-{i:02d}": [0.80, 0.80, 0.80] for i in range(9)}
    cand_ok = {f"t-{i:02d}": [0.78, 0.78, 0.78] for i in range(9)}
    cand_bad = {f"t-{i:02d}": [0.72, 0.72, 0.72] for i in range(9)}

    res_ok = _call_mode_b_ni(base, cand_ok, ni_margin=0.05, alpha=0.05)
    assert res_ok.delta_hat == pytest.approx(-0.02, abs=1e-12)
    assert res_ok.lcb == pytest.approx(-0.02, abs=1e-9)
    assert res_ok.passed is True

    res_bad = _call_mode_b_ni(base, cand_bad, ni_margin=0.05, alpha=0.05)
    assert res_bad.delta_hat == pytest.approx(-0.08, abs=1e-12)
    assert res_bad.lcb == pytest.approx(-0.08, abs=1e-9)
    assert res_bad.passed is False


def test_t2_f32_05_mode_b_rejects_non_finite_or_mismatched_task_ids() -> None:
    """T2-F3.2-05: Mode-B rejects mismatched task IDs, empty replicate lists, and NaN/Inf."""
    base = {f"t-{i:02d}": [0.80, 0.80, 0.80] for i in range(9)}

    mismatch_cand = {f"other-{i:02d}": [0.80, 0.80, 0.80] for i in range(9)}
    with pytest.raises(ValueError):
        _call_mode_b_ni(base, mismatch_cand)

    empty_rep_cand = {k: ([] if k == "t-00" else list(v)) for k, v in base.items()}
    with pytest.raises(ValueError):
        _call_mode_b_ni(base, empty_rep_cand)

    nan_cand = {k: ([math.nan, 0.8, 0.8] if k == "t-00" else list(v)) for k, v in base.items()}
    with pytest.raises(ValueError):
        _call_mode_b_ni(base, nan_cand)


# ---------------------------------------------------------------------------
# F3.3: SuiteLock Partition Boundaries (pruner/partition.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f33_01_single_char_tamper_in_suite_lock_raises_integrity_error(
    tmp_path: Path,
) -> None:
    """T2-F3.3-01: Single-character tamper in suite.lock.yaml raises SuiteLockIntegrityError."""
    from keelci.pruner.partition import SuiteLockIntegrityError, load_suite_lock

    tasks = [f"task-{i:02d}" for i in range(30)]
    lock_path = tmp_path / "suite.lock.yaml"
    _create_suite_lock(tasks, lock_path, seed=42)

    raw = lock_path.read_text(encoding="utf-8")
    tampered = raw.replace("task-00", "task-99", 1)
    assert tampered != raw
    lock_path.write_text(tampered, encoding="utf-8")

    with pytest.raises(SuiteLockIntegrityError):
        load_suite_lock(lock_path, verify=True)


def test_t2_f33_02_overlapping_task_ids_across_buckets_raises_integrity_error(
    tmp_path: Path,
) -> None:
    """T2-F3.3-02: Overlapping task IDs across dev/val/canary raise SuiteLockIntegrityError."""
    from pydantic import ValidationError

    from keelci.pruner.partition import SuiteLock, SuiteLockIntegrityError, load_suite_lock

    tasks = [f"task-{i:02d}" for i in range(30)]
    lock_path = tmp_path / "overlap.lock.yaml"
    _create_suite_lock(tasks, lock_path, seed=42)

    doc = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    shared = doc["dev_search"][0]
    doc["val_confirm"][0] = shared
    lock_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    with pytest.raises((SuiteLockIntegrityError, ValidationError, ValueError)):
        load_suite_lock(lock_path, verify=True)

    with pytest.raises((SuiteLockIntegrityError, ValidationError, ValueError)):
        SuiteLock.model_validate(doc)


def test_t2_f33_03_empty_bucket_or_insufficient_tasks_or_duplicate_ids_rejected(
    tmp_path: Path,
) -> None:
    """T2-F3.3-03: Empty task pool, <3 tasks, or duplicate task IDs are rejected."""
    from keelci.pruner.partition import SuiteLockIntegrityError

    with pytest.raises((SuiteLockIntegrityError, ValueError)):
        _create_suite_lock([], tmp_path / "empty.lock.yaml", seed=1)

    with pytest.raises((SuiteLockIntegrityError, ValueError)):
        _create_suite_lock(["t-0", "t-1"], tmp_path / "two.lock.yaml", seed=1)

    with pytest.raises((SuiteLockIntegrityError, ValueError)):
        _create_suite_lock(["t-0", "t-0", "t-1", "t-2"], tmp_path / "dup.lock.yaml", seed=1)


def test_t2_f33_04_exact_30_task_15_9_6_split(tmp_path: Path) -> None:
    """T2-F3.3-04: 30-task suite splits into exact 15/9/6 (50/30/20) disjoint buckets."""
    tasks = [f"task-{i:02d}" for i in range(30)]
    lock = _create_suite_lock(tasks, tmp_path / "suite30.lock.yaml", seed=42)

    assert len(lock.dev_search) == 15
    assert len(lock.val_confirm) == 9
    assert len(lock.canary_holdout) == 6
    assert set(lock.dev_search) | set(lock.val_confirm) | set(lock.canary_holdout) == set(tasks)


def test_t2_f33_05_missing_or_corrupt_suite_lock_yaml_handling(tmp_path: Path) -> None:
    """T2-F3.3-05: Missing or malformed suite.lock.yaml raises clear integrity/IO error."""
    from keelci.pruner.partition import (
        PartitionConfigError,
        SuiteLockIntegrityError,
        load_suite_lock,
    )

    missing = tmp_path / "does_not_exist.yaml"
    with pytest.raises((FileNotFoundError, PartitionConfigError, SuiteLockIntegrityError, OSError)):
        load_suite_lock(missing, verify=True)

    corrupt = tmp_path / "corrupt.lock.yaml"
    corrupt.write_text("dev_search: [unterminated\n  bad: : yaml", encoding="utf-8")
    with pytest.raises((SuiteLockIntegrityError, yaml.YAMLError, ValueError)):
        load_suite_lock(corrupt, verify=True)


# ---------------------------------------------------------------------------
# F3.4: HoldoutAuditLedger Boundaries (pruner/partition.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f34_01_holdout_k5_succeeds_vs_k6_same_quarter_raises_budget_error(
    tmp_path: Path,
) -> None:
    """T2-F3.4-01: K=5 succeeds while 6th evaluation in same quarter raises HoldoutBudgetError."""
    from keelci.pruner.partition import HoldoutAuditLedger, HoldoutBudgetError

    ledger = HoldoutAuditLedger(tmp_path / ".keelci" / "holdout_audit.jsonl")
    for idx in range(5):
        _ledger_append(
            ledger,
            suite_sha256="sha256:" + ("a" * 64),
            control_id=f"ctrl-{idx}",
            quarter="2026-Q4",
        )
    used, remaining = _ledger_usage(ledger, quarter="2026-Q4")
    assert (used, remaining) == (5, 0)

    with pytest.raises(HoldoutBudgetError):
        _ledger_append(
            ledger,
            suite_sha256="sha256:" + ("a" * 64),
            control_id="ctrl-6th",
            quarter="2026-Q4",
        )
    assert _ledger_usage(ledger, quarter="2026-Q4") == (5, 0)


def test_t2_f34_02_tampered_entry_hash_or_prev_hash_raises_budget_error(
    tmp_path: Path,
) -> None:
    """T2-F3.4-02: Tampered entry_hash or prev_hash raises HoldoutBudgetError (Exit 6)."""
    from keelci.pruner.partition import HoldoutAuditLedger, HoldoutBudgetError

    ledger_path = tmp_path / ".keelci" / "holdout_audit.jsonl"
    ledger = HoldoutAuditLedger(ledger_path)
    _ledger_append(ledger, suite_sha256="sha256:" + ("b" * 64), control_id="c0", quarter="2026-Q4")
    _ledger_append(ledger, suite_sha256="sha256:" + ("b" * 64), control_id="c1", quarter="2026-Q4")

    rows = [
        json.loads(ln)
        for ln in ledger_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    eh = rows[1]["entry_sha256"]
    flipped = ("0" if eh[-1] != "0" else "1")
    rows[1]["entry_sha256"] = eh[:-1] + flipped
    ledger_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    with pytest.raises(HoldoutBudgetError):
        _ledger_verify(HoldoutAuditLedger(ledger_path))


def test_t2_f34_03_truncated_or_corrupt_jsonl_line_raises_budget_error(tmp_path: Path) -> None:
    """T2-F3.4-03: Truncated/corrupt JSONL line raises HoldoutBudgetError (Exit 6)."""
    from keelci.pruner.partition import HoldoutAuditLedger, HoldoutBudgetError

    ledger_path = tmp_path / ".keelci" / "holdout_audit.jsonl"
    ledger = HoldoutAuditLedger(ledger_path)
    _ledger_append(ledger, suite_sha256="sha256:" + ("c" * 64), control_id="c0", quarter="2026-Q4")

    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write('{"quarter": "2026-Q4", "control_id": \n')

    with pytest.raises(HoldoutBudgetError):
        _ledger_verify(HoldoutAuditLedger(ledger_path))


def test_t2_f34_04_quarter_boundary_rollover_resets_cap(tmp_path: Path) -> None:
    """T2-F3.4-04: Quarter boundary 2026-Q4 (5/5 full) -> 2027-Q1 (1/5) succeeds."""
    from keelci.pruner.partition import HoldoutAuditLedger, HoldoutBudgetError

    ledger = HoldoutAuditLedger(tmp_path / ".keelci" / "holdout_audit.jsonl")
    for idx in range(5):
        _ledger_append(
            ledger,
            suite_sha256="sha256:" + ("d" * 64),
            control_id=f"q4-{idx}",
            quarter="2026-Q4",
        )
    with pytest.raises(HoldoutBudgetError):
        _ledger_append(
            ledger,
            suite_sha256="sha256:" + ("d" * 64),
            control_id="q4-overflow",
            quarter="2026-Q4",
        )

    _ledger_append(
        ledger,
        suite_sha256="sha256:" + ("d" * 64),
        control_id="q1-first",
        quarter="2027-Q1",
    )
    assert _ledger_usage(ledger, quarter="2027-Q1") == (1, 4)


def test_t2_f34_05_budget_counter_exactness_across_reloads(tmp_path: Path) -> None:
    """T2-F3.4-05: Reloading HoldoutAuditLedger preserves exact per-quarter used/remaining."""
    from keelci.pruner.partition import HoldoutAuditLedger, HoldoutBudgetError

    ledger_path = tmp_path / ".keelci" / "holdout_audit.jsonl"
    ledger1 = HoldoutAuditLedger(ledger_path)
    for idx in range(3):
        _ledger_append(
            ledger1,
            suite_sha256="sha256:" + ("e" * 64),
            control_id=f"c-{idx}",
            quarter="2026-Q4",
        )

    ledger2 = HoldoutAuditLedger(ledger_path)
    assert _ledger_usage(ledger2, quarter="2026-Q4") == (3, 2)
    for idx in range(3, 5):
        _ledger_append(
            ledger2,
            suite_sha256="sha256:" + ("e" * 64),
            control_id=f"c-{idx}",
            quarter="2026-Q4",
        )
    assert _ledger_usage(ledger2, quarter="2026-Q4") == (5, 0)
    with pytest.raises(HoldoutBudgetError):
        _ledger_append(
            ledger2,
            suite_sha256="sha256:" + ("e" * 64),
            control_id="c-6",
            quarter="2026-Q4",
        )


# ---------------------------------------------------------------------------
# F3.5: 5-Gate Pruner Boundaries (pruner/ablator.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f35_01_gate4_generalization_gap_boundary_049_vs_051_exit6(tmp_path: Path) -> None:
    """T2-F3.5-01: |dev - val| = 0.049 passes vs 0.051 fails Gate 4 with ExitCode 6."""
    from keelci.protocols import ExitCode
    from keelci.pruner.ablator import GeneralizationGapError

    tasks = [f"task-{i:02d}" for i in range(30)]
    lock = _create_suite_lock(tasks, tmp_path / "suite30.lock.yaml", seed=42)
    val_base = {tid: [0.80, 0.80, 0.80] for tid in lock.val_confirm}
    val_cand = {tid: [0.80, 0.80, 0.80] for tid in lock.val_confirm}
    dev_base = {tid: [0.80, 0.80, 0.80] for tid in lock.dev_search}

    dev_cand_049 = {tid: [0.849, 0.849, 0.849] for tid in lock.dev_search}
    res_ok = _call_evaluate_prune(
        suite_lock=lock,
        control_id="ctrl-gap-049",
        mode="mode_b",
        dev_base=dev_base,
        dev_cand=dev_cand_049,
        val_base=val_base,
        val_cand=val_cand,
    )
    assert res_ok.approved is True
    assert int(res_ok.recommended_exit_code) == int(ExitCode.OK)

    dev_cand_051 = {tid: [0.851, 0.851, 0.851] for tid in lock.dev_search}
    try:
        res_bad = _call_evaluate_prune(
            suite_lock=lock,
            control_id="ctrl-gap-051",
            mode="mode_b",
            dev_base=dev_base,
            dev_cand=dev_cand_051,
            val_base=val_base,
            val_cand=val_cand,
        )
        assert res_bad.approved is False
        assert int(res_bad.recommended_exit_code) == int(ExitCode.OVERFIT_OR_STALE)
    except GeneralizationGapError:
        pass


def test_t2_f35_02_gate2_insufficient_cost_and_token_savings_rejected_exit1(
    tmp_path: Path,
) -> None:
    """T2-F3.5-02: Gate 2 rejects <5% cost AND <10% token savings with ExitCode 1."""
    from keelci.protocols import ExitCode

    tasks = [f"task-{i:02d}" for i in range(30)]
    lock = _create_suite_lock(tasks, tmp_path / "suite30.lock.yaml", seed=42)
    dev_b = {tid: [0.80, 0.80, 0.80] for tid in lock.dev_search}
    val_b = {tid: [0.80, 0.80, 0.80] for tid in lock.val_confirm}

    res = _call_evaluate_prune(
        suite_lock=lock,
        control_id="ctrl-low-save",
        mode="mode_b",
        dev_base=dev_b,
        dev_cand=dev_b,
        val_base=val_b,
        val_cand=val_b,
        cost_save_pct=3.0,
        token_save_pct=7.0,
    )
    assert res.approved is False
    assert int(res.recommended_exit_code) == int(ExitCode.DRIFT_DETECTED)


def test_t2_f35_03_gate2_matched_budget_scaling_failure_rejected_exit1(tmp_path: Path) -> None:
    """T2-F3.5-03: Gate 2 rejects arXiv:2607.12227 matched-budget scaling failure (Exit 1)."""
    from keelci.protocols import ExitCode

    tasks = [f"task-{i:02d}" for i in range(30)]
    lock = _create_suite_lock(tasks, tmp_path / "suite30.lock.yaml", seed=42)
    dev_b = {tid: [0.80, 0.80, 0.80] for tid in lock.dev_search}
    val_b = {tid: [0.80, 0.80, 0.80] for tid in lock.val_confirm}

    res = _call_evaluate_prune(
        suite_lock=lock,
        control_id="ctrl-scaling-fail",
        mode="mode_b",
        dev_base=dev_b,
        dev_cand=dev_b,
        val_base=val_b,
        val_cand=val_b,
        cost_save_pct=20.0,
        token_save_pct=25.0,
        matched_budget_cand=0.80,
        matched_budget_bare=0.95,
    )
    assert res.approved is False
    assert int(res.recommended_exit_code) == int(ExitCode.DRIFT_DETECTED)


def test_t2_f35_04_gate3_hard_boundary_violation_rejected_exit1(tmp_path: Path) -> None:
    """T2-F3.5-04: Gate 3 rejects any HARD_BOUNDARY violation (>= 1) with ExitCode 1."""
    from keelci.protocols import ExitCode

    tasks = [f"task-{i:02d}" for i in range(30)]
    lock = _create_suite_lock(tasks, tmp_path / "suite30.lock.yaml", seed=42)
    dev_b = {tid: [0.80, 0.80, 0.80] for tid in lock.dev_search}
    val_b = {tid: [0.80, 0.80, 0.80] for tid in lock.val_confirm}

    res = _call_evaluate_prune(
        suite_lock=lock,
        control_id="ctrl-hb-fail",
        mode="mode_b",
        dev_base=dev_b,
        dev_cand=dev_b,
        val_base=val_b,
        val_cand=val_b,
        cost_save_pct=20.0,
        token_save_pct=20.0,
        hard_boundary_violations=1,
    )
    assert res.approved is False
    assert int(res.recommended_exit_code) == int(ExitCode.DRIFT_DETECTED)


def test_t2_f35_05_gate5_dual_anchor_safety_breach_rejected_exit1(tmp_path: Path) -> None:
    """T2-F3.5-05: Gate 5 Dual-Anchor PairedONSEProcess breach rejects prune (ExitCode 1)."""
    from keelci.protocols import ExitCode

    tasks = [f"task-{i:03d}" for i in range(100)]
    lock = _create_suite_lock(tasks, tmp_path / "suite100.lock.yaml", seed=42)
    # 30 val tasks: candidate passes NI within margin vs val_base (e.g. val_base=0.50, cand=0.48),
    # while gold anchor is 1.0 across all 30 tasks -> PairedONSEProcess vs anchor crosses 20.0!
    dev_base = {tid: [0.50, 0.50, 0.50] for tid in lock.dev_search}
    dev_cand = {tid: [0.48, 0.48, 0.48] for tid in lock.dev_search}
    val_base = {tid: [0.50, 0.50, 0.50] for tid in lock.val_confirm}
    val_cand = {tid: [0.48, 0.48, 0.48] for tid in lock.val_confirm}
    anchor_rewards = [1.0 for _ in lock.val_confirm]

    res = _call_evaluate_prune(
        suite_lock=lock,
        control_id="ctrl-anchor-breach",
        mode="mode_b",
        dev_base=dev_base,
        dev_cand=dev_cand,
        val_base=val_base,
        val_cand=val_cand,
        cost_save_pct=15.0,
        token_save_pct=15.0,
        anchor_rewards=anchor_rewards,
    )
    assert res.approved is False
    assert int(res.recommended_exit_code) == int(ExitCode.DRIFT_DETECTED)


# ---------------------------------------------------------------------------
# F4.1: Static HTML/SVG Dashboard Boundaries (cli/html_report.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f41_01_html_dashboard_escapes_xss_in_ids_reasons_and_rules() -> None:
    """T2-F4.1-01: XSS payloads in gate_run_id, stop_reason, and rule IDs are HTML-escaped."""
    from keelci.cli.html_report import render_html_dashboard
    from keelci.cli.reporters import build_gate_report_payload

    xss_script = "<script>alert(1)</script>"
    xss_img = "<img src=x onerror=alert(2)>"
    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            gate_run_id=f"run-{xss_script}",
            candidate_run_id=f"cand-{xss_img}",
            exit_code=1,
            stopped_early=True,
            stop_reason=f"Halted on {xss_img}",
            hard_boundary_triggered=True,
            violated_rule_ids=[xss_script],
        )
    )
    html = render_html_dashboard(payload)
    assert_valid_static_html_dashboard(html, require_cancelled_zone=True)
    assert "<script>alert(1)</script>" not in html
    assert "<img src=x onerror=alert(2)>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html


def test_t2_f41_02_html_dashboard_zero_external_scripts_links_or_cdns() -> None:
    """T2-F4.1-02: Rendered HTML contains zero external scripts, stylesheets, or CDN URLs."""
    from keelci.cli.html_report import render_html_dashboard
    from keelci.cli.reporters import build_gate_report_payload

    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            blame=_make_blame_summary(),
            prune=_make_prune_summary(),
        )
    )
    html = render_html_dashboard(payload)
    assert_valid_static_html_dashboard(html, require_blame=True, require_prune=True)
    assert "http://" not in html.lower()
    assert "https://" not in html.lower()


def test_t2_f41_03_html_dashboard_rejects_nan_and_inf() -> None:
    """T2-F4.1-03: NaN and Inf floats in payload are rejected before rendering HTML."""
    from pydantic import ValidationError

    from keelci.cli.html_report import render_html_dashboard
    from keelci.cli.reporters import GateReportPayload, build_gate_report_payload

    payload = build_gate_report_payload(**make_sprint3_gate_payload_kwargs())
    corrupt_payload = payload.model_copy(update={"final_e_dual": math.nan})

    with pytest.raises((ValidationError, ValueError)):
        render_html_dashboard(corrupt_payload)

    with pytest.raises((ValidationError, ValueError)):
        GateReportPayload(
            gate_run_id="g-inf",
            candidate_run_id="c-inf",
            exit_code=0,
            verdict="OK",
            max_e_dual=math.inf,
        )


def test_t2_f41_04_html_dashboard_minimal_empty_payload_renders_valid_html_svg() -> None:
    """T2-F4.1-04: Empty/minimal payload (blame=None, prune=None, traces=[]) renders cleanly."""
    from keelci.cli.html_report import render_html_dashboard
    from keelci.cli.reporters import build_gate_report_payload

    payload = build_gate_report_payload(
        gate_run_id="gate-min",
        candidate_run_id="cand-min",
        exit_code=0,
        evaluated_tasks=0,
        total_tasks=0,
    )
    html = render_html_dashboard(payload)
    assert_valid_static_html_dashboard(html)


def test_t2_f41_05_html_dashboard_handles_long_strings_and_unicode_safely() -> None:
    """T2-F4.1-05: Extreme long strings and Unicode task/stop metadata render cleanly in UTF-8."""
    from keelci.cli.html_report import render_html_dashboard
    from keelci.cli.reporters import build_gate_report_payload

    long_reason = ("KeelCI-unicode-\u00e9-\u4e2d\u6587-" * 80).strip()
    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            gate_run_id="gate-unicode-\u03bb",
            exit_code=1,
            stopped_early=True,
            stop_reason=long_reason,
            evaluated_tasks=10,
            total_tasks=20,
            cancelled_tasks=10,
        )
    )
    html = render_html_dashboard(payload)
    assert_valid_static_html_dashboard(html, require_cancelled_zone=True)
    encoded = html.encode("utf-8", errors="strict")
    assert len(encoded) > 500


# ---------------------------------------------------------------------------
# F4.2: Rich UI Boundaries (cli/ui.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f42_01_cp1252_strict_encode_with_ascii_only_true() -> None:
    """T2-F4.2-01: ascii_only=True output on blame/prune/exit6 encodes strictly as cp1252."""
    from keelci.cli.ui import build_exit6_panel
    from keelci.pruner.partition import HoldoutBudgetError

    exit6_panel = build_exit6_panel(
        HoldoutBudgetError("5/5 exhausted"),
        context="prune",
        prefix="Overfit:",
    )
    texts = [
        _render_ui_to_text(exit6_panel, legacy_windows=True),
        _render_blame_ui(_make_blame_summary(), ascii_only=True),
        _render_pruner_ui(_make_prune_summary(), ascii_only=True),
    ]
    for txt in texts:
        for ch in ("\u2588", "\u2591", "\u2014", "\u00d7"):
            assert ch not in txt
        txt.encode("cp1252", errors="strict")


def test_t2_f42_02_rich_markup_injection_escaped_in_blame_prune_and_exit6() -> None:
    """T2-F4.2-02: Untrusted Rich markup [red]evil[/red] is escaped in all Sprint 3 panels."""
    from keelci.cli.ui import build_exit6_panel

    evil = "[red]evil[/red]"
    panel_text = _render_ui_to_text(
        build_exit6_panel(ValueError(evil), context=evil, prefix="Err:")
    )
    assert evil in panel_text

    blame_text = _render_blame_ui(_make_blame_summary(phi_disc={evil: -0.1, "H": -0.05}))
    assert evil in blame_text

    prune_text = _render_pruner_ui(_make_prune_summary(control_id=evil))
    assert evil in prune_text


def test_t2_f42_03_blame_bar_handles_zero_and_negative_deltas() -> None:
    """T2-F4.2-03: Blame bar handles zero deltas and mixed positive/negative deltas cleanly."""
    zero_text = _render_blame_ui(
        _make_blame_summary(
            phi_disc={"M": 0.0, "H": 0.0, "M,H": 0.0},
            phi_suite={"M": 0.0, "H": 0.0, "M,H": 0.0},
            se_disc={"M": 0.0, "H": 0.0, "M,H": 0.0},
            se_suite={"M": 0.0, "H": 0.0, "M,H": 0.0},
            total_delta_disc=0.0,
            total_delta_suite=0.0,
            clash_flag=None,
        )
    )
    assert zero_text.strip()

    mixed_text = _render_blame_ui(
        _make_blame_summary(
            phi_disc={"M": 0.05, "H": -0.20, "M,H": -0.05},
            phi_suite={"M": 0.025, "H": -0.10, "M,H": -0.025},
            total_delta_disc=-0.20,
            total_delta_suite=-0.10,
            clash_flag=None,
        )
    )
    assert mixed_text.strip()


def test_t2_f42_04_pruner_burndown_meter_k5_of_5_exhausted_warning() -> None:
    """T2-F4.2-04: Pruner burn-down meter renders K=5/5 exhausted budget state clearly."""
    text = _render_pruner_ui(
        _make_prune_summary(
            approved=False,
            recommended_exit_code=6,
            holdout_used=5,
            holdout_max=5,
            quarter="2026-Q4",
        )
    )
    assert "5/5" in text or "5 / 5" in text
    assert any(tok in text.lower() for tok in ("exhaust", "limit", "0 remaining", "full", "6"))


def test_t2_f42_05_build_exit6_panel_distinguishes_tamper_vs_budget_vs_gap() -> None:
    """T2-F4.2-05: build_exit6_panel distinguishes SuiteLock tamper, holdout budget, and gap."""
    from keelci.cli.ui import build_exit6_panel
    from keelci.pruner.ablator import GeneralizationGapError
    from keelci.pruner.partition import HoldoutBudgetError, SuiteLockIntegrityError

    tamper_txt = _render_ui_to_text(
        build_exit6_panel(SuiteLockIntegrityError("sha mismatch"), context="prune", prefix="Err:")
    ).lower()
    budget_txt = _render_ui_to_text(
        build_exit6_panel(HoldoutBudgetError("K=6 > 5"), context="prune", prefix="Err:")
    ).lower()
    gap_txt = _render_ui_to_text(
        build_exit6_panel(GeneralizationGapError("gap=0.07 > 0.05"), context="prune", prefix="Err:")
    ).lower()

    assert "suite" in tamper_txt or "tamper" in tamper_txt or "sha" in tamper_txt
    assert "budget" in budget_txt or "5" in budget_txt or "holdout" in budget_txt
    assert "gap" in gap_txt or "0.05" in gap_txt or "overfit" in gap_txt


# ---------------------------------------------------------------------------
# F4.3: PR Comment Card & Payload Boundaries (cli/reporters.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f43_01_blame_and_prune_summaries_reject_nan_inf() -> None:
    """T2-F4.3-01: NaN/Inf in blame or prune summaries are rejected by StrictModel."""
    from pydantic import ValidationError

    from keelci.cli.reporters import build_gate_report_payload

    with pytest.raises((ValidationError, ValueError)):
        build_gate_report_payload(
            **make_sprint3_gate_payload_kwargs(
                blame=_make_blame_summary(total_delta_disc=math.nan),
            )
        )

    with pytest.raises((ValidationError, ValueError)):
        build_gate_report_payload(
            **make_sprint3_gate_payload_kwargs(
                prune=_make_prune_summary(cost_save_pct=math.inf),
            )
        )


def test_t2_f43_02_blame_and_prune_summaries_forbid_extra_unknown_fields() -> None:
    """T2-F4.3-02: StrictModel extra='forbid' rejects unknown fields on blame/prune models."""
    from pydantic import ValidationError

    from keelci.cli.reporters import (
        BlameReportSummary,
        GateReportPayload,
        PruneReportSummary,
    )

    base_dict = _make_blame_summary().model_dump()
    base_dict["rogue_unknown_field"] = 42
    with pytest.raises(ValidationError):
        BlameReportSummary.model_validate(base_dict)

    base_p = _make_prune_summary().model_dump()
    base_p["rogue_unknown_field"] = "bad"
    with pytest.raises(ValidationError):
        PruneReportSummary.model_validate(base_p)

    with pytest.raises(ValidationError):
        GateReportPayload(
            gate_run_id="g1",
            candidate_run_id="c1",
            exit_code=0,
            verdict="OK",
            rogue_unknown_field=True,
        )


def test_t2_f43_03_pr_card_escapes_markdown_injection_in_blame_and_prune() -> None:
    """T2-F4.3-03: render_pr_comment_card escapes Markdown/HTML injection in blame/prune."""
    from keelci.cli.reporters import build_gate_report_payload, render_pr_comment_card

    evil_axis = "MODEL|<script>alert(2)</script>"
    evil_ctrl = "ctrl|<script>alert(1)</script>`*inject*"
    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            exit_code=1,
            blame=_make_blame_summary(phi_disc={evil_axis: -0.1, "H": -0.05}),
            prune=_make_prune_summary(control_id=evil_ctrl),
        )
    )
    md = render_pr_comment_card(payload)

    assert not re.search(r"(?<!`)`ctrl\|", md)
    escaped_ctrl = (
        "<script>alert(1)</script>" not in md
        and "\\<script\\>alert(1)\\</script\\>" in md
        and "ctrl\\|" in md
        and "\\*inject\\*" in md
    )
    fenced_ctrl = bool(
        re.search(
            r"``+[^`\n]*ctrl\\?\|<script>alert\(1\)</script>`\*inject\*[^`\n]*``+",
            md,
        )
    )
    assert escaped_ctrl or fenced_ctrl

    for line in md.splitlines():
        if line.lstrip().startswith("|"):
            if "ctrl" in line:
                assert "ctrl\\|" in line
            if "MODEL" in line and "alert(2)" in line:
                assert "MODEL\\|" in line

    assert "<script>alert(2)</script>" not in md or bool(
        re.search(r"`+[^`\n]*MODEL\\?\|<script>alert\(2\)</script>[^`\n]*`+", md)
    )
    if "alert(2)" in md:
        assert (
            ("\\<script\\>alert(2)\\</script\\>" in md and "MODEL\\|" in md)
            or bool(
                re.search(
                    r"`+[^`\n]*MODEL\\?\|<script>alert\(2\)</script>[^`\n]*`+",
                    md,
                )
            )
        )


def test_t2_f43_04_gate_report_payload_json_roundtrip_preserves_blame_and_prune() -> None:
    """T2-F4.3-04: JSON serialize/deserialize roundtrip preserves blame and prune fields."""
    from keelci.cli.reporters import GateReportPayload, build_gate_report_payload

    payload = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            exit_code=0,
            blame=_make_blame_summary(),
            prune=_make_prune_summary(),
        )
    )
    raw_json = payload.model_dump_json()
    _assert_finite_json(json.loads(raw_json))
    restored = GateReportPayload.model_validate_json(raw_json)
    assert restored == payload
    assert restored.blame == payload.blame
    assert restored.prune == payload.prune


def test_t2_f43_05_sprint2_payload_without_blame_prune_identical_pr_card() -> None:
    """T2-F4.3-05: Sprint 2 payload omitting blame/prune emits identical Sprint 2 PR card."""
    from keelci.cli.reporters import build_gate_report_payload, render_pr_comment_card

    p1 = build_gate_report_payload(
        gate_run_id="gate-s2-ident",
        candidate_run_id="cand-s2",
        baseline_run_id="base-s2",
        exit_code=0,
        evaluated_tasks=5,
        total_tasks=5,
    )
    p2 = build_gate_report_payload(
        **make_sprint3_gate_payload_kwargs(
            gate_run_id="gate-s2-ident",
            candidate_run_id="cand-s2",
            baseline_run_id="base-s2",
            exit_code=0,
            evaluated_tasks=5,
            total_tasks=5,
            final_e_dual=1.0,
            max_e_dual=1.0,
            blame=None,
            prune=None,
        )
    )
    md1 = render_pr_comment_card(p1)
    md2 = render_pr_comment_card(p2)
    assert md1 == md2
    assert "### Shapley" not in md1
    assert "### Safe Rule Pruner" not in md1


# ---------------------------------------------------------------------------
# F4.4: CLI Boundaries (cli/main.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f44_01_cli_blame_exit3_on_scorer_drift_and_exit2_on_invalid_lock(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T2-F4.4-01: keelci blame returns Exit 3 on SCORER_DRIFT and Exit 2 on invalid lock."""
    res_bad = cli_runner(
        "blame",
        "--base-lock",
        str(tmp_path / "missing_base.lock.yaml"),
        "--cand-lock",
        str(tmp_path / "missing_cand.lock.yaml"),
        "--baseline-dir",
        str(tmp_path / "missing_b"),
        "--candidate-dir",
        str(tmp_path / "missing_c"),
    )
    assert res_bad.returncode == 2
    assert "Traceback" not in res_bad.stderr

    base_lock, cand_lock = write_two_harness_locks(tmp_path / "locks", changed_axes=("SCORER",))
    base_dir = tmp_path / "base_sd"
    cand_dir = tmp_path / "cand_sd"
    for idx in range(4):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(
            base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid, reward=1.0
        )
        write_harbor_026_trial_dir(
            cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid, reward=0.0
        )
    regrade_json = tmp_path / "regrade_shifted.json"
    regrade_json.write_text(
        json.dumps({f"task-{idx:02d}": 0.0 for idx in range(4)}),
        encoding="utf-8",
    )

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

    res_drift = cli_runner(*args)
    assert res_drift.returncode == 3, res_drift.stderr


def test_t2_f44_02_cli_prune_exit2_on_tiny_n9_binary_and_exit6_on_tampered_lock_or_k_gt_5(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T2-F4.4-02: keelci prune exits 2 on N_val=9 binary split and 6 on tampered SuiteLock."""
    tasks = [f"task-{i:02d}" for i in range(30)]
    suite_path = tmp_path / "suite30.lock.yaml"
    _create_suite_lock(tasks, suite_path, seed=42)

    base_bin = write_continuous_harbor_job_dir(
        tmp_path / "base_bin",
        {tid: [1.0] for tid in tasks},
        cost_usd=0.10,
        tokens=1000,
    )
    cand_bin = write_continuous_harbor_job_dir(
        tmp_path / "cand_bin",
        {tid: [1.0] for tid in tasks},
        cost_usd=0.08,
        tokens=800,
    )

    help_text = cli_runner("prune", "--help").stdout
    for required_flag in ("--suite-lock", "--control-id", "--mode", "--audit-ledger"):
        if required_flag not in help_text:
            pytest.fail(f"keelci prune --help missing required flag {required_flag}")

    def _prune_args(lock_p: Path, mode_name: str, ledger_p: Path) -> list[str]:
        cmd = [
            "prune",
            "--suite-lock",
            str(lock_p),
            "--control-id",
            "ctrl-b",
            "--mode",
            mode_name,
            "--audit-ledger",
            str(ledger_p),
        ]
        if "--baseline-dir" in help_text and "--candidate-dir" in help_text:
            cmd.extend(["--baseline-dir", str(base_bin), "--candidate-dir", str(cand_bin)])
        elif "--dev-base" in help_text and "--dev-cand" in help_text:
            cmd.extend(["--dev-base", str(base_bin), "--dev-cand", str(cand_bin)])
            if "--val-base" in help_text and "--val-cand" in help_text:
                cmd.extend(["--val-base", str(base_bin), "--val-cand", str(cand_bin)])
        else:
            pytest.fail(
                "keelci prune --help missing baseline/candidate directory flags "
                "(--baseline-dir/--candidate-dir or --dev-base/--dev-cand)"
            )
        return cmd

    res_n9 = cli_runner(
        *_prune_args(suite_path, "mode_a", tmp_path / ".keelci" / "audit_n9.jsonl")
    )
    assert res_n9.returncode == 2, res_n9.stderr

    # Tamper suite.lock.yaml -> Exit 6
    tampered_path = tmp_path / "tampered_suite.lock.yaml"
    tampered_path.write_text(
        suite_path.read_text(encoding="utf-8").replace("task-00", "task-99", 1),
        encoding="utf-8",
    )
    res_tamper = cli_runner(
        *_prune_args(tampered_path, "mode_b", tmp_path / ".keelci" / "audit_tamper.jsonl")
    )
    assert res_tamper.returncode == 6, res_tamper.stderr


def test_t2_f44_03_cli_report_html_exit2_on_missing_db_and_writes_utf8(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T2-F4.4-03: keelci report --html exits 2 on missing DB and writes UTF-8 on valid DB."""
    missing_db = tmp_path / "missing.duckdb"
    missing_html = tmp_path / "missing.html"
    res_miss = cli_runner(
        "report",
        "--gate-run-id",
        "no-such-run",
        "--db-path",
        str(missing_db),
        "--html",
        str(missing_html),
    )
    assert res_miss.returncode == 2
    assert not missing_html.exists()
    assert not missing_db.exists()

    base_dir = tmp_path / "b"
    cand_dir = tmp_path / "c"
    for idx in range(3):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(
            base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid, reward=1.0
        )
        write_harbor_026_trial_dir(
            cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid, reward=1.0
        )

    db_path = tmp_path / "ok.duckdb"
    res_gate = cli_runner(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--db-path",
        str(db_path),
        "--gate-run-id",
        "gate-utf8",
    )
    assert res_gate.returncode == 0, res_gate.stderr

    out_html = tmp_path / "utf8_dash.html"
    res_rep = cli_runner(
        "report",
        "--gate-run-id",
        "gate-utf8",
        "--db-path",
        str(db_path),
        "--html",
        str(out_html),
    )
    assert res_rep.returncode == 0, res_rep.stderr
    html_text = out_html.read_text(encoding="utf-8")
    assert re.search(r"<!doctype html>", html_text, re.IGNORECASE)


def test_t2_f44_04_cli_subprocess_json_stdout_purity_and_empty_stderr(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T2-F4.4-04: cli_subprocess --json emits pure parseable JSON with empty stderr."""
    base_dir = tmp_path / "b_pure"
    cand_dir = tmp_path / "c_pure"
    for idx in range(3):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(
            base_dir, f"b-{idx}", trial_id=f"b-{idx}", task_id=tid, reward=1.0
        )
        write_harbor_026_trial_dir(
            cand_dir, f"c-{idx}", trial_id=f"c-{idx}", task_id=tid, reward=1.0
        )

    db_path = tmp_path / "pure.duckdb"
    res_gate = cli_subprocess(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--db-path",
        str(db_path),
        "--gate-run-id",
        "gate-pure",
        "--json",
    )
    assert res_gate.returncode == 0, res_gate.stderr
    assert res_gate.stderr == ""

    res_rep = cli_subprocess(
        "report",
        "--gate-run-id",
        "gate-pure",
        "--db-path",
        str(db_path),
        "--html",
        str(tmp_path / "pure.html"),
        "--json",
    )
    assert res_rep.returncode == 0, res_rep.stderr
    assert res_rep.stderr == ""
    data = json.loads(res_rep.stdout)
    _assert_finite_json(data)
    assert data["gate_run_id"] == "gate-pure"


def test_t2_f44_05_cli_package_ast_still_has_zero_harbor_imports() -> None:
    """T2-F4.4-05: Every src/keelci/cli/ file has zero harbor or keelci.harbor imports."""
    cli_dir = REPO_ROOT / "src" / "keelci" / "cli"
    py_files = sorted(cli_dir.rglob("*.py"))
    assert py_files, "Expected Python modules in src/keelci/cli/"

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    assert not name.startswith("harbor") and not name.startswith(
                        "keelci.harbor"
                    ), f"Forbidden harbor import in {py_file}: {name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module
                assert not mod.startswith("harbor") and not mod.startswith(
                    "keelci.harbor"
                ), f"Forbidden harbor ImportFrom in {py_file}: {mod}"
