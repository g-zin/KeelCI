"""Unit, property-based, DuckDB integration, and MC calibration tests for ``eprocess``."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from keelci.core.atif import DuckDBTrajectoryStore
from keelci.stats.eprocess import (
    BONFERRONI_THRESHOLD,
    DEFAULT_THRESHOLD,
    ONS_ETA,
    ONS_LAMBDA_MAX,
    VW_WEIGHTS,
    DualAnchorGateResult,
    EProcessTracePoint,
    ONSBettor,
    PairedONSEProcess,
    compute_anytime_p_value,
    compute_vovk_wang_composite,
    map_z_cost,
    map_z_crr,
    map_z_pass,
)
from keelci.stats.fingerprint import TrialFingerprint


def _load_calibration_module() -> ModuleType:
    """Load ``benchmarks/monte_carlo_calibration.py`` directly from disk."""
    cal_path = Path(__file__).resolve().parents[1] / "benchmarks" / "monte_carlo_calibration.py"
    spec = importlib.util.spec_from_file_location("monte_carlo_calibration", cal_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["monte_carlo_calibration"] = module
    spec.loader.exec_module(module)
    return module


def _cleanup_duckdb_files(db_path: Path) -> None:
    """Remove per-test DuckDB file and WAL/tmp sidecar files."""
    for candidate in (
        db_path,
        Path(f"{db_path}.wal"),
        Path(f"{db_path}.tmp"),
    ):
        candidate.unlink(missing_ok=True)


def _fingerprint(
    *,
    trial_id: str,
    run_id: str,
    task_id: str,
    reward: float | None = 1.0,
    cost_usd: float | None = 0.05,
    crr: float = 1.0,
) -> TrialFingerprint:
    return TrialFingerprint(
        trial_id=trial_id,
        run_id=run_id,
        task_id=task_id,
        reward=reward,
        cost_usd=cost_usd,
        crr=crr,
    )


def test_eprocess_and_calibration_zero_forbidden_imports() -> None:
    """Verify neither ``eprocess.py`` nor ``monte_carlo_calibration.py`` imports forbidden libs."""
    repo_root = Path(__file__).resolve().parents[1]
    targets = (
        repo_root / "src" / "keelci" / "stats" / "eprocess.py",
        repo_root / "benchmarks" / "monte_carlo_calibration.py",
    )
    forbidden = ("harbor", "numpy", "scipy")

    for target in targets:
        tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for mod in forbidden:
                        assert alias.name != mod
                        assert not alias.name.startswith(f"{mod}.")
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                for mod in forbidden:
                    assert node.module != mod
                    assert not node.module.startswith(f"{mod}.")

    assert "harbor" not in sys.modules


def test_constants_exact_values() -> None:
    """Check authoritative ONS, Vovk-Wang, and Dual-Anchor constants."""
    assert pytest.approx(2.0 / (2.0 - math.log(3.0)), rel=1e-12) == ONS_ETA
    assert pytest.approx(2.21880, abs=1e-5) == ONS_ETA
    assert ONS_LAMBDA_MAX == 1.5
    assert DEFAULT_THRESHOLD == 20.0
    assert BONFERRONI_THRESHOLD == 40.0
    assert VW_WEIGHTS == (0.60, 0.25, 0.15)


def test_exact_19_of_22_vs_12_of_22_acceptance_vector() -> None:
    """Verify exact numeric acceptance vector from SDD / LLD Sprint 2 specs."""
    # Step 1: 7 pass regressions (Z=0.0) + 15 ties (Z=0.5) yield E_pass = 23.347410.
    bettor = ONSBettor()
    for _ in range(7):
        bettor.update(0.0)
    for _ in range(15):
        bettor.update(0.5)
    assert bettor.wealth == pytest.approx(23.347410, abs=1e-5)
    assert compute_anytime_p_value(bettor.wealth) == pytest.approx(0.042831, abs=1e-5)

    # Step 2: Pass-only composite at task 22 stays below 20.0 (14.408446 < 20.0).
    pass_only_gate = PairedONSEProcess(has_anchor=False, gate_run_id="vec-pass-only")
    for idx in range(22):
        y_cand = 0.0 if idx < 7 else 1.0
        trace = pass_only_gate.step(
            task_id=f"task-{idx:02d}",
            y_cand=y_cand,
            y_base=1.0,
            cost_cand=0.05,
            cost_base=0.05,
            crr_cand=1.0,
            crr_base=1.0,
        )
    assert trace.e_pass_main == pytest.approx(23.347410, abs=1e-5)
    assert trace.e_cost_main == pytest.approx(1.0, abs=1e-12)
    assert trace.e_crr_main == pytest.approx(1.0, abs=1e-12)
    assert trace.e_comp_main == pytest.approx(14.408446, abs=1e-5)
    assert trace.e_comp_main < DEFAULT_THRESHOLD
    assert trace.stopped_early is False

    # Step 3: 8th net pass regression crosses threshold at E_comp = 24.9148 >= 20.0.
    eighth = pass_only_gate.step(
        task_id="task-22",
        y_cand=0.0,
        y_base=1.0,
        cost_cand=0.05,
        cost_base=0.05,
        crr_cand=1.0,
        crr_base=1.0,
    )
    assert eighth.e_pass_main == pytest.approx(40.857967, abs=1e-5)
    assert eighth.e_comp_main == pytest.approx(24.914780, abs=1e-4)
    assert eighth.stopped_early is True

    # Step 4: Concurrent cost + CRR drift pushes task 22/50 E_comp to ~25.63 (56.0% savings).
    total_tasks = 50
    concurrent_gate = PairedONSEProcess(has_anchor=False, gate_run_id="vec-concurrent")
    # 12 tasks at Z_cost = 0.2 and 4 tasks at Z_crr = 0.1 yield 0.25*E_cost + 0.15*E_crr ~= 11.62.
    cost_base = 0.05
    cost_spike_20 = (cost_base + 1e-6) * (4.0**0.6) - 1e-6
    for idx in range(22):
        y_cand = 0.0 if idx < 7 else 1.0
        cost_cand = cost_spike_20 if idx < 12 else cost_base
        crr_cand = 0.2 if idx < 4 else 1.0
        last_trace = concurrent_gate.step(
            task_id=f"task-{idx:02d}",
            y_cand=y_cand,
            y_base=1.0,
            cost_cand=cost_cand,
            cost_base=cost_base,
            crr_cand=crr_cand,
            crr_base=1.0,
        )
    weighted_aux = 0.25 * last_trace.e_cost_main + 0.15 * last_trace.e_crr_main
    assert weighted_aux == pytest.approx(11.62, abs=1e-2)
    assert last_trace.e_comp_main == pytest.approx(25.63, abs=1e-2)
    assert last_trace.e_dual >= DEFAULT_THRESHOLD
    assert last_trace.stopped_early is True

    gate_result = concurrent_gate.result()
    assert gate_result.stop_pair_idx is not None
    savings_pct = 100.0 * (1.0 - (gate_result.total_pairs / total_tasks))
    assert gate_result.total_pairs == 22
    assert savings_pct == pytest.approx(56.0, abs=1e-9)


def test_bounded_mappings_edge_cases_and_validation() -> None:
    """Check tie handling, boundary saturation, -0.0 normalization, and invalid inputs."""
    assert map_z_pass(1.0, 1.0) == 0.5
    assert map_z_pass(0.0, 0.0) == 0.5
    assert map_z_pass(0.0, 1.0) == 0.0
    assert map_z_pass(1.0, 0.0) == 1.0
    assert math.copysign(1.0, map_z_pass(0.0, 1.0)) == 1.0

    assert map_z_cost(0.0, 0.0) == 0.5
    assert map_z_cost(0.05, 0.05) == 0.5
    assert map_z_cost(4.0, 1.0, eps=0.0 + 1e-12) == pytest.approx(0.0, abs=1e-9)
    assert map_z_cost(10.0, 0.05) == 0.0
    assert map_z_cost(0.01, 1.0) == 1.0

    assert map_z_crr(1.0, 1.0) == 0.5
    assert map_z_crr(0.0, 1.0) == 0.0
    assert map_z_crr(1.0, 0.0) == 1.0

    assert compute_anytime_p_value(0.25) == 1.0
    assert compute_anytime_p_value(1.0) == 1.0
    assert compute_anytime_p_value(20.0) == pytest.approx(0.05, abs=1e-12)

    assert compute_vovk_wang_composite(20.0, 20.0, 20.0) == pytest.approx(20.0)

    bad_floats: tuple[Any, ...] = (float("nan"), float("inf"), float("-inf"), True, False, "0.5")
    for bad in bad_floats:
        with pytest.raises(ValueError):
            map_z_pass(bad, 0.5)
        with pytest.raises(ValueError):
            map_z_pass(0.5, bad)
        with pytest.raises(ValueError):
            map_z_cost(bad, 0.05)
        with pytest.raises(ValueError):
            map_z_crr(bad, 1.0)
        with pytest.raises(ValueError):
            compute_anytime_p_value(bad)
        with pytest.raises(ValueError):
            compute_vovk_wang_composite(bad, 1.0, 1.0)

    for out_of_range in (-0.01, 1.01):
        with pytest.raises(ValueError):
            map_z_pass(out_of_range, 0.5)
        with pytest.raises(ValueError):
            map_z_crr(0.5, out_of_range)

    with pytest.raises(ValueError):
        map_z_cost(-0.01, 0.05)
    with pytest.raises(ValueError):
        map_z_cost(0.05, 0.05, eps=0.0)
    with pytest.raises(ValueError):
        compute_anytime_p_value(-0.1)
    with pytest.raises(ValueError):
        compute_vovk_wang_composite(-1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        compute_vovk_wang_composite(1.0, 1.0, 1.0, weights=(0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        compute_vovk_wang_composite(1.0, 1.0, 1.0, weights=(1.2, -0.1, -0.1))


def test_ons_bettor_validation_and_atomic_state() -> None:
    """Reject invalid observations without mutating ``ONSBettor`` internal state."""
    bettor = ONSBettor()
    bettor.update(0.0)
    snapshot = (bettor.a, bettor.lam, bettor.log_wealth, bettor.steps, bettor.wealth)

    for bad in (float("nan"), float("inf"), float("-inf"), True, False, -0.01, 1.01):
        with pytest.raises(ValueError):
            bettor.update(bad)  # type: ignore[arg-type]
        assert (bettor.a, bettor.lam, bettor.log_wealth, bettor.steps, bettor.wealth) == snapshot

    bettor.reset()
    assert bettor.a == 1.0
    assert bettor.lam == 0.0
    assert bettor.log_wealth == 0.0
    assert bettor.steps == 0
    assert bettor.wealth == 1.0


def test_long_stream_overflow_and_underflow_safety() -> None:
    """Ensure ``E_t`` stays strictly positive and finite even across 1500+ extreme steps."""
    high_bettor = ONSBettor()
    for _ in range(1500):
        w = high_bettor.update(0.0)
        assert math.isfinite(w)
        assert w > 0.0
    assert high_bettor.log_wealth > 700.0
    assert math.isfinite(high_bettor.wealth)

    low_bettor = ONSBettor()
    low_bettor.update(0.0)  # move lambda > 0
    for _ in range(1500):
        w = low_bettor.update(1.0)
        assert math.isfinite(w)
        assert w > 0.0
    assert low_bettor.wealth > 0.0


@given(
    y_cand=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    y_base=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    cost_cand=st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
    cost_base=st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
    crr_cand=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    crr_base=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@settings(deadline=None)
def test_hypothesis_bounded_mappings_and_antisymmetry(
    y_cand: float,
    y_base: float,
    cost_cand: float,
    cost_base: float,
    crr_cand: float,
    crr_base: float,
) -> None:
    """Verify bounded mappings lie in ``[0, 1]`` and are antisymmetric around ``0.5``."""
    zp = map_z_pass(y_cand, y_base)
    zp_rev = map_z_pass(y_base, y_cand)
    assert 0.0 <= zp <= 1.0
    assert zp + zp_rev == pytest.approx(1.0, abs=1e-12)

    zc = map_z_cost(cost_cand, cost_base)
    zc_rev = map_z_cost(cost_base, cost_cand)
    assert 0.0 <= zc <= 1.0
    assert zc + zc_rev == pytest.approx(1.0, abs=1e-9)

    zr = map_z_crr(crr_cand, crr_base)
    zr_rev = map_z_crr(crr_base, crr_cand)
    assert 0.0 <= zr <= 1.0
    assert zr + zr_rev == pytest.approx(1.0, abs=1e-12)


@given(
    zs=st.lists(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=120,
    )
)
@settings(deadline=None)
def test_hypothesis_supermartingale_multipliers_and_positivity(zs: list[float]) -> None:
    """Verify multipliers stay in ``[0.25, 1.75]``, ``lam in [0, 1.5]``, and ``E_t > 0``."""
    bettor = ONSBettor()
    for z in zs:
        wealth = bettor.update(z)
        assert 0.25 <= bettor.last_multiplier <= 1.75
        assert 0.0 <= bettor.lam <= ONS_LAMBDA_MAX
        assert bettor.a >= 1.0
        assert math.isfinite(wealth) and wealth > 0.0


@given(
    non_ties=st.lists(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False).filter(
            lambda x: x != 0.5
        ),
        min_size=1,
        max_size=30,
    ),
    tie_count=st.integers(min_value=1, max_value=40),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(deadline=None)
def test_hypothesis_exact_tie_order_permutation_invariance(
    non_ties: list[float],
    tie_count: int,
    seed: int,
) -> None:
    """Inserting or shuffling ``Z_i == 0.5`` ties leaves wealth, ``A_t``, and ``lam`` exact."""
    ties_before = [0.5] * tie_count + non_ties
    ties_after = non_ties + [0.5] * tie_count
    rng = random.Random(seed)
    interleaved = list(ties_before)
    # Keep relative order of non-ties identical while arbitrarily moving all 0.5 ties.
    slots = [0.5] * tie_count
    positions = sorted(rng.randint(0, len(non_ties)) for _ in range(tie_count))
    interleaved = []
    pos_idx = 0
    for idx, val in enumerate(non_ties):
        while pos_idx < len(positions) and positions[pos_idx] == idx:
            interleaved.append(slots[pos_idx])
            pos_idx += 1
        interleaved.append(val)
    while pos_idx < len(positions):
        interleaved.append(slots[pos_idx])
        pos_idx += 1

    states = []
    for seq in (non_ties, ties_before, ties_after, interleaved):
        bettor = ONSBettor()
        for z in seq:
            bettor.update(z)
        states.append((bettor.wealth, bettor.a, bettor.lam, bettor.log_wealth))

    ref_w, ref_a, ref_lam, ref_lw = states[0]
    for w, a, lam, lw in states[1:]:
        assert w == pytest.approx(ref_w, rel=1e-12, abs=1e-12)
        assert a == pytest.approx(ref_a, rel=1e-12, abs=1e-12)
        assert lam == pytest.approx(ref_lam, rel=1e-12, abs=1e-12)
        assert lw == pytest.approx(ref_lw, rel=1e-12, abs=1e-12)


@given(
    pairs=st.lists(
        st.tuples(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.01, max_value=5.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=50,
    )
)
@settings(deadline=None)
def test_hypothesis_one_sided_improvements_never_false_alarm(
    pairs: list[tuple[float, float, float, float]],
) -> None:
    """Strictly non-regressing candidates (better pass, lower cost, better CRR) keep E_t <= 1."""
    gate = PairedONSEProcess(has_anchor=False, gate_run_id="upgrade-test")
    for idx, (y_base, pass_delta, cost_cand, crr_base) in enumerate(pairs):
        y_cand = min(1.0, y_base + pass_delta * (1.0 - y_base))
        cost_base = cost_cand * 1.10
        crr_cand = min(1.0, crr_base + 0.1 * (1.0 - crr_base))
        trace = gate.step(
            task_id=f"task-{idx}",
            y_cand=y_cand,
            y_base=y_base,
            cost_cand=cost_cand,
            cost_base=cost_base,
            crr_cand=crr_cand,
            crr_base=crr_base,
        )
        assert trace.e_pass_main <= 1.0 + 1e-12
        assert trace.e_cost_main <= 1.0 + 1e-12
        assert trace.e_crr_main <= 1.0 + 1e-12
        assert trace.e_dual <= 1.0 + 1e-12
        assert trace.stopped_early is False


def test_dual_anchor_modes_sticky_stop_and_validation() -> None:
    """Exercise ``vovk-wang``, ``bonferroni``, single-anchor fallback, and sticky stopping."""
    # 1. Vovk-Wang Dual-Anchor prevents single-baseline false stop when anchor is neutral.
    vw_gate = PairedONSEProcess(dual_anchor_mode="vovk-wang", has_anchor=True, gate_run_id="vw")
    assert vw_gate.threshold == DEFAULT_THRESHOLD
    for idx in range(8):
        trace = vw_gate.step(
            task_id=f"task-{idx}",
            y_cand=0.0,
            y_base=1.0,
            cost_cand=0.05,
            cost_base=0.05,
            crr_cand=1.0,
            crr_base=1.0,
            y_anchor=0.0,  # candidate ties anchor!
            cost_anchor=0.05,
            crr_anchor=1.0,
        )
    assert trace.e_comp_main == pytest.approx(24.914780, abs=1e-4)
    assert trace.e_comp_anchor == pytest.approx(1.0, abs=1e-12)
    assert trace.e_dual == pytest.approx(0.5 * (trace.e_comp_main + 1.0), abs=1e-9)
    assert trace.e_dual < DEFAULT_THRESHOLD
    assert trace.stopped_early is False

    # 2. Bonferroni Dual-Anchor uses max(main, anchor) against threshold = 40.0.
    bonf_gate = PairedONSEProcess(
        dual_anchor_mode="bonferroni", has_anchor=True, gate_run_id="bonf"
    )
    assert bonf_gate.threshold == BONFERRONI_THRESHOLD
    for idx in range(8):
        t_bonf = bonf_gate.step(
            task_id=f"task-{idx}",
            y_cand=0.0,
            y_base=1.0,
            cost_cand=0.05,
            cost_base=0.05,
            crr_cand=1.0,
            crr_base=1.0,
            y_anchor=0.0,
            cost_anchor=0.05,
            crr_anchor=1.0,
        )
    assert t_bonf.e_comp_main == pytest.approx(24.914780, abs=1e-4)
    assert t_bonf.e_dual == pytest.approx(t_bonf.e_comp_main, abs=1e-9)
    assert t_bonf.stopped_early is False
    t_bonf_9 = bonf_gate.step(
        task_id="task-08",
        y_cand=0.0,
        y_base=1.0,
        cost_cand=0.05,
        cost_base=0.05,
        crr_cand=1.0,
        crr_base=1.0,
        y_anchor=0.0,
        cost_anchor=0.05,
        crr_anchor=1.0,
    )
    assert t_bonf_9.e_comp_main > 40.0
    assert t_bonf_9.stopped_early is True

    # Sticky early-stop remains True even if subsequent pairs are candidate upgrades.
    t_bonf_10 = bonf_gate.step(
        task_id="task-09",
        y_cand=1.0,
        y_base=0.0,
        cost_cand=0.01,
        cost_base=0.10,
        crr_cand=1.0,
        crr_base=0.5,
        y_anchor=1.0,
        cost_anchor=0.10,
        crr_anchor=0.5,
    )
    assert t_bonf_10.stopped_early is True
    res = bonf_gate.result()
    assert res.stop_pair_idx == 8
    assert res.stop_task_id == "task-08"
    assert res.should_stop is True
    assert res.p_value_bound <= res.final_p_value

    # 3. Single-anchor inference on step 0 falls back to DEFAULT_THRESHOLD = 20.0.
    inferred_single = PairedONSEProcess(dual_anchor_mode="bonferroni", has_anchor=None)
    t_single = inferred_single.step("task-0", 1.0, 1.0)
    assert inferred_single.has_anchor is False
    assert inferred_single.threshold == DEFAULT_THRESHOLD
    assert t_single.e_dual == t_single.e_comp_main == 1.0

    # 4. Consistency & constructor validations.
    with pytest.raises(ValueError):
        PairedONSEProcess(dual_anchor_mode="naive-max")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PairedONSEProcess(threshold=1.0)
    with pytest.raises(ValueError):
        PairedONSEProcess(has_anchor="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PairedONSEProcess(gate_run_id="  ")

    # Partial anchor arguments rejected atomically without advancing total_pairs.
    strict_gate = PairedONSEProcess(has_anchor=None, gate_run_id="strict")
    with pytest.raises(ValueError):
        strict_gate.step("t0", 1.0, 1.0, y_anchor=1.0)
    assert strict_gate.total_pairs == 0

    strict_gate.step("t0", 1.0, 1.0)
    with pytest.raises(ValueError):
        strict_gate.step("t1", 1.0, 1.0, y_anchor=1.0, cost_anchor=0.0, crr_anchor=1.0)
    assert strict_gate.total_pairs == 1

    # step_z consistency + empty result check.
    empty_gate = PairedONSEProcess(gate_run_id="empty")
    empty_res = empty_gate.result()
    assert empty_res.total_pairs == 0
    assert empty_res.final_e_dual == 1.0
    assert empty_res.p_value_bound == 1.0
    assert empty_res.stopped_early is False

    z_gate = PairedONSEProcess(has_anchor=True, gate_run_id="z-mode")
    z_trace = z_gate.step_z(
        task_id="task-z",
        z_pass_main=0.0,
        z_cost_main=0.5,
        z_crr_main=0.5,
        z_pass_anchor=0.0,
        z_cost_anchor=0.5,
        z_crr_anchor=0.5,
    )
    assert z_trace.e_dual == 1.0

    # Schema strictness on EProcessTracePoint and DualAnchorGateResult.
    with pytest.raises(ValidationError):
        EProcessTracePoint(
            gate_run_id="g",
            pair_idx=True,  # type: ignore[arg-type]
            task_id="t",
            e_pass_main=1.0,
            e_cost_main=1.0,
            e_crr_main=1.0,
            e_comp_main=1.0,
            e_pass_anchor=1.0,
            e_cost_anchor=1.0,
            e_crr_anchor=1.0,
            e_comp_anchor=1.0,
            e_dual=1.0,
        )
    with pytest.raises(ValidationError):
        DualAnchorGateResult(
            gate_run_id=" ",
            dual_anchor_mode="vovk-wang",
            has_anchor=False,
            threshold=20.0,
            total_pairs=0,
            stopped_early=False,
            final_e_comp_main=1.0,
            final_e_comp_anchor=1.0,
            final_e_dual=1.0,
            max_e_dual=1.0,
            p_value_bound=1.0,
            final_p_value=1.0,
        )


def test_step_fingerprints_and_duckdb_persistence_round_trip(tmp_path: Path) -> None:
    """Verify ``step_fingerprints`` and ``persist_traces`` round-trip through DuckDB."""
    db_path = tmp_path / "eprocess_roundtrip.duckdb"
    try:
        gate = PairedONSEProcess(dual_anchor_mode="vovk-wang", gate_run_id="gate-duckdb-1")
        for idx in range(10):
            cand_fp = _fingerprint(
                trial_id=f"c-{idx}",
                run_id="cand-run",
                task_id=f"task-{idx:02d}",
                reward=0.0 if idx < 8 else 1.0,
                cost_usd=None if idx == 9 else 0.12,
                crr=0.8 if idx < 4 else 1.0,
            )
            base_fp = _fingerprint(
                trial_id=f"b-{idx}",
                run_id="base-run",
                task_id=f"task-{idx:02d}",
                reward=1.0,
                cost_usd=None if idx == 9 else 0.04,
                crr=1.0,
            )
            anc_fp = _fingerprint(
                trial_id=f"a-{idx}",
                run_id="anc-run",
                task_id=f"task-{idx:02d}",
                reward=1.0,
                cost_usd=None if idx == 9 else 0.04,
                crr=1.0,
            )
            gate.step_fingerprints(cand=cand_fp, base=base_fp, anchor=anc_fp)

        # Mismatched task_id raises ValueError cleanly.
        with pytest.raises(ValueError):
            gate.step_fingerprints(
                cand=_fingerprint(trial_id="cx", run_id="c", task_id="task-x"),
                base=_fingerprint(trial_id="bx", run_id="b", task_id="task-y"),
            )
        with pytest.raises(ValueError):
            gate.step_fingerprints(
                cand=_fingerprint(trial_id="cx", run_id="c", task_id="task-x"),
                base=_fingerprint(trial_id="bx", run_id="b", task_id="task-x"),
                anchor=_fingerprint(trial_id="ax", run_id="a", task_id="task-z"),
            )

        res = gate.result()
        assert res.stopped_early is True
        assert res.total_pairs == 10

        with DuckDBTrajectoryStore(db_path) as store:
            gate.persist_traces(store)
            # Re-persisting with explicit gate_run_id verifies idempotent upsert + override.
            gate.persist_traces(store, gate_run_id="gate-duckdb-1")
            rows = store.list_eprocess_traces("gate-duckdb-1")

        assert len(rows) == 10
        for expected, actual in zip(res.traces, rows, strict=True):
            assert actual == expected.to_db_record()
        assert [row["pair_idx"] for row in rows] == list(range(10))
    finally:
        _cleanup_duckdb_files(db_path)


def test_fast_cost_helper_matches_map_z_cost() -> None:
    """Confirm benchmark fast cost helper matches ``map_z_cost`` identically."""
    cal_mod = _load_calibration_module()
    samples = [
        (0.0, 0.0),
        (0.05, 0.05),
        (0.20, 0.05),
        (0.05, 0.20),
        (10.0, 0.01),
        (0.01, 10.0),
        (0.0731, 0.0412),
    ]
    for c_cand, c_base in samples:
        assert cal_mod._fast_clamped_z_cost(c_cand, c_base) == pytest.approx(
            map_z_cost(c_cand, c_base), abs=1e-12
        )


def test_monte_carlo_calibration_10000_trials_and_cli(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify full 10,000-trial MC calibration report, invariants, and CLI JSON output."""
    cal_mod = _load_calibration_module()
    run_calibration = cal_mod.run_calibration
    calibration_main = cal_mod.main

    report = run_calibration(trials=10000, tasks=50, seed=42)
    assert report.passed is True
    assert report.trials == 10000
    assert report.tasks == 50
    assert report.threshold_vw == 20.0
    assert report.threshold_bonferroni == 40.0

    # 1. Rademacher null: Dual-Anchor VW <= 0.05, naive max > 0.05, Bonferroni <= 0.05.
    assert report.rademacher_null.vw_fwer is not None
    assert report.rademacher_null.naive_max_fwer is not None
    assert report.rademacher_null.bonferroni_fwer is not None
    assert report.rademacher_null.vw_fwer <= 0.05
    assert report.rademacher_null.naive_max_fwer > 0.05
    assert report.rademacher_null.bonferroni_fwer <= 0.05
    assert report.rademacher_null.details["naive_inflation_enforced"] is True

    # 2. Heavy-tailed Student-t2 cost null & clustered correlated null: VW FWER <= 0.05.
    assert report.heavy_tailed_cost_null.vw_fwer is not None
    assert report.heavy_tailed_cost_null.vw_fwer <= 0.05
    assert report.correlated_clustered_null.vw_fwer is not None
    assert report.correlated_clustered_null.vw_fwer <= 0.05

    # 3. Regressed alternative: >= 80% power & 40-70% compute savings.
    assert report.regressed_alternative.power is not None
    assert report.regressed_alternative.early_stop_savings_pct is not None
    assert report.regressed_alternative.power >= 0.80
    assert 40.0 <= report.regressed_alternative.early_stop_savings_pct <= 70.0

    # 4. Deterministic reproducibility with identical seed.
    rep_a = run_calibration(trials=200, tasks=50, seed=7).to_dict()
    rep_b = run_calibration(trials=200, tasks=50, seed=7).to_dict()
    rep_a.pop("elapsed_seconds")
    rep_b.pop("elapsed_seconds")
    assert rep_a == rep_b

    # 5. CLI entrypoint with 10,000 trials and --json produces identical metrics and exits 0.
    exit_code = calibration_main(["--trials", "10000", "--tasks", "50", "--seed", "42", "--json"])
    assert exit_code == 0
    captured = capsys.readouterr()
    cli_payload = json.loads(captured.out)
    assert cli_payload["passed"] is True
    assert cli_payload["rademacher_null"]["vw_fwer"] == report.rademacher_null.vw_fwer
    assert (
        cli_payload["rademacher_null"]["naive_max_fwer"]
        == report.rademacher_null.naive_max_fwer
    )
    assert (
        cli_payload["regressed_alternative"]["early_stop_savings_pct"]
        == report.regressed_alternative.early_stop_savings_pct
    )

    # 6. Invalid CLI arguments exit 2.
    assert calibration_main(["--trials", "0", "--tasks", "50"]) == 2


def test_step0_anchor_validation_atomicity_step_and_step_z() -> None:
    """Failed step-0 anchor validation must leave ``has_anchor``, threshold, and pairs untouched."""
    # 1. PairedONSEProcess.step() with has_anchor=None (both bonferroni and vovk-wang).
    for mode, expected_init_threshold in (
        ("bonferroni", BONFERRONI_THRESHOLD),
        ("vovk-wang", DEFAULT_THRESHOLD),
    ):
        gate = PairedONSEProcess(
            dual_anchor_mode=mode,  # type: ignore[arg-type]
            has_anchor=None,
            gate_run_id=f"atomic-step-{mode}",
        )
        assert gate.has_anchor is None
        assert gate.threshold == expected_init_threshold

        # Invalid y_anchor (NaN), cost_anchor (< 0), and crr_anchor (> 1) on step 0.
        for bad_kwargs in (
            {"y_anchor": float("nan"), "cost_anchor": 0.05, "crr_anchor": 1.0},
            {"y_anchor": 0.5, "cost_anchor": -0.01, "crr_anchor": 1.0},
            {"y_anchor": 0.5, "cost_anchor": 0.05, "crr_anchor": 1.5},
        ):
            with pytest.raises(ValueError):
                gate.step("t0", 0.5, 0.5, 0.05, 0.05, 1.0, 1.0, **bad_kwargs)
            assert gate.has_anchor is None
            assert gate.threshold == expected_init_threshold
            assert gate.result().total_pairs == 0

        # Subsequent valid single-anchor call must succeed cleanly.
        trace = gate.step("t0-retry", 0.5, 0.5)
        assert gate.has_anchor is False
        assert gate.threshold == DEFAULT_THRESHOLD
        assert gate.result().total_pairs == 1
        assert trace.e_dual == 1.0

    # 2. PairedONSEProcess.step_z() with has_anchor=None.
    for mode, expected_init_threshold in (
        ("bonferroni", BONFERRONI_THRESHOLD),
        ("vovk-wang", DEFAULT_THRESHOLD),
    ):
        z_gate = PairedONSEProcess(
            dual_anchor_mode=mode,  # type: ignore[arg-type]
            has_anchor=None,
            gate_run_id=f"atomic-stepz-{mode}",
        )
        assert z_gate.has_anchor is None
        assert z_gate.threshold == expected_init_threshold

        for bad_z_kwargs in (
            {"z_pass_anchor": 2.0, "z_cost_anchor": 0.5, "z_crr_anchor": 0.5},
            {"z_pass_anchor": 0.5, "z_cost_anchor": float("nan"), "z_crr_anchor": 0.5},
            {"z_pass_anchor": 0.5, "z_cost_anchor": 0.5, "z_crr_anchor": -0.1},
        ):
            with pytest.raises(ValueError):
                z_gate.step_z(task_id="t0", z_pass_main=0.5, **bad_z_kwargs)
            assert z_gate.has_anchor is None
            assert z_gate.threshold == expected_init_threshold
            assert z_gate.result().total_pairs == 0

        # Subsequent valid single-anchor call must succeed cleanly.
        z_trace = z_gate.step_z(task_id="t0-retry", z_pass_main=0.5)
        assert z_gate.has_anchor is False
        assert z_gate.threshold == DEFAULT_THRESHOLD
        assert z_gate.result().total_pairs == 1
        assert z_trace.e_dual == 1.0


def test_monte_carlo_calibration_small_trials_smoke_gate(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Small-sample smoke runs (<5000 trials) do not fail solely on naive FWER variance."""
    cal_mod = _load_calibration_module()
    calibration_main = cal_mod.main

    exit_code = calibration_main(["--trials", "1000", "--tasks", "50", "--seed", "7", "--json"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["rademacher_null"]["passed"] is True
    assert payload["rademacher_null"]["details"]["naive_inflation_enforced"] is False
    assert payload["rademacher_null"]["vw_fwer"] <= 0.05
    assert payload["rademacher_null"]["bonferroni_fwer"] <= 0.05
    assert payload["rademacher_null"]["naive_max_fwer"] <= 0.05


def test_step_fingerprints_missing_reward_or_cost_maps_to_neutral_tie() -> None:
    """Missing reward or cost_usd on either side of a pair maps to uninformative tie (0.5)."""
    from keelci.stats.fingerprint import TrialFingerprint

    # 1. Missing cand.reward (e.g. RewardFileNotFoundError) or missing base.reward must NOT
    # fabricate a 0.0 failure loss; missing cost_usd must NOT saturate +/-ln(4).
    gate = PairedONSEProcess(gate_run_id="gate-missing-metrics")
    for idx, (c_rew, b_rew, c_cost, b_cost) in enumerate(
        [
            (None, 1.0, 0.10, 0.10),
            (1.0, None, 0.10, 0.10),
            (1.0, 1.0, None, 0.10),
            (1.0, 1.0, 0.10, None),
            (None, 1.0, None, 0.10),
        ]
    ):
        cand_fp = TrialFingerprint(
            trial_id=f"c-{idx}",
            run_id="cand",
            task_id=f"t-{idx}",
            reward=c_rew,
            cost_usd=c_cost,
            crr=1.0,
        )
        base_fp = TrialFingerprint(
            trial_id=f"b-{idx}",
            run_id="base",
            task_id=f"t-{idx}",
            reward=b_rew,
            cost_usd=b_cost,
            crr=1.0,
        )
        tr = gate.step_fingerprints(cand=cand_fp, base=base_fp)
        assert tr.e_pass_main == pytest.approx(1.0)
        assert tr.e_cost_main == pytest.approx(1.0)
        assert tr.e_dual == pytest.approx(1.0)

    # 2. Dual-anchor path: missing anchor reward/cost also maps to neutral tie (1.0).
    dual_gate = PairedONSEProcess(gate_run_id="gate-missing-anchor")
    tr_dual = dual_gate.step_fingerprints(
        cand=TrialFingerprint(
            trial_id="c-a", run_id="cand", task_id="t-a", reward=1.0, cost_usd=0.10, crr=1.0
        ),
        base=TrialFingerprint(
            trial_id="b-a", run_id="base", task_id="t-a", reward=1.0, cost_usd=0.10, crr=1.0
        ),
        anchor=TrialFingerprint(
            trial_id="a-a", run_id="anc", task_id="t-a", reward=None, cost_usd=None, crr=1.0
        ),
    )
    assert tr_dual.e_pass_anchor == pytest.approx(1.0)
    assert tr_dual.e_cost_anchor == pytest.approx(1.0)
    assert tr_dual.e_dual == pytest.approx(1.0)

    # 3. Genuine 0.0 vs 1.0 regression still accumulates ONS wealth (> 1.0).
    reg_gate = PairedONSEProcess(gate_run_id="gate-real-reg")
    for idx in range(3):
        tr_reg = reg_gate.step_fingerprints(
            cand=TrialFingerprint(
                trial_id=f"cr-{idx}",
                run_id="cand",
                task_id=f"tr-{idx}",
                reward=0.0,
                cost_usd=0.10,
                crr=1.0,
            ),
            base=TrialFingerprint(
                trial_id=f"br-{idx}",
                run_id="base",
                task_id=f"tr-{idx}",
                reward=1.0,
                cost_usd=0.10,
                crr=1.0,
            ),
        )
    assert tr_reg.e_pass_main > 1.0

