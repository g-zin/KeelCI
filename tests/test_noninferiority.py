"""Unit, numerical, AST-guard, and Hypothesis property tests for ``noninferiority.py``."""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from keelci.protocols import KeelCIError
from keelci.stats import (
    MODE_B_EB_MIN_TASKS,
    MODE_B_MIN_TASKS,
    MODE_B_REWARD_RANGE,
    NonInferiorityError,
    NonInferiorityInputError,
    PreflightFloorError,
    aggregate_replicate_means,
    evaluate_mode_a_noninferiority,
    evaluate_mode_b_noninferiority,
    evaluate_noninferiority,
    mode_a_preflight_min_n,
    normalize_ni_mode,
    normalize_ni_mode_or_auto,
)
from keelci.stats.noninferiority import (
    _student_t_ppf,
    _tango_z_stat,
)


def test_m3_modules_zero_forbidden_imports() -> None:
    """AST guard: M3 stats & pruner modules never import numpy, scipy, or harbor."""
    repo_root = Path(__file__).resolve().parents[1]
    targets = (
        repo_root / "src" / "keelci" / "stats" / "noninferiority.py",
        repo_root / "src" / "keelci" / "stats" / "__init__.py",
        repo_root / "src" / "keelci" / "pruner" / "__init__.py",
        repo_root / "src" / "keelci" / "pruner" / "partition.py",
        repo_root / "src" / "keelci" / "pruner" / "ablator.py",
    )
    forbidden = ("harbor", "keelci.harbor", "numpy", "scipy")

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


def test_mode_normalization_aliases_and_errors() -> None:
    """Both hyphenated and underscored mode names normalize cleanly."""
    assert normalize_ni_mode("mode-a") == "mode-a"
    assert normalize_ni_mode("mode_a") == "mode-a"
    assert normalize_ni_mode(" MODE_A ") == "mode-a"
    assert normalize_ni_mode("mode-b") == "mode-b"
    assert normalize_ni_mode("mode_b") == "mode-b"
    assert normalize_ni_mode("Mode-B") == "mode-b"
    assert normalize_ni_mode_or_auto("auto") == "auto"
    assert normalize_ni_mode_or_auto("mode_a") == "mode-a"

    with pytest.raises(NonInferiorityError):
        normalize_ni_mode("mode-c")
    with pytest.raises(NonInferiorityError):
        normalize_ni_mode("auto")


def test_mode_a_preflight_floors_and_exact_power_guard() -> None:
    """Verify 29/59/149 (M=1), 44/90/228 (M=5), and exact integer power rounding."""
    assert [mode_a_preflight_min_n(0.05, 1, d) for d in (0.10, 0.05, 0.02)] == [29, 59, 149]
    assert [mode_a_preflight_min_n(0.05, 5, d) for d in (0.10, 0.05, 0.02)] == [44, 90, 228]

    # Exact power (1 - 0.1)**4 = 0.6561 produces 4.000000000000000888 naively.
    assert mode_a_preflight_min_n(alpha=(1.0 - 0.1) ** 4, num_controls=1, ni_margin=0.1) == 4

    with pytest.raises(NonInferiorityError):
        mode_a_preflight_min_n(alpha=0.0, num_controls=1, ni_margin=0.05)
    with pytest.raises(NonInferiorityError):
        mode_a_preflight_min_n(alpha=0.05, num_controls=True, ni_margin=0.05)  # type: ignore[arg-type]


def test_mode_a_raises_preflight_floor_on_tiny_splits() -> None:
    """Mode-A refuses N=9 or N=58 (at delta=0.05) upfront with PreflightFloorError."""
    assert issubclass(PreflightFloorError, NonInferiorityInputError)
    assert issubclass(PreflightFloorError, KeelCIError)
    assert issubclass(PreflightFloorError, ValueError)

    with pytest.raises(PreflightFloorError, match="N_val=9 < min_required=59"):
        evaluate_mode_a_noninferiority([1] * 9, [1] * 9, ni_margin=0.05, alpha=0.05)

    with pytest.raises(PreflightFloorError, match="N_val=58 < min_required=59"):
        evaluate_mode_a_noninferiority([1] * 58, [1] * 58, ni_margin=0.05, alpha=0.05)

    # Auto mode on K=1 binary N=9 also dispatches to Mode-A and raises PreflightFloorError.
    with pytest.raises(PreflightFloorError):
        evaluate_noninferiority([1, 0] * 4 + [1], [1, 0] * 4 + [1], mode="auto")


def _brute_force_ttc_p(n10: int, n01: int, n: int, delta: float) -> float:
    """Reference 2D trinomial supremum over grid for exact Tang-Tang-Chan verification."""
    z_obs, _ = _tango_z_stat(n10, n01, n, delta)
    omega: list[tuple[int, int]] = []
    for x in range(n + 1):
        for y in range(n - x + 1):
            z_xy, _ = _tango_z_stat(x, y, n, delta)
            if z_xy >= z_obs - 1e-12:
                omega.append((x, y))

    lg_n = math.lgamma(n + 1)
    best = 0.0
    for step in range(201):
        q_ex = (1.0 - delta) * (step / 200.0)
        p10 = 0.5 * q_ex
        p01 = p10 + delta
        p_tie = max(0.0, 1.0 - p10 - p01)
        prob = 0.0
        for x, y in omega:
            z = n - x - y
            if (x > 0 and p10 == 0.0) or (y > 0 and p01 == 0.0) or (z > 0 and p_tie == 0.0):
                continue
            lp = lg_n - math.lgamma(x + 1) - math.lgamma(y + 1) - math.lgamma(z + 1)
            if x > 0:
                lp += x * math.log(p10)
            if y > 0:
                lp += y * math.log(p01)
            if z > 0:
                lp += z * math.log(p_tie)
            prob += math.exp(lp)
        best = max(best, prob)
    return best


def test_mode_a_tango_and_tang_tang_chan_exact_on_60_task_pools() -> None:
    """Verify Tango (1998), Tang-Tang-Chan (2003), and paired 2x2 counts on N>=59 pools."""
    # Exact boundary N=59 all ties passes (p_exact = (1-0.05)^59 = 0.048495 <= 0.05).
    res_59 = evaluate_mode_a_noninferiority([1] * 59, [1] * 59, ni_margin=0.05, alpha=0.05)
    assert res_59.mode == "mode-a"
    assert res_59.passed is True
    assert res_59.discordant_counts == (59, 0, 0, 0)
    assert res_59.delta_mean == 0.0
    assert res_59.exact_unconditional_p == pytest.approx(0.95**59, abs=1e-6)

    # 60-task pool with n10=5 (cand pass & base fail), n01=2 (cand fail & base pass).
    base_60 = {f"t{i:02d}": (0 if i < 5 else 1) for i in range(60)}
    cand_60 = {f"t{i:02d}": (0 if 5 <= i < 7 else 1) for i in range(60)}
    res_pos = evaluate_mode_a_noninferiority(
        base_60, cand_60, ni_margin=0.05, alpha=0.05
    )
    assert res_pos.discordant_counts == (53, 5, 2, 0)
    assert res_pos.delta_mean == pytest.approx((5 - 2) / 60.0, abs=1e-12)
    assert res_pos.passed is True
    assert res_pos.exact_unconditional_p is not None
    assert res_pos.exact_unconditional_p == pytest.approx(0.021798, abs=1e-4)
    ref_p = _brute_force_ttc_p(5, 2, 60, 0.05)
    assert res_pos.exact_unconditional_p >= ref_p - 1e-6
    assert res_pos.exact_unconditional_p == pytest.approx(ref_p, abs=2e-4)

    # Reverse discordant counts (n10=2, n01=5 -> -5 pp net drop) fails NI.
    res_neg = evaluate_mode_a_noninferiority(
        cand_60, base_60, ni_margin=0.05, alpha=0.05
    )
    assert res_neg.discordant_counts == (53, 2, 5, 0)
    assert res_neg.delta_mean == pytest.approx(-0.05, abs=1e-12)
    assert res_neg.passed is False
    assert res_neg.p_value > 0.50

    # Multiplicity M=5 requires N >= 90 at 5 pp.
    with pytest.raises(PreflightFloorError, match="min_required=90"):
        evaluate_mode_a_noninferiority(base_60, cand_60, num_controls=5)


def test_mode_b_replicate_aggregation_and_validation() -> None:
    """Verify K-replicate task-mean averaging first and strict validation guards."""
    reps = {
        "t1": [0.9, 0.8, 0.7],
        "t2": [0.6, 0.6, 0.6],
    }
    means = aggregate_replicate_means(reps)
    assert means == {"t1": pytest.approx(0.8), "t2": pytest.approx(0.6)}

    with pytest.raises(NonInferiorityError, match="Inconsistent replicate count K"):
        aggregate_replicate_means({"t1": [0.8, 0.9, 0.7], "t2": [0.5, 0.6]})

    with pytest.raises(NonInferiorityError, match="Boolean"):
        aggregate_replicate_means({"t1": [True, 0.5, 0.5]})  # type: ignore[list-item]

    with pytest.raises(NonInferiorityError, match="finite"):
        aggregate_replicate_means({"t1": [0.5, float("nan"), 0.5]})

    with pytest.raises(NonInferiorityError, match=r"\[0\.0, 1\.0\]"):
        aggregate_replicate_means({"t1": [0.5, 1.2, 0.5]})


def test_mode_b_small_n_student_t_and_bootstrap_t() -> None:
    """Verify N<8 Exit 2 floor, pure-stdlib Student-t quantiles, and bootstrap-t for N=9, K=3."""
    assert MODE_B_MIN_TASKS == 8
    assert MODE_B_EB_MIN_TASKS == 200
    assert MODE_B_REWARD_RANGE == 2.0

    # Pure-stdlib Student-t quantile reference values.
    assert _student_t_ppf(0.95, 8) == pytest.approx(1.859548, abs=1e-5)
    assert _student_t_ppf(0.99, 8) == pytest.approx(2.896459, abs=1e-5)
    assert _student_t_ppf(0.975, 1) == pytest.approx(12.706205, abs=1e-5)

    with pytest.raises(PreflightFloorError, match="N_val=7 < min_required=8"):
        evaluate_mode_b_noninferiority(
            {f"t{i}": [0.8, 0.8, 0.8] for i in range(7)},
            {f"t{i}": [0.8, 0.8, 0.8] for i in range(7)},
        )

    # 30-task RTX 5090 val_confirm slice: N=9, K=3 replicates.
    base_9 = {f"t{i}": [0.70, 0.72, 0.68] for i in range(9)}
    cand_9 = {f"t{i}": [0.69, 0.71, 0.68] for i in range(9)}
    res = evaluate_noninferiority(base_9, cand_9, mode="mode_b", ni_margin=0.05)
    assert res.mode == "mode-b"
    assert res.replicates_per_task == 3
    assert res.passed is True
    assert res.student_t_lcb is not None
    assert res.bootstrap_t_lcb is not None
    assert res.empirical_bernstein_lcb is None  # Never EB below N=200.

    # Sparse-tie se_b == 0 fallback check (0.0 * 8 + -0.01 vs -0.45).
    tie_pass = evaluate_mode_b_noninferiority(
        [0.5] * 9, [0.5] * 8 + [0.49], small_n_method="bootstrap-t", seed=123
    )
    assert tie_pass.passed is True
    assert tie_pass.bootstrap_t_lcb is not None
    assert tie_pass.bootstrap_t_lcb > -0.05

    tie_fail = evaluate_mode_b_noninferiority(
        [0.5] * 9, [0.5] * 8 + [0.05], small_n_method="bootstrap-t", seed=123
    )
    assert tie_fail.passed is False
    assert tie_fail.bootstrap_t_lcb is not None
    assert tie_fail.bootstrap_t_lcb < -0.05


def test_mode_b_large_n_maurer_pontil_empirical_bernstein() -> None:
    """Verify N>=200 switches to Maurer-Pontil Empirical-Bernstein with R=2.0."""
    n = 360
    base_360 = {f"t{i:03d}": [0.80, 0.82, 0.78] for i in range(n)}
    cand_360 = {f"t{i:03d}": [0.81, 0.82, 0.80] for i in range(n)}
    res = evaluate_mode_b_noninferiority(base_360, cand_360, ni_margin=0.05, alpha=0.05)
    assert res.backend == "empirical_bernstein"
    assert res.student_t_lcb is None
    assert res.bootstrap_t_lcb is None
    assert res.empirical_bernstein_lcb is not None
    assert res.passed is True

    # Verify exact Maurer-Pontil (2009) formula at R=2.0.
    assert res.sample_variance is not None
    log_term = math.log(2.0 / 0.05)
    expected_margin = math.sqrt((2.0 * res.sample_variance * log_term) / n) + (
        7.0 * 2.0 * log_term
    ) / (3.0 * (n - 1))
    assert res.lcb == pytest.approx(res.delta_mean - expected_margin, abs=1e-12)

    # At N=220 with tiny +0.01 delta, EB penalty ~0.0786 keeps LCB below -0.05.
    res_220 = evaluate_mode_b_noninferiority(
        {f"t{i:03d}": [0.80, 0.80, 0.80] for i in range(220)},
        {f"t{i:03d}": [0.81, 0.81, 0.81] for i in range(220)},
        ni_margin=0.05,
        alpha=0.05,
    )
    assert res_220.backend == "empirical_bernstein"
    assert res_220.passed is False


@given(
    n11=st.integers(min_value=0, max_value=30),
    n10=st.integers(min_value=0, max_value=15),
    n01=st.integers(min_value=1, max_value=15),
    n00=st.integers(min_value=20, max_value=40),
)
@settings(max_examples=25, deadline=None)
def test_hypothesis_mode_a_monotonicity(
    n11: int, n10: int, n01: int, n00: int
) -> None:
    """Flipping one (cand=0, base=1) task to (cand=1, base=0) strictly improves NI stats."""
    n = n11 + n10 + n01 + n00
    if n < 59:
        n00 += 59 - n
    base = [1] * n11 + [0] * n10 + [1] * n01 + [0] * n00
    cand = [1] * n11 + [1] * n10 + [0] * n01 + [0] * n00
    r1 = evaluate_mode_a_noninferiority(base, cand, ni_margin=0.05, alpha=0.05)

    # Flip the first n01 pair (base=1, cand=0) -> (base=0, cand=1).
    flip_idx = n11 + n10
    base2 = list(base)
    cand2 = list(cand)
    base2[flip_idx] = 0
    cand2[flip_idx] = 1
    r2 = evaluate_mode_a_noninferiority(base2, cand2, ni_margin=0.05, alpha=0.05)

    assert r2.delta_mean > r1.delta_mean
    assert (r2.tango_z or 0.0) >= (r1.tango_z or 0.0) - 1e-12
    assert r2.p_value <= r1.p_value + 1e-12


@given(
    deltas=st.lists(
        st.floats(min_value=-0.3, max_value=0.3, allow_nan=False, allow_infinity=False),
        min_size=8,
        max_size=40,
    ),
    seed=st.integers(min_value=0, max_value=10000),
)
@settings(max_examples=40, deadline=None)
def test_hypothesis_mode_b_lcb_and_permutation_invariance(
    deltas: list[float], seed: int
) -> None:
    """Mode-B LCB <= delta_mean and result is invariant to task/replicate ordering."""
    n = len(deltas)
    base = {f"task_{i:03d}": [0.5, 0.5, 0.5] for i in range(n)}
    cand = {
        f"task_{i:03d}": [
            max(0.0, min(1.0, 0.5 + deltas[i] - 0.05)),
            max(0.0, min(1.0, 0.5 + deltas[i])),
            max(0.0, min(1.0, 0.5 + deltas[i] + 0.05)),
        ]
        for i in range(n)
    }
    res1 = evaluate_mode_b_noninferiority(base, cand, seed=seed, bootstrap_reps=250)
    assert res1.lcb <= res1.delta_mean + 1e-12

    # Reverse task key order and reverse replicate lists within each task.
    base_rev = {k: list(reversed(base[k])) for k in reversed(list(base.keys()))}
    cand_rev = {k: list(reversed(cand[k])) for k in reversed(list(cand.keys()))}
    res2 = evaluate_mode_b_noninferiority(base_rev, cand_rev, seed=seed, bootstrap_reps=250)

    assert res2.delta_mean == pytest.approx(res1.delta_mean, abs=1e-12)
    assert res2.lcb == pytest.approx(res1.lcb, abs=1e-12)
    assert res2.p_value == pytest.approx(res1.p_value, abs=1e-12)
