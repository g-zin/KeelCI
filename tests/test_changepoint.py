"""Unit, analytical onset, validation, and Hypothesis tests for ``keelci.stats.changepoint``."""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from keelci.stats import (
    CUSUM_DEFAULT_H,
    CUSUM_DEFAULT_K,
    EWMA_DEFAULT_L,
    EWMA_DEFAULT_LAM,
    ChangepointError,
    ChangepointResult,
    detect_cusum,
    detect_ewma,
)


def test_changepoint_zero_forbidden_imports() -> None:
    """Verify ``changepoint.py`` imports zero ``numpy``, ``scipy``, or ``harbor`` modules."""
    target = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "keelci"
        / "stats"
        / "changepoint.py"
    )
    forbidden = ("harbor", "keelci.harbor", "numpy", "scipy")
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


def test_default_constants_and_empty_sequences() -> None:
    """Confirm authoritative CUSUM/EWMA constants and empty-sequence handling."""
    assert CUSUM_DEFAULT_K == 0.5
    assert CUSUM_DEFAULT_H == 4.77
    assert EWMA_DEFAULT_LAM == 0.2
    assert EWMA_DEFAULT_L == 2.86

    cusum_empty = detect_cusum([], mean0=0.0, std0=1.0)
    assert cusum_empty == ChangepointResult(
        triggered=False,
        alarm_idx=None,
        onset_idx=None,
        direction=None,
        max_stat=0.0,
        trajectory=[],
    )

    ewma_empty = detect_ewma([], mean0=0.0, std0=1.0)
    assert ewma_empty == ChangepointResult(
        triggered=False,
        alarm_idx=None,
        onset_idx=None,
        direction=None,
        max_stat=0.0,
        trajectory=[],
    )


def test_cusum_analytical_upward_downward_reset_and_sticky_alarm() -> None:
    """Verify CUSUM trajectory, upward/downward detection, reset backtracking, and sticky alarm."""
    # 1. Exact analytical upward shift at index 10: [0.0]*10 + [2.0]*5
    # z=2.0 -> c_pos increments by 1.5/step: [1.5, 3.0, 4.5, 6.0 (>=4.77), 7.5].
    up_stream = [0.0] * 10 + [2.0] * 5
    up_res = detect_cusum(up_stream, mean0=0.0, std0=1.0)
    assert up_res.triggered is True
    assert up_res.alarm_idx == 13
    assert up_res.onset_idx == 10
    assert up_res.direction == "up"
    assert up_res.max_stat == pytest.approx(7.5, abs=1e-12)
    assert up_res.trajectory == pytest.approx(
        [0.0] * 10 + [1.5, 3.0, 4.5, 6.0, 7.5], abs=1e-12
    )

    # 2. Downward shift with non-zero mean0/std0: [10.0]*8 + [6.0]*6 (z = -2.0).
    down_stream = [10.0] * 8 + [6.0] * 6
    down_res = detect_cusum(down_stream, mean0=10.0, std0=2.0)
    assert down_res.triggered is True
    assert down_res.alarm_idx == 11
    assert down_res.onset_idx == 8
    assert down_res.direction == "down"
    assert down_res.max_stat == pytest.approx(9.0, abs=1e-12)

    # 3. Prior minor blip resets to 0.0 before actual drift -> onset_idx ignores old blip.
    # idx 0: z=1.5 -> c_pos=1.0; idx 1: z=0.0 -> 0.5; idx 2: z=0.0 -> 0.0 (reset!).
    # idx 3..6: z=2.0 -> 1.5, 3.0, 4.5, 6.0 (>=4.77 at idx 6 -> onset_idx=3).
    blip_stream = [1.5, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0]
    blip_res = detect_cusum(blip_stream, mean0=0.0, std0=1.0)
    assert blip_res.triggered is True
    assert blip_res.alarm_idx == 6
    assert blip_res.onset_idx == 3

    # 4. Immediate shift from index 0 (never hits 0.0 in [0, alarm_idx)) -> onset_idx == 0.
    imm_res = detect_cusum([2.0, 2.0, 2.0, 2.0], mean0=0.0, std0=1.0)
    assert imm_res.triggered is True
    assert imm_res.alarm_idx == 3
    assert imm_res.onset_idx == 0

    # 5. Recovery after alarm preserves first alarm_idx and direction.
    rec_res = detect_cusum([2.0] * 4 + [-1.0] * 4, mean0=0.0, std0=1.0)
    assert rec_res.triggered is True
    assert rec_res.alarm_idx == 3
    assert rec_res.onset_idx == 0
    assert rec_res.direction == "up"
    assert rec_res.trajectory[-1] < CUSUM_DEFAULT_H

    # 6. Stationary null stream does not trigger.
    null_res = detect_cusum([0.2, -0.2] * 25, mean0=0.0, std0=1.0)
    assert null_res.triggered is False
    assert null_res.alarm_idx is None
    assert null_res.onset_idx is None
    assert null_res.direction is None
    assert null_res.max_stat < CUSUM_DEFAULT_H


def test_ewma_exact_sigma_upward_downward_and_mle_onset() -> None:
    """Verify EWMA exact time-varying ``sigma_Z``, step-onset MLE, and sticky alarm."""
    # 1. At t=1 (idx 0), sigma_{Z_1} == lam, so trajectory[0] == abs(z_0) for any lam!
    one_step = detect_ewma([2.5], mean0=0.0, std0=1.0, lam=0.2, l_mult=2.86)
    assert one_step.trajectory[0] == pytest.approx(2.5, abs=1e-12)
    assert one_step.triggered is False

    # Check exact time-varying variance at t=1,2,3 for lam=0.2 and z=[1, 1, 1].
    three_step = detect_ewma([1.0, 1.0, 1.0], mean0=0.0, std0=1.0, lam=0.2, l_mult=5.0)
    z_acc = 0.0
    for idx in range(3):
        z_acc = 0.2 * 1.0 + 0.8 * z_acc
        sigma_t = math.sqrt((0.2 / 1.8) * (1.0 - (0.8 ** (2 * (idx + 1)))))
        assert three_step.trajectory[idx] == pytest.approx(abs(z_acc) / sigma_t, abs=1e-12)

    # For lam == 1.0, sigma_Z == 1.0 identically (Shewhart limit).
    shewhart = detect_ewma([1.5, -2.9], mean0=0.0, std0=1.0, lam=1.0, l_mult=2.86)
    assert shewhart.trajectory == pytest.approx([1.5, 2.9], abs=1e-12)
    assert shewhart.triggered is True
    assert shewhart.alarm_idx == 1
    assert shewhart.onset_idx == 1
    assert shewhart.direction == "down"

    # 2. Upward step shift at index 10: [0.0]*10 + [2.0]*10.
    up_res = detect_ewma([0.0] * 10 + [2.0] * 10, mean0=0.0, std0=1.0)
    assert up_res.triggered is True
    assert up_res.alarm_idx == 12
    assert up_res.onset_idx == 10
    assert up_res.direction == "up"
    assert up_res.max_stat >= EWMA_DEFAULT_L

    # 3. Downward step shift at index 10: [10.0]*10 + [6.0]*10 with std0=2.0.
    down_res = detect_ewma([10.0] * 10 + [6.0] * 10, mean0=10.0, std0=2.0)
    assert down_res.triggered is True
    assert down_res.alarm_idx == 12
    assert down_res.onset_idx == 10
    assert down_res.direction == "down"

    # 4. Immediate alarm at index 0 -> onset_idx == 0.
    imm_res = detect_ewma([3.5, 0.0, 0.0], mean0=0.0, std0=1.0)
    assert imm_res.triggered is True
    assert imm_res.alarm_idx == 0
    assert imm_res.onset_idx == 0
    assert imm_res.direction == "up"

    # 5. Recovery after crossing keeps first alarm_idx sticky.
    rec_res = detect_ewma([3.5, -5.0, -5.0], mean0=0.0, std0=1.0)
    assert rec_res.triggered is True
    assert rec_res.alarm_idx == 0
    assert rec_res.direction == "up"

    # 6. Signed-Gaussian MLE exact tie-break toward earliest tau:
    # For a=1 with z=[2.0, (sqrt(2)-1)*2.0]? Check: tau=0 score = (z0+z1)/sqrt(2), tau=1 score = z1.
    # Choosing z0 = 2.0, z1 = 2.0 / (math.sqrt(2.0) - 1.0) makes scores identical? Wait:
    # (z0 + z1)/sqrt(2) == z1 <=> z0 = (sqrt(2)-1)*z1. Let z1=2.0, z0=2.0*(sqrt(2)-1).
    # Wait: (z0+z1)/sqrt(2) = 2*sqrt(2)/sqrt(2) = 2.0 == z1! Exact tie -> earliest tau=0 wins!
    z0_tie = 2.0 * (math.sqrt(2.0) - 1.0)
    tie_res = detect_ewma([z0_tie, 2.0], mean0=0.0, std0=1.0, lam=1.0, l_mult=1.5)
    assert tie_res.triggered is True
    assert tie_res.alarm_idx == 1
    assert tie_res.onset_idx == 0


def test_changepoint_validation_and_negative_zero_normalization() -> None:
    """Reject invalid parameters, bools, non-finite inputs, and inconsistent models."""
    # -0.0 normalization
    zero_cusum = detect_cusum([-0.0, -0.0], mean0=-0.0, std0=1.0)
    assert math.copysign(1.0, zero_cusum.max_stat) == 1.0
    assert all(math.copysign(1.0, s) == 1.0 for s in zero_cusum.trajectory)

    zero_ewma = detect_ewma([-0.0, -0.0], mean0=-0.0, std0=1.0)
    assert math.copysign(1.0, zero_ewma.max_stat) == 1.0
    assert all(math.copysign(1.0, s) == 1.0 for s in zero_ewma.trajectory)

    # Parameter constraints (even on empty values)
    for bad_std0 in (0.0, -1.0, True, float("nan"), float("inf")):
        with pytest.raises(ChangepointError):
            detect_cusum([], mean0=0.0, std0=bad_std0)  # type: ignore[arg-type]
        with pytest.raises(ChangepointError):
            detect_ewma([], mean0=0.0, std0=bad_std0)  # type: ignore[arg-type]

    for bad_k in (-0.1, True, float("nan"), float("inf")):
        with pytest.raises(ChangepointError):
            detect_cusum([], mean0=0.0, std0=1.0, k=bad_k)  # type: ignore[arg-type]
    for bad_h in (0.0, -1.0, False, float("nan"), float("inf")):
        with pytest.raises(ChangepointError):
            detect_cusum([], mean0=0.0, std0=1.0, h=bad_h)  # type: ignore[arg-type]

    for bad_lam in (0.0, -0.2, 1.01, True, float("nan"), float("inf")):
        with pytest.raises(ChangepointError):
            detect_ewma([], mean0=0.0, std0=1.0, lam=bad_lam)  # type: ignore[arg-type]
    for bad_l in (0.0, -1.0, False, float("nan"), float("inf")):
        with pytest.raises(ChangepointError):
            detect_ewma([], mean0=0.0, std0=1.0, l_mult=bad_l)  # type: ignore[arg-type]

    # Bad values sequences
    for bad_seq in ("123", b"123", [True], [float("nan")], [float("inf")], ["0.1"]):
        with pytest.raises(ChangepointError):
            detect_cusum(bad_seq, mean0=0.0, std0=1.0)  # type: ignore[arg-type]
        with pytest.raises(ChangepointError):
            detect_ewma(bad_seq, mean0=0.0, std0=1.0)  # type: ignore[arg-type]

    # Standardization overflow
    with pytest.raises(ChangepointError):
        detect_cusum([1e308], mean0=-1e308, std0=1e-10)
    with pytest.raises(ChangepointError):
        detect_ewma([1e308], mean0=-1e308, std0=1e-10)

    # ChangepointResult StrictModel & consistency checks
    with pytest.raises(ValidationError):
        ChangepointResult(
            triggered=True,
            alarm_idx=None,
            onset_idx=0,
            direction="up",
            max_stat=5.0,
            trajectory=[5.0],
        )
    with pytest.raises(ValidationError):
        ChangepointResult(
            triggered=True,
            alarm_idx=0,
            onset_idx=1,
            direction="up",
            max_stat=5.0,
            trajectory=[5.0, 5.0],
        )
    with pytest.raises(ValidationError):
        ChangepointResult(
            triggered=False,
            alarm_idx=0,
            onset_idx=None,
            direction=None,
            max_stat=1.0,
            trajectory=[1.0],
        )
    with pytest.raises(ValidationError):
        ChangepointResult(
            triggered=False,
            alarm_idx=True,  # type: ignore[arg-type]
            max_stat=0.0,
        )
    with pytest.raises(ValidationError):
        ChangepointResult(
            triggered=False,
            max_stat=0.0,
            unexpected=1,  # type: ignore[call-arg]
        )


@given(
    values=st.lists(
        st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=80,
    ),
    mean0=st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False),
    std0=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
    k=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    h=st.floats(min_value=0.5, max_value=10.0, allow_nan=False, allow_infinity=False),
    lam=st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
    l_mult=st.floats(min_value=0.5, max_value=8.0, allow_nan=False, allow_infinity=False),
)
@settings(deadline=None)
def test_hypothesis_cusum_ewma_invariants_and_sign_symmetry(
    values: list[float],
    mean0: float,
    std0: float,
    k: float,
    h: float,
    lam: float,
    l_mult: float,
) -> None:
    """Verify trajectory/alarm/onset invariants and exact sign-flip symmetry."""
    cusum_res = detect_cusum(values, mean0=mean0, std0=std0, k=k, h=h)
    assert len(cusum_res.trajectory) == len(values)
    assert cusum_res.max_stat >= 0.0
    assert all(s >= 0.0 and math.isfinite(s) for s in cusum_res.trajectory)
    assert cusum_res.triggered == (cusum_res.max_stat >= h)
    if cusum_res.triggered:
        assert cusum_res.alarm_idx is not None and cusum_res.onset_idx is not None
        assert 0 <= cusum_res.onset_idx <= cusum_res.alarm_idx < len(values)
        assert cusum_res.direction in ("up", "down")

    ewma_res = detect_ewma(values, mean0=mean0, std0=std0, lam=lam, l_mult=l_mult)
    assert len(ewma_res.trajectory) == len(values)
    assert ewma_res.max_stat >= 0.0
    assert all(s >= 0.0 and math.isfinite(s) for s in ewma_res.trajectory)
    assert ewma_res.triggered == (ewma_res.max_stat >= l_mult)
    if ewma_res.triggered:
        assert ewma_res.alarm_idx is not None and ewma_res.onset_idx is not None
        assert 0 <= ewma_res.onset_idx <= ewma_res.alarm_idx < len(values)
        assert ewma_res.direction in ("up", "down")

    # Sign-flip symmetry: negating values and mean0 flips direction and preserves stats.
    flipped_values = [-v for v in values]
    cusum_flip = detect_cusum(flipped_values, mean0=-mean0, std0=std0, k=k, h=h)
    assert cusum_flip.triggered == cusum_res.triggered
    assert cusum_flip.alarm_idx == cusum_res.alarm_idx
    assert cusum_flip.onset_idx == cusum_res.onset_idx
    assert cusum_flip.max_stat == pytest.approx(cusum_res.max_stat, abs=1e-12)
    if cusum_res.direction is not None:
        assert cusum_flip.direction == ("down" if cusum_res.direction == "up" else "up")

    ewma_flip = detect_ewma(flipped_values, mean0=-mean0, std0=std0, lam=lam, l_mult=l_mult)
    assert ewma_flip.triggered == ewma_res.triggered
    assert ewma_flip.alarm_idx == ewma_res.alarm_idx
    assert ewma_flip.onset_idx == ewma_res.onset_idx
    assert ewma_flip.max_stat == pytest.approx(ewma_res.max_stat, abs=1e-12)
    if ewma_res.direction is not None:
        assert ewma_flip.direction == ("down" if ewma_res.direction == "up" else "up")
