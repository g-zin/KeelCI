"""Standardized two-sided CUSUM and EWMA changepoint onset detectors.

Pure Python 3.12 stdlib implementation with zero ``numpy``, ``scipy``, or ``harbor``
dependencies. Detects upward or downward mean shifts relative to baseline ``(mean0, std0)``
and localizes the drift onset index:
- CUSUM (``k=0.5, h=4.77``, ``ARL_0 ~= 356.2``): backtracks to the last ``0.0`` reset.
- EWMA (``lam=0.2, l_mult=2.86``, ``ARL_0 ~= 369.9``): exact time-varying ``sigma_Z``
  limits with signed-Gaussian shift MLE onset localization over ``[0, alarm_idx]``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from keelci.manifest.schema import StrictModel
from keelci.protocols import KeelCIError

CUSUM_DEFAULT_K: float = 0.5
CUSUM_DEFAULT_H: float = 4.77
EWMA_DEFAULT_LAM: float = 0.2
EWMA_DEFAULT_L: float = 2.86

ChangepointDirection = Literal["up", "down"]


class ChangepointError(KeelCIError, ValueError):
    """Raised on invalid changepoint detector parameters or non-finite inputs."""


def _reject_bool_int(value: Any, *, field_name: str = "integer") -> Any:
    """Reject boolean values passed to integer fields before Pydantic coercion."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ChangepointError(
            f"Field '{field_name}' must be a non-bool integer, got {value!r}"
        )
    return value


def _validate_finite_float(value: Any, *, field_name: str = "value") -> float:
    """Validate a scalar as a finite non-boolean float and normalize ``-0.0``."""
    if isinstance(value, bool):
        raise ChangepointError(f"Boolean value is not allowed for float field '{field_name}'")
    if not isinstance(value, (int, float)):
        raise ChangepointError(
            f"Expected numeric value for '{field_name}', got {type(value).__name__}"
        )
    try:
        num = float(value)
    except OverflowError as exc:
        raise ChangepointError(
            f"Float value for '{field_name}' overflows IEEE-754 range: {value!r}"
        ) from exc
    if not math.isfinite(num):
        raise ChangepointError(
            f"Float value for '{field_name}' must be finite, got {value!r}"
        )
    return 0.0 if num == 0.0 else num


def _validate_values_sequence(values: Sequence[float]) -> list[float]:
    """Validate a sequence of observations as finite non-boolean floats."""
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise ChangepointError(
            f"values must be a sequence of numbers, got {type(values).__name__}"
        )
    return [
        _validate_finite_float(item, field_name=f"values[{idx}]")
        for idx, item in enumerate(values)
    ]


class ChangepointResult(StrictModel):
    """Structured outcome from :func:`detect_cusum` or :func:`detect_ewma`."""

    triggered: bool
    alarm_idx: int | None = Field(default=None, ge=0)
    onset_idx: int | None = Field(default=None, ge=0)
    direction: ChangepointDirection | None = None
    max_stat: float = Field(default=0.0, ge=0.0)
    trajectory: list[float] = Field(default_factory=list)

    @field_validator("triggered", mode="before")
    @classmethod
    def _check_triggered_bool(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ChangepointError(
                f"triggered must be a boolean, got {type(value).__name__}"
            )
        return value

    @field_validator("alarm_idx", "onset_idx", mode="before")
    @classmethod
    def _check_optional_indices(cls, value: Any, info: Any) -> Any:
        return _reject_bool_int(value, field_name=str(info.field_name))

    @field_validator("max_stat", mode="before")
    @classmethod
    def _check_max_stat(cls, value: Any) -> float:
        num = _validate_finite_float(value, field_name="max_stat")
        if num < 0.0:
            raise ChangepointError(f"max_stat must be >= 0.0, got {num!r}")
        return num

    @field_validator("trajectory", mode="before")
    @classmethod
    def _check_trajectory(cls, value: Any) -> list[float]:
        if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
            raise ChangepointError(
                f"trajectory must be a sequence of floats, got {type(value).__name__}"
            )
        cleaned: list[float] = []
        for idx, item in enumerate(value):
            num = _validate_finite_float(item, field_name=f"trajectory[{idx}]")
            if num < 0.0:
                raise ChangepointError(
                    f"trajectory[{idx}] must be >= 0.0, got {num!r}"
                )
            cleaned.append(num)
        return cleaned

    @model_validator(mode="after")
    def _check_triggered_consistency(self) -> ChangepointResult:
        if self.triggered:
            if self.alarm_idx is None or self.onset_idx is None or self.direction is None:
                raise ChangepointError(
                    "triggered=True requires non-None alarm_idx, onset_idx, and direction"
                )
            if not self.trajectory:
                raise ChangepointError("triggered=True requires a non-empty trajectory")
            if self.alarm_idx >= len(self.trajectory):
                raise ChangepointError(
                    f"alarm_idx ({self.alarm_idx}) must be < len(trajectory) "
                    f"({len(self.trajectory)})"
                )
            if self.onset_idx > self.alarm_idx:
                raise ChangepointError(
                    f"onset_idx ({self.onset_idx}) must be <= alarm_idx ({self.alarm_idx})"
                )
        elif (
            self.alarm_idx is not None
            or self.onset_idx is not None
            or self.direction is not None
        ):
            raise ChangepointError(
                "triggered=False requires alarm_idx, onset_idx, and direction to be None"
            )
        return self


def detect_cusum(
    values: Sequence[float],
    mean0: float,
    std0: float,
    k: float = CUSUM_DEFAULT_K,
    h: float = CUSUM_DEFAULT_H,
) -> ChangepointResult:
    """Detect upward or downward mean shifts using two-sided standardized CUSUM.

    Standardizes observations ``z_i = (x_i - mean0) / std0`` and updates
    ``C_i^+ = max(0, C_{i-1}^+ + z_i - k)`` and ``C_i^- = max(0, C_{i-1}^- - z_i - k)``.
    The monitoring trajectory records ``S_i = max(C_i^+, C_i^-)``. When ``S_a >= h``
    first occurs at index ``a``, ``onset_idx = r + 1`` where ``r < a`` is the last
    index where the winning accumulator equaled ``0.0`` (``-1`` if never reset).

    Args:
        values: Ordered observation sequence.
        mean0: Baseline in-control mean.
        std0: Baseline in-control standard deviation (must be ``> 0.0``).
        k: Reference slack parameter (default ``0.5``, must be ``>= 0.0``).
        h: Decision threshold (default ``4.77``, must be ``> 0.0``).

    Returns:
        :class:`ChangepointResult` with trajectory, ``max_stat``, alarm, and onset.

    Raises:
        ChangepointError: If parameters or observations are invalid or non-finite.
    """
    # Step 1: Validate all parameters and observations upfront.
    mean0_val = _validate_finite_float(mean0, field_name="mean0")
    std0_val = _validate_finite_float(std0, field_name="std0")
    k_val = _validate_finite_float(k, field_name="k")
    h_val = _validate_finite_float(h, field_name="h")

    if std0_val <= 0.0:
        raise ChangepointError(f"std0 must be > 0.0, got {std0_val!r}")
    if k_val < 0.0:
        raise ChangepointError(f"k must be >= 0.0, got {k_val!r}")
    if h_val <= 0.0:
        raise ChangepointError(f"h must be > 0.0, got {h_val!r}")

    cleaned_values = _validate_values_sequence(values)
    if not cleaned_values:
        return ChangepointResult(
            triggered=False,
            alarm_idx=None,
            onset_idx=None,
            direction=None,
            max_stat=0.0,
            trajectory=[],
        )

    # Step 2: Advance two-sided CUSUM accumulators and record first alarm crossing.
    c_pos = 0.0
    c_neg = 0.0
    c_pos_history: list[float] = []
    c_neg_history: list[float] = []
    trajectory: list[float] = []
    alarm_idx: int | None = None
    direction: ChangepointDirection | None = None

    for idx, val in enumerate(cleaned_values):
        z_val = (val - mean0_val) / std0_val
        if not math.isfinite(z_val):
            raise ChangepointError(
                f"Standardized value at index {idx} overflowed IEEE-754 finite range"
            )
        c_pos = max(0.0, c_pos + z_val - k_val)
        c_neg = max(0.0, c_neg - z_val - k_val)
        c_pos = 0.0 if c_pos == 0.0 else c_pos
        c_neg = 0.0 if c_neg == 0.0 else c_neg
        stat = max(c_pos, c_neg)
        stat = 0.0 if stat == 0.0 else stat
        if not (math.isfinite(c_pos) and math.isfinite(c_neg) and math.isfinite(stat)):
            raise ChangepointError(
                f"CUSUM accumulator overflowed IEEE-754 finite range at index {idx}"
            )

        c_pos_history.append(c_pos)
        c_neg_history.append(c_neg)
        trajectory.append(stat)

        if alarm_idx is None and stat >= h_val:
            alarm_idx = idx
            direction = "up" if c_pos >= h_val else "down"

    # Step 3: Backtrack winning accumulator from alarm_idx - 1 to localize onset_idx.
    max_stat = max(trajectory)
    max_stat = 0.0 if max_stat == 0.0 else max_stat

    if alarm_idx is None or direction is None:
        return ChangepointResult(
            triggered=False,
            alarm_idx=None,
            onset_idx=None,
            direction=None,
            max_stat=max_stat,
            trajectory=trajectory,
        )

    winning = c_pos_history if direction == "up" else c_neg_history
    last_zero_idx = -1
    for back_idx in range(alarm_idx - 1, -1, -1):
        if winning[back_idx] == 0.0:
            last_zero_idx = back_idx
            break
    onset_idx = last_zero_idx + 1

    return ChangepointResult(
        triggered=True,
        alarm_idx=alarm_idx,
        onset_idx=onset_idx,
        direction=direction,
        max_stat=max_stat,
        trajectory=trajectory,
    )


def detect_ewma(
    values: Sequence[float],
    mean0: float,
    std0: float,
    lam: float = EWMA_DEFAULT_LAM,
    l_mult: float = EWMA_DEFAULT_L,
) -> ChangepointResult:
    """Detect upward or downward mean shifts using two-sided standardized EWMA.

    Maintains ``Z_i = lam * z_i + (1 - lam) * Z_{i-1}`` with ``Z_{-1} = 0`` and exact
    time-varying standard deviation
    ``sigma_{Z_{i+1}} = sqrt((lam / (2 - lam)) * (1 - (1 - lam)^(2*(i+1))))``.
    The trajectory stores standardized statistics ``abs(Z_i) / sigma_{Z_{i+1}}``.
    On first crossing ``trajectory[a] >= l_mult``, ``onset_idx`` is localized via
    exact signed-Gaussian shift MLE over ``tau in {0, ..., a}``, breaking ties toward
    the earliest index.

    Args:
        values: Ordered observation sequence.
        mean0: Baseline in-control mean.
        std0: Baseline in-control standard deviation (must be ``> 0.0``).
        lam: EWMA smoothing factor in ``(0.0, 1.0]`` (default ``0.2``).
        l_mult: Control-limit multiplier (default ``2.86``, must be ``> 0.0``).

    Returns:
        :class:`ChangepointResult` with standardized trajectory, ``max_stat``,
        alarm, and MLE-localized onset.

    Raises:
        ChangepointError: If parameters or observations are invalid or non-finite.
    """
    # Step 1: Validate all parameters and observations upfront.
    mean0_val = _validate_finite_float(mean0, field_name="mean0")
    std0_val = _validate_finite_float(std0, field_name="std0")
    lam_val = _validate_finite_float(lam, field_name="lam")
    l_val = _validate_finite_float(l_mult, field_name="l_mult")

    if std0_val <= 0.0:
        raise ChangepointError(f"std0 must be > 0.0, got {std0_val!r}")
    if lam_val <= 0.0 or lam_val > 1.0:
        raise ChangepointError(f"lam must be in (0.0, 1.0], got {lam_val!r}")
    if l_val <= 0.0:
        raise ChangepointError(f"l_mult must be > 0.0, got {l_val!r}")

    cleaned_values = _validate_values_sequence(values)
    if not cleaned_values:
        return ChangepointResult(
            triggered=False,
            alarm_idx=None,
            onset_idx=None,
            direction=None,
            max_stat=0.0,
            trajectory=[],
        )

    # Step 2: Advance EWMA recurrence with exact time-varying standard deviation.
    ewma_z = 0.0
    one_minus_lam = 1.0 - lam_val
    log_one_minus_lam = math.log1p(-lam_val) if lam_val < 1.0 else 0.0
    var_prefactor = lam_val / (2.0 - lam_val)

    z_series: list[float] = []
    trajectory: list[float] = []
    alarm_idx: int | None = None
    direction: ChangepointDirection | None = None

    for idx, val in enumerate(cleaned_values):
        z_val = (val - mean0_val) / std0_val
        if not math.isfinite(z_val):
            raise ChangepointError(
                f"Standardized value at index {idx} overflowed IEEE-754 finite range"
            )
        z_series.append(z_val)

        ewma_z = lam_val * z_val + one_minus_lam * ewma_z
        if not math.isfinite(ewma_z):
            raise ChangepointError(
                f"EWMA accumulator overflowed IEEE-754 finite range at index {idx}"
            )
        if lam_val == 1.0:
            sigma_z = 1.0
        elif idx == 0:
            sigma_z = lam_val
        else:
            step_num = idx + 1
            decay_arg = 2.0 * step_num * log_one_minus_lam
            if abs(decay_arg) < 1e-12:
                sigma_z = lam_val * math.sqrt(step_num)
            else:
                one_minus_decay = -math.expm1(decay_arg)
                sigma_z = max(lam_val, math.sqrt(max(0.0, var_prefactor * one_minus_decay)))

        stat = abs(ewma_z) / sigma_z
        if not math.isfinite(stat):
            raise ChangepointError(
                f"EWMA statistic overflowed IEEE-754 finite range at index {idx}"
            )
        stat = 0.0 if stat == 0.0 else stat
        trajectory.append(stat)

        if alarm_idx is None and stat >= l_val:
            alarm_idx = idx
            direction = "up" if ewma_z > 0.0 else "down"

    # Step 3: Localize onset_idx via exact signed-Gaussian shift MLE over [0, alarm_idx].
    max_stat = max(trajectory)
    max_stat = 0.0 if max_stat == 0.0 else max_stat

    if alarm_idx is None or direction is None:
        return ChangepointResult(
            triggered=False,
            alarm_idx=None,
            onset_idx=None,
            direction=None,
            max_stat=max_stat,
            trajectory=trajectory,
        )

    sign = 1.0 if direction == "up" else -1.0
    z_prefix = z_series[: alarm_idx + 1]
    max_abs = max((abs(z) for z in z_prefix), default=1.0)
    scale = max_abs if max_abs > 1.0 else 1.0
    suffix_sums = [0.0] * (alarm_idx + 1)
    running_sum = 0.0
    for tau in range(alarm_idx, -1, -1):
        running_sum += sign * (z_prefix[tau] / scale)
        suffix_sums[tau] = running_sum

    best_tau = 0
    best_score = suffix_sums[0] / math.sqrt(alarm_idx + 1)
    for tau in range(1, alarm_idx + 1):
        score = suffix_sums[tau] / math.sqrt(alarm_idx - tau + 1)
        if score > best_score:
            best_score = score
            best_tau = tau

    return ChangepointResult(
        triggered=True,
        alarm_idx=alarm_idx,
        onset_idx=best_tau,
        direction=direction,
        max_stat=max_stat,
        trajectory=trajectory,
    )


__all__ = [
    "CUSUM_DEFAULT_H",
    "CUSUM_DEFAULT_K",
    "EWMA_DEFAULT_L",
    "EWMA_DEFAULT_LAM",
    "ChangepointDirection",
    "ChangepointError",
    "ChangepointResult",
    "detect_cusum",
    "detect_ewma",
]
