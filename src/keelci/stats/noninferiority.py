"""Pure-Python dual-mode non-inferiority testing for Safe Rule Pruning (Sprint 3).

Pure Python 3.12 stdlib implementation with zero ``numpy``, ``scipy``, or ``harbor``
dependencies. Implements:

- **Mode A (Binary Pass/Fail):** Hard preflight power floor
  :math:`N_{\\text{val}} \\ge \\lceil \\ln(\\alpha / M) / \\ln(1 - \\delta_{\\text{NI}}) \\rceil`
  (raising :class:`PreflightFloorError` / Exit 2 upfront), Tango (1998) asymptotic paired
  score test with constrained quadratic MLE, and Tang-Tang-Chan (2003) exact
  unconditional paired non-inferiority test via :math:`O(N)` Binomial-Beta
  conditional summation.
- **Mode B (Continuous ``reward.json``):** Replicate-to-task-mean aggregation first
  (preventing pseudoreplication), hard floor :math:`N_{\\text{val}} \\ge 8`, Paired
  Student-t and deterministic Studentized bootstrap-t LCBs for
  :math:`8 \\le N_{\\text{val}} < 200`, and Maurer-Pontil (2009) Empirical-Bernstein
  LCB (range :math:`R = 2.0`) strictly for :math:`N_{\\text{val}} \\ge 200`.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import Field, field_validator

from keelci.manifest.schema import StrictModel
from keelci.protocols import KeelCIError

DEFAULT_NI_ALPHA: float = 0.05
DEFAULT_NI_MARGIN: float = 0.05
MODE_B_EB_MIN_TASKS: int = 200
MODE_B_MIN_TASKS: int = 8
MODE_B_REWARD_RANGE: float = 2.0

PruneNIMode = Literal["mode-a", "mode-b"]
ModeBSmallNMethod = Literal["student-t", "bootstrap-t", "conservative"]

_SQRT2: float = math.sqrt(2.0)
_EXACT_POWER_ABS_TOL: float = 1e-12
_BETACF_MAXIT: int = 200
_BETACF_EPS: float = 3.0e-15
_BETACF_FPMIN: float = 1.0e-300
_LOG_TAIL_PRUNE: float = -45.0


class NonInferiorityError(KeelCIError, ValueError):
    """Raised when non-inferiority inputs, bounds, or replicate shapes are invalid."""


NonInferiorityInputError = NonInferiorityError


class PreflightFloorError(NonInferiorityError):
    """Raised when validation sample size falls below the statistical power floor (Exit 2)."""


def _reject_bool_int(value: Any, *, field_name: str = "integer") -> int:
    """Reject boolean or non-integer values before Pydantic coercion."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise NonInferiorityError(
            f"Field '{field_name}' must be a non-bool integer, got {value!r}"
        )
    return value


def _validate_finite_float(value: Any, *, field_name: str = "value") -> float:
    """Validate a scalar as a finite non-boolean float and normalize ``-0.0``."""
    if isinstance(value, bool):
        raise NonInferiorityError(
            f"Boolean value is not allowed for float field '{field_name}'"
        )
    if not isinstance(value, (int, float)):
        raise NonInferiorityError(
            f"Expected numeric value for '{field_name}', got {type(value).__name__}"
        )
    try:
        num = float(value)
    except OverflowError as exc:
        raise NonInferiorityError(
            f"Float value for '{field_name}' overflows IEEE-754 range: {value!r}"
        ) from exc
    if not math.isfinite(num):
        raise NonInferiorityError(
            f"Float value for '{field_name}' must be finite, got {value!r}"
        )
    return 0.0 if num == 0.0 else num


def _validate_alpha_margin(
    *,
    alpha: float,
    ni_margin: float,
    num_controls: int = 1,
) -> tuple[float, float, int, float]:
    """Validate significance level, NI margin, control count, and Bonferroni alpha."""
    clean_alpha = _validate_finite_float(alpha, field_name="alpha")
    if not (0.0 < clean_alpha < 1.0):
        raise NonInferiorityError(f"alpha must lie in (0, 1), got {clean_alpha!r}")

    clean_margin = _validate_finite_float(ni_margin, field_name="ni_margin")
    if not (0.0 < clean_margin < 1.0):
        raise NonInferiorityError(f"ni_margin must lie in (0, 1), got {clean_margin!r}")

    clean_controls = _reject_bool_int(num_controls, field_name="num_controls")
    if clean_controls < 1:
        raise NonInferiorityError(
            f"num_controls must be >= 1, got {clean_controls!r}"
        )

    alpha_eff = clean_alpha / float(clean_controls)
    if not (0.0 < alpha_eff < 1.0):
        raise NonInferiorityError(
            f"Effective Bonferroni alpha must lie in (0, 1), got {alpha_eff!r}"
        )
    return clean_alpha, clean_margin, clean_controls, alpha_eff


def normalize_ni_mode(mode: str) -> PruneNIMode:
    """Normalize explicit NI mode strings (``mode-a``/``mode_a``, ``mode-b``/``mode_b``).

    Args:
        mode: Caller-supplied mode string (case-insensitive).

    Returns:
        Canonical mode literal ``"mode-a"`` or ``"mode-b"``.

    Raises:
        NonInferiorityError: If ``mode`` is not a recognized Mode-A or Mode-B alias.
    """
    if not isinstance(mode, str):
        raise NonInferiorityError(
            f"NI mode must be a string, got {type(mode).__name__}"
        )
    cleaned = mode.strip().lower().replace("_", "-")
    if cleaned in ("mode-a", "a"):
        return "mode-a"
    if cleaned in ("mode-b", "b"):
        return "mode-b"
    raise NonInferiorityError(
        f"Unsupported non-inferiority mode {mode!r}; expected 'mode-a'/'mode_a' "
        "or 'mode-b'/'mode_b'"
    )


def normalize_ni_mode_or_auto(mode: str) -> Literal["mode-a", "mode-b", "auto"]:
    """Normalize mode string including ``"auto"``."""
    if not isinstance(mode, str):
        raise NonInferiorityError(
            f"NI mode must be a string, got {type(mode).__name__}"
        )
    cleaned = mode.strip().lower().replace("_", "-")
    if cleaned == "auto":
        return "auto"
    return normalize_ni_mode(cleaned)


class NonInferiorityResult(StrictModel):
    """Structured outcome from Mode-A or Mode-B non-inferiority evaluation."""

    mode: PruneNIMode
    passed: bool
    n_tasks: int = Field(ge=0)
    min_required_tasks: int = Field(ge=1)
    alpha: float = Field(gt=0.0, lt=1.0)
    alpha_effective: float = Field(gt=0.0, lt=1.0)
    num_controls: int = Field(default=1, ge=1)
    ni_margin: float = Field(gt=0.0, lt=1.0)
    delta_mean: float
    lcb: float
    p_value: float = Field(ge=0.0, le=1.0)
    backend: str
    replicates_per_task: int = Field(default=1, ge=1)
    tango_z: float | None = None
    tango_p_value: float | None = None
    exact_unconditional_p: float | None = None
    discordant_counts: tuple[int, int, int, int] | None = None
    student_t_lcb: float | None = None
    bootstrap_t_lcb: float | None = None
    empirical_bernstein_lcb: float | None = None
    sample_variance: float | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator(
        "n_tasks",
        "min_required_tasks",
        "num_controls",
        "replicates_per_task",
        mode="before",
    )
    @classmethod
    def _check_int_fields(cls, value: Any, info: Any) -> int:
        return _reject_bool_int(value, field_name=str(info.field_name))

    @field_validator(
        "alpha",
        "alpha_effective",
        "ni_margin",
        "delta_mean",
        "lcb",
        "p_value",
        mode="before",
    )
    @classmethod
    def _check_required_float_fields(cls, value: Any, info: Any) -> float:
        return _validate_finite_float(value, field_name=str(info.field_name))

    @field_validator(
        "tango_z",
        "tango_p_value",
        "exact_unconditional_p",
        "student_t_lcb",
        "bootstrap_t_lcb",
        "empirical_bernstein_lcb",
        "sample_variance",
        mode="before",
    )
    @classmethod
    def _check_optional_float_fields(cls, value: Any, info: Any) -> float | None:
        if value is None:
            return None
        return _validate_finite_float(value, field_name=str(info.field_name))

    @property
    def delta_hat(self) -> float:
        """Alias for ``delta_mean`` matching statistical notation."""
        return self.delta_mean

    @property
    def min_required_n(self) -> int:
        """Alias for ``min_required_tasks``."""
        return self.min_required_tasks

    @property
    def method(self) -> str:
        """Alias for ``backend``."""
        return self.backend


def _norm_cdf(z: float) -> float:
    """Standard normal CDF via ``math.erfc``."""
    return 0.5 * math.erfc(-z / _SQRT2)


def _norm_sf(z: float) -> float:
    """Standard normal survival function ``P(Z >= z)`` via ``math.erfc``."""
    return 0.5 * math.erfc(z / _SQRT2)


def _norm_ppf(p: float) -> float:
    """Standard normal quantile via monotonic 80-step bisection."""
    if p <= 0.5:
        lo, hi = -40.0, 0.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _norm_cdf(mid) < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    lo, hi = 0.0, 40.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for regularized incomplete beta ``I_x(a, b)``."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _BETACF_FPMIN:
        d = _BETACF_FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, _BETACF_MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _BETACF_FPMIN:
            d = _BETACF_FPMIN
        c = 1.0 + aa / c
        if abs(c) < _BETACF_FPMIN:
            c = _BETACF_FPMIN
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _BETACF_FPMIN:
            d = _BETACF_FPMIN
        c = 1.0 + aa / c
        if abs(c) < _BETACF_FPMIN:
            c = _BETACF_FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= _BETACF_EPS:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Compute regularized incomplete beta function ``I_x(a, b)`` in pure Python."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt) if log_bt > -745.0 else 0.0
    if x < (a + 1.0) / (a + b + 2.0):
        return min(1.0, max(0.0, bt * _betacf(a, b, x) / a))
    return min(1.0, max(0.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def _student_t_sf(t_stat: float, df: int) -> float:
    """Upper-tail survival probability ``P(T_df >= t_stat)``."""
    if df < 1:
        raise NonInferiorityError(f"Student-t degrees of freedom must be >= 1, got {df}")
    if t_stat == 0.0:
        return 0.5
    x = df / (df + t_stat * t_stat)
    half_tail = 0.5 * _betainc(0.5 * df, 0.5, x)
    if t_stat > 0.0:
        return half_tail
    return 1.0 - half_tail


def _student_t_ppf(p: float, df: int) -> float:
    """Exact Student-t quantile ``t_{p, df}`` via bracket search + 80-step bisection."""
    if not (0.0 < p < 1.0):
        raise NonInferiorityError(f"Quantile probability must lie in (0, 1), got {p!r}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -_student_t_ppf(1.0 - p, df)
    target_sf = 1.0 - p
    lo = 0.0
    hi = 1.0
    while _student_t_sf(hi, df) > target_sf:
        lo = hi
        hi *= 2.0
        if hi > 1e12:
            break
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _student_t_sf(mid, df) > target_sf:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mode_a_preflight_min_n(
    alpha: float = DEFAULT_NI_ALPHA,
    num_controls: int = 1,
    ni_margin: float = DEFAULT_NI_MARGIN,
) -> int:
    """Compute the hard Mode-A binary non-inferiority minimum validation task floor.

    Implements
    :math:`N_{\\min} = \\lceil \\ln(\\alpha / M) / \\ln(1 - \\delta_{\\text{NI}}) \\rceil`
    with a ``1e-12`` exact-power rounding guard so exact integer powers such as
    ``alpha = (1 - 0.1)**4`` return ``4`` rather than rounding up to ``5``.

    Args:
        alpha: Family-wise one-sided significance level in ``(0, 1)``.
        num_controls: Multiplicity control count :math:`M \\ge 1` (Bonferroni).
        ni_margin: Non-inferiority margin :math:`\\delta_{\\text{NI}} \\in (0, 1)`.

    Returns:
        Minimum number of paired validation tasks required before Mode-A testing.

    Raises:
        NonInferiorityError: If arguments are non-finite, boolean, or out of range.
    """
    _, clean_margin, _, alpha_eff = _validate_alpha_margin(
        alpha=alpha,
        ni_margin=ni_margin,
        num_controls=num_controls,
    )
    raw = math.log(alpha_eff) / math.log1p(-clean_margin)
    nearest = round(raw)
    if math.isclose(raw, nearest, rel_tol=0.0, abs_tol=_EXACT_POWER_ABS_TOL):
        return max(1, int(nearest))
    return max(1, math.ceil(raw))


def _coerce_binary_outcome(value: Any, *, label: str) -> int:
    """Validate a binary pass/fail outcome (``bool``, ``0/1`` int, or ``0.0/1.0`` float)."""
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, int):
        if value in (0, 1):
            return value
        raise NonInferiorityError(
            f"Mode-A binary outcome for {label} must be 0 or 1, got {value!r}"
        )
    if isinstance(value, float):
        if not math.isfinite(value):
            raise NonInferiorityError(
                f"Mode-A binary outcome for {label} must be finite, got {value!r}"
            )
        if value == 0.0:
            return 0
        if value == 1.0:
            return 1
        raise NonInferiorityError(
            f"Mode-A binary outcome for {label} must be binary (0 or 1), got {value!r}"
        )
    raise NonInferiorityError(
        f"Mode-A binary outcome for {label} must be bool or 0/1, got {type(value).__name__}"
    )


def _align_binary_arms(
    baseline_outcomes: Sequence[bool | int | float] | Mapping[str, bool | int | float],
    candidate_outcomes: Sequence[bool | int | float] | Mapping[str, bool | int | float],
) -> tuple[list[int], list[int]]:
    """Align paired binary baseline and candidate outcomes by task ID or position."""
    if isinstance(baseline_outcomes, Mapping) != isinstance(candidate_outcomes, Mapping):
        raise NonInferiorityError(
            "baseline_outcomes and candidate_outcomes must both be Mappings or both be Sequences"
        )
    if isinstance(baseline_outcomes, Mapping):
        assert isinstance(candidate_outcomes, Mapping)
        base_keys = set(baseline_outcomes.keys())
        cand_keys = set(candidate_outcomes.keys())
        if base_keys != cand_keys:
            raise NonInferiorityError(
                "baseline_outcomes and candidate_outcomes task keys must match exactly"
            )
        ordered_keys = sorted(base_keys)
        base_vals = [
            _coerce_binary_outcome(baseline_outcomes[k], label=f"baseline[{k!r}]")
            for k in ordered_keys
        ]
        cand_vals = [
            _coerce_binary_outcome(candidate_outcomes[k], label=f"candidate[{k!r}]")
            for k in ordered_keys
        ]
        return base_vals, cand_vals

    if isinstance(baseline_outcomes, (str, bytes, bytearray)) or isinstance(
        candidate_outcomes, (str, bytes, bytearray)
    ):
        raise NonInferiorityError("Outcomes cannot be string or bytes objects")
    if not isinstance(baseline_outcomes, Sequence) or not isinstance(
        candidate_outcomes, Sequence
    ):
        raise NonInferiorityError("Outcomes must be Sequences or Mappings")
    if len(baseline_outcomes) != len(candidate_outcomes):
        raise NonInferiorityError(
            f"Paired outcome lengths must match: baseline={len(baseline_outcomes)}, "
            f"candidate={len(candidate_outcomes)}"
        )
    base_vals = [
        _coerce_binary_outcome(val, label=f"baseline[{idx}]")
        for idx, val in enumerate(baseline_outcomes)
    ]
    cand_vals = [
        _coerce_binary_outcome(val, label=f"candidate[{idx}]")
        for idx, val in enumerate(candidate_outcomes)
    ]
    return base_vals, cand_vals


def _tango_constrained_mle_q(n10: int, n01: int, n: int, delta: float) -> float:
    """Solve Tango (1998) constrained quadratic MLE for nuisance ``q = p_10`` under H0."""
    q_upper = 0.5 * (1.0 - delta)
    if n10 == 0 and n01 == 0:
        return 0.0
    if n10 + n01 == n:
        return max(0.0, q_upper)
    a_coef = 2.0 * n
    b_coef = (2.0 * n + n10 - n01) * delta - float(n10 + n01)
    c_coef = -float(n10) * delta * (1.0 - delta)
    disc = max(0.0, b_coef * b_coef - 4.0 * a_coef * c_coef)
    q_hat = (-b_coef + math.sqrt(disc)) / (2.0 * a_coef)
    return min(max(0.0, q_hat), max(0.0, q_upper))


def _tango_z_stat(n10: int, n01: int, n: int, delta: float) -> tuple[float, float]:
    """Compute Tango (1998) asymptotic score Z statistic and constrained MLE ``q_tilde``."""
    q_tilde = _tango_constrained_mle_q(n10, n01, n, delta)
    denom_inner = n * (2.0 * q_tilde + delta * (1.0 - delta))
    if denom_inner <= 0.0:
        # Degenerate boundary case only possible when delta -> 0 or 1; guard smoothly.
        num = float(n10 - n01) + n * delta
        return (0.0 if num == 0.0 else (math.copysign(40.0, num))), q_tilde
    z_stat = (float(n10 - n01) + n * delta) / math.sqrt(denom_inner)
    return z_stat, q_tilde


def _tango_score_lcb(
    n10: int,
    n01: int,
    n: int,
    *,
    alpha_eff: float,
    delta_hat: float,
) -> float:
    """Compute one-sided Tango (1998) score LCB on ``Delta = p_cand - p_base``."""
    z_crit = _norm_ppf(1.0 - alpha_eff)
    # Solve Z_Tango(n10, n01; n, -Delta_L) = z_crit <=> margin = -Delta_L in (0, 1).
    # For Delta_L in (-1, delta_hat], Z is strictly decreasing in Delta_L.
    lo = -1.0 + 1e-12
    hi = min(1.0 - 1e-12, delta_hat)
    if hi <= lo:
        return lo
    z_hi, _ = _tango_z_stat(n10, n01, n, -hi)
    if z_hi >= z_crit:
        return hi
    z_lo, _ = _tango_z_stat(n10, n01, n, -lo)
    if z_lo < z_crit:
        return lo
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        z_mid, _ = _tango_z_stat(n10, n01, n, -mid)
        if z_mid >= z_crit:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _ttc_tail_prob_for_qex(
    q_ex: float,
    *,
    n: int,
    delta: float,
    x_min_by_y: list[int],
    lgamma_table: list[float],
) -> float:
    """Evaluate exact Tang-Tang-Chan (2003) trinomial tail probability in O(N)."""
    p10 = 0.5 * q_ex
    p01 = p10 + delta
    if p01 >= 1.0:
        # Entire mass concentrated on y = N, x = 0.
        return 1.0 if x_min_by_y[n] <= 0 else 0.0

    log_n_fact = lgamma_table[n]
    total = 0.0
    if p01 <= 0.0:
        # Mass at y = 0 only; Binomial(n, p10) for X >= x_min[0].
        x_req = x_min_by_y[0]
        if x_req <= 0:
            return 1.0
        if x_req > n or p10 <= 0.0:
            return 0.0
        return _betainc(float(x_req), float(n - x_req + 1), p10)

    log_p01 = math.log(p01)
    log_1_minus_p01 = math.log1p(-p01)
    r = p10 / (1.0 - p01)
    r = min(1.0, max(0.0, r))

    for y in range(n + 1):
        x_req = x_min_by_y[y]
        rem = n - y
        if x_req > rem:
            continue
        log_py = (
            log_n_fact
            - lgamma_table[y]
            - lgamma_table[rem]
            + y * log_p01
            + rem * log_1_minus_p01
        )
        if log_py < _LOG_TAIL_PRUNE:
            continue
        py = math.exp(log_py)
        if x_req <= 0:
            cond = 1.0
        elif r <= 0.0:
            cond = 0.0
        elif r >= 1.0:
            cond = 1.0
        else:
            cond = _betainc(float(x_req), float(rem - x_req + 1), r)
        total += py * cond
    return min(1.0, max(0.0, total))


def _ttc_exact_unconditional_p(
    n10: int,
    n01: int,
    n: int,
    delta: float,
    *,
    q_mle: float,
    z_obs: float,
) -> tuple[float, float]:
    """Compute Tang-Tang-Chan (2003) exact unconditional paired NI p-value.

    Returns ``(p_exact, maximizing_q_ex)``.
    """
    # Step 1: Precompute lgamma(0..N) and binary-search minimal x_min[y] in tail set Omega.
    lgamma_table = [math.lgamma(k + 1) for k in range(n + 1)]
    threshold = z_obs - 1e-12
    x_min_by_y: list[int] = [n + 1] * (n + 1)
    for y in range(n + 1):
        rem = n - y
        z_max, _ = _tango_z_stat(rem, y, n, delta)
        if z_max < threshold:
            x_min_by_y[y] = rem + 1
            continue
        lo, hi = 0, rem
        while lo < hi:
            mid = (lo + hi) // 2
            z_mid, _ = _tango_z_stat(mid, y, n, delta)
            if z_mid >= threshold:
                hi = mid
            else:
                lo = mid + 1
        x_min_by_y[y] = lo

    # Step 2: Evaluate dense uniform + near-zero and near-q_ex_max log/1/N grid over [0, 1 - delta].
    q_ex_max = max(0.0, 1.0 - delta)
    if q_ex_max == 0.0:
        p_val = _ttc_tail_prob_for_qex(
            0.0, n=n, delta=delta, x_min_by_y=x_min_by_y, lgamma_table=lgamma_table
        )
        return p_val, 0.0

    log_near_zero = (q_ex_max * (10.0 ** (-k / 4.0)) for k in range(1, 25))
    small_fracs = (min(q_ex_max, float(j) / float(n)) for j in range(1, min(11, n + 1)))
    log_near_max = (q_ex_max * (1.0 - 10.0 ** (-k / 4.0)) for k in range(1, 17))
    max_fracs = (max(0.0, q_ex_max - float(j) / float(n)) for j in range(1, min(11, n + 1)))
    grid_points = sorted(
        {
            *(q_ex_max * (idx / 100.0) for idx in range(101)),
            *log_near_zero,
            *small_fracs,
            *log_near_max,
            *max_fracs,
            q_ex_max,
            min(q_ex_max, max(0.0, q_mle)),
            min(q_ex_max, max(0.0, 2.0 * q_mle)),
        }
    )
    evals: list[tuple[float, float]] = [
        (
            q_val,
            _ttc_tail_prob_for_qex(
                q_val, n=n, delta=delta, x_min_by_y=x_min_by_y, lgamma_table=lgamma_table
            ),
        )
        for q_val in grid_points
    ]

    # Step 3: Golden-section maximization around top-5 grid peaks for exact global supremum.
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    ranked_indices = sorted(range(len(evals)), key=lambda i: evals[i][1], reverse=True)[:5]
    best_q, best_p = max(evals, key=lambda pair: pair[1])

    for idx in ranked_indices:
        a = evals[max(0, idx - 1)][0]
        b = evals[min(len(evals) - 1, idx + 1)][0]
        if b - a <= 1e-14:
            continue
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        fc = _ttc_tail_prob_for_qex(
            c, n=n, delta=delta, x_min_by_y=x_min_by_y, lgamma_table=lgamma_table
        )
        fd = _ttc_tail_prob_for_qex(
            d, n=n, delta=delta, x_min_by_y=x_min_by_y, lgamma_table=lgamma_table
        )
        for _ in range(35):
            if fc < fd:
                a = c
                c = d
                fc = fd
                d = a + phi * (b - a)
                fd = _ttc_tail_prob_for_qex(
                    d, n=n, delta=delta, x_min_by_y=x_min_by_y, lgamma_table=lgamma_table
                )
            else:
                b = d
                d = c
                fd = fc
                c = b - phi * (b - a)
                fc = _ttc_tail_prob_for_qex(
                    c, n=n, delta=delta, x_min_by_y=x_min_by_y, lgamma_table=lgamma_table
                )
        q_mid = 0.5 * (a + b)
        p_mid = _ttc_tail_prob_for_qex(
            q_mid, n=n, delta=delta, x_min_by_y=x_min_by_y, lgamma_table=lgamma_table
        )
        if p_mid > best_p:
            best_p = p_mid
            best_q = q_mid
        if fc > best_p:
            best_p = fc
            best_q = c
        if fd > best_p:
            best_p = fd
            best_q = d

    return min(1.0, max(0.0, best_p)), best_q


def evaluate_mode_a_noninferiority(
    baseline_outcomes: Sequence[bool | int | float] | Mapping[str, bool | int | float],
    candidate_outcomes: Sequence[bool | int | float] | Mapping[str, bool | int | float],
    *,
    ni_margin: float = DEFAULT_NI_MARGIN,
    alpha: float = DEFAULT_NI_ALPHA,
    num_controls: int = 1,
) -> NonInferiorityResult:
    """Evaluate Mode-A binary paired non-inferiority (Tango 1998 + Tang-Tang-Chan 2003).

    Enforces the preflight sample floor :func:`mode_a_preflight_min_n` BEFORE test
    evaluation, raising :class:`PreflightFloorError` (Exit 2) on underpowered splits.

    Paired ``2 x 2`` counts follow unambiguous convention:
    ``n11 = #(cand=1, base=1)``, ``n10 = #(cand=1, base=0)``,
    ``n01 = #(cand=0, base=1)``, ``n00 = #(cand=0, base=0)``, so
    :math:`\\hat{\\Delta} = p_{\\text{cand}} - p_{\\text{base}} = (n_{10} - n_{01}) / N`.

    Args:
        baseline_outcomes: Paired binary baseline pass/fail outcomes.
        candidate_outcomes: Paired binary candidate pass/fail outcomes.
        ni_margin: Non-inferiority margin :math:`\\delta_{\\text{NI}} \\in (0, 1)`.
        alpha: Family-wise one-sided significance level in ``(0, 1)``.
        num_controls: Multiplicity control count :math:`M \\ge 1` (Bonferroni).

    Returns:
        :class:`NonInferiorityResult` with Tango score statistics, exact TTC p-value,
        paired ``(n11, n10, n01, n00)`` counts, and pass/fail verdict.

    Raises:
        NonInferiorityError: On malformed, mismatched, or non-binary outcomes.
        PreflightFloorError: When ``N < mode_a_preflight_min_n(...)``.
    """
    # Step 1: Validate parameters, align binary arms, and enforce preflight power floor.
    clean_alpha, clean_margin, clean_controls, alpha_eff = _validate_alpha_margin(
        alpha=alpha,
        ni_margin=ni_margin,
        num_controls=num_controls,
    )
    base_vals, cand_vals = _align_binary_arms(baseline_outcomes, candidate_outcomes)
    n_tasks = len(base_vals)
    min_n = mode_a_preflight_min_n(
        alpha=clean_alpha,
        num_controls=clean_controls,
        ni_margin=clean_margin,
    )
    if n_tasks < min_n:
        raise PreflightFloorError(
            f"Mode-A preflight floor violated: N_val={n_tasks} < min_required={min_n} "
            f"(alpha={clean_alpha}, M={clean_controls}, ni_margin={clean_margin}). "
            "Use Mode-B continuous rewards or expand the validation split."
        )

    # Step 2: Tally paired 2 x 2 counts with n10 = cand pass & base fail.
    n11 = 0
    n10 = 0
    n01 = 0
    n00 = 0
    for b_val, c_val in zip(base_vals, cand_vals, strict=True):
        if c_val == 1 and b_val == 1:
            n11 += 1
        elif c_val == 1 and b_val == 0:
            n10 += 1
        elif c_val == 0 and b_val == 1:
            n01 += 1
        else:
            n00 += 1

    delta_mean = (n10 - n01) / float(n_tasks)

    # Step 3: Compute Tango (1998) asymptotic score Z, p-value, and one-sided score LCB.
    tango_z, q_mle = _tango_z_stat(n10, n01, n_tasks, clean_margin)
    tango_p = _norm_sf(tango_z)
    score_lcb = _tango_score_lcb(
        n10,
        n01,
        n_tasks,
        alpha_eff=alpha_eff,
        delta_hat=delta_mean,
    )

    # Step 4: Compute Tang-Tang-Chan (2003) exact unconditional paired NI p-value.
    exact_p, q_ex_star = _ttc_exact_unconditional_p(
        n10,
        n01,
        n_tasks,
        clean_margin,
        q_mle=q_mle,
        z_obs=tango_z,
    )
    passed = exact_p <= alpha_eff + 1e-12

    return NonInferiorityResult(
        mode="mode-a",
        passed=passed,
        n_tasks=n_tasks,
        min_required_tasks=min_n,
        alpha=clean_alpha,
        alpha_effective=alpha_eff,
        num_controls=clean_controls,
        ni_margin=clean_margin,
        delta_mean=0.0 if delta_mean == 0.0 else delta_mean,
        lcb=0.0 if score_lcb == 0.0 else score_lcb,
        p_value=exact_p,
        backend="tango_ttc_2003",
        replicates_per_task=1,
        tango_z=0.0 if tango_z == 0.0 else tango_z,
        tango_p_value=tango_p,
        exact_unconditional_p=exact_p,
        discordant_counts=(n11, n10, n01, n00),
        details={
            "q_mle": q_mle,
            "q_ex_sup": q_ex_star,
            "p_base": (n11 + n01) / float(n_tasks),
            "p_cand": (n11 + n10) / float(n_tasks),
            "tango_score_lcb": score_lcb,
        },
    )


def _validate_reward_scalar(value: Any, *, label: str) -> float:
    """Validate a continuous reward scalar as finite non-bool in ``[0.0, 1.0]``."""
    num = _validate_finite_float(value, field_name=label)
    if not (0.0 <= num <= 1.0):
        raise NonInferiorityError(
            f"Reward value for {label} must lie in [0.0, 1.0], got {num!r}"
        )
    return num


def aggregate_replicate_means(
    replicates_by_task: Mapping[str, Sequence[float]],
) -> dict[str, float]:
    """Average per-task replicate rewards into per-task means before Mode-B inference.

    Enforces uniform replicate count ``K >= 1`` across all tasks to prevent
    pseudoreplication and unbalanced weighting, rejecting ``bool``, ``NaN``/``Inf``,
    and out-of-``[0.0, 1.0]`` rewards.

    Args:
        replicates_by_task: Mapping ``task_id -> sequence of K reward scalars``.

    Returns:
        Ordered mapping ``task_id -> mean_reward`` sorted by ``task_id``.

    Raises:
        NonInferiorityError: On empty mapping, blank task IDs, empty or inconsistent
            replicate counts ``K``, booleans, non-finite values, or rewards outside ``[0, 1]``.
    """
    if not isinstance(replicates_by_task, Mapping):
        raise NonInferiorityError(
            f"replicates_by_task must be a Mapping, got {type(replicates_by_task).__name__}"
        )
    if not replicates_by_task:
        raise NonInferiorityError("replicates_by_task cannot be empty")

    expected_k: int | None = None
    means: dict[str, float] = {}
    for task_id in sorted(replicates_by_task.keys()):
        if not isinstance(task_id, str) or not task_id.strip():
            raise NonInferiorityError(
                f"Task ID must be a non-empty string, got {task_id!r}"
            )
        reps = replicates_by_task[task_id]
        if isinstance(reps, (str, bytes, bytearray)) or not isinstance(reps, Sequence):
            raise NonInferiorityError(
                f"Replicates for task {task_id!r} must be a sequence of floats, "
                f"got {type(reps).__name__}"
            )
        if not reps:
            raise NonInferiorityError(f"Replicate sequence for task {task_id!r} cannot be empty")
        if expected_k is None:
            expected_k = len(reps)
        elif len(reps) != expected_k:
            raise NonInferiorityError(
                f"Inconsistent replicate count K across tasks: expected K={expected_k}, "
                f"got K={len(reps)} for task {task_id!r}"
            )
        clean_reps = [
            _validate_reward_scalar(val, label=f"{task_id}[{idx}]")
            for idx, val in enumerate(reps)
        ]
        mean_val = math.fsum(clean_reps) / float(len(clean_reps))
        means[task_id] = 0.0 if mean_val == 0.0 else mean_val
    return means


def _coerce_arm_to_task_means(
    arm: Mapping[str, Sequence[float] | float] | Sequence[Sequence[float] | float],
    *,
    arm_name: str,
) -> tuple[list[str], list[float], int]:
    """Normalize a Mode-B arm (mapping or sequence of scalars/replicates) to task means."""
    if isinstance(arm, Mapping):
        if not arm:
            raise NonInferiorityError(f"{arm_name} cannot be empty")
        first_val = next(iter(arm.values()))
        is_seq = isinstance(first_val, Sequence) and not isinstance(
            first_val, (str, bytes, bytearray)
        )
        if is_seq:
            seq_map: dict[str, Sequence[float]] = {}
            for k, v in arm.items():
                if isinstance(v, (str, bytes, bytearray)) or not isinstance(v, Sequence):
                    raise NonInferiorityError(
                        f"{arm_name} mixes scalar and sequence replicate entries at {k!r}"
                    )
                seq_map[k] = v
            k_reps = len(next(iter(seq_map.values())))
            means_map = aggregate_replicate_means(seq_map)
            keys = list(means_map.keys())
            return keys, [means_map[k] for k in keys], k_reps

        # Scalar per-task means (K=1).
        keys_sorted = sorted(arm.keys())
        means_list: list[float] = []
        for task_id in keys_sorted:
            if not isinstance(task_id, str) or not task_id.strip():
                raise NonInferiorityError(
                    f"Task ID must be a non-empty string, got {task_id!r}"
                )
            val = arm[task_id]
            if isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)):
                raise NonInferiorityError(
                    f"{arm_name} mixes scalar and sequence replicate entries at {task_id!r}"
                )
            means_list.append(_validate_reward_scalar(val, label=f"{arm_name}[{task_id!r}]"))
        return keys_sorted, means_list, 1

    if isinstance(arm, (str, bytes, bytearray)) or not isinstance(arm, Sequence):
        raise NonInferiorityError(
            f"{arm_name} must be a Mapping or Sequence, got {type(arm).__name__}"
        )
    if not arm:
        raise NonInferiorityError(f"{arm_name} cannot be empty")

    # Convert sequence to indexed mapping and reuse validation.
    indexed_map = {f"__idx_{idx:06d}": val for idx, val in enumerate(arm)}
    return _coerce_arm_to_task_means(indexed_map, arm_name=arm_name)


def _studentized_bootstrap_t(
    deltas: Sequence[float],
    *,
    mean_d: float,
    se: float,
    ni_margin: float,
    alpha_eff: float,
    bootstrap_reps: int,
    seed: int,
) -> tuple[float, float]:
    """Compute deterministic Studentized bootstrap-t LCB and consistent p-value."""
    n = len(deltas)
    if se == 0.0:
        return mean_d, (0.0 if mean_d > -ni_margin else 1.0)
    rng = random.Random(seed)
    t_stars: list[float] = []
    for _ in range(bootstrap_reps):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        boot_mean = math.fsum(sample) / float(n)
        boot_var = math.fsum((x - boot_mean) ** 2 for x in sample) / float(n - 1)
        boot_se = math.sqrt(boot_var / float(n)) if boot_var > 0.0 else se
        t_stars.append((boot_mean - mean_d) / boot_se)
    t_stars.sort()
    # Align q_idx with boot_p = (1 + k_ge) / (B + 1) <= alpha_eff so passed <=> p_value <= alpha_eff
    # even when alpha_eff * (B + 1) is an integer or t_stars contains ties.
    max_k = math.floor(alpha_eff * float(bootstrap_reps + 1)) - 1
    while max_k >= 0 and float(1 + max_k) / float(bootstrap_reps + 1) > alpha_eff + 1e-15:
        max_k -= 1
    while float(1 + (max_k + 1)) / float(bootstrap_reps + 1) <= alpha_eff + 1e-15:
        max_k += 1
    q_idx = max(0, min(bootstrap_reps - 1, bootstrap_reps - 1 - max(0, max_k)))
    q_crit = t_stars[q_idx]
    lcb = mean_d - q_crit * se
    t_obs = (mean_d + ni_margin) / se
    k_ge = sum(1 for t_val in t_stars if t_val >= t_obs)
    boot_p = min(1.0, max(0.0, float(1 + k_ge) / float(bootstrap_reps + 1)))
    return lcb, boot_p


def _studentized_bootstrap_t_lcb(
    deltas: Sequence[float],
    *,
    mean_d: float,
    se: float,
    alpha_eff: float,
    bootstrap_reps: int,
    seed: int,
) -> float:
    """Compute deterministic Studentized bootstrap-t lower confidence bound."""
    lcb, _ = _studentized_bootstrap_t(
        deltas,
        mean_d=mean_d,
        se=se,
        ni_margin=0.0,
        alpha_eff=alpha_eff,
        bootstrap_reps=bootstrap_reps,
        seed=seed,
    )
    return lcb


def _empirical_bernstein_p_value(
    *,
    mean_d: float,
    var_d: float,
    n_tasks: int,
    ni_margin: float,
    reward_range: float,
) -> float:
    """Invert Maurer-Pontil (2009) Empirical-Bernstein LCB to a consistent p-value."""
    target = mean_d + ni_margin
    if target <= 0.0:
        return 1.0
    a = math.sqrt((2.0 * var_d) / float(n_tasks))
    b = (7.0 * reward_range) / (3.0 * float(n_tasks - 1))
    disc = max(0.0, a * a + 4.0 * b * target)
    sqrt_u = (-a + math.sqrt(disc)) / (2.0 * b)
    u = sqrt_u * sqrt_u
    return min(1.0, max(0.0, 2.0 * math.exp(-u)))


def evaluate_mode_b_noninferiority(
    baseline_replicates: (
        Mapping[str, Sequence[float] | float] | Sequence[Sequence[float] | float]
    ),
    candidate_replicates: (
        Mapping[str, Sequence[float] | float] | Sequence[Sequence[float] | float]
    ),
    *,
    ni_margin: float = DEFAULT_NI_MARGIN,
    alpha: float = DEFAULT_NI_ALPHA,
    num_controls: int = 1,
    small_n_method: ModeBSmallNMethod = "student-t",
    bootstrap_reps: int = 2000,
    seed: int = 42,
    reward_range: float = MODE_B_REWARD_RANGE,
    require_matching_k: bool = True,
) -> NonInferiorityResult:
    """Evaluate Mode-B continuous ``reward.json`` paired non-inferiority.

    Averages ``K`` replicates per task FIRST to prevent pseudoreplication, raises
    :class:`PreflightFloorError` (Exit 2) when :math:`N_{\\text{val}} < 8`, uses
    Paired Student-t and Studentized bootstrap-t for :math:`8 \\le N_{\\text{val}} < 200`,
    and switches exclusively to Maurer-Pontil (2009) Empirical-Bernstein for
    :math:`N_{\\text{val}} \\ge 200`.

    Args:
        baseline_replicates: Per-task baseline replicates (or task means).
        candidate_replicates: Per-task candidate replicates (or task means).
        ni_margin: Non-inferiority margin :math:`\\delta_{\\text{NI}} \\in (0, 1)`.
        alpha: Family-wise one-sided significance level in ``(0, 1)``.
        num_controls: Multiplicity control count :math:`M \\ge 1` (Bonferroni).
        small_n_method: Active LCB selector for ``8 <= N < 200``:
            ``"student-t"``, ``"bootstrap-t"``, or ``"conservative"`` (``min``).
        bootstrap_reps: Number of Studentized bootstrap-t resamples (default ``2000``).
        seed: Deterministic PRNG seed for Studentized bootstrap-t.
        reward_range: Paired delta range :math:`R = 2.0` for Maurer-Pontil EB.
        require_matching_k: Enforce identical replicate count ``K`` across both arms.

    Returns:
        :class:`NonInferiorityResult` containing task-averaged delta, regime LCBs,
        p-value, and pass/fail verdict.

    Raises:
        NonInferiorityError: On invalid inputs, inconsistent ``K``, or out-of-range rewards.
        PreflightFloorError: When ``N_val < 8``.
    """
    # Step 1: Validate parameters, aggregate replicate means per task, and enforce alignment.
    clean_alpha, clean_margin, clean_controls, alpha_eff = _validate_alpha_margin(
        alpha=alpha,
        ni_margin=ni_margin,
        num_controls=num_controls,
    )
    if small_n_method not in ("student-t", "bootstrap-t", "conservative"):
        raise NonInferiorityError(
            f"Unsupported small_n_method {small_n_method!r}; expected "
            "'student-t', 'bootstrap-t', or 'conservative'"
        )
    clean_boot_reps = _reject_bool_int(bootstrap_reps, field_name="bootstrap_reps")
    if clean_boot_reps < 100:
        raise NonInferiorityError(
            f"bootstrap_reps must be >= 100, got {clean_boot_reps!r}"
        )
    clean_seed = _reject_bool_int(seed, field_name="seed")
    clean_range = _validate_finite_float(reward_range, field_name="reward_range")
    if clean_range <= 0.0:
        raise NonInferiorityError(
            f"reward_range must be > 0, got {clean_range!r}"
        )

    if isinstance(baseline_replicates, Mapping) != isinstance(candidate_replicates, Mapping):
        raise NonInferiorityError(
            "baseline_replicates and candidate_replicates must both be Mappings or Sequences"
        )

    base_keys, base_means, k_base = _coerce_arm_to_task_means(
        baseline_replicates, arm_name="baseline_replicates"
    )
    cand_keys, cand_means, k_cand = _coerce_arm_to_task_means(
        candidate_replicates, arm_name="candidate_replicates"
    )
    if base_keys != cand_keys:
        raise NonInferiorityError(
            "baseline_replicates and candidate_replicates must cover identical task IDs/lengths"
        )
    if require_matching_k and k_base != k_cand:
        raise NonInferiorityError(
            f"Inconsistent replicate counts between arms: baseline K={k_base}, candidate K={k_cand}"
        )

    n_tasks = len(base_keys)
    if n_tasks < MODE_B_MIN_TASKS:
        raise PreflightFloorError(
            f"Mode-B preflight floor violated: N_val={n_tasks} < min_required={MODE_B_MIN_TASKS}. "
            "At least 8 paired tasks are required for continuous Mode-B non-inferiority."
        )
    if (
        n_tasks < MODE_B_EB_MIN_TASKS
        and small_n_method in ("bootstrap-t", "conservative")
        and 1.0 / float(clean_boot_reps + 1) > alpha_eff + 1e-15
    ):
        min_required_reps = max(100, math.ceil(1.0 / alpha_eff) - 1)
        while 1.0 / float(min_required_reps + 1) > alpha_eff + 1e-15:
            min_required_reps += 1
        raise NonInferiorityError(
            f"bootstrap_reps={clean_boot_reps} is too small to resolve "
            f"alpha_effective={alpha_eff:.6g} (minimum achievable p-value "
            f"1/(B+1)={1.0 / float(clean_boot_reps + 1):.6g} > alpha_effective); "
            f"increase bootstrap_reps to >= {min_required_reps}"
        )

    # Step 2: Compute paired task-level deltas d_i = mean_cand_i - mean_base_i and sample moments.
    deltas = [c - b for b, c in zip(base_means, cand_means, strict=True)]
    mean_d = math.fsum(deltas) / float(n_tasks)
    var_d = math.fsum((d - mean_d) ** 2 for d in deltas) / float(n_tasks - 1)
    se = math.sqrt(var_d / float(n_tasks))

    # Step 3: Select statistical regime by N_val (8 <= N < 200 vs N >= 200).
    if n_tasks < MODE_B_EB_MIN_TASKS:
        df = n_tasks - 1
        t_crit = _student_t_ppf(1.0 - alpha_eff, df)
        student_t_lcb = mean_d - t_crit * se
        if se == 0.0:
            student_t_p = 0.0 if mean_d > -clean_margin else 1.0
        else:
            t_obs = (mean_d + clean_margin) / se
            student_t_p = _student_t_sf(t_obs, df)

        boot_t_lcb, boot_p = _studentized_bootstrap_t(
            deltas,
            mean_d=mean_d,
            se=se,
            ni_margin=clean_margin,
            alpha_eff=alpha_eff,
            bootstrap_reps=clean_boot_reps,
            seed=clean_seed,
        )

        if small_n_method == "student-t":
            active_lcb = student_t_lcb
            backend = "student_t"
            p_value = student_t_p
        elif small_n_method == "bootstrap-t":
            active_lcb = boot_t_lcb
            backend = "bootstrap_t"
            p_value = boot_p
        else:
            active_lcb = min(student_t_lcb, boot_t_lcb)
            backend = "student_t+bootstrap_t"
            p_value = max(student_t_p, boot_p)

        passed = active_lcb > -clean_margin
        return NonInferiorityResult(
            mode="mode-b",
            passed=passed,
            n_tasks=n_tasks,
            min_required_tasks=MODE_B_MIN_TASKS,
            alpha=clean_alpha,
            alpha_effective=alpha_eff,
            num_controls=clean_controls,
            ni_margin=clean_margin,
            delta_mean=0.0 if mean_d == 0.0 else mean_d,
            lcb=0.0 if active_lcb == 0.0 else active_lcb,
            p_value=p_value,
            backend=backend,
            replicates_per_task=k_cand,
            student_t_lcb=0.0 if student_t_lcb == 0.0 else student_t_lcb,
            bootstrap_t_lcb=0.0 if boot_t_lcb == 0.0 else boot_t_lcb,
            empirical_bernstein_lcb=None,
            sample_variance=var_d,
            details={
                "se": se,
                "t_crit": t_crit,
                "df": df,
                "small_n_method": small_n_method,
            },
        )

    # Step 4: N_val >= 200 -> Maurer-Pontil (2009) Empirical-Bernstein LCB (R = 2.0).
    log_term = math.log(2.0 / alpha_eff)
    eb_margin = math.sqrt((2.0 * var_d * log_term) / float(n_tasks)) + (
        7.0 * clean_range * log_term
    ) / (3.0 * float(n_tasks - 1))
    eb_lcb = mean_d - eb_margin
    eb_p = _empirical_bernstein_p_value(
        mean_d=mean_d,
        var_d=var_d,
        n_tasks=n_tasks,
        ni_margin=clean_margin,
        reward_range=clean_range,
    )
    passed = eb_lcb > -clean_margin

    return NonInferiorityResult(
        mode="mode-b",
        passed=passed,
        n_tasks=n_tasks,
        min_required_tasks=MODE_B_MIN_TASKS,
        alpha=clean_alpha,
        alpha_effective=alpha_eff,
        num_controls=clean_controls,
        ni_margin=clean_margin,
        delta_mean=0.0 if mean_d == 0.0 else mean_d,
        lcb=0.0 if eb_lcb == 0.0 else eb_lcb,
        p_value=eb_p,
        backend="empirical_bernstein",
        replicates_per_task=k_cand,
        student_t_lcb=None,
        bootstrap_t_lcb=None,
        empirical_bernstein_lcb=0.0 if eb_lcb == 0.0 else eb_lcb,
        sample_variance=var_d,
        details={
            "se": se,
            "eb_margin": eb_margin,
            "reward_range": clean_range,
        },
    )


def _detect_auto_mode(
    baseline: Mapping[str, Any] | Sequence[Any],
    candidate: Mapping[str, Any] | Sequence[Any],
) -> PruneNIMode:
    """Detect Mode-B when K > 1 or any non-binary fractional value in (0, 1) is present."""
    for arm in (baseline, candidate):
        values = arm.values() if isinstance(arm, Mapping) else arm
        for entry in values:
            if isinstance(entry, Sequence) and not isinstance(entry, (str, bytes, bytearray)):
                if len(entry) != 1:
                    return "mode-b"
                inner = entry[0]
                if (
                    isinstance(inner, (int, float))
                    and not isinstance(inner, bool)
                    and math.isfinite(float(inner))
                    and float(inner) not in (0.0, 1.0)
                ):
                    return "mode-b"
            elif (
                isinstance(entry, (int, float))
                and not isinstance(entry, bool)
                and math.isfinite(float(entry))
                and float(entry) not in (0.0, 1.0)
            ):
                return "mode-b"
    return "mode-a"


def evaluate_noninferiority(
    baseline: Mapping[str, Sequence[float] | float] | Sequence[bool | int | float],
    candidate: Mapping[str, Sequence[float] | float] | Sequence[bool | int | float],
    *,
    mode: str = "auto",
    ni_margin: float = DEFAULT_NI_MARGIN,
    alpha: float = DEFAULT_NI_ALPHA,
    num_controls: int = 1,
    small_n_method: ModeBSmallNMethod = "student-t",
    bootstrap_reps: int = 2000,
    seed: int = 42,
    reward_range: float = MODE_B_REWARD_RANGE,
) -> NonInferiorityResult:
    """Unified dispatcher for Mode-A binary, Mode-B continuous, or ``"auto"`` NI testing.

    Args:
        baseline: Baseline outcomes (binary for Mode-A or continuous/replicates for Mode-B).
        candidate: Candidate outcomes matching ``baseline``.
        mode: ``"mode-a"``/``"mode_a"``, ``"mode-b"``/``"mode_b"``, or ``"auto"``.
        ni_margin: Non-inferiority margin :math:`\\delta_{\\text{NI}} \\in (0, 1)`.
        alpha: Family-wise one-sided significance level in ``(0, 1)``.
        num_controls: Multiplicity control count :math:`M \\ge 1` (Bonferroni).
        small_n_method: Mode-B small-N LCB selector (``8 <= N < 200``).
        bootstrap_reps: Studentized bootstrap-t resamples for Mode-B.
        seed: Deterministic PRNG seed for Studentized bootstrap-t.
        reward_range: Paired delta range ``R`` for Maurer-Pontil EB (``N >= 200``).

    Returns:
        :class:`NonInferiorityResult` from the selected Mode-A or Mode-B backend.
    """
    resolved_mode = normalize_ni_mode_or_auto(mode)
    if resolved_mode == "auto":
        if not isinstance(baseline, (Mapping, Sequence)) or isinstance(
            baseline, (str, bytes, bytearray)
        ):
            raise NonInferiorityError(
                f"baseline must be a Mapping or Sequence, got {type(baseline).__name__}"
            )
        if not isinstance(candidate, (Mapping, Sequence)) or isinstance(
            candidate, (str, bytes, bytearray)
        ):
            raise NonInferiorityError(
                f"candidate must be a Mapping or Sequence, got {type(candidate).__name__}"
            )
        resolved_mode = _detect_auto_mode(baseline, candidate)

    if resolved_mode == "mode-a":
        # Unwrap length-1 replicate sequences cleanly if Mode-A is explicitly requested or inferred.
        def _unwrap_singletons(
            arm: Mapping[str, Any] | Sequence[Any],
        ) -> dict[str, Any] | list[Any]:
            if isinstance(arm, Mapping):
                out: dict[str, Any] = {}
                for k, v in arm.items():
                    if isinstance(v, Sequence) and not isinstance(v, (str, bytes, bytearray)):
                        if len(v) != 1:
                            raise NonInferiorityError(
                                f"Mode-A requires scalar binary outcomes (K=1), got K={len(v)} "
                                f"for task {k!r}"
                            )
                        out[k] = v[0]
                    else:
                        out[k] = v
                return out
            out_list: list[Any] = []
            for idx, v in enumerate(arm):
                if isinstance(v, Sequence) and not isinstance(v, (str, bytes, bytearray)):
                    if len(v) != 1:
                        raise NonInferiorityError(
                            f"Mode-A requires scalar binary outcomes (K=1), got K={len(v)} "
                            f"at index {idx}"
                        )
                    out_list.append(v[0])
                else:
                    out_list.append(v)
            return out_list

        return evaluate_mode_a_noninferiority(
            _unwrap_singletons(baseline),
            _unwrap_singletons(candidate),
            ni_margin=ni_margin,
            alpha=alpha,
            num_controls=num_controls,
        )

    return evaluate_mode_b_noninferiority(
        baseline,
        candidate,
        ni_margin=ni_margin,
        alpha=alpha,
        num_controls=num_controls,
        small_n_method=small_n_method,
        bootstrap_reps=bootstrap_reps,
        seed=seed,
        reward_range=reward_range,
    )
