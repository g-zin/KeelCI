"""Anytime-valid Paired ONS Betting, Vovk-Wang composite, and Dual-Anchor gate."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import Field, field_validator

from keelci.core.atif import DuckDBTrajectoryStore
from keelci.manifest.schema import StrictModel
from keelci.stats.fingerprint import TrialFingerprint, compute_clamped_log_cost_ratio

# Waudby-Smith & Ramdas (2024) Algorithm 1 ONS learning rate: 2 / (2 - ln(3)) ~= 2.21880.
ONS_ETA: float = 2.0 / (2.0 - math.log(3.0))
ONS_LAMBDA_MAX: float = 1.5
DEFAULT_THRESHOLD: float = 20.0
BONFERRONI_THRESHOLD: float = 40.0
VW_WEIGHTS: tuple[float, float, float] = (0.60, 0.25, 0.15)
DualAnchorMode = Literal["vovk-wang", "bonferroni"]

_LOG_4: float = math.log(4.0)
_LOG_WEALTH_BOUND: float = 700.0
_MAX_FINITE_WEALTH: float = math.exp(_LOG_WEALTH_BOUND)
_MIN_FINITE_WEALTH: float = math.exp(-_LOG_WEALTH_BOUND)


def _reject_bool_int(value: Any) -> Any:
    """Reject boolean values passed to integer fields before Pydantic coercion."""
    if isinstance(value, bool):
        raise ValueError("Boolean value is not allowed for integer field")
    return value


def _validate_finite_float(value: Any, *, field_name: str = "value") -> float:
    """Validate a scalar as a finite non-boolean float and normalize ``-0.0``."""
    if isinstance(value, bool):
        raise ValueError(f"Boolean value is not allowed for float field '{field_name}'")
    if not isinstance(value, (int, float)):
        raise ValueError(
            f"Expected numeric value for '{field_name}', got {type(value).__name__}"
        )
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"Float value for '{field_name}' overflows IEEE-754 range: {value!r}"
        ) from exc
    if not math.isfinite(num):
        raise ValueError(f"Float value for '{field_name}' must be finite, got {value!r}")
    return 0.0 if num == 0.0 else num


def _validate_unit_interval(value: Any, *, field_name: str) -> float:
    """Validate a finite non-boolean scalar lies inside ``[0.0, 1.0]``."""
    num = _validate_finite_float(value, field_name=field_name)
    if num < 0.0 or num > 1.0:
        raise ValueError(f"Field '{field_name}' must be in [0.0, 1.0], got {num!r}")
    return num


def _validate_non_empty_str(value: Any, *, field_name: str) -> str:
    """Validate an identifier string is non-empty after stripping whitespace."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Field '{field_name}' must be a non-empty string")
    return value


def _validate_weights(weights: tuple[float, float, float]) -> tuple[float, float, float]:
    """Validate Vovk-Wang composite weights are three non-negative floats summing to 1."""
    if len(weights) != 3:
        raise ValueError(f"weights must contain exactly 3 elements, got {len(weights)}")
    validated = (
        _validate_finite_float(weights[0], field_name="weights[0]"),
        _validate_finite_float(weights[1], field_name="weights[1]"),
        _validate_finite_float(weights[2], field_name="weights[2]"),
    )
    if any(w < 0.0 for w in validated):
        raise ValueError(f"weights must be non-negative, got {validated!r}")
    if not math.isclose(sum(validated), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"weights must sum to 1.0, got {sum(validated)!r}")
    return validated


def _clamp_finite_wealth(log_wealth: float) -> float:
    """Exponentiate unbounded log-wealth safely inside finite IEEE-754 ``DOUBLE`` range."""
    bounded_log = min(_LOG_WEALTH_BOUND, max(-_LOG_WEALTH_BOUND, log_wealth))
    return math.exp(bounded_log)


def map_z_pass(y_cand: float, y_base: float) -> float:
    """Map paired pass/reward outcomes ``[0, 1]`` into ``Z_pass in [0, 1]``.

    Under the null (``y_cand == y_base``), ``Z_pass = 0.5``. Candidate regressions
    yield ``Z_pass < 0.5`` (down to ``0.0``), while improvements yield ``Z_pass > 0.5``.

    Args:
        y_cand: Candidate pass outcome or reward in ``[0.0, 1.0]``.
        y_base: Baseline pass outcome or reward in ``[0.0, 1.0]``.

    Returns:
        Bounded score ``Z_pass`` in ``[0.0, 1.0]``.

    Raises:
        ValueError: If either input is boolean, non-finite, or outside ``[0.0, 1.0]``.
    """
    # Step 1: Validate both outcomes lie strictly within [0.0, 1.0].
    cand = _validate_unit_interval(y_cand, field_name="y_cand")
    base = _validate_unit_interval(y_base, field_name="y_base")

    # Step 2: Preserve exact 0.5 on ties to prevent floating-point drift.
    if cand == base:
        return 0.5

    # Step 3: Map difference linearly onto [0.0, 1.0] and normalize -0.0.
    z_val = min(1.0, max(0.0, 0.5 * (1.0 + (cand - base))))
    return 0.0 if z_val == 0.0 else z_val


def map_z_cost(cost_cand: float, cost_base: float, eps: float = 1e-6) -> float:
    """Map paired trial USD costs into ``Z_cost in [0, 1]`` via clamped log-cost ratio.

    Delegates ratio computation to :func:`compute_clamped_log_cost_ratio` so
    ``cost_cand == cost_base`` yields ``0.5``, ``>= 4x`` candidate cost spikes
    saturate at ``0.0``, and ``<= 0.25x`` cost drops saturate at ``1.0``.

    Args:
        cost_cand: Candidate trial USD cost (finite, ``>= 0.0``).
        cost_base: Baseline trial USD cost (finite, ``>= 0.0``).
        eps: Positive smoothing constant preventing division by zero (default ``1e-6``).

    Returns:
        Bounded score ``Z_cost`` in ``[0.0, 1.0]``.

    Raises:
        ValueError: If inputs are boolean, non-finite, negative, or ``eps <= 0.0``.
    """
    # Step 1: Compute symmetrically clamped log-cost ratio in [-ln 4, +ln 4].
    r_cost = compute_clamped_log_cost_ratio(cost_cand, cost_base, eps=eps)

    # Step 2: Preserve exact 0.5 on equal costs.
    if r_cost == 0.0:
        return 0.5

    # Step 3: Invert sign so higher candidate cost produces Z_cost < 0.5.
    z_val = min(1.0, max(0.0, 0.5 * (1.0 - (r_cost / _LOG_4))))
    return 0.0 if z_val == 0.0 else z_val


def map_z_crr(crr_cand: float, crr_base: float) -> float:
    """Map paired Constraint Retention Ratios ``[0, 1]`` into ``Z_crr in [0, 1]``.

    Args:
        crr_cand: Candidate Constraint Retention Ratio in ``[0.0, 1.0]``.
        crr_base: Baseline Constraint Retention Ratio in ``[0.0, 1.0]``.

    Returns:
        Bounded score ``Z_crr`` in ``[0.0, 1.0]`` (``0.5`` on ties, ``< 0.5`` on rot).

    Raises:
        ValueError: If either input is boolean, non-finite, or outside ``[0.0, 1.0]``.
    """
    # Step 1: Validate both retention ratios lie strictly within [0.0, 1.0].
    cand = _validate_unit_interval(crr_cand, field_name="crr_cand")
    base = _validate_unit_interval(crr_base, field_name="crr_base")

    # Step 2: Preserve exact 0.5 on ties.
    if cand == base:
        return 0.5

    # Step 3: Map difference linearly onto [0.0, 1.0] and normalize -0.0.
    z_val = min(1.0, max(0.0, 0.5 * (1.0 + (cand - base))))
    return 0.0 if z_val == 0.0 else z_val


def compute_anytime_p_value(e_value: float) -> float:
    """Convert an e-value into its anytime-valid p-value bound ``min(1.0, 1.0 / E)``.

    Args:
        e_value: Non-negative finite e-value.

    Returns:
        Valid anytime p-value in ``(0.0, 1.0]``.

    Raises:
        ValueError: If ``e_value`` is boolean, non-finite, or negative.
    """
    val = _validate_finite_float(e_value, field_name="e_value")
    if val < 0.0:
        raise ValueError(f"e_value must be >= 0.0, got {val!r}")
    if val <= 1.0:
        return 1.0
    return min(1.0, 1.0 / val)


def compute_vovk_wang_composite(
    e_pass: float,
    e_cost: float,
    e_crr: float,
    weights: tuple[float, float, float] = VW_WEIGHTS,
) -> float:
    """Compute the Vovk-Wang arithmetic composite e-value across dependent metrics.

    Arithmetic averaging preserves validity as an e-value under arbitrary
    dependence across pass rate, cost ratio, and constraint retention streams.

    Args:
        e_pass: Pass-rate stream e-value (finite, ``>= 0.0``).
        e_cost: Cost-ratio stream e-value (finite, ``>= 0.0``).
        e_crr: Constraint-retention stream e-value (finite, ``>= 0.0``).
        weights: Three non-negative weights summing to ``1.0`` (default ``0.60/0.25/0.15``).

    Returns:
        Composite e-value clamped within finite ``DOUBLE`` range.

    Raises:
        ValueError: If any e-value is negative/non-finite or weights do not sum to ``1.0``.
    """
    # Step 1: Validate component e-values and composite weights.
    ep = _validate_finite_float(e_pass, field_name="e_pass")
    ec = _validate_finite_float(e_cost, field_name="e_cost")
    er = _validate_finite_float(e_crr, field_name="e_crr")
    if ep < 0.0 or ec < 0.0 or er < 0.0:
        raise ValueError(
            f"Component e-values must be >= 0.0, got ({ep!r}, {ec!r}, {er!r})"
        )
    w_pass, w_cost, w_crr = _validate_weights(weights)

    # Step 2: Form weighted arithmetic mixture and guard extreme finite overflow.
    composite = w_pass * ep + w_cost * ec + w_crr * er
    if not math.isfinite(composite) or composite > _MAX_FINITE_WEALTH:
        return _MAX_FINITE_WEALTH
    return 0.0 if composite == 0.0 else composite


class ONSBettor:
    """Waudby-Smith & Ramdas (2024) Algorithm 1 one-sided Online Newton Step bettor.

    Maintains a nonnegative supermartingale testing ``H_0: E[Z_i] >= 0.5`` against
    one-sided regression alternatives ``H_1: E[Z_i] < 0.5`` over bounded outcomes
    ``Z_i in [0, 1]``. Exact ties (``Z_i == 0.5``) yield multiplier ``1.0`` and
    gradient ``0.0``, guaranteeing exact tie-order permutation invariance.
    """

    def __init__(self) -> None:
        """Initialize ``A_0 = 1.0``, ``lambda_1 = 0.0``, and ``E_0 = 1.0``."""
        self._a: float = 1.0
        self._lam: float = 0.0
        self._log_wealth: float = 0.0
        self._steps: int = 0
        self._last_multiplier: float = 1.0

    @property
    def a(self) -> float:
        """Return the ONS gradient-squared accumulator ``A_t >= 1.0``."""
        return self._a

    @property
    def lam(self) -> float:
        """Return the current predictable bet fraction ``lambda_{t+1} in [0.0, 1.5]``."""
        return self._lam

    @property
    def log_wealth(self) -> float:
        """Return exact unbounded natural log-wealth ``ln(E_t)``."""
        return self._log_wealth

    @property
    def steps(self) -> int:
        """Return total number of observations processed so far."""
        return self._steps

    @property
    def last_multiplier(self) -> float:
        """Return the most recent per-step wealth multiplier in ``[0.25, 1.75]``."""
        return self._last_multiplier

    @property
    def wealth(self) -> float:
        """Return strictly positive finite wealth ``E_t`` suitable for DuckDB ``DOUBLE``."""
        return _clamp_finite_wealth(self._log_wealth)

    def reset(self) -> None:
        """Reset bettor state back to ``A_0 = 1.0``, ``lambda_1 = 0.0``, ``E_0 = 1.0``."""
        self._a = 1.0
        self._lam = 0.0
        self._log_wealth = 0.0
        self._steps = 0
        self._last_multiplier = 1.0

    def update(self, z: float) -> float:
        """Advance the ONS supermartingale by one bounded observation ``z in [0, 1]``.

        Args:
            z: Bounded paired score in ``[0.0, 1.0]`` (``< 0.5`` signals regression).

        Returns:
            Updated strictly positive finite wealth ``E_t``.

        Raises:
            ValueError: If ``z`` is boolean, non-finite, or outside ``[0.0, 1.0]``.
        """
        # Step 1: Validate observation before mutating any state.
        z_val = _validate_unit_interval(z, field_name="z")
        excess = 0.5 - z_val

        # Step 2: Handle exact ties cleanly for exact tie-order invariance.
        if excess == 0.0:
            self._last_multiplier = 1.0
            self._steps += 1
            return self.wealth

        # Step 3: Compute nonnegative multiplier in [0.25, 1.75] and accumulate log-wealth.
        mult = 1.0 + self._lam * excess
        self._log_wealth += math.log(mult)
        self._last_multiplier = mult

        # Step 4: Apply Algorithm 1 ONS gradient step and clip lambda to [0.0, 1.5].
        grad = -excess / mult
        self._a += grad * grad
        next_lam = self._lam - (ONS_ETA * grad / self._a)
        self._lam = min(ONS_LAMBDA_MAX, max(0.0, next_lam))
        self._steps += 1
        return self.wealth


class EProcessTracePoint(StrictModel):
    """Per-pair anytime-valid e-process trace aligned with DuckDB ``eprocess_traces``."""

    gate_run_id: str
    pair_idx: int = Field(ge=0)
    task_id: str
    e_pass_main: float = Field(gt=0.0)
    e_cost_main: float = Field(gt=0.0)
    e_crr_main: float = Field(gt=0.0)
    e_comp_main: float = Field(gt=0.0)
    e_pass_anchor: float = Field(gt=0.0)
    e_cost_anchor: float = Field(gt=0.0)
    e_crr_anchor: float = Field(gt=0.0)
    e_comp_anchor: float = Field(gt=0.0)
    e_dual: float = Field(gt=0.0)
    stopped_early: bool = False

    @field_validator("gate_run_id", "task_id")
    @classmethod
    def _check_non_empty_ids(cls, value: str, info: Any) -> str:
        return _validate_non_empty_str(value, field_name=str(info.field_name))

    @field_validator("pair_idx", mode="before")
    @classmethod
    def _check_pair_idx_int(cls, value: Any) -> Any:
        return _reject_bool_int(value)

    @field_validator(
        "e_pass_main",
        "e_cost_main",
        "e_crr_main",
        "e_comp_main",
        "e_pass_anchor",
        "e_cost_anchor",
        "e_crr_anchor",
        "e_comp_anchor",
        "e_dual",
        mode="before",
    )
    @classmethod
    def _check_finite_wealth(cls, value: Any, info: Any) -> float:
        return _validate_finite_float(value, field_name=str(info.field_name))

    def to_db_record(self, *, gate_run_id: str | None = None) -> dict[str, Any]:
        """Serialize into the exact 13-column dictionary expected by ``save_eprocess_trace``."""
        resolved_run_id = (
            _validate_non_empty_str(gate_run_id, field_name="gate_run_id")
            if gate_run_id is not None
            else self.gate_run_id
        )
        return {
            "gate_run_id": resolved_run_id,
            "pair_idx": self.pair_idx,
            "task_id": self.task_id,
            "e_pass_main": self.e_pass_main,
            "e_cost_main": self.e_cost_main,
            "e_crr_main": self.e_crr_main,
            "e_comp_main": self.e_comp_main,
            "e_pass_anchor": self.e_pass_anchor,
            "e_cost_anchor": self.e_cost_anchor,
            "e_crr_anchor": self.e_crr_anchor,
            "e_comp_anchor": self.e_comp_anchor,
            "e_dual": self.e_dual,
            "stopped_early": self.stopped_early,
        }


class DualAnchorGateResult(StrictModel):
    """Aggregate statistical gate outcome returned by :meth:`PairedONSEProcess.result`."""

    gate_run_id: str
    dual_anchor_mode: DualAnchorMode
    has_anchor: bool
    threshold: float = Field(gt=1.0)
    total_pairs: int = Field(ge=0)
    stopped_early: bool
    stop_pair_idx: int | None = Field(default=None, ge=0)
    stop_task_id: str | None = None
    final_e_comp_main: float = Field(gt=0.0)
    final_e_comp_anchor: float = Field(gt=0.0)
    final_e_dual: float = Field(gt=0.0)
    max_e_dual: float = Field(gt=0.0)
    p_value_bound: float = Field(gt=0.0, le=1.0)
    final_p_value: float = Field(gt=0.0, le=1.0)
    traces: list[EProcessTracePoint] = Field(default_factory=list)

    @field_validator("gate_run_id")
    @classmethod
    def _check_gate_run_id(cls, value: str) -> str:
        return _validate_non_empty_str(value, field_name="gate_run_id")

    @field_validator("total_pairs", "stop_pair_idx", mode="before")
    @classmethod
    def _check_int_fields(cls, value: Any) -> Any:
        if value is None:
            return None
        return _reject_bool_int(value)

    @field_validator(
        "threshold",
        "final_e_comp_main",
        "final_e_comp_anchor",
        "final_e_dual",
        "max_e_dual",
        "p_value_bound",
        "final_p_value",
        mode="before",
    )
    @classmethod
    def _check_float_fields(cls, value: Any, info: Any) -> float:
        return _validate_finite_float(value, field_name=str(info.field_name))

    @property
    def should_stop(self) -> bool:
        """Return True when the Dual-Anchor gate crossed its rejection threshold."""
        return self.stopped_early


class PairedONSEProcess:
    """Dual-Anchor Paired ONS e-process with Vovk-Wang composite and sticky stopping.

    Maintains independent one-sided ONS bettors over ``(pass, cost, crr)`` for the
    ``main`` baseline and optional quarterly ``anchor`` baseline, combining them into
    a Vovk-Wang composite ``E_comp = 0.60 * E_pass + 0.25 * E_cost + 0.15 * E_crr``
    and a Dual-Anchor test statistic:
    - ``"vovk-wang"`` (with anchor): ``E_dual = 0.5 * E_comp_main + 0.5 * E_comp_anchor >= 20.0``
    - ``"bonferroni"`` (with anchor): ``E_dual = max(E_comp_main, E_comp_anchor) >= 40.0``
    - Single-anchor fallback (anchor omitted): ``E_dual = E_comp_main >= 20.0``
    """

    def __init__(
        self,
        *,
        dual_anchor_mode: DualAnchorMode = "vovk-wang",
        threshold: float | None = None,
        weights: tuple[float, float, float] = VW_WEIGHTS,
        has_anchor: bool | None = None,
        gate_run_id: str = "gate-run",
    ) -> None:
        """Initialize the Paired ONS Dual-Anchor e-process.

        Args:
            dual_anchor_mode: Combination rule across ``main`` and ``anchor`` streams
                (``"vovk-wang"`` or ``"bonferroni"``).
            threshold: Optional positive rejection threshold ``> 1.0``. Defaults to
                ``20.0`` for ``"vovk-wang"`` / single-anchor and ``40.0`` for
                ``"bonferroni"`` when an anchor is present.
            weights: Vovk-Wang composite weights ``(pass, cost, crr)`` summing to ``1.0``.
            has_anchor: Explicit anchor expectation (``True``, ``False``, or ``None`` to
                infer consistently from the first ``step(...)`` call).
            gate_run_id: Identifier attached to generated :class:`EProcessTracePoint` rows.

        Raises:
            ValueError: On invalid mode, weights, threshold ``<= 1.0``, or blank ID.
        """
        # Step 1: Validate constructor arguments cleanly before allocating bettors.
        if dual_anchor_mode not in ("vovk-wang", "bonferroni"):
            raise ValueError(
                f"Unsupported dual_anchor_mode {dual_anchor_mode!r}; "
                "expected 'vovk-wang' or 'bonferroni'"
            )
        if has_anchor is not None and not isinstance(has_anchor, bool):
            raise ValueError(
                f"has_anchor must be bool or None, got {type(has_anchor).__name__}"
            )

        self._dual_anchor_mode: DualAnchorMode = dual_anchor_mode
        self._weights: tuple[float, float, float] = _validate_weights(weights)
        self._has_anchor: bool | None = has_anchor
        self._gate_run_id: str = _validate_non_empty_str(
            gate_run_id, field_name="gate_run_id"
        )

        if threshold is not None:
            resolved_threshold = _validate_finite_float(threshold, field_name="threshold")
            if resolved_threshold <= 1.0:
                raise ValueError(
                    f"threshold must be > 1.0 for nontrivial testing, got {resolved_threshold!r}"
                )
            self._explicit_threshold: float | None = resolved_threshold
            self._threshold: float = resolved_threshold
        else:
            self._explicit_threshold = None
            if dual_anchor_mode == "bonferroni" and has_anchor is not False:
                self._threshold = BONFERRONI_THRESHOLD
            else:
                self._threshold = DEFAULT_THRESHOLD

        # Step 2: Initialize independent main and anchor 3-metric ONS bettors.
        self._pass_main = ONSBettor()
        self._cost_main = ONSBettor()
        self._crr_main = ONSBettor()
        self._pass_anchor = ONSBettor()
        self._cost_anchor = ONSBettor()
        self._crr_anchor = ONSBettor()

        # Step 3: Initialize trace history and sticky stopping latches.
        self._traces: list[EProcessTracePoint] = []
        self._stopped_early: bool = False
        self._stop_pair_idx: int | None = None
        self._stop_task_id: str | None = None
        self._max_e_dual: float = 1.0

    @property
    def gate_run_id(self) -> str:
        """Return the gate run identifier associated with recorded trace points."""
        return self._gate_run_id

    @property
    def dual_anchor_mode(self) -> DualAnchorMode:
        """Return the configured Dual-Anchor combination mode."""
        return self._dual_anchor_mode

    @property
    def threshold(self) -> float:
        """Return the active Dual-Anchor rejection threshold."""
        return self._threshold

    @property
    def weights(self) -> tuple[float, float, float]:
        """Return the Vovk-Wang composite weights ``(w_pass, w_cost, w_crr)``."""
        return self._weights

    @property
    def has_anchor(self) -> bool | None:
        """Return whether an anchor stream is active, or ``None`` before step 0."""
        return self._has_anchor

    @property
    def total_pairs(self) -> int:
        """Return the number of task pairs processed so far."""
        return len(self._traces)

    @property
    def stopped_early(self) -> bool:
        """Return True once the Dual-Anchor rejection threshold has been crossed."""
        return self._stopped_early

    @property
    def stop_pair_idx(self) -> int | None:
        """Return zero-based ``pair_idx`` of the first threshold crossing, if any."""
        return self._stop_pair_idx

    @property
    def stop_task_id(self) -> str | None:
        """Return ``task_id`` of the first threshold crossing, if any."""
        return self._stop_task_id

    @property
    def traces(self) -> list[EProcessTracePoint]:
        """Return a shallow copy of recorded per-pair trace points."""
        return list(self._traces)

    def _validate_anchor_presence(self, anchor_flags: tuple[bool, bool, bool]) -> bool:
        """Verify anchor arguments are all-present/all-absent and consistent read-only."""
        if any(anchor_flags) and not all(anchor_flags):
            raise ValueError(
                "Anchor metrics must all be provided together or all omitted"
            )
        step_has_anchor = all(anchor_flags)
        if self._has_anchor is not None and step_has_anchor != self._has_anchor:
            raise ValueError(
                f"Inconsistent anchor presence: expected has_anchor={self._has_anchor}, "
                f"got has_anchor={step_has_anchor}"
            )
        return step_has_anchor

    def _commit_anchor_presence(self, step_has_anchor: bool) -> None:
        """Latch inferred anchor presence and default threshold after all validations pass."""
        if self._has_anchor is None:
            self._has_anchor = step_has_anchor
            if self._explicit_threshold is None:
                self._threshold = (
                    BONFERRONI_THRESHOLD
                    if step_has_anchor and self._dual_anchor_mode == "bonferroni"
                    else DEFAULT_THRESHOLD
                )

    def _advance_validated_z(
        self,
        *,
        task_id: str,
        z_pass_main: float,
        z_cost_main: float,
        z_crr_main: float,
        z_pass_anchor: float | None,
        z_cost_anchor: float | None,
        z_crr_anchor: float | None,
    ) -> EProcessTracePoint:
        """Advance bettors atomically after all inputs have already been validated."""
        # Step 0: Commit anchor presence & default threshold only once validation has succeeded.
        step_has_anchor = (
            z_pass_anchor is not None
            and z_cost_anchor is not None
            and z_crr_anchor is not None
        )
        self._commit_anchor_presence(step_has_anchor)

        # Step 1: Update the main 3-metric ONS bettors and composite wealth.
        e_pass_main = self._pass_main.update(z_pass_main)
        e_cost_main = self._cost_main.update(z_cost_main)
        e_crr_main = self._crr_main.update(z_crr_main)
        e_comp_main = compute_vovk_wang_composite(
            e_pass_main, e_cost_main, e_crr_main, weights=self._weights
        )

        # Step 2: Update the anchor stream or mirror main in single-anchor mode.
        if (
            z_pass_anchor is not None
            and z_cost_anchor is not None
            and z_crr_anchor is not None
        ):
            e_pass_anchor = self._pass_anchor.update(z_pass_anchor)
            e_cost_anchor = self._cost_anchor.update(z_cost_anchor)
            e_crr_anchor = self._crr_anchor.update(z_crr_anchor)
            e_comp_anchor = compute_vovk_wang_composite(
                e_pass_anchor, e_cost_anchor, e_crr_anchor, weights=self._weights
            )
            if self._dual_anchor_mode == "vovk-wang":
                e_dual = min(_MAX_FINITE_WEALTH, 0.5 * e_comp_main + 0.5 * e_comp_anchor)
            else:
                e_dual = max(e_comp_main, e_comp_anchor)
        else:
            e_pass_anchor = e_pass_main
            e_cost_anchor = e_cost_main
            e_crr_anchor = e_crr_main
            e_comp_anchor = e_comp_main
            e_dual = e_comp_main

        # Step 3: Latch sticky early-stop state on the first crossing of threshold.
        pair_idx = len(self._traces)
        if pair_idx == 0 or e_dual > self._max_e_dual:
            self._max_e_dual = e_dual
        if not self._stopped_early and e_dual >= self._threshold:
            self._stopped_early = True
            self._stop_pair_idx = pair_idx
            self._stop_task_id = task_id

        # Step 4: Record and return immutable-schema trace point for this task pair.
        trace = EProcessTracePoint(
            gate_run_id=self._gate_run_id,
            pair_idx=pair_idx,
            task_id=task_id,
            e_pass_main=e_pass_main,
            e_cost_main=e_cost_main,
            e_crr_main=e_crr_main,
            e_comp_main=e_comp_main,
            e_pass_anchor=e_pass_anchor,
            e_cost_anchor=e_cost_anchor,
            e_crr_anchor=e_crr_anchor,
            e_comp_anchor=e_comp_anchor,
            e_dual=e_dual,
            stopped_early=self._stopped_early,
        )
        self._traces.append(trace)
        return trace

    def step(
        self,
        task_id: str,
        y_cand: float,
        y_base: float,
        cost_cand: float = 0.0,
        cost_base: float = 0.0,
        crr_cand: float = 1.0,
        crr_base: float = 1.0,
        *,
        y_anchor: float | None = None,
        cost_anchor: float | None = None,
        crr_anchor: float | None = None,
        eps: float = 1e-6,
    ) -> EProcessTracePoint:
        """Advance the Dual-Anchor e-process by one paired task observation.

        Args:
            task_id: Deterministic task identifier in pre-committed evaluation order.
            y_cand: Candidate pass/reward outcome in ``[0.0, 1.0]``.
            y_base: Main baseline pass/reward outcome in ``[0.0, 1.0]``.
            cost_cand: Candidate trial USD cost (``>= 0.0``).
            cost_base: Main baseline trial USD cost (``>= 0.0``).
            crr_cand: Candidate Constraint Retention Ratio in ``[0.0, 1.0]``.
            crr_base: Main baseline Constraint Retention Ratio in ``[0.0, 1.0]``.
            y_anchor: Optional anchor baseline pass outcome in ``[0.0, 1.0]``.
            cost_anchor: Optional anchor baseline USD cost (``>= 0.0``).
            crr_anchor: Optional anchor baseline Constraint Retention Ratio in ``[0.0, 1.0]``.
            eps: Positive cost-ratio smoothing constant (default ``1e-6``).

        Returns:
            Recorded :class:`EProcessTracePoint` for this pair.

        Raises:
            ValueError: If identifiers are blank, inputs are non-finite/out-of-range,
                or anchor presence is partial or inconsistent with previous steps.
        """
        # Step 1: Validate all identifiers, anchor consistency, and bounded mappings upfront.
        clean_task_id = _validate_non_empty_str(task_id, field_name="task_id")
        z_pass_main = map_z_pass(y_cand, y_base)
        z_cost_main = map_z_cost(cost_cand, cost_base, eps=eps)
        z_crr_main = map_z_crr(crr_cand, crr_base)

        step_has_anchor = self._validate_anchor_presence(
            (y_anchor is not None, cost_anchor is not None, crr_anchor is not None)
        )
        if step_has_anchor:
            assert y_anchor is not None and cost_anchor is not None and crr_anchor is not None
            z_pass_anchor: float | None = map_z_pass(y_cand, y_anchor)
            z_cost_anchor: float | None = map_z_cost(cost_cand, cost_anchor, eps=eps)
            z_crr_anchor: float | None = map_z_crr(crr_cand, crr_anchor)
        else:
            z_pass_anchor = None
            z_cost_anchor = None
            z_crr_anchor = None

        # Step 2: Advance bettors atomically once all validations have succeeded.
        return self._advance_validated_z(
            task_id=clean_task_id,
            z_pass_main=z_pass_main,
            z_cost_main=z_cost_main,
            z_crr_main=z_crr_main,
            z_pass_anchor=z_pass_anchor,
            z_cost_anchor=z_cost_anchor,
            z_crr_anchor=z_crr_anchor,
        )

    def step_z(
        self,
        *,
        task_id: str,
        z_pass_main: float,
        z_cost_main: float = 0.5,
        z_crr_main: float = 0.5,
        z_pass_anchor: float | None = None,
        z_cost_anchor: float | None = None,
        z_crr_anchor: float | None = None,
    ) -> EProcessTracePoint:
        """Advance the Dual-Anchor e-process directly from pre-mapped ``Z in [0, 1]`` scores.

        Args:
            task_id: Deterministic task identifier in pre-committed evaluation order.
            z_pass_main: Pre-mapped main pass score in ``[0.0, 1.0]``.
            z_cost_main: Pre-mapped main cost score in ``[0.0, 1.0]``.
            z_crr_main: Pre-mapped main CRR score in ``[0.0, 1.0]``.
            z_pass_anchor: Optional pre-mapped anchor pass score in ``[0.0, 1.0]``.
            z_cost_anchor: Optional pre-mapped anchor cost score in ``[0.0, 1.0]``.
            z_crr_anchor: Optional pre-mapped anchor CRR score in ``[0.0, 1.0]``.

        Returns:
            Recorded :class:`EProcessTracePoint` for this pair.

        Raises:
            ValueError: If inputs are invalid or anchor presence is inconsistent.
        """
        # Step 1: Validate all pre-mapped Z scores before mutating bettor state.
        clean_task_id = _validate_non_empty_str(task_id, field_name="task_id")
        zp_main = _validate_unit_interval(z_pass_main, field_name="z_pass_main")
        zc_main = _validate_unit_interval(z_cost_main, field_name="z_cost_main")
        zr_main = _validate_unit_interval(z_crr_main, field_name="z_crr_main")

        step_has_anchor = self._validate_anchor_presence(
            (
                z_pass_anchor is not None,
                z_cost_anchor is not None,
                z_crr_anchor is not None,
            )
        )
        if step_has_anchor:
            assert (
                z_pass_anchor is not None
                and z_cost_anchor is not None
                and z_crr_anchor is not None
            )
            zp_anchor: float | None = _validate_unit_interval(
                z_pass_anchor, field_name="z_pass_anchor"
            )
            zc_anchor: float | None = _validate_unit_interval(
                z_cost_anchor, field_name="z_cost_anchor"
            )
            zr_anchor: float | None = _validate_unit_interval(
                z_crr_anchor, field_name="z_crr_anchor"
            )
        else:
            zp_anchor = None
            zc_anchor = None
            zr_anchor = None

        # Step 2: Advance bettors atomically.
        return self._advance_validated_z(
            task_id=clean_task_id,
            z_pass_main=zp_main,
            z_cost_main=zc_main,
            z_crr_main=zr_main,
            z_pass_anchor=zp_anchor,
            z_cost_anchor=zc_anchor,
            z_crr_anchor=zr_anchor,
        )

    def step_fingerprints(
        self,
        *,
        cand: TrialFingerprint,
        base: TrialFingerprint,
        anchor: TrialFingerprint | None = None,
        eps: float = 1e-6,
    ) -> EProcessTracePoint:
        """Advance the Dual-Anchor e-process from paired :class:`TrialFingerprint` objects.

        Args:
            cand: Candidate trial fingerprint.
            base: Main baseline trial fingerprint for the same ``task_id``.
            anchor: Optional anchor baseline trial fingerprint for the same ``task_id``.
            eps: Positive cost-ratio smoothing constant (default ``1e-6``).

        Returns:
            Recorded :class:`EProcessTracePoint` for this pair.

        Raises:
            ValueError: If task IDs do not match or anchor presence flips mid-stream.
        """
        # Step 1: Verify paired fingerprints refer to the exact same task_id.
        if cand.task_id != base.task_id:
            raise ValueError(
                f"Mismatched task_id between cand ({cand.task_id!r}) and base ({base.task_id!r})"
            )
        if anchor is not None and anchor.task_id != base.task_id:
            raise ValueError(
                f"Mismatched task_id between anchor ({anchor.task_id!r}) "
                f"and base ({base.task_id!r})"
            )

        # Step 2: Map bounded (reward, cost_usd, crr) metrics to Z in [0, 1].
        # Missing reward (e.g. RewardFileNotFoundError verifier glitch) or missing
        # cost_usd on either side of a pair is treated as an uninformative tie (0.5)
        # so ONS skips that axis cleanly instead of fabricating a 0.0 loss or
        # saturating the log-cost ratio at +/-ln(4).
        z_pass_main = (
            0.5
            if (cand.reward is None or base.reward is None)
            else map_z_pass(cand.reward, base.reward)
        )
        z_cost_main = (
            0.5
            if (cand.cost_usd is None or base.cost_usd is None)
            else map_z_cost(cand.cost_usd, base.cost_usd, eps=eps)
        )
        z_crr_main = map_z_crr(cand.crr, base.crr)

        if anchor is not None:
            z_pass_anchor: float | None = (
                0.5
                if (cand.reward is None or anchor.reward is None)
                else map_z_pass(cand.reward, anchor.reward)
            )
            z_cost_anchor: float | None = (
                0.5
                if (cand.cost_usd is None or anchor.cost_usd is None)
                else map_z_cost(cand.cost_usd, anchor.cost_usd, eps=eps)
            )
            z_crr_anchor: float | None = map_z_crr(cand.crr, anchor.crr)
        else:
            z_pass_anchor = None
            z_cost_anchor = None
            z_crr_anchor = None

        return self.step_z(
            task_id=base.task_id,
            z_pass_main=z_pass_main,
            z_cost_main=z_cost_main,
            z_crr_main=z_crr_main,
            z_pass_anchor=z_pass_anchor,
            z_cost_anchor=z_cost_anchor,
            z_crr_anchor=z_crr_anchor,
        )

    def result(self) -> DualAnchorGateResult:
        """Return the aggregate :class:`DualAnchorGateResult` across all processed pairs."""
        if not self._traces:
            return DualAnchorGateResult(
                gate_run_id=self._gate_run_id,
                dual_anchor_mode=self._dual_anchor_mode,
                has_anchor=bool(self._has_anchor),
                threshold=self._threshold,
                total_pairs=0,
                stopped_early=False,
                stop_pair_idx=None,
                stop_task_id=None,
                final_e_comp_main=1.0,
                final_e_comp_anchor=1.0,
                final_e_dual=1.0,
                max_e_dual=1.0,
                p_value_bound=1.0,
                final_p_value=1.0,
                traces=[],
            )

        last = self._traces[-1]
        return DualAnchorGateResult(
            gate_run_id=self._gate_run_id,
            dual_anchor_mode=self._dual_anchor_mode,
            has_anchor=bool(self._has_anchor),
            threshold=self._threshold,
            total_pairs=len(self._traces),
            stopped_early=self._stopped_early,
            stop_pair_idx=self._stop_pair_idx,
            stop_task_id=self._stop_task_id,
            final_e_comp_main=last.e_comp_main,
            final_e_comp_anchor=last.e_comp_anchor,
            final_e_dual=last.e_dual,
            max_e_dual=self._max_e_dual,
            p_value_bound=compute_anytime_p_value(self._max_e_dual),
            final_p_value=compute_anytime_p_value(last.e_dual),
            traces=list(self._traces),
        )

    def persist_traces(
        self,
        store: DuckDBTrajectoryStore,
        gate_run_id: str | None = None,
    ) -> None:
        """Persist all recorded trace points to DuckDB ``eprocess_traces``.

        Args:
            store: Open :class:`DuckDBTrajectoryStore` instance.
            gate_run_id: Optional override for ``gate_run_id``; defaults to the
                instance's ``gate_run_id``.

        Raises:
            ValueError: If ``gate_run_id`` is empty/whitespace.
        """
        resolved_run_id = (
            _validate_non_empty_str(gate_run_id, field_name="gate_run_id")
            if gate_run_id is not None
            else self._gate_run_id
        )
        for trace in self._traces:
            store.save_eprocess_trace(trace.to_db_record(gate_run_id=resolved_run_id))
