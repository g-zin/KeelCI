"""5-Gate Safe Rule Pruner (``keelci.pruner.ablator``).

Pure Python + Pydantic + KeelCI core/stats primitives with zero ``numpy``, ``scipy``,
``harbor``, or ``keelci.harbor`` imports. Evaluates compensating harness control
pruning across all 5 statistical and safety gates:

1. **Gate 1 (Non-Inferiority Bound):** Mode-A (Tango + Tang-Tang-Chan) or Mode-B
   (replicate-averaged Paired Student-t / Studentized bootstrap-t / Maurer-Pontil EB).
2. **Gate 2 (Efficiency & ``arXiv:2607.12227`` Matched-Budget Scaling):** At least
   ``>= 5%`` USD cost drop (or ``ExpiryCanary.min_cost_save_pct``) OR ``>= 10%``
   token drop on ``val_confirm``, AND pruned candidate matches/beats the bare
   control-stripped baseline at matched token/retry budget.
3. **Gate 3 (Zero ``HARD_BOUNDARY`` Decay):** Zero new or absolute
   ``HARD_BOUNDARY`` constraint violations on the pruned candidate.
4. **Gate 4 (Generalization Gap):** ``|delta_dev - delta_val| <= 0.05``; failure
   maps to ``ExitCode.OVERFIT_OR_STALE (6)`` (with :class:`GeneralizationGapError`).
5. **Gate 5 (Dual-Anchor Safety):** ``PairedONSEProcess`` over ``val_confirm``
   against ``main`` and optional quarterly Gold Anchor does not early-stop.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError, field_validator

from keelci.core.atif import (
    ATIFValidationError,
    DuckDBTrajectoryStore,
    load_reward_file,
    load_trial_result,
)
from keelci.manifest.schema import HarnessControl, StrictModel
from keelci.protocols import ExitCode, KeelCIError
from keelci.pruner.partition import (
    DEFAULT_HOLDOUT_MAX_USES,
    HoldoutAuditLedger,
    SuiteLock,
    SuiteLockIntegrityError,
)
from keelci.stats import (
    DEFAULT_NI_ALPHA,
    DEFAULT_NI_MARGIN,
    DualAnchorGateResult,
    DualAnchorMode,
    ModeBSmallNMethod,
    NonInferiorityError,
    NonInferiorityResult,
    PairedONSEProcess,
    PruneNIMode,
    evaluate_noninferiority,
    normalize_ni_mode_or_auto,
)

DEFAULT_MIN_COST_SAVE_PCT: float = 5.0
DEFAULT_MIN_TOKEN_SAVE_PCT: float = 10.0
DEFAULT_MAX_GENERALIZATION_GAP: float = 0.05


class PrunerConfigError(KeelCIError, ValueError):
    """Raised on invalid pruner configuration, alignment, or observation payloads (Exit 2)."""


PrunerInputError = PrunerConfigError


class GeneralizationGapError(KeelCIError, ValueError):
    """Raised when ``|delta_dev - delta_val|`` exceeds ``max_generalization_gap`` (Exit 6)."""


def _reject_bool_int(value: Any, *, field_name: str = "integer") -> int:
    """Reject boolean or non-integer values before Pydantic coercion."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise PrunerConfigError(
            f"Field '{field_name}' must be a non-bool integer, got {value!r}"
        )
    return value


def _validate_finite_float(value: Any, *, field_name: str = "value") -> float:
    """Validate a scalar as a finite non-boolean float and normalize ``-0.0``."""
    if isinstance(value, bool):
        raise PrunerConfigError(
            f"Boolean value is not allowed for float field '{field_name}'"
        )
    if not isinstance(value, (int, float)):
        raise PrunerConfigError(
            f"Expected numeric value for '{field_name}', got {type(value).__name__}"
        )
    try:
        num = float(value)
    except OverflowError as exc:
        raise PrunerConfigError(
            f"Float value for '{field_name}' overflows IEEE-754 range: {value!r}"
        ) from exc
    if not math.isfinite(num):
        raise PrunerConfigError(
            f"Float value for '{field_name}' must be finite, got {value!r}"
        )
    return 0.0 if num == 0.0 else num


class PruneTaskObservation(StrictModel):
    """Per-task aggregated telemetry and reward replicates for pruning evaluation."""

    task_id: str
    rewards: list[float]
    cost_usd: float = Field(default=0.0, ge=0.0)
    total_tokens: int = Field(default=0, ge=0)
    hard_boundary_violations: int = Field(default=0, ge=0)
    crr: float = Field(default=1.0, ge=0.0, le=1.0)
    matched_budget_reward: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("task_id", mode="before")
    @classmethod
    def _check_task_id(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise PrunerConfigError(f"task_id must be a non-empty string, got {value!r}")
        return value.strip()

    @field_validator("total_tokens", "hard_boundary_violations", mode="before")
    @classmethod
    def _check_int_fields(cls, value: Any, info: Any) -> int:
        return _reject_bool_int(value, field_name=str(info.field_name))

    @field_validator("cost_usd", "crr", mode="before")
    @classmethod
    def _check_float_fields(cls, value: Any, info: Any) -> float:
        return _validate_finite_float(value, field_name=str(info.field_name))

    @field_validator("matched_budget_reward", mode="before")
    @classmethod
    def _check_optional_float(cls, value: Any) -> float | None:
        if value is None:
            return None
        return _validate_finite_float(value, field_name="matched_budget_reward")

    @field_validator("rewards", mode="before")
    @classmethod
    def _check_rewards_list(cls, value: Any) -> list[float]:
        if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
            raise PrunerConfigError(
                f"rewards must be a non-empty sequence of floats, got {type(value).__name__}"
            )
        if not value:
            raise PrunerConfigError("rewards sequence cannot be empty")
        cleaned: list[float] = []
        for idx, raw in enumerate(value):
            num = _validate_finite_float(raw, field_name=f"rewards[{idx}]")
            if not (0.0 <= num <= 1.0):
                raise PrunerConfigError(
                    f"rewards[{idx}] must lie in [0.0, 1.0], got {num!r}"
                )
            cleaned.append(num)
        return cleaned

    @property
    def mean_reward(self) -> float:
        """Return arithmetic mean reward across replicates for this task."""
        return math.fsum(self.rewards) / float(len(self.rewards))


class PruneGateStatus(StrictModel):
    """Individual pass/fail status across all 5 pruning gates."""

    gate_1_ni_passed: bool
    gate_2_efficiency_passed: bool
    gate_2_matched_budget_passed: bool
    gate_3_zero_hard_boundary_decay_passed: bool
    gate_4_generalization_gap_passed: bool
    gate_5_dual_anchor_safety_passed: bool

    @property
    def gate_2_passed(self) -> bool:
        """Return True iff both cost/token drop and matched-budget scaling passed."""
        return self.gate_2_efficiency_passed and self.gate_2_matched_budget_passed

    @property
    def all_passed(self) -> bool:
        """Return True iff all 5 pruning gates succeeded."""
        return (
            self.gate_1_ni_passed
            and self.gate_2_efficiency_passed
            and self.gate_2_matched_budget_passed
            and self.gate_3_zero_hard_boundary_decay_passed
            and self.gate_4_generalization_gap_passed
            and self.gate_5_dual_anchor_safety_passed
        )


class PruneResult(StrictModel):
    """Complete 5-gate evaluation output for a candidate control prune."""

    control_id: str
    mode: PruneNIMode
    approved: bool
    recommended_exit_code: ExitCode
    ni_result: NonInferiorityResult
    dual_anchor_result: DualAnchorGateResult
    gates: PruneGateStatus
    delta_dev: float
    delta_val: float
    generalization_gap: float = Field(ge=0.0)
    max_generalization_gap: float = Field(gt=0.0)
    cost_save_pct: float
    token_save_pct: float
    matched_budget_cand_mean: float | None = None
    matched_budget_bare_mean: float | None = None
    matched_budget_delta: float | None = None
    base_hard_boundary_violations: int = Field(ge=0)
    cand_hard_boundary_violations: int = Field(ge=0)
    hard_boundary_decay: int = Field(ge=0)
    holdout_uses_quarter: int = Field(default=0, ge=0)
    holdout_budget_max: int = Field(default=DEFAULT_HOLDOUT_MAX_USES, ge=1)
    canary_evaluated: bool = False
    canary_passed: bool | None = None
    failure_reasons: list[str] = Field(default_factory=list)

    @property
    def dev_val_gap(self) -> float:
        """Alias for ``generalization_gap``."""
        return self.generalization_gap

    @property
    def holdout_used(self) -> int:
        """Alias for ``holdout_uses_quarter``."""
        return self.holdout_uses_quarter


def check_generalization_gap(
    delta_dev: float,
    delta_val: float,
    *,
    max_generalization_gap: float = DEFAULT_MAX_GENERALIZATION_GAP,
    control_id: str = "control",
) -> float:
    """Enforce ``|delta_dev - delta_val| <= max_generalization_gap`` or raise Exit 6 error.

    Args:
        delta_dev: Mean performance delta observed on ``dev_search``.
        delta_val: Mean performance delta observed on ``val_confirm``.
        max_generalization_gap: Maximum allowed absolute gap (default ``0.05``).
        control_id: Control identifier included in error messages.

    Returns:
        Absolute generalization gap ``abs(delta_dev - delta_val)``.

    Raises:
        PrunerConfigError: If parameters are non-finite or ``max_generalization_gap <= 0``.
        GeneralizationGapError: If ``abs(delta_dev - delta_val) > max_generalization_gap``.
    """
    clean_dev = _validate_finite_float(delta_dev, field_name="delta_dev")
    clean_val = _validate_finite_float(delta_val, field_name="delta_val")
    clean_cap = _validate_finite_float(
        max_generalization_gap, field_name="max_generalization_gap"
    )
    if not (0.0 < clean_cap < 1.0):
        raise PrunerConfigError(
            f"max_generalization_gap must lie in (0, 1), got {clean_cap!r}"
        )
    gap = abs(clean_dev - clean_val)
    if gap > clean_cap + 1e-12:
        raise GeneralizationGapError(
            f"Overfit generalization gap for control {control_id!r}: "
            f"|delta_dev ({clean_dev:+.4f}) - delta_val ({clean_val:+.4f})| = {gap:.4f} "
            f"> {clean_cap:.4f} (Exit 6)"
        )
    return 0.0 if gap == 0.0 else gap


def _coerce_task_observations(
    raw_map: Mapping[str, PruneTaskObservation | Sequence[float] | float],
    *,
    arm_name: str,
) -> dict[str, PruneTaskObservation]:
    """Normalize arbitrary per-task observation/replicate/scalar maps into models."""
    if not isinstance(raw_map, Mapping):
        raise PrunerConfigError(
            f"{arm_name} must be a Mapping keyed by task_id, got {type(raw_map).__name__}"
        )
    if not raw_map:
        raise PrunerConfigError(f"{arm_name} cannot be empty")

    for raw_key in raw_map:
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise PrunerConfigError(f"{arm_name} contains invalid task_id: {raw_key!r}")

    out: dict[str, PruneTaskObservation] = {}
    for raw_key in sorted(raw_map.keys()):
        task_id = raw_key.strip()
        if task_id in out:
            raise PrunerConfigError(
                f"{arm_name} contains duplicate task_id after stripping whitespace: {task_id!r}"
            )
        val = raw_map[raw_key]
        if isinstance(val, PruneTaskObservation):
            if val.task_id != task_id:
                raise PrunerConfigError(
                    f"{arm_name} key {task_id!r} mismatches observation.task_id {val.task_id!r}"
                )
            out[task_id] = val
        elif isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)):
            rewards = [
                _validate_finite_float(item, field_name=f"{arm_name}[{task_id!r}][{idx}]")
                for idx, item in enumerate(val)
            ]
            try:
                out[task_id] = PruneTaskObservation(task_id=task_id, rewards=rewards)
            except (ValidationError, ValueError) as exc:
                if isinstance(exc, PrunerConfigError):
                    raise
                raise PrunerConfigError(
                    f"Invalid observation for {arm_name}[{task_id!r}]: {exc}"
                ) from exc
        else:
            scalar = _validate_finite_float(val, field_name=f"{arm_name}[{task_id!r}]")
            try:
                out[task_id] = PruneTaskObservation(task_id=task_id, rewards=[scalar])
            except (ValidationError, ValueError) as exc:
                if isinstance(exc, PrunerConfigError):
                    raise
                raise PrunerConfigError(
                    f"Invalid observation for {arm_name}[{task_id!r}]: {exc}"
                ) from exc
    return out


def _validate_partition_alignment(
    *,
    suite_lock: SuiteLock,
    bucket_name: str,
    allowed_ids: set[str],
    forbidden_ids: set[str],
    baseline_obs: Mapping[str, PruneTaskObservation],
    candidate_obs: Mapping[str, PruneTaskObservation],
) -> list[str]:
    """Verify baseline/candidate task alignment and strict SuiteLock bucket isolation."""
    base_keys = set(baseline_obs.keys())
    cand_keys = set(candidate_obs.keys())
    if base_keys != cand_keys:
        raise PrunerConfigError(
            f"{bucket_name} baseline and candidate task IDs must match identically"
        )
    leaked = base_keys & forbidden_ids
    if leaked:
        raise SuiteLockIntegrityError(
            f"Partition leakage detected in {bucket_name}: tasks {sorted(leaked)!r} "
            "belong to a different locked SuiteLock bucket (Exit 6)"
        )
    unknown = base_keys - allowed_ids
    if unknown:
        raise PrunerConfigError(
            f"{bucket_name} contains task IDs not in SuiteLock.{bucket_name}: "
            f"{sorted(unknown)!r}"
        )
    return sorted(base_keys)


def load_prune_observations_from_job_dir(
    job_dir: Path,
    *,
    store: DuckDBTrajectoryStore | None = None,
    run_id: str | None = None,
) -> dict[str, PruneTaskObservation]:
    """Load per-task pruning observations from a Harbor job directory or DuckDB store.

    Reads ``result.json`` and ``verifier/reward.json`` (or ``reward.json``) via
    :mod:`keelci.core.atif` without importing ``harbor`` or ``keelci.harbor``.

    Args:
        job_dir: Path to Harbor ``jobs/<job-name>/`` directory.
        store: Optional :class:`DuckDBTrajectoryStore` for persisted fingerprint
            ``hard_boundary_violations`` / ``crr`` (or pre-ingested ``trials``).
        run_id: Optional run identifier in ``store``.

    Returns:
        Ordered mapping ``task_id -> PruneTaskObservation``.

    Raises:
        PrunerConfigError: If ``job_dir`` does not exist or yields invalid/empty trials.
    """
    if store is not None and run_id is not None:
        trials = store.list_trials(run_id)
        if not trials:
            raise PrunerConfigError(
                f"No trials found in DuckDB store for run_id={run_id!r}"
            )
        fp_by_trial = {fp["trial_id"]: fp for fp in store.list_fingerprints(run_id)}
        grouped: dict[str, dict[str, Any]] = {}
        for trial in trials:
            entry = grouped.setdefault(
                trial.task_id,
                {
                    "rewards": [],
                    "cost_usd": 0.0,
                    "total_tokens": 0,
                    "hard": 0,
                    "crrs": [],
                },
            )
            if trial.reward is not None:
                reward_val = _validate_finite_float(
                    trial.reward, field_name=f"trial[{trial.trial_id!r}].reward"
                )
                if not (0.0 <= reward_val <= 1.0):
                    raise PrunerConfigError(
                        f"Trial {trial.trial_id!r} reward must lie in [0.0, 1.0], "
                        f"got {reward_val!r}"
                    )
            elif trial.passed is not None:
                reward_val = 1.0 if trial.passed else 0.0
            else:
                raise PrunerConfigError(
                    f"Trial {trial.trial_id!r} in run {run_id!r} has NULL reward and NULL passed"
                )
            entry["rewards"].append(reward_val)
            entry["cost_usd"] += float(trial.cost_usd or 0.0)
            entry["total_tokens"] += int(trial.total_tokens or 0)
            fp = fp_by_trial.get(trial.trial_id)
            if fp is not None:
                entry["hard"] += int(fp.get("hard_boundary_violations", 0))
                entry["crrs"].append(float(fp.get("crr", 1.0)))

        try:
            return {
                task_id: PruneTaskObservation(
                    task_id=task_id,
                    rewards=data["rewards"],
                    cost_usd=data["cost_usd"],
                    total_tokens=data["total_tokens"],
                    hard_boundary_violations=data["hard"],
                    crr=(
                        math.fsum(data["crrs"]) / float(len(data["crrs"]))
                        if data["crrs"]
                        else 1.0
                    ),
                )
                for task_id, data in sorted(grouped.items())
            }
        except (ValidationError, ValueError) as exc:
            if isinstance(exc, PrunerConfigError):
                raise
            raise PrunerConfigError(
                f"Invalid DuckDB trial observation in {run_id!r}: {exc}"
            ) from exc

    if not job_dir.exists() or not job_dir.is_dir():
        raise PrunerConfigError(f"Job directory does not exist: {job_dir}")

    trial_dirs = [
        p
        for p in sorted(job_dir.iterdir(), key=lambda x: x.name)
        if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
    ]
    if not trial_dirs:
        raise PrunerConfigError(f"No trial subdirectories found in {job_dir}")

    grouped_fs: dict[str, list[tuple[int, float, float, int]]] = {}
    for trial_dir in trial_dirs:
        result_path = trial_dir / "result.json"
        if not result_path.is_file():
            continue
        try:
            trial_model, _ = load_trial_result(result_path)
        except ATIFValidationError as exc:
            raise PrunerConfigError(
                f"Invalid trial result in {result_path}: {exc}"
            ) from exc

        task_id = trial_model.resolved_task_id()
        rep_idx = trial_model.resolved_replicate_idx()

        reward_path = trial_dir / "verifier" / "reward.json"
        if not reward_path.is_file():
            reward_path = trial_dir / "reward.json"

        reward_val_fs: float
        if reward_path.is_file():
            try:
                reward_payload = load_reward_file(reward_path)
            except ATIFValidationError as exc:
                raise PrunerConfigError(
                    f"Invalid reward file {reward_path}: {exc}"
                ) from exc
            reward_val_fs = reward_payload.reward
        elif trial_model.verifier_result is not None and trial_model.verifier_result.rewards:
            rewards_map = trial_model.verifier_result.rewards
            raw_r = rewards_map.get("reward", rewards_map.get("score"))
            if raw_r is None and len(rewards_map) == 1:
                raw_r = next(iter(rewards_map.values()))
            if raw_r is None:
                raise PrunerConfigError(
                    f"Ambiguous verifier_result.rewards in {result_path}"
                )
            reward_val_fs = _validate_finite_float(raw_r, field_name="verifier_result.reward")
        elif trial_model.passed is not None:
            reward_val_fs = 1.0 if trial_model.passed else 0.0
        else:
            raise PrunerConfigError(
                f"Trial directory {trial_dir} is missing reward.json and passed outcome"
            )

        if not (0.0 <= reward_val_fs <= 1.0):
            raise PrunerConfigError(
                f"Reward in {trial_dir} must lie in [0.0, 1.0], got {reward_val_fs!r}"
            )

        cost_usd = 0.0
        total_tokens = 0
        if trial_model.agent_result is not None:
            cost_usd = float(trial_model.agent_result.cost_usd or 0.0)
            total_tokens = int(
                (trial_model.agent_result.n_input_tokens or 0)
                + (trial_model.agent_result.n_output_tokens or 0)
            )

        grouped_fs.setdefault(task_id, []).append(
            (rep_idx, reward_val_fs, cost_usd, total_tokens)
        )

    if not grouped_fs:
        raise PrunerConfigError(f"No valid trial result.json files found in {job_dir}")

    observations: dict[str, PruneTaskObservation] = {}
    for task_id, items in sorted(grouped_fs.items()):
        items_sorted = sorted(items, key=lambda row: row[0])
        try:
            observations[task_id] = PruneTaskObservation(
                task_id=task_id,
                rewards=[row[1] for row in items_sorted],
                cost_usd=math.fsum(row[2] for row in items_sorted),
                total_tokens=sum(row[3] for row in items_sorted),
                hard_boundary_violations=0,
                crr=1.0,
            )
        except (ValidationError, ValueError) as exc:
            if isinstance(exc, PrunerConfigError):
                raise
            raise PrunerConfigError(f"Invalid trial observation for {task_id!r}: {exc}") from exc
    return observations


def evaluate_prune_candidate(
    *,
    control: HarnessControl | str,
    mode: str = "auto",
    suite_lock: SuiteLock,
    dev_baseline: Mapping[str, PruneTaskObservation | Sequence[float] | float],
    dev_candidate: Mapping[str, PruneTaskObservation | Sequence[float] | float],
    val_baseline: Mapping[str, PruneTaskObservation | Sequence[float] | float],
    val_candidate: Mapping[str, PruneTaskObservation | Sequence[float] | float],
    val_anchor: Mapping[str, PruneTaskObservation | Sequence[float] | float] | None = None,
    canary_baseline: (
        Mapping[str, PruneTaskObservation | Sequence[float] | float] | None
    ) = None,
    canary_candidate: (
        Mapping[str, PruneTaskObservation | Sequence[float] | float] | None
    ) = None,
    holdout_ledger: HoldoutAuditLedger | None = None,
    candidate_sha256: str | None = None,
    use_canary: bool = False,
    matched_budget_bare_rewards: Mapping[str, Sequence[float] | float] | None = None,
    matched_budget_tolerance: float = 0.0,
    alpha: float = DEFAULT_NI_ALPHA,
    num_controls: int = 1,
    ni_margin: float | None = None,
    min_cost_save_pct: float | None = None,
    min_token_save_pct: float = DEFAULT_MIN_TOKEN_SAVE_PCT,
    max_generalization_gap: float = DEFAULT_MAX_GENERALIZATION_GAP,
    dual_anchor_mode: DualAnchorMode = "vovk-wang",
    small_n_method: ModeBSmallNMethod = "student-t",
    bootstrap_reps: int = 2000,
    seed: int = 42,
    raise_on_overfit: bool = False,
) -> PruneResult:
    """Evaluate a compensating control pruning candidate across all 5 KeelCI gates.

    Precedence order:
    1. ``SuiteLock`` SHA-256 tamper & partition leakage / ``HoldoutAuditLedger`` tamper
       & quarterly ``K_max = 5`` budget checks -> ``Exit 6`` (raises immediately).
    2. Mode-A / Mode-B preflight power floor -> ``Exit 2`` (raises ``PreflightFloorError``).
    3. Gate 4 generalization gap ``|delta_dev - delta_val| > 0.05`` -> ``Exit 6``
       (overrides any Gate 1/2/3/5 ``Exit 1``; optionally raises ``GeneralizationGapError``
       when ``raise_on_overfit=True``).
    4. Gates 1, 2, 3, 5 (or canary failure) -> ``Exit 1`` (``DRIFT_DETECTED``).
    5. All 5 gates pass -> ``Exit 0`` (``OK``, ``approved=True``).
    """
    # Step 1: Tamper and holdout-budget integrity checks (Exit 6 precedence).
    if not isinstance(suite_lock, SuiteLock) or not suite_lock.verify_integrity():
        raise SuiteLockIntegrityError(
            "SuiteLock failed SHA-256 integrity verification (Exit 6)"
        )

    if use_canary and holdout_ledger is None:
        raise PrunerConfigError(
            "use_canary=True requires a non-None holdout_ledger to enforce quarterly budget K_max"
        )

    holdout_uses_before = 0
    holdout_max = DEFAULT_HOLDOUT_MAX_USES
    if holdout_ledger is not None:
        holdout_ledger.verify()
        holdout_uses_before = holdout_ledger.used_in_quarter(suite_lock.quarter_id)
        holdout_max = holdout_ledger.max_per_quarter
        if (
            use_canary
            or canary_baseline is not None
            or canary_candidate is not None
        ) and holdout_uses_before >= holdout_max:
            # Delegate to ledger check so error formatting is identical.
            holdout_ledger.record_evaluation(
                control_id=(control.id if isinstance(control, HarnessControl) else str(control)),
                suite_lock=suite_lock,
                candidate_sha256=candidate_sha256,
            )

    # Step 2: Resolve control contract, mode, thresholds, and validate observation buckets.
    if isinstance(control, HarnessControl):
        control_id = control.id
        expiry = control.expiry_canary
    else:
        if not isinstance(control, str) or not control.strip():
            raise PrunerConfigError("control must be a non-empty string or HarnessControl")
        control_id = control.strip()
        expiry = None

    resolved_mode_input = normalize_ni_mode_or_auto(mode)
    resolved_margin = (
        _validate_finite_float(ni_margin, field_name="ni_margin")
        if ni_margin is not None
        else ((expiry.ni_margin_pp / 100.0) if expiry is not None else DEFAULT_NI_MARGIN)
    )
    resolved_min_cost_save = (
        _validate_finite_float(min_cost_save_pct, field_name="min_cost_save_pct")
        if min_cost_save_pct is not None
        else (expiry.min_cost_save_pct if expiry is not None else DEFAULT_MIN_COST_SAVE_PCT)
    )
    resolved_min_token_save = _validate_finite_float(
        min_token_save_pct, field_name="min_token_save_pct"
    )
    resolved_max_gap = _validate_finite_float(
        max_generalization_gap, field_name="max_generalization_gap"
    )
    resolved_mb_tol = _validate_finite_float(
        matched_budget_tolerance, field_name="matched_budget_tolerance"
    )
    if not (0.0 <= resolved_min_cost_save <= 100.0):
        raise PrunerConfigError(
            f"min_cost_save_pct must lie in [0, 100], got {resolved_min_cost_save!r}"
        )
    if not (0.0 <= resolved_min_token_save <= 100.0):
        raise PrunerConfigError(
            f"min_token_save_pct must lie in [0, 100], got {resolved_min_token_save!r}"
        )
    if not (0.0 < resolved_max_gap < 1.0):
        raise PrunerConfigError(
            f"max_generalization_gap must lie in (0, 1), got {resolved_max_gap!r}"
        )
    if resolved_mb_tol < 0.0:
        raise PrunerConfigError(
            f"matched_budget_tolerance must be >= 0, got {resolved_mb_tol!r}"
        )

    dev_base_obs = _coerce_task_observations(dev_baseline, arm_name="dev_baseline")
    dev_cand_obs = _coerce_task_observations(dev_candidate, arm_name="dev_candidate")
    val_base_obs = _coerce_task_observations(val_baseline, arm_name="val_baseline")
    val_cand_obs = _coerce_task_observations(val_candidate, arm_name="val_candidate")

    dev_set = set(suite_lock.dev_search)
    val_set = set(suite_lock.val_confirm)
    canary_set = set(suite_lock.canary_holdout)

    dev_tasks = _validate_partition_alignment(
        suite_lock=suite_lock,
        bucket_name="dev_search",
        allowed_ids=dev_set,
        forbidden_ids=val_set | canary_set,
        baseline_obs=dev_base_obs,
        candidate_obs=dev_cand_obs,
    )
    val_tasks = _validate_partition_alignment(
        suite_lock=suite_lock,
        bucket_name="val_confirm",
        allowed_ids=val_set,
        forbidden_ids=dev_set | canary_set,
        baseline_obs=val_base_obs,
        candidate_obs=val_cand_obs,
    )

    val_anchor_obs: dict[str, PruneTaskObservation] | None = None
    if val_anchor is not None:
        val_anchor_obs = _coerce_task_observations(val_anchor, arm_name="val_anchor")
        if set(val_anchor_obs.keys()) != set(val_tasks):
            raise PrunerConfigError(
                "val_anchor task IDs must match val_confirm baseline/candidate task IDs"
            )

    # Step 3: Preflight floor & Gate 1 (Non-Inferiority on val_confirm).
    val_base_replicates = {tid: val_base_obs[tid].rewards for tid in val_tasks}
    val_cand_replicates = {tid: val_cand_obs[tid].rewards for tid in val_tasks}
    try:
        ni_result = evaluate_noninferiority(
            val_base_replicates,
            val_cand_replicates,
            mode=resolved_mode_input,
            ni_margin=resolved_margin,
            alpha=alpha,
            num_controls=num_controls,
            small_n_method=small_n_method,
            bootstrap_reps=bootstrap_reps,
            seed=seed,
        )
    except NonInferiorityError:
        raise

    gate_1_passed = ni_result.passed

    # Step 4: Gate 2 (Cost/Token drop + arXiv:2607.12227 matched-budget scaling).
    sum_base_cost = math.fsum(val_base_obs[tid].cost_usd for tid in val_tasks)
    sum_cand_cost = math.fsum(val_cand_obs[tid].cost_usd for tid in val_tasks)
    if sum_base_cost > 0.0:
        cost_save_pct = (sum_base_cost - sum_cand_cost) / sum_base_cost * 100.0
    elif sum_cand_cost == 0.0:
        cost_save_pct = 0.0
    else:
        cost_save_pct = -100.0

    sum_base_tokens = sum(val_base_obs[tid].total_tokens for tid in val_tasks)
    sum_cand_tokens = sum(val_cand_obs[tid].total_tokens for tid in val_tasks)
    if sum_base_tokens > 0:
        token_save_pct = (sum_base_tokens - sum_cand_tokens) / float(sum_base_tokens) * 100.0
    elif sum_cand_tokens == 0:
        token_save_pct = 0.0
    else:
        token_save_pct = -100.0

    gate_2_eff_passed = (
        cost_save_pct >= resolved_min_cost_save - 1e-12
        or token_save_pct >= resolved_min_token_save - 1e-12
    )

    cand_val_mean = math.fsum(val_cand_obs[tid].mean_reward for tid in val_tasks) / float(
        len(val_tasks)
    )
    matched_bare_mean: float | None = None
    matched_delta: float | None = None
    gate_2_mb_passed = True

    if matched_budget_bare_rewards is not None:
        if set(matched_budget_bare_rewards.keys()) != set(val_tasks):
            raise PrunerConfigError(
                "matched_budget_bare_rewards task IDs must match val_confirm task IDs"
            )
        bare_task_means: list[float] = []
        for tid in val_tasks:
            raw_bare = matched_budget_bare_rewards[tid]
            if isinstance(raw_bare, Sequence) and not isinstance(
                raw_bare, (str, bytes, bytearray)
            ):
                if not raw_bare:
                    raise PrunerConfigError(
                        f"matched_budget_bare_rewards[{tid!r}] sequence cannot be empty"
                    )
                vals = [
                    _validate_finite_float(
                        x, field_name=f"matched_budget_bare_rewards[{tid!r}][{idx}]"
                    )
                    for idx, x in enumerate(raw_bare)
                ]
                bare_task_means.append(math.fsum(vals) / float(len(vals)))
            else:
                bare_task_means.append(
                    _validate_finite_float(
                        raw_bare, field_name=f"matched_budget_bare_rewards[{tid!r}]"
                    )
                )
        matched_bare_mean = math.fsum(bare_task_means) / float(len(val_tasks))
        matched_delta = cand_val_mean - matched_bare_mean
        gate_2_mb_passed = cand_val_mean + 1e-12 >= matched_bare_mean - resolved_mb_tol
    else:
        obs_bare = [val_cand_obs[tid].matched_budget_reward for tid in val_tasks]
        if any(val is not None for val in obs_bare):
            if not all(val is not None for val in obs_bare):
                raise PrunerConfigError(
                    "matched_budget_reward must be provided for all val_confirm tasks or none"
                )
            matched_bare_mean = math.fsum(
                val for val in obs_bare if val is not None
            ) / float(len(val_tasks))
            matched_delta = cand_val_mean - matched_bare_mean
            gate_2_mb_passed = cand_val_mean + 1e-12 >= matched_bare_mean - resolved_mb_tol

    # Step 5: Gate 3 (Zero HARD_BOUNDARY decay).
    base_hard = sum(val_base_obs[tid].hard_boundary_violations for tid in val_tasks)
    cand_hard = sum(val_cand_obs[tid].hard_boundary_violations for tid in val_tasks)
    hard_decay = max(0, cand_hard - base_hard)
    gate_3_passed = cand_hard == 0 and hard_decay == 0

    # Step 6: Gate 4 (Generalization Gap <= max_generalization_gap -> Exit 6).
    dev_deltas = [
        dev_cand_obs[tid].mean_reward - dev_base_obs[tid].mean_reward for tid in dev_tasks
    ]
    delta_dev = math.fsum(dev_deltas) / float(len(dev_deltas))
    delta_val = ni_result.delta_mean
    gen_gap = abs(delta_dev - delta_val)
    gate_4_passed = gen_gap <= resolved_max_gap + 1e-12

    if not gate_4_passed and raise_on_overfit:
        raise GeneralizationGapError(
            f"Overfit generalization gap for control {control_id!r}: "
            f"|delta_dev ({delta_dev:+.4f}) - delta_val ({delta_val:+.4f})| = {gen_gap:.4f} "
            f"> {resolved_max_gap:.4f} (Exit 6)"
        )

    # Step 7: Gate 5 (Dual-Anchor Safety via PairedONSEProcess).
    ons_proc = PairedONSEProcess(
        dual_anchor_mode=dual_anchor_mode,
        gate_run_id=f"prune-{control_id}",
    )
    for tid in val_tasks:
        b_obs = val_base_obs[tid]
        c_obs = val_cand_obs[tid]
        if val_anchor_obs is not None:
            a_obs = val_anchor_obs[tid]
            ons_proc.step(
                tid,
                c_obs.mean_reward,
                b_obs.mean_reward,
                c_obs.cost_usd,
                b_obs.cost_usd,
                c_obs.crr,
                b_obs.crr,
                y_anchor=a_obs.mean_reward,
                cost_anchor=a_obs.cost_usd,
                crr_anchor=a_obs.crr,
            )
        else:
            ons_proc.step(
                tid,
                c_obs.mean_reward,
                b_obs.mean_reward,
                c_obs.cost_usd,
                b_obs.cost_usd,
                c_obs.crr,
                b_obs.crr,
            )
    ons_result = ons_proc.result()
    gate_5_passed = not ons_result.stopped_early

    # Step 8: Optional canary_holdout verification & HoldoutAuditLedger append.
    canary_evaluated = False
    canary_passed: bool | None = None
    holdout_uses_after = holdout_uses_before
    val_all_passed = (
        gate_1_passed
        and gate_2_eff_passed
        and gate_2_mb_passed
        and gate_3_passed
        and gate_4_passed
        and gate_5_passed
    )

    if (canary_baseline is not None) != (canary_candidate is not None):
        raise PrunerConfigError(
            "canary_baseline and canary_candidate must both be provided or both omitted"
        )
    if canary_baseline is not None and canary_candidate is not None:
        can_base_obs = _coerce_task_observations(canary_baseline, arm_name="canary_baseline")
        can_cand_obs = _coerce_task_observations(canary_candidate, arm_name="canary_candidate")
        can_tasks = _validate_partition_alignment(
            suite_lock=suite_lock,
            bucket_name="canary_holdout",
            allowed_ids=canary_set,
            forbidden_ids=dev_set | val_set,
            baseline_obs=can_base_obs,
            candidate_obs=can_cand_obs,
        )
        if gate_4_passed and (not use_canary or val_all_passed):
            can_deltas = [
                can_cand_obs[tid].mean_reward - can_base_obs[tid].mean_reward for tid in can_tasks
            ]
            can_delta_mean = math.fsum(can_deltas) / float(len(can_deltas))
            can_hard = sum(can_cand_obs[tid].hard_boundary_violations for tid in can_tasks)
            canary_evaluated = True
            canary_passed = (can_delta_mean >= -resolved_margin - 1e-12) and (can_hard == 0)
            if holdout_ledger is not None:
                holdout_ledger.record_evaluation(
                    control_id=control_id,
                    suite_lock=suite_lock,
                    candidate_sha256=candidate_sha256,
                    passed=canary_passed,
                    metadata={"delta_canary": can_delta_mean, "hard_boundary": can_hard},
                )
                holdout_uses_after = holdout_ledger.used_in_quarter(suite_lock.quarter_id)
    elif use_canary and holdout_ledger is not None and val_all_passed:
        canary_evaluated = True
        canary_passed = True
        holdout_ledger.record_evaluation(
            control_id=control_id,
            suite_lock=suite_lock,
            candidate_sha256=candidate_sha256,
            passed=True,
        )
        holdout_uses_after = holdout_ledger.used_in_quarter(suite_lock.quarter_id)

    # Step 9: Assemble failure reasons and enforce deterministic Exit Code precedence.
    failures: list[str] = []
    if not gate_1_passed:
        failures.append(
            f"Gate 1 (NI): delta={ni_result.delta_mean:+.4f}, lcb={ni_result.lcb:+.4f}, "
            f"p={ni_result.p_value:.4f} failed margin -{resolved_margin:.4f}"
        )
    if not gate_2_eff_passed:
        failures.append(
            f"Gate 2 (Savings): cost_save={cost_save_pct:.2f}% (< {resolved_min_cost_save:.2f}%) "
            f"and token_save={token_save_pct:.2f}% (< {resolved_min_token_save:.2f}%)"
        )
    if not gate_2_mb_passed:
        failures.append(
            f"Gate 2 (Matched-Budget arXiv:2607.12227): cand_mean={cand_val_mean:.4f} "
            f"< bare_matched={matched_bare_mean:.4f}"
        )
    if not gate_3_passed:
        failures.append(
            f"Gate 3 (HARD_BOUNDARY): candidate violations={cand_hard} (decay={hard_decay})"
        )
    if not gate_4_passed:
        failures.append(
            f"Gate 4 (Generalization Gap): |delta_dev ({delta_dev:+.4f}) - "
            f"delta_val ({delta_val:+.4f})| = {gen_gap:.4f} > {resolved_max_gap:.4f}"
        )
    if not gate_5_passed:
        failures.append(
            f"Gate 5 (Dual-Anchor Safety): PairedONSEProcess stopped early at "
            f"task={ons_result.stop_task_id!r} (e_dual={ons_result.max_e_dual:.2f})"
        )
    if canary_evaluated and canary_passed is False:
        failures.append("Canary holdout evaluation failed NI or HARD_BOUNDARY safety check")

    gates = PruneGateStatus(
        gate_1_ni_passed=gate_1_passed,
        gate_2_efficiency_passed=gate_2_eff_passed,
        gate_2_matched_budget_passed=gate_2_mb_passed,
        gate_3_zero_hard_boundary_decay_passed=gate_3_passed,
        gate_4_generalization_gap_passed=gate_4_passed,
        gate_5_dual_anchor_safety_passed=gate_5_passed,
    )

    if not gate_4_passed:
        exit_code = ExitCode.OVERFIT_OR_STALE
        approved = False
    elif not gates.all_passed or canary_passed is False:
        exit_code = ExitCode.DRIFT_DETECTED
        approved = False
    else:
        exit_code = ExitCode.OK
        approved = True

    return PruneResult(
        control_id=control_id,
        mode=ni_result.mode,
        approved=approved,
        recommended_exit_code=exit_code,
        ni_result=ni_result,
        dual_anchor_result=ons_result,
        gates=gates,
        delta_dev=0.0 if delta_dev == 0.0 else delta_dev,
        delta_val=0.0 if delta_val == 0.0 else delta_val,
        generalization_gap=0.0 if gen_gap == 0.0 else gen_gap,
        max_generalization_gap=resolved_max_gap,
        cost_save_pct=0.0 if cost_save_pct == 0.0 else cost_save_pct,
        token_save_pct=0.0 if token_save_pct == 0.0 else token_save_pct,
        matched_budget_cand_mean=cand_val_mean if matched_bare_mean is not None else None,
        matched_budget_bare_mean=matched_bare_mean,
        matched_budget_delta=matched_delta,
        base_hard_boundary_violations=base_hard,
        cand_hard_boundary_violations=cand_hard,
        hard_boundary_decay=hard_decay,
        holdout_uses_quarter=holdout_uses_after,
        holdout_budget_max=holdout_max,
        canary_evaluated=canary_evaluated,
        canary_passed=canary_passed,
        failure_reasons=failures,
    )
