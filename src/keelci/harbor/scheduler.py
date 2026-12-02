"""Paired interleaved counterfactual cell scheduler over changed KeelCI axes.

This module implements:
- ``SchedulerConfigError``: Configuration, axis, or reward validation errors
  mapping to ``ExitCode.USAGE_CONFIG`` (``2``).
- ``map_lock_diff_to_axes``: Maps ``LockDiff.changed_axes`` and diff flags into
  canonical axis codes ``("M", "H", "E", "S")``.
- ``generate_counterfactual_cells``: Generates all :math:`2^n` counterfactual
  bitmask cells (:class:`~keelci.protocols.CounterfactualCell`) for
  :math:`1 \\le n \\le 4`.
- ``CounterfactualScheduler``: Reuses ``00..0`` and ``11..1`` outcomes, filters
  discordant tasks (preserving ``n_disc`` and ``n_total``), and schedules
  remaining cells in paired interleaved round-robin order per task.
- ``HarborCellRunner``: ``CellRunnerProtocol`` adapter loading ``harbor`` lazily
  via ``importlib.import_module`` and classifying Harbor infra failures as
  ``HarborInfraError`` (``ExitCode.INFRA_ERROR`` / ``5``).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib
import inspect
import itertools
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

from pydantic import Field, ValidationError, field_validator

from keelci.core.atif import ATIFValidationError, TrialResult, load_reward_file
from keelci.harbor.plugin import (
    HarborDependencyError,
    HarborInfraError,
    _reject_non_finite_json,
    is_infra_exception,
    normalize_harbor_result_payload,
)
from keelci.manifest.lockfile import LockDiff
from keelci.manifest.schema import StrictModel
from keelci.protocols import (
    CANONICAL_AXIS_ORDER,
    AxisCode,
    CellRunnerProtocol,
    CellTaskOutcome,
    CounterfactualCell,
    KeelCIError,
)

_AXIS_TOKEN_MAP: dict[str, AxisCode] = {
    "M": "M",
    "MODEL": "M",
    "H": "H",
    "HARNESS": "H",
    "E": "E",
    "TOOL_ENV": "E",
    "S": "S",
    "SCORER": "S",
}


class SchedulerConfigError(KeelCIError, ValueError):
    """Raised on invalid counterfactual axis, task, or reward config (Exit 2)."""


@runtime_checkable
class _LegacyRunCellProtocol(Protocol):
    """Compatibility protocol for runners exposing ``run_cell(cell_mask, task_id)``."""

    def run_cell(self, cell_mask: str, task_id: str) -> Any:
        """Execute one counterfactual ``(cell_mask, task_id)`` evaluation."""
        ...


CellRunnerLike = CellRunnerProtocol | _LegacyRunCellProtocol | Callable[[str, str], Any]


def _normalize_axis_sequence(
    axes: Sequence[str],
    *,
    field_name: str = "axes",
) -> tuple[AxisCode, ...]:
    """Normalize axis tokens (canonical or lockfile names) into ``AxisCode`` tuple."""
    if isinstance(axes, (str, bytes, bytearray)) or not isinstance(axes, Sequence):
        raise SchedulerConfigError(
            f"'{field_name}' must be a sequence of axis strings, not {type(axes).__name__}"
        )
    normalized: list[AxisCode] = []
    seen: set[AxisCode] = set()
    for raw_token in axes:
        if not isinstance(raw_token, str) or not raw_token.strip():
            raise SchedulerConfigError(
                f"Invalid empty axis token in '{field_name}': {raw_token!r}"
            )
        mapped = _AXIS_TOKEN_MAP.get(raw_token.strip().upper())
        if mapped is None:
            raise SchedulerConfigError(
                f"Invalid counterfactual axis code in '{field_name}': {raw_token!r}"
            )
        if mapped in seen:
            raise SchedulerConfigError(
                f"Duplicate counterfactual axis code in '{field_name}': {raw_token!r}"
            )
        seen.add(mapped)
        normalized.append(mapped)
    return tuple(normalized)


def _validate_cell_runner(cell_runner: Any) -> None:
    """Verify ``cell_runner`` implements ``run_cell_task``, ``run_cell``, or is callable."""
    if cell_runner is None:
        raise SchedulerConfigError(
            "cell_runner must implement run_cell_task, run_cell, or be callable"
        )
    if (
        callable(getattr(cell_runner, "run_cell_task", None))
        or callable(getattr(cell_runner, "run_cell", None))
        or callable(cell_runner)
    ):
        return
    raise SchedulerConfigError(
        "cell_runner must implement run_cell_task, run_cell, or be callable"
    )


def _invoke_cell_runner(
    cell_runner: CellRunnerLike,
    task_id: str,
    cell: CounterfactualCell,
    baseline_ref: Path | str | None,
    candidate_ref: Path | str | None,
) -> Any:
    """Invoke ``CellRunnerProtocol.run_cell_task``, ``run_cell``, or callable runner."""
    run_cell_task_fn = getattr(cell_runner, "run_cell_task", None)
    if callable(run_cell_task_fn):
        return run_cell_task_fn(
            task_id,
            cell,
            baseline_ref=baseline_ref,
            candidate_ref=candidate_ref,
        )
    run_cell_fn = getattr(cell_runner, "run_cell", None)
    if callable(run_cell_fn):
        return run_cell_fn(cell.cell_id, task_id)
    if callable(cell_runner):
        return cell_runner(cell.cell_id, task_id)
    raise SchedulerConfigError(
        "cell_runner must implement run_cell_task, run_cell, or be callable"
    )


def _normalize_mapping_outcome(
    raw_result: Mapping[str, Any],
    *,
    context: str,
) -> CellTaskOutcome:
    """Normalize a mapping outcome into a validated ``CellTaskOutcome``."""
    _check_mapping_for_infra_error(raw_result, context=context)

    normalized, _ = normalize_harbor_result_payload(raw_result)
    if "reward_path" in raw_result and isinstance(raw_result["reward_path"], (Path, str)):
        reward = _read_reward_file_strict(Path(raw_result["reward_path"]))
    elif "reward" in normalized:
        reward = _validate_unit_reward(normalized["reward"], field_name="reward")
    elif "score" in normalized:
        reward = _validate_unit_reward(normalized["score"], field_name="score")
    elif isinstance(normalized.get("verifier_result"), Mapping):
        rewards_map = normalized["verifier_result"].get("rewards")
        if not isinstance(rewards_map, Mapping) or not rewards_map:
            raise SchedulerConfigError("Missing rewards inside verifier_result")
        reward = _extract_reward_from_mapping(
            rewards_map,
            source="verifier_result.rewards",
        )
    else:
        raise SchedulerConfigError("Harbor cell mapping output is missing reward")

    mapped_cost_usd: float | None = None
    raw_cost = normalized.get("cost_usd")
    if raw_cost is None and isinstance(normalized.get("agent_result"), Mapping):
        raw_cost = normalized["agent_result"].get("cost_usd")
    if raw_cost is not None:
        mapped_cost_usd = _validate_non_negative_float(raw_cost, field_name="cost_usd")
    raw_tid = normalized.get("trial_id") or normalized.get("id")
    trial_id = str(raw_tid) if isinstance(raw_tid, str) and raw_tid.strip() else None
    return CellTaskOutcome(reward=reward, cost_usd=mapped_cost_usd, trial_id=trial_id)


def _reject_bool_int(value: Any, *, field_name: str = "value") -> int:
    """Reject boolean values passed to integer fields."""
    if isinstance(value, bool):
        raise SchedulerConfigError(
            f"Boolean value is not allowed for integer field '{field_name}'"
        )
    if not isinstance(value, int):
        raise SchedulerConfigError(
            f"Expected integer for '{field_name}', got {type(value).__name__}"
        )
    return value


def _validate_finite_float(value: Any, *, field_name: str = "value") -> float:
    """Validate a scalar as a finite non-boolean float and normalize ``-0.0``."""
    if isinstance(value, bool):
        raise SchedulerConfigError(f"Boolean value is not allowed for float field '{field_name}'")
    if not isinstance(value, (int, float)):
        raise SchedulerConfigError(
            f"Expected numeric value for '{field_name}', got {type(value).__name__}"
        )
    try:
        num = float(value)
    except OverflowError as exc:
        raise SchedulerConfigError(
            f"Float value for '{field_name}' overflows IEEE-754 range: {value!r}"
        ) from exc
    if not math.isfinite(num):
        raise SchedulerConfigError(f"Float value for '{field_name}' must be finite, got {value!r}")
    return 0.0 if num == 0.0 else num


def _validate_unit_reward(value: Any, *, field_name: str = "reward") -> float:
    """Validate a finite non-boolean scalar lies inside ``[0.0, 1.0]``."""
    num = _validate_finite_float(value, field_name=field_name)
    if num < 0.0 or num > 1.0:
        raise SchedulerConfigError(f"Field '{field_name}' must be in [0.0, 1.0], got {num!r}")
    return num


def _validate_non_negative_float(value: Any, *, field_name: str = "value") -> float:
    """Validate a finite non-boolean scalar is ``>= 0.0`` and normalize ``-0.0``."""
    num = _validate_finite_float(value, field_name=field_name)
    if num < 0.0:
        raise SchedulerConfigError(f"Field '{field_name}' must be >= 0.0, got {num!r}")
    return num


def _extract_exc_pair(payload: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """Extract ``(exception_type, exception_message)`` from a Harbor result mapping."""
    exc_info = payload.get("exception_info")
    if isinstance(exc_info, Mapping):
        raw_type = exc_info.get("exception_type") or payload.get("exception_type")
        raw_msg = exc_info.get("exception_message") or payload.get("exception_message")
    else:
        raw_type = payload.get("exception_type")
        raw_msg = payload.get("exception_message")
    exc_type = str(raw_type).strip() if isinstance(raw_type, str) and raw_type.strip() else None
    exc_msg = str(raw_msg).strip() if isinstance(raw_msg, str) and raw_msg.strip() else None
    if exc_msg is None and isinstance(payload.get("error"), str):
        err_text = payload["error"].strip()
        exc_msg = err_text if err_text else None
    return exc_type, exc_msg


def _check_mapping_for_infra_error(payload: Mapping[str, Any], *, context: str) -> None:
    """Raise ``HarborInfraError`` if ``payload`` carries an infrastructure failure."""
    exc_type, exc_msg = _extract_exc_pair(payload)
    if (exc_type is not None or exc_msg is not None) and is_infra_exception(exc_type, exc_msg):
        detail = f"{exc_type or 'InfraError'}: {exc_msg or ''}".strip(": ")
        raise HarborInfraError(f"Harbor infrastructure failure in {context}: {detail}")


def _extract_reward_from_mapping(mapping: Mapping[str, Any], *, source: str) -> float:
    """Strictly extract a ``[0.0, 1.0]`` non-boolean reward scalar from a mapping."""
    if not mapping:
        raise SchedulerConfigError(f"Reward mapping in {source} cannot be empty")
    if "passed" in mapping and not isinstance(mapping["passed"], bool):
        raise SchedulerConfigError(
            f"Reward field 'passed' in {source} must be bool, "
            f"got {type(mapping['passed']).__name__}"
        )
    metric_keys = [k for k in mapping if k != "passed"]
    if not metric_keys:
        raise SchedulerConfigError(f"Reward mapping in {source} has no numeric reward key")

    if "reward" in mapping:
        return _validate_unit_reward(mapping["reward"], field_name=f"{source}.reward")
    if "score" in mapping:
        return _validate_unit_reward(mapping["score"], field_name=f"{source}.score")
    if len(metric_keys) == 1:
        sole_key = metric_keys[0]
        return _validate_unit_reward(mapping[sole_key], field_name=f"{source}.{sole_key}")
    raise SchedulerConfigError(f"Ambiguous verifier_result.rewards in {source}")


def _run_awaitable_sync(awaitable: Any) -> Any:
    """Execute an awaitable synchronously, offloading if a loop is already running."""

    def _run_in_fresh_loop() -> Any:
        async def _await_result() -> Any:
            return await awaitable

        coro = _await_result()
        try:
            return asyncio.run(coro)
        except BaseException:
            coro.close()
            raise

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        try:
            return _run_in_fresh_loop()
        except BaseException:
            if inspect.iscoroutine(awaitable):
                awaitable.close()
            raise

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_run_in_fresh_loop)
        try:
            return future.result()
        except BaseException:
            if inspect.iscoroutine(awaitable):
                awaitable.close()
            raise


def _validate_endpoint_outcomes(
    outcomes: Mapping[str, float],
    *,
    field_name: str,
) -> dict[str, float]:
    """Validate a precomputed baseline/candidate reward mapping."""
    if not isinstance(outcomes, Mapping):
        raise SchedulerConfigError(f"'{field_name}' must be a mapping")
    cleaned: dict[str, float] = {}
    for raw_tid, raw_reward in outcomes.items():
        if not isinstance(raw_tid, str) or not raw_tid.strip():
            raise SchedulerConfigError(f"Task ID in '{field_name}' must be a non-empty string")
        tid = raw_tid.strip()
        if tid in cleaned:
            raise SchedulerConfigError(f"Duplicate task ID {tid!r} in '{field_name}'")
        cleaned[tid] = _validate_unit_reward(raw_reward, field_name=f"{field_name}[{tid!r}]")
    return cleaned


def map_lock_diff_to_axes(
    lock_diff: LockDiff,
    *,
    include_scorer: bool = True,
) -> tuple[AxisCode, ...]:
    """Map a ``LockDiff`` into canonical counterfactual axis codes ``("M", "H", "E", "S")``.

    Combines ``lock_diff.changed_axes`` (``MODEL -> M``, ``HARNESS -> H``,
    ``TOOL_ENV -> E``, ``SCORER -> S``) with boolean/tool-contract diff flags so
    manually constructed ``LockDiff`` instances normalize consistently.

    Args:
        lock_diff: Structural lockfile diff between baseline and candidate.
        include_scorer: Whether ``SCORER`` / ``scorer_drift_detected`` is included
            in the returned axis tuple.

    Returns:
        Canonical ordered non-empty tuple of ``AxisCode`` values.

    Raises:
        SchedulerConfigError: If ``changed_axes`` contains an unrecognized token
            or if no changed axes remain after mapping.
    """
    # Step 1: Parse and validate all tokens in lock_diff.changed_axes.
    active: set[AxisCode] = set()
    for raw_token in lock_diff.changed_axes:
        if not isinstance(raw_token, str) or not raw_token.strip():
            raise SchedulerConfigError(f"Invalid empty axis token in LockDiff: {raw_token!r}")
        normalized = raw_token.strip().upper()
        mapped = _AXIS_TOKEN_MAP.get(normalized)
        if mapped is None:
            raise SchedulerConfigError(f"Unrecognized axis token in LockDiff: {raw_token!r}")
        if mapped == "S" and not include_scorer:
            continue
        active.add(mapped)

    # Step 2: Merge explicit boolean / tool-contract change indicators.
    if lock_diff.model_changed:
        active.add("M")
    if lock_diff.harness_changed:
        active.add("H")
    if lock_diff.environment_changed or bool(lock_diff.tool_contract_diffs):
        active.add("E")
    if include_scorer and lock_diff.scorer_drift_detected:
        active.add("S")

    # Step 3: Emit in canonical order ("M", "H", "E", "S").
    ordered = tuple(ax for ax in CANONICAL_AXIS_ORDER if ax in active)
    if not ordered:
        raise SchedulerConfigError("LockDiff specifies zero changed counterfactual axes")
    return ordered


def generate_counterfactual_cells(axes: Sequence[AxisCode]) -> list[CounterfactualCell]:
    """Generate all :math:`2^n` counterfactual cells over ``axes`` in canonical order.

    Args:
        axes: Sequence of 1 to 4 unique valid axis codes in ``{"M", "H", "E", "S"}``.

    Returns:
        List of ``2 ** len(axes)`` ``CounterfactualCell`` instances ordered from
        ``"0" * n`` (baseline) to ``"1" * n`` (candidate).

    Raises:
        SchedulerConfigError: If ``axes`` is empty, has >4 axes, contains
            duplicates, or contains an invalid axis code.
    """
    # Step 1: Validate non-empty, unique, valid axis codes.
    if isinstance(axes, (str, bytes, bytearray)) or not isinstance(axes, Sequence):
        raise SchedulerConfigError(
            f"axes must be a sequence of axis codes, not {type(axes).__name__}"
        )
    if not axes:
        raise SchedulerConfigError("axes must contain at least 1 axis code")
    if len(axes) > len(CANONICAL_AXIS_ORDER):
        raise SchedulerConfigError(
            f"axes cannot contain more than {len(CANONICAL_AXIS_ORDER)} axes, got {len(axes)}"
        )

    seen: set[AxisCode] = set()
    for raw_ax in axes:
        if raw_ax not in CANONICAL_AXIS_ORDER:
            raise SchedulerConfigError(f"Invalid counterfactual axis code: {raw_ax!r}")
        if raw_ax in seen:
            raise SchedulerConfigError(f"Duplicate counterfactual axis code: {raw_ax!r}")
        seen.add(raw_ax)

    # Step 2: Canonicalize axis order and build 2^n cells.
    canonical_axes: tuple[AxisCode, ...] = tuple(
        ax for ax in CANONICAL_AXIS_ORDER if ax in seen
    )
    cells: list[CounterfactualCell] = []
    for bits in itertools.product((0, 1), repeat=len(canonical_axes)):
        cell_id = "".join(str(b) for b in bits)
        active_axes = tuple(
            ax for ax, bit in zip(canonical_axes, bits, strict=True) if bit == 1
        )
        cells.append(
            CounterfactualCell(
                cell_id=cell_id,
                axes=canonical_axes,
                bits=bits,
                active_axes=active_axes,
                is_baseline=all(b == 0 for b in bits),
                is_candidate=all(b == 1 for b in bits),
            )
        )
    return cells


class CounterfactualScheduleResult(StrictModel):
    """Structured outcome of a paired interleaved counterfactual cell schedule."""

    axes: list[AxisCode]
    cells: list[str]
    reused_cells: list[str] = Field(default_factory=list)
    scheduled_cells: list[str] = Field(default_factory=list)
    task_ids: list[str]
    discordant_task_ids: list[str] = Field(default_factory=list)
    n_disc: int = Field(ge=0)
    n_total: int = Field(ge=0)
    outcomes_by_task: dict[str, dict[str, float]] = Field(default_factory=dict)
    execution_order: list[tuple[str, str]] = Field(default_factory=list)
    total_executions: int = Field(default=0, ge=0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)

    @field_validator("n_disc", "n_total", "total_executions", mode="before")
    @classmethod
    def _check_int_fields(cls, value: Any, info: Any) -> int:
        return _reject_bool_int(value, field_name=str(info.field_name))

    @field_validator("total_cost_usd", mode="before")
    @classmethod
    def _check_total_cost(cls, value: Any) -> float:
        cost = _validate_finite_float(value, field_name="total_cost_usd")
        if cost < 0.0:
            raise SchedulerConfigError(f"total_cost_usd must be >= 0.0, got {cost!r}")
        return cost

    @field_validator("outcomes_by_task", mode="before")
    @classmethod
    def _check_outcomes_by_task(cls, value: Any) -> dict[str, dict[str, float]]:
        if not isinstance(value, Mapping):
            raise SchedulerConfigError("outcomes_by_task must be a mapping")
        validated: dict[str, dict[str, float]] = {}
        for tid, cell_map in value.items():
            if not isinstance(cell_map, Mapping):
                raise SchedulerConfigError(f"outcomes_by_task[{tid!r}] must be a mapping")
            validated[str(tid)] = {
                str(cell_id): _validate_unit_reward(
                    reward_val,
                    field_name=f"outcomes_by_task[{tid!r}][{cell_id!r}]",
                )
                for cell_id, reward_val in cell_map.items()
            }
        return validated


class CounterfactualScheduler:
    """Schedules :math:`2^n` counterfactual cells in paired interleaved round-robin order."""

    def schedule_and_run(
        self,
        *,
        task_ids: Sequence[str],
        cell_runner: CellRunnerLike,
        axes: Sequence[AxisCode] | None = None,
        lock_diff: LockDiff | None = None,
        baseline_outcomes: Mapping[str, float] | None = None,
        candidate_outcomes: Mapping[str, float] | None = None,
        baseline_ref: Path | str | None = None,
        candidate_ref: Path | str | None = None,
        discordant_only: bool = True,
        discordant_tol: float = 1e-9,
        replicates: int = 1,
        rotate_round_robin: bool = True,
        include_scorer: bool = True,
        total_tasks: int | None = None,
    ) -> CounterfactualScheduleResult:
        """Schedule and execute counterfactual cells across ``task_ids``.

        Reuses ``baseline_outcomes`` (``00..0``) and ``candidate_outcomes``
        (``11..1``) whenever provided without invoking ``cell_runner`` for those
        cells. When ``discordant_only=True`` and both endpoint outcomes are
        available for all tasks, intermediate swaps execute exclusively on
        discordant tasks (``abs(cand - base) > discordant_tol``), while always
        recording both ``n_disc`` and ``n_total``. Remaining cells for each task
        execute back-to-back in rotated round-robin order.

        Args:
            task_ids: Ordered, non-empty, unique sequence of task IDs.
            cell_runner: ``CellRunnerProtocol`` implementation executing each cell.
            axes: Explicit changed axes in ``{"M", "H", "E", "S"}``.
            lock_diff: Optional ``LockDiff`` mapped via ``map_lock_diff_to_axes``.
            baseline_outcomes: Optional precomputed ``00..0`` rewards per ``task_id``.
            candidate_outcomes: Optional precomputed ``11..1`` rewards per ``task_id``.
            baseline_ref: Optional baseline artifact reference passed to ``cell_runner``.
            candidate_ref: Optional candidate artifact reference passed to ``cell_runner``.
            discordant_only: If ``True`` and both endpoint outcomes exist, run swaps
                only on discordant tasks.
            discordant_tol: Non-negative threshold separating concordant vs discordant.
            replicates: Number of runner evaluations per ``(task_id, cell)`` (>= 1).
            rotate_round_robin: Rotate per-task cell execution order by ``task_idx``.
            include_scorer: Passed through to ``map_lock_diff_to_axes`` when
                ``lock_diff`` is supplied.
            total_tasks: Optional total suite size (>= ``len(task_ids)``) when
                only a discordant subset is passed in ``task_ids``.

        Returns:
            ``CounterfactualScheduleResult`` ready for Shapley-Taylor attribution.

        Raises:
            SchedulerConfigError: On invalid axes, task IDs, tolerances, replicates,
                or invalid/non-finite runner rewards (``ExitCode.USAGE_CONFIG`` / ``2``).
            HarborDependencyError: Propagated directly if Harbor is missing (``Exit 5``).
            HarborInfraError: On infrastructure failures during cell execution (``Exit 5``).
        """
        # Step 1: Resolve axes -> 2^n cells and validate scheduler parameters.
        _validate_cell_runner(cell_runner)
        if axes is not None and (
            isinstance(axes, (str, bytes, bytearray)) or not isinstance(axes, Sequence)
        ):
            raise SchedulerConfigError(
                f"axes must be a sequence of axis codes, not {type(axes).__name__}"
            )
        if (axes is None) == (lock_diff is None):
            raise SchedulerConfigError("Provide exactly one of 'axes' or 'lock_diff'")
        if lock_diff is not None and not isinstance(lock_diff, LockDiff):
            raise SchedulerConfigError(
                f"lock_diff must be a LockDiff instance, got {type(lock_diff).__name__}"
            )
        resolved_axes = (
            map_lock_diff_to_axes(lock_diff, include_scorer=include_scorer)
            if lock_diff is not None
            else tuple(axes or ())
        )
        cells = generate_counterfactual_cells(resolved_axes)
        canonical_axes = list(cells[0].axes)
        n_axes = len(canonical_axes)
        base_cell_id = "0" * n_axes
        cand_cell_id = "1" * n_axes

        if (
            task_ids is None
            or isinstance(task_ids, (str, bytes, bytearray))
            or not isinstance(task_ids, Sequence)
        ):
            raise SchedulerConfigError(
                "task_ids must be a non-empty sequence of task ID strings"
            )
        if not task_ids:
            raise SchedulerConfigError("task_ids must be a non-empty sequence")
        clean_task_ids: list[str] = []
        seen_tasks: set[str] = set()
        for raw_tid in task_ids:
            if not isinstance(raw_tid, str) or not raw_tid.strip():
                raise SchedulerConfigError(f"Invalid empty task_id: {raw_tid!r}")
            tid = raw_tid.strip()
            if tid in seen_tasks:
                raise SchedulerConfigError(f"Duplicate task_id in task_ids: {tid!r}")
            seen_tasks.add(tid)
            clean_task_ids.append(tid)

        clean_total_tasks: int | None = None
        if total_tasks is not None:
            clean_total_tasks = _reject_bool_int(total_tasks, field_name="total_tasks")
            if clean_total_tasks < len(clean_task_ids):
                raise SchedulerConfigError(
                    f"total_tasks ({clean_total_tasks}) must be >= len(task_ids) "
                    f"({len(clean_task_ids)})"
                )

        rep_count = _reject_bool_int(replicates, field_name="replicates")
        if rep_count < 1:
            raise SchedulerConfigError(f"replicates must be >= 1, got {rep_count!r}")

        tol = _validate_finite_float(discordant_tol, field_name="discordant_tol")
        if tol < 0.0:
            raise SchedulerConfigError(f"discordant_tol must be >= 0.0, got {tol!r}")

        base_map = (
            _validate_endpoint_outcomes(baseline_outcomes, field_name="baseline_outcomes")
            if baseline_outcomes is not None
            else {}
        )
        cand_map = (
            _validate_endpoint_outcomes(candidate_outcomes, field_name="candidate_outcomes")
            if candidate_outcomes is not None
            else {}
        )

        # Step 2: Populate reused endpoint outcomes and identify discordant tasks.
        outcomes_by_task: dict[str, dict[str, float]] = {tid: {} for tid in clean_task_ids}
        reused_cell_ids: set[str] = set()
        for tid in clean_task_ids:
            if tid in base_map:
                outcomes_by_task[tid][base_cell_id] = base_map[tid]
                reused_cell_ids.add(base_cell_id)
            if tid in cand_map:
                outcomes_by_task[tid][cand_cell_id] = cand_map[tid]
                reused_cell_ids.add(cand_cell_id)

        both_endpoints_supplied = all(
            base_cell_id in outcomes_by_task[tid] and cand_cell_id in outcomes_by_task[tid]
            for tid in clean_task_ids
        )
        if discordant_only and both_endpoints_supplied:
            discordant_task_ids = [
                tid
                for tid in clean_task_ids
                if abs(outcomes_by_task[tid][cand_cell_id] - outcomes_by_task[tid][base_cell_id])
                > tol
            ]
            target_tasks = discordant_task_ids
        else:
            discordant_task_ids = []
            target_tasks = clean_task_ids

        # Step 3: Execute remaining cells in task-outer paired interleaved round-robin order.
        executed_cell_ids: set[str] = set()
        execution_order: list[tuple[str, str]] = []
        total_executions = 0
        total_cost_usd = 0.0

        for task_idx, tid in enumerate(target_tasks):
            cells_to_run: list[CounterfactualCell] = []
            for cell in cells:
                if cell.cell_id in outcomes_by_task[tid]:
                    continue
                cells_to_run.append(cell)

            if not cells_to_run:
                continue

            if rotate_round_robin and len(cells_to_run) > 1:
                offset = task_idx % len(cells_to_run)
                ordered_cells = cells_to_run[offset:] + cells_to_run[:offset]
            else:
                ordered_cells = cells_to_run

            for cell in ordered_cells:
                rep_rewards: list[float] = []
                for rep_idx in range(rep_count):
                    try:
                        raw_outcome = _invoke_cell_runner(
                            cell_runner,
                            tid,
                            cell,
                            baseline_ref,
                            candidate_ref,
                        )
                    except (HarborDependencyError, HarborInfraError, SchedulerConfigError):
                        raise
                    except Exception as exc:
                        exc_type = type(exc).__name__
                        exc_msg = str(exc)
                        if is_infra_exception(exc_type, exc_msg):
                            raise HarborInfraError(
                                f"Harbor infrastructure failure on ({tid}, {cell.cell_id}): "
                                f"{exc_type}: {exc_msg}"
                            ) from exc
                        raise HarborInfraError(
                            f"Cell runner failed on ({tid}, {cell.cell_id}): {exc_type}: {exc_msg}"
                        ) from exc

                    if isinstance(raw_outcome, Mapping):
                        raw_outcome = _normalize_mapping_outcome(
                            raw_outcome,
                            context=f"cell ({tid}, {cell.cell_id})",
                        )

                    if isinstance(raw_outcome, CellTaskOutcome):
                        if (
                            raw_outcome.exception_type is not None
                            or raw_outcome.exception_message is not None
                        ) and is_infra_exception(
                            raw_outcome.exception_type,
                            raw_outcome.exception_message,
                        ):
                            detail = (
                                f"{raw_outcome.exception_type or 'InfraError'}: "
                                f"{raw_outcome.exception_message or ''}"
                            ).strip(": ")
                            raise HarborInfraError(
                                f"Harbor infrastructure failure on ({tid}, {cell.cell_id}): "
                                f"{detail}"
                            )
                        reward_val = _validate_unit_reward(
                            raw_outcome.reward,
                            field_name=f"outcome[{tid!r}][{cell.cell_id!r}][{rep_idx}].reward",
                        )
                        if raw_outcome.cost_usd is not None:
                            cost_val = _validate_finite_float(
                                raw_outcome.cost_usd,
                                field_name=(
                                    f"outcome[{tid!r}][{cell.cell_id!r}][{rep_idx}].cost_usd"
                                ),
                            )
                            if cost_val < 0.0:
                                raise SchedulerConfigError(
                                    f"cost_usd must be >= 0.0, got {cost_val!r}"
                                )
                            total_cost_usd += cost_val
                            if not math.isfinite(total_cost_usd):
                                raise SchedulerConfigError(
                                    f"Accumulated total_cost_usd overflowed IEEE-754 finite range "
                                    f"at ({tid}, {cell.cell_id})"
                                )
                    else:
                        reward_val = _validate_unit_reward(
                            raw_outcome,
                            field_name=f"outcome[{tid!r}][{cell.cell_id!r}][{rep_idx}]",
                        )

                    rep_rewards.append(reward_val)
                    execution_order.append((tid, cell.cell_id))
                    total_executions += 1
                    executed_cell_ids.add(cell.cell_id)

                mean_reward = sum(rep_rewards) / len(rep_rewards)
                outcomes_by_task[tid][cell.cell_id] = 0.0 if mean_reward == 0.0 else mean_reward

        # Step 4: Finalize discordant task count when endpoint cells were collected live.
        if not (discordant_only and both_endpoints_supplied):
            discordant_task_ids = [
                tid
                for tid in clean_task_ids
                if base_cell_id in outcomes_by_task[tid]
                and cand_cell_id in outcomes_by_task[tid]
                and abs(outcomes_by_task[tid][cand_cell_id] - outcomes_by_task[tid][base_cell_id])
                > tol
            ]

        all_cell_ids = [c.cell_id for c in cells]
        reused_cells = [
            cid
            for cid in all_cell_ids
            if cid in reused_cell_ids and cid not in executed_cell_ids
        ]
        scheduled_cells = [cid for cid in all_cell_ids if cid in executed_cell_ids]

        if not math.isfinite(total_cost_usd):
            raise SchedulerConfigError(
                f"Accumulated total_cost_usd must be finite, got {total_cost_usd!r}"
            )
        try:
            return CounterfactualScheduleResult(
                axes=canonical_axes,
                cells=all_cell_ids,
                reused_cells=reused_cells,
                scheduled_cells=scheduled_cells,
                task_ids=clean_task_ids,
                discordant_task_ids=discordant_task_ids,
                n_disc=len(discordant_task_ids),
                n_total=(
                    clean_total_tasks if clean_total_tasks is not None else len(clean_task_ids)
                ),
                outcomes_by_task=outcomes_by_task,
                execution_order=execution_order,
                total_executions=total_executions,
                total_cost_usd=0.0 if total_cost_usd == 0.0 else total_cost_usd,
            )
        except (ValidationError, ValueError) as exc:
            if isinstance(exc, SchedulerConfigError):
                raise
            raise SchedulerConfigError(
                f"Invalid counterfactual schedule result: {exc}"
            ) from exc


def _read_reward_file_strict(reward_path: Path) -> float:
    """Read a trial ``reward.json`` via ``load_reward_file`` while strictly rejecting booleans."""
    try:
        raw_text = reward_path.read_text(encoding="utf-8")
        raw_json = json.loads(raw_text, parse_constant=_reject_non_finite_json)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise SchedulerConfigError(f"Invalid reward JSON in {reward_path}: {exc}") from exc

    if isinstance(raw_json, bool):
        raise SchedulerConfigError(f"Boolean reward scalar is not allowed in {reward_path}")
    if isinstance(raw_json, Mapping):
        for key in ("reward", "score"):
            if key in raw_json and isinstance(raw_json[key], bool):
                raise SchedulerConfigError(
                    f"Boolean reward value for {key!r} is not allowed in {reward_path}"
                )
        non_passed = [k for k in raw_json if k != "passed"]
        if len(non_passed) == 1 and isinstance(raw_json[non_passed[0]], bool):
            raise SchedulerConfigError(
                f"Boolean reward value for {non_passed[0]!r} is not allowed in {reward_path}"
            )

    try:
        payload = load_reward_file(reward_path)
    except ATIFValidationError as exc:
        raise SchedulerConfigError(f"Invalid reward file {reward_path}: {exc}") from exc
    return _validate_unit_reward(payload.reward, field_name=str(reward_path))


def _extract_outcome_from_trial_dir(trial_dir: Path) -> CellTaskOutcome:
    """Extract normalized ``CellTaskOutcome`` from a Harbor trial directory on disk."""
    result_path = trial_dir / "result.json"
    trial_id: str | None = None
    cost_usd: float | None = None
    trial_result: TrialResult | None = None

    if result_path.is_file():
        try:
            raw_text = result_path.read_text(encoding="utf-8")
            raw_result = json.loads(raw_text, parse_constant=_reject_non_finite_json)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise SchedulerConfigError(f"Invalid result JSON in {result_path}: {exc}") from exc
        if not isinstance(raw_result, Mapping):
            raise SchedulerConfigError(f"Trial result {result_path} must be a JSON object")

        _check_mapping_for_infra_error(raw_result, context=str(result_path))

        normalized, _ = normalize_harbor_result_payload(raw_result)
        try:
            trial_result = TrialResult.model_validate(normalized)
        except Exception as exc:
            raise SchedulerConfigError(f"Invalid TrialResult in {result_path}: {exc}") from exc

        trial_id = trial_result.id or trial_result.trial_name
        if trial_result.agent_result is not None and trial_result.agent_result.cost_usd is not None:
            cost_usd = _validate_non_negative_float(
                trial_result.agent_result.cost_usd,
                field_name=f"{result_path}.agent_result.cost_usd",
            )

    reward_path = trial_dir / "verifier" / "reward.json"
    if not reward_path.is_file():
        reward_path = trial_dir / "reward.json"

    if reward_path.is_file():
        reward = _read_reward_file_strict(reward_path)
    elif (
        trial_result is not None
        and trial_result.verifier_result is not None
        and trial_result.verifier_result.rewards is not None
    ):
        reward = _extract_reward_from_mapping(
            trial_result.verifier_result.rewards,
            source=f"{result_path}#verifier_result.rewards",
        )
    else:
        raise SchedulerConfigError(
            f"Trial directory {trial_dir} is missing reward.json and verifier_result.rewards"
        )

    return CellTaskOutcome(reward=reward, cost_usd=cost_usd, trial_id=trial_id)


class HarborCellRunner:
    """``CellRunnerProtocol`` adapter lazily loading ``harbor`` via ``importlib``."""

    def __init__(
        self,
        *,
        sdk_module_name: str = "harbor.job",
        job_executor: Callable[..., Any] | None = None,
        output_root: Path | None = None,
    ) -> None:
        if not isinstance(sdk_module_name, str) or not sdk_module_name.strip():
            raise SchedulerConfigError("sdk_module_name must be a non-empty string")
        self._sdk_module_name = sdk_module_name.strip()
        self._job_executor = job_executor
        self._output_root = output_root

    def _resolve_executor(self) -> Callable[..., Any]:
        """Return injected ``job_executor`` or lazily import the Harbor cell runner."""
        if self._job_executor is not None:
            return self._job_executor
        try:
            module = importlib.import_module(self._sdk_module_name)
        except ImportError as exc:
            raise HarborDependencyError(
                f"Harbor SDK module {self._sdk_module_name!r} is unavailable. "
                "Install optional 'keelci[harbor]' to run live counterfactual cells."
            ) from exc
        for attr_name in ("run_cell_task", "run_trial", "run_job"):
            candidate = getattr(module, attr_name, None)
            if callable(candidate):
                return cast(Callable[..., Any], candidate)
        raise HarborDependencyError(
            f"Harbor module {self._sdk_module_name!r} exposes no cell runner callable"
        )

    def _invoke_executor(
        self,
        executor: Callable[..., Any],
        task_id: str,
        cell: CounterfactualCell,
        baseline_ref: Path | str | None,
        candidate_ref: Path | str | None,
    ) -> Any:
        """Call sync or async cell executor with compatible keyword arguments."""
        kwargs: dict[str, Any] = {
            "task_id": task_id,
            "cell": cell,
            "baseline_ref": baseline_ref,
            "candidate_ref": candidate_ref,
        }
        if self._output_root is not None:
            kwargs["output_root"] = self._output_root

        try:
            sig = inspect.signature(executor)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if not accepts_var_kw:
                kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
        except (TypeError, ValueError):
            pass

        result = executor(**kwargs)
        if inspect.isawaitable(result):
            return _run_awaitable_sync(result)
        return result

    def _normalize_executor_output(self, raw_result: Any) -> CellTaskOutcome:
        """Normalize scalar, ``CellTaskOutcome``, ``Path``, or dict into ``CellTaskOutcome``."""
        if isinstance(raw_result, CellTaskOutcome):
            if (
                raw_result.exception_type is not None
                or raw_result.exception_message is not None
            ) and is_infra_exception(raw_result.exception_type, raw_result.exception_message):
                raise HarborInfraError(
                    f"Harbor infrastructure failure: {raw_result.exception_type or 'InfraError'}: "
                    f"{raw_result.exception_message or ''}".strip(": ")
                )
            reward = _validate_unit_reward(raw_result.reward, field_name="reward")
            cost_usd = (
                _validate_non_negative_float(raw_result.cost_usd, field_name="cost_usd")
                if raw_result.cost_usd is not None
                else None
            )
            return CellTaskOutcome(
                reward=reward,
                cost_usd=cost_usd,
                trial_id=raw_result.trial_id,
                exception_type=raw_result.exception_type,
                exception_message=raw_result.exception_message,
                metadata=raw_result.metadata,
            )

        if isinstance(raw_result, Path):
            return _extract_outcome_from_trial_dir(raw_result)

        if isinstance(raw_result, Mapping):
            return _normalize_mapping_outcome(raw_result, context="Harbor cell output")

        reward_val = _validate_unit_reward(raw_result, field_name="reward")
        return CellTaskOutcome(reward=reward_val)

    def run_cell_task(
        self,
        task_id: str,
        cell: CounterfactualCell,
        *,
        baseline_ref: Path | str | None = None,
        candidate_ref: Path | str | None = None,
    ) -> CellTaskOutcome:
        """Execute one counterfactual ``(task_id, cell)`` evaluation via Harbor or mock.

        Args:
            task_id: Target evaluation task identifier.
            cell: Counterfactual axis combination descriptor.
            baseline_ref: Optional baseline job/lock reference.
            candidate_ref: Optional candidate job/lock reference.

        Returns:
            Validated ``CellTaskOutcome`` with finite ``[0.0, 1.0]`` reward.

        Raises:
            HarborDependencyError: If Harbor SDK is missing and no ``job_executor``
                was injected (``ExitCode.INFRA_ERROR`` / ``5``).
            HarborInfraError: On runtime or trial-level infrastructure exceptions
                classified via ``is_infra_exception`` (``Exit 5``).
            SchedulerConfigError: If returned artifacts/rewards are invalid (``Exit 2``).
        """
        executor = self._resolve_executor()
        try:
            raw_result = self._invoke_executor(
                executor,
                task_id,
                cell,
                baseline_ref,
                candidate_ref,
            )
        except (HarborDependencyError, HarborInfraError, SchedulerConfigError):
            raise
        except Exception as exc:
            exc_type = type(exc).__name__
            exc_msg = str(exc)
            if is_infra_exception(exc_type, exc_msg):
                raise HarborInfraError(
                    f"Harbor infrastructure failure on ({task_id}, {cell.cell_id}): "
                    f"{exc_type}: {exc_msg}"
                ) from exc
            raise HarborInfraError(
                f"Harbor cell execution failed on ({task_id}, {cell.cell_id}): "
                f"{exc_type}: {exc_msg}"
            ) from exc

        return self._normalize_executor_output(raw_result)


def schedule_counterfactual_cells(
    *,
    task_ids: Sequence[str],
    cell_runner: CellRunnerLike | None = None,
    runner: CellRunnerLike | None = None,
    axes: Sequence[str] | None = None,
    changed_axes: Sequence[str] | None = None,
    lock_diff: LockDiff | Mapping[str, Any] | None = None,
    baseline_outcomes: Mapping[str, float] | None = None,
    candidate_outcomes: Mapping[str, float] | None = None,
    baseline_ref: Path | str | None = None,
    candidate_ref: Path | str | None = None,
    discordant_only: bool = True,
    discordant_tol: float = 1e-9,
    replicates: int = 1,
    rotate_round_robin: bool = True,
    include_scorer: bool = True,
    total_tasks: int | None = None,
) -> CounterfactualScheduleResult:
    """Module-level convenience entrypoint wrapping :class:`CounterfactualScheduler`.

    Supports both ``cell_runner`` and ``runner`` aliases, ``axes`` /
    ``changed_axes`` (including full axis names like ``"MODEL"``), optional
    ``lock_diff`` (reconciled against any supplied ``axes``/``changed_axes``),
    ``total_tasks``, and automatic inference of ``effective_task_ids`` when
    ``task_ids`` is an empty sequence and both ``baseline_outcomes`` and
    ``candidate_outcomes`` are non-empty mappings with identical keys.
    """
    if cell_runner is not None and runner is not None and cell_runner is not runner:
        raise SchedulerConfigError(
            "Provide either 'cell_runner' or 'runner', not different objects"
        )
    resolved_runner = cell_runner if cell_runner is not None else runner
    if resolved_runner is None:
        raise SchedulerConfigError("Either 'cell_runner' or 'runner' must be provided")
    _validate_cell_runner(resolved_runner)

    resolved_lock_diff: LockDiff | None
    if lock_diff is None:
        resolved_lock_diff = None
    elif isinstance(lock_diff, LockDiff):
        resolved_lock_diff = lock_diff
    elif isinstance(lock_diff, Mapping):
        try:
            resolved_lock_diff = LockDiff.model_validate(lock_diff)
        except ValidationError as exc:
            raise SchedulerConfigError(f"Invalid lock_diff mapping: {exc}") from exc
    else:
        raise SchedulerConfigError(
            f"lock_diff must be a LockDiff or Mapping, got {type(lock_diff).__name__}"
        )

    norm_axes = (
        _normalize_axis_sequence(axes, field_name="axes")
        if axes is not None
        else None
    )
    norm_changed_axes = (
        _normalize_axis_sequence(changed_axes, field_name="changed_axes")
        if changed_axes is not None
        else None
    )
    if (
        norm_axes is not None
        and norm_changed_axes is not None
        and set(norm_axes) != set(norm_changed_axes)
    ):
        raise SchedulerConfigError(
            f"Conflicting 'axes' {list(norm_axes)!r} and 'changed_axes' "
            f"{list(norm_changed_axes)!r}"
        )

    supplied_axes = norm_axes if norm_axes is not None else norm_changed_axes
    resolved_axes: tuple[AxisCode, ...] | None = None
    if resolved_lock_diff is not None:
        lock_axes = map_lock_diff_to_axes(
            resolved_lock_diff,
            include_scorer=include_scorer,
        )
        if supplied_axes is not None and set(lock_axes) != set(supplied_axes):
            raise SchedulerConfigError(
                f"Conflicting 'lock_diff' axes {list(lock_axes)!r} and supplied axes "
                f"{list(supplied_axes)!r}"
            )
    else:
        if supplied_axes is None:
            raise SchedulerConfigError("Provide 'lock_diff' or 'axes'")
        resolved_axes = supplied_axes

    if (
        task_ids is None
        or isinstance(task_ids, (str, bytes, bytearray))
        or not isinstance(task_ids, Sequence)
    ):
        raise SchedulerConfigError("task_ids must be a sequence of task ID strings")

    effective_task_ids: Sequence[str]
    if len(task_ids) == 0 and baseline_outcomes is not None and candidate_outcomes is not None:
        base_map = _validate_endpoint_outcomes(
            baseline_outcomes,
            field_name="baseline_outcomes",
        )
        cand_map = _validate_endpoint_outcomes(
            candidate_outcomes,
            field_name="candidate_outcomes",
        )
        if base_map and cand_map:
            if set(base_map) != set(cand_map):
                raise SchedulerConfigError(
                    "Cannot infer task_ids from mismatched baseline_outcomes and "
                    "candidate_outcomes keys"
                )
            effective_task_ids = sorted(base_map)
        else:
            effective_task_ids = task_ids
    else:
        effective_task_ids = task_ids

    return CounterfactualScheduler().schedule_and_run(
        task_ids=effective_task_ids,
        cell_runner=resolved_runner,
        axes=resolved_axes,
        lock_diff=resolved_lock_diff,
        baseline_outcomes=baseline_outcomes,
        candidate_outcomes=candidate_outcomes,
        baseline_ref=baseline_ref,
        candidate_ref=candidate_ref,
        discordant_only=discordant_only,
        discordant_tol=discordant_tol,
        replicates=replicates,
        rotate_round_robin=rotate_round_robin,
        include_scorer=include_scorer,
        total_tasks=total_tasks,
    )
