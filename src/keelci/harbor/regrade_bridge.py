"""Zero-AI-spend Harbor ``regrade`` bridge for Tier-1 scorer-drift isolation.

This module implements:
- ``RegradeInputError``: Configuration, job-directory, or reward validation errors
  mapping to ``ExitCode.USAGE_CONFIG`` (``2``).
- ``load_job_task_rewards`` / ``load_duckdb_task_rewards``: Strict, non-mutating
  task reward loaders supporting Harbor ``0.26.0`` ``result.json`` normalization,
  nested/flat ``reward.json``, multi-replicate mean aggregation, and ``Exit 5``
  infrastructure exception detection via ``is_infra_exception``.
- ``HarborRegradeRunner``: ``RegradeRunnerProtocol`` adapter invoking Harbor's
  ``regrade`` SDK (lazily via ``importlib.import_module``) or ``harbor job regrade``
  CLI subprocess against a staged temporary copy so baseline artifacts stay intact.
- ``isolate_scorer_drift``: Compares baseline vs regraded task rewards at ``$0`` AI
  spend and returns ``RegradeIsolationResult`` (``SCORER_DRIFT`` / ``Exit 3`` or
  ``NO_SCORER_DRIFT`` / ``Exit 0``).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib
import inspect
import json
import math
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import Field, ValidationError, field_validator

from keelci.core.atif import DuckDBTrajectoryStore, TrialResult
from keelci.harbor.plugin import (
    HarborDependencyError,
    HarborInfraError,
    _reject_non_finite_json,
    is_infra_exception,
    normalize_harbor_result_payload,
)
from keelci.manifest.lockfile import LockDiff
from keelci.manifest.schema import StrictModel
from keelci.protocols import ExitCode, KeelCIError, RegradeRunnerProtocol


class RegradeInputError(KeelCIError, ValueError):
    """Raised when regrade inputs, job artifacts, or rewards are invalid (Exit 2)."""


def _reject_bool_int(value: Any, *, field_name: str = "value") -> int:
    """Reject booleans before integer coercion."""
    if isinstance(value, bool):
        raise RegradeInputError(f"Boolean value is not allowed for integer field '{field_name}'")
    if not isinstance(value, int):
        raise RegradeInputError(
            f"Expected integer for '{field_name}', got {type(value).__name__}"
        )
    return value


def _validate_finite_float(value: Any, *, field_name: str = "value") -> float:
    """Validate a scalar as a finite non-boolean float and normalize ``-0.0``."""
    if isinstance(value, bool):
        raise RegradeInputError(f"Boolean value is not allowed for float field '{field_name}'")
    if not isinstance(value, (int, float)):
        raise RegradeInputError(
            f"Expected numeric value for '{field_name}', got {type(value).__name__}"
        )
    try:
        num = float(value)
    except OverflowError as exc:
        raise RegradeInputError(
            f"Float value for '{field_name}' overflows IEEE-754 range: {value!r}"
        ) from exc
    if not math.isfinite(num):
        raise RegradeInputError(f"Float value for '{field_name}' must be finite, got {value!r}")
    return 0.0 if num == 0.0 else num


def _validate_unit_reward(value: Any, *, field_name: str = "reward") -> float:
    """Validate a finite non-boolean scalar lies inside ``[0.0, 1.0]``."""
    num = _validate_finite_float(value, field_name=field_name)
    if num < 0.0 or num > 1.0:
        raise RegradeInputError(f"Field '{field_name}' must be in [0.0, 1.0], got {num!r}")
    return num


def _validate_reward_mapping(
    rewards: Mapping[str, Any],
    *,
    field_name: str = "rewards",
) -> dict[str, float]:
    """Validate a non-empty ``task_id -> reward`` mapping and normalize ``-0.0``."""
    if not isinstance(rewards, Mapping) or not rewards:
        raise RegradeInputError(f"'{field_name}' must be a non-empty mapping")
    cleaned: dict[str, float] = {}
    for raw_task_id, raw_reward in sorted(rewards.items(), key=lambda item: str(item[0])):
        if not isinstance(raw_task_id, str) or not raw_task_id.strip():
            raise RegradeInputError(f"Task ID in '{field_name}' must be a non-empty string")
        tid = raw_task_id.strip()
        if tid in cleaned:
            raise RegradeInputError(f"Duplicate task ID {tid!r} in '{field_name}'")
        cleaned[tid] = _validate_unit_reward(raw_reward, field_name=f"{field_name}[{tid!r}]")
    return cleaned


class RegradeIsolationResult(StrictModel):
    """Structured result of ``$0`` Tier-1 scorer-drift isolation via ``regrade``."""

    status: Literal["SCORER_DRIFT", "NO_SCORER_DRIFT"]
    recommended_exit_code: int
    shifted_tasks: list[str] = Field(default_factory=list)
    reward_deltas: dict[str, float] = Field(default_factory=dict)
    baseline_rewards: dict[str, float] = Field(default_factory=dict)
    regraded_rewards: dict[str, float] = Field(default_factory=dict)
    missing_in_regrade: list[str] = Field(default_factory=list)
    extra_in_regrade: list[str] = Field(default_factory=list)
    evaluated_tasks: int = Field(default=0, ge=0)
    lock_scorer_changed: bool = False
    tolerance: float = Field(default=1e-9, ge=0.0)
    ai_spend_usd: float = Field(default=0.0, ge=0.0, le=0.0)

    @field_validator("recommended_exit_code", "evaluated_tasks", mode="before")
    @classmethod
    def _check_int_fields(cls, value: Any, info: Any) -> int:
        return _reject_bool_int(value, field_name=str(info.field_name))

    @field_validator("tolerance", mode="before")
    @classmethod
    def _check_tolerance(cls, value: Any) -> float:
        tol = _validate_finite_float(value, field_name="tolerance")
        if tol < 0.0:
            raise RegradeInputError(f"tolerance must be >= 0.0, got {tol!r}")
        return tol

    @field_validator("ai_spend_usd", mode="before")
    @classmethod
    def _check_zero_ai_spend(cls, value: Any) -> float:
        spend = _validate_finite_float(value, field_name="ai_spend_usd")
        if spend != 0.0:
            raise RegradeInputError(f"ai_spend_usd must remain 0.0 for regrade, got {spend!r}")
        return spend

    @field_validator("reward_deltas", mode="before")
    @classmethod
    def _check_reward_deltas(cls, value: Any) -> dict[str, float]:
        if not isinstance(value, Mapping):
            raise RegradeInputError("reward_deltas must be a mapping")
        return {
            str(k): _validate_finite_float(v, field_name=f"reward_deltas[{k!r}]")
            for k, v in value.items()
        }

    @field_validator("baseline_rewards", "regraded_rewards", mode="before")
    @classmethod
    def _check_unit_reward_maps(cls, value: Any, info: Any) -> dict[str, float]:
        if not isinstance(value, Mapping):
            raise RegradeInputError(f"{info.field_name} must be a mapping")
        return {
            str(k): _validate_unit_reward(v, field_name=f"{info.field_name}[{k!r}]")
            for k, v in value.items()
        }


def _read_strict_json(path: Path) -> Any:
    """Read and parse JSON strictly, rejecting non-UTF-8 or non-finite constants."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise RegradeInputError(f"Cannot read JSON file {path}: {exc}") from exc
    try:
        return json.loads(text, parse_constant=_reject_non_finite_json)
    except (json.JSONDecodeError, ValueError) as exc:
        raise RegradeInputError(f"Invalid JSON in {path}: {exc}") from exc


def _extract_exc_pair(payload: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """Extract ``(exception_type, exception_message)`` from a Harbor result mapping."""
    exc_info = payload.get("exception_info")
    if isinstance(exc_info, Mapping):
        raw_type = exc_info.get("exception_type")
        raw_msg = exc_info.get("exception_message")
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
    """Strictly extract a ``[0.0, 1.0]`` non-boolean reward scalar from a JSON mapping."""
    if not mapping:
        raise RegradeInputError(f"Reward mapping in {source} cannot be empty")
    if "passed" in mapping and not isinstance(mapping["passed"], bool):
        raise RegradeInputError(
            f"Reward field 'passed' in {source} must be bool, "
            f"got {type(mapping['passed']).__name__}"
        )
    metric_keys = [k for k in mapping if k != "passed"]
    if not metric_keys:
        raise RegradeInputError(f"Reward mapping in {source} has no numeric reward key")

    if "reward" in mapping:
        return _validate_unit_reward(mapping["reward"], field_name=f"{source}.reward")
    if "score" in mapping:
        return _validate_unit_reward(mapping["score"], field_name=f"{source}.score")
    if len(metric_keys) == 1:
        sole_key = metric_keys[0]
        return _validate_unit_reward(mapping[sole_key], field_name=f"{source}.{sole_key}")
    raise RegradeInputError(
        f"Ambiguous multi-key reward mapping in {source} without 'reward' or 'score' key"
    )


def _read_reward_json_strict(path: Path) -> float:
    """Read and strictly validate a ``reward.json`` file (rejecting ``bool`` & ``NaN``/``Inf``)."""
    raw = _read_strict_json(path)
    if isinstance(raw, bool):
        raise RegradeInputError(f"Reward file {path} must not contain a boolean scalar")
    if isinstance(raw, (int, float)):
        return _validate_unit_reward(raw, field_name=str(path))
    if isinstance(raw, Mapping):
        return _extract_reward_from_mapping(raw, source=str(path))
    raise RegradeInputError(
        f"Reward file {path} must contain a finite number or JSON object, got {type(raw).__name__}"
    )


def _list_trial_dirs(job_dir: Path) -> list[Path]:
    """List valid Harbor trial subdirectories inside ``job_dir``."""
    return [
        entry
        for entry in sorted(job_dir.iterdir(), key=lambda p: p.name)
        if entry.is_dir() and not entry.name.startswith(".") and entry.name != "__pycache__"
    ]


def _resolve_trial_reward_file(trial_dir: Path) -> Path | None:
    """Return nested ``verifier/reward.json`` or flat ``reward.json`` if present."""
    verifier_dir = trial_dir / "verifier"
    if verifier_dir.is_dir():
        nested = verifier_dir / "reward.json"
        if nested.is_file():
            return nested
    flat = trial_dir / "reward.json"
    if flat.is_file():
        return flat
    return None


def _fallback_task_id_from_dir(trial_dir: Path) -> str:
    """Derive a deterministic ``task_id`` from ``trial_dir.name`` when ``result.json`` is absent."""
    name = trial_dir.name.strip()
    if "__" in name:
        prefix, _ = name.rsplit("__", 1)
        if prefix.strip():
            return prefix.strip()
    return name


def load_job_task_rewards(job_dir: Path) -> dict[str, float]:
    """Load and mean-aggregate per-task rewards from a Harbor ``job_dir``.

    Supports Harbor ``0.26.0`` extra ``result.json`` fields via
    ``normalize_harbor_result_payload`` (non-mutating), nested
    ``verifier/reward.json``, flat ``reward.json``, and ``result.json``
    ``verifier_result.rewards`` fallback.

    Args:
        job_dir: Path to the Harbor job output directory.

    Returns:
        Sorted mapping of ``task_id`` to mean reward in ``[0.0, 1.0]``.

    Raises:
        RegradeInputError: If ``job_dir`` is missing, empty, or contains invalid
            JSON/reward artifacts (``ExitCode.USAGE_CONFIG`` / ``2``).
        HarborInfraError: If job-level or trial-level ``result.json`` records an
            infrastructure exception (``ExitCode.INFRA_ERROR`` / ``5``).
    """
    # Step 1: Validate job_dir and inspect job-level result files for infra errors.
    if not job_dir.exists() or not job_dir.is_dir():
        raise RegradeInputError(f"Job directory does not exist or is not a directory: {job_dir}")

    for meta_name in ("job_result.json", "result.json"):
        meta_path = job_dir / meta_name
        if meta_path.is_file():
            raw_meta = _read_strict_json(meta_path)
            if not isinstance(raw_meta, Mapping):
                raise RegradeInputError(f"Job metadata {meta_path} must be a JSON object")
            _check_mapping_for_infra_error(raw_meta, context=str(meta_path))

    # Step 2: Enumerate trial subdirectories.
    trial_dirs = _list_trial_dirs(job_dir)
    if not trial_dirs:
        raise RegradeInputError(f"No trial subdirectories found in job directory: {job_dir}")

    # Step 3: Parse each trial's result.json (for task_id & infra check) and reward.
    rewards_by_task: dict[str, list[float]] = {}
    for trial_dir in trial_dirs:
        result_path = trial_dir / "result.json"
        trial_result: TrialResult | None = None
        if result_path.is_file():
            raw_result = _read_strict_json(result_path)
            if not isinstance(raw_result, Mapping):
                raise RegradeInputError(f"Trial result {result_path} must be a JSON object")
            _check_mapping_for_infra_error(raw_result, context=str(result_path))
            normalized_result, _ = normalize_harbor_result_payload(raw_result)
            try:
                trial_result = TrialResult.model_validate(normalized_result)
            except ValidationError as exc:
                raise RegradeInputError(f"Invalid TrialResult in {result_path}: {exc}") from exc
            task_id = trial_result.resolved_task_id()
        else:
            task_id = _fallback_task_id_from_dir(trial_dir)

        reward_path = _resolve_trial_reward_file(trial_dir)
        if reward_path is not None:
            reward_val = _read_reward_json_strict(reward_path)
        elif (
            trial_result is not None
            and trial_result.verifier_result is not None
            and trial_result.verifier_result.rewards is not None
        ):
            reward_val = _extract_reward_from_mapping(
                trial_result.verifier_result.rewards,
                source=f"{result_path}#verifier_result.rewards",
            )
        else:
            raise RegradeInputError(
                f"Trial directory {trial_dir} is missing reward.json and verifier_result.rewards"
            )

        rewards_by_task.setdefault(task_id, []).append(reward_val)

    # Step 4: Mean-aggregate replicates per task_id deterministically.
    aggregated: dict[str, float] = {}
    for task_id in sorted(rewards_by_task):
        reps = rewards_by_task[task_id]
        mean_val = sum(reps) / len(reps)
        aggregated[task_id] = 0.0 if mean_val == 0.0 else mean_val
    return aggregated


def load_duckdb_task_rewards(store: DuckDBTrajectoryStore, run_id: str) -> dict[str, float]:
    """Load and mean-aggregate per-task rewards for ``run_id`` from DuckDB.

    Args:
        store: Open ``DuckDBTrajectoryStore`` containing baseline run records.
        run_id: Run identifier to query.

    Returns:
        Sorted mapping of ``task_id`` to mean reward in ``[0.0, 1.0]``.

    Raises:
        RegradeInputError: If ``run_id`` is invalid, missing, has no trials, or lacks
            finite ``[0.0, 1.0]`` rewards.
        HarborInfraError: If any stored trial reflects an infrastructure exception.
    """
    # Step 1: Validate run_id and confirm the run exists.
    if not isinstance(run_id, str) or not run_id.strip():
        raise RegradeInputError("run_id must be a non-empty string")
    clean_run_id = run_id.strip()
    if store.get_run(clean_run_id) is None:
        raise RegradeInputError(f"Unknown run_id {clean_run_id!r} in DuckDB store")

    trials = store.list_trials(clean_run_id)
    if not trials:
        raise RegradeInputError(f"No trials found for run_id {clean_run_id!r}")

    # Step 2: Check for infra failures and extract validated trial rewards.
    rewards_by_task: dict[str, list[float]] = {}
    for trial in trials:
        exc_msg: str | None = None
        if isinstance(trial.raw_result_json, Mapping):
            _, exc_msg = _extract_exc_pair(trial.raw_result_json)
            _check_mapping_for_infra_error(
                trial.raw_result_json,
                context=f"duckdb:{clean_run_id}/{trial.trial_id}",
            )
        if trial.exception_type is not None and is_infra_exception(trial.exception_type, exc_msg):
            raise HarborInfraError(
                f"Harbor infrastructure failure in stored trial {trial.trial_id}: "
                f"{trial.exception_type}"
            )

        if trial.reward is not None:
            reward_val = _validate_unit_reward(
                trial.reward,
                field_name=f"duckdb[{clean_run_id}/{trial.trial_id}].reward",
            )
        elif isinstance(trial.raw_result_json, Mapping):
            verifier_res = trial.raw_result_json.get("verifier_result")
            if isinstance(verifier_res, Mapping) and isinstance(
                verifier_res.get("rewards"), Mapping
            ):
                reward_val = _extract_reward_from_mapping(
                    verifier_res["rewards"],
                    source=f"duckdb[{clean_run_id}/{trial.trial_id}].verifier_result.rewards",
                )
            else:
                raise RegradeInputError(
                    f"Stored trial {trial.trial_id} in run {clean_run_id!r} has no reward"
                )
        else:
            raise RegradeInputError(
                f"Stored trial {trial.trial_id} in run {clean_run_id!r} has no reward"
            )

        rewards_by_task.setdefault(trial.task_id, []).append(reward_val)

    # Step 3: Compute sorted task means.
    aggregated: dict[str, float] = {}
    for task_id in sorted(rewards_by_task):
        reps = rewards_by_task[task_id]
        mean_val = sum(reps) / len(reps)
        aggregated[task_id] = 0.0 if mean_val == 0.0 else mean_val
    return aggregated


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


class HarborRegradeRunner:
    """``RegradeRunnerProtocol`` implementation wrapping Harbor ``regrade``.

    Invokes either an injected/lazy-imported Harbor SDK regrade callable or the
    ``harbor job regrade`` CLI subprocess against a staged temporary copy of
    ``job_dir`` (when ``stage_copy=True``) so archived baseline artifacts on
    disk are never mutated.
    """

    def __init__(
        self,
        *,
        sdk_regrade_fn: Callable[..., Any] | None = None,
        subprocess_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        harbor_bin: str = "harbor",
        timeout_s: float = 300.0,
        prefer_sdk: bool = True,
        stage_copy: bool = True,
        output_dir: Path | None = None,
        verifier_flag: str = "--verifier-override",
        sdk_module_names: Sequence[str] = (
            "harbor.cli.jobs",
            "harbor.job",
            "harbor.regrade",
        ),
    ) -> None:
        if not isinstance(harbor_bin, str) or not harbor_bin.strip():
            raise RegradeInputError("harbor_bin must be a non-empty string")
        validated_timeout = _validate_finite_float(timeout_s, field_name="timeout_s")
        if validated_timeout <= 0.0:
            raise RegradeInputError(f"timeout_s must be > 0.0, got {validated_timeout!r}")
        if not isinstance(verifier_flag, str) or not verifier_flag.strip():
            raise RegradeInputError("verifier_flag must be a non-empty string")

        self._sdk_regrade_fn = sdk_regrade_fn
        self._subprocess_runner = subprocess_runner
        self._harbor_bin = harbor_bin.strip()
        self._timeout_s = validated_timeout
        self._prefer_sdk = prefer_sdk
        self._stage_copy = stage_copy
        self._output_dir = output_dir
        self._verifier_flag = verifier_flag.strip()
        self._sdk_module_names = tuple(sdk_module_names)

    @staticmethod
    def _sdk_call_mode(
        fn: Callable[..., Any],
    ) -> Literal["kwarg", "positional", "one_arg", "unknown"]:
        """Inspect whether ``fn`` accepts ``verifier_override`` as kwarg or 2nd arg."""
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return "unknown"
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return "kwarg"
        vo_param = params.get("verifier_override")
        if vo_param is not None and vo_param.kind != inspect.Parameter.POSITIONAL_ONLY:
            return "kwarg"
        has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values())
        pos_params = [
            p
            for p in params.values()
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if has_var_pos or len(pos_params) >= 2:
            return "positional"
        return "one_arg"

    def _invoke_sdk_callable(
        self,
        fn: Callable[..., Any],
        work_dir: Path,
        verifier_override: Path | None,
    ) -> Any:
        """Invoke a sync or async Harbor SDK regrade callable cleanly."""
        mode = self._sdk_call_mode(fn)
        if verifier_override is not None:
            if mode == "one_arg":
                raise RegradeInputError(
                    f"Harbor SDK regrade callable {fn!r} does not accept 'verifier_override'"
                )
            if mode in ("kwarg", "unknown"):
                try:
                    result = fn(work_dir, verifier_override=verifier_override)
                except TypeError as exc:
                    if mode == "unknown":
                        raise RegradeInputError(
                            f"Harbor SDK regrade callable {fn!r} rejected "
                            f"'verifier_override': {exc}"
                        ) from exc
                    raise
            else:
                result = fn(work_dir, verifier_override)
        else:
            result = (
                fn(work_dir, verifier_override=None) if mode == "kwarg" else fn(work_dir)
            )

        if inspect.isawaitable(result):
            return _run_awaitable_sync(result)
        return result

    def _resolve_sdk_callable(
        self,
        *,
        verifier_override: Path | None = None,
    ) -> Callable[..., Any] | None:
        """Locate an injected or lazily imported Harbor SDK regrade function."""
        if self._sdk_regrade_fn is not None:
            return self._sdk_regrade_fn
        if not self._prefer_sdk:
            return None
        for mod_name in self._sdk_module_names:
            try:
                module = importlib.import_module(mod_name)
            except ImportError:
                continue
            for attr_name in ("regrade_job", "regrade"):
                candidate = getattr(module, attr_name, None)
                if callable(candidate):
                    if (
                        verifier_override is not None
                        and self._sdk_call_mode(candidate) == "one_arg"
                    ):
                        continue
                    return cast(Callable[..., Any], candidate)
        return None

    def _run_subprocess_regrade(
        self,
        work_dir: Path,
        verifier_override: Path | None,
    ) -> dict[str, float]:
        """Run ``harbor job regrade`` via subprocess and parse resulting rewards."""
        resolved_bin = shutil.which(self._harbor_bin)
        if resolved_bin is None:
            if self._subprocess_runner is None:
                raise HarborDependencyError(
                    "Harbor SDK and 'harbor' CLI binary are unavailable. "
                    "Install optional 'keelci[harbor]' or ensure 'harbor' is on PATH."
                )
            resolved_bin = self._harbor_bin

        cmd = [resolved_bin, "job", "regrade", str(work_dir)]
        if verifier_override is not None:
            cmd.extend([self._verifier_flag, str(verifier_override)])

        runner_fn = self._subprocess_runner or subprocess.run
        try:
            proc = runner_fn(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise HarborInfraError(
                f"Harbor regrade timed out after {self._timeout_s:.1f}s for {work_dir}"
            ) from exc
        except OSError as exc:
            raise HarborInfraError(
                f"Failed to execute '{resolved_bin} job regrade': {exc}"
            ) from exc

        if proc.returncode != 0:
            combined_output = f"{proc.stderr or ''}\n{proc.stdout or ''}".strip()
            infra_hint = is_infra_exception(None, combined_output)
            prefix = (
                "Harbor regrade infrastructure failure"
                if infra_hint
                else "Harbor regrade subprocess failed"
            )
            raise HarborInfraError(
                f"{prefix} (exit {proc.returncode}): {combined_output or 'no output'}"
            )

        return load_job_task_rewards(work_dir)

    def _execute_in_workdir(
        self,
        work_dir: Path,
        verifier_override: Path | None,
    ) -> dict[str, float]:
        """Run regrade via SDK if available, else CLI subprocess, and validate rewards."""
        sdk_fn = self._resolve_sdk_callable(verifier_override=verifier_override)
        if sdk_fn is not None:
            try:
                raw_out = self._invoke_sdk_callable(sdk_fn, work_dir, verifier_override)
            except (RegradeInputError, HarborDependencyError, HarborInfraError):
                raise
            except Exception as exc:
                raise HarborInfraError(
                    f"Harbor SDK regrade failed ({type(exc).__name__}): {exc}"
                ) from exc

            if isinstance(raw_out, Mapping):
                return _validate_reward_mapping(raw_out, field_name="sdk_regrade_rewards")
            if isinstance(raw_out, Path):
                return load_job_task_rewards(raw_out)
            return load_job_task_rewards(work_dir)

        return self._run_subprocess_regrade(work_dir, verifier_override)

    def regrade_job(
        self,
        job_dir: Path,
        verifier_override: Path | None = None,
    ) -> dict[str, float]:
        """Re-verify archived trial artifacts at ``$0`` AI spend and return task rewards.

        Args:
            job_dir: Archived Harbor job directory containing trial subdirectories.
            verifier_override: Optional override verifier script or directory path.

        Returns:
            Sorted mapping of ``task_id`` to finite reward in ``[0.0, 1.0]``.

        Raises:
            RegradeInputError: If ``job_dir`` or ``verifier_override`` is invalid.
            HarborDependencyError: If neither Harbor SDK nor CLI binary is available.
            HarborInfraError: On timeout, OS/subprocess error, or infra exception.
        """
        # Step 1: Pre-validate job_dir and optional verifier_override upfront.
        if not job_dir.exists() or not job_dir.is_dir():
            raise RegradeInputError(
                f"Job directory does not exist or is not a directory: {job_dir}"
            )
        if not _list_trial_dirs(job_dir):
            raise RegradeInputError(f"No trial subdirectories found in job directory: {job_dir}")
        if verifier_override is not None and not verifier_override.exists():
            raise RegradeInputError(
                f"Verifier override path does not exist: {verifier_override}"
            )

        # Step 2: Stage a temporary copy when stage_copy=True to keep disk artifacts unmutated.
        if self._stage_copy:
            if self._output_dir is not None:
                self._output_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self._output_dir) as tmp_dir:
                staged_dir = Path(tmp_dir) / (job_dir.name or "regrade_job")
                shutil.copytree(job_dir, staged_dir)
                return self._execute_in_workdir(staged_dir, verifier_override)

        return self._execute_in_workdir(job_dir, verifier_override)


def isolate_scorer_drift(
    job_dir: Path | None = None,
    *,
    baseline_job_dir: Path | None = None,
    runner: RegradeRunnerProtocol | None = None,
    verifier_override: Path | None = None,
    lock_diff: LockDiff | None = None,
    baseline_rewards: Mapping[str, float] | None = None,
    store: DuckDBTrajectoryStore | None = None,
    baseline_run_id: str | None = None,
    tolerance: float = 1e-9,
    strict_task_match: bool = True,
) -> RegradeIsolationResult:
    """Isolate scorer/verifier drift at ``$0`` AI spend via ``regrade``.

    Baseline task rewards are resolved from (in priority order):
    1. Explicit ``baseline_rewards`` mapping.
    2. DuckDB ``store`` + ``baseline_run_id``.
    3. ``job_dir`` (or ``baseline_job_dir``) on disk.

    Args:
        job_dir: Archived baseline Harbor job directory to regrade.
        baseline_job_dir: Alias for ``job_dir`` for keyword clarity.
        runner: Optional ``RegradeRunnerProtocol`` implementation (defaults to
            ``HarborRegradeRunner()``).
        verifier_override: Optional override verifier path passed to ``regrade_job``.
        lock_diff: Optional ``LockDiff`` to record ``lock_scorer_changed``.
        baseline_rewards: Optional pre-loaded baseline ``task_id -> reward`` mapping.
        store: Optional ``DuckDBTrajectoryStore`` used with ``baseline_run_id``.
        baseline_run_id: Run ID inside ``store`` for loading baseline rewards.
        tolerance: Non-negative reward delta tolerance above which drift is flagged.
        strict_task_match: When ``True``, any baseline task missing from regraded
            rewards raises ``RegradeInputError``.

    Returns:
        ``RegradeIsolationResult`` with ``status="SCORER_DRIFT"`` (``Exit 3``) if
        any task reward shifts beyond ``tolerance``, else ``"NO_SCORER_DRIFT"``
        (``Exit 0``), always with ``ai_spend_usd == 0.0``.
    """
    # Step 1: Validate tolerance and resolve the target job directory.
    tol = _validate_finite_float(tolerance, field_name="tolerance")
    if tol < 0.0:
        raise RegradeInputError(f"tolerance must be >= 0.0, got {tol!r}")

    if job_dir is not None and baseline_job_dir is not None and job_dir != baseline_job_dir:
        raise RegradeInputError(
            "Provide only one of 'job_dir' or 'baseline_job_dir', not conflicting paths"
        )
    effective_job_dir = job_dir if job_dir is not None else baseline_job_dir
    if effective_job_dir is None and store is not None and baseline_run_id is not None:
        stored_run = store.get_run(baseline_run_id.strip())
        if stored_run is not None and stored_run.job_dir:
            effective_job_dir = Path(stored_run.job_dir)

    # Step 2: Load and validate baseline rewards BEFORE calling runner.regrade_job.
    if baseline_rewards is not None:
        resolved_baseline = _validate_reward_mapping(
            baseline_rewards,
            field_name="baseline_rewards",
        )
    elif store is not None and baseline_run_id is not None:
        resolved_baseline = load_duckdb_task_rewards(store, baseline_run_id)
    elif effective_job_dir is not None:
        resolved_baseline = load_job_task_rewards(effective_job_dir)
    else:
        raise RegradeInputError(
            "Baseline rewards require job_dir, (store + baseline_run_id), or baseline_rewards"
        )

    # Step 3: Execute $0 regrade via injected or default HarborRegradeRunner.
    active_runner: RegradeRunnerProtocol = (
        runner if runner is not None else HarborRegradeRunner()
    )
    if effective_job_dir is None:
        if isinstance(active_runner, HarborRegradeRunner):
            raise RegradeInputError("job_dir is required to run HarborRegradeRunner.regrade_job")
        regrade_target = Path("baseline_job")
    else:
        regrade_target = effective_job_dir

    raw_regraded = active_runner.regrade_job(regrade_target, verifier_override=verifier_override)
    resolved_regraded = _validate_reward_mapping(raw_regraded, field_name="regraded_rewards")

    # Step 4: Reconcile task sets and compute per-task deltas.
    base_keys = set(resolved_baseline)
    regraded_keys = set(resolved_regraded)
    common_tasks = sorted(base_keys & regraded_keys)
    missing_in_regrade = sorted(base_keys - regraded_keys)
    extra_in_regrade = sorted(regraded_keys - base_keys)

    if not common_tasks:
        raise RegradeInputError(
            "No overlapping tasks between baseline_rewards and regraded_rewards"
        )
    if strict_task_match and missing_in_regrade:
        raise RegradeInputError(
            f"Regrade output is missing baseline tasks: {missing_in_regrade}"
        )

    reward_deltas: dict[str, float] = {}
    shifted_tasks: list[str] = []
    for tid in common_tasks:
        raw_delta = resolved_regraded[tid] - resolved_baseline[tid]
        delta = 0.0 if raw_delta == 0.0 else raw_delta
        reward_deltas[tid] = delta
        if abs(delta) > tol:
            shifted_tasks.append(tid)

    status: Literal["SCORER_DRIFT", "NO_SCORER_DRIFT"] = (
        "SCORER_DRIFT" if shifted_tasks else "NO_SCORER_DRIFT"
    )
    recommended_exit_code = (
        int(ExitCode.CONTRACT_MISMATCH) if shifted_tasks else int(ExitCode.OK)
    )

    return RegradeIsolationResult(
        status=status,
        recommended_exit_code=recommended_exit_code,
        shifted_tasks=shifted_tasks,
        reward_deltas=reward_deltas,
        baseline_rewards=resolved_baseline,
        regraded_rewards=resolved_regraded,
        missing_in_regrade=missing_in_regrade,
        extra_in_regrade=extra_in_regrade,
        evaluated_tasks=len(common_tasks),
        lock_scorer_changed=bool(lock_diff is not None and lock_diff.scorer_drift_detected),
        tolerance=tol,
        ai_spend_usd=0.0,
    )
