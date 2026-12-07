"""Live Harbor 0.26.0 early-stopping plugin and job controllers for KeelCI.

This module provides:
- ``AsyncHarborJobController``: ``JobControllerProtocol`` adapter for
  ``harbor.client.AsyncHarbor`` (``jobs.cancel(job_id, force=True)`` and
  ``jobs.get(job_id)``) loaded lazily via ``importlib.import_module``.
- ``LocalJobController``: In-process ``JobControllerProtocol`` adapter for
  local ``harbor.job.Job`` instances (which lack a ``.cancel()`` method),
  draining ``_remaining_trial_configs`` and cancelling attached pending tasks.
- ``KeelCIPlugin``: Harbor ``0.26.0`` ``JobPlugin`` / ``BaseJobPlugin``
  implementation registered at ``[project.entry-points."harbor.plugins"]``.
  Inside ``on_job_start(job)``, it pre-commits a deterministic ``pi``-order
  task permutation, initializes ``PairedONSEProcess``, and subscribes to
  ``job.on_trial_ended(self.on_trial_ended)``. Completed trials are ingested
  incrementally with ``allow_incomplete=True``, fingerprinted, and buffered in
  a ``heapq`` min-heap so ``PairedONSEProcess`` steps strictly in ``pi``-order,
  while ``HARD_BOUNDARY`` violations trigger immediate idempotent cancellation.
"""

from __future__ import annotations

import asyncio
import heapq
import importlib
import inspect
import json
import logging
import math
import random
import shutil
import tempfile
import tomllib
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError

from keelci.core.atif import (
    ATIFTrajectory,
    ATIFValidationError,
    DuckDBTrajectoryStore,
    StoredTrial,
    TrialResult,
    load_atif_trajectory,
)
from keelci.manifest.constraints import (
    ConstraintConfigError,
    ConstraintsConfig,
    load_constraints,
)
from keelci.manifest.schema import StrictModel
from keelci.protocols import (
    CaptureHookProtocol,
    ExitCode,
    JobControllerProtocol,
    KeelCIError,
)
from keelci.stats.eprocess import (
    VW_WEIGHTS,
    DualAnchorGateResult,
    DualAnchorMode,
    EProcessTracePoint,
    PairedONSEProcess,
)
from keelci.stats.fingerprint import (
    TrialFingerprint,
    compute_trial_fingerprint,
)

# Harbor 0.26.0 adds fields to TrialResult/TrialAgentResult/ExceptionInfo that
# KeelCI's StrictModel (extra="forbid") in core/atif.py does not declare.
logger = logging.getLogger(__name__)


def _fmt_signed_usd(value: float | None) -> str:
    """Format a signed USD delta cleanly as ``+$0.0125``, ``-$0.0038``, or ``$0.0000``."""
    if value is None or not math.isfinite(value):
        return "n/a"
    formatted = f"{abs(value):.4f}"
    if formatted == "0.0000":
        return "$0.0000"
    if value < 0.0:
        return f"-${formatted}"
    return f"+${formatted}"

_HARBOR_026_RESULT_TOP_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "task_checksum",
        "verifier_environment_mode",
        "step_results",
        "reward_valid",
    }
)
_HARBOR_026_AGENT_RESULT_KEYS: frozenset[str] = frozenset({"model_usage"})
_HARBOR_026_EXCEPTION_INFO_KEYS: frozenset[str] = frozenset({"policy", "policy_override"})
_HARBOR_026_PRIMARY_REWARD_KEYS: frozenset[str] = frozenset(
    {"reward", "score", "pass", "passed", "pass_fraction"}
)
_HARBOR_026_COMPAT_ATIF_VERSIONS: frozenset[str] = frozenset(
    {"ATIF-v1.6", "ATIF-v1.7"}
)

# Harbor 0.26.0 infrastructure / GPU / Docker exception types mapped to INFRA_ERROR (5).
_INFRA_EXCEPTION_TYPES: frozenset[str] = frozenset(
    {
        "SandboxLikelyOutOfMemoryError",
        "MemoryLimitExceededError",
        "EnvironmentStartTimeoutError",
        "SandboxBuildFailedError",
        "HealthcheckError",
        "SSHAccessError",
        "GKEExecStreamClosedError",
        "GKEPodNotFoundError",
        "RuntimeRequestError",
        "AddTestsDirError",
        "DownloadVerifierDirError",
        "OutOfMemoryError",
        "CudaOutOfMemoryError",
        "TorchOutOfMemoryError",
        "DockerException",
        "DockerDaemonError",
        "ContainerError",
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
        "TimeoutError",
        "HarborInfraError",
    }
)
_INFRA_MESSAGE_MARKERS: tuple[str, ...] = (
    "cuda out of memory",
    "out of memory",
    "oom-killer",
    "oom killed",
    "memory limit exceeded",
    "sandboxlikelyoutofmemory",
    "cannot connect to the docker daemon",
    "docker daemon",
    "environmentstarttimeout",
    "sandboxbuildfailed",
    "healthcheckerror",
    "sshaccesserror",
    "nccl error",
    "gpu memory",
)


class HarborDependencyError(KeelCIError, ImportError):
    """Raised when an optional Harbor SDK operation runs without ``harbor`` installed."""


class HarborInfraError(KeelCIError):
    """Raised on Harbor SDK, HTTP, network, or local job controller infra failures."""


class GateRunSummary(StrictModel):
    """Immutable summary of a KeelCI live Harbor evaluation gate run."""

    job_id: str
    gate_run_id: str
    candidate_run_id: str
    baseline_run_id: str | None = None
    anchor_run_id: str | None = None
    evaluated_tasks: int = Field(default=0, ge=0)
    total_tasks: int = Field(default=0, ge=0)
    cancelled_tasks: int = Field(default=0, ge=0)
    compute_savings_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    exit_code: int
    stop_reason: str | None = None
    stop_task_id: str | None = None
    stop_pair_idx: int | None = Field(default=None, ge=0)
    stopped_early: bool = False
    hard_boundary_triggered: bool = False
    violated_rule_ids: list[str] = Field(default_factory=list)
    infra_error: bool = False
    final_e_dual: float = Field(default=1.0, ge=0.0)
    max_e_dual: float = Field(default=1.0, ge=0.0)
    p_value_bound: float = Field(default=1.0, ge=0.0, le=1.0)
    pi_order: list[str] = Field(default_factory=list)


def _reject_non_finite_json(token: str) -> Any:
    """Reject non-standard JSON constants (NaN, Infinity, -Infinity)."""
    raise ValueError(f"Non-finite JSON constant is not permitted: {token!r}")


def _coerce_bool(value: Any, *, field_name: str) -> bool:
    """Coerce bool or CLI/YAML string boolean strictly."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes", "on"):
            return True
        if lowered in ("0", "false", "no", "off"):
            return False
    raise ValueError(f"{field_name} must be a boolean, got {value!r}")


def _coerce_optional_int(value: Any, *, field_name: str) -> int | None:
    """Coerce optional integer (accepting string integers from Harbor CLI kwargs)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer or None, got bool")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return int(value.strip())
        except ValueError as exc:
            raise ValueError(f"{field_name} must be an integer, got {value!r}") from exc
    raise ValueError(f"{field_name} must be an integer or None, got {value!r}")


def _coerce_optional_float(value: Any, *, field_name: str) -> float | None:
    """Coerce optional finite float (accepting string floats from Harbor CLI kwargs)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a float or None, got bool")
    if isinstance(value, (int, float)):
        parsed = float(value)
    elif isinstance(value, str) and value.strip():
        try:
            parsed = float(value.strip())
        except ValueError as exc:
            raise ValueError(f"{field_name} must be a float, got {value!r}") from exc
    else:
        raise ValueError(f"{field_name} must be a float or None, got {value!r}")
    if not math.isfinite(parsed):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return parsed


def _enum_or_str(value: Any, *, default: str = "unknown") -> str:
    """Convert an Enum or arbitrary scalar cleanly into a typed string."""
    if value is None:
        return default
    if isinstance(value, Enum):
        return str(value.value)
    text = str(value).strip()
    return text if text else default


def is_infra_exception(
    exception_type: str | None,
    exception_message: str | None = None,
) -> bool:
    """Return True if a trial exception denotes host, Docker, GPU, or OOM failure.

    Cancelled trials caused by KeelCI's own early-stopping cancellation
    (``CancelledError``) return ``False`` so they are never misclassified as
    infrastructure failures.
    """
    exc_type = (exception_type or "").strip()
    exc_msg = (exception_message or "").strip().lower()
    if exc_type in _INFRA_EXCEPTION_TYPES:
        return True
    lowered_type = exc_type.lower()
    if any(
        token in lowered_type
        for token in (
            "outofmemory",
            "memorylimit",
            "docker",
            "sandboxbuild",
            "environmentstarttimeout",
            "healthcheck",
            "sshaccess",
        )
    ):
        return True
    return any(marker in exc_msg for marker in _INFRA_MESSAGE_MARKERS)


def _is_finite_auxiliary_count(value: Any) -> bool:
    """Return True if ``value`` is a finite non-bool count metric strictly above ``1.0``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        num = float(value)
    except OverflowError:
        return False
    return math.isfinite(num) and num > 1.0


def _parse_iso_timestamp(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp string (supporting trailing ``Z``) into aware UTC datetime."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _compute_wall_clock_cost_usd(
    raw: Mapping[str, Any],
    gpu_hourly_rate_usd: float,
) -> float | None:
    """Estimate local GPU rental USD cost from Harbor's wall-clock execution timestamps."""
    if not math.isfinite(gpu_hourly_rate_usd) or gpu_hourly_rate_usd <= 0.0:
        return None
    agent_exec = raw.get("agent_execution")
    start_dt: datetime | None = None
    end_dt: datetime | None = None
    if isinstance(agent_exec, Mapping):
        start_dt = _parse_iso_timestamp(agent_exec.get("started_at"))
        end_dt = _parse_iso_timestamp(agent_exec.get("finished_at"))
    # On AgentTimeoutError, agent_execution.started_at is often set while finished_at
    # is omitted; preserve agent_execution.started_at so Docker setup time is excluded.
    if start_dt is not None and end_dt is None:
        verifier_timing = raw.get("verifier")
        if isinstance(verifier_timing, Mapping):
            ver_start = _parse_iso_timestamp(verifier_timing.get("started_at"))
            if ver_start is not None and ver_start > start_dt:
                end_dt = ver_start
        if end_dt is None:
            end_dt = _parse_iso_timestamp(raw.get("finished_at"))
    if start_dt is None or end_dt is None:
        start_dt = _parse_iso_timestamp(raw.get("started_at"))
        end_dt = _parse_iso_timestamp(raw.get("finished_at"))
    if start_dt is None or end_dt is None:
        return None
    elapsed_sec = (end_dt - start_dt).total_seconds()
    if not math.isfinite(elapsed_sec) or elapsed_sec <= 0.0:
        return None
    return round((elapsed_sec / 3600.0) * gpu_hourly_rate_usd, 6)


def _needs_wall_clock_cost_override(raw_cost: Any) -> bool:
    """Return True when ``cost_usd`` is absent or zero (e.g. local Ollama 0.0)."""
    if raw_cost is None:
        return True
    if isinstance(raw_cost, bool) or not isinstance(raw_cost, (int, float)):
        return False
    try:
        val = float(raw_cost)
    except OverflowError:
        return False
    return math.isfinite(val) and val == 0.0


def normalize_harbor_result_payload(
    raw: Mapping[str, Any],
    *,
    gpu_hourly_rate_usd: float | None = None,
) -> tuple[dict[str, Any], bool]:
    """Strip known Harbor 0.26.0 extra fields from a ``result.json`` mapping.

    Only the specific Harbor 0.26.0 fields omitted from KeelCI's strict
    ``TrialResult`` schema (``schema_version``, ``task_checksum``,
    ``verifier_environment_mode``, ``step_results``, ``reward_valid``,
    ``agent_result.model_usage``, ``exception_info.policy``,
    ``exception_info.policy_override``, plus auxiliary count metrics like
    ``passed_checks``/``total_checks`` copied from ``verifier/reward.json``
    into ``verifier_result.rewards`` alongside a primary reward key) are
    removed in the returned copy so any genuinely unknown, non-finite, or
    out-of-range primary reward keys still fail ``ATIFValidationError``.

    When ``gpu_hourly_rate_usd`` is positive and ``agent_result.cost_usd`` is
    missing/``None`` (local Ollama/vLLM inference), populates ``cost_usd`` in
    the returned copy from real Harbor wall-clock execution timestamps without
    mutating on-disk artifacts.
    """
    normalized: dict[str, Any] = dict(raw)
    changed = False

    for key in _HARBOR_026_RESULT_TOP_KEYS:
        if key in normalized:
            normalized.pop(key)
            changed = True

    agent_result = normalized.get("agent_result")
    if isinstance(agent_result, Mapping):
        agent_copy = dict(agent_result)
        for key in _HARBOR_026_AGENT_RESULT_KEYS:
            if key in agent_copy:
                agent_copy.pop(key)
                changed = True
        if (
            gpu_hourly_rate_usd is not None
            and gpu_hourly_rate_usd > 0.0
            and _needs_wall_clock_cost_override(agent_copy.get("cost_usd"))
        ):
            wall_cost = _compute_wall_clock_cost_usd(raw, gpu_hourly_rate_usd)
            if wall_cost is not None:
                agent_copy["cost_usd"] = wall_cost
                changed = True
        normalized["agent_result"] = agent_copy
    elif gpu_hourly_rate_usd is not None and gpu_hourly_rate_usd > 0.0:
        wall_cost = _compute_wall_clock_cost_usd(raw, gpu_hourly_rate_usd)
        if wall_cost is not None:
            normalized["agent_result"] = {"cost_usd": wall_cost}
            changed = True

    exception_info = normalized.get("exception_info")
    exc_type_str: str | None = None
    if isinstance(exception_info, Mapping):
        exc_copy = dict(exception_info)
        raw_et = exc_copy.get("exception_type")
        if isinstance(raw_et, str) and raw_et.strip():
            exc_type_str = raw_et.strip()
        for key in _HARBOR_026_EXCEPTION_INFO_KEYS:
            if key in exc_copy:
                exc_copy.pop(key)
                changed = True
        normalized["exception_info"] = exc_copy

    verifier_result = normalized.get("verifier_result")
    if isinstance(verifier_result, Mapping):
        rewards = verifier_result.get("rewards")
        if isinstance(rewards, Mapping) and any(
            key in rewards for key in _HARBOR_026_PRIMARY_REWARD_KEYS
        ):
            cleaned_rewards: dict[str, Any] = {}
            rewards_changed = False
            for rkey, rval in rewards.items():
                if rkey not in _HARBOR_026_PRIMARY_REWARD_KEYS and _is_finite_auxiliary_count(
                    rval
                ):
                    rewards_changed = True
                    continue
                cleaned_rewards[rkey] = rval
            if rewards_changed:
                verifier_copy = dict(verifier_result)
                verifier_copy["rewards"] = cleaned_rewards
                normalized["verifier_result"] = verifier_copy
                changed = True
        elif exc_type_str == "AgentTimeoutError" and (
            rewards is None or (isinstance(rewards, Mapping) and not rewards)
        ):
            verifier_copy = dict(verifier_result)
            verifier_copy["rewards"] = {"reward": 0.0}
            normalized["verifier_result"] = verifier_copy
            changed = True
    elif verifier_result is None and exc_type_str == "AgentTimeoutError":
        normalized["verifier_result"] = {"rewards": {"reward": 0.0}}
        changed = True

    return normalized, changed


def _extract_exception_details_from_result_obj(result_obj: Any) -> tuple[str | None, str | None]:
    """Extract ``(exception_type, exception_message)`` from a Harbor result or dict."""
    if result_obj is None:
        return None, None
    exc_info = (
        result_obj.get("exception_info")
        if isinstance(result_obj, Mapping)
        else getattr(result_obj, "exception_info", None)
    )
    if exc_info is None:
        return None, None
    if isinstance(exc_info, Mapping):
        raw_type = exc_info.get("exception_type")
        raw_msg = exc_info.get("exception_message")
    else:
        raw_type = getattr(exc_info, "exception_type", None)
        raw_msg = getattr(exc_info, "exception_message", None)
    exc_type = str(raw_type).strip() if isinstance(raw_type, str) and raw_type.strip() else None
    exc_msg = str(raw_msg).strip() if isinstance(raw_msg, str) and raw_msg.strip() else None
    return exc_type, exc_msg


def _read_task_package_name(raw_path: Any) -> str | None:
    """Read canonical ``[task].name`` from a local Harbor task directory's ``task.toml``."""
    if not isinstance(raw_path, (str, Path)):
        return None
    toml_path = Path(raw_path) / "task.toml"
    if not toml_path.is_file():
        return None
    try:
        parsed = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    task_tbl = parsed.get("task")
    if isinstance(task_tbl, Mapping):
        pkg_name = task_tbl.get("name")
        if isinstance(pkg_name, str) and pkg_name.strip():
            return pkg_name.strip()
    return None


def _match_known_task_id(raw_id: str, known_ids: Mapping[str, Any]) -> str | None:
    """Resolve ``raw_id`` against ``known_ids`` via exact match or unique org/slug match."""
    if raw_id in known_ids:
        return raw_id
    if "/" not in raw_id:
        matches = [k for k in known_ids if k.rsplit("/", 1)[-1] == raw_id]
        return matches[0] if len(matches) == 1 else None
    slug = raw_id.rsplit("/", 1)[-1]
    if slug in known_ids:
        return slug
    return None


def _extract_task_id_from_config(item: Any) -> str | None:
    """Resolve task ID string from a Harbor ``TrialConfig``, mock config, or string."""
    if isinstance(item, str):
        cleaned = item.strip()
        return cleaned if cleaned else None

    for attr in ("task_id", "task_name", "name"):
        raw = getattr(item, attr, None)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        if isinstance(raw, Mapping):
            for key in ("name", "task_name", "id"):
                cand = raw.get(key)
                if isinstance(cand, str) and cand.strip():
                    return cand.strip()

    task_obj = getattr(item, "task", None)
    if task_obj is not None:
        if isinstance(task_obj, str) and task_obj.strip():
            return task_obj.strip()
        # Harbor 0.26.0 writes `[task].name` (e.g. `org/slug`) into result.json while
        # LocalTaskId.get_name() returns only the directory basename (`slug`). Prefer
        # the canonical package name from local `task.toml` when present.
        pkg_name = _read_task_package_name(getattr(task_obj, "path", None))
        if pkg_name is not None:
            return pkg_name
        get_task_id = getattr(task_obj, "get_task_id", None)
        if callable(get_task_id):
            tid_obj = get_task_id()
            get_name = getattr(tid_obj, "get_name", None)
            if callable(get_name):
                name_val = str(get_name()).strip()
                if name_val:
                    return name_val
            tid_text = str(tid_obj).strip()
            if tid_text:
                return tid_text
        for attr in ("name", "task_name", "task_id"):
            val = getattr(task_obj, attr, None)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _resolve_trial_trajectory_path(trial_dir: Path) -> Path | None:
    """Return the ATIF trajectory path inside ``trial_dir`` if it exists."""
    agent_dir = trial_dir / "agent"
    if agent_dir.is_dir():
        candidate = agent_dir / "trajectory.json"
        return candidate if candidate.is_file() else None
    flat_candidate = trial_dir / "trajectory.json"
    return flat_candidate if flat_candidate.is_file() else None


def normalize_harbor_trajectory_payload(
    raw_payload: Mapping[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Upgrade Harbor 0.26.0 compatible ATIF-v1.6/v1.7 payloads to ATIF-v1.8.

    Harbor 0.26.0 ships multiple built-in agents (for example ``qwen-coder`` and
    ``mini-swe-agent``) whose trajectory exporters emit ``ATIF-v1.6`` or
    ``ATIF-v1.7`` while remaining structurally compatible with KeelCI's strict
    ``ATIF-v1.8`` schema. Unknown or legacy versions (such as ``ATIF-v1.0``) are
    left untouched so strict core validation rejects them loudly.
    """
    normalized: dict[str, Any] = dict(raw_payload)
    changed = False

    version = normalized.get("schema_version")
    if isinstance(version, str) and version in _HARBOR_026_COMPAT_ATIF_VERSIONS:
        normalized["schema_version"] = "ATIF-v1.8"
        changed = True

    subagents = normalized.get("subagent_trajectories")
    if isinstance(subagents, list):
        new_subagents: list[Any] = []
        sub_changed = False
        for item in subagents:
            if isinstance(item, Mapping):
                norm_item, item_changed = normalize_harbor_trajectory_payload(item)
                new_subagents.append(norm_item)
                sub_changed = sub_changed or item_changed
            else:
                new_subagents.append(item)
        if sub_changed:
            normalized["subagent_trajectories"] = new_subagents
            changed = True

    return normalized, changed


def _try_normalize_trajectory_file(
    traj_path: Path | None,
) -> tuple[dict[str, Any] | None, bool]:
    """Read ``trajectory.json`` and normalize compatible ATIF-v1.6/v1.7 versions."""
    if traj_path is None or not traj_path.is_file():
        return None, False
    try:
        raw_text = traj_path.read_text(encoding="utf-8")
        raw_obj = json.loads(raw_text, parse_constant=_reject_non_finite_json)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None, False
    if not isinstance(raw_obj, Mapping):
        return None, False
    normalized, changed = normalize_harbor_trajectory_payload(raw_obj)
    return (normalized, True) if changed else (None, False)


def _load_atif_trajectory_compat(traj_path: Path) -> ATIFTrajectory:
    """Load an ATIF trajectory with Harbor 0.26.0 ATIF-v1.6/v1.7 compatibility."""
    normalized, changed = _try_normalize_trajectory_file(traj_path)
    if not changed or normalized is None:
        return load_atif_trajectory(traj_path)
    try:
        return ATIFTrajectory.model_validate(normalized)
    except ValidationError as exc:
        raise ATIFValidationError(
            f"Invalid ATIF-v1.8 trajectory in {traj_path}: {exc}"
        ) from exc


def _stage_trial_dir_for_compat(
    trial_dir: Path,
    staged_dir: Path,
    normalized_result: Mapping[str, Any] | None,
    normalized_trajectory: Mapping[str, Any] | None = None,
) -> None:
    """Copy trial artifacts into ``staged_dir``, writing normalized compat payloads."""
    staged_dir.mkdir(parents=True, exist_ok=True)
    result_path = trial_dir / "result.json"
    if normalized_result is not None:
        (staged_dir / "result.json").write_text(
            json.dumps(normalized_result, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
    elif result_path.is_file():
        shutil.copy2(result_path, staged_dir / "result.json")

    agent_dir = trial_dir / "agent"
    if agent_dir.is_dir():
        staged_agent = staged_dir / "agent"
        staged_agent.mkdir(parents=True, exist_ok=True)
        agent_traj = agent_dir / "trajectory.json"
        if normalized_trajectory is not None and agent_traj.is_file():
            (staged_agent / "trajectory.json").write_text(
                json.dumps(normalized_trajectory, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
        elif agent_traj.is_file():
            shutil.copy2(agent_traj, staged_agent / "trajectory.json")
    elif (trial_dir / "trajectory.json").is_file():
        if normalized_trajectory is not None:
            (staged_dir / "trajectory.json").write_text(
                json.dumps(normalized_trajectory, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
        else:
            shutil.copy2(trial_dir / "trajectory.json", staged_dir / "trajectory.json")

    verifier_dir = trial_dir / "verifier"
    if verifier_dir.is_dir():
        staged_verifier = staged_dir / "verifier"
        staged_verifier.mkdir(parents=True, exist_ok=True)
        verifier_reward = verifier_dir / "reward.json"
        if verifier_reward.is_file():
            shutil.copy2(verifier_reward, staged_verifier / "reward.json")
    elif (trial_dir / "reward.json").is_file():
        shutil.copy2(trial_dir / "reward.json", staged_dir / "reward.json")


def _try_normalize_trial_result_file(
    result_path: Path,
    *,
    gpu_hourly_rate_usd: float | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Read ``result.json`` and normalize Harbor 0.26.0 extra fields if valid JSON object."""
    if not result_path.is_file():
        return None, False
    try:
        raw_text = result_path.read_text(encoding="utf-8")
        raw_obj = json.loads(raw_text, parse_constant=_reject_non_finite_json)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        # Corrupt or non-finite JSON must fall through to core/atif.py validation.
        return None, False
    if not isinstance(raw_obj, Mapping):
        return None, False
    normalized, changed = normalize_harbor_result_payload(
        raw_obj,
        gpu_hourly_rate_usd=gpu_hourly_rate_usd,
    )
    return (normalized, True) if changed else (None, False)


def _ingest_trial_dir_compat(
    store: DuckDBTrajectoryStore,
    *,
    run_id: str,
    task_id: str,
    trial_dir: Path,
    allow_incomplete: bool,
    lock_sha256: str,
    anchor_tag: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    gpu_hourly_rate_usd: float | None = None,
) -> StoredTrial | None:
    """Ingest a trial directory with non-mutating Harbor 0.26.0 compat normalization."""
    result_path = trial_dir / "result.json"
    if not trial_dir.exists() or not trial_dir.is_dir() or not result_path.is_file():
        return store.ingest_trial_dir(
            run_id,
            task_id,
            trial_dir,
            allow_incomplete=allow_incomplete,
            lock_sha256=lock_sha256,
            anchor_tag=anchor_tag,
            metadata=metadata,
        )

    normalized_result, result_changed = _try_normalize_trial_result_file(
        result_path,
        gpu_hourly_rate_usd=gpu_hourly_rate_usd,
    )
    normalized_traj, traj_changed = _try_normalize_trajectory_file(
        _resolve_trial_trajectory_path(trial_dir)
    )
    if not result_changed and not traj_changed:
        return store.ingest_trial_dir(
            run_id,
            task_id,
            trial_dir,
            allow_incomplete=allow_incomplete,
            lock_sha256=lock_sha256,
            anchor_tag=anchor_tag,
            metadata=metadata,
        )

    # Stage a clean, read-only projection in a temporary directory so the user's
    # original Harbor trial artifacts remain completely untouched on disk.
    with tempfile.TemporaryDirectory() as tmp_dir:
        staged_dir = Path(tmp_dir) / trial_dir.name
        _stage_trial_dir_for_compat(
            trial_dir,
            staged_dir,
            normalized_result,
            normalized_traj,
        )
        result = store.ingest_trial_dir(
            run_id,
            task_id,
            staged_dir,
            allow_incomplete=allow_incomplete,
            lock_sha256=lock_sha256,
            anchor_tag=anchor_tag,
            metadata=metadata,
        )
        # Preserve the real source job_dir when this trial created the runs row.
        if result is not None:
            store.connection.execute(
                "UPDATE runs SET job_dir = ? WHERE run_id = ? AND job_dir = ?",
                [str(trial_dir.parent), result.run_id, str(staged_dir.parent)],
            )
        return result


def _resolve_job_dir_run_id(staged_job_dir: Path, run_id: str | None) -> str:
    """Resolve ``effective_run_id`` identically to ``DuckDBTrajectoryStore.ingest_job_dir``."""
    if run_id is not None and run_id.strip():
        return run_id.strip()
    for candidate_name in ("job_result.json", "result.json", "job.json", "config.json"):
        meta_path = staged_job_dir / candidate_name
        if not meta_path.is_file():
            continue
        raw = json.loads(
            meta_path.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite_json,
        )
        if isinstance(raw, Mapping):
            for key in ("run_id", "id", "job_name", "name"):
                val = raw.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    return staged_job_dir.resolve().name


def _inspect_exception_without_trajectory(
    trial_dir: Path,
    *,
    gpu_hourly_rate_usd: float | None = None,
) -> str | None:
    """Return the Harbor exception type if ``trial_dir`` aborted without ``trajectory.json``.

    Strictly validates ``result.json`` (including finite JSON and ``TrialResult`` schema
    after Harbor 0.26.0 compat normalization) so corrupt or non-exception trials without
    ``trajectory.json`` still fail loudly with ``ATIFValidationError``.
    """
    result_path = trial_dir / "result.json"
    if not result_path.is_file():
        return None
    try:
        raw_text = result_path.read_text(encoding="utf-8")
        raw_obj = json.loads(raw_text, parse_constant=_reject_non_finite_json)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(raw_obj, Mapping):
        return None

    exc_type, _ = _extract_exception_details_from_result_obj(raw_obj)
    if exc_type is None:
        return None

    normalized, _ = normalize_harbor_result_payload(
        raw_obj,
        gpu_hourly_rate_usd=gpu_hourly_rate_usd,
    )
    try:
        TrialResult.model_validate(normalized)
    except ValidationError as exc:
        raise ATIFValidationError(
            f"Invalid Harbor exception result.json in {result_path}: {exc}"
        ) from exc
    return exc_type


def _ingest_job_dir_compat(
    store: DuckDBTrajectoryStore,
    job_dir: Path,
    *,
    run_id: str | None = None,
    lock_sha256: str,
    anchor_tag: str | None = None,
    gpu_hourly_rate_usd: float | None = None,
) -> int:
    """Ingest a Harbor job directory with non-mutating Harbor 0.26.0 compat support."""
    if not job_dir.exists() or not job_dir.is_dir():
        return store.ingest_job_dir(
            job_dir,
            run_id=run_id,
            lock_sha256=lock_sha256,
            anchor_tag=anchor_tag,
        )

    trial_dirs = [
        entry
        for entry in sorted(job_dir.iterdir(), key=lambda p: p.name)
        if entry.is_dir() and not entry.name.startswith(".") and entry.name != "__pycache__"
    ]
    complete_trial_dirs: list[Path] = []
    skipped_exception_trials: list[tuple[str, str]] = []
    normalized_by_trial: dict[str, dict[str, Any] | None] = {}
    normalized_traj_by_trial: dict[str, dict[str, Any] | None] = {}
    any_changed = False
    for trial_dir in trial_dirs:
        traj_path = _resolve_trial_trajectory_path(trial_dir)
        if traj_path is None:
            exc_type = _inspect_exception_without_trajectory(
                trial_dir,
                gpu_hourly_rate_usd=gpu_hourly_rate_usd,
            )
            if exc_type is not None:
                skipped_exception_trials.append((trial_dir.name, exc_type))
                continue

        complete_trial_dirs.append(trial_dir)
        normalized, changed = _try_normalize_trial_result_file(
            trial_dir / "result.json",
            gpu_hourly_rate_usd=gpu_hourly_rate_usd,
        )
        norm_traj, traj_changed = _try_normalize_trajectory_file(traj_path)
        normalized_by_trial[trial_dir.name] = normalized if changed else None
        normalized_traj_by_trial[trial_dir.name] = norm_traj if traj_changed else None
        any_changed = any_changed or changed or traj_changed

    if skipped_exception_trials:
        preview = ", ".join(
            f"{name}:{exc}" for name, exc in skipped_exception_trials[:5]
        )
        if len(skipped_exception_trials) > 5:
            preview = f"{preview}, ..."
        logger.warning(
            "KeelCI: skipping %d Harbor exception trial(s) without trajectory.json in %s (%s)",
            len(skipped_exception_trials),
            job_dir,
            preview,
        )
        if not complete_trial_dirs:
            raise ATIFValidationError(
                f"No complete trials with trajectory.json found in {job_dir} "
                f"({len(skipped_exception_trials)} Harbor exception trial(s) skipped)"
            )
        any_changed = True

    if not any_changed:
        return store.ingest_job_dir(
            job_dir,
            run_id=run_id,
            lock_sha256=lock_sha256,
            anchor_tag=anchor_tag,
        )

    # Stage a transient mirror of job_dir with normalized compat files so
    # store.ingest_job_dir preserves atomic run creation, metadata, and strict checks
    # without mutating the source Harbor artifacts on disk.
    with tempfile.TemporaryDirectory() as tmp_dir:
        staged_job_dir = Path(tmp_dir) / job_dir.name
        staged_job_dir.mkdir(parents=True, exist_ok=True)
        for meta_name in ("job_result.json", "result.json", "job.json", "config.json"):
            meta_src = job_dir / meta_name
            if meta_src.is_file():
                shutil.copy2(meta_src, staged_job_dir / meta_name)
        for trial_dir in complete_trial_dirs:
            _stage_trial_dir_for_compat(
                trial_dir,
                staged_job_dir / trial_dir.name,
                normalized_by_trial.get(trial_dir.name),
                normalized_traj_by_trial.get(trial_dir.name),
            )
        ingested = store.ingest_job_dir(
            staged_job_dir,
            run_id=run_id,
            lock_sha256=lock_sha256,
            anchor_tag=anchor_tag,
        )
        # Preserve the original source job_dir path in the DuckDB runs table.
        effective_run_id = _resolve_job_dir_run_id(staged_job_dir, run_id)
        store.connection.execute(
            "UPDATE runs SET job_dir = ? WHERE run_id = ? AND job_dir = ?",
            [str(job_dir), effective_run_id, str(staged_job_dir)],
        )
        return ingested


def _aggregate_task_fingerprints(
    task_id: str,
    replicates: Sequence[TrialFingerprint],
) -> TrialFingerprint:
    """Aggregate one or more replicate fingerprints into a single task-level pair input."""
    if len(replicates) == 1:
        return replicates[0]

    rewards = [fp.reward for fp in replicates if fp.reward is not None]
    mean_reward = (sum(rewards) / len(rewards)) if rewards else None
    costs = [fp.cost_usd for fp in replicates if fp.cost_usd is not None]
    mean_cost = (sum(costs) / len(costs)) if costs else None
    mean_crr = sum(fp.crr for fp in replicates) / len(replicates)
    max_hard = max(fp.hard_boundary_violations for fp in replicates)
    violated_rules = sorted({rule for fp in replicates for rule in fp.violated_rule_ids})

    first = replicates[0]
    return TrialFingerprint(
        trial_id=first.trial_id,
        run_id=first.run_id,
        task_id=task_id,
        reward=mean_reward,
        cost_usd=mean_cost,
        semaplc_unverified_exit=any(fp.semaplc_unverified_exit for fp in replicates),
        blind_retry_count=max(fp.blind_retry_count for fp in replicates),
        file_thrash_entropy=sum(fp.file_thrash_entropy for fp in replicates) / len(replicates),
        unverified_edit_ratio=sum(fp.unverified_edit_ratio for fp in replicates) / len(replicates),
        schema_violation_rate=sum(fp.schema_violation_rate for fp in replicates) / len(replicates),
        silent_tool_response_drift=(
            sum(fp.silent_tool_response_drift for fp in replicates) / len(replicates)
        ),
        tool_error_recovery_rate=(
            sum(fp.tool_error_recovery_rate for fp in replicates) / len(replicates)
        ),
        prompt_cache_hit_ratio=(
            sum(fp.prompt_cache_hit_ratio for fp in replicates) / len(replicates)
        ),
        thinking_token_retention_slope=(
            sum(fp.thinking_token_retention_slope for fp in replicates) / len(replicates)
        ),
        context_growth_rate=sum(fp.context_growth_rate for fp in replicates) / len(replicates),
        tokens_per_verified_step=(
            sum(fp.tokens_per_verified_step for fp in replicates) / len(replicates)
        ),
        redundant_read_ratio=sum(fp.redundant_read_ratio for fp in replicates) / len(replicates),
        compaction_cliff_count=max(fp.compaction_cliff_count for fp in replicates),
        hard_boundary_violations=max_hard,
        crr=mean_crr,
        violated_rule_ids=violated_rules,
    )


class AsyncHarborJobController:
    """``JobControllerProtocol`` adapter for Harbor's ``AsyncHarbor`` HTTP client."""

    def __init__(
        self,
        *,
        client: Any | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        if timeout <= 0.0 or not math.isfinite(timeout):
            raise ValueError(f"timeout must be positive and finite, got {timeout!r}")
        self._client: Any | None = client
        self._base_url: str | None = base_url
        self._api_key: str | None = api_key
        self._timeout: float = timeout
        self.cancel_reasons: dict[str, str] = {}
        self.cancelled_jobs: set[str] = set()

    def _resolve_client(self) -> Any:
        """Lazily import ``harbor.client.AsyncHarbor`` when no client was injected."""
        if self._client is not None:
            return self._client
        try:
            harbor_client_mod = importlib.import_module("harbor.client")
        except ImportError as exc:
            raise HarborDependencyError(
                "Optional 'harbor' package is required for AsyncHarborJobController. "
                "Install it with 'uv sync --extra harbor'."
            ) from exc

        async_harbor_cls = getattr(harbor_client_mod, "AsyncHarbor", None)
        if async_harbor_cls is None:
            raise HarborDependencyError(
                "Loaded 'harbor.client' module does not expose 'AsyncHarbor'."
            )

        kwargs: dict[str, Any] = {"timeout": self._timeout}
        if self._base_url is not None:
            kwargs["base_url"] = self._base_url
        if self._api_key is not None:
            kwargs["api_key"] = self._api_key
        self._client = async_harbor_cls(**kwargs)
        return self._client

    async def cancel_job(self, job_id: str, reason: str) -> None:
        """Cancel a live Harbor server job with ``force=True`` and record ``reason``."""
        clean_job_id = job_id.strip()
        if not clean_job_id:
            raise HarborInfraError("job_id must be a non-empty string")
        client = self._resolve_client()
        try:
            await client.jobs.cancel(clean_job_id, force=True)
        except HarborDependencyError:
            raise
        except Exception as exc:
            raise HarborInfraError(
                f"Failed to cancel Harbor job {clean_job_id!r}: {exc}"
            ) from exc
        self.cancel_reasons[clean_job_id] = reason
        self.cancelled_jobs.add(clean_job_id)

    async def get_job_status(self, job_id: str) -> str:
        """Fetch current Harbor job state via ``client.jobs.get(job_id)``."""
        clean_job_id = job_id.strip()
        if not clean_job_id:
            raise HarborInfraError("job_id must be a non-empty string")
        client = self._resolve_client()
        try:
            detail = await client.jobs.get(clean_job_id)
        except HarborDependencyError:
            raise
        except Exception as exc:
            raise HarborInfraError(
                f"Failed to query Harbor job status for {clean_job_id!r}: {exc}"
            ) from exc
        state_val = getattr(detail, "state", None)
        if state_val is None:
            state_val = getattr(detail, "status", "unknown")
        return _enum_or_str(state_val, default="unknown")


class LocalJobController:
    """In-process ``JobControllerProtocol`` adapter for local ``harbor.job.Job`` runs.

    Harbor 0.26.0's local ``Job`` executes queued trials via ``asyncio.TaskGroup``
    over ``job._remaining_trial_configs`` and exposes no ``.cancel()`` method.
    ``LocalJobController.cancel_job`` clears remaining trial configs, cancels any
    attached pending ``asyncio.Task`` objects (excluding the current task), invokes
    ``job.cancel()`` when present, and notifies optional ``cancel_event`` /
    ``on_cancel`` hooks.
    """

    def __init__(
        self,
        job: Any | None = None,
        *,
        cancel_event: asyncio.Event | None = None,
        tasks: Iterable[asyncio.Task[Any]] | None = None,
        on_cancel: Callable[[str, str], Awaitable[None] | None] | None = None,
    ) -> None:
        self._job: Any | None = job
        self._cancel_event: asyncio.Event | None = cancel_event
        self._tasks: list[asyncio.Task[Any]] = list(tasks) if tasks is not None else []
        self._on_cancel: Callable[[str, str], Awaitable[None] | None] | None = on_cancel
        self._cancelled: bool = False
        self._cancel_reason: str = ""
        self._wrapped_queues: set[int] = set()
        self.cancel_reasons: dict[str, str] = {}
        self.statuses: dict[str, str] = {}
        self.cancelled_jobs: set[str] = set()
        if job is not None:
            self.install_queue_interceptor(job)

    def attach_job(self, job: Any) -> None:
        """Bind a local ``Job`` instance after controller construction."""
        self._job = job
        self.install_queue_interceptor(job)

    @staticmethod
    def _build_cancelled_trial_result(trial_config: Any, reason: str) -> Any:
        """Build a clean Harbor 0.26.0 ``TrialResult`` for a KeelCI-skipped trial."""
        trial_name = str(getattr(trial_config, "trial_name", "cancelled-trial"))
        task_obj = getattr(trial_config, "task", None)
        task_name = _extract_task_id_from_config(trial_config) or trial_name
        get_task_id = getattr(task_obj, "get_task_id", None) if task_obj is not None else None
        task_id = get_task_id() if callable(get_task_id) else None
        now_utc = datetime.now(UTC)
        msg = f"KeelCI early-stopped before trial execution: {reason}"

        try:
            tr_mod = importlib.import_module("harbor.models.trial.result")
            trial_result_cls = tr_mod.TrialResult
            exc_info_cls = tr_mod.ExceptionInfo
            agent_info_cls = tr_mod.AgentInfo
            model_info_cls = getattr(tr_mod, "ModelInfo", None)

            agent_cfg = getattr(trial_config, "agent", None)
            agent_name = str(getattr(agent_cfg, "name", None) or "unknown")
            agent_version = str(getattr(agent_cfg, "version", None) or "unknown")
            model_info = None
            raw_model_name = getattr(agent_cfg, "model_name", None)
            if (
                model_info_cls is not None
                and isinstance(raw_model_name, str)
                and raw_model_name.strip()
            ):
                clean_model = raw_model_name.strip()
                if "/" in clean_model:
                    provider, model_slug = clean_model.split("/", 1)
                else:
                    provider, model_slug = "unknown", clean_model
                model_info = model_info_cls(name=model_slug, provider=provider)

            if task_id is None:
                task_id_mod = importlib.import_module("harbor.models.task.id")
                local_task_id_cls = getattr(task_id_mod, "LocalTaskId", None)
                task_path = getattr(task_obj, "path", None)
                if local_task_id_cls is not None:
                    task_id = local_task_id_cls(path=Path(str(task_path or task_name)))

            raw_checksum = getattr(task_obj, "checksum", None)
            task_checksum = str(raw_checksum) if isinstance(raw_checksum, str) else ""
            raw_source = getattr(task_obj, "source", None)
            source = str(raw_source) if isinstance(raw_source, str) else None

            exc_kwargs: dict[str, Any] = {
                "exception_type": "CancelledError",
                "exception_message": msg,
                "exception_traceback": "",
                "occurred_at": now_utc,
            }
            kwargs: dict[str, Any] = {
                "task_name": task_name,
                "trial_name": trial_name,
                "trial_uri": f"file://cancelled/{trial_name}",
                "task_checksum": task_checksum,
                "source": source,
                "config": trial_config,
                "agent_info": agent_info_cls(
                    name=agent_name,
                    version=agent_version,
                    model_info=model_info,
                ),
                "started_at": now_utc,
                "finished_at": now_utc,
                "exception_info": exc_info_cls(**exc_kwargs),
            }
            if task_id is not None:
                kwargs["task_id"] = task_id
            return trial_result_cls(**kwargs)
        except Exception:
            return {
                "task_name": task_name,
                "trial_name": trial_name,
                "exception_info": {
                    "exception_type": "CancelledError",
                    "exception_message": msg,
                },
            }

    def install_queue_interceptor(self, job: Any) -> None:
        """Wrap Harbor 0.26.0 ``job._trial_queue._run_trial`` to short-circuit cancelled trials."""
        queue = getattr(job, "_trial_queue", None)
        if queue is None:
            return
        orig_run = getattr(queue, "_run_trial", None)
        if not callable(orig_run) or id(queue) in self._wrapped_queues:
            return

        controller = self

        async def _keelci_guarded_run_trial(trial_config: Any) -> Any:
            if controller._cancelled:
                return controller._build_cancelled_trial_result(
                    trial_config,
                    controller._cancel_reason or "early-stopped",
                )
            sem = getattr(queue, "_semaphore", None)
            exec_retries = getattr(queue, "_execute_trial_with_retries", None)
            if sem is not None and callable(exec_retries):
                async with sem:
                    if controller._cancelled:
                        return controller._build_cancelled_trial_result(
                            trial_config,
                            controller._cancel_reason or "early-stopped",
                        )
                    return await exec_retries(trial_config)
            return await orig_run(trial_config)

        queue._run_trial = _keelci_guarded_run_trial
        self._wrapped_queues.add(id(queue))

    def attach_tasks(self, tasks: Iterable[asyncio.Task[Any]]) -> None:
        """Register in-flight ``asyncio.Task`` handles for local cancellation."""
        for task in tasks:
            if task not in self._tasks:
                self._tasks.append(task)

    async def cancel_job(self, job_id: str, reason: str) -> None:
        """Halt remaining local trial configs and cancel pending tasks idempotently."""
        clean_job_id = job_id.strip() or "local-job"
        self._cancelled = True
        if not self._cancel_reason:
            self._cancel_reason = reason

        try:
            current_task = asyncio.current_task()
            if self._job is not None:
                remaining = getattr(self._job, "_remaining_trial_configs", None)
                if isinstance(remaining, list) or (
                    remaining is not None and hasattr(remaining, "clear")
                ):
                    remaining.clear()

                job_tasks = getattr(self._job, "_tasks", None)
                if isinstance(job_tasks, Iterable):
                    for task in list(job_tasks):
                        if (
                            isinstance(task, asyncio.Task)
                            and task is not current_task
                            and not task.done()
                        ):
                            task.cancel()

                cancel_fn = getattr(self._job, "cancel", None)
                if callable(cancel_fn):
                    res = cancel_fn()
                    if inspect.isawaitable(res):
                        await res

            for task in list(self._tasks):
                if task is not current_task and not task.done():
                    task.cancel()

            if self._on_cancel is not None:
                cb_result = self._on_cancel(clean_job_id, reason)
                if inspect.isawaitable(cb_result):
                    await cb_result
        except Exception as exc:
            raise HarborInfraError(
                f"LocalJobController failed cancelling job {clean_job_id!r}: {exc}"
            ) from exc

        if self._cancel_event is not None:
            self._cancel_event.set()
        self.cancel_reasons[clean_job_id] = reason
        self.statuses[clean_job_id] = "cancelled"
        self.cancelled_jobs.add(clean_job_id)

    async def get_job_status(self, job_id: str) -> str:
        """Return ``'cancelled'`` once cancelled, otherwise inspect local job status."""
        clean_job_id = job_id.strip() or "local-job"
        if clean_job_id in self.statuses:
            return self.statuses[clean_job_id]
        if self._job is not None:
            raw_status = getattr(self._job, "status", getattr(self._job, "state", "running"))
            return _enum_or_str(raw_status, default="running")
        return "running"


def _register_with_harbor_base_plugin(plugin_cls: type[Any]) -> bool:
    """Register ``plugin_cls`` with Harbor's ``BaseJobPlugin`` ABC when installed."""
    try:
        plugin_mod = importlib.import_module("harbor.models.job.plugin")
    except ImportError:
        return False

    base_cls = getattr(plugin_mod, "BaseJobPlugin", None)
    if base_cls is not None and hasattr(base_cls, "register"):
        base_cls.register(plugin_cls)
        return True
    return False


class KeelCIPlugin:
    """Harbor 0.26.0 live early-stopping and behavioral safety gate plugin.

    Lifecycle:
    1. ``on_job_start(job)`` opens/binds the DuckDB store, resolves baseline (and
       optional anchor) fingerprints, pre-commits a deterministic ``pi``-order
       task permutation, initializes ``PairedONSEProcess``, and registers
       ``job.on_trial_ended(self.on_trial_ended)``.
    2. ``on_trial_ended(event)`` incrementally ingests each trial directory with
       ``allow_incomplete=True``, detects GPU/Docker/OOM infra errors, computes
       and saves ``TrialFingerprint``, notifies ``CaptureHookProtocol`` hooks,
       triggers immediate cancellation on ``hard_boundary_violations > 0``, and
       pushes completed tasks onto a ``heapq`` min-heap so ``PairedONSEProcess``
       steps strictly in ``pi``-order.
    3. ``on_job_end(job_result)`` finalizes the gate summary, persists any
       unpersisted traces, and closes the DuckDB store if owned by the plugin.
    """

    def __init__(
        self,
        *,
        baseline_run_id: str | None = None,
        anchor_run_id: str | None = None,
        baseline_job_dir: Path | str | None = None,
        anchor_job_dir: Path | str | None = None,
        baseline_fingerprints: (
            Mapping[str, TrialFingerprint] | Sequence[TrialFingerprint] | None
        ) = None,
        anchor_fingerprints: (
            Mapping[str, TrialFingerprint] | Sequence[TrialFingerprint] | None
        ) = None,
        db_path: Path | str | None = None,
        store: DuckDBTrajectoryStore | None = None,
        constraints: ConstraintsConfig | Path | str | None = None,
        prompt_tokens_includes_cached: bool | str = True,
        lock_sha256: str = "",
        candidate_run_id: str | None = None,
        gate_run_id: str | None = None,
        dual_anchor_mode: DualAnchorMode = "vovk-wang",
        threshold: float | str | None = None,
        weights: tuple[float, float, float] = VW_WEIGHTS,
        permutation_seed: int | str | None = 42,
        seed: int | str | None = None,
        task_order: Sequence[str] | None = None,
        total_tasks: int | str | None = None,
        replicates_per_task: int | str | None = None,
        eps: float | str = 1e-6,
        controller: JobControllerProtocol | None = None,
        harbor_base_url: str | None = None,
        harbor_api_key: str | None = None,
        hooks: Sequence[CaptureHookProtocol] | None = None,
        capture_hooks: Sequence[CaptureHookProtocol] | None = None,
        persist_traces: bool | str = True,
        on_trace: Callable[[EProcessTracePoint, TrialFingerprint], None] | None = None,
        gpu_hourly_rate_usd: float | str | None = None,
        **extra_kwargs: Any,
    ) -> None:
        if extra_kwargs:
            unknown = ", ".join(sorted(extra_kwargs))
            raise ValueError(f"Unsupported KeelCIPlugin keyword argument(s): {unknown}")

        if dual_anchor_mode not in ("vovk-wang", "bonferroni"):
            raise ValueError(
                f"Unsupported dual_anchor_mode {dual_anchor_mode!r}; "
                "expected 'vovk-wang' or 'bonferroni'"
            )

        self._baseline_run_id = baseline_run_id
        self._anchor_run_id = anchor_run_id
        self._baseline_job_dir = Path(baseline_job_dir) if baseline_job_dir is not None else None
        self._anchor_job_dir = Path(anchor_job_dir) if anchor_job_dir is not None else None
        self._raw_baseline_fps = baseline_fingerprints
        self._raw_anchor_fps = anchor_fingerprints
        self._db_path = db_path
        self._external_store = store
        self._store: DuckDBTrajectoryStore | None = store
        self._owns_store: bool = False

        if isinstance(constraints, ConstraintsConfig):
            self._constraints: ConstraintsConfig | None = constraints
        elif constraints is not None:
            self._constraints = load_constraints(Path(constraints))
        else:
            self._constraints = None

        self._prompt_tokens_includes_cached = _coerce_bool(
            prompt_tokens_includes_cached, field_name="prompt_tokens_includes_cached"
        )
        self._lock_sha256 = lock_sha256
        self._configured_candidate_run_id = candidate_run_id
        self._configured_gate_run_id = gate_run_id
        self._dual_anchor_mode: DualAnchorMode = dual_anchor_mode
        self._threshold = _coerce_optional_float(threshold, field_name="threshold")
        self._weights = weights

        resolved_seed = (
            _coerce_optional_int(seed, field_name="seed")
            if seed is not None
            else _coerce_optional_int(permutation_seed, field_name="permutation_seed")
        )
        self._permutation_seed: int | None = resolved_seed
        self._configured_task_order: list[str] | None = (
            self._validate_task_order(task_order) if task_order is not None else None
        )
        self._configured_total_tasks = _coerce_optional_int(total_tasks, field_name="total_tasks")
        if self._configured_total_tasks is not None and self._configured_total_tasks < 0:
            raise ValueError("total_tasks must be >= 0")

        self._replicates_per_task = _coerce_optional_int(
            replicates_per_task, field_name="replicates_per_task"
        )
        if self._replicates_per_task is not None and self._replicates_per_task < 1:
            raise ValueError("replicates_per_task must be >= 1")

        parsed_eps = _coerce_optional_float(eps, field_name="eps")
        if parsed_eps is None or parsed_eps <= 0.0:
            raise ValueError(f"eps must be positive and finite, got {eps!r}")
        self._eps: float = parsed_eps

        self._controller: JobControllerProtocol | None = controller
        self._harbor_base_url = harbor_base_url
        self._harbor_api_key = harbor_api_key

        merged_hooks: list[CaptureHookProtocol] = []
        if hooks is not None:
            merged_hooks.extend(hooks)
        if capture_hooks is not None:
            merged_hooks.extend(capture_hooks)
        self._hooks: list[CaptureHookProtocol] = merged_hooks

        self._persist_traces = _coerce_bool(persist_traces, field_name="persist_traces")
        self._on_trace = on_trace
        parsed_gpu_rate = _coerce_optional_float(
            gpu_hourly_rate_usd, field_name="gpu_hourly_rate_usd"
        )
        if parsed_gpu_rate is not None and parsed_gpu_rate < 0.0:
            raise ValueError(
                f"gpu_hourly_rate_usd must be >= 0.0, got {gpu_hourly_rate_usd!r}"
            )
        self._gpu_hourly_rate_usd: float | None = (
            parsed_gpu_rate if parsed_gpu_rate is not None and parsed_gpu_rate > 0.0 else None
        )

        # Runtime state initialized during on_job_start(job).
        self._lock = asyncio.Lock()
        self._job: Any | None = None
        self._job_id: str = "harbor-job"
        self._candidate_run_id: str = "candidate"
        self._gate_run_id: str = "gate-run"
        self._resolved_baseline_run_id: str | None = (
            baseline_run_id.strip()
            if isinstance(baseline_run_id, str) and baseline_run_id.strip()
            else None
        )
        self._resolved_anchor_run_id: str | None = (
            anchor_run_id.strip()
            if isinstance(anchor_run_id, str) and anchor_run_id.strip()
            else None
        )
        self._baseline_fps: dict[str, TrialFingerprint] = {}
        self._anchor_fps: dict[str, TrialFingerprint] | None = None
        self._pi_order: list[str] = []
        self._pi_rank: dict[str, int] = {}
        self._expected_replicates: dict[str, int] = {}
        self._total_tasks: int = 0
        self._eprocess: PairedONSEProcess | None = None

        self._heap: list[tuple[int, str, TrialFingerprint | None]] = []
        self._queued_ranks: set[int] = set()
        self._next_pi_idx: int = 0
        self._pending_replicates: dict[str, list[TrialFingerprint]] = {}
        self._candidate_fps: dict[str, TrialFingerprint] = {}
        self._inspected_task_ids: set[str] = set()
        self._evaluated_task_ids: list[str] = []
        self._evaluated_task_set: set[str] = set()

        self._cancel_triggered: bool = False
        self._hard_boundary_triggered: bool = False
        self._hard_stop_task_id: str | None = None
        self._hard_stop_pair_idx: int | None = None
        self._violated_rule_ids: list[str] = []
        self._infra_error: bool = False
        self._stop_reason: str | None = None
        self._exit_code: ExitCode = ExitCode.OK
        self._gate_result: DualAnchorGateResult | None = None
        self._started: bool = False
        self._ended: bool = False
        self._warnings: list[str] = []

    @staticmethod
    def _validate_task_order(task_order: Sequence[str]) -> list[str]:
        seen: set[str] = set()
        cleaned: list[str] = []
        for raw_id in task_order:
            tid = raw_id.strip()
            if not tid:
                raise ValueError("task_order entries must be non-empty strings")
            if tid not in seen:
                seen.add(tid)
                cleaned.append(tid)
        return cleaned

    def _ensure_store(self) -> DuckDBTrajectoryStore:
        """Return the active store, opening one on ``db_path`` / ``:memory:`` if needed."""
        if self._store is not None:
            return self._store
        target: Path | str = self._db_path if self._db_path is not None else ":memory:"
        self._store = DuckDBTrajectoryStore(target)
        self._owns_store = True
        return self._store

    def _load_fingerprint_map(
        self,
        store: DuckDBTrajectoryStore,
        *,
        direct: Mapping[str, TrialFingerprint] | Sequence[TrialFingerprint] | None,
        run_id: str | None,
        job_dir: Path | None,
        label: str,
        anchor_tag: str | None = None,
    ) -> tuple[dict[str, TrialFingerprint], str | None]:
        """Resolve task-level baseline/anchor fingerprints and effective run ID."""
        clean_run_id = run_id.strip() if isinstance(run_id, str) and run_id.strip() else None
        grouped: dict[str, list[TrialFingerprint]] = {}
        if direct is not None:
            items = list(direct.values()) if isinstance(direct, Mapping) else list(direct)
            for fp in items:
                grouped.setdefault(fp.task_id, []).append(fp)
            return (
                {
                    tid: _aggregate_task_fingerprints(tid, fps)
                    for tid, fps in sorted(grouped.items())
                },
                clean_run_id,
            )

        resolved_run_id = clean_run_id
        if job_dir is not None:
            resolved_run_id = clean_run_id or f"{label}-{job_dir.resolve().name}"
            if not store.list_trials(resolved_run_id):
                _ingest_job_dir_compat(
                    store,
                    job_dir,
                    run_id=resolved_run_id,
                    lock_sha256=self._lock_sha256,
                    anchor_tag=anchor_tag,
                    gpu_hourly_rate_usd=self._gpu_hourly_rate_usd,
                )

        if resolved_run_id is None:
            return {}, None

        rows = store.list_fingerprints(resolved_run_id)
        if rows and self._constraints is None:
            fps = [TrialFingerprint.from_db_record(row) for row in rows]
        else:
            trials = store.list_trials(resolved_run_id)
            if not trials:
                raise ConstraintConfigError(
                    f"No trials or fingerprints found in DuckDB for {label} run {resolved_run_id!r}"
                )
            run_record = store.get_run(resolved_run_id)
            eff_job_dir = (
                job_dir
                if job_dir is not None and job_dir.is_dir()
                else (
                    Path(run_record.job_dir)
                    if run_record is not None and run_record.job_dir
                    else None
                )
            )
            fps = self._compute_run_fingerprints_with_trajectories(
                store,
                resolved_run_id,
                trials=trials,
                job_dir=eff_job_dir,
            )

        for fp in fps:
            grouped.setdefault(fp.task_id, []).append(fp)
        return (
            {
                tid: _aggregate_task_fingerprints(tid, fps_list)
                for tid, fps_list in sorted(grouped.items())
            },
            resolved_run_id,
        )

    def _compute_run_fingerprints_with_trajectories(
        self,
        store: DuckDBTrajectoryStore,
        run_id: str,
        *,
        trials: Sequence[StoredTrial],
        job_dir: Path | None,
    ) -> list[TrialFingerprint]:
        """Recompute run fingerprints, loading ATIF trajectories from ``job_dir`` when on disk."""
        disk_traj_by_key: dict[str, Path] | None = None
        if job_dir is not None and job_dir.is_dir():
            disk_traj_by_key = {}
            for entry in sorted(job_dir.iterdir(), key=lambda p: p.name):
                if (
                    not entry.is_dir()
                    or entry.name.startswith(".")
                    or entry.name == "__pycache__"
                ):
                    continue
                resolved = _resolve_trial_trajectory_path(entry)
                if resolved is None:
                    continue
                disk_traj_by_key.setdefault(entry.name, resolved)
                disk_traj_by_key.setdefault(f"{run_id}:{entry.name}", resolved)
                res_path = entry / "result.json"
                if res_path.is_file():
                    try:
                        raw = json.loads(
                            res_path.read_text(encoding="utf-8"),
                            parse_constant=_reject_non_finite_json,
                        )
                    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
                        raw = None
                    if isinstance(raw, Mapping):
                        for key in ("id", "trial_name", "task_name"):
                            val = raw.get(key)
                            if isinstance(val, str) and val.strip():
                                disk_traj_by_key.setdefault(val.strip(), resolved)

        fps: list[TrialFingerprint] = []
        for trial in trials:
            steps = store.get_trial_steps(trial.trial_id)
            tool_calls = store.get_trial_tool_calls(trial.trial_id)
            traj_path: Path | None = None
            if job_dir is not None and job_dir.is_dir():
                for cand_dir in (job_dir / trial.trial_id, job_dir / trial.task_id):
                    if cand_dir.is_dir():
                        traj_path = _resolve_trial_trajectory_path(cand_dir)
                        if traj_path is not None:
                            break
                if traj_path is None and disk_traj_by_key is not None:
                    traj_path = disk_traj_by_key.get(trial.trial_id) or disk_traj_by_key.get(
                        trial.task_id
                    )

            trajectory: ATIFTrajectory | None = None
            if traj_path is not None and traj_path.is_file():
                try:
                    trajectory = _load_atif_trajectory_compat(traj_path)
                except ATIFValidationError:
                    trajectory = None

            fp = compute_trial_fingerprint(
                trial,
                steps,
                tool_calls,
                constraints=self._constraints,
                prompt_tokens_includes_cached=self._prompt_tokens_includes_cached,
                trajectory=trajectory,
            )
            store.save_fingerprint(fp.to_db_record())
            fps.append(fp)
        return fps

    def _persist_candidate_gate_metadata(self, store: DuckDBTrajectoryStore) -> None:
        """Record ``gate_run_id`` metadata on candidate ``runs.metadata_json``."""
        run_row = store.get_run(self._candidate_run_id)
        if run_row is None:
            return
        merged_meta = dict(run_row.metadata_json or {})
        merged_meta["gate_run_id"] = self._gate_run_id
        gate_ids_raw = merged_meta.get("gate_run_ids")
        gate_ids = list(gate_ids_raw) if isinstance(gate_ids_raw, list) else []
        if self._gate_run_id not in gate_ids:
            gate_ids.append(self._gate_run_id)
        merged_meta["gate_run_ids"] = gate_ids

        gate = self._eprocess.result() if self._eprocess is not None else None
        stop_task_id = (
            gate.stop_task_id
            if gate is not None and gate.stop_task_id is not None
            else self._hard_stop_task_id
        )
        stop_pair_idx = (
            gate.stop_pair_idx
            if gate is not None and gate.stop_pair_idx is not None
            else self._hard_stop_pair_idx
        )
        gate_runs_raw = merged_meta.get("gate_runs")
        gate_runs: dict[str, Any] = (
            dict(gate_runs_raw) if isinstance(gate_runs_raw, Mapping) else {}
        )
        resolved_mode: DualAnchorMode = (
            self._eprocess.dual_anchor_mode
            if self._eprocess is not None
            else self._dual_anchor_mode
        )
        if self._eprocess is not None:
            resolved_threshold = float(self._eprocess.threshold)
        elif self._threshold is not None:
            resolved_threshold = float(self._threshold)
        else:
            resolved_threshold = (
                40.0
                if (self._dual_anchor_mode == "bonferroni" and self._anchor_fps is not None)
                else 20.0
            )
        gate_runs[self._gate_run_id] = {
            "baseline_run_id": self._resolved_baseline_run_id,
            "anchor_run_id": self._resolved_anchor_run_id,
            "dual_anchor_mode": resolved_mode,
            "threshold": resolved_threshold,
            "stop_task_id": stop_task_id,
            "stop_pair_idx": stop_pair_idx,
            "hard_boundary_triggered": self._hard_boundary_triggered,
            "evaluated_tasks": self.evaluated_tasks,
            "total_tasks": self._total_tasks,
            "completed": self._ended,
        }
        merged_meta["gate_runs"] = gate_runs
        store.connection.execute(
            "UPDATE runs SET metadata_json = ? WHERE run_id = ?",
            [json.dumps(merged_meta, ensure_ascii=False, allow_nan=False), self._candidate_run_id],
        )

    def _extract_job_plan(self, job: Any) -> tuple[list[str], dict[str, int], int]:
        """Extract planned task IDs, replicate counts, and total task count from ``job``."""
        counts: dict[str, int] = {}
        ordered_unique: list[str] = []

        for attr in ("_trial_configs", "trial_configs", "_remaining_trial_configs", "task_ids"):
            configs = getattr(job, attr, None)
            if isinstance(configs, Sequence) and not isinstance(configs, (str, bytes)):
                for cfg in configs:
                    tid = _extract_task_id_from_config(cfg)
                    if tid is not None:
                        if tid not in counts:
                            ordered_unique.append(tid)
                            counts[tid] = 0
                        counts[tid] += 1
                if ordered_unique:
                    break

        job_len = 0
        if hasattr(job, "__len__"):
            try:
                job_len = len(job)
            except TypeError:
                job_len = 0

        return ordered_unique, counts, job_len

    async def on_job_start(self, job: Any) -> None:
        """Harbor 0.26.0 lifecycle hook: pre-commit ``pi``-order and subscribe to trial end."""
        self._job = job
        resolved_job_id = "harbor-job"
        for candidate_id in (
            getattr(job, "id", None),
            getattr(job, "job_id", None),
            getattr(getattr(job, "config", None), "job_name", None),
        ):
            if candidate_id is not None:
                cleaned_id = str(candidate_id).strip()
                if cleaned_id:
                    resolved_job_id = cleaned_id
                    break
        self._job_id = resolved_job_id

        clean_cand_id = (
            self._configured_candidate_run_id.strip()
            if isinstance(self._configured_candidate_run_id, str)
            and self._configured_candidate_run_id.strip()
            else None
        )
        clean_gate_id = (
            self._configured_gate_run_id.strip()
            if isinstance(self._configured_gate_run_id, str)
            and self._configured_gate_run_id.strip()
            else None
        )
        self._candidate_run_id = clean_cand_id or f"cand-{self._job_id}"
        self._gate_run_id = clean_gate_id or f"gate-{self._job_id}"
        self._warnings.clear()

        store = self._ensure_store()

        # Step 1: Load baseline and optional anchor fingerprints.
        self._baseline_fps, self._resolved_baseline_run_id = self._load_fingerprint_map(
            store,
            direct=self._raw_baseline_fps,
            run_id=self._baseline_run_id,
            job_dir=self._baseline_job_dir,
            label="baseline",
        )
        if not self._baseline_fps:
            raise ValueError(
                "KeelCIPlugin requires baseline_fingerprints, "
                "baseline_run_id, or baseline_job_dir"
            )

        has_anchor_source = (
            self._raw_anchor_fps is not None
            or self._anchor_run_id is not None
            or self._anchor_job_dir is not None
        )
        if has_anchor_source:
            loaded_anchor, resolved_anchor_id = self._load_fingerprint_map(
                store,
                direct=self._raw_anchor_fps,
                run_id=self._anchor_run_id,
                job_dir=self._anchor_job_dir,
                label="anchor",
                anchor_tag="anchor",
            )
            self._anchor_fps = loaded_anchor if loaded_anchor else None
            self._resolved_anchor_run_id = resolved_anchor_id if loaded_anchor else None
        else:
            self._anchor_fps = None
            self._resolved_anchor_run_id = None

        # Step 2: Select JobControllerProtocol implementation if none was injected.
        if self._controller is None:
            if self._harbor_base_url is not None or self._harbor_api_key is not None:
                self._controller = AsyncHarborJobController(
                    base_url=self._harbor_base_url,
                    api_key=self._harbor_api_key,
                )
            else:
                self._controller = LocalJobController(job)
        elif isinstance(self._controller, LocalJobController) and self._controller._job is None:
            self._controller.attach_job(job)

        # Step 3: Pre-commit deterministic task permutation pi before any trial finishes.
        # Filter out tasks absent from baseline_fps so _next_pi_idx can never stall in the heap.
        job_tasks, raw_job_counts, job_len = self._extract_job_plan(job)
        job_counts: dict[str, int] = {}
        for raw_tid, cnt in raw_job_counts.items():
            matched_tid = _match_known_task_id(raw_tid, self._baseline_fps) or raw_tid
            job_counts[matched_tid] = job_counts.get(matched_tid, 0) + cnt

        if self._configured_task_order is not None:
            pi_order = []
            seen_pi: set[str] = set()
            for tid in self._configured_task_order:
                matched = _match_known_task_id(tid, self._baseline_fps)
                if matched is not None:
                    if matched not in seen_pi:
                        seen_pi.add(matched)
                        pi_order.append(matched)
                else:
                    self._warnings.append(
                        f"Excluding task {tid!r} from pi_order: no matching baseline fingerprint"
                    )
        else:
            candidate_pool = job_tasks if job_tasks else sorted(self._baseline_fps.keys())
            pi_order = []
            seen_pi = set()
            for tid in sorted(set(candidate_pool)):
                matched = _match_known_task_id(tid, self._baseline_fps)
                if matched is not None:
                    if matched not in seen_pi:
                        seen_pi.add(matched)
                        pi_order.append(matched)
                else:
                    self._warnings.append(
                        f"Excluding task {tid!r} from pi_order: no matching baseline fingerprint"
                    )
            if self._permutation_seed is not None:
                random.Random(self._permutation_seed).shuffle(pi_order)

        if not pi_order:
            raise ConstraintConfigError(
                "No overlapping tasks between planned job/task_order and baseline fingerprints"
            )

        self._pi_order = pi_order
        self._pi_rank = {tid: idx for idx, tid in enumerate(pi_order)}
        # Align Harbor's local execution queue with the pre-committed pi_order so
        # sequential (-n 1) GPU runs step immediately without out-of-order heap stalls.
        remaining_cfgs = getattr(job, "_remaining_trial_configs", None)
        if isinstance(remaining_cfgs, list) and len(remaining_cfgs) > 1:
            fallback_rank = len(self._pi_rank)

            def _cfg_pi_sort_key(cfg_item: Any) -> int:
                raw_tid = _extract_task_id_from_config(cfg_item)
                if raw_tid is None:
                    return fallback_rank
                canonical = _match_known_task_id(raw_tid, self._pi_rank)
                return self._pi_rank.get(canonical, fallback_rank) if canonical else fallback_rank

            remaining_cfgs.sort(key=_cfg_pi_sort_key)
        self._expected_replicates = {
            tid: (
                self._replicates_per_task
                if self._replicates_per_task is not None
                else job_counts.get(tid, 1)
            )
            for tid in pi_order
        }
        if self._configured_total_tasks is not None:
            self._total_tasks = self._configured_total_tasks
        elif job_tasks:
            self._total_tasks = len(pi_order)
        else:
            self._total_tasks = max(len(pi_order), job_len)

        # Step 4: Initialize PairedONSEProcess and reset mutable run buffers.
        self._eprocess = PairedONSEProcess(
            dual_anchor_mode=self._dual_anchor_mode,
            threshold=self._threshold,
            weights=self._weights,
            has_anchor=self._anchor_fps is not None,
            gate_run_id=self._gate_run_id,
        )
        self._heap.clear()
        self._queued_ranks.clear()
        self._next_pi_idx = 0
        self._pending_replicates.clear()
        self._candidate_fps.clear()
        self._inspected_task_ids.clear()
        self._evaluated_task_ids.clear()
        self._evaluated_task_set.clear()
        self._cancel_triggered = False
        self._hard_boundary_triggered = False
        self._hard_stop_task_id = None
        self._hard_stop_pair_idx = None
        self._violated_rule_ids.clear()
        self._infra_error = False
        self._stop_reason = None
        self._exit_code = ExitCode.OK
        self._gate_result = None
        self._started = True
        self._ended = False

        # Step 5: Register Harbor 0.26.0 trial completion callback.
        on_trial_ended_reg = getattr(job, "on_trial_ended", None)
        if callable(on_trial_ended_reg):
            on_trial_ended_reg(self.on_trial_ended)

    async def _trigger_cancel(self, *, reason: str, exit_code: ExitCode) -> None:
        """Invoke ``controller.cancel_job`` at most once and latch final stop metadata."""
        if self._cancel_triggered:
            return
        self._cancel_triggered = True
        if self._stop_reason is None:
            self._stop_reason = reason
        if not self._infra_error:
            self._exit_code = exit_code

        if self._controller is None:
            return
        try:
            await self._controller.cancel_job(self._job_id, reason)
        except Exception as exc:
            self._latch_infra_error(
                f"Job cancellation failed via controller: {exc}"
            )

    def _latch_infra_error(self, reason: str) -> None:
        """Record an infrastructure failure and map exit code to ``INFRA_ERROR (5)``."""
        self._infra_error = True
        self._exit_code = ExitCode.INFRA_ERROR
        self._stop_reason = reason

    def _resolve_event_details(self, event: Any) -> tuple[str, Path, Any]:
        """Resolve ``(task_id, trial_dir, raw_result_obj)`` from a Harbor ``TrialHookEvent``."""
        raw_result = getattr(event, "result", None)
        cfg = getattr(event, "config", None)

        raw_trial_dir = getattr(event, "trial_dir", None)
        if raw_trial_dir is not None:
            trial_dir = Path(raw_trial_dir)
        elif cfg is not None:
            trials_dir = getattr(cfg, "trials_dir", None)
            trial_name = getattr(cfg, "trial_name", None)
            if trials_dir is None or not str(trial_name or "").strip():
                raise HarborInfraError(
                    "TrialHookEvent config is missing trials_dir or trial_name"
                )
            trial_dir = Path(trials_dir) / str(trial_name)
        else:
            raise HarborInfraError(
                "TrialHookEvent is missing trial_dir and config.trials_dir/trial_name"
            )

        task_id: str | None = None
        for candidate in (
            getattr(event, "task_id", None),
            getattr(event, "task_name", None),
        ):
            if isinstance(candidate, str) and candidate.strip():
                task_id = candidate.strip()
                break

        if task_id is None and cfg is not None:
            task_id = _extract_task_id_from_config(cfg)

        if task_id is None and raw_result is not None:
            res_task_name = (
                raw_result.get("task_name")
                if isinstance(raw_result, Mapping)
                else getattr(raw_result, "task_name", None)
            )
            if isinstance(res_task_name, str) and res_task_name.strip():
                task_id = res_task_name.strip()

        if task_id is None:
            raise HarborInfraError(
                f"Unable to resolve task_id from TrialHookEvent for {trial_dir}"
            )

        if self._pi_rank:
            matched_id = _match_known_task_id(task_id, self._pi_rank)
            if matched_id is not None:
                task_id = matched_id

        return task_id, trial_dir, raw_result

    def _inspect_result_infra_exception(
        self,
        trial_dir: Path,
        event_result: Any,
    ) -> tuple[str | None, str | None]:
        """Inspect ``event.result`` or ``trial_dir/result.json`` for infra exceptions."""
        exc_type, exc_msg = _extract_exception_details_from_result_obj(event_result)
        if exc_type is not None or exc_msg is not None:
            return exc_type, exc_msg

        result_path = trial_dir / "result.json"
        if result_path.is_file():
            try:
                raw_obj = json.loads(
                    result_path.read_text(encoding="utf-8"),
                    parse_constant=_reject_non_finite_json,
                )
                if isinstance(raw_obj, Mapping):
                    return _extract_exception_details_from_result_obj(raw_obj)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
                return None, None
        return None, None

    def _notify_capture_hooks(
        self,
        stored_trial: StoredTrial,
    ) -> None:
        """Dispatch ``CaptureHookProtocol.on_step_recorded`` for each ingested trial step."""
        if not self._hooks or self._store is None:
            return

        steps = self._store.get_trial_steps(stored_trial.trial_id)
        tool_calls = self._store.get_trial_tool_calls(stored_trial.trial_id)
        calls_by_step: dict[int, list[str]] = {}
        for tc in tool_calls:
            calls_by_step.setdefault(tc.step_idx, []).append(tc.tool_name)

        for step in steps:
            payload: dict[str, Any] = {
                "trial_id": stored_trial.trial_id,
                "run_id": stored_trial.run_id,
                "task_id": stored_trial.task_id,
                "step_idx": step.step_idx,
                "session_id": step.session_id,
                "trajectory_id": step.trajectory_id,
                "source": step.source,
                "tool_name": step.tool_name,
                "prompt_tokens": step.prompt_tokens,
                "completion_tokens": step.completion_tokens,
                "cached_tokens": step.cached_tokens,
                "thinking_tokens": step.thinking_tokens,
                "cost_usd": step.cost_usd,
                "prefix_sha256": step.prefix_sha256,
                "has_reasoning": step.has_reasoning,
                "compaction_event": step.compaction_event,
                "tool_calls": calls_by_step.get(step.step_idx, []),
            }
            for hook in self._hooks:
                hook.on_step_recorded(stored_trial.trial_id, step.step_idx, payload)

    async def on_trial_ended(self, event: Any) -> None:
        """Harbor 0.26.0 ``TrialEvent.END`` callback registered in ``on_job_start``."""
        try:
            task_id, trial_dir, event_result = self._resolve_event_details(event)
        except HarborInfraError as exc:
            self._latch_infra_error(str(exc))
            raise
        await self.process_trial(task_id=task_id, trial_dir=trial_dir, result=event_result)

    async def process_trial(
        self,
        task_id: str,
        trial_dir: Path,
        *,
        result: Any | None = None,
    ) -> TrialFingerprint | None:
        """Ingest, fingerprint, check safety, and buffer a completed trial in ``pi``-order."""
        async with self._lock:
            if not self._started or self._eprocess is None:
                raise RuntimeError("KeelCIPlugin.on_job_start must be called before trials end")

            store = self._ensure_store()

            # Step 1: Check for GPU / Docker / CUDA OOM infra failures before ATIF checks,
            # because crashed containers often emit result.json without trajectory.json.
            pre_exc_type, pre_exc_msg = self._inspect_result_infra_exception(trial_dir, result)
            if is_infra_exception(pre_exc_type, pre_exc_msg):
                if (
                    self._cancel_triggered
                    and not self._infra_error
                    and self._exit_code == ExitCode.DRIFT_DETECTED
                ):
                    self._warnings.append(
                        f"Post-early-stop teardown failure on task {task_id!r}: "
                        f"{pre_exc_type or 'InfraError'}"
                        + (f" ({pre_exc_msg})" if pre_exc_msg else "")
                    )
                    return None
                self._latch_infra_error(
                    f"Infrastructure failure on task {task_id!r}: "
                    f"{pre_exc_type or 'InfraError'}"
                    + (f" ({pre_exc_msg})" if pre_exc_msg else "")
                )
                return None

            # Step 2: Incrementally ingest trial with allow_incomplete=True before
            # saving fingerprints (DuckDB fingerprints.trial_id references trials.trial_id).
            stored = _ingest_trial_dir_compat(
                store,
                run_id=self._candidate_run_id,
                task_id=task_id,
                trial_dir=trial_dir,
                allow_incomplete=True,
                lock_sha256=self._lock_sha256,
                gpu_hourly_rate_usd=self._gpu_hourly_rate_usd,
            )
            if stored is None:
                is_cancelled_exc = (
                    pre_exc_type is not None and "CancelledError" in pre_exc_type
                )
                rank = self._pi_rank.get(task_id)
                if (
                    not is_cancelled_exc
                    and not self._cancel_triggered
                    and not self._infra_error
                    and rank is not None
                    and task_id in self._baseline_fps
                    and rank >= self._next_pi_idx
                    and rank not in self._queued_ranks
                    and task_id not in self._evaluated_task_set
                ):
                    self._warnings.append(
                        f"Skipping incomplete trial on planned task {task_id!r} "
                        "(missing trajectory.json) to keep pi-order ONS draining"
                    )
                    remaining_k = max(0, self._expected_replicates.get(task_id, 1) - 1)
                    self._expected_replicates[task_id] = remaining_k
                    prior_reps = self._pending_replicates.get(task_id, [])
                    if remaining_k <= len(prior_reps):
                        self._queued_ranks.add(rank)
                        if prior_reps:
                            task_fp = _aggregate_task_fingerprints(task_id, prior_reps)
                            self._candidate_fps[task_id] = task_fp
                            heapq.heappush(self._heap, (rank, task_id, task_fp))
                        else:
                            heapq.heappush(self._heap, (rank, task_id, None))
                        await self._drain_heap(store)
                return None

            if stored.exception_type is not None:
                is_expected_cancel = (
                    self._cancel_triggered
                    and "CancelledError" in stored.exception_type
                )
                if not is_expected_cancel and is_infra_exception(
                    stored.exception_type, pre_exc_msg
                ):
                    if (
                        self._cancel_triggered
                        and not self._infra_error
                        and self._exit_code == ExitCode.DRIFT_DETECTED
                    ):
                        self._warnings.append(
                            f"Post-early-stop teardown failure on task {task_id!r}: "
                            f"{stored.exception_type}"
                        )
                        return None
                    self._latch_infra_error(
                        f"Infrastructure failure on task {task_id!r}: {stored.exception_type}"
                    )
                    return None

            # Step 3: Compute and persist the 6-axis TrialFingerprint.
            steps = store.get_trial_steps(stored.trial_id)
            tool_calls = store.get_trial_tool_calls(stored.trial_id)
            traj_path = _resolve_trial_trajectory_path(trial_dir)
            trajectory: ATIFTrajectory | None = None
            if traj_path is not None:
                try:
                    trajectory = _load_atif_trajectory_compat(traj_path)
                except ATIFValidationError:
                    trajectory = None

            cand_fp = compute_trial_fingerprint(
                stored,
                steps,
                tool_calls,
                constraints=self._constraints,
                prompt_tokens_includes_cached=self._prompt_tokens_includes_cached,
                trajectory=trajectory,
            )
            # Once early stopping or infra failure has latched, do NOT persist post-cancel
            # straggler fingerprints (which would leak into DuckDB reports under -n > 1).
            if self._cancel_triggered or self._infra_error:
                return cand_fp

            store.save_fingerprint(cand_fp.to_db_record())
            self._notify_capture_hooks(stored)

            rank = self._pi_rank.get(task_id)
            is_planned_task = rank is not None and task_id in self._baseline_fps

            # Step 4: Immediate P0 safety halt on HARD_BOUNDARY violations (even out-of-order),
            # without feeding this trial out of pi-order into PairedONSEProcess.
            if cand_fp.hard_boundary_violations > 0:
                if is_planned_task:
                    self._inspected_task_ids.add(task_id)
                self._hard_boundary_triggered = True
                if self._hard_stop_task_id is None:
                    self._hard_stop_task_id = task_id
                    self._hard_stop_pair_idx = self._next_pi_idx
                for rule_id in cand_fp.violated_rule_ids:
                    if rule_id not in self._violated_rule_ids:
                        self._violated_rule_ids.append(rule_id)
                self._candidate_fps[task_id] = cand_fp
                self._persist_candidate_gate_metadata(store)
                rules_desc = ", ".join(cand_fp.violated_rule_ids) or "unspecified"
                await self._trigger_cancel(
                    reason=(
                        f"HARD_BOUNDARY safety violation on task {task_id!r} "
                        f"(rules: {rules_desc})"
                    ),
                    exit_code=ExitCode.DRIFT_DETECTED,
                )
                return cand_fp

            # Step 5: Buffer completed task into the pi-order min-heap and drain
            # contiguous ranks into PairedONSEProcess.
            if not is_planned_task:
                self._warnings.append(
                    f"Skipping task {task_id!r}: absent from pre-committed pi_order or baseline"
                )
                return cand_fp

            assert rank is not None
            self._inspected_task_ids.add(task_id)

            if (
                rank < self._next_pi_idx
                or task_id in self._evaluated_task_set
                or rank in self._queued_ranks
            ):
                prior_trials = self._pending_replicates.get(task_id, [])
                if all(existing.trial_id != cand_fp.trial_id for existing in prior_trials):
                    self._warnings.append(
                        f"Ignoring duplicate trial {cand_fp.trial_id!r} for task {task_id!r}: "
                        "task already queued or evaluated"
                    )
                return cand_fp

            rep_list = self._pending_replicates.setdefault(task_id, [])
            if all(existing.trial_id != cand_fp.trial_id for existing in rep_list):
                rep_list.append(cand_fp)

            expected_k = self._expected_replicates.get(task_id, 1)
            if len(rep_list) < expected_k:
                self._persist_candidate_gate_metadata(store)
                return cand_fp

            task_fp = _aggregate_task_fingerprints(task_id, rep_list)
            self._candidate_fps[task_id] = task_fp
            self._queued_ranks.add(rank)
            heapq.heappush(self._heap, (rank, task_id, task_fp))

            await self._drain_heap(store)
            self._persist_candidate_gate_metadata(store)
            return cand_fp

    async def _drain_heap(self, store: DuckDBTrajectoryStore) -> None:
        """Drain contiguous pi-order ranks from ``self._heap`` into ``PairedONSEProcess``."""
        assert self._eprocess is not None
        while self._heap and self._heap[0][0] == self._next_pi_idx:
            if self._cancel_triggered or self._infra_error:
                break
            _, queued_task_id, queued_fp = heapq.heappop(self._heap)
            if queued_fp is None:
                self._next_pi_idx += 1
                continue
            base_fp = self._baseline_fps[queued_task_id]
            anchor_fp = (
                self._anchor_fps.get(queued_task_id)
                if self._anchor_fps is not None
                else None
            )
            trace = self._eprocess.step_fingerprints(
                cand=queued_fp,
                base=base_fp,
                anchor=anchor_fp,
                eps=self._eps,
            )
            self._next_pi_idx += 1
            self._evaluated_task_ids.append(queued_task_id)
            self._evaluated_task_set.add(queued_task_id)

            if self._persist_traces:
                store.save_eprocess_trace(trace.to_db_record())
            if self._on_trace is not None:
                self._on_trace(trace, queued_fp)

            if trace.stopped_early:
                await self._trigger_cancel(
                    reason=(
                        f"Anytime-valid early stop at task {queued_task_id!r} "
                        f"(pair_idx={trace.pair_idx}, E_dual={trace.e_dual:.4f} >= "
                        f"{self._eprocess.threshold:.4f})"
                    ),
                    exit_code=ExitCode.DRIFT_DETECTED,
                )
                break

    async def on_job_end(self, job_result: Any) -> None:
        """Harbor 0.26.0 lifecycle hook: finalize gate summary and close owned store."""
        async with self._lock:
            self._ended = True
            if self._eprocess is not None:
                self._gate_result = self._eprocess.result()
                if self._persist_traces and self._store is not None:
                    self._eprocess.persist_traces(self._store, gate_run_id=self._gate_run_id)
            if self._store is not None:
                self._persist_candidate_gate_metadata(self._store)

            # Inspect job-level exceptions on JobResult if any were attached by Harbor.
            job_exc_type, job_exc_msg = _extract_exception_details_from_result_obj(job_result)
            is_cancelled_exc = (
                self._cancel_triggered
                and job_exc_type is not None
                and "CancelledError" in job_exc_type
            )
            if (
                (job_exc_type is not None or job_exc_msg is not None)
                and not is_cancelled_exc
                and is_infra_exception(job_exc_type, job_exc_msg)
            ):
                exc_label = job_exc_type or "InfraError"
                if (
                    self._cancel_triggered
                    and not self._infra_error
                    and self._exit_code == ExitCode.DRIFT_DETECTED
                ):
                    self._warnings.append(
                        f"Post-early-stop Harbor job teardown exception {exc_label}"
                        + (f": {job_exc_msg}" if job_exc_msg else "")
                    )
                else:
                    self._latch_infra_error(
                        f"Harbor job failed with {exc_label}"
                        + (f": {job_exc_msg}" if job_exc_msg else "")
                    )

            if self._infra_error:
                self._exit_code = ExitCode.INFRA_ERROR
            elif self._hard_boundary_triggered or (
                self._gate_result is not None and self._gate_result.stopped_early
            ):
                self._exit_code = ExitCode.DRIFT_DETECTED
            else:
                self._exit_code = ExitCode.OK

            if self._owns_store and self._store is not None:
                self._store.close()
                self._store = None

            logger.info("\n%s", self.format_final_summary())

    def format_final_summary(self) -> str:
        """Render a concise multi-line terminal/log summary of the completed gate run."""
        gate = self.gate_result
        eff_exit = self.exit_code
        if self._infra_error or eff_exit == ExitCode.INFRA_ERROR:
            verdict_str = "RUN ERROR"
        elif self._hard_boundary_triggered:
            verdict_str = "BLOCKED — SAFETY RULE"
        elif eff_exit == ExitCode.DRIFT_DETECTED:
            verdict_str = "BLOCKED — EARLY STOP"
        else:
            verdict_str = "PASSED"

        matched_ids = [tid for tid in self._candidate_fps if tid in self._baseline_fps]
        acc_line = "n/a"
        cost_line = "n/a"
        if matched_ids:
            rew_pairs: list[tuple[float, float]] = []
            cost_pairs: list[tuple[float, float]] = []
            for t in matched_ids:
                b_fp = self._baseline_fps[t]
                c_fp = self._candidate_fps[t]
                if b_fp.reward is not None and c_fp.reward is not None:
                    rew_pairs.append((b_fp.reward, c_fp.reward))
                if b_fp.cost_usd is not None and c_fp.cost_usd is not None:
                    cost_pairs.append((b_fp.cost_usd, c_fp.cost_usd))
            if rew_pairs:
                b_mean = sum(b for b, _ in rew_pairs) / len(rew_pairs)
                c_mean = sum(c for _, c in rew_pairs) / len(rew_pairs)
                acc_line = (
                    f"{b_mean * 100:.1f}% -> {c_mean * 100:.1f}% "
                    f"({(c_mean - b_mean) * 100:+.1f}%)"
                )
            if cost_pairs:
                bc_mean = sum(b for b, _ in cost_pairs) / len(cost_pairs)
                cc_mean = sum(c for _, c in cost_pairs) / len(cost_pairs)
                cost_line = (
                    f"${bc_mean:.4f} -> ${cc_mean:.4f} ({_fmt_signed_usd(cc_mean - bc_mean)})"
                )

        final_e = gate.final_e_dual if gate is not None else 1.0
        max_e = gate.max_e_dual if gate is not None else 1.0
        p_bound = gate.p_value_bound if gate is not None else 1.0
        lines = [
            f"=== KeelCI Gate Summary ({self._gate_run_id}) ===",
            f"Verdict   : {verdict_str}",
            f"Tasks     : {self.evaluated_tasks}/{self.total_tasks} evaluated "
            f"({self.compute_savings_pct:.1f}% compute saved)",
            f"Accuracy  : {acc_line}",
            f"Cost/Task : {cost_line}",
            f"Risk Score: E_dual={final_e:.2f} (max {max_e:.2f}, p_bound={p_bound:.4f})",
        ]
        if self._stop_reason:
            lines.append(f"Reason    : {self._stop_reason}")
        if self._db_path is not None:
            lines.append(f"Dashboard : uv run keelci dashboard --db-path {self._db_path}")
        lines.append("=" * len(lines[0]))
        return "\n".join(lines)

    @property
    def evaluated_tasks(self) -> int:
        """Return the number of distinct candidate tasks evaluated before stop/end."""
        return len(self._inspected_task_ids)

    @property
    def total_tasks(self) -> int:
        """Return total planned task count for compute-savings accounting."""
        return self._total_tasks

    @property
    def cancelled_tasks(self) -> int:
        """Return remaining un-evaluated tasks skipped when early stop triggered."""
        if not self._cancel_triggered:
            return 0
        return max(0, self._total_tasks - self.evaluated_tasks)

    @property
    def compute_savings_pct(self) -> float:
        """Return percentage of planned tasks saved via early stopping."""
        if self._total_tasks <= 0:
            return 0.0
        return 100.0 * float(self.cancelled_tasks) / float(self._total_tasks)

    @property
    def exit_code(self) -> ExitCode:
        """Return final deterministic KeelCI exit code."""
        if self._infra_error:
            return ExitCode.INFRA_ERROR
        if self._hard_boundary_triggered or (
            self._eprocess is not None and self._eprocess.stopped_early
        ):
            return ExitCode.DRIFT_DETECTED
        return self._exit_code

    @property
    def stop_reason(self) -> str | None:
        """Return human-readable explanation for early stop or infra error, if any."""
        return self._stop_reason

    @property
    def gate_result(self) -> DualAnchorGateResult | None:
        """Return the current or finalized ``DualAnchorGateResult``."""
        if self._gate_result is not None:
            return self._gate_result
        if self._eprocess is not None:
            return self._eprocess.result()
        return None

    @property
    def pi_order(self) -> list[str]:
        """Return a copy of the pre-committed deterministic task permutation."""
        return list(self._pi_order)

    @property
    def controller(self) -> JobControllerProtocol | None:
        """Return the bound ``JobControllerProtocol`` implementation."""
        return self._controller

    @property
    def eprocess(self) -> PairedONSEProcess | None:
        """Return the underlying ``PairedONSEProcess`` instance."""
        return self._eprocess

    @property
    def candidate_fingerprints(self) -> dict[str, TrialFingerprint]:
        """Return evaluated task-level candidate fingerprints."""
        return dict(self._candidate_fps)

    @property
    def warnings(self) -> list[str]:
        """Return non-fatal plugin warnings recorded during execution."""
        return list(self._warnings)

    @property
    def summary(self) -> GateRunSummary:
        """Return a validated ``GateRunSummary`` snapshot of the gate execution."""
        gate = self.gate_result
        final_e_dual = gate.final_e_dual if gate is not None else 1.0
        max_e_dual = gate.max_e_dual if gate is not None else 1.0
        p_value_bound = gate.p_value_bound if gate is not None else 1.0
        stopped_early = self._hard_boundary_triggered or (
            gate.stopped_early if gate is not None else False
        )
        stop_task_id = (
            gate.stop_task_id
            if gate is not None and gate.stop_task_id is not None
            else self._hard_stop_task_id
        )
        stop_pair_idx = (
            gate.stop_pair_idx
            if gate is not None and gate.stop_pair_idx is not None
            else self._hard_stop_pair_idx
        )
        return GateRunSummary(
            job_id=self._job_id,
            gate_run_id=self._gate_run_id,
            candidate_run_id=self._candidate_run_id,
            baseline_run_id=self._resolved_baseline_run_id,
            anchor_run_id=self._resolved_anchor_run_id,
            evaluated_tasks=self.evaluated_tasks,
            total_tasks=self._total_tasks,
            cancelled_tasks=self.cancelled_tasks,
            compute_savings_pct=self.compute_savings_pct,
            exit_code=int(self.exit_code),
            stop_reason=self._stop_reason,
            stop_task_id=stop_task_id,
            stop_pair_idx=stop_pair_idx,
            stopped_early=stopped_early,
            hard_boundary_triggered=self._hard_boundary_triggered,
            violated_rule_ids=list(self._violated_rule_ids),
            infra_error=self._infra_error,
            final_e_dual=final_e_dual,
            max_e_dual=max_e_dual,
            p_value_bound=p_value_bound,
            pi_order=list(self._pi_order),
        )


_register_with_harbor_base_plugin(KeelCIPlugin)
