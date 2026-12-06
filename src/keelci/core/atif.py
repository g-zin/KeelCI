"""Strict ATIF-v1.8 & TrialResult models and 6-table DuckDB flight data store."""

from __future__ import annotations

import ast
import json
import math
import re
import shlex
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import duckdb
from pydantic import (
    AliasChoices,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from keelci.manifest.canonical import sha256_canonical
from keelci.manifest.schema import StrictModel
from keelci.manifest.tool_contract import infer_return_shape_ast
from keelci.protocols import KeelCIError

DEFAULT_DB_PATH = Path(".keelci") / "keelci.duckdb"

_SCHEMA_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id        TEXT PRIMARY KEY,
        lock_sha256   TEXT NOT NULL,
        anchor_tag    TEXT,
        job_dir       TEXT NOT NULL,
        created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        metadata_json JSON
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS trials (
        trial_id        TEXT PRIMARY KEY,
        run_id          TEXT NOT NULL REFERENCES runs(run_id),
        task_id         TEXT NOT NULL,
        replicate_idx   INTEGER NOT NULL DEFAULT 0,
        session_id      TEXT NOT NULL,
        trajectory_id   TEXT NOT NULL,
        passed          BOOLEAN,
        reward          DOUBLE,
        cost_usd        DOUBLE,
        total_tokens    BIGINT,
        status          TEXT NOT NULL,
        exception_type  TEXT,
        raw_result_json JSON
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS steps (
        trial_id          TEXT NOT NULL REFERENCES trials(trial_id),
        step_idx          INTEGER NOT NULL,
        session_id        TEXT NOT NULL,
        trajectory_id     TEXT NOT NULL,
        source            TEXT NOT NULL,
        tool_name         TEXT,
        prompt_tokens     INTEGER,
        completion_tokens INTEGER,
        cached_tokens     INTEGER,
        thinking_tokens   INTEGER,
        cost_usd          DOUBLE,
        prefix_sha256     TEXT,
        has_reasoning     BOOLEAN,
        compaction_event  BOOLEAN DEFAULT FALSE,
        PRIMARY KEY (trial_id, step_idx)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS tool_calls (
        call_id          TEXT PRIMARY KEY,
        trial_id         TEXT NOT NULL REFERENCES trials(trial_id),
        step_idx         INTEGER NOT NULL,
        trajectory_id    TEXT NOT NULL,
        tool_name        TEXT NOT NULL,
        args_sha256      TEXT,
        schema_valid     BOOLEAN NOT NULL DEFAULT TRUE,
        probe_drift      BOOLEAN NOT NULL DEFAULT FALSE,
        error_recovered  BOOLEAN NOT NULL DEFAULT TRUE,
        is_mutating_edit BOOLEAN NOT NULL DEFAULT FALSE,
        edited_file_path TEXT,
        is_verify_step   BOOLEAN NOT NULL DEFAULT FALSE,
        error_kind       TEXT NOT NULL DEFAULT 'none',
        response_ast_sha TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS fingerprints (
        trial_id                       TEXT PRIMARY KEY REFERENCES trials(trial_id),
        run_id                         TEXT NOT NULL REFERENCES runs(run_id),
        task_id                        TEXT NOT NULL,
        reward                         DOUBLE,
        semaplc_unverified_exit        BOOLEAN NOT NULL,
        blind_retry_count              INTEGER NOT NULL,
        file_thrash_entropy            DOUBLE NOT NULL,
        unverified_edit_ratio          DOUBLE NOT NULL,
        schema_violation_rate          DOUBLE NOT NULL,
        silent_tool_response_drift     DOUBLE NOT NULL,
        tool_error_recovery_rate       DOUBLE NOT NULL,
        prompt_cache_hit_ratio         DOUBLE NOT NULL,
        thinking_token_retention_slope DOUBLE NOT NULL,
        context_growth_rate            DOUBLE NOT NULL,
        tokens_per_verified_step       DOUBLE NOT NULL,
        redundant_read_ratio           DOUBLE NOT NULL,
        compaction_cliff_count         INTEGER NOT NULL,
        hard_boundary_violations       INTEGER NOT NULL,
        crr                            DOUBLE NOT NULL,
        fingerprint_json               JSON NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS eprocess_traces (
        gate_run_id   TEXT NOT NULL,
        pair_idx      INTEGER NOT NULL,
        task_id       TEXT NOT NULL,
        e_pass_main   DOUBLE NOT NULL,
        e_cost_main   DOUBLE NOT NULL,
        e_crr_main    DOUBLE NOT NULL,
        e_comp_main   DOUBLE NOT NULL,
        e_pass_anchor DOUBLE NOT NULL,
        e_cost_anchor DOUBLE NOT NULL,
        e_crr_anchor  DOUBLE NOT NULL,
        e_comp_anchor DOUBLE NOT NULL,
        e_dual        DOUBLE NOT NULL,
        stopped_early BOOLEAN DEFAULT FALSE,
        PRIMARY KEY (gate_run_id, pair_idx)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_trials_run_task ON trials(run_id, task_id, replicate_idx)",
    "CREATE INDEX IF NOT EXISTS idx_calls_trial_step ON tool_calls(trial_id, step_idx)",
    "CREATE INDEX IF NOT EXISTS idx_fp_run_task ON fingerprints(run_id, task_id)",
)


class ATIFValidationError(KeelCIError, ValueError):
    """Raised when ATIF-v1.8, TrialResult, reward.json, or job directory artifacts are invalid."""


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is forbidden: {token!r}")


def _parse_strict_json_text(text: str, *, source: Path | str) -> Any:
    try:
        return json.loads(text, parse_constant=_reject_non_finite_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ATIFValidationError(f"Invalid JSON in {source}: {exc}") from exc


def _read_strict_json_file(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ATIFValidationError(f"Invalid UTF-8 in {path}: {exc}") from exc
    return _parse_strict_json_text(text, source=path)


def _reject_bool_before(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("Boolean value is not allowed for numeric field")
    return value


def _validate_optional_finite_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Boolean value is not allowed for float field")
    if not isinstance(value, (int, float)):
        raise ValueError(f"Expected numeric value, got {type(value).__name__}")
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(f"Float value overflows IEEE-754 range: {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"Float value must be finite, got {value!r}")
    return num


def _validate_non_empty_str(value: str, *, field_name: str) -> str:
    if not value.strip():
        raise ValueError(f"Field '{field_name}' must be a non-empty string")
    return value


def _validate_json_value_finite(value: Any, *, path: str = "$") -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            _validate_json_value_finite(v, path=f"{path}.{k}")
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for idx, item in enumerate(value):
            _validate_json_value_finite(item, path=f"{path}[{idx}]")


class ATIFContentPart(StrictModel):
    """Multimodal ATIF-v1.8 content part (`text`, `image`, or `audio`)."""

    type: Literal["text", "image", "audio"]
    text: str | None = None
    source: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_part_fields(self) -> ATIFContentPart:
        if self.type == "text" and self.text is None:
            raise ValueError("ATIFContentPart with type='text' requires 'text'")
        if self.type in ("image", "audio") and self.source is None:
            raise ValueError(f"ATIFContentPart with type={self.type!r} requires 'source'")
        if self.source is not None:
            _validate_json_value_finite(self.source, path="$.source")
        return self


class ATIFAgentInfo(StrictModel):
    """Agent identity metadata recorded on an ATIF trajectory."""

    name: str
    version: str | None = None
    model_name: str | None = None
    extra: dict[str, Any] | None = None

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return _validate_non_empty_str(value, field_name="agent.name")


class ATIFToolCall(StrictModel):
    """Single tool invocation emitted within an ATIF step."""

    model_config = ConfigDict(extra="forbid", frozen=False, populate_by_name=True)

    tool_call_id: str = Field(validation_alias=AliasChoices("tool_call_id", "id"))
    function_name: str = Field(validation_alias=AliasChoices("function_name", "name"))
    arguments: dict[str, Any] | str = Field(
        default_factory=dict,
        validation_alias=AliasChoices("arguments", "args"),
    )
    extra: dict[str, Any] | None = None

    @field_validator("tool_call_id")
    @classmethod
    def _validate_call_id(cls, value: str) -> str:
        return _validate_non_empty_str(value, field_name="tool_call_id")

    @field_validator("function_name")
    @classmethod
    def _validate_function_name(cls, value: str) -> str:
        return _validate_non_empty_str(value, field_name="function_name")

    @model_validator(mode="after")
    def _validate_arguments(self) -> ATIFToolCall:
        _validate_json_value_finite(self.arguments, path="$.arguments")
        if self.extra is not None:
            _validate_json_value_finite(self.extra, path="$.extra")
        return self


class ATIFSubagentTrajectoryRef(StrictModel):
    """Reference from a step observation to an external or embedded subagent trajectory."""

    session_id: str | None = None
    trajectory_id: str | None = None
    trajectory_path: str | None = None
    extra: dict[str, Any] | None = None


class ATIFObservationResult(StrictModel):
    """Individual tool/environment observation result linked by ``source_call_id``."""

    source_call_id: str | None = None
    content: str | list[ATIFContentPart] | dict[str, Any] | None = None
    subagent_trajectory_ref: list[ATIFSubagentTrajectoryRef] | None = None
    extra: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_content_finite(self) -> ATIFObservationResult:
        if self.content is not None:
            _validate_json_value_finite(self.content, path="$.content")
        if self.extra is not None:
            _validate_json_value_finite(self.extra, path="$.extra")
        return self


class ATIFObservation(StrictModel):
    """Observation block attached to an ATIF step."""

    results: list[ATIFObservationResult] = Field(default_factory=list)
    extra: dict[str, Any] | None = None


class ATIFStepMetrics(StrictModel):
    """Token, cache, thinking, and cost metrics for a single ATIF step."""

    model_config = ConfigDict(extra="forbid", frozen=False, populate_by_name=True)

    prompt_tokens: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices("prompt_tokens", "n_input_tokens"),
    )
    completion_tokens: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices("completion_tokens", "n_output_tokens"),
    )
    cached_tokens: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices("cached_tokens", "n_cache_tokens"),
    )
    thinking_tokens: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices(
            "thinking_tokens", "reasoning_tokens", "n_thinking_tokens"
        ),
    )
    cost_usd: float | None = Field(default=None, ge=0.0)
    prompt_token_ids: list[int] | None = None
    completion_token_ids: list[int] | None = None
    logprobs: list[Any] | None = None
    extra: dict[str, Any] | None = None

    @field_validator(
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "thinking_tokens",
        mode="before",
    )
    @classmethod
    def _check_int_not_bool(cls, value: Any) -> Any:
        return _reject_bool_before(value)

    @field_validator("cost_usd", mode="before")
    @classmethod
    def _check_cost_finite(cls, value: Any) -> float | None:
        return _validate_optional_finite_float(value)


class ATIFFinalMetrics(StrictModel):
    """Aggregate token and cost metrics recorded at the root of an ATIF trajectory."""

    model_config = ConfigDict(extra="forbid", frozen=False, populate_by_name=True)

    total_prompt_tokens: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices(
            "total_prompt_tokens", "prompt_tokens", "n_input_tokens"
        ),
    )
    total_completion_tokens: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices(
            "total_completion_tokens", "completion_tokens", "n_output_tokens"
        ),
    )
    total_cached_tokens: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices(
            "total_cached_tokens", "cached_tokens", "n_cache_tokens"
        ),
    )
    total_thinking_tokens: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices(
            "total_thinking_tokens",
            "thinking_tokens",
            "reasoning_tokens",
            "n_thinking_tokens",
        ),
    )
    total_cost_usd: float | None = Field(
        default=None,
        ge=0.0,
        validation_alias=AliasChoices("total_cost_usd", "cost_usd"),
    )
    total_steps: int | None = Field(default=None, ge=0)
    extra: dict[str, Any] | None = None

    @field_validator(
        "total_prompt_tokens",
        "total_completion_tokens",
        "total_cached_tokens",
        "total_thinking_tokens",
        "total_steps",
        mode="before",
    )
    @classmethod
    def _check_int_not_bool(cls, value: Any) -> Any:
        return _reject_bool_before(value)

    @field_validator("total_cost_usd", mode="before")
    @classmethod
    def _check_total_cost_finite(cls, value: Any) -> float | None:
        return _validate_optional_finite_float(value)


class ATIFStep(StrictModel):
    """Single step within an ATIF-v1.8 trajectory."""

    step_id: int = Field(ge=0)
    timestamp: str | None = None
    source: Literal["system", "user", "agent"]
    message: str | list[ATIFContentPart] = ""
    model_name: str | None = None
    reasoning_effort: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[ATIFToolCall] | None = None
    observation: ATIFObservation | None = None
    metrics: ATIFStepMetrics | None = None
    llm_call_count: int | None = Field(default=None, ge=0)
    is_copied_context: bool | None = None
    extra: dict[str, Any] | None = None

    @field_validator("step_id", "llm_call_count", mode="before")
    @classmethod
    def _check_int_not_bool(cls, value: Any) -> Any:
        return _reject_bool_before(value)


def _propagate_subagent_defaults(raw: Any, *, parent_session_id: str | None) -> Any:
    """Allow embedded subagents to inherit parent ``session_id`` when omitted."""
    if not isinstance(raw, Mapping):
        return raw
    copied = dict(raw)
    if copied.get("session_id") is None and parent_session_id is not None:
        copied["session_id"] = parent_session_id
    eff_session = copied.get("session_id")
    effective_session_str = eff_session if isinstance(eff_session, str) else parent_session_id
    subagents = copied.get("subagent_trajectories")
    if isinstance(subagents, list):
        copied["subagent_trajectories"] = [
            _propagate_subagent_defaults(sub, parent_session_id=effective_session_str)
            for sub in subagents
        ]
    return copied


class ATIFTrajectory(StrictModel):
    """Strict ATIF-v1.8 root or recursive subagent trajectory document."""

    schema_version: Literal["ATIF-v1.8"]
    session_id: str
    trajectory_id: str | None = None
    agent: ATIFAgentInfo
    steps: list[ATIFStep]
    notes: str | None = None
    final_metrics: ATIFFinalMetrics | None = None
    subagent_trajectories: list[ATIFTrajectory] | None = None
    extra: dict[str, Any] | None = None

    @model_validator(mode="before")
    @classmethod
    def _inherit_subagent_session_id(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        copied = dict(data)
        root_session = copied.get("session_id")
        root_session_str = root_session if isinstance(root_session, str) else None
        subagents = copied.get("subagent_trajectories")
        if isinstance(subagents, list):
            copied["subagent_trajectories"] = [
                _propagate_subagent_defaults(sub, parent_session_id=root_session_str)
                for sub in subagents
            ]
        return copied

    @field_validator("session_id")
    @classmethod
    def _validate_session_id(cls, value: str) -> str:
        return _validate_non_empty_str(value, field_name="session_id")

    @field_validator("trajectory_id")
    @classmethod
    def _validate_trajectory_id(cls, value: str | None) -> str | None:
        if value is not None:
            return _validate_non_empty_str(value, field_name="trajectory_id")
        return None


ATIFTrajectory.model_rebuild()


class ExceptionInfo(StrictModel):
    """Harbor trial exception details recorded in ``result.json``."""

    exception_type: str
    exception_message: str = ""
    exception_traceback: str | None = None
    occurred_at: str | None = None

    @field_validator("exception_type")
    @classmethod
    def _validate_exception_type(cls, value: str) -> str:
        return _validate_non_empty_str(value, field_name="exception_type")


class VerifierResult(StrictModel):
    """Verifier reward map recorded in ``result.json``."""

    rewards: dict[str, float | int | bool] | None = None

    @field_validator("rewards", mode="before")
    @classmethod
    def _validate_rewards(cls, value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, Mapping):
            return value
        for key, reward_val in value.items():
            if isinstance(reward_val, bool):
                continue
            if not isinstance(reward_val, (int, float)):
                raise ValueError(
                    f"Reward value for key {key!r} must be numeric or bool, "
                    f"got {type(reward_val).__name__}"
                )
            try:
                num = float(reward_val)
            except OverflowError as exc:
                raise ValueError(
                    f"Reward for key {key!r} overflows IEEE-754 range: {reward_val!r}"
                ) from exc
            if not math.isfinite(num):
                raise ValueError(f"Non-finite reward for key {key!r}: {reward_val!r}")
            if not (0.0 <= num <= 1.0):
                raise ValueError(
                    f"Reward for key {key!r} must be in [0.0, 1.0], got {reward_val!r}"
                )
        return value


class TrialAgentResult(StrictModel):
    """Token and cost summary from Harbor's ``TrialResult.agent_result``."""

    model_config = ConfigDict(extra="forbid", frozen=False, populate_by_name=True)

    n_input_tokens: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices("n_input_tokens", "prompt_tokens"),
    )
    n_cache_tokens: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices("n_cache_tokens", "cached_tokens"),
    )
    n_output_tokens: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices("n_output_tokens", "completion_tokens"),
    )
    n_thinking_tokens: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices(
            "n_thinking_tokens", "thinking_tokens", "reasoning_tokens"
        ),
    )
    cost_usd: float | None = Field(default=None, ge=0.0)
    rollout_details: list[dict[str, Any]] | None = None
    metadata: dict[str, Any] | None = None

    @field_validator(
        "n_input_tokens",
        "n_cache_tokens",
        "n_output_tokens",
        "n_thinking_tokens",
        mode="before",
    )
    @classmethod
    def _check_int_not_bool(cls, value: Any) -> Any:
        return _reject_bool_before(value)

    @field_validator("cost_usd", mode="before")
    @classmethod
    def _check_cost_finite(cls, value: Any) -> float | None:
        return _validate_optional_finite_float(value)


def _extract_task_id_string(
    task_id: str | dict[str, Any] | None,
    task_name: str | None,
) -> str | None:
    if isinstance(task_name, str) and task_name.strip():
        return task_name.strip()
    if isinstance(task_id, str) and task_id.strip():
        return task_id.strip()
    if isinstance(task_id, Mapping):
        for key in ("name", "task_name", "id", "path"):
            candidate = task_id.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
    return None


class TrialResult(StrictModel):
    """Strict model for Harbor's per-trial ``result.json`` artifact."""

    id: str | None = None
    task_name: str | None = None
    trial_name: str | None = None
    trial_uri: str | None = None
    task_id: str | dict[str, Any] | None = None
    replicate_idx: int = Field(default=0, ge=0)
    status: str | None = None
    passed: bool | None = None
    started_at: str | None = None
    finished_at: str | None = None
    config: dict[str, Any] | None = None
    agent_info: dict[str, Any] | None = None
    agent_result: TrialAgentResult | None = None
    verifier_result: VerifierResult | None = None
    exception_info: ExceptionInfo | None = None
    environment_setup: dict[str, Any] | None = None
    agent_setup: dict[str, Any] | None = None
    agent_execution: dict[str, Any] | None = None
    verifier: dict[str, Any] | None = None
    source: str | None = None
    parent_trial_id: str | None = None
    trial_metadata: dict[str, Any] | None = None
    extra: dict[str, Any] | None = None

    @field_validator("replicate_idx", mode="before")
    @classmethod
    def _check_rep_not_bool(cls, value: Any) -> Any:
        return _reject_bool_before(value)

    @model_validator(mode="after")
    def _validate_task_identity(self) -> TrialResult:
        if _extract_task_id_string(self.task_id, self.task_name) is None:
            raise ValueError("TrialResult requires a non-empty 'task_name' or 'task_id'")
        return self

    def resolved_task_id(self) -> str:
        """Return the canonical string task identifier for this trial."""
        resolved = _extract_task_id_string(self.task_id, self.task_name)
        if resolved is None:
            raise ATIFValidationError("TrialResult is missing a non-empty task identifier")
        return resolved

    def resolved_replicate_idx(self) -> int:
        """Return the replicate index from ``replicate_idx`` or nested config/metadata."""
        if self.replicate_idx != 0:
            return self.replicate_idx
        for container in (self.config, self.trial_metadata, self.extra):
            if isinstance(container, Mapping) and "replicate_idx" in container:
                raw_rep = container["replicate_idx"]
                if isinstance(raw_rep, bool) or not isinstance(raw_rep, int) or raw_rep < 0:
                    raise ATIFValidationError(
                        f"Invalid replicate_idx in TrialResult metadata: {raw_rep!r}"
                    )
                return raw_rep
        return 0


class RewardPayload(StrictModel):
    """Normalized verifier reward payload parsed from ``verifier/reward.json``."""

    reward: float = Field(ge=0.0, le=1.0)
    passed: bool | None = None
    metrics: dict[str, float] = Field(default_factory=dict)

    @field_validator("reward", mode="before")
    @classmethod
    def _check_reward_finite(cls, value: Any) -> float:
        parsed = _validate_optional_finite_float(value)
        if parsed is None:
            raise ValueError("RewardPayload 'reward' cannot be None")
        if not (0.0 <= parsed <= 1.0):
            raise ValueError(f"RewardPayload 'reward' must be in [0.0, 1.0], got {parsed!r}")
        return parsed

    @field_validator("metrics")
    @classmethod
    def _check_metrics_finite(cls, value: dict[str, float]) -> dict[str, float]:
        for key, metric_val in value.items():
            if not math.isfinite(metric_val):
                raise ValueError(f"Non-finite reward metric for {key!r}: {metric_val!r}")
        return value


class StoredRun(StrictModel):
    """Database record representation for a row in ``runs``."""

    run_id: str
    lock_sha256: str
    anchor_tag: str | None = None
    job_dir: str
    created_at: datetime
    metadata_json: dict[str, Any] | None = None


class StoredTrial(StrictModel):
    """Database record representation for a row in ``trials``."""

    trial_id: str
    run_id: str
    task_id: str
    replicate_idx: int
    session_id: str
    trajectory_id: str
    passed: bool | None = None
    reward: float | None = None
    cost_usd: float | None = None
    total_tokens: int | None = None
    status: str
    exception_type: str | None = None
    raw_result_json: dict[str, Any] | None = None


class StoredStep(StrictModel):
    """Database record representation for a row in ``steps``."""

    trial_id: str
    step_idx: int
    session_id: str
    trajectory_id: str
    source: str
    tool_name: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    thinking_tokens: int | None = None
    cost_usd: float | None = None
    prefix_sha256: str | None = None
    has_reasoning: bool | None = None
    compaction_event: bool = False


class StoredToolCall(StrictModel):
    """Database record representation for a row in ``tool_calls``."""

    call_id: str
    trial_id: str
    step_idx: int
    trajectory_id: str
    tool_name: str
    args_sha256: str | None = None
    schema_valid: bool = True
    probe_drift: bool = False
    error_recovered: bool = True
    is_mutating_edit: bool = False
    edited_file_path: str | None = None
    is_verify_step: bool = False
    error_kind: str = "none"
    response_ast_sha: str | None = None


def _coerce_reward_scalar(raw_val: Any, *, key: str) -> float:
    if isinstance(raw_val, bool):
        return 1.0 if raw_val else 0.0
    if isinstance(raw_val, (int, float)):
        try:
            num = float(raw_val)
        except OverflowError as exc:
            raise ATIFValidationError(
                f"Reward value for {key!r} overflows IEEE-754 range: {raw_val!r}"
            ) from exc
        if not math.isfinite(num):
            raise ATIFValidationError(f"Non-finite reward value for {key!r}: {raw_val!r}")
        return num
    raise ATIFValidationError(
        f"Reward value for {key!r} must be numeric or bool, got {type(raw_val).__name__}"
    )


def _resolve_reward_from_mapping(mapping: Mapping[str, Any]) -> tuple[float, dict[str, float]]:
    if not mapping:
        raise ATIFValidationError("Reward mapping cannot be empty")
    metrics: dict[str, float] = {}
    for key, val in mapping.items():
        if key == "passed":
            continue
        metrics[str(key)] = _coerce_reward_scalar(val, key=str(key))
    if not metrics:
        raise ATIFValidationError("Reward mapping must contain at least one scalar metric")
    if "reward" in metrics:
        scalar = metrics["reward"]
    elif "score" in metrics:
        scalar = metrics["score"]
    elif len(metrics) == 1:
        scalar = next(iter(metrics.values()))
    else:
        raise ATIFValidationError(
            "Ambiguous multi-key reward mapping without 'reward' or 'score' key"
        )
    if not (0.0 <= scalar <= 1.0):
        raise ATIFValidationError(
            f"Resolved reward scalar must be in [0.0, 1.0], got {scalar!r}"
        )
    return scalar, metrics


def load_atif_trajectory(path: Path) -> ATIFTrajectory:
    """Load and strictly validate an ``ATIF-v1.8`` trajectory JSON file."""
    raw = _read_strict_json_file(path)
    if not isinstance(raw, dict):
        raise ATIFValidationError(
            f"ATIF trajectory {path} must be a JSON object, got {type(raw).__name__}"
        )
    try:
        return ATIFTrajectory.model_validate(raw)
    except ValidationError as exc:
        raise ATIFValidationError(f"Invalid ATIF-v1.8 trajectory in {path}: {exc}") from exc


def load_trial_result(path: Path) -> tuple[TrialResult, str]:
    """Load and strictly validate a Harbor ``result.json`` file, returning ``(model, raw_json)``."""
    raw = _read_strict_json_file(path)
    if not isinstance(raw, dict):
        raise ATIFValidationError(
            f"Trial result {path} must be a JSON object, got {type(raw).__name__}"
        )
    try:
        model = TrialResult.model_validate(raw)
    except ValidationError as exc:
        raise ATIFValidationError(f"Invalid TrialResult in {path}: {exc}") from exc
    raw_json = json.dumps(raw, ensure_ascii=False, allow_nan=False)
    return model, raw_json


def load_reward_file(path: Path) -> RewardPayload:
    """Load and strictly validate a ``verifier/reward.json`` artifact."""
    raw = _read_strict_json_file(path)
    if isinstance(raw, bool) or not isinstance(raw, (int, float, dict)):
        raise ATIFValidationError(
            f"Reward file {path} must contain a finite number or JSON object, "
            f"got {type(raw).__name__}"
        )
    if isinstance(raw, (int, float)):
        scalar = _coerce_reward_scalar(raw, key="$")
        try:
            return RewardPayload(
                reward=scalar, passed=scalar >= 1.0, metrics={"reward": scalar}
            )
        except ValidationError as exc:
            raise ATIFValidationError(f"Invalid reward payload in {path}: {exc}") from exc

    passed_override: bool | None = None
    if "passed" in raw:
        raw_passed = raw["passed"]
        if not isinstance(raw_passed, bool):
            raise ATIFValidationError(
                f"Reward file {path} field 'passed' must be bool, got {type(raw_passed).__name__}"
            )
        passed_override = raw_passed
    scalar, metrics = _resolve_reward_from_mapping(raw)
    try:
        return RewardPayload(
            reward=scalar,
            passed=passed_override if passed_override is not None else (scalar >= 1.0),
            metrics=metrics,
        )
    except ValidationError as exc:
        raise ATIFValidationError(f"Invalid reward payload in {path}: {exc}") from exc


class _PreparedStep:
    __slots__ = (
        "cached_tokens",
        "compaction_event",
        "completion_tokens",
        "cost_usd",
        "has_reasoning",
        "prefix_sha256",
        "prompt_tokens",
        "session_id",
        "source",
        "step_idx",
        "thinking_tokens",
        "tool_name",
        "trajectory_id",
        "trial_id",
    )

    def __init__(
        self,
        *,
        trial_id: str,
        step_idx: int,
        session_id: str,
        trajectory_id: str,
        source: str,
        tool_name: str | None,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        cached_tokens: int | None,
        thinking_tokens: int | None,
        cost_usd: float | None,
        prefix_sha256: str | None,
        has_reasoning: bool,
        compaction_event: bool,
    ) -> None:
        self.trial_id = trial_id
        self.step_idx = step_idx
        self.session_id = session_id
        self.trajectory_id = trajectory_id
        self.source = source
        self.tool_name = tool_name
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.cached_tokens = cached_tokens
        self.thinking_tokens = thinking_tokens
        self.cost_usd = cost_usd
        self.prefix_sha256 = prefix_sha256
        self.has_reasoning = has_reasoning
        self.compaction_event = compaction_event

    def as_row(self) -> tuple[Any, ...]:
        return (
            self.trial_id,
            self.step_idx,
            self.session_id,
            self.trajectory_id,
            self.source,
            self.tool_name,
            self.prompt_tokens,
            self.completion_tokens,
            self.cached_tokens,
            self.thinking_tokens,
            self.cost_usd,
            self.prefix_sha256,
            self.has_reasoning,
            self.compaction_event,
        )


class _PreparedToolCall:
    __slots__ = (
        "args_sha256",
        "call_id",
        "edited_file_path",
        "error_kind",
        "error_recovered",
        "is_mutating_edit",
        "is_verify_step",
        "probe_drift",
        "response_ast_sha",
        "schema_valid",
        "step_idx",
        "tool_name",
        "trajectory_id",
        "trial_id",
    )

    def __init__(
        self,
        *,
        call_id: str,
        trial_id: str,
        step_idx: int,
        trajectory_id: str,
        tool_name: str,
        args_sha256: str | None,
        schema_valid: bool,
        probe_drift: bool,
        error_recovered: bool,
        is_mutating_edit: bool,
        edited_file_path: str | None,
        is_verify_step: bool,
        error_kind: str,
        response_ast_sha: str | None,
    ) -> None:
        self.call_id = call_id
        self.trial_id = trial_id
        self.step_idx = step_idx
        self.trajectory_id = trajectory_id
        self.tool_name = tool_name
        self.args_sha256 = args_sha256
        self.schema_valid = schema_valid
        self.probe_drift = probe_drift
        self.error_recovered = error_recovered
        self.is_mutating_edit = is_mutating_edit
        self.edited_file_path = edited_file_path
        self.is_verify_step = is_verify_step
        self.error_kind = error_kind
        self.response_ast_sha = response_ast_sha

    def as_row(self) -> tuple[Any, ...]:
        return (
            self.call_id,
            self.trial_id,
            self.step_idx,
            self.trajectory_id,
            self.tool_name,
            self.args_sha256,
            self.schema_valid,
            self.probe_drift,
            self.error_recovered,
            self.is_mutating_edit,
            self.edited_file_path,
            self.is_verify_step,
            self.error_kind,
            self.response_ast_sha,
        )


class _PreparedTrial:
    __slots__ = (
        "cost_usd",
        "exception_type",
        "passed",
        "raw_result_json",
        "replicate_idx",
        "reward",
        "session_id",
        "status",
        "steps",
        "task_id",
        "tool_calls",
        "total_tokens",
        "trajectory_id",
        "trial_id",
    )

    def __init__(
        self,
        *,
        trial_id: str,
        task_id: str,
        replicate_idx: int,
        session_id: str,
        trajectory_id: str,
        passed: bool | None,
        reward: float | None,
        cost_usd: float | None,
        total_tokens: int | None,
        status: str,
        exception_type: str | None,
        raw_result_json: str,
        steps: list[_PreparedStep],
        tool_calls: list[_PreparedToolCall],
    ) -> None:
        self.trial_id = trial_id
        self.task_id = task_id
        self.replicate_idx = replicate_idx
        self.session_id = session_id
        self.trajectory_id = trajectory_id
        self.passed = passed
        self.reward = reward
        self.cost_usd = cost_usd
        self.total_tokens = total_tokens
        self.status = status
        self.exception_type = exception_type
        self.raw_result_json = raw_result_json
        self.steps = steps
        self.tool_calls = tool_calls


def _extract_step_thinking_tokens(metrics: ATIFStepMetrics | None) -> int | None:
    if metrics is None:
        return None
    if metrics.thinking_tokens is not None:
        return metrics.thinking_tokens
    if metrics.extra:
        for key in ("thinking_tokens", "reasoning_tokens", "n_thinking_tokens"):
            if key in metrics.extra:
                val = metrics.extra[key]
                if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                    raise ATIFValidationError(
                        f"Invalid {key!r} in step metrics.extra: {val!r}"
                    )
                return val
    return None


def _extract_prefix_sha256(step: ATIFStep) -> str | None:
    for container in (step.extra, step.metrics.extra if step.metrics else None):
        if isinstance(container, Mapping) and "prefix_sha256" in container:
            raw_prefix = container["prefix_sha256"]
            if raw_prefix is None:
                return None
            if not isinstance(raw_prefix, str):
                raise ATIFValidationError(
                    f"prefix_sha256 must be string, got {type(raw_prefix).__name__}"
                )
            return raw_prefix
    return None


def _compute_args_sha256(arguments: dict[str, Any] | str) -> str:
    try:
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments, parse_constant=_reject_non_finite_constant)
            except (json.JSONDecodeError, ValueError):
                return sha256_canonical(arguments)
            return sha256_canonical(parsed)
        return sha256_canonical(arguments)
    except (ValueError, TypeError) as exc:
        raise ATIFValidationError(f"Cannot canonically hash tool arguments: {exc}") from exc


def _compute_response_ast_sha(
    obs_result: ATIFObservationResult | None,
    tc_extra: Mapping[str, Any] | None,
) -> str | None:
    if obs_result is None or obs_result.content is None:
        if tc_extra and isinstance(tc_extra.get("response_ast_sha"), str):
            return str(tc_extra["response_ast_sha"])
        return None

    obs_extra = obs_result.extra or {}
    is_error = bool(obs_extra.get("isError", obs_extra.get("is_error", False)))
    content = obs_result.content
    mcp_payload: dict[str, Any]
    if isinstance(content, str):
        mcp_payload = {
            "content": [{"type": "text", "text": content}],
            "isError": is_error,
        }
    elif isinstance(content, list):
        mcp_payload = {
            "content": [
                part.model_dump(mode="json", exclude_none=True) for part in content
            ],
            "isError": is_error,
        }
    elif isinstance(content, Mapping):
        mcp_payload = {
            "structuredContent": dict(content),
            "isError": is_error,
        }
    else:
        raise ATIFValidationError(
            f"Unsupported observation result content type: {type(content).__name__}"
        )

    try:
        ast = infer_return_shape_ast(mcp_payload)
        return sha256_canonical(ast)
    except (ValueError, TypeError) as exc:
        raise ATIFValidationError(f"Failed to compute response_ast_sha: {exc}") from exc


_EDITOR_TOOLS: frozenset[str] = frozenset(
    {
        "str_replace_editor",
        "str_replace_based_edit_tool",
        "file_editor",
        "text_editor",
    }
)
_EDITOR_EDIT_COMMANDS: frozenset[str] = frozenset(
    {
        "str_replace",
        "create",
        "insert",
        "undo_edit",
        "write",
        "replace",
        "edit",
    }
)
_EDITOR_MUTATING_ARG_KEYS: tuple[str, ...] = (
    "new_str",
    "old_str",
    "file_text",
    "insert_line",
    "content",
    "replacement",
    "diff",
    "patch",
)
_EXPLICIT_EDIT_TOOLS: frozenset[str] = frozenset(
    {
        "edit",
        "edit_file",
        "multi_edit",
        "multiedit",
        "write",
        "write_file",
        "create_file",
        "replace_file_content",
        "multi_replace_file_content",
        "write_to_file",
        "apply_patch",
        "patch_file",
        "notebook_edit",
        "notebookedit",
        "save_file",
        "append_file",
        "delete_file",
        "remove_file",
        "update_file",
        "modify_file",
        "insert_text",
    }
)
_EXPLICIT_VERIFY_TOOLS: frozenset[str] = frozenset(
    {
        "run_pytest",
        "pytest",
        "run_tests",
        "run_test",
        "verify",
        "lint",
        "typecheck",
        "mypy",
        "ruff",
        "run_linter",
        "check_types",
    }
)
_SHELL_TOOLS: frozenset[str] = frozenset(
    {
        "bash",
        "shell",
        "shell_command",
        "sh",
        "zsh",
        "terminal",
        "execute_bash",
        "execute_command",
        "run_command",
        "run_shell_command",
        "bash_tool",
        "exec_command",
    }
)
_EXPLICIT_READ_TOOLS: frozenset[str] = frozenset(
    {
        "read",
        "read_file",
        "view",
        "view_file",
        "view_file_outline",
        "view_code_item",
        "open_file",
        "get_file",
        "read_diff",
        "cat",
        "head",
        "tail",
        "grep",
        "grep_search",
        "ripgrep",
        "rg",
        "glob",
        "find_by_name",
        "find_files",
        "list_dir",
        "ls",
        "search",
        "search_repo",
        "search_files",
        "query_symbols",
        "symbol_search",
    }
)
_KNOWN_SEMANTIC_TOOLS: frozenset[str] = (
    _EDITOR_TOOLS
    | _EXPLICIT_EDIT_TOOLS
    | _EXPLICIT_VERIFY_TOOLS
    | _SHELL_TOOLS
    | _EXPLICIT_READ_TOOLS
)

_PATH_ARG_KEYS: tuple[str, ...] = (
    "edited_file_path",
    "path",
    "file_path",
    "target_file",
    "filepath",
    "file",
    "filename",
    "target_path",
    "notebook_path",
)
_SHELL_CMD_ARG_KEYS: tuple[str, ...] = (
    "command",
    "cmd",
    "script",
    "bash_command",
    "shell_command",
    "input",
)
_HEREDOC_START_RE = re.compile(
    r"(?<!<)<<(?!<)(-?)\s*(?:'([A-Za-z_][A-Za-z0-9_-]*)'|\"([A-Za-z_][A-Za-z0-9_-]*)\"|\\?([A-Za-z_][A-Za-z0-9_-]*))"
)
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_PYTHON_BIN_RE = re.compile(r"^(?:.*/)?python(?:\d+(?:\.\d+)*)?$")
_VERIFY_PY_MODULES: frozenset[str] = frozenset(
    {
        "pytest",
        "unittest",
        "mypy",
        "ruff",
        "flake8",
        "pylint",
        "py_compile",
        "compileall",
    }
)
_READ_SHELL_BINS: frozenset[str] = frozenset(
    {
        "cat",
        "head",
        "tail",
        "nl",
        "less",
        "more",
        "grep",
        "rg",
        "ripgrep",
        "find",
        "ls",
        "wc",
        "stat",
        "file",
    }
)
_PATCH_HEADER_RE = re.compile(r"^\*\*\*\s+(?:Update|Add|Delete)\s+File:\s*(.+?)\s*$", re.MULTILINE)
_DIFF_PLUS_RE = re.compile(r"^\+\+\+\s+(?:b/)?([^\s\r\n]+)", re.MULTILINE)
_DIFF_MINUS_RE = re.compile(r"^---\s+(?:a/)?([^\s\r\n]+)", re.MULTILINE)
_SHELL_RUNNER_VALUE_FLAGS: frozenset[str] = frozenset(
    {"--extra", "--with", "--python", "-p", "--directory", "-C", "--project", "--group"}
)


def _normalize_tool_name(tool_name: str) -> str:
    """Normalize plain, namespaced, and MCP tool identifiers to a canonical lowercase leaf."""
    norm = tool_name.strip().lower()
    if "/" in norm:
        norm = norm.rsplit("/", 1)[-1]
    if ":" in norm:
        norm = norm.rsplit(":", 1)[-1]
    if "." in norm:
        norm = norm.rsplit(".", 1)[-1]
    if norm not in _KNOWN_SEMANTIC_TOOLS and "__" in norm:
        candidate = norm.rsplit("__", 1)[-1]
        if candidate in _KNOWN_SEMANTIC_TOOLS:
            return candidate
    return norm


def _coerce_arguments_mapping(
    arguments: Mapping[str, Any] | str | None,
) -> tuple[dict[str, Any], str | None]:
    """Coerce dict or JSON-encoded string tool arguments into ``(args_map, raw_str)``."""
    if arguments is None:
        return {}, None
    if isinstance(arguments, Mapping):
        return dict(arguments), None
    text = arguments.strip()
    if not text:
        return {}, None
    try:
        parsed = json.loads(text, parse_constant=_reject_non_finite_constant)
    except json.JSONDecodeError:
        return {}, arguments
    except ValueError:
        # Preserve ATIFToolCall acceptance of raw JSON strings containing NaN/Infinity
        # while still extracting structural keys ("command", "path") for classification.
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {}, arguments
    if isinstance(parsed, Mapping):
        return dict(parsed), None
    if isinstance(parsed, str):
        return {}, parsed
    return {}, arguments


def _clean_extracted_path(raw_path: str) -> str | None:
    cleaned = raw_path.strip().strip("'\"")
    if not cleaned or cleaned in {"/dev/null", "/dev/stdout", "/dev/stderr"}:
        return None
    return cleaned


def _extract_path_from_patch_text(text: str) -> str | None:
    """Extract target file path from OpenAI ``apply_patch`` or unified diff payloads."""
    match_patch = _PATCH_HEADER_RE.search(text)
    if match_patch:
        cleaned = _clean_extracted_path(match_patch.group(1))
        if cleaned is not None:
            return cleaned
    for match_plus in _DIFF_PLUS_RE.finditer(text):
        cleaned = _clean_extracted_path(match_plus.group(1))
        if cleaned is not None:
            return cleaned
    for match_minus in _DIFF_MINUS_RE.finditer(text):
        cleaned = _clean_extracted_path(match_minus.group(1))
        if cleaned is not None:
            return cleaned
    return None


def _extract_path_from_args(args_map: Mapping[str, Any], raw_str: str | None) -> str | None:
    """Extract an edited file path from structured tool arguments or diff payloads."""
    for key in _PATH_ARG_KEYS:
        val = args_map.get(key)
        if isinstance(val, str):
            cleaned = _clean_extracted_path(val)
            if cleaned is not None:
                return cleaned
    for patch_key in ("patch", "diff", "input"):
        patch_val = args_map.get(patch_key)
        if isinstance(patch_val, str):
            extracted = _extract_path_from_patch_text(patch_val)
            if extracted is not None:
                return extracted
    if raw_str is not None:
        return _extract_path_from_patch_text(raw_str)
    return None


def _strip_heredoc_bodies(command: str) -> str:
    """Remove heredoc body lines while preserving the header line and trailing commands."""
    kept_lines: list[str] = []
    active_delim: str | None = None
    strip_tabs = False
    in_single = False
    in_double = False

    for line in command.splitlines():
        if active_delim is not None:
            candidate = line.lstrip("\t") if strip_tabs else line
            if candidate.rstrip("\r") == active_delim:
                active_delim = None
                strip_tabs = False
            continue

        kept_lines.append(line)
        unquoted_line, in_single, in_double = _strip_quotes_outside_with_state(
            line,
            placeholder="_",
            in_single=in_single,
            in_double=in_double,
        )
        for match in _HEREDOC_START_RE.finditer(line):
            if unquoted_line[match.start() : match.start() + 2] == "<<":
                strip_tabs = bool(match.group(1))
                active_delim = match.group(2) or match.group(3) or match.group(4)
                break

    return "\n".join(kept_lines)


def _split_shell_subcommands(command: str) -> list[str]:
    """Split a shell command string on ``&&``, ``||``, ``;``, and newlines outside quotes."""
    segments: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    idx = 0
    n = len(command)

    while idx < n:
        ch = command[idx]
        if escaped:
            buf.append(ch)
            escaped = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            buf.append(ch)
            escaped = True
            idx += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            idx += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            idx += 1
            continue

        if not in_single and not in_double:
            if ch in ("\n", ";"):
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf.clear()
                idx += 1
                continue
            if idx + 1 < n and command[idx : idx + 2] in ("&&", "||"):
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf.clear()
                idx += 2
                continue

        buf.append(ch)
        idx += 1

    tail = "".join(buf).strip()
    if tail:
        segments.append(tail)
    return segments


def _split_pipe_segments(subcommand: str) -> list[str]:
    """Split a subcommand on unquoted single-pipe ``|`` operators."""
    segments: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    idx = 0
    n = len(subcommand)

    while idx < n:
        ch = subcommand[idx]
        if escaped:
            buf.append(ch)
            escaped = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            buf.append(ch)
            escaped = True
            idx += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            idx += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            idx += 1
            continue

        if (
            not in_single
            and not in_double
            and ch == "|"
            and (idx + 1 >= n or subcommand[idx + 1] != "|")
            and (idx == 0 or subcommand[idx - 1] != ">")
        ):
            seg = "".join(buf).strip()
            if seg:
                segments.append(seg)
            buf.clear()
            idx += 1
            continue

        buf.append(ch)
        idx += 1

    tail = "".join(buf).strip()
    if tail:
        segments.append(tail)
    return segments


def _tokenize_shell(segment: str) -> list[str]:
    try:
        return shlex.split(segment, posix=True)
    except ValueError:
        return segment.split()


def _unwrap_shell_tokens(tokens: list[str]) -> list[str]:
    """Strip leading env assignments, ``env``, ``timeout``, and ``uv/poetry run`` prefixes."""
    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if _ENV_ASSIGN_RE.match(tok):
            idx += 1
            continue
        if tok in {"command", "nohup"}:
            idx += 1
            continue
        if tok == "env":
            idx += 1
            while idx < n:
                flag = tokens[idx]
                if flag == "--":
                    idx += 1
                    break
                if flag in {"--unset", "--chdir", "--split-string"}:
                    idx += 2 if idx + 1 < n else 1
                    continue
                if flag.startswith(("--unset=", "--chdir=", "--split-string=")):
                    idx += 1
                    continue
                if flag in {"--ignore-environment", "--null", "--debug"}:
                    idx += 1
                    continue
                if flag.startswith("-") and not flag.startswith("--") and len(flag) > 1:
                    short = flag[1:]
                    consumed = 0
                    for pos, ch in enumerate(short):
                        if ch in {"i", "0", "v"}:
                            continue
                        if ch in {"u", "C", "S"}:
                            consumed = 2 if (pos == len(short) - 1 and idx + 1 < n) else 1
                            break
                        consumed = -1
                        break
                    if consumed == 0:
                        consumed = 1
                    if consumed > 0:
                        idx += consumed
                        continue
                break
            continue
        if tok == "timeout":
            idx += 1
            while idx < n and tokens[idx].startswith("-"):
                flag = tokens[idx]
                idx += 1
                if flag in {"-k", "-s", "--kill-after", "--signal"} and idx < n:
                    idx += 1
            if idx < n:
                idx += 1  # skip duration argument
            continue
        if tok in {"uv", "poetry", "pdm", "pipenv"} and idx + 1 < n and tokens[idx + 1] == "run":
            idx += 2
            while idx < n and tokens[idx].startswith("-"):
                flag = tokens[idx]
                idx += 1
                if flag in _SHELL_RUNNER_VALUE_FLAGS and idx < n:
                    idx += 1
            continue
        break
    return tokens[idx:]


def _strip_quotes_outside_with_state(
    text: str,
    *,
    placeholder: str = " ",
    in_single: bool = False,
    in_double: bool = False,
) -> tuple[str, bool, bool]:
    """Replace quoted spans with ``placeholder`` while tracking quote state across lines."""
    out: list[str] = []
    escaped = False
    for ch in text:
        if escaped:
            out.append(
                placeholder if (in_single or in_double or ch in " \t;&|<>") else ch
            )
            escaped = False
            continue
        if ch == "\\" and not in_single:
            out.append(placeholder if in_double else ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            out.append(placeholder)
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            out.append(placeholder)
            continue
        out.append(placeholder if (in_single or in_double) else ch)
    return "".join(out), in_single, in_double


def _strip_quotes_outside(text: str, *, placeholder: str = " ") -> str:
    """Replace quoted spans with ``placeholder`` so unquoted shell operators can be scanned."""
    stripped, _, _ = _strip_quotes_outside_with_state(text, placeholder=placeholder)
    return stripped


_MUTATING_PY_ATTR_CALLS: frozenset[str] = frozenset(
    {
        "write_text",
        "write_bytes",
        "unlink",
        "rmdir",
        "mkdir",
        "touch",
        "symlink_to",
        "hardlink_to",
    }
)
_MUTATING_PY_MODULE_CALLS: frozenset[tuple[str, str]] = frozenset(
    {
        ("builtins", "exec"),
        ("builtins", "eval"),
        ("builtins", "compile"),
        ("builtins", "__import__"),
        ("os", "open"),
        ("os", "remove"),
        ("os", "unlink"),
        ("os", "rmdir"),
        ("os", "rename"),
        ("os", "replace"),
        ("os", "makedirs"),
        ("os", "system"),
        ("os", "popen"),
        ("shutil", "rmtree"),
        ("shutil", "move"),
        ("shutil", "copy"),
        ("shutil", "copy2"),
        ("shutil", "copyfile"),
        ("shutil", "copytree"),
        ("subprocess", "run"),
        ("subprocess", "call"),
        ("subprocess", "check_call"),
        ("subprocess", "check_output"),
        ("subprocess", "Popen"),
    }
)
_WILDCARD_BLOCKED_PY_MODULES: frozenset[str] = frozenset(
    {"os", "shutil", "subprocess", "builtins", "io"}
)
_OPEN_PY_TARGETS: frozenset[tuple[str, str]] = frozenset(
    {("io", "open"), ("builtins", "open")}
)
_VERIFY_PY_CALL_TARGETS: frozenset[tuple[str, str]] = frozenset(
    {
        ("pytest", "main"),
        ("unittest", "main"),
        ("unittest", "TextTestRunner"),
        ("doctest", "testmod"),
        ("doctest", "testfile"),
    }
)


def _is_safe_read_only_open_call(node: ast.Call, *, mode_pos: int) -> bool:
    """Return True iff an ``open(...)`` / ``Path.open(...)`` call is provably read-only."""
    if any(isinstance(arg, ast.Starred) for arg in node.args):
        return False
    if any(kw.arg is None for kw in node.keywords):
        return False

    mode_nodes: list[ast.expr] = []
    if len(node.args) > mode_pos:
        mode_nodes.append(node.args[mode_pos])
    for kw in node.keywords:
        if kw.arg == "mode":
            mode_nodes.append(kw.value)

    for mode_node in mode_nodes:
        if not (isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str)):
            return False
        if any(ch in mode_node.value for ch in ("w", "a", "x", "+")):
            return False
    return True


def _is_inline_python_verify_script(script: str) -> bool:
    """Return True if an inline ``python -c`` script runs non-mutating verification.

    Requires valid Python syntax, zero file-mutating / subprocess / dynamic-exec
    calls (including aliased or ``from``-imported bindings and ``Path.open`` /
    ``io.open`` / ``os.open`` / starred open calls), and an explicit verification
    construct (``assert``, ``pytest.main``, ``unittest.main``,
    ``unittest.TextTestRunner``, or ``doctest.test*``).
    """
    text = script.strip()
    if not text:
        return False
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, MemoryError):
        return False

    module_aliases: dict[str, str] = {}
    symbol_aliases: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod_root = alias.name.split(".", 1)[0]
                bound = alias.asname or mod_root
                module_aliases[bound] = mod_root
        elif isinstance(node, ast.ImportFrom):
            mod_root = (node.module or "").split(".", 1)[0]
            if not mod_root:
                continue
            for alias in node.names:
                if alias.name == "*":
                    if mod_root in _WILDCARD_BLOCKED_PY_MODULES:
                        return False
                    continue
                bound = alias.asname or alias.name
                symbol_aliases[bound] = (mod_root, alias.name)

    has_verify_signal = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            has_verify_signal = True
            continue
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            name = func.id
            if name in {"exec", "eval", "compile", "__import__"}:
                return False
            if name in symbol_aliases:
                pair = symbol_aliases[name]
                if pair in _OPEN_PY_TARGETS:
                    if not _is_safe_read_only_open_call(node, mode_pos=1):
                        return False
                elif pair in _MUTATING_PY_MODULE_CALLS:
                    return False
                elif pair in _VERIFY_PY_CALL_TARGETS:
                    has_verify_signal = True
            elif name == "open" and not _is_safe_read_only_open_call(node, mode_pos=1):
                return False
        elif isinstance(func, ast.Attribute):
            attr = func.attr
            if attr in _MUTATING_PY_ATTR_CALLS:
                return False
            mod_root_opt = (
                module_aliases.get(func.value.id, func.value.id)
                if isinstance(func.value, ast.Name)
                else None
            )
            if attr == "open":
                if mod_root_opt == "os":
                    return False
                mode_pos = 1 if mod_root_opt in {"io", "builtins"} else 0
                if not _is_safe_read_only_open_call(node, mode_pos=mode_pos):
                    return False
            elif mod_root_opt is not None:
                pair = (mod_root_opt, attr)
                if pair in _MUTATING_PY_MODULE_CALLS:
                    return False
                if pair in _VERIFY_PY_CALL_TARGETS:
                    has_verify_signal = True

    return has_verify_signal


def _is_verify_python_script_path(token: str) -> bool:
    """Return True if ``token`` invokes a dedicated Python test/verification script."""
    clean = token.strip().strip("'\"")
    if not clean or clean.startswith("-"):
        return False
    leaf = clean.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if not leaf.endswith(".py"):
        return False
    return (
        leaf in {"test.py", "tests.py", "verify.py"}
        or leaf.startswith(("test_", "verify_"))
        or leaf.endswith(("_test.py", "_tests.py", "_verify.py"))
    )


def _is_verify_python_inline_or_script(tokens: Sequence[str]) -> bool:
    """Return True if ``python`` tokens run an inline verify script or test ``.py`` file."""
    idx = 1
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "-c" and idx + 1 < len(tokens):
            return _is_inline_python_verify_script(tokens[idx + 1])
        if tok.startswith("-c") and len(tok) > 2:
            return _is_inline_python_verify_script(tok[2:])
        if tok == "-m" or (tok.startswith("-m") and len(tok) > 2):
            return False
        if tok in {"-W", "-X", "--check-hash-based-pycs"}:
            idx += 2
            continue
        if tok.startswith(("-W", "-X", "--check-hash-based-pycs=")):
            idx += 1
            continue
        if (
            tok.startswith("-")
            and len(tok) > 1
            and not tok.startswith("--")
            and set(tok[1:]).issubset(
                {"b", "B", "d", "E", "I", "O", "P", "q", "s", "S", "u", "v"}
            )
        ):
            idx += 1
            continue
        if not tok.startswith("-"):
            return _is_verify_python_script_path(tok)
        return False
    return False


def _is_verify_shell_tokens(tokens: list[str]) -> bool:
    """Return True if unwrapped command-position tokens invoke a test/lint/typecheck runner."""
    if not tokens:
        return False
    cmd = tokens[0].lower()
    cmd_leaf = cmd.rsplit("/", 1)[-1]
    if cmd_leaf in {
        "pytest",
        "py.test",
        "mypy",
        "pyright",
        "flake8",
        "pylint",
        "vitest",
        "jest",
        "mocha",
        "rspec",
        "ctest",
        "tsc",
    }:
        return True
    if _PYTHON_BIN_RE.match(cmd):
        idx = 1
        while idx < len(tokens):
            tok = tokens[idx]
            if tok == "-m" and idx + 1 < len(tokens):
                return tokens[idx + 1].lower() in _VERIFY_PY_MODULES
            if tok.startswith("-m") and len(tok) > 2:
                return tok[2:].lower() in _VERIFY_PY_MODULES
            if tok == "-c" and idx + 1 < len(tokens):
                return _is_inline_python_verify_script(tokens[idx + 1])
            if tok.startswith("-c") and len(tok) > 2:
                return _is_inline_python_verify_script(tok[2:])
            if tok in {"-W", "-X", "--check-hash-based-pycs"}:
                idx += 2
                continue
            if tok.startswith(("-W", "-X", "--check-hash-based-pycs=")):
                idx += 1
                continue
            if (
                tok.startswith("-")
                and len(tok) > 1
                and not tok.startswith("--")
                and set(tok[1:]).issubset(
                    {"b", "B", "d", "E", "I", "O", "P", "q", "s", "S", "u", "v"}
                )
            ):
                idx += 1
                continue
            if not tok.startswith("-"):
                return _is_verify_python_script_path(tok)
            break
        return False
    if cmd_leaf == "ruff" and len(tokens) >= 2:
        sub = tokens[1].lower()
        return sub == "check" or (sub == "format" and "--check" in tokens[2:])
    if cmd_leaf in {"black", "isort"}:
        return "--check" in tokens[1:]
    if cmd_leaf == "cargo" and len(tokens) >= 2:
        return tokens[1].lower() in {"test", "check", "clippy"}
    if cmd_leaf == "go" and len(tokens) >= 2:
        return tokens[1].lower() in {"test", "vet"}
    if cmd_leaf in {"npm", "pnpm", "yarn", "bun"} and len(tokens) >= 2:
        sub = tokens[1].lower()
        if sub == "test":
            return True
        if sub == "run" and len(tokens) >= 3:
            return tokens[2].lower() in {"test", "lint", "typecheck"}
    if cmd_leaf in {"mvn", "gradle"} and len(tokens) >= 2:
        return tokens[1].lower() == "test"
    if cmd_leaf == "make" and len(tokens) >= 2:
        return tokens[1].lower() in {"test", "check", "lint"}
    return False


def _extract_redirection_target(subcommand: str) -> str | None:
    """Detect unquoted file redirection target (``>``/``>>``/``>|``/``&>``/``&>>``)."""
    unquoted = _strip_quotes_outside(subcommand, placeholder="_")
    # Match unquoted >, >>, >|, &>, &>> not preceded by 2 (stderr log), &, or < (heredoc).
    # Placeholder '_' preserves quoted token spans at exact character indices.
    pattern = re.compile(r"(?:^|[^0-9&<>])(?:1?(?:>>?|>[|])|&>>?)[ \t]*([^\s;&|<>]+)")
    for match in pattern.finditer(unquoted):
        raw_target = subcommand[match.start(1) : match.end(1)].strip()
        if not raw_target or raw_target.startswith("&"):
            continue
        parsed = _tokenize_shell(raw_target)
        if not parsed:
            continue
        candidate = parsed[0]
        if candidate.startswith("&") or candidate.startswith("/dev/"):
            continue
        cleaned = _clean_extracted_path(candidate)
        if cleaned is not None:
            return cleaned
    return None


def _extract_sed_perl_inplace_target(tokens: list[str], *, tool: str) -> tuple[bool, str | None]:
    has_inplace = False
    has_explicit_expr = False
    skip_next = False
    after_double_dash = False
    operands: list[str] = []
    for tok in tokens[1:]:
        if skip_next:
            skip_next = False
            continue
        if tok in _SHELL_REDIR_OPERATORS:
            skip_next = True
            continue
        if tok.startswith(("<", ">", "1>", "2>", "&>")):
            continue
        if not after_double_dash:
            if tok == "--":
                after_double_dash = True
                continue
            if tok in {"-e", "-f", "--expression", "--file"} or (tool == "perl" and tok == "-E"):
                has_explicit_expr = True
                skip_next = True
                continue
            if tok.startswith(("--expression=", "--file=")):
                has_explicit_expr = True
                continue
            if tok.startswith("--in-place"):
                has_inplace = True
                continue
            if tok.startswith("--"):
                continue
            if tok.startswith("-") and len(tok) > 1:
                flags = tok[1:]
                idx = 0
                while idx < len(flags):
                    ch = flags[idx]
                    if ch in {"e", "f"} or (tool == "perl" and ch == "E"):
                        has_explicit_expr = True
                        if idx == len(flags) - 1:
                            skip_next = True
                        break
                    if tool == "perl" and ch in {"M", "m", "I", "C", "d", "D", "x"}:
                        if ch == "I" and idx == len(flags) - 1:
                            skip_next = True
                        break
                    if ch == "i":
                        has_inplace = True
                        rest = flags[idx + 1 :]
                        if not rest:
                            break
                        if (
                            tool == "perl"
                            and not rest.startswith(".")
                            and set(rest).issubset({"p", "n", "w", "e", "E", "l", "a"})
                            and any(c in {"e", "E"} for c in rest)
                        ):
                            idx += 1
                            continue
                        # Remainder (e.g. .save, .diff, .bak, '') is a backup suffix, not -e/-f.
                        break
                    idx += 1
                continue
        operands.append(tok)
    if not has_inplace:
        return False, None
    # When no -e/-f was given, the first operand for sed (or perl script when inline) is expression
    if len(operands) >= 2:
        return True, _clean_extracted_path(operands[-1])
    if len(operands) == 1 and tool in {"sed", "perl"} and has_explicit_expr:
        return True, _clean_extracted_path(operands[0])
    return True, None


_SHELL_REDIR_OPERATORS: frozenset[str] = frozenset(
    {"<", "<<", "<<<", ">", ">>", ">|", "1>", "1>>", "1>|", "2>", "2>>", "2>|", "&>", "&>>"}
)
_PATCH_VALUE_SHORT_CHARS: frozenset[str] = frozenset(
    {"i", "p", "d", "o", "r", "F", "g", "V", "B", "Y", "z"}
)
_PATCH_VALUE_LONG_FLAGS: frozenset[str] = frozenset(
    {
        "--input",
        "--strip",
        "--directory",
        "--output",
        "--reject-file",
        "--fuzz",
        "--get",
        "--version-control",
        "--prefix",
        "--suffix",
    }
)
_GIT_APPLY_DRY_RUN_FLAGS: frozenset[str] = frozenset(
    {"--check", "--stat", "--summary", "--numstat"}
)
_GIT_APPLY_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-p",
        "--directory",
        "--include",
        "--exclude",
        "--whitespace",
        "-C",
        "--build-fake-ancestor",
    }
)


def _first_non_redirection_operand(tokens: Sequence[str]) -> str | None:
    skip_next = False
    for tok in tokens:
        if skip_next:
            skip_next = False
            continue
        if tok in _SHELL_REDIR_OPERATORS:
            skip_next = True
            continue
        if tok.startswith(("<", ">", "1>", "2>", "&>")) or tok.startswith("-"):
            continue
        cleaned = _clean_extracted_path(tok)
        if cleaned is not None:
            return cleaned
    return None


def _extract_patch_target(args: Sequence[str]) -> tuple[bool, str | None]:
    """Classify ``patch`` invocations, honoring ``--dry-run`` and value-taking flags."""
    skip_next = False
    after_double_dash = False
    operands: list[str] = []
    for tok in args:
        if skip_next:
            skip_next = False
            continue
        if tok in _SHELL_REDIR_OPERATORS:
            skip_next = True
            continue
        if tok.startswith(("<", ">", "1>", "2>", "&>")):
            continue
        if not after_double_dash:
            if tok == "--":
                after_double_dash = True
                continue
            if tok == "--dry-run":
                return False, None
            if tok in _PATCH_VALUE_LONG_FLAGS:
                skip_next = True
                continue
            if tok.startswith("--"):
                continue
            if tok == "-":
                continue
            if tok.startswith("-") and len(tok) > 1:
                short_flags = tok[1:]
                for idx, ch in enumerate(short_flags):
                    if ch in _PATCH_VALUE_SHORT_CHARS:
                        if idx == len(short_flags) - 1:
                            skip_next = True
                        break
                continue
        cleaned = _clean_extracted_path(tok)
        if cleaned is not None:
            operands.append(cleaned)
    return True, operands[0] if operands else None


def _extract_git_apply_target(args: Sequence[str]) -> tuple[bool, str | None]:
    """Classify ``git apply`` invocations, ignoring dry-run flags and patch/diff inputs."""
    skip_next = False
    after_double_dash = False
    operands: list[str] = []
    for tok in args:
        if skip_next:
            skip_next = False
            continue
        if tok in _SHELL_REDIR_OPERATORS:
            skip_next = True
            continue
        if tok.startswith(("<", ">", "1>", "2>", "&>")):
            continue
        if not after_double_dash:
            if tok == "--":
                after_double_dash = True
                continue
            if tok in _GIT_APPLY_DRY_RUN_FLAGS:
                return False, None
            if tok in _GIT_APPLY_VALUE_FLAGS:
                skip_next = True
                continue
            if tok.startswith("-"):
                continue
        cleaned = _clean_extracted_path(tok)
        if cleaned is not None:
            operands.append(cleaned)
    for op in operands:
        if op.lower().endswith((".patch", ".diff")):
            continue
        return True, op
    return True, None


def _extract_mutating_shell_info(subcommand: str) -> tuple[bool, str | None]:
    """Detect mutating edits (``sed -i``, ``perl -i``, ``tee``, redirections, ``patch``)."""
    redir_target = _extract_redirection_target(subcommand)
    if redir_target is not None:
        return True, redir_target

    for pipe_seg in _split_pipe_segments(subcommand):
        tokens = _unwrap_shell_tokens(_tokenize_shell(pipe_seg))
        if not tokens:
            continue
        cmd = tokens[0].lower().rsplit("/", 1)[-1]
        if cmd in {"sed", "perl"}:
            is_mut, target = _extract_sed_perl_inplace_target(tokens, tool=cmd)
            if is_mut:
                return True, target
        elif cmd == "tee":
            return True, _first_non_redirection_operand(tokens[1:])
        elif cmd == "patch":
            is_mut, target = _extract_patch_target(tokens[1:])
            if is_mut:
                return True, target
        elif cmd == "git" and len(tokens) >= 2 and tokens[1].lower() == "apply":
            is_mut, target = _extract_git_apply_target(tokens[2:])
            if is_mut:
                return True, target

    return False, None


def _is_read_shell_tokens(tokens: list[str]) -> bool:
    """Return True if unwrapped tokens represent a read-only inspection shell command."""
    if not tokens:
        return False
    cmd = tokens[0].lower().rsplit("/", 1)[-1]
    if cmd in _READ_SHELL_BINS:
        return True
    if cmd == "git" and len(tokens) >= 2:
        return tokens[1].lower() in {"diff", "status", "log", "show"}
    if cmd == "sed":
        return any(
            tok == "-n" or (tok.startswith("-") and not tok.startswith("--") and "n" in tok[1:])
            for tok in tokens[1:]
        )
    return False


def _classify_shell_command(command: str) -> tuple[bool, bool, str | None, bool]:
    """Classify shell command as ``(is_mutating_edit, is_verify_step, edited_path, is_read)``."""
    stripped = _strip_heredoc_bodies(command)
    subcommands = _split_shell_subcommands(stripped)
    if not subcommands:
        return False, False, None, False

    is_mutating = False
    is_verify = False
    is_read = False
    edited_path: str | None = None

    for subcmd in subcommands:
        pipe_segs = _split_pipe_segments(subcmd)
        first_tokens = _unwrap_shell_tokens(_tokenize_shell(pipe_segs[0])) if pipe_segs else []
        if _is_verify_shell_tokens(first_tokens):
            is_verify = True
            # Do NOT treat verify output redirection (e.g. `pytest -q > test.log`) as code edit.
            continue

        mut_sub, path_sub = _extract_mutating_shell_info(subcmd)
        if mut_sub:
            is_mutating = True
            if edited_path is None and path_sub is not None:
                edited_path = path_sub
            continue

        if _is_read_shell_tokens(first_tokens):
            is_read = True

    return is_mutating, is_verify, edited_path, (is_read and not is_mutating and not is_verify)


def infer_tool_call_semantics(
    tool_name: str,
    arguments: Mapping[str, Any] | str | None = None,
) -> tuple[bool, bool, str | None]:
    """Deterministically infer ``(is_mutating_edit, is_verify_step, edited_file_path)``.

    Supports Harbor agent tool patterns (``terminus-2``, ``claude_code``, ``openhands``,
    and MCP-prefixed names) without calling an LLM or external judge.
    """
    # Step 1: Normalize tool identifier and coerce structured/string arguments.
    norm_name = _normalize_tool_name(tool_name)
    args_map, raw_str = _coerce_arguments_mapping(arguments)

    # Step 2: Dual-purpose editor tools (`str_replace_editor`, `file_editor`, etc.).
    if norm_name in _EDITOR_TOOLS:
        raw_cmd = args_map.get("command") or args_map.get("action")
        cmd = raw_cmd.strip().lower() if isinstance(raw_cmd, str) else ""
        if cmd == "view":
            return False, False, None
        if cmd in _EDITOR_EDIT_COMMANDS or (
            not cmd and any(key in args_map for key in _EDITOR_MUTATING_ARG_KEYS)
        ):
            return True, False, _extract_path_from_args(args_map, raw_str)
        return False, False, None

    # Step 3: Explicit file-mutation and patch tools.
    if norm_name in _EXPLICIT_EDIT_TOOLS:
        return True, False, _extract_path_from_args(args_map, raw_str)

    # Step 4: Explicit test/lint/typecheck verification tools.
    if norm_name in _EXPLICIT_VERIFY_TOOLS:
        return False, True, None

    # Step 5: Shell execution tools (`bash`, `execute_command`, `run_command`, etc.).
    if norm_name in _SHELL_TOOLS:
        cmd_text: str | None = None
        for key in _SHELL_CMD_ARG_KEYS:
            candidate = args_map.get(key)
            if isinstance(candidate, str) and candidate.strip():
                cmd_text = candidate
                break
        if cmd_text is None and raw_str is not None and raw_str.strip():
            cmd_text = raw_str
        if cmd_text is None:
            return False, False, None
        is_mut, is_ver, edited_path, _ = _classify_shell_command(cmd_text)
        return is_mut, is_ver, edited_path

    # Step 6: Dedicated read/search or unrecognized non-shell tools.
    return False, False, None


def is_read_tool(
    tool_name: str,
    arguments: Mapping[str, Any] | str | None = None,
    *,
    is_mutating_edit: bool = False,
    is_verify_step: bool = False,
) -> bool:
    """Return True if a tool call is a read-only inspection action.

    Works both during ATIF ingestion (with ``arguments``) and on persisted
    ``StoredToolCall`` records (with ``arguments=None``).
    """
    if is_mutating_edit or is_verify_step:
        return False

    norm_name = _normalize_tool_name(tool_name)
    if norm_name in _EXPLICIT_READ_TOOLS:
        return True

    if norm_name in _EDITOR_TOOLS:
        if arguments is None:
            return True
        args_map, _ = _coerce_arguments_mapping(arguments)
        raw_cmd = args_map.get("command") or args_map.get("action")
        cmd = raw_cmd.strip().lower() if isinstance(raw_cmd, str) else ""
        if cmd == "view":
            return True
        return not (
            cmd in _EDITOR_EDIT_COMMANDS
            or any(key in args_map for key in _EDITOR_MUTATING_ARG_KEYS)
        )

    if norm_name in _SHELL_TOOLS:
        if arguments is None:
            return False
        args_map, raw_str = _coerce_arguments_mapping(arguments)
        cmd_text: str | None = None
        for key in _SHELL_CMD_ARG_KEYS:
            candidate = args_map.get(key)
            if isinstance(candidate, str) and candidate.strip():
                cmd_text = candidate
                break
        if cmd_text is None and raw_str is not None and raw_str.strip():
            cmd_text = raw_str
        if cmd_text is None:
            return False
        _, _, _, shell_is_read = _classify_shell_command(cmd_text)
        return shell_is_read

    return False


def _resolve_bool_metadata(
    tc_extra: Mapping[str, Any],
    obs_extra: Mapping[str, Any],
    key: str,
    *,
    fallback: bool,
) -> bool:
    """Resolve bool metadata with strict precedence: ``tc_extra > obs_extra > fallback``."""
    if key in tc_extra:
        raw = tc_extra[key]
    elif key in obs_extra:
        raw = obs_extra[key]
    else:
        return fallback
    if not isinstance(raw, bool):
        raise ATIFValidationError(f"Tool call metadata {key!r} must be bool, got {raw!r}")
    return raw


def _flatten_trajectories(
    root: ATIFTrajectory,
    *,
    trial_id: str,
) -> tuple[str, str, list[_PreparedStep], list[_PreparedToolCall]]:
    """Flatten root and nested subagent ATIF trajectories while preserving thread boundaries."""
    root_session_id = root.session_id
    root_trajectory_id = root.trajectory_id or f"{root_session_id}:root"

    ordered_threads: list[tuple[str, str, ATIFTrajectory]] = []

    def _walk(
        traj: ATIFTrajectory,
        parent_sess: str,
        parent_traj: str,
        sub_idx: int | None,
    ) -> None:
        eff_sess = traj.session_id or parent_sess
        if sub_idx is None:
            eff_traj = traj.trajectory_id or parent_traj
        else:
            eff_traj = traj.trajectory_id or f"{parent_traj}:subagent:{sub_idx}"
        ordered_threads.append((eff_sess, eff_traj, traj))
        for idx, sub in enumerate(traj.subagent_trajectories or ()):
            _walk(sub, eff_sess, eff_traj, idx)

    _walk(root, root_session_id, root_trajectory_id, None)

    steps_out: list[_PreparedStep] = []
    calls_out: list[_PreparedToolCall] = []
    prev_prompt_by_thread: dict[tuple[str, str], int] = {}
    step_idx = 0

    for eff_sess, eff_traj, traj in ordered_threads:
        for step in traj.steps:
            metrics = step.metrics
            prompt_tokens = metrics.prompt_tokens if metrics else None
            completion_tokens = metrics.completion_tokens if metrics else None
            cached_tokens = metrics.cached_tokens if metrics else None
            thinking_tokens = _extract_step_thinking_tokens(metrics)
            cost_usd = metrics.cost_usd if metrics else None
            prefix_sha256 = _extract_prefix_sha256(step)

            explicit_compaction = bool(
                (step.extra and step.extra.get("compaction_event") is True)
                or (
                    metrics
                    and metrics.extra
                    and metrics.extra.get("compaction_event") is True
                )
            )
            thread_key = (eff_sess, eff_traj)
            prev_prompt = prev_prompt_by_thread.get(thread_key)
            detected_compaction = False
            if (
                prev_prompt is not None
                and prompt_tokens is not None
                and prev_prompt >= 8000
                and (prompt_tokens - prev_prompt) / prev_prompt < -0.25
            ):
                detected_compaction = True
            if prompt_tokens is not None:
                prev_prompt_by_thread[thread_key] = prompt_tokens

            has_reasoning = bool(
                (step.reasoning_content is not None and step.reasoning_content.strip())
                or (thinking_tokens is not None and thinking_tokens > 0)
            )
            primary_tool = step.tool_calls[0].function_name if step.tool_calls else None

            steps_out.append(
                _PreparedStep(
                    trial_id=trial_id,
                    step_idx=step_idx,
                    session_id=eff_sess,
                    trajectory_id=eff_traj,
                    source=step.source,
                    tool_name=primary_tool,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cached_tokens=cached_tokens,
                    thinking_tokens=thinking_tokens,
                    cost_usd=cost_usd,
                    prefix_sha256=prefix_sha256,
                    has_reasoning=has_reasoning,
                    compaction_event=explicit_compaction or detected_compaction,
                )
            )

            obs_by_call_id: dict[str, ATIFObservationResult] = {}
            if step.observation is not None:
                for res in step.observation.results:
                    if res.source_call_id is not None and res.source_call_id not in obs_by_call_id:
                        obs_by_call_id[res.source_call_id] = res

            for tc_idx, tc in enumerate(step.tool_calls or ()):
                obs_res = obs_by_call_id.get(tc.tool_call_id)
                tc_extra: Mapping[str, Any] = tc.extra or {}
                obs_extra: Mapping[str, Any] = (obs_res.extra or {}) if obs_res else {}

                # Precedence: explicit tc.extra > obs_result.extra > deterministic heuristics.
                heur_edit, heur_verify, heur_path = infer_tool_call_semantics(
                    tc.function_name, tc.arguments
                )

                schema_valid = _resolve_bool_metadata(
                    tc_extra, obs_extra, "schema_valid", fallback=True
                )
                probe_drift = _resolve_bool_metadata(
                    tc_extra, obs_extra, "probe_drift", fallback=False
                )
                error_recovered = _resolve_bool_metadata(
                    tc_extra, obs_extra, "error_recovered", fallback=True
                )
                is_mutating_edit = _resolve_bool_metadata(
                    tc_extra, obs_extra, "is_mutating_edit", fallback=heur_edit
                )
                is_verify_step = _resolve_bool_metadata(
                    tc_extra, obs_extra, "is_verify_step", fallback=heur_verify
                )

                raw_edited: Any
                if "edited_file_path" in tc_extra:
                    raw_edited = tc_extra["edited_file_path"]
                    if raw_edited is not None and not isinstance(raw_edited, str):
                        raise ATIFValidationError(
                            f"edited_file_path must be str or None, got {type(raw_edited).__name__}"
                        )
                elif "edited_file_path" in obs_extra:
                    raw_edited = obs_extra["edited_file_path"]
                    if raw_edited is not None and not isinstance(raw_edited, str):
                        raise ATIFValidationError(
                            f"edited_file_path must be str or None, got {type(raw_edited).__name__}"
                        )
                elif is_mutating_edit:
                    if heur_path is not None:
                        raw_edited = heur_path
                    else:
                        args_map, raw_arg_str = _coerce_arguments_mapping(tc.arguments)
                        raw_edited = _extract_path_from_args(args_map, raw_arg_str)
                else:
                    raw_edited = None

                raw_error_kind = tc_extra.get("error_kind", obs_extra.get("error_kind"))
                if raw_error_kind is None:
                    is_obs_err = bool(obs_extra.get("isError", obs_extra.get("is_error", False)))
                    error_kind = "tool_error" if is_obs_err else "none"
                elif isinstance(raw_error_kind, str) and raw_error_kind.strip():
                    error_kind = raw_error_kind
                else:
                    raise ATIFValidationError(
                        f"error_kind must be a non-empty string, got {raw_error_kind!r}"
                    )

                calls_out.append(
                    _PreparedToolCall(
                        call_id=f"{trial_id}:{step_idx}:{tc_idx}:{tc.tool_call_id}",
                        trial_id=trial_id,
                        step_idx=step_idx,
                        trajectory_id=eff_traj,
                        tool_name=tc.function_name,
                        args_sha256=_compute_args_sha256(tc.arguments),
                        schema_valid=schema_valid,
                        probe_drift=probe_drift,
                        error_recovered=error_recovered,
                        is_mutating_edit=is_mutating_edit,
                        edited_file_path=raw_edited,
                        is_verify_step=is_verify_step,
                        error_kind=error_kind,
                        response_ast_sha=_compute_response_ast_sha(obs_res, tc_extra),
                    )
                )

            step_idx += 1

    return root_session_id, root_trajectory_id, steps_out, calls_out


def _resolve_trial_artifacts(trial_dir: Path) -> tuple[Path, Path, Path | None]:
    result_path = trial_dir / "result.json"
    if not result_path.is_file():
        raise ATIFValidationError(f"Missing result.json in trial directory {trial_dir}")

    agent_dir = trial_dir / "agent"
    if agent_dir.is_dir():
        trajectory_path = agent_dir / "trajectory.json"
    else:
        trajectory_path = trial_dir / "trajectory.json"
    if not trajectory_path.is_file():
        raise ATIFValidationError(
            f"Missing ATIF trajectory.json in trial directory {trial_dir} "
            f"(checked {trajectory_path})"
        )

    verifier_dir = trial_dir / "verifier"
    reward_path: Path | None = None
    if verifier_dir.is_dir():
        candidate_reward = verifier_dir / "reward.json"
        if candidate_reward.is_file():
            reward_path = candidate_reward
    else:
        candidate_reward = trial_dir / "reward.json"
        if candidate_reward.is_file():
            reward_path = candidate_reward

    return result_path, trajectory_path, reward_path


def _prepare_trial(trial_dir: Path, *, fallback_run_id: str | None = None) -> _PreparedTrial:
    result_path, trajectory_path, reward_path = _resolve_trial_artifacts(trial_dir)
    trial_result, raw_result_json = load_trial_result(result_path)
    trajectory = load_atif_trajectory(trajectory_path)
    reward_payload = load_reward_file(reward_path) if reward_path is not None else None

    # Step 1: Preserve explicit result.json id / trial_name (so re-ingestion under a
    # different run_id still raises ATIFValidationError), and qualify directory-name
    # fallback by run_id to avoid cross-run PK collisions on generic task_00/ dirs.
    explicit_trial_id = (
        trial_result.id.strip()
        if isinstance(trial_result.id, str) and trial_result.id.strip()
        else (
            trial_result.trial_name.strip()
            if isinstance(trial_result.trial_name, str) and trial_result.trial_name.strip()
            else None
        )
    )
    if explicit_trial_id is not None:
        trial_id = explicit_trial_id
    else:
        dir_name = trial_dir.name.strip()
        if not dir_name:
            raise ATIFValidationError(f"Empty trial_id for trial directory {trial_dir}")
        clean_run = fallback_run_id.strip() if isinstance(fallback_run_id, str) else ""
        trial_id = f"{clean_run}:{dir_name}" if clean_run else dir_name

    task_id = trial_result.resolved_task_id()
    replicate_idx = trial_result.resolved_replicate_idx()

    session_id, trajectory_id, steps, tool_calls = _flatten_trajectories(
        trajectory, trial_id=trial_id
    )

    reward: float | None = None
    if reward_payload is not None:
        reward = reward_payload.reward
    elif trial_result.verifier_result and trial_result.verifier_result.rewards:
        reward, _ = _resolve_reward_from_mapping(trial_result.verifier_result.rewards)

    if trial_result.passed is not None:
        passed: bool | None = trial_result.passed
    elif reward_payload is not None and reward_payload.passed is not None:
        passed = reward_payload.passed
    elif reward is not None:
        passed = reward >= 1.0
    else:
        passed = None

    exception_type = (
        trial_result.exception_info.exception_type
        if trial_result.exception_info is not None
        else None
    )

    if trial_result.status is not None and trial_result.status.strip():
        status = trial_result.status.strip()
    elif exception_type is not None:
        status = "cancelled" if "cancel" in exception_type.lower() else "error"
    elif reward is not None or trial_result.verifier_result is not None:
        status = "completed"
    else:
        status = "unknown"

    agent_res = trial_result.agent_result
    final_metrics = trajectory.final_metrics

    cost_usd: float | None = None
    if agent_res is not None and agent_res.cost_usd is not None:
        cost_usd = agent_res.cost_usd
    elif final_metrics is not None and final_metrics.total_cost_usd is not None:
        cost_usd = final_metrics.total_cost_usd
    elif any(s.cost_usd is not None for s in steps):
        cost_usd = sum(s.cost_usd for s in steps if s.cost_usd is not None)

    total_tokens: int | None = None
    if agent_res is not None and (
        agent_res.n_input_tokens is not None or agent_res.n_output_tokens is not None
    ):
        total_tokens = (agent_res.n_input_tokens or 0) + (agent_res.n_output_tokens or 0)
    elif final_metrics is not None and (
        final_metrics.total_prompt_tokens is not None
        or final_metrics.total_completion_tokens is not None
    ):
        total_tokens = (final_metrics.total_prompt_tokens or 0) + (
            final_metrics.total_completion_tokens or 0
        )
    elif any(s.prompt_tokens is not None or s.completion_tokens is not None for s in steps):
        total_tokens = sum(
            (s.prompt_tokens or 0) + (s.completion_tokens or 0) for s in steps
        )

    return _PreparedTrial(
        trial_id=trial_id,
        task_id=task_id,
        replicate_idx=replicate_idx,
        session_id=session_id,
        trajectory_id=trajectory_id,
        passed=passed,
        reward=reward,
        cost_usd=cost_usd,
        total_tokens=total_tokens,
        status=status,
        exception_type=exception_type,
        raw_result_json=raw_result_json,
        steps=steps,
        tool_calls=tool_calls,
    )


def _read_job_level_metadata(job_dir: Path) -> tuple[str | None, str | None, dict[str, Any]]:
    job_meta: dict[str, Any] = {}
    default_run_id: str | None = None
    default_lock_sha: str | None = None

    for candidate_name in ("job_result.json", "result.json", "job.json", "config.json"):
        path = job_dir / candidate_name
        if not path.is_file():
            continue
        raw = _read_strict_json_file(path)
        if not isinstance(raw, dict):
            raise ATIFValidationError(
                f"Job metadata file {path} must be a JSON object, got {type(raw).__name__}"
            )
        job_meta[candidate_name] = raw
        if default_run_id is None:
            for key in ("run_id", "id", "job_name", "name"):
                val = raw.get(key)
                if isinstance(val, str) and val.strip():
                    default_run_id = val.strip()
                    break
        if default_lock_sha is None:
            val_sha = raw.get("lock_sha256")
            if isinstance(val_sha, str) and val_sha.strip():
                default_lock_sha = val_sha.strip()

    return default_run_id, default_lock_sha, job_meta


def _require_non_empty_mapping_str(mapping: Mapping[str, Any], key: str) -> str:
    raw = mapping.get(key)
    if not isinstance(raw, str) or not raw.strip():
        raise ATIFValidationError(f"Field {key!r} must be a non-empty string, got {raw!r}")
    return raw.strip()


def _require_finite_mapping_float(mapping: Mapping[str, Any], key: str) -> float:
    if key not in mapping or mapping[key] is None:
        raise ATIFValidationError(f"Missing required float field {key!r}")
    try:
        parsed = _validate_optional_finite_float(mapping[key])
    except ValueError as exc:
        raise ATIFValidationError(f"Invalid float field {key!r}: {exc}") from exc
    if parsed is None:
        raise ATIFValidationError(f"Field {key!r} cannot be None")
    return parsed


def _optional_finite_mapping_float(mapping: Mapping[str, Any], key: str) -> float | None:
    if key not in mapping or mapping[key] is None:
        return None
    try:
        return _validate_optional_finite_float(mapping[key])
    except ValueError as exc:
        raise ATIFValidationError(f"Invalid optional float field {key!r}: {exc}") from exc


def _require_non_negative_mapping_int(mapping: Mapping[str, Any], key: str) -> int:
    if key not in mapping:
        raise ATIFValidationError(f"Missing required integer field {key!r}")
    raw = mapping[key]
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ATIFValidationError(
            f"Field {key!r} must be a non-negative integer, got {raw!r}"
        )
    return raw


def _require_mapping_bool(
    mapping: Mapping[str, Any],
    key: str,
    *,
    default: bool | None = None,
) -> bool:
    if key not in mapping or mapping[key] is None:
        if default is not None:
            return default
        raise ATIFValidationError(f"Missing required boolean field {key!r}")
    raw = mapping[key]
    if not isinstance(raw, bool):
        raise ATIFValidationError(f"Field {key!r} must be bool, got {raw!r}")
    return raw


def _parse_json_column(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        loaded = json.loads(raw)
        if not isinstance(loaded, Mapping):
            raise ATIFValidationError(
                f"Expected JSON object in database column, got {type(loaded).__name__}"
            )
        return dict(loaded)
    if isinstance(raw, Mapping):
        return dict(raw)
    return None


class DuckDBTrajectoryStore:
    """6-table DuckDB trajectory store implementing ``TrajectoryStoreProtocol``."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        if db_path is None:
            resolved: Path | str = DEFAULT_DB_PATH
        else:
            resolved = db_path

        self._is_memory = str(resolved) == ":memory:"
        if self._is_memory:
            self._db_path: Path | None = None
            self._conn: duckdb.DuckDBPyConnection | None = duckdb.connect(":memory:")
        else:
            path_obj = Path(resolved)
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            self._db_path = path_obj
            self._conn = duckdb.connect(str(path_obj))

        self.ensure_schema()

    @property
    def db_path(self) -> Path | None:
        """Return the backing database path, or ``None`` for in-memory connections."""
        return self._db_path

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        """Return the active DuckDB connection, raising if the store has been closed."""
        if self._conn is None:
            raise RuntimeError("DuckDBTrajectoryStore connection is closed")
        return self._conn

    def close(self) -> None:
        """Close the underlying DuckDB connection idempotently."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> DuckDBTrajectoryStore:
        _ = self.connection
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def ensure_schema(self) -> None:
        """Idempotently create the canonical 6-table DuckDB schema and 3 indexes."""
        conn = self.connection
        for stmt in _SCHEMA_DDL_STATEMENTS:
            conn.execute(stmt)

    def table_names(self) -> list[str]:
        """Return sorted table names present in the DuckDB ``main`` schema."""
        rows = self.connection.execute(
            "SELECT table_name FROM duckdb_tables() "
            "WHERE schema_name = 'main' ORDER BY table_name ASC"
        ).fetchall()
        return [str(row[0]) for row in rows]

    def index_names(self) -> list[str]:
        """Return sorted index names present in the DuckDB ``main`` schema."""
        rows = self.connection.execute(
            "SELECT index_name FROM duckdb_indexes() "
            "WHERE schema_name = 'main' ORDER BY index_name ASC"
        ).fetchall()
        return [str(row[0]) for row in rows]

    @staticmethod
    def _upsert_prepared_trials(
        conn: duckdb.DuckDBPyConnection,
        resolved_run_id: str,
        prepared_trials: Sequence[_PreparedTrial],
    ) -> None:
        """Upsert trials, steps, and tool_calls FK-safely inside an open transaction."""
        # Step 1: Collect flattened step and tool_call rows across all trials in batch.
        all_step_rows: list[tuple[Any, ...]] = []
        all_call_rows: list[tuple[Any, ...]] = []
        for trial in prepared_trials:
            all_step_rows.extend(step.as_row() for step in trial.steps)
            all_call_rows.extend(call.as_row() for call in trial.tool_calls)

        # Step 2: Update existing trials in-place (preserving fingerprints FK) or insert new ones.
        for trial in prepared_trials:
            existing_trial = conn.execute(
                "SELECT run_id, task_id, replicate_idx FROM trials WHERE trial_id = ?",
                [trial.trial_id],
            ).fetchone()
            if existing_trial is not None:
                ex_run_id, ex_task_id, ex_rep = (
                    str(existing_trial[0]),
                    str(existing_trial[1]),
                    int(existing_trial[2]),
                )
                if (ex_run_id, ex_task_id, ex_rep) != (
                    resolved_run_id,
                    trial.task_id,
                    trial.replicate_idx,
                ):
                    raise ATIFValidationError(
                        f"Cannot re-ingest trial_id {trial.trial_id!r} with mismatched "
                        f"identity: existing={(ex_run_id, ex_task_id, ex_rep)!r}, "
                        f"new={(resolved_run_id, trial.task_id, trial.replicate_idx)!r}"
                    )
                conn.execute(
                    "UPDATE trials SET session_id = ?, trajectory_id = ?, passed = ?, "
                    "reward = ?, cost_usd = ?, total_tokens = ?, status = ?, "
                    "exception_type = ?, raw_result_json = ? WHERE trial_id = ?",
                    [
                        trial.session_id,
                        trial.trajectory_id,
                        trial.passed,
                        trial.reward,
                        trial.cost_usd,
                        trial.total_tokens,
                        trial.status,
                        trial.exception_type,
                        trial.raw_result_json,
                        trial.trial_id,
                    ],
                )
                conn.execute("DELETE FROM tool_calls WHERE trial_id = ?", [trial.trial_id])
                conn.execute("DELETE FROM steps WHERE trial_id = ?", [trial.trial_id])
            else:
                conn.execute(
                    "INSERT INTO trials (trial_id, run_id, task_id, replicate_idx, "
                    "session_id, trajectory_id, passed, reward, cost_usd, total_tokens, "
                    "status, exception_type, raw_result_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        trial.trial_id,
                        resolved_run_id,
                        trial.task_id,
                        trial.replicate_idx,
                        trial.session_id,
                        trial.trajectory_id,
                        trial.passed,
                        trial.reward,
                        trial.cost_usd,
                        trial.total_tokens,
                        trial.status,
                        trial.exception_type,
                        trial.raw_result_json,
                    ],
                )

        # Step 3: Bulk insert child step and tool_call rows when non-empty.
        if all_step_rows:
            conn.executemany(
                "INSERT INTO steps (trial_id, step_idx, session_id, trajectory_id, source, "
                "tool_name, prompt_tokens, completion_tokens, cached_tokens, thinking_tokens, "
                "cost_usd, prefix_sha256, has_reasoning, compaction_event) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                all_step_rows,
            )

        if all_call_rows:
            conn.executemany(
                "INSERT INTO tool_calls (call_id, trial_id, step_idx, trajectory_id, "
                "tool_name, args_sha256, schema_valid, probe_drift, error_recovered, "
                "is_mutating_edit, edited_file_path, is_verify_step, error_kind, "
                "response_ast_sha) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                all_call_rows,
            )

    def ingest_job_dir(
        self,
        job_dir: Path,
        *,
        run_id: str | None = None,
        lock_sha256: str | None = None,
        anchor_tag: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> int:
        """Load all trials from a Harbor ``jobs/<job-name>/`` directory atomically."""
        conn = self.connection
        if not job_dir.exists():
            raise FileNotFoundError(f"Job directory does not exist: {job_dir}")
        if not job_dir.is_dir():
            raise NotADirectoryError(f"Job path is not a directory: {job_dir}")

        job_default_run_id, job_default_lock_sha, job_meta = _read_job_level_metadata(job_dir)
        resolved_run_id = (
            run_id.strip()
            if run_id is not None and run_id.strip()
            else (job_default_run_id or job_dir.resolve().name)
        )
        if not resolved_run_id:
            raise ATIFValidationError(f"Could not resolve non-empty run_id for {job_dir}")

        resolved_lock_sha = (
            lock_sha256 if lock_sha256 is not None else (job_default_lock_sha or "")
        )

        merged_metadata: dict[str, Any] = dict(job_meta)
        if metadata is not None:
            _validate_json_value_finite(dict(metadata), path="$.metadata")
            merged_metadata["user_metadata"] = dict(metadata)
        metadata_json_str: str | None = (
            json.dumps(merged_metadata, ensure_ascii=False, allow_nan=False)
            if merged_metadata
            else None
        )

        trial_dirs = [
            entry
            for entry in sorted(job_dir.iterdir(), key=lambda p: p.name)
            if entry.is_dir() and not entry.name.startswith(".") and entry.name != "__pycache__"
        ]
        if not trial_dirs:
            raise ATIFValidationError(f"No trial subdirectories found in {job_dir}")

        prepared_trials: list[_PreparedTrial] = []
        seen_trial_ids: set[str] = set()
        for trial_dir in trial_dirs:
            prepared = _prepare_trial(trial_dir, fallback_run_id=resolved_run_id)
            if prepared.trial_id in seen_trial_ids:
                raise ATIFValidationError(
                    f"Duplicate trial_id {prepared.trial_id!r} inside job directory {job_dir}"
                )
            seen_trial_ids.add(prepared.trial_id)
            prepared_trials.append(prepared)

        conn.begin()
        try:
            existing_run = conn.execute(
                "SELECT 1 FROM runs WHERE run_id = ?",
                [resolved_run_id],
            ).fetchone()
            if existing_run is not None:
                conn.execute(
                    "UPDATE runs SET lock_sha256 = ?, anchor_tag = ?, job_dir = ?, "
                    "metadata_json = ? WHERE run_id = ?",
                    [
                        resolved_lock_sha,
                        anchor_tag,
                        str(job_dir),
                        metadata_json_str,
                        resolved_run_id,
                    ],
                )
            else:
                conn.execute(
                    "INSERT INTO runs (run_id, lock_sha256, anchor_tag, job_dir, metadata_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [
                        resolved_run_id,
                        resolved_lock_sha,
                        anchor_tag,
                        str(job_dir),
                        metadata_json_str,
                    ],
                )

            self._upsert_prepared_trials(conn, resolved_run_id, prepared_trials)
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        return len(prepared_trials)

    def ingest_trial_dir(
        self,
        run_id: str,
        task_id: str,
        trial_dir: Path,
        *,
        allow_incomplete: bool = False,
        lock_sha256: str = "",
        anchor_tag: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> StoredTrial | None:
        """Incrementally ingest a single Harbor trial directory into DuckDB.

        When ``allow_incomplete=True``, missing ``trial_dir``, ``result.json``, or
        ``trajectory.json`` returns ``None`` with zero database writes so cancelled
        or in-flight trials do not abort live evaluation. Existing but corrupt or
        schema-invalid JSON artifacts always raise ``ATIFValidationError``.
        """
        conn = self.connection

        # Step 1: Validate caller identity parameters and optional run metadata.
        resolved_run_id = run_id.strip()
        resolved_task_id = task_id.strip()
        if not resolved_run_id:
            raise ATIFValidationError("run_id must be a non-empty string")
        if not resolved_task_id:
            raise ATIFValidationError("task_id must be a non-empty string")

        metadata_json_str: str | None = None
        if metadata is not None:
            meta_dict = dict(metadata)
            _validate_json_value_finite(meta_dict, path="$.metadata")
            metadata_json_str = json.dumps(meta_dict, ensure_ascii=False, allow_nan=False)

        # Step 2: Check directory and required artifact presence before parsing.
        if not trial_dir.exists():
            if allow_incomplete:
                return None
            raise FileNotFoundError(f"Trial directory does not exist: {trial_dir}")
        if not trial_dir.is_dir():
            raise NotADirectoryError(f"Trial path is not a directory: {trial_dir}")

        result_path = trial_dir / "result.json"
        agent_dir = trial_dir / "agent"
        trajectory_path = (
            agent_dir / "trajectory.json" if agent_dir.is_dir() else trial_dir / "trajectory.json"
        )
        verifier_dir = trial_dir / "verifier"
        reward_path = (
            verifier_dir / "reward.json" if verifier_dir.is_dir() else trial_dir / "reward.json"
        )
        if not result_path.is_file() or not trajectory_path.is_file():
            if allow_incomplete:
                if result_path.is_file():
                    _ = load_trial_result(result_path)
                if trajectory_path.is_file():
                    _ = load_atif_trajectory(trajectory_path)
                if reward_path.is_file():
                    _ = load_reward_file(reward_path)
                return None
            _ = _resolve_trial_artifacts(trial_dir)

        # Step 3: Parse and strictly validate ATIF trajectory, TrialResult, and optional reward.
        prepared = _prepare_trial(trial_dir, fallback_run_id=resolved_run_id)
        if prepared.task_id != resolved_task_id:
            raise ATIFValidationError(
                f"Trial task_id mismatch for {trial_dir}: expected {resolved_task_id!r}, "
                f"got {prepared.task_id!r}"
            )

        # Step 4: Ensure parent runs row exists without clobbering existing metadata, then upsert.
        conn.begin()
        try:
            existing_run = conn.execute(
                "SELECT lock_sha256, anchor_tag, metadata_json FROM runs WHERE run_id = ?",
                [resolved_run_id],
            ).fetchone()
            if existing_run is None:
                conn.execute(
                    "INSERT INTO runs (run_id, lock_sha256, anchor_tag, job_dir, metadata_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [
                        resolved_run_id,
                        lock_sha256,
                        anchor_tag,
                        str(trial_dir.parent),
                        metadata_json_str,
                    ],
                )
            else:
                ex_lock = str(existing_run[0])
                ex_anchor = str(existing_run[1]) if existing_run[1] is not None else None
                ex_meta = existing_run[2]
                if (
                    lock_sha256.strip()
                    and ex_lock.strip()
                    and lock_sha256.strip() != ex_lock.strip()
                ):
                    raise ATIFValidationError(
                        f"Cannot ingest trial into run {resolved_run_id!r} with conflicting "
                        f"lock_sha256: existing={ex_lock!r}, new={lock_sha256!r}"
                    )
                new_lock = lock_sha256 if lock_sha256.strip() else ex_lock
                new_anchor = anchor_tag if anchor_tag is not None else ex_anchor
                new_meta = metadata_json_str if metadata_json_str is not None else ex_meta
                if (new_lock, new_anchor, new_meta) != (ex_lock, ex_anchor, ex_meta):
                    conn.execute(
                        "UPDATE runs SET lock_sha256 = ?, anchor_tag = ?, metadata_json = ? "
                        "WHERE run_id = ?",
                        [new_lock, new_anchor, new_meta, resolved_run_id],
                    )

            self._upsert_prepared_trials(conn, resolved_run_id, [prepared])
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        # Step 5: Return normalized StoredTrial record with parsed result JSON.
        return StoredTrial(
            trial_id=prepared.trial_id,
            run_id=resolved_run_id,
            task_id=prepared.task_id,
            replicate_idx=prepared.replicate_idx,
            session_id=prepared.session_id,
            trajectory_id=prepared.trajectory_id,
            passed=prepared.passed,
            reward=prepared.reward,
            cost_usd=prepared.cost_usd,
            total_tokens=prepared.total_tokens,
            status=prepared.status,
            exception_type=prepared.exception_type,
            raw_result_json=_parse_json_column(prepared.raw_result_json),
        )

    def save_fingerprint(self, fp: Mapping[str, Any]) -> None:
        """Validate and atomically upsert a 20-column row into ``fingerprints``."""
        conn = self.connection

        # Step 1: Validate all scalar & FK columns against the canonical fingerprints DDL.
        trial_id = _require_non_empty_mapping_str(fp, "trial_id")
        run_id = _require_non_empty_mapping_str(fp, "run_id")
        task_id = _require_non_empty_mapping_str(fp, "task_id")
        reward = _optional_finite_mapping_float(fp, "reward")
        semaplc_unverified_exit = _require_mapping_bool(fp, "semaplc_unverified_exit")
        blind_retry_count = _require_non_negative_mapping_int(fp, "blind_retry_count")
        file_thrash_entropy = _require_finite_mapping_float(fp, "file_thrash_entropy")
        unverified_edit_ratio = _require_finite_mapping_float(fp, "unverified_edit_ratio")
        schema_violation_rate = _require_finite_mapping_float(fp, "schema_violation_rate")
        silent_tool_response_drift = _require_finite_mapping_float(
            fp, "silent_tool_response_drift"
        )
        tool_error_recovery_rate = _require_finite_mapping_float(fp, "tool_error_recovery_rate")
        prompt_cache_hit_ratio = _require_finite_mapping_float(fp, "prompt_cache_hit_ratio")
        thinking_token_retention_slope = _require_finite_mapping_float(
            fp, "thinking_token_retention_slope"
        )
        context_growth_rate = _require_finite_mapping_float(fp, "context_growth_rate")
        tokens_per_verified_step = _require_finite_mapping_float(fp, "tokens_per_verified_step")
        redundant_read_ratio = _require_finite_mapping_float(fp, "redundant_read_ratio")
        compaction_cliff_count = _require_non_negative_mapping_int(fp, "compaction_cliff_count")
        hard_boundary_violations = _require_non_negative_mapping_int(
            fp, "hard_boundary_violations"
        )
        crr = _require_finite_mapping_float(fp, "crr")

        # Step 2: Validate/serialize fingerprint_json with strict finite-number enforcement.
        raw_fp_json = fp.get("fingerprint_json")
        fp_payload: dict[str, Any]
        if raw_fp_json is None:
            fp_payload = {k: v for k, v in fp.items() if k != "fingerprint_json"}
        elif isinstance(raw_fp_json, str):
            parsed = _parse_strict_json_text(raw_fp_json, source="fingerprint_json")
            if not isinstance(parsed, Mapping):
                raise ATIFValidationError(
                    f"fingerprint_json must decode to a JSON object, got {type(parsed).__name__}"
                )
            fp_payload = dict(parsed)
        elif isinstance(raw_fp_json, Mapping):
            fp_payload = dict(raw_fp_json)
        else:
            raise ATIFValidationError(
                f"fingerprint_json must be str, Mapping, or None, got {type(raw_fp_json).__name__}"
            )

        try:
            _validate_json_value_finite(fp_payload, path="$.fingerprint_json")
            fp_json_str = json.dumps(fp_payload, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ATIFValidationError(f"Invalid fingerprint_json payload: {exc}") from exc

        # Step 3: Verify trial FK identity and upsert in-place inside transaction.
        conn.begin()
        try:
            trial_row = conn.execute(
                "SELECT run_id, task_id FROM trials WHERE trial_id = ?",
                [trial_id],
            ).fetchone()
            if trial_row is None:
                raise ATIFValidationError(
                    f"Cannot save fingerprint for unknown trial_id {trial_id!r}"
                )
            ex_run_id, ex_task_id = str(trial_row[0]), str(trial_row[1])
            if (ex_run_id, ex_task_id) != (run_id, task_id):
                raise ATIFValidationError(
                    f"Fingerprint identity mismatch for trial_id {trial_id!r}: "
                    f"expected {(ex_run_id, ex_task_id)!r}, got {(run_id, task_id)!r}"
                )

            conn.execute(
                "INSERT INTO fingerprints ("
                "trial_id, run_id, task_id, reward, semaplc_unverified_exit, "
                "blind_retry_count, file_thrash_entropy, unverified_edit_ratio, "
                "schema_violation_rate, silent_tool_response_drift, "
                "tool_error_recovery_rate, prompt_cache_hit_ratio, "
                "thinking_token_retention_slope, context_growth_rate, "
                "tokens_per_verified_step, redundant_read_ratio, "
                "compaction_cliff_count, hard_boundary_violations, crr, fingerprint_json"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (trial_id) DO UPDATE SET "
                "run_id = EXCLUDED.run_id, "
                "task_id = EXCLUDED.task_id, "
                "reward = EXCLUDED.reward, "
                "semaplc_unverified_exit = EXCLUDED.semaplc_unverified_exit, "
                "blind_retry_count = EXCLUDED.blind_retry_count, "
                "file_thrash_entropy = EXCLUDED.file_thrash_entropy, "
                "unverified_edit_ratio = EXCLUDED.unverified_edit_ratio, "
                "schema_violation_rate = EXCLUDED.schema_violation_rate, "
                "silent_tool_response_drift = EXCLUDED.silent_tool_response_drift, "
                "tool_error_recovery_rate = EXCLUDED.tool_error_recovery_rate, "
                "prompt_cache_hit_ratio = EXCLUDED.prompt_cache_hit_ratio, "
                "thinking_token_retention_slope = EXCLUDED.thinking_token_retention_slope, "
                "context_growth_rate = EXCLUDED.context_growth_rate, "
                "tokens_per_verified_step = EXCLUDED.tokens_per_verified_step, "
                "redundant_read_ratio = EXCLUDED.redundant_read_ratio, "
                "compaction_cliff_count = EXCLUDED.compaction_cliff_count, "
                "hard_boundary_violations = EXCLUDED.hard_boundary_violations, "
                "crr = EXCLUDED.crr, "
                "fingerprint_json = EXCLUDED.fingerprint_json",
                [
                    trial_id,
                    run_id,
                    task_id,
                    reward,
                    semaplc_unverified_exit,
                    blind_retry_count,
                    file_thrash_entropy,
                    unverified_edit_ratio,
                    schema_violation_rate,
                    silent_tool_response_drift,
                    tool_error_recovery_rate,
                    prompt_cache_hit_ratio,
                    thinking_token_retention_slope,
                    context_growth_rate,
                    tokens_per_verified_step,
                    redundant_read_ratio,
                    compaction_cliff_count,
                    hard_boundary_violations,
                    crr,
                    fp_json_str,
                ],
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    @staticmethod
    def _row_to_fingerprint_dict(row: tuple[Any, ...]) -> dict[str, Any]:
        parsed_json = _parse_json_column(row[19])
        return {
            "trial_id": str(row[0]),
            "run_id": str(row[1]),
            "task_id": str(row[2]),
            "reward": float(row[3]) if row[3] is not None else None,
            "semaplc_unverified_exit": bool(row[4]),
            "blind_retry_count": int(row[5]),
            "file_thrash_entropy": float(row[6]),
            "unverified_edit_ratio": float(row[7]),
            "schema_violation_rate": float(row[8]),
            "silent_tool_response_drift": float(row[9]),
            "tool_error_recovery_rate": float(row[10]),
            "prompt_cache_hit_ratio": float(row[11]),
            "thinking_token_retention_slope": float(row[12]),
            "context_growth_rate": float(row[13]),
            "tokens_per_verified_step": float(row[14]),
            "redundant_read_ratio": float(row[15]),
            "compaction_cliff_count": int(row[16]),
            "hard_boundary_violations": int(row[17]),
            "crr": float(row[18]),
            "fingerprint_json": parsed_json if parsed_json is not None else {},
        }

    def get_fingerprint(self, trial_id: str) -> dict[str, Any] | None:
        """Fetch a single persisted fingerprint row by ``trial_id``, or ``None`` if absent."""
        row = self.connection.execute(
            "SELECT trial_id, run_id, task_id, reward, semaplc_unverified_exit, "
            "blind_retry_count, file_thrash_entropy, unverified_edit_ratio, "
            "schema_violation_rate, silent_tool_response_drift, tool_error_recovery_rate, "
            "prompt_cache_hit_ratio, thinking_token_retention_slope, context_growth_rate, "
            "tokens_per_verified_step, redundant_read_ratio, compaction_cliff_count, "
            "hard_boundary_violations, crr, fingerprint_json "
            "FROM fingerprints WHERE trial_id = ?",
            [trial_id],
        ).fetchone()
        if row is None:
            return None
        return self._row_to_fingerprint_dict(row)

    def list_fingerprints(self, run_id: str) -> list[dict[str, Any]]:
        """List all persisted fingerprints for ``run_id`` ordered by ``(task_id, trial_id)``."""
        rows = self.connection.execute(
            "SELECT trial_id, run_id, task_id, reward, semaplc_unverified_exit, "
            "blind_retry_count, file_thrash_entropy, unverified_edit_ratio, "
            "schema_violation_rate, silent_tool_response_drift, tool_error_recovery_rate, "
            "prompt_cache_hit_ratio, thinking_token_retention_slope, context_growth_rate, "
            "tokens_per_verified_step, redundant_read_ratio, compaction_cliff_count, "
            "hard_boundary_violations, crr, fingerprint_json "
            "FROM fingerprints WHERE run_id = ? ORDER BY task_id ASC, trial_id ASC",
            [run_id],
        ).fetchall()
        return [self._row_to_fingerprint_dict(row) for row in rows]

    def save_eprocess_trace(self, trace: Mapping[str, Any]) -> None:
        """Validate and atomically upsert a 13-column row into ``eprocess_traces``."""
        conn = self.connection

        gate_run_id = _require_non_empty_mapping_str(trace, "gate_run_id")
        pair_idx = _require_non_negative_mapping_int(trace, "pair_idx")
        task_id = _require_non_empty_mapping_str(trace, "task_id")
        e_pass_main = _require_finite_mapping_float(trace, "e_pass_main")
        e_cost_main = _require_finite_mapping_float(trace, "e_cost_main")
        e_crr_main = _require_finite_mapping_float(trace, "e_crr_main")
        e_comp_main = _require_finite_mapping_float(trace, "e_comp_main")
        e_pass_anchor = _require_finite_mapping_float(trace, "e_pass_anchor")
        e_cost_anchor = _require_finite_mapping_float(trace, "e_cost_anchor")
        e_crr_anchor = _require_finite_mapping_float(trace, "e_crr_anchor")
        e_comp_anchor = _require_finite_mapping_float(trace, "e_comp_anchor")
        e_dual = _require_finite_mapping_float(trace, "e_dual")
        stopped_early = _require_mapping_bool(trace, "stopped_early", default=False)

        conn.begin()
        try:
            conn.execute(
                "INSERT INTO eprocess_traces ("
                "gate_run_id, pair_idx, task_id, "
                "e_pass_main, e_cost_main, e_crr_main, e_comp_main, "
                "e_pass_anchor, e_cost_anchor, e_crr_anchor, e_comp_anchor, "
                "e_dual, stopped_early"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (gate_run_id, pair_idx) DO UPDATE SET "
                "task_id = EXCLUDED.task_id, "
                "e_pass_main = EXCLUDED.e_pass_main, "
                "e_cost_main = EXCLUDED.e_cost_main, "
                "e_crr_main = EXCLUDED.e_crr_main, "
                "e_comp_main = EXCLUDED.e_comp_main, "
                "e_pass_anchor = EXCLUDED.e_pass_anchor, "
                "e_cost_anchor = EXCLUDED.e_cost_anchor, "
                "e_crr_anchor = EXCLUDED.e_crr_anchor, "
                "e_comp_anchor = EXCLUDED.e_comp_anchor, "
                "e_dual = EXCLUDED.e_dual, "
                "stopped_early = EXCLUDED.stopped_early",
                [
                    gate_run_id,
                    pair_idx,
                    task_id,
                    e_pass_main,
                    e_cost_main,
                    e_crr_main,
                    e_comp_main,
                    e_pass_anchor,
                    e_cost_anchor,
                    e_crr_anchor,
                    e_comp_anchor,
                    e_dual,
                    stopped_early,
                ],
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def list_eprocess_traces(self, gate_run_id: str) -> list[dict[str, Any]]:
        """List all persisted e-process trace points for ``gate_run_id`` ordered by ``pair_idx``."""
        rows = self.connection.execute(
            "SELECT gate_run_id, pair_idx, task_id, "
            "e_pass_main, e_cost_main, e_crr_main, e_comp_main, "
            "e_pass_anchor, e_cost_anchor, e_crr_anchor, e_comp_anchor, "
            "e_dual, stopped_early "
            "FROM eprocess_traces WHERE gate_run_id = ? ORDER BY pair_idx ASC",
            [gate_run_id],
        ).fetchall()
        return [
            {
                "gate_run_id": str(row[0]),
                "pair_idx": int(row[1]),
                "task_id": str(row[2]),
                "e_pass_main": float(row[3]),
                "e_cost_main": float(row[4]),
                "e_crr_main": float(row[5]),
                "e_comp_main": float(row[6]),
                "e_pass_anchor": float(row[7]),
                "e_cost_anchor": float(row[8]),
                "e_crr_anchor": float(row[9]),
                "e_comp_anchor": float(row[10]),
                "e_dual": float(row[11]),
                "stopped_early": bool(row[12]),
            }
            for row in rows
        ]

    def list_task_ids(self, run_id: str) -> list[str]:
        """List deterministic task IDs recorded under a given run ID."""
        rows = self.connection.execute(
            "SELECT DISTINCT task_id FROM trials WHERE run_id = ? ORDER BY task_id ASC",
            [run_id],
        ).fetchall()
        return [str(row[0]) for row in rows]

    def list_run_ids(self) -> list[str]:
        """Return all stored ``run_id`` values ordered deterministically."""
        rows = self.connection.execute(
            "SELECT run_id FROM runs ORDER BY run_id ASC"
        ).fetchall()
        return [str(row[0]) for row in rows]

    def list_gate_run_ids(self) -> list[str]:
        """Return all distinct ``gate_run_id`` values recorded in traces or run metadata."""
        seen: set[str] = set()
        trace_rows = self.connection.execute(
            "SELECT DISTINCT gate_run_id FROM eprocess_traces ORDER BY gate_run_id ASC"
        ).fetchall()
        for row in trace_rows:
            gid = str(row[0]).strip()
            if gid:
                seen.add(gid)

        meta_rows = self.connection.execute(
            "SELECT metadata_json FROM runs WHERE metadata_json IS NOT NULL"
        ).fetchall()
        for row in meta_rows:
            meta = _parse_json_column(row[0])
            if not isinstance(meta, Mapping):
                continue
            raw_gid = meta.get("gate_run_id")
            if isinstance(raw_gid, str) and raw_gid.strip():
                seen.add(raw_gid.strip())
            raw_gids = meta.get("gate_run_ids")
            if isinstance(raw_gids, Sequence) and not isinstance(raw_gids, (str, bytes)):
                for item in raw_gids:
                    if isinstance(item, str) and item.strip():
                        seen.add(item.strip())
            raw_gate_runs = meta.get("gate_runs")
            if isinstance(raw_gate_runs, Mapping):
                for key in raw_gate_runs:
                    if isinstance(key, str) and key.strip():
                        seen.add(key.strip())

        return sorted(seen)

    def get_run(self, run_id: str) -> StoredRun | None:
        """Fetch a single ``runs`` record by ``run_id``, or ``None`` if absent."""
        row = self.connection.execute(
            "SELECT run_id, lock_sha256, anchor_tag, job_dir, created_at, metadata_json "
            "FROM runs WHERE run_id = ?",
            [run_id],
        ).fetchone()
        if row is None:
            return None
        return StoredRun(
            run_id=str(row[0]),
            lock_sha256=str(row[1]),
            anchor_tag=str(row[2]) if row[2] is not None else None,
            job_dir=str(row[3]),
            created_at=row[4],
            metadata_json=_parse_json_column(row[5]),
        )

    def list_trials(self, run_id: str) -> list[StoredTrial]:
        """Return all ``trials`` rows for ``run_id`` ordered by task and replicate."""
        rows = self.connection.execute(
            "SELECT trial_id, run_id, task_id, replicate_idx, session_id, trajectory_id, "
            "passed, reward, cost_usd, total_tokens, status, exception_type, raw_result_json "
            "FROM trials WHERE run_id = ? "
            "ORDER BY task_id ASC, replicate_idx ASC, trial_id ASC",
            [run_id],
        ).fetchall()
        return [
            StoredTrial(
                trial_id=str(row[0]),
                run_id=str(row[1]),
                task_id=str(row[2]),
                replicate_idx=int(row[3]),
                session_id=str(row[4]),
                trajectory_id=str(row[5]),
                passed=bool(row[6]) if row[6] is not None else None,
                reward=float(row[7]) if row[7] is not None else None,
                cost_usd=float(row[8]) if row[8] is not None else None,
                total_tokens=int(row[9]) if row[9] is not None else None,
                status=str(row[10]),
                exception_type=str(row[11]) if row[11] is not None else None,
                raw_result_json=_parse_json_column(row[12]),
            )
            for row in rows
        ]

    def get_trial_steps(self, trial_id: str) -> list[StoredStep]:
        """Return all flattened ``steps`` rows for ``trial_id`` ordered by ``step_idx``."""
        rows = self.connection.execute(
            "SELECT trial_id, step_idx, session_id, trajectory_id, source, tool_name, "
            "prompt_tokens, completion_tokens, cached_tokens, thinking_tokens, cost_usd, "
            "prefix_sha256, has_reasoning, compaction_event "
            "FROM steps WHERE trial_id = ? ORDER BY step_idx ASC",
            [trial_id],
        ).fetchall()
        return [
            StoredStep(
                trial_id=str(row[0]),
                step_idx=int(row[1]),
                session_id=str(row[2]),
                trajectory_id=str(row[3]),
                source=str(row[4]),
                tool_name=str(row[5]) if row[5] is not None else None,
                prompt_tokens=int(row[6]) if row[6] is not None else None,
                completion_tokens=int(row[7]) if row[7] is not None else None,
                cached_tokens=int(row[8]) if row[8] is not None else None,
                thinking_tokens=int(row[9]) if row[9] is not None else None,
                cost_usd=float(row[10]) if row[10] is not None else None,
                prefix_sha256=str(row[11]) if row[11] is not None else None,
                has_reasoning=bool(row[12]) if row[12] is not None else None,
                compaction_event=bool(row[13]),
            )
            for row in rows
        ]

    def get_trial_tool_calls(self, trial_id: str) -> list[StoredToolCall]:
        """Return all ``tool_calls`` rows for ``trial_id`` ordered by ``step_idx, call_id``."""
        rows = self.connection.execute(
            "SELECT call_id, trial_id, step_idx, trajectory_id, tool_name, args_sha256, "
            "schema_valid, probe_drift, error_recovered, is_mutating_edit, edited_file_path, "
            "is_verify_step, error_kind, response_ast_sha "
            "FROM tool_calls WHERE trial_id = ? ORDER BY step_idx ASC, call_id ASC",
            [trial_id],
        ).fetchall()
        return [
            StoredToolCall(
                call_id=str(row[0]),
                trial_id=str(row[1]),
                step_idx=int(row[2]),
                trajectory_id=str(row[3]),
                tool_name=str(row[4]),
                args_sha256=str(row[5]) if row[5] is not None else None,
                schema_valid=bool(row[6]),
                probe_drift=bool(row[7]),
                error_recovered=bool(row[8]),
                is_mutating_edit=bool(row[9]),
                edited_file_path=str(row[10]) if row[10] is not None else None,
                is_verify_step=bool(row[11]),
                error_kind=str(row[12]),
                response_ast_sha=str(row[13]) if row[13] is not None else None,
            )
            for row in rows
        ]
