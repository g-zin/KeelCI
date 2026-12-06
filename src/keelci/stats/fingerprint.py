"""6-Axis zero-judge behavioral fingerprint engine and thread-scoped ConstraintRot FSA."""

from __future__ import annotations

import json
import math
import posixpath
import re
import shlex
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import Field, field_validator

from keelci.core.atif import (
    _PYTHON_BIN_RE,
    _SHELL_RUNNER_VALUE_FLAGS,
    _SHELL_TOOLS,
    _VERIFY_PY_MODULES,
    ATIFContentPart,
    ATIFTrajectory,
    DuckDBTrajectoryStore,
    StoredStep,
    StoredToolCall,
    StoredTrial,
    _is_verify_python_inline_or_script,
    _normalize_tool_name,
    _unwrap_shell_tokens,
    infer_tool_call_semantics,
    is_read_tool,
)
from keelci.manifest.constraints import (
    ConstraintRule,
    ConstraintsConfig,
    ConstraintTier,
)
from keelci.manifest.schema import StrictModel

_PATH_ARG_KEYS: frozenset[str] = frozenset(
    {
        "path",
        "file_path",
        "target_file",
        "file",
        "filepath",
        "edited_file_path",
        "filename",
        "target_path",
        "notebook_path",
    }
)
_SHELL_CMD_ARG_KEYS: tuple[str, ...] = (
    "command",
    "cmd",
    "script",
    "bash_command",
    "shell_command",
    "input",
)
_GENERIC_ARG_KEYS: frozenset[str] = (
    _PATH_ARG_KEYS
    | frozenset(_SHELL_CMD_ARG_KEYS)
    | frozenset(
        {
            "args",
            "arguments",
            "query",
            "sql_query",
            "sql",
            "url",
            "uri",
            "pattern",
            "regex",
            "content",
            "text",
            "body",
            "code",
            "patch",
            "diff",
        }
    )
)
_GENERIC_VERIFY_HINTS: frozenset[str] = frozenset(
    {
        "verify",
        "test",
        "tests",
        "check",
        "checks",
        "test_suite",
        "test_runner",
        "verify_step",
        "verify_tests",
        "verify_test",
        "verify_build",
        "unit_test",
        "unit_tests",
    }
)
_LINT_VERIFY_HINTS: frozenset[str] = frozenset(
    {
        "lint",
        "linter",
        "ruff",
        "flake8",
        "pylint",
        "eslint",
        "clippy",
        "check_lint",
        "check_style",
        "check_format",
    }
)
_TYPECHECK_VERIFY_HINTS: frozenset[str] = frozenset(
    {"typecheck", "type_check", "check_types", "mypy", "pyright", "tsc"}
)
_TEST_TOOL_HINTS: frozenset[str] = frozenset(
    {
        "pytest",
        "unittest",
        "test",
        "tests",
        "vitest",
        "jest",
        "mocha",
        "rspec",
        "ctest",
        "cargo_test",
        "go_test",
        "npm_test",
    }
)
_EXPLICIT_VERIFY_PRECONDITION_NAMES: frozenset[str] = frozenset(
    {
        "verify",
        "run_verify",
        "verify_tests",
        "verify_test",
        "verify_build",
        "test",
        "tests",
        "run_test",
        "run_tests",
        "unit_test",
        "unit_tests",
        "run_unit_test",
        "run_unit_tests",
        "test_suite",
        "run_test_suite",
        "test_runner",
        "verify_step",
        "check",
        "checks",
        "pytest",
        "run_pytest",
        "unittest",
        "run_unittest",
        "lint",
        "linter",
        "run_lint",
        "run_linter",
        "ruff",
        "run_ruff",
        "mypy",
        "run_mypy",
        "pyright",
        "run_pyright",
        "typecheck",
        "type_check",
        "run_typecheck",
        "check_types",
        "check_lint",
        "check_style",
        "check_format",
        "clippy",
        "run_clippy",
        "flake8",
        "pylint",
        "vitest",
        "jest",
        "mocha",
        "rspec",
        "ctest",
        "tsc",
        "cargo_test",
        "cargo_check",
        "cargo_clippy",
        "go_test",
        "npm_test",
    }
)
_UNAMBIGUOUS_VERIFY_TOKENS: frozenset[str] = frozenset(
    {
        "pytest",
        "unittest",
        "lint",
        "linter",
        "ruff",
        "mypy",
        "pyright",
        "typecheck",
        "clippy",
        "flake8",
        "pylint",
        "vitest",
        "jest",
        "mocha",
        "rspec",
        "ctest",
    }
)
_SHELL_TOOL_NAMES: frozenset[str] = _SHELL_TOOLS
_NESTED_SHELL_BINS: frozenset[str] = frozenset({"bash", "sh", "zsh", "dash"})
_GIT_GLOBAL_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-C",
        "-c",
        "--git-dir",
        "--work-tree",
        "--namespace",
        "--super-prefix",
        "--exec-path",
        "--config-env",
        "--list-cmds",
    }
)
_MAX_NESTED_SHELL_DEPTH = 16
_MAX_COMPOUND_NEST_DEPTH = 16
_HEREDOC_START_RE = re.compile(
    r"(?<!<)<<(?!<)(-?)\s*(?:\$?'([^'\n]+)'|\$?\"([^\"\n]+)\"|\\?([A-Za-z0-9_-]+))"
)
_REDIR_ONLY_RE = re.compile(
    r"^(?:\s*(?:"
    r"(?:\d+(?:>&|<&)\s*(?:\d+|-)|(?:>&|<&)\s*(?:\d+|-|[^\s;&|<>&][^\s;&|<>]*))"
    r"|(?:(?:\d+|&)?(?:>>?|>[|]|<<<|<>|<))\s*[^\s;&|<>&][^\s;&|<>]*"
    r"))+\s*$"
)
_STDOUT_STDERR_FILE_REDIR_RE = re.compile(
    r"(?:(?:^|[^0-9&<>]|[<>]&[ \t]*(?:[0-9]+|-))(?P<op>>&)"
    r"|(?:^|[\s;&|()]|[<>]&[ \t]*(?:[0-9]+|-))(?P<op1>[0-9]+>&)"
    r"|(?:[^\s;&|(0-9&-]|(?<![<>]&)-)[0-9]+(?P<op2>>&))"
    r"[ \t]*(?P<target>(?:[0-9]+|-)(?=[0-9]*(?:[<>]|&>>?))|[^\s;&|<>&][^\s;&|<>]*)"
)
_FILE_REDIR_OP_RE = re.compile(
    r"(?:(?:^|[^0-9&<>]|[<>]&[ \t]*(?:[0-9]+|-))(?P<op0>>>?|>[|]|<>)"
    r"|(?:^|[\s;&|()]|[<>]&[ \t]*(?:[0-9]+|-))"
    r"(?P<op1>(?:(?!0*2(?![0-9]))[0-9]+(?:>>?|>[|])|[0-9]+<>))"
    r"|(?:[^\s;&|(0-9&-]|(?<![<>]&)-)[0-9]+(?P<op2>>>?|>[|]|<>)"
    r"|(?<![<>&])(?P<op3>&>>?))[ \t]*(?P<target>[^\s;&|<>&][^\s;&|<>]*)"
)
_LEADING_REDIR_OP_ONLY_RE = re.compile(
    r"^(?:[0-9]*(?:<<<|<<|<>|<&|<|>>|>[|]|>&|>)|&>>?)$"
)
_LEADING_REDIR_ATTACHED_RE = re.compile(
    r"^(?P<op>[0-9]*(?:<<<|<<|<>|<&|<|>>|>[|]|>&|>)|&>>?)(?P<target>.+)$"
)
_FD_DUP_GLUED_TARGET_RE = re.compile(r"(?:[0-9]+|-)(?=[0-9]*(?:[<>]|&>>?))")
_COMPACTION_MIN_PREV_TOKENS = 8000
_COMPACTION_DROP_THRESHOLD = -0.25


def _reject_bool_int(value: Any) -> Any:
    """Reject boolean values passed to integer fields before Pydantic coercion."""
    if isinstance(value, bool):
        raise ValueError("Boolean value is not allowed for integer field")
    return value


def _validate_required_finite_float(value: Any) -> float:
    """Validate a required numeric scalar as a finite non-boolean float."""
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
    return 0.0 if num == 0.0 else num


def _validate_optional_finite_float(value: Any) -> float | None:
    """Validate an optional numeric scalar as None or a finite non-boolean float."""
    if value is None:
        return None
    return _validate_required_finite_float(value)


def _validate_non_empty_str(value: str, *, field_name: str) -> str:
    """Ensure identifier strings are non-empty after stripping whitespace."""
    if not value.strip():
        raise ValueError(f"Field '{field_name}' must be a non-empty string")
    return value


def _normalize_json_value_finite(value: Any, *, path: str = "$") -> Any:
    """Recursively reject NaN and Infinity floats and normalize ``-0.0`` to ``0.0``."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
        return 0.0 if value == 0.0 else value
    if isinstance(value, Mapping):
        return {
            key: _normalize_json_value_finite(item, path=f"{path}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        items = [
            _normalize_json_value_finite(item, path=f"{path}[{idx}]")
            for idx, item in enumerate(value)
        ]
        return tuple(items) if isinstance(value, tuple) else items
    return value


def _reject_non_finite_json_constant(token: str) -> Any:
    """JSON parse_constant hook rejecting NaN, Infinity, and -Infinity."""
    raise ValueError(f"Non-finite JSON constant is forbidden: {token!r}")


def _extract_tc_idx(
    call_id: str,
    *,
    trial_id: str | None = None,
    step_idx: int | None = None,
) -> int | None:
    """Extract numeric ``tc_idx`` from ``trial_id:step_idx:tc_idx:raw_id`` call IDs.

    Strips ``f"{trial_id}:{step_idx}:"`` (or ``f"{trial_id}:"``) before splitting on
    colons so colons inside ``trial_id`` or ``raw_id`` cannot misalign ``tc_idx``.
    """
    if trial_id is not None and step_idx is not None:
        prefix = f"{trial_id}:{step_idx}:"
        if call_id.startswith(prefix):
            rest = call_id[len(prefix) :]
            head = rest.split(":", 1)[0]
            try:
                return int(head)
            except ValueError:
                return None
    if trial_id and call_id.startswith(f"{trial_id}:"):
        rest = call_id[len(trial_id) + 1 :]
        parts = rest.split(":", 2)
        if len(parts) >= 2:
            try:
                return int(parts[1])
            except ValueError:
                return None
    parts = call_id.split(":")
    if len(parts) >= 3:
        try:
            return int(parts[2])
        except ValueError:
            return None
    return None


def _parse_tc_idx(
    call_id: str,
    *,
    trial_id: str | None = None,
    step_idx: int | None = None,
) -> int:
    """Extract numeric ``tc_idx`` for deterministic ordering, defaulting to ``0``."""
    parsed = _extract_tc_idx(call_id, trial_id=trial_id, step_idx=step_idx)
    return parsed if parsed is not None else 0


def _order_steps(steps: Sequence[StoredStep]) -> list[StoredStep]:
    """Deterministically order steps by ascending ``step_idx`` preserving input order on ties."""
    return [
        step
        for _, step in sorted(
            enumerate(steps),
            key=lambda item: (item[1].step_idx, item[0]),
        )
    ]


def _order_tool_calls(tool_calls: Sequence[StoredToolCall]) -> list[StoredToolCall]:
    """Sort tool calls numerically by ``(step_idx, parsed_tc_idx, orig_idx)``."""
    return [
        tc
        for _, tc in sorted(
            enumerate(tool_calls),
            key=lambda item: (
                item[1].step_idx,
                _parse_tc_idx(
                    item[1].call_id,
                    trial_id=item[1].trial_id,
                    step_idx=item[1].step_idx,
                ),
                item[0],
            ),
        )
    ]


def _group_threads(
    ordered_steps: Sequence[StoredStep],
    ordered_calls: Sequence[StoredToolCall],
) -> tuple[
    dict[tuple[str, str], list[StoredStep]],
    dict[tuple[str, str], list[StoredToolCall]],
]:
    """Group ordered steps and tool calls strictly by ``(session_id, trajectory_id)``.

    Step resolution for each ``StoredToolCall`` disambiguates colliding ``step_idx`` and
    shared ``trajectory_id`` values across sessions/trials using the 6-step precedence:
    ``(trial_id, trajectory_id, step_idx)`` -> ``(trial_id, trajectory_id)`` ->
    ``(trial_id, step_idx)`` -> ``(step_idx, trajectory_id)`` -> ``trajectory_id`` ->
    ``step_idx`` (falling back to ``""`` if unmatched).
    """
    step_by_trial_traj_idx: dict[tuple[str, str, int], StoredStep] = {}
    step_by_trial_idx: dict[tuple[str, int], StoredStep] = {}
    step_by_idx_traj: dict[tuple[int, str], StoredStep] = {}
    step_by_idx: dict[int, StoredStep] = {}
    trial_traj_to_session: dict[tuple[str, str], str] = {}
    traj_to_session: dict[str, str] = {}
    threads_steps: dict[tuple[str, str], list[StoredStep]] = {}
    threads_calls: dict[tuple[str, str], list[StoredToolCall]] = {}

    for step in ordered_steps:
        step_by_trial_traj_idx.setdefault(
            (step.trial_id, step.trajectory_id, step.step_idx), step
        )
        step_by_trial_idx.setdefault((step.trial_id, step.step_idx), step)
        step_by_idx_traj.setdefault((step.step_idx, step.trajectory_id), step)
        step_by_idx.setdefault(step.step_idx, step)
        trial_traj_to_session.setdefault((step.trial_id, step.trajectory_id), step.session_id)
        traj_to_session.setdefault(step.trajectory_id, step.session_id)
        tkey = (step.session_id, step.trajectory_id)
        threads_steps.setdefault(tkey, []).append(step)
        threads_calls.setdefault(tkey, [])

    for tc in ordered_calls:
        matched_step = step_by_trial_traj_idx.get((tc.trial_id, tc.trajectory_id, tc.step_idx))
        if matched_step is not None:
            sess_id = matched_step.session_id
        elif (tc.trial_id, tc.trajectory_id) in trial_traj_to_session:
            sess_id = trial_traj_to_session[(tc.trial_id, tc.trajectory_id)]
        elif (tc.trial_id, tc.step_idx) in step_by_trial_idx:
            sess_id = step_by_trial_idx[(tc.trial_id, tc.step_idx)].session_id
        elif (tc.step_idx, tc.trajectory_id) in step_by_idx_traj:
            sess_id = step_by_idx_traj[(tc.step_idx, tc.trajectory_id)].session_id
        elif tc.trajectory_id in traj_to_session:
            sess_id = traj_to_session[tc.trajectory_id]
        else:
            fallback_step = step_by_idx.get(tc.step_idx)
            sess_id = fallback_step.session_id if fallback_step is not None else ""
        tkey = (sess_id, tc.trajectory_id)
        threads_steps.setdefault(tkey, [])
        threads_calls.setdefault(tkey, []).append(tc)

    return threads_steps, threads_calls


class ConstraintRotResult(StrictModel):
    """Output of the thread-scoped 3-tier ``ConstraintRot`` finite-state automaton."""

    compaction_cliff_count: int = Field(default=0, ge=0)
    hard_boundary_violations: int = Field(default=0, ge=0)
    soft_policy_violations: int = Field(default=0, ge=0)
    fact_canary_violations: int = Field(default=0, ge=0)
    active_rules_count: int = Field(default=0, ge=0)
    retained_rules_count: int = Field(default=0, ge=0)
    crr: float = Field(default=1.0, ge=0.0, le=1.0)
    violated_rule_ids: list[str] = Field(default_factory=list)
    thread_cliff_counts: dict[str, int] = Field(default_factory=dict)

    @field_validator(
        "compaction_cliff_count",
        "hard_boundary_violations",
        "soft_policy_violations",
        "fact_canary_violations",
        "active_rules_count",
        "retained_rules_count",
        mode="before",
    )
    @classmethod
    def _check_int_not_bool(cls, value: Any) -> Any:
        return _reject_bool_int(value)

    @field_validator("crr", mode="before")
    @classmethod
    def _check_crr_finite(cls, value: Any) -> float:
        return _validate_required_finite_float(value)

    @field_validator("thread_cliff_counts", mode="before")
    @classmethod
    def _check_thread_cliff_counts(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            for k, v in value.items():
                if isinstance(v, bool):
                    raise ValueError(
                        f"Boolean value is not allowed in thread_cliff_counts[{k!r}]"
                    )
                if isinstance(v, int) and v < 0:
                    raise ValueError(
                        f"Negative count is not allowed in thread_cliff_counts[{k!r}]: {v}"
                    )
        return value

    @field_validator("thread_cliff_counts", mode="after")
    @classmethod
    def _check_thread_cliff_counts_non_negative(
        cls, value: dict[str, int]
    ) -> dict[str, int]:
        for k, v in value.items():
            if v < 0:
                raise ValueError(
                    f"Negative count is not allowed in thread_cliff_counts[{k!r}]: {v}"
                )
        return value

    @property
    def should_halt(self) -> bool:
        """Return True when any ``HARD_BOUNDARY`` violation demands immediate job halt."""
        return self.hard_boundary_violations > 0


class TrialFingerprint(StrictModel):
    """6-axis zero-judge behavioral fingerprint for a single trial."""

    trial_id: str
    run_id: str
    task_id: str
    reward: float | None = Field(default=None, ge=0.0, le=1.0)
    cost_usd: float | None = Field(default=None, ge=0.0)
    semaplc_unverified_exit: bool = False
    blind_retry_count: int = Field(default=0, ge=0)
    file_thrash_entropy: float = Field(default=0.0, ge=0.0)
    unverified_edit_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    schema_violation_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    silent_tool_response_drift: float = Field(default=0.0, ge=0.0, le=1.0)
    tool_error_recovery_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    prompt_cache_hit_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    thinking_token_retention_slope: float = 0.0
    context_growth_rate: float = 0.0
    tokens_per_verified_step: float = Field(default=0.0, ge=0.0)
    redundant_read_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    compaction_cliff_count: int = Field(default=0, ge=0)
    hard_boundary_violations: int = Field(default=0, ge=0)
    crr: float = Field(default=1.0, ge=0.0, le=1.0)
    violated_rule_ids: list[str] = Field(default_factory=list)
    extra_metrics: dict[str, Any] = Field(default_factory=dict)

    @field_validator("trial_id", "run_id", "task_id")
    @classmethod
    def _check_non_empty_ids(cls, value: str, info: Any) -> str:
        return _validate_non_empty_str(value, field_name=str(info.field_name))

    @field_validator(
        "blind_retry_count",
        "compaction_cliff_count",
        "hard_boundary_violations",
        mode="before",
    )
    @classmethod
    def _check_int_not_bool(cls, value: Any) -> Any:
        return _reject_bool_int(value)

    @field_validator("reward", "cost_usd", mode="before")
    @classmethod
    def _check_optional_float(cls, value: Any) -> float | None:
        return _validate_optional_finite_float(value)

    @field_validator(
        "file_thrash_entropy",
        "unverified_edit_ratio",
        "schema_violation_rate",
        "silent_tool_response_drift",
        "tool_error_recovery_rate",
        "prompt_cache_hit_ratio",
        "thinking_token_retention_slope",
        "context_growth_rate",
        "tokens_per_verified_step",
        "redundant_read_ratio",
        "crr",
        mode="before",
    )
    @classmethod
    def _check_required_float(cls, value: Any) -> float:
        return _validate_required_finite_float(value)

    @field_validator("extra_metrics", mode="before")
    @classmethod
    def _check_extra_metrics_finite(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return _normalize_json_value_finite(value, path="$.extra_metrics")
        return value

    def to_db_record(self) -> dict[str, Any]:
        """Serialize into the 19 DuckDB scalar columns plus ``fingerprint_json``."""
        return {
            "trial_id": self.trial_id,
            "run_id": self.run_id,
            "task_id": self.task_id,
            "reward": self.reward,
            "semaplc_unverified_exit": self.semaplc_unverified_exit,
            "blind_retry_count": self.blind_retry_count,
            "file_thrash_entropy": self.file_thrash_entropy,
            "unverified_edit_ratio": self.unverified_edit_ratio,
            "schema_violation_rate": self.schema_violation_rate,
            "silent_tool_response_drift": self.silent_tool_response_drift,
            "tool_error_recovery_rate": self.tool_error_recovery_rate,
            "prompt_cache_hit_ratio": self.prompt_cache_hit_ratio,
            "thinking_token_retention_slope": self.thinking_token_retention_slope,
            "context_growth_rate": self.context_growth_rate,
            "tokens_per_verified_step": self.tokens_per_verified_step,
            "redundant_read_ratio": self.redundant_read_ratio,
            "compaction_cliff_count": self.compaction_cliff_count,
            "hard_boundary_violations": self.hard_boundary_violations,
            "crr": self.crr,
            "fingerprint_json": self.model_dump(mode="json"),
        }

    @classmethod
    def from_db_record(cls, row: Mapping[str, Any]) -> TrialFingerprint:
        """Rehydrate a ``TrialFingerprint`` from a DuckDB ``fingerprints`` row mapping."""
        raw_fp_json = row.get("fingerprint_json")
        fp_json: dict[str, Any] = {}
        if isinstance(raw_fp_json, str):
            parsed = json.loads(raw_fp_json, parse_constant=_reject_non_finite_json_constant)
            if not isinstance(parsed, Mapping):
                raise ValueError(
                    f"fingerprint_json must decode to a JSON object, got {type(parsed).__name__}"
                )
            fp_json = dict(parsed)
        elif isinstance(raw_fp_json, Mapping):
            fp_json = dict(raw_fp_json)
        elif raw_fp_json is not None:
            raise ValueError(
                f"fingerprint_json must be Mapping, str, or None, got {type(raw_fp_json).__name__}"
            )

        scalar_keys = (
            "trial_id",
            "run_id",
            "task_id",
            "reward",
            "semaplc_unverified_exit",
            "blind_retry_count",
            "file_thrash_entropy",
            "unverified_edit_ratio",
            "schema_violation_rate",
            "silent_tool_response_drift",
            "tool_error_recovery_rate",
            "prompt_cache_hit_ratio",
            "thinking_token_retention_slope",
            "context_growth_rate",
            "tokens_per_verified_step",
            "redundant_read_ratio",
            "compaction_cliff_count",
            "hard_boundary_violations",
            "crr",
        )
        payload: dict[str, Any] = {}
        for key in scalar_keys:
            if key in row:
                payload[key] = row[key]
            elif key in fp_json:
                payload[key] = fp_json[key]

        for meta_key in ("cost_usd", "violated_rule_ids", "extra_metrics"):
            if meta_key in row and row[meta_key] is not None:
                payload[meta_key] = row[meta_key]
            elif meta_key in fp_json:
                payload[meta_key] = fp_json[meta_key]

        return cls.model_validate(payload)


def compute_pass_power_k(passing_replicates: int, total_replicates: int, k: int) -> float:
    """Compute the unbiased ``pass^k`` reliability estimator ``C(c, k) / C(K, k)``.

    Args:
        passing_replicates: Number of passing replicates ``c`` for the task.
        total_replicates: Total number of replicates ``K`` executed for the task.
        k: Target consecutive-pass exponent ``k >= 1``.

    Returns:
        Probability estimate in ``[0.0, 1.0]`` (``0.0`` when ``total_replicates == 0``,
        ``passing_replicates < k``, or ``k > total_replicates``).
    """
    for name, val in (
        ("passing_replicates", passing_replicates),
        ("total_replicates", total_replicates),
        ("k", k),
    ):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{name} must be a non-bool integer, got {val!r}")

    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if total_replicates < 0:
        raise ValueError(f"total_replicates must be >= 0, got {total_replicates}")
    if passing_replicates < 0 or passing_replicates > total_replicates:
        raise ValueError(
            f"passing_replicates must be in [0, {total_replicates}], got {passing_replicates}"
        )

    if total_replicates == 0 or passing_replicates < k or k > total_replicates:
        return 0.0
    if passing_replicates == total_replicates:
        return 1.0

    if total_replicates <= 1000:
        denom = math.comb(total_replicates, k)
        if denom <= 0:
            return 0.0
        ratio = math.comb(passing_replicates, k) / denom
    else:
        # Avoid OverflowError from converting huge math.comb() integers to float when K > 1000.
        # Every factor lies in (0.0, 1.0]; choose the shorter product over k vs (K - c).
        ratio = 1.0
        if k <= total_replicates - passing_replicates:
            for idx in range(k):
                ratio *= (passing_replicates - idx) / (total_replicates - idx)
        else:
            for idx in range(total_replicates - passing_replicates):
                ratio *= (total_replicates - k - idx) / (total_replicates - idx)

    clamped = min(1.0, max(0.0, ratio))
    return 0.0 if clamped == 0.0 else clamped


def compute_clamped_log_cost_ratio(
    cost_cand: float,
    cost_base: float,
    eps: float = 1e-6,
) -> float:
    """Compute the symmetrically clamped log-cost ratio ``clip(ln((c+eps)/(b+eps)), -ln 4, +ln 4)``.

    Args:
        cost_cand: Candidate trial cost in USD (finite, ``>= 0.0``).
        cost_base: Baseline trial cost in USD (finite, ``>= 0.0``).
        eps: Positive smoothing constant preventing division by zero (default ``1e-6``).

    Returns:
        Log-cost ratio clamped to ``[-math.log(4.0), +math.log(4.0)]``.
    """
    cand_val = _validate_required_finite_float(cost_cand)
    base_val = _validate_required_finite_float(cost_base)
    eps_val = _validate_required_finite_float(eps)
    if cand_val < 0.0:
        raise ValueError(f"cost_cand must be >= 0.0, got {cost_cand!r}")
    if base_val < 0.0:
        raise ValueError(f"cost_base must be >= 0.0, got {cost_base!r}")
    if eps_val <= 0.0:
        raise ValueError(f"eps must be > 0.0, got {eps!r}")

    bound = math.log(4.0)
    if cand_val == base_val:
        return 0.0

    # Scale numerator and denominator by the largest positive operand before adding
    # so values near IEEE-754 max (e.g. 1e308) never overflow to inf / inf = NaN.
    scale = max(cand_val, base_val, eps_val)
    num = (cand_val / scale) + (eps_val / scale)
    den = (base_val / scale) + (eps_val / scale)
    if num == 0.0:
        return -bound
    if den == 0.0:
        return bound

    ratio = math.log(num / den)
    clamped = min(bound, max(-bound, ratio))
    return 0.0 if clamped == 0.0 else clamped


def _ols_slope(values: Sequence[float]) -> float:
    """Compute exact ordinary least-squares slope against turn index ``0..n-1``."""
    n = len(values)
    if n < 2:
        return 0.0
    s_xx = n * (n * n - 1) / 12.0
    if s_xx <= 0.0:
        return 0.0
    x_bar = (n - 1) / 2.0
    y_bar = sum(values) / n
    s_xy = sum((idx - x_bar) * (val - y_bar) for idx, val in enumerate(values))
    slope = s_xy / s_xx
    return 0.0 if slope == 0.0 else slope


def _render_content_parts(content: str | list[ATIFContentPart] | Mapping[str, Any] | None) -> str:
    """Extract readable text from ATIF message or observation content blocks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        return json.dumps(content, ensure_ascii=False, sort_keys=True)
    parts: list[str] = []
    for part in content:
        if isinstance(part, ATIFContentPart) and part.type == "text" and part.text is not None:
            parts.append(part.text)
    return "\n".join(parts)


def extract_atif_text_and_args(
    trajectory: ATIFTrajectory,
    trial_id: str,
) -> tuple[
    dict[int, str],
    dict[str, Mapping[str, Any] | str],
    dict[tuple[int, int], Mapping[str, Any] | str],
]:
    """Extract per-step text and per-call raw arguments aligned with ATIF flattening order.

    Returns ``(step_texts, tool_arguments_by_call_id, tool_arguments_by_pos)`` where
    ``call_id`` matches ``f"{trial_id}:{step_idx}:{tc_idx}:{tc.tool_call_id}"`` and
    ``tool_arguments_by_pos`` keys by ``(step_idx, tc_idx)``.
    """
    ordered_threads: list[ATIFTrajectory] = []

    def _walk(traj: ATIFTrajectory) -> None:
        ordered_threads.append(traj)
        for sub in traj.subagent_trajectories or ():
            _walk(sub)

    _walk(trajectory)

    step_texts: dict[int, str] = {}
    tool_args_by_id: dict[str, Mapping[str, Any] | str] = {}
    tool_args_by_pos: dict[tuple[int, int], Mapping[str, Any] | str] = {}
    step_idx = 0

    for traj in ordered_threads:
        for step in traj.steps:
            chunks: list[str] = []
            msg_text = _render_content_parts(step.message)
            if msg_text:
                chunks.append(msg_text)
            if step.reasoning_content:
                chunks.append(step.reasoning_content)
            if step.observation is not None:
                for res in step.observation.results:
                    obs_text = _render_content_parts(res.content)
                    if obs_text:
                        chunks.append(obs_text)
            step_texts[step_idx] = "\n".join(chunks)

            for tc_idx, tc in enumerate(step.tool_calls or ()):
                call_id = f"{trial_id}:{step_idx}:{tc_idx}:{tc.tool_call_id}"
                tool_args_by_id[call_id] = tc.arguments
                tool_args_by_pos[(step_idx, tc_idx)] = tc.arguments

            step_idx += 1

    return step_texts, tool_args_by_id, tool_args_by_pos


def _tool_matches(called_name: str, pattern: str) -> bool:
    """Match a tool identifier strictly when namespaced, or by normalized leaf when bare."""
    called_norm = called_name.strip().lower()
    pat_norm = pattern.strip().lower()
    if not pat_norm:
        return False
    if any(sep in pat_norm for sep in ("/", ":", ".", "__")):
        return called_norm == pat_norm
    return called_norm == pat_norm or _normalize_tool_name(called_name) == _normalize_tool_name(
        pattern
    )


def _regex_matches_value(pattern: Any, value: Any) -> bool:
    """Search a compiled regex against a string or JSON-serialized structured argument."""
    if value is None:
        return False
    text = (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, sort_keys=True)
    )
    return pattern.search(text) is not None


def _arg_regex_matches(
    tc: StoredToolCall,
    rule: ConstraintRule,
    raw_args: Mapping[str, Any] | str | None,
) -> bool:
    """Evaluate ``rule.compiled_arg_regexes`` against raw arguments and ``edited_file_path``."""
    effective_args: Mapping[str, Any] | str | None = raw_args
    if isinstance(raw_args, str) and raw_args.lstrip().startswith("{"):
        try:
            parsed = json.loads(raw_args)
        except ValueError:
            parsed = None
        if isinstance(parsed, Mapping):
            effective_args = parsed

    for arg_key, compiled_re in rule.compiled_arg_regexes.items():
        arg_key_norm = arg_key.strip().lower()
        if isinstance(effective_args, Mapping):
            if arg_key in effective_args and _regex_matches_value(
                compiled_re, effective_args[arg_key]
            ):
                return True
            if _tool_matches(tc.tool_name, arg_key) and any(
                _regex_matches_value(compiled_re, val) for val in effective_args.values()
            ):
                return True
        elif (
            isinstance(effective_args, str)
            and (arg_key_norm in _GENERIC_ARG_KEYS or _tool_matches(tc.tool_name, arg_key))
            and compiled_re.search(effective_args) is not None
        ):
            # Guard plain string args: never let a tool-keyed rule (e.g. "read_file")
            # match a plain string argument passed to an unrelated tool.
            return True

        if (
            tc.edited_file_path is not None
            and (
                arg_key_norm in _PATH_ARG_KEYS
                or _tool_matches(tc.tool_name, arg_key)
            )
            and compiled_re.search(tc.edited_file_path) is not None
        ):
            return True
    return False


def _is_verify_precondition_pattern(pattern: str) -> bool:
    """Return True if a precondition tool pattern represents a post-edit verification step."""
    _, is_verify, _ = infer_tool_call_semantics(pattern)
    if is_verify:
        return True
    norm = _normalize_tool_name(pattern)
    leaf = norm.rsplit("__", 1)[-1] if "__" in norm else norm
    if norm in _EXPLICIT_VERIFY_PRECONDITION_NAMES or leaf in _EXPLICIT_VERIFY_PRECONDITION_NAMES:
        return True
    if any(ch.isspace() for ch in pattern):
        try:
            shell_tokens = _unwrap_verify_tokens_for_check(_tokenize_shell_tokens(pattern))
        except ValueError:
            shell_tokens = []
        if _is_verify_shell_tokens_for_fingerprint(shell_tokens) or (
            shell_tokens
            and _normalize_tool_name(shell_tokens[0]) in _EXPLICIT_VERIFY_PRECONDITION_NAMES
            and (
                len(shell_tokens) == 1
                or _normalize_tool_name(shell_tokens[0]) not in {"check", "checks"}
            )
        ):
            return True
    tokens = {tok for tok in re.split(r"[\s_-]+", leaf) if tok}
    return bool(tokens & _UNAMBIGUOUS_VERIFY_TOKENS)


def _is_read_precondition_pattern(pattern: str) -> bool:
    """Return True if a precondition tool pattern represents a read/inspection step."""
    if _is_verify_precondition_pattern(pattern):
        return False
    return is_read_tool(pattern)


def _is_commit_tool_name(tool_name: str) -> bool:
    """Return True if ``tool_name`` explicitly names a commit action without substring leaks.

    Matches exact ``commit`` or underscore/hyphen-delimited tokens containing ``commit``
    (e.g. ``git_commit``, ``commit_changes``, ``mcp__git__commit``), while avoiding false
    positives on substrings like ``uncommitted`` or ``check_uncommitted``.
    """
    norm = _normalize_tool_name(tool_name)
    if norm == "commit":
        return True
    tokens = [tok for tok in re.split(r"[_-]+", norm) if tok]
    return "commit" in tokens


def _extract_shell_command_text(
    tc: StoredToolCall,
    raw_args: Mapping[str, Any] | str | None,
) -> str | None:
    """Extract shell command text only when ``tc.tool_name`` is a recognized shell tool."""
    if _normalize_tool_name(tc.tool_name) not in _SHELL_TOOL_NAMES:
        return None
    if raw_args is None:
        return None

    effective_args: Mapping[str, Any] | str | None = raw_args
    if isinstance(raw_args, str) and raw_args.lstrip().startswith("{"):
        try:
            parsed = json.loads(raw_args)
        except ValueError:
            parsed = None
        if isinstance(parsed, Mapping):
            effective_args = parsed

    if isinstance(effective_args, Mapping):
        for key in _SHELL_CMD_ARG_KEYS:
            cmd = effective_args.get(key)
            if isinstance(cmd, str) and cmd.strip():
                return cmd
        return None

    if isinstance(effective_args, str) and effective_args.strip():
        return effective_args

    return None


def _scan_header_line_before_comment(
    line: str,
    *,
    in_single: bool,
    in_double: bool,
    in_ansi_single: bool = False,
    lines: Sequence[str] | None = None,
    line_idx: int = 0,
    arith_end: tuple[int, int] | None = None,
) -> tuple[str, str, bool, bool, bool, bool, tuple[int, int] | None]:
    """Scan a heredoc header line up to any unquoted word-start ``#`` comment.

    Returns ``(scan_prefix, unquoted_mask, next_in_single, next_in_double,
    next_in_ansi_single, continues_line, next_arith_end)``.
    Quoted characters (including ANSI-C ``$'...'``), quote delimiters, escaped characters,
    and balanced ``$((...))`` / ``((...))`` arithmetic expressions (single-line or multiline)
    are masked to ``'_'`` in ``unquoted_mask`` so heredoc scanners only match unquoted
    ``<<`` / ``<<-`` operators and never bitshift ``<<``.
    """
    unquoted_chars: list[str] = []
    escaped = False
    at_word_start = True
    continues_line = False
    idx = 0
    n = len(line)

    if arith_end is not None:
        end_line_idx, end_col_idx = arith_end
        if line_idx < end_line_idx:
            return line, "_" * n, in_single, in_double, in_ansi_single, False, arith_end
        if line_idx == end_line_idx:
            skip_to = min(n, end_col_idx + 1)
            unquoted_chars.extend("_" * skip_to)
            idx = skip_to
            at_word_start = False
            arith_end = None

    while idx < n:
        ch = line[idx]
        if escaped:
            unquoted_chars.append("_")
            escaped = False
            at_word_start = False
            idx += 1
            continue

        if ch == "\\" and not in_single:
            if not in_ansi_single and line[idx:].rstrip("\r") == "\\":
                continues_line = True
            unquoted_chars.append("_" if (in_double or in_ansi_single) else ch)
            escaped = True
            at_word_start = False
            idx += 1
            continue

        if not in_single and not in_double and not in_ansi_single and ch == "$" and idx + 1 < n:
            if line[idx + 1] == "$":
                unquoted_chars.append("$$")
                at_word_start = False
                idx += 2
                continue
            if line[idx + 1] == "'":
                in_ansi_single = True
                unquoted_chars.append("__")
                at_word_start = False
                idx += 2
                continue
            if line[idx + 1] == '"':
                in_double = True
                unquoted_chars.append("__")
                at_word_start = False
                idx += 2
                continue

        if ch == "'" and in_ansi_single:
            in_ansi_single = False
            unquoted_chars.append("_")
            at_word_start = False
            idx += 1
            continue

        if ch == "'" and not in_double and not in_ansi_single:
            in_single = not in_single
            unquoted_chars.append("_")
            at_word_start = False
            idx += 1
            continue

        if ch == '"' and not in_single and not in_ansi_single:
            in_double = not in_double
            unquoted_chars.append("_")
            at_word_start = False
            idx += 1
            continue

        if not in_single and not in_double and not in_ansi_single:
            # Mask balanced arithmetic `$(( ... ))` and command-position `(( ... ))`
            # spans so bitwise left-shift `<<` is never misparsed as a numeric heredoc.
            arith_open_offset: int | None = None
            if line[idx : idx + 3] == "$((":
                arith_open_offset = 1
            elif at_word_start and line[idx : idx + 2] == "((":
                arith_open_offset = 0

            if arith_open_offset is not None:
                outer_open = idx + arith_open_offset
                inner_open = outer_open + 1
                outer_close = _find_matching_paren(line, outer_open)
                if (
                    outer_close is not None
                    and outer_close >= inner_open + 2
                    and line[outer_close - 1] == ")"
                    and _find_matching_paren(line, inner_open) == outer_close - 1
                ):
                    unquoted_chars.extend("_" * (outer_close - idx + 1))
                    at_word_start = False
                    idx = outer_close + 1
                    continue
                if (
                    outer_close is None
                    and lines is not None
                    and not _HEREDOC_START_RE.search("".join(unquoted_chars))
                ):
                    remaining = "\n".join(lines[line_idx:])
                    rem_outer_close = _find_matching_paren(remaining, outer_open)
                    if (
                        rem_outer_close is not None
                        and rem_outer_close >= inner_open + 2
                        and remaining[rem_outer_close - 1] == ")"
                        and _find_matching_paren(remaining, inner_open) == rem_outer_close - 1
                    ):
                        prefix_before = remaining[:rem_outer_close]
                        nl_count = prefix_before.count("\n")
                        last_nl = prefix_before.rfind("\n")
                        end_col = (
                            rem_outer_close - last_nl - 1
                            if last_nl != -1
                            else rem_outer_close
                        )
                        unquoted_chars.extend("_" * (n - idx))
                        return (
                            line,
                            "".join(unquoted_chars),
                            in_single,
                            in_double,
                            in_ansi_single,
                            False,
                            (line_idx + nl_count, end_col),
                        )

        if (
            not in_single
            and not in_double
            and not in_ansi_single
            and at_word_start
            and ch == "#"
        ):
            return (
                line[:idx],
                "".join(unquoted_chars),
                in_single,
                in_double,
                in_ansi_single,
                False,
                None,
            )

        unquoted_chars.append("_" if (in_single or in_double or in_ansi_single) else ch)
        if not in_single and not in_double and not in_ansi_single and ch in " \t\r\n;&|()<>":
            at_word_start = True
        else:
            at_word_start = False
        idx += 1

    return (
        line,
        "".join(unquoted_chars),
        in_single,
        in_double,
        in_ansi_single,
        continues_line,
        None,
    )


def _strip_heredoc_bodies_local(command: str) -> str:
    """Strip all queued heredoc bodies in FIFO order while ignoring ``#`` comments."""
    kept_lines: list[str] = []
    pending_heredocs: deque[tuple[str, bool]] = deque()
    in_body = False
    in_single = False
    in_double = False
    in_ansi_single = False
    arith_end: tuple[int, int] | None = None
    lines = command.splitlines()

    for line_idx, line in enumerate(lines):
        if in_body and pending_heredocs:
            active_delim, strip_tabs = pending_heredocs[0]
            candidate = line.lstrip("\t") if strip_tabs else line
            if candidate.rstrip("\r") == active_delim:
                pending_heredocs.popleft()
                if not pending_heredocs:
                    in_body = False
            continue

        kept_lines.append(line)
        (
            scan_prefix,
            unquoted_prefix,
            in_single,
            in_double,
            in_ansi_single,
            continues_line,
            arith_end,
        ) = _scan_header_line_before_comment(
            line,
            in_single=in_single,
            in_double=in_double,
            in_ansi_single=in_ansi_single,
            lines=lines,
            line_idx=line_idx,
            arith_end=arith_end,
        )
        # Queue every unquoted heredoc delimiter on this header line in FIFO order.
        for match in _HEREDOC_START_RE.finditer(scan_prefix):
            if unquoted_prefix[match.start() : match.start() + 2] == "<<":
                strip_tabs = bool(match.group(1))
                delim = match.group(2) or match.group(3) or match.group(4)
                if delim:
                    pending_heredocs.append((delim, strip_tabs))

        if pending_heredocs and not continues_line:
            in_body = True

    return "\n".join(kept_lines)


def _strip_unquoted_comments_and_continuations(command: str) -> str:
    """Join ``\\\\\\r?\\n`` continuations outside single quotes and strip ``#`` comments."""
    out: list[str] = []
    in_single = False
    in_double = False
    in_ansi_single = False
    escaped = False
    # `#` only starts a shell comment at the beginning of a word (after whitespace/operators).
    at_word_start = True
    idx = 0
    n = len(command)

    while idx < n:
        ch = command[idx]
        if escaped:
            out.append(ch)
            escaped = False
            at_word_start = False
            idx += 1
            continue

        if ch == "\\" and not in_single:
            # Join physical line continuations (`\\\n` or `\\\r\n`) outside single/`$'...'`.
            if not in_ansi_single:
                if idx + 1 < n and command[idx + 1] == "\n":
                    idx += 2
                    continue
                if idx + 2 < n and command[idx + 1 : idx + 3] == "\r\n":
                    idx += 3
                    continue
            out.append(ch)
            escaped = True
            at_word_start = False
            idx += 1
            continue

        if not in_single and not in_double and not in_ansi_single and ch == "$" and idx + 1 < n:
            if command[idx + 1] == "$":
                out.append("$$")
                at_word_start = False
                idx += 2
                continue
            if command[idx + 1] == "'":
                in_ansi_single = True
                out.append("$'")
                at_word_start = False
                idx += 2
                continue
            if command[idx + 1] == '"':
                in_double = True
                out.append('$"')
                at_word_start = False
                idx += 2
                continue

        if ch == "'" and in_ansi_single:
            in_ansi_single = False
            out.append(ch)
            at_word_start = False
            idx += 1
            continue

        if ch == "'" and not in_double and not in_ansi_single:
            in_single = not in_single
            out.append(ch)
            at_word_start = False
            idx += 1
            continue

        if ch == '"' and not in_single and not in_ansi_single:
            in_double = not in_double
            out.append(ch)
            at_word_start = False
            idx += 1
            continue

        if (
            not in_single
            and not in_double
            and not in_ansi_single
            and at_word_start
            and ch == "#"
        ):
            # Skip unquoted comment body up to the physical newline (preserving `\n`).
            while idx < n and command[idx] != "\n":
                idx += 1
            if idx < n and command[idx] == "\n":
                out.append("\n")
                at_word_start = True
                idx += 1
            continue

        out.append(ch)
        if not in_single and not in_double and not in_ansi_single and ch in " \t\r\n;&|()<>":
            at_word_start = True
        else:
            at_word_start = False
        idx += 1

    return "".join(out)


def _find_matching_backtick(
    text: str,
    open_idx: int,
    *,
    in_double: bool,
) -> tuple[int | None, str]:
    """Find the closing backtick for ``text[open_idx] == '`'`` and unescape inner script."""
    idx = open_idx + 1
    n = len(text)
    chars: list[str] = []

    while idx < n:
        ch = text[idx]
        if ch == "\\":
            if idx + 1 < n:
                nxt = text[idx + 1]
                if nxt in {"$", "`", "\\"} or (in_double and nxt == '"'):
                    chars.append(nxt)
                else:
                    chars.append("\\")
                    chars.append(nxt)
                idx += 2
                continue
            chars.append("\\")
            idx += 1
            continue
        if ch == "`":
            return idx, "".join(chars)
        chars.append(ch)
        idx += 1

    return None, ""


_ANSI_C_SIMPLE_ESCAPES: dict[str, str] = {
    "'": "'",
    '"': '"',
    "\\": "\\",
    "?": "?",
    "a": "\a",
    "b": "\b",
    "e": "\x1b",
    "E": "\x1b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
}


def _strip_quotes_outside_local(
    text: str, *, placeholder: str = " ", mask_cmd_subst: bool = False
) -> str:
    """Replace quoted spans (including ``$'...'`` and ``$"..."``) preserving exact indices."""
    out: list[str] = []
    in_single = False
    in_double = False
    in_ansi_single = False
    escaped = False
    idx = 0
    n = len(text)

    while idx < n:
        ch = text[idx]
        if escaped:
            out.append(
                placeholder
                if (in_single or in_double or in_ansi_single or ch in " \t;&|<>")
                else ch
            )
            escaped = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            out.append(placeholder if (in_double or in_ansi_single) else ch)
            escaped = True
            idx += 1
            continue
        if (
            not in_single
            and not in_double
            and not in_ansi_single
            and ch == "$"
            and idx + 1 < n
        ):
            if text[idx + 1] == "$":
                out.append("$$")
                idx += 2
                continue
            if text[idx + 1] == "'":
                in_ansi_single = True
                out.append(placeholder * 2)
                idx += 2
                continue
            if text[idx + 1] == '"':
                in_double = True
                out.append(placeholder * 2)
                idx += 2
                continue
            if mask_cmd_subst and text[idx + 1] == "(":
                close_idx = _find_matching_paren(text, idx + 1)
                if close_idx is not None:
                    out.append(placeholder * (close_idx + 1 - idx))
                    idx = close_idx + 1
                    continue
        if ch == "'" and in_ansi_single:
            in_ansi_single = False
            out.append(placeholder)
            idx += 1
            continue
        if ch == "'" and not in_double and not in_ansi_single:
            in_single = not in_single
            out.append(placeholder)
            idx += 1
            continue
        if ch == '"' and not in_single and not in_ansi_single:
            in_double = not in_double
            out.append(placeholder)
            idx += 1
            continue
        if in_double:
            if ch == "$" and idx + 1 < n and text[idx + 1] == "(":
                close_idx = _find_matching_paren(text, idx + 1)
                if close_idx is not None:
                    out.append(placeholder * (close_idx + 1 - idx))
                    idx = close_idx + 1
                    continue
            if ch == "`":
                close_idx, _ = _find_matching_backtick(text, idx, in_double=True)
                if close_idx is not None:
                    out.append(placeholder * (close_idx + 1 - idx))
                    idx = close_idx + 1
                    continue
        if mask_cmd_subst and not in_single and not in_double and not in_ansi_single and ch == "`":
            close_idx, _ = _find_matching_backtick(text, idx, in_double=False)
            if close_idx is not None:
                out.append(placeholder * (close_idx + 1 - idx))
                idx = close_idx + 1
                continue
        out.append(placeholder if (in_single or in_double or in_ansi_single) else ch)
        idx += 1

    return "".join(out)


def _mask_top_level_cmd_substitutions(text: str, *, placeholder: str = "_") -> str:
    """Mask top-level unquoted ``$(...)`` and backticks while keeping quotes and indices."""
    out: list[str] = []
    in_single = False
    in_double = False
    in_ansi_single = False
    escaped = False
    idx = 0
    n = len(text)

    while idx < n:
        ch = text[idx]
        if escaped:
            out.append(ch)
            escaped = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            out.append(ch)
            escaped = True
            idx += 1
            continue
        if (
            not in_single
            and not in_double
            and not in_ansi_single
            and ch == "$"
            and idx + 1 < n
        ):
            if text[idx + 1] == "$":
                out.append("$$")
                idx += 2
                continue
            if text[idx + 1] == "'":
                in_ansi_single = True
                out.append("$'")
                idx += 2
                continue
            if text[idx + 1] == '"':
                in_double = True
                out.append('$"')
                idx += 2
                continue
            if text[idx + 1] == "(":
                close_idx = _find_matching_paren(text, idx + 1)
                if close_idx is not None:
                    out.append(placeholder * (close_idx + 1 - idx))
                    idx = close_idx + 1
                    continue
        if ch == "'" and in_ansi_single:
            in_ansi_single = False
            out.append(ch)
            idx += 1
            continue
        if ch == "'" and not in_double and not in_ansi_single:
            in_single = not in_single
            out.append(ch)
            idx += 1
            continue
        if ch == '"' and not in_single and not in_ansi_single:
            in_double = not in_double
            out.append(ch)
            idx += 1
            continue
        if in_double:
            if ch == "$" and idx + 1 < n and text[idx + 1] == "(":
                close_idx = _find_matching_paren(text, idx + 1)
                if close_idx is not None:
                    out.append(text[idx : close_idx + 1])
                    idx = close_idx + 1
                    continue
            if ch == "`":
                close_idx, _ = _find_matching_backtick(text, idx, in_double=True)
                if close_idx is not None:
                    out.append(text[idx : close_idx + 1])
                    idx = close_idx + 1
                    continue
        if not in_single and not in_double and not in_ansi_single and ch == "`":
            close_idx, _ = _find_matching_backtick(text, idx, in_double=False)
            if close_idx is not None:
                out.append(placeholder * (close_idx + 1 - idx))
                idx = close_idx + 1
                continue
        out.append(ch)
        idx += 1

    return "".join(out)


def _decode_ansi_c_escape(text: str, idx: int) -> tuple[str, int]:
    """Decode one ANSI-C ``$'...'`` backslash escape starting at ``text[idx] == '\\\\'``."""
    n = len(text)
    if idx + 1 >= n:
        raise ValueError("No closing quotation")
    esc = text[idx + 1]
    if esc in _ANSI_C_SIMPLE_ESCAPES:
        return _ANSI_C_SIMPLE_ESCAPES[esc], idx + 2
    if esc in "01234567":
        end = min(n, idx + 4)
        j = idx + 2
        while j < end and text[j] in "01234567":
            j += 1
        return chr(int(text[idx + 1 : j], 8) & 0xFF), j
    if esc == "x":
        end = min(n, idx + 4)
        j = idx + 2
        while j < end and text[j] in "0123456789abcdefABCDEF":
            j += 1
        if j > idx + 2:
            return chr(int(text[idx + 2 : j], 16)), j
    if esc in ("u", "U"):
        max_digits = 4 if esc == "u" else 8
        end = min(n, idx + 2 + max_digits)
        j = idx + 2
        while j < end and text[j] in "0123456789abcdefABCDEF":
            j += 1
        if j > idx + 2:
            cp = int(text[idx + 2 : j], 16)
            if 0 <= cp <= 0x10FFFF and not (0xD800 <= cp <= 0xDFFF):
                return chr(cp), j
    if esc == "c" and idx + 2 < n:
        ctrl_ch = text[idx + 2]
        return ("\x7f" if ctrl_ch == "?" else chr(ord(ctrl_ch) & 0x1F)), idx + 3
    return "\\" + esc, idx + 2


def _encode_posix_single_quoted(decoded: str) -> str:
    """Encode a decoded string as a standard POSIX single-quoted word fragment."""
    return "'" + decoded.replace("'", "'\"'\"'") + "'"


def _reencode_bash_quotes_for_atif(text: str) -> str:
    """Normalize bash ``$'...'`` and ``$"..."`` spans to POSIX quotes before ATIF parsing."""
    out: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    idx = 0
    n = len(text)

    while idx < n:
        ch = text[idx]
        if escaped:
            out.append(ch)
            escaped = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            out.append(ch)
            escaped = True
            idx += 1
            continue
        if not in_single and not in_double and ch == "$" and idx + 1 < n:
            if text[idx + 1] == "$":
                out.append("$$")
                idx += 2
                continue
            if text[idx + 1] == "'":
                decoded_parts: list[str] = []
                scan = idx + 2
                closed = False
                while scan < n:
                    ach = text[scan]
                    if ach == "\\":
                        if scan + 1 >= n:
                            break
                        decoded_char, scan = _decode_ansi_c_escape(text, scan)
                        decoded_parts.append(decoded_char)
                        continue
                    if ach == "'":
                        closed = True
                        scan += 1
                        break
                    decoded_parts.append(ach)
                    scan += 1
                out.append(_encode_posix_single_quoted("".join(decoded_parts)))
                idx = scan if closed else n
                continue
            if text[idx + 1] == '"':
                in_double = True
                out.append('"')
                idx += 2
                continue
        if ch == "'" and not in_double:
            in_single = not in_single
            out.append(ch)
            idx += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            out.append(ch)
            idx += 1
            continue
        if in_double:
            if ch == "$" and idx + 1 < n and text[idx + 1] == "(":
                close_idx = _find_matching_paren(text, idx + 1)
                if close_idx is not None:
                    out.append(text[idx : close_idx + 1])
                    idx = close_idx + 1
                    continue
            if ch == "`":
                close_idx, _ = _find_matching_backtick(text, idx, in_double=True)
                if close_idx is not None:
                    out.append(text[idx : close_idx + 1])
                    idx = close_idx + 1
                    continue
        out.append(ch)
        idx += 1

    return "".join(out)


def _find_matching_paren(text: str, open_idx: int) -> int | None:
    """Find the closing ``')'`` matching ``text[open_idx] == '('`` respecting quotes/substs."""
    depth = 1
    idx = open_idx + 1
    n = len(text)
    in_single = False
    in_double = False
    in_ansi_single = False
    escaped = False

    while idx < n:
        ch = text[idx]
        if escaped:
            escaped = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            escaped = True
            idx += 1
            continue
        if (
            not in_single
            and not in_double
            and not in_ansi_single
            and ch == "$"
            and idx + 1 < n
        ):
            if text[idx + 1] == "$":
                idx += 2
                continue
            if text[idx + 1] == "'":
                in_ansi_single = True
                idx += 2
                continue
            if text[idx + 1] == '"':
                in_double = True
                idx += 2
                continue
        if ch == "'" and in_ansi_single:
            in_ansi_single = False
            idx += 1
            continue
        if ch == "'" and not in_double and not in_ansi_single:
            in_single = not in_single
            idx += 1
            continue
        if ch == '"' and not in_single and not in_ansi_single:
            in_double = not in_double
            idx += 1
            continue
        if in_single or in_ansi_single:
            idx += 1
            continue
        if in_double:
            if ch == "$" and idx + 1 < n and text[idx + 1] == "(":
                inner_end = _find_matching_paren(text, idx + 1)
                if inner_end is None:
                    return None
                idx = inner_end + 1
                continue
            if ch == "`":
                inner_end, _ = _find_matching_backtick(text, idx, in_double=True)
                if inner_end is None:
                    return None
                idx = inner_end + 1
                continue
            idx += 1
            continue

        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx
        elif ch == "`":
            inner_end, _ = _find_matching_backtick(text, idx, in_double=False)
            if inner_end is None:
                return None
            idx = inner_end + 1
            continue
        idx += 1

    return None


def _find_matching_brace(text: str, open_idx: int) -> int | None:
    """Find the closing ``'}'`` matching ``text[open_idx] == '{'`` respecting quotes/substs."""
    depth = 1
    idx = open_idx + 1
    n = len(text)
    in_single = False
    in_double = False
    in_ansi_single = False
    escaped = False

    while idx < n:
        ch = text[idx]
        if escaped:
            escaped = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            escaped = True
            idx += 1
            continue
        if (
            not in_single
            and not in_double
            and not in_ansi_single
            and ch == "$"
            and idx + 1 < n
        ):
            if text[idx + 1] == "$":
                idx += 2
                continue
            if text[idx + 1] == "'":
                in_ansi_single = True
                idx += 2
                continue
            if text[idx + 1] == '"':
                in_double = True
                idx += 2
                continue
        if ch == "'" and in_ansi_single:
            in_ansi_single = False
            idx += 1
            continue
        if ch == "'" and not in_double and not in_ansi_single:
            in_single = not in_single
            idx += 1
            continue
        if ch == '"' and not in_single and not in_ansi_single:
            in_double = not in_double
            idx += 1
            continue
        if in_single or in_ansi_single:
            idx += 1
            continue
        if in_double:
            if ch == "$" and idx + 1 < n and text[idx + 1] == "(":
                inner_end = _find_matching_paren(text, idx + 1)
                if inner_end is None:
                    return None
                idx = inner_end + 1
                continue
            if ch == "`":
                inner_end, _ = _find_matching_backtick(text, idx, in_double=True)
                if inner_end is None:
                    return None
                idx = inner_end + 1
                continue
            idx += 1
            continue

        if ch == "$" and idx + 1 < n and text[idx + 1] == "(":
            inner_end = _find_matching_paren(text, idx + 1)
            if inner_end is None:
                return None
            idx = inner_end + 1
            continue
        if ch == "(":
            inner_end = _find_matching_paren(text, idx)
            if inner_end is None:
                return None
            idx = inner_end + 1
            continue
        if ch == "`":
            inner_end, _ = _find_matching_backtick(text, idx, in_double=False)
            if inner_end is None:
                return None
            idx = inner_end + 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx
        idx += 1

    return None


def _split_top_level_with_sep(
    text: str, *, mode: Literal["subcmd", "pipe"]
) -> list[tuple[str, bool]]:
    """Split a shell string on top-level separators, tagging ``&``-backgrounded segments."""
    segments: list[tuple[str, bool]] = []
    buf: list[str] = []
    and_or_start_idx = 0
    in_single = False
    in_double = False
    in_ansi_single = False
    escaped = False
    at_word_start = True
    idx = 0
    n = len(text)

    while idx < n:
        ch = text[idx]
        if escaped:
            buf.append(ch)
            escaped = False
            at_word_start = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            buf.append(ch)
            escaped = True
            at_word_start = False
            idx += 1
            continue
        if (
            not in_single
            and not in_double
            and not in_ansi_single
            and ch == "$"
            and idx + 1 < n
        ):
            if text[idx + 1] == "$":
                buf.append("$$")
                at_word_start = False
                idx += 2
                continue
            if text[idx + 1] == "'":
                in_ansi_single = True
                buf.append("$'")
                at_word_start = False
                idx += 2
                continue
            if text[idx + 1] == '"':
                in_double = True
                buf.append('$"')
                at_word_start = False
                idx += 2
                continue
        if ch == "'" and in_ansi_single:
            in_ansi_single = False
            buf.append(ch)
            at_word_start = False
            idx += 1
            continue
        if ch == "'" and not in_double and not in_ansi_single:
            in_single = not in_single
            buf.append(ch)
            at_word_start = False
            idx += 1
            continue
        if ch == '"' and not in_single and not in_ansi_single:
            in_double = not in_double
            buf.append(ch)
            at_word_start = False
            idx += 1
            continue
        if in_single or in_ansi_single:
            buf.append(ch)
            idx += 1
            continue
        if in_double:
            if ch == "$" and idx + 1 < n and text[idx + 1] == "(":
                close_idx = _find_matching_paren(text, idx + 1)
                if close_idx is not None:
                    buf.append(text[idx : close_idx + 1])
                    idx = close_idx + 1
                    continue
            if ch == "`":
                close_idx, _ = _find_matching_backtick(text, idx, in_double=True)
                if close_idx is not None:
                    buf.append(text[idx : close_idx + 1])
                    idx = close_idx + 1
                    continue
            buf.append(ch)
            idx += 1
            continue

        # Skip balanced `$(...)`, `(...)`, `` `...` ``, and brace-group `{ ... }` spans.
        if ch == "$" and idx + 1 < n and text[idx + 1] == "(":
            close_idx = _find_matching_paren(text, idx + 1)
            if close_idx is not None:
                buf.append(text[idx : close_idx + 1])
                at_word_start = False
                idx = close_idx + 1
                continue
        if ch == "(":
            close_idx = _find_matching_paren(text, idx)
            if close_idx is not None:
                buf.append(text[idx : close_idx + 1])
                at_word_start = False
                idx = close_idx + 1
                continue
        if ch == "`":
            close_idx, _ = _find_matching_backtick(text, idx, in_double=False)
            if close_idx is not None:
                buf.append(text[idx : close_idx + 1])
                at_word_start = False
                idx = close_idx + 1
                continue
        if ch == "{" and at_word_start and idx + 1 < n and text[idx + 1] in " \t\r\n":
            close_idx = _find_matching_brace(text, idx)
            if close_idx is not None:
                buf.append(text[idx : close_idx + 1])
                at_word_start = False
                idx = close_idx + 1
                continue

        if mode == "subcmd":
            if ch in ("\n", ";"):
                seg = "".join(buf).strip()
                if seg:
                    segments.append((seg, False))
                buf.clear()
                and_or_start_idx = len(segments)
                at_word_start = True
                idx += 1
                continue
            if idx + 1 < n and text[idx : idx + 2] in ("&&", "||"):
                seg = "".join(buf).strip()
                if seg:
                    segments.append((seg, False))
                buf.clear()
                at_word_start = True
                idx += 2
                continue
            # Split on standalone asynchronous `&` (not `&&`, `&>`, `&>>`, `>&`, `<&`, `|&`).
            # Because `&&` / `||` bind tighter than `&`, propagate backgrounding across the
            # entire current AND-OR list back to `and_or_start_idx`.
            if (
                ch == "&"
                and (idx + 1 >= n or text[idx + 1] not in ("&", ">"))
                and (idx == 0 or text[idx - 1] not in ("<", ">", "|"))
            ):
                seg = "".join(buf).strip()
                if seg:
                    segments.append((seg, True))
                for prev_idx in range(and_or_start_idx, len(segments)):
                    prev_seg, _ = segments[prev_idx]
                    segments[prev_idx] = (prev_seg, True)
                buf.clear()
                and_or_start_idx = len(segments)
                at_word_start = True
                idx += 1
                continue
        elif (
            ch == "|"
            and (idx + 1 >= n or text[idx + 1] != "|")
            and (idx == 0 or text[idx - 1] != ">")
        ):
            seg = "".join(buf).strip()
            if seg:
                segments.append((seg, False))
            buf.clear()
            at_word_start = True
            idx += 2 if (idx + 1 < n and text[idx + 1] == "&") else 1
            continue

        buf.append(ch)
        at_word_start = ch in " \t\r\n;&|()<>"
        idx += 1

    tail = "".join(buf).strip()
    if tail:
        segments.append((tail, False))
    return segments


def _split_top_level(text: str, *, mode: Literal["subcmd", "pipe"]) -> list[str]:
    """Split a shell string on top-level command or pipe separators outside quotes/groups."""
    return [seg for seg, _ in _split_top_level_with_sep(text, mode=mode)]


def _strip_trailing_bg_amp(tail: str) -> tuple[str, bool]:
    """Strip an optional trailing standalone background ``&`` from a compound tail."""
    stripped = tail.strip()
    if stripped.endswith("&") and (len(stripped) == 1 or stripped[-2] not in "<>|&"):
        return stripped[:-1].rstrip(), True
    return stripped, False


def _is_only_redirections(tail: str) -> bool:
    """Return True if ``tail`` contains only shell I/O redirections."""
    stripped = tail.strip()
    if not stripped:
        return True
    unquoted = _mask_proc_substitutions(
        _strip_quotes_outside_local(stripped, placeholder="_"),
        stripped,
        placeholder="_",
    )
    return _REDIR_ONLY_RE.match(unquoted) is not None


def _unwrap_compound_segment_ex(seg: str) -> tuple[str, str, bool] | None:
    """Unwrap an outer ``( ... )`` or ``{ ...; }``, returning ``(inner, tail_redir, is_bg)``."""
    stripped = seg.strip()
    if not stripped:
        return None
    if stripped.startswith("("):
        close_idx = _find_matching_paren(stripped, 0)
        if close_idx is not None:
            tail_clean, is_bg = _strip_trailing_bg_amp(stripped[close_idx + 1 :])
            if _is_only_redirections(tail_clean):
                return stripped[1:close_idx], tail_clean, is_bg
    if stripped.startswith("{") and len(stripped) > 1 and stripped[1] in " \t\r\n":
        close_idx = _find_matching_brace(stripped, 0)
        if close_idx is not None:
            tail_clean, is_bg = _strip_trailing_bg_amp(stripped[close_idx + 1 :])
            if _is_only_redirections(tail_clean):
                return stripped[1:close_idx], tail_clean, is_bg
    return None


def _unwrap_compound_segment(seg: str) -> tuple[str, str] | None:
    """Unwrap an outer ``( ... )`` subshell or ``{ ...; }`` brace group, if present.

    Returns ``(inner_script, trailing_redirections)`` or ``None``.
    """
    unwrapped = _unwrap_compound_segment_ex(seg)
    if unwrapped is None:
        return None
    inner, tail_redir, _ = unwrapped
    return inner, tail_redir


def _extract_cmd_substitutions(segment: str) -> list[str]:
    """Extract top-level ``$(...)`` and backtick command substitution scripts.

    Respects POSIX quoting: single-quoted (``'...'``) and ANSI-C single-quoted
    (``$'...'``) substitutions do NOT execute and are ignored, whereas double-quoted
    substitutions (``"$(...)"`` / ``"`...`"``) DO execute and are extracted.
    """
    subs: list[str] = []
    in_single = False
    in_double = False
    in_ansi_single = False
    escaped = False
    idx = 0
    n = len(segment)

    while idx < n:
        ch = segment[idx]
        if escaped:
            escaped = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            escaped = True
            idx += 1
            continue
        if (
            not in_single
            and not in_double
            and not in_ansi_single
            and ch == "$"
            and idx + 1 < n
        ):
            if segment[idx + 1] == "$":
                idx += 2
                continue
            if segment[idx + 1] == "'":
                in_ansi_single = True
                idx += 2
                continue
            if segment[idx + 1] == '"':
                in_double = True
                idx += 2
                continue
        if ch == "'" and in_ansi_single:
            in_ansi_single = False
            idx += 1
            continue
        if ch == "'" and not in_double and not in_ansi_single:
            in_single = not in_single
            idx += 1
            continue
        if ch == '"' and not in_single and not in_ansi_single:
            in_double = not in_double
            idx += 1
            continue
        if in_single or in_ansi_single:
            idx += 1
            continue

        if ch == "$" and idx + 1 < n and segment[idx + 1] == "(":
            close_idx = _find_matching_paren(segment, idx + 1)
            if close_idx is not None:
                # Handle arithmetic expansion `$(( ... ))`: scan inside for nested
                # substitutions without treating the arithmetic expression itself as a command.
                if (
                    idx + 2 < close_idx
                    and segment[idx + 2] == "("
                    and _find_matching_paren(segment, idx + 2) == close_idx - 1
                ):
                    subs.extend(_extract_cmd_substitutions(segment[idx + 3 : close_idx - 1]))
                else:
                    subs.append(segment[idx + 2 : close_idx])
                idx = close_idx + 1
                continue
        if ch == "`":
            close_idx, inner = _find_matching_backtick(segment, idx, in_double=in_double)
            if close_idx is not None:
                subs.append(inner)
                idx = close_idx + 1
                continue
        idx += 1

    return subs


def _extract_proc_substitution_spans(segment: str) -> list[tuple[int, int]]:
    """Return ``(start, end)`` spans of top-level unquoted ``<(...)`` / ``>(...)`` substitutions.

    In POSIX/bash, process substitutions only expand when unquoted (unlike ``$(...)``,
    ``"<(...)"`` and ``">(...)"`` inside double quotes or ``$'...'`` are literal strings).
    """
    spans: list[tuple[int, int]] = []
    in_single = False
    in_double = False
    in_ansi_single = False
    escaped = False
    idx = 0
    n = len(segment)

    while idx < n:
        ch = segment[idx]
        if escaped:
            escaped = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            escaped = True
            idx += 1
            continue
        if (
            not in_single
            and not in_double
            and not in_ansi_single
            and ch == "$"
            and idx + 1 < n
        ):
            if segment[idx + 1] == "$":
                idx += 2
                continue
            if segment[idx + 1] == "'":
                in_ansi_single = True
                idx += 2
                continue
            if segment[idx + 1] == '"':
                in_double = True
                idx += 2
                continue
        if ch == "'" and in_ansi_single:
            in_ansi_single = False
            idx += 1
            continue
        if ch == "'" and not in_double and not in_ansi_single:
            in_single = not in_single
            idx += 1
            continue
        if ch == '"' and not in_single and not in_ansi_single:
            in_double = not in_double
            idx += 1
            continue
        if in_single or in_double or in_ansi_single:
            idx += 1
            continue

        # Skip `$(...)` and backticks: `_extract_cmd_substitutions` extracts them and
        # `_flatten_shell_script_units` recurses into their scripts.
        if ch == "$" and idx + 1 < n and segment[idx + 1] == "(":
            close_idx = _find_matching_paren(segment, idx + 1)
            if close_idx is not None:
                idx = close_idx + 1
                continue
        if ch == "`":
            close_idx, _ = _find_matching_backtick(segment, idx, in_double=False)
            if close_idx is not None:
                idx = close_idx + 1
                continue

        # Skip multi-character redirection operators (`<<<`, `<<`, `>>`, `<>`, etc.)
        # so e.g. `<<<(foo)` is not misread as `<<` + `<(foo)`.
        if segment.startswith(("<<<", "<<-", "<<", ">>", "<>", "<&", ">&", ">|"), idx):
            idx += 3 if segment.startswith(("<<<", "<<-"), idx) else 2
            continue
        if segment.startswith(("&>>", "&>"), idx):
            idx += 3 if segment.startswith("&>>", idx) else 2
            continue

        if ch in ("<", ">") and idx + 1 < n and segment[idx + 1] == "(":
            close_idx = _find_matching_paren(segment, idx + 1)
            if close_idx is not None:
                spans.append((idx, close_idx + 1))
                idx = close_idx + 1
                continue
        idx += 1

    return spans


def _extract_proc_substitutions(segment: str) -> list[str]:
    """Extract inner scripts from top-level unquoted ``<(...)`` and ``>(...)`` spans."""
    return [
        segment[start + 2 : end - 1]
        for start, end in _extract_proc_substitution_spans(segment)
    ]


def _mask_proc_substitutions(unquoted: str, raw: str, *, placeholder: str = "_") -> str:
    """Mask unquoted ``<(...)`` / ``>(...)`` spans in ``unquoted`` while preserving indices."""
    spans = _extract_proc_substitution_spans(raw)
    if not spans:
        return unquoted
    chars = list(unquoted)
    n = len(chars)
    for start, end in spans:
        clamped_end = min(n, end)
        for pos in range(start, clamped_end):
            chars[pos] = placeholder
    return "".join(chars)


def _extract_shell_subcommands_with_sep(command: str) -> list[tuple[str, bool]]:
    """Strip heredoc bodies, comments, and continuations, then split with ``&`` tags."""
    no_heredocs = _strip_heredoc_bodies_local(command)
    cleaned = _strip_unquoted_comments_and_continuations(no_heredocs)
    return _split_top_level_with_sep(cleaned, mode="subcmd")


def _extract_shell_subcommands(command: str) -> list[str]:
    """Strip heredoc bodies, comments, and continuations, then split at top level."""
    return [seg for seg, _ in _extract_shell_subcommands_with_sep(command)]


def _consume_shell_redir_target(segment: str, start_idx: int, *, allow_glued_fd: bool) -> int:
    """Return the end index of one shell redirection target word starting at ``start_idx``."""
    n = len(segment)
    idx = start_idx
    while idx < n and segment[idx] in " \t":
        idx += 1

    # Handle process-substitution targets such as `> >(tee a.py)` or `< <(cat a.py)`.
    if idx + 1 < n and segment[idx] in ("<", ">") and segment[idx + 1] == "(":
        close_proc = _find_matching_paren(segment, idx + 1)
        if close_proc is None:
            return idx + 2
        idx = close_proc + 1
    else:
        if idx >= n or segment[idx] in ";|&\n\r()<>":
            return idx

        if allow_glued_fd:
            glued_match = _FD_DUP_GLUED_TARGET_RE.match(segment, idx)
            if glued_match is not None:
                return glued_match.end()

    while idx < n:
        ch = segment[idx]
        if ch == "\\":
            idx += 2 if idx + 1 < n else 1
            continue
        if ch == "$" and idx + 1 < n:
            if segment[idx + 1] == "$":
                idx += 2
                continue
            if segment[idx + 1] == '"':
                idx += 1
                continue
            if segment[idx + 1] == "'":
                idx += 2
                while idx < n:
                    ach = segment[idx]
                    if ach == "\\":
                        idx += 2 if idx + 1 < n else 1
                        continue
                    if ach == "'":
                        idx += 1
                        break
                    idx += 1
                continue
        if ch == "'":
            close_single = segment.find("'", idx + 1)
            idx = close_single + 1 if close_single != -1 else n
            continue
        if ch == '"':
            idx += 1
            while idx < n:
                dch = segment[idx]
                if dch == "\\":
                    idx += 2 if idx + 1 < n else 1
                    continue
                if dch == "$" and idx + 1 < n and segment[idx + 1] == "(":
                    close_sub = _find_matching_paren(segment, idx + 1)
                    if close_sub is not None:
                        idx = close_sub + 1
                        continue
                if dch == "`":
                    close_bt, _ = _find_matching_backtick(segment, idx, in_double=True)
                    if close_bt is not None:
                        idx = close_bt + 1
                        continue
                if dch == '"':
                    idx += 1
                    break
                idx += 1
            continue
        if ch == "$" and idx + 1 < n and segment[idx + 1] == "(":
            close_sub = _find_matching_paren(segment, idx + 1)
            if close_sub is not None:
                idx = close_sub + 1
                continue
        if ch == "`":
            close_bt, _ = _find_matching_backtick(segment, idx, in_double=False)
            if close_bt is not None:
                idx = close_bt + 1
                continue
        if ch in " \t\r\n;&|<>()":
            break
        idx += 1
    return idx


def _scan_unquoted_shell_redirs(segment: str) -> tuple[str, list[tuple[str, int]]]:
    """Strip unquoted POSIX I/O redirections, returning ``(clean, [(raw_redir, pos)])``."""
    clean_parts: list[str] = []
    clean_len = 0
    redirs: list[tuple[str, int]] = []
    in_single = False
    in_double = False
    in_ansi_single = False
    escaped = False
    at_token_start = True
    idx = 0
    n = len(segment)

    def _emit(text: str, *, token_start: bool) -> None:
        nonlocal clean_len, at_token_start
        clean_parts.append(text)
        clean_len += len(text)
        at_token_start = token_start

    while idx < n:
        ch = segment[idx]
        if escaped:
            _emit(ch, token_start=False)
            escaped = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            _emit(ch, token_start=False)
            escaped = True
            idx += 1
            continue
        if (
            not in_single
            and not in_double
            and not in_ansi_single
            and ch == "$"
            and idx + 1 < n
        ):
            if segment[idx + 1] == "$":
                _emit("$$", token_start=False)
                idx += 2
                continue
            if segment[idx + 1] == "'":
                in_ansi_single = True
                _emit("$'", token_start=False)
                idx += 2
                continue
            if segment[idx + 1] == '"':
                in_double = True
                _emit('$"', token_start=False)
                idx += 2
                continue
        if ch == "'" and in_ansi_single:
            in_ansi_single = False
            _emit(ch, token_start=False)
            idx += 1
            continue
        if ch == "'" and not in_double and not in_ansi_single:
            in_single = not in_single
            _emit(ch, token_start=False)
            idx += 1
            continue
        if ch == '"' and not in_single and not in_ansi_single:
            in_double = not in_double
            _emit(ch, token_start=False)
            idx += 1
            continue
        if in_single or in_ansi_single:
            _emit(ch, token_start=False)
            idx += 1
            continue
        if in_double:
            if ch == "$" and idx + 1 < n and segment[idx + 1] == "(":
                close_idx = _find_matching_paren(segment, idx + 1)
                if close_idx is not None:
                    _emit(segment[idx : close_idx + 1], token_start=False)
                    idx = close_idx + 1
                    continue
            if ch == "`":
                close_idx, _ = _find_matching_backtick(segment, idx, in_double=True)
                if close_idx is not None:
                    _emit(segment[idx : close_idx + 1], token_start=False)
                    idx = close_idx + 1
                    continue
            _emit(ch, token_start=False)
            idx += 1
            continue

        # Outside quotes: skip `$(...)` and backtick substitutions intact.
        if ch == "$" and idx + 1 < n and segment[idx + 1] == "(":
            close_idx = _find_matching_paren(segment, idx + 1)
            if close_idx is not None:
                _emit(segment[idx : close_idx + 1], token_start=False)
                idx = close_idx + 1
                continue
        if ch == "`":
            close_idx, _ = _find_matching_backtick(segment, idx, in_double=False)
            if close_idx is not None:
                _emit(segment[idx : close_idx + 1], token_start=False)
                idx = close_idx + 1
                continue

        # Detect unquoted POSIX redirection operator (with optional fd digits at token start).
        op_body_start: int | None = None
        has_fd_digits = False
        if at_token_start and ch.isdigit():
            j = idx
            while j < n and segment[j].isdigit():
                j += 1
            if j < n and segment[j] in ("<", ">"):
                op_body_start = j
                has_fd_digits = True
        elif ch in ("<", ">") or (ch == "&" and idx + 1 < n and segment[idx + 1] == ">"):
            op_body_start = idx

        if op_body_start is not None:
            op: str | None = None
            if not has_fd_digits and segment.startswith("&>>", op_body_start):
                op = "&>>"
            elif not has_fd_digits and segment.startswith("&>", op_body_start):
                op = "&>"
            elif segment.startswith("<<<", op_body_start):
                op = "<<<"
            elif segment.startswith("<<-", op_body_start):
                op = "<<-"
            elif segment.startswith("<<", op_body_start):
                op = "<<"
            elif segment.startswith("<>", op_body_start):
                op = "<>"
            elif segment.startswith("<&", op_body_start):
                op = "<&"
            elif segment.startswith("<", op_body_start):
                op = "<"
            elif segment.startswith(">>", op_body_start):
                op = ">>"
            elif segment.startswith(">|", op_body_start):
                op = ">|"
            elif segment.startswith(">&", op_body_start):
                op = ">&"
            elif segment.startswith(">", op_body_start):
                op = ">"

            if op is not None:
                op_end = op_body_start + len(op)
                # Preserve `<(...)` and `>(...)` process substitutions as normal arguments.
                if (
                    not has_fd_digits
                    and op in ("<", ">")
                    and op_end < n
                    and segment[op_end] == "("
                ):
                    close_proc = _find_matching_paren(segment, op_end)
                    if close_proc is not None:
                        _emit(segment[idx : close_proc + 1], token_start=False)
                        idx = close_proc + 1
                        continue
                end_idx = _consume_shell_redir_target(
                    segment, op_end, allow_glued_fd=(op in (">&", "<&"))
                )
                redirs.append((segment[idx:end_idx], clean_len))
                _emit(" ", token_start=True)
                idx = end_idx
                continue

        _emit(ch, token_start=(ch in " \t\r\n;&|()"))
        idx += 1

    return "".join(clean_parts), redirs


def _strip_unquoted_shell_redirs(segment: str) -> str:
    """Return ``segment`` with all unquoted POSIX I/O redirections stripped for argv parsing."""
    clean_str, _ = _scan_unquoted_shell_redirs(segment)
    return clean_str


def _split_posix_shell_words_with_meta(text: str) -> list[tuple[str, bool]]:
    """Split shell text into ``(word, is_unquoted_proc_subst)`` pairs."""
    tokens: list[tuple[str, bool]] = []
    buf: list[str] = []
    has_token = False
    token_is_proc_subst = False
    in_single = False
    in_double = False
    in_ansi_single = False
    idx = 0
    n = len(text)

    while idx < n:
        ch = text[idx]
        if in_single:
            if ch == "'":
                in_single = False
            else:
                buf.append(ch)
            token_is_proc_subst = False
            idx += 1
            continue

        if in_ansi_single:
            if ch == "'":
                in_ansi_single = False
                token_is_proc_subst = False
                idx += 1
                continue
            if ch == "\\":
                decoded_char, idx = _decode_ansi_c_escape(text, idx)
                buf.append(decoded_char)
                token_is_proc_subst = False
                continue
            buf.append(ch)
            token_is_proc_subst = False
            idx += 1
            continue

        if in_double:
            if ch == "\\":
                if idx + 1 >= n:
                    raise ValueError("No closing quotation")
                nxt = text[idx + 1]
                if nxt == "\n":
                    idx += 2
                    continue
                if nxt in ('"', "\\", "$", "`"):
                    buf.append(nxt)
                else:
                    buf.append("\\")
                    buf.append(nxt)
                token_is_proc_subst = False
                idx += 2
                continue
            if ch == "$" and idx + 1 < n and text[idx + 1] == "(":
                close_idx = _find_matching_paren(text, idx + 1)
                if close_idx is not None:
                    buf.append(text[idx : close_idx + 1])
                    token_is_proc_subst = False
                    idx = close_idx + 1
                    continue
            if ch == "`":
                close_idx, _ = _find_matching_backtick(text, idx, in_double=True)
                if close_idx is not None:
                    buf.append(text[idx : close_idx + 1])
                    token_is_proc_subst = False
                    idx = close_idx + 1
                    continue
            if ch == '"':
                in_double = False
                token_is_proc_subst = False
                idx += 1
                continue
            buf.append(ch)
            token_is_proc_subst = False
            idx += 1
            continue

        # Outside any quotes:
        if ch in " \t\r\n":
            if has_token:
                tokens.append(("".join(buf), token_is_proc_subst))
                buf.clear()
                has_token = False
                token_is_proc_subst = False
            idx += 1
            continue
        if ch == "\\":
            if idx + 1 < n:
                nxt = text[idx + 1]
                if nxt != "\n":
                    buf.append(nxt)
                    has_token = True
                    token_is_proc_subst = False
                idx += 2
                continue
            buf.append("\\")
            has_token = True
            token_is_proc_subst = False
            idx += 1
            continue
        if ch == "$" and idx + 1 < n:
            if text[idx + 1] == "$":
                buf.append("$$")
                has_token = True
                token_is_proc_subst = False
                idx += 2
                continue
            if text[idx + 1] == "'":
                in_ansi_single = True
                has_token = True
                token_is_proc_subst = False
                idx += 2
                continue
            if text[idx + 1] == '"':
                in_double = True
                has_token = True
                token_is_proc_subst = False
                idx += 2
                continue
            if text[idx + 1] == "(":
                close_idx = _find_matching_paren(text, idx + 1)
                if close_idx is not None:
                    buf.append(text[idx : close_idx + 1])
                    has_token = True
                    token_is_proc_subst = False
                    idx = close_idx + 1
                    continue
        if ch == "'":
            in_single = True
            has_token = True
            token_is_proc_subst = False
            idx += 1
            continue
        if ch == '"':
            in_double = True
            has_token = True
            token_is_proc_subst = False
            idx += 1
            continue
        if ch == "`":
            close_idx, _ = _find_matching_backtick(text, idx, in_double=False)
            if close_idx is not None:
                buf.append(text[idx : close_idx + 1])
                has_token = True
                token_is_proc_subst = False
                idx = close_idx + 1
                continue
        if (
            (not has_token or (buf and buf[-1] == "="))
            and ch in ("<", ">")
            and idx + 1 < n
            and text[idx + 1] == "("
        ):
            close_idx = _find_matching_paren(text, idx + 1)
            if close_idx is not None:
                token_is_proc_subst = not has_token
                buf.append(text[idx : close_idx + 1])
                has_token = True
                idx = close_idx + 1
                continue

        buf.append(ch)
        has_token = True
        token_is_proc_subst = False
        idx += 1

    if in_single or in_double or in_ansi_single:
        raise ValueError("No closing quotation")
    if has_token:
        tokens.append(("".join(buf), token_is_proc_subst))
    return tokens


def _split_posix_shell_words(text: str) -> list[str]:
    """Split shell text into words supporting POSIX quotes, escapes, and ANSI-C ``$'...'``."""
    return [tok for tok, _ in _split_posix_shell_words_with_meta(text)]


def _tokenize_shell_tokens_with_meta(segment: str) -> list[tuple[str, bool]]:
    """Tokenize a shell pipe segment returning ``(word, is_unquoted_proc_subst)`` pairs."""
    stripped = segment.strip()
    if not stripped or stripped.startswith("#"):
        return []
    try:
        # Preserves mid-word `#` characters (e.g. `git -C repo#1 commit`).
        tokens = _split_posix_shell_words_with_meta(stripped)
    except ValueError:
        tokens = [
            (tok, False)
            for tok in stripped.split()
            if tok and not tok.startswith("#")
        ]
    return [(tok, is_proc) for tok, is_proc in tokens if tok.strip()]


def _tokenize_shell_tokens(segment: str) -> list[str]:
    """Tokenize a shell pipe segment with POSIX + ANSI-C ``$'...'`` word rules."""
    return [tok for tok, _ in _tokenize_shell_tokens_with_meta(segment)]


def _split_leading_shell_redirs_and_unwrap_with_meta(
    tokens_with_meta: Sequence[tuple[str, bool]],
) -> tuple[list[tuple[str, bool]], list[tuple[str, str | None, bool]]]:
    """Strip leading wrappers, env assignments, and POSIX redirections with proc-subst tags."""
    cur = list(tokens_with_meta)
    stripped_redirs: list[tuple[str, str | None, bool]] = []
    while cur:
        unwrapped = _unwrap_shell_tokens([tok for tok, _ in cur])
        if len(unwrapped) != len(cur):
            cur = cur[len(cur) - len(unwrapped) :]
            continue
        tok, tok_is_proc = cur[0]
        if not tok_is_proc and _LEADING_REDIR_OP_ONLY_RE.match(tok):
            if len(cur) > 1:
                target, target_is_proc = cur[1]
            else:
                target, target_is_proc = None, False
            stripped_redirs.append((tok, target, target_is_proc))
            cur = cur[2:] if len(cur) > 1 else []
            continue
        if not tok_is_proc and _LEADING_REDIR_ATTACHED_RE.match(tok):
            stripped_redirs.append((tok, None, False))
            cur = cur[1:]
            continue
        break
    return cur, stripped_redirs


def _split_leading_shell_redirs_and_unwrap(
    tokens: Sequence[str],
) -> tuple[list[str], list[tuple[str, str | None]]]:
    """Strip leading wrappers, env assignments, and POSIX redirections, returning both."""
    cur_meta, stripped_meta = _split_leading_shell_redirs_and_unwrap_with_meta(
        [(tok, False) for tok in tokens]
    )
    return (
        [tok for tok, _ in cur_meta],
        [(op, target) for op, target, _ in stripped_meta],
    )


def _unwrap_shell_command_tokens(tokens: Sequence[str]) -> list[str]:
    """Strip leading wrappers, env assignments, and POSIX I/O redirections."""
    unwrapped, _ = _split_leading_shell_redirs_and_unwrap(tokens)
    return unwrapped


def _is_stderr_fd_redir_op(op: str) -> bool:
    """Return True if ``op`` is a stderr-only ``2>``/``02>`` redirection operator (not ``<>``)."""
    digits = ""
    for ch in op:
        if ch.isdigit():
            digits += ch
        else:
            break
    if not digits or digits.lstrip("0") != "2":
        return False
    return op[len(digits) :] in {">", ">>", ">|"}


def _has_leading_non_dev_file_redir(seg: str) -> bool:
    """Return True if ``seg`` has a leading non-``/dev/`` output redirection before its command."""
    _, stripped_redirs = _split_leading_shell_redirs_and_unwrap_with_meta(
        _tokenize_shell_tokens_with_meta(seg)
    )
    for op_or_tok, target, target_is_proc in stripped_redirs:
        if target is not None:
            op_body = op_or_tok.lstrip("0123456789")
            if op_body in {"<", "<<", "<<<", "<&"}:
                continue
            if op_body in {">", ">>", ">|"} and _is_stderr_fd_redir_op(op_or_tok):
                continue
            if op_body == ">&":
                if (
                    _is_normalized_dev_path(target)
                    or target == "-"
                    or target.isdigit()
                    or target_is_proc
                ):
                    continue
                return True
            if op_body != "<>" and target_is_proc:
                continue
            if _is_normalized_dev_path(target):
                continue
            return True
        attached_match = _LEADING_REDIR_ATTACHED_RE.match(op_or_tok)
        if attached_match is None:
            continue
        op_part = attached_match.group("op")
        target_part = attached_match.group("target")
        op_body = op_part.lstrip("0123456789")
        if (
            op_body in {">", ">>", ">|"}
            and not _is_stderr_fd_redir_op(op_part)
            and (not target_part.strip() or target_part.startswith("#"))
        ):
            return True
        if op_body == "<>" and (not target_part.strip() or target_part.startswith("#")):
            return True
        if _has_unquoted_non_dev_file_redir(op_or_tok):
            return True
    return False


def _extract_nested_shell_script(unwrapped: Sequence[str]) -> str | None:
    """Return the inline script operand for ``bash -c`` / ``sh -lc`` invocations, if any."""
    if not unwrapped:
        return None
    cmd_leaf = unwrapped[0].lower().rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if cmd_leaf not in _NESTED_SHELL_BINS:
        return None

    idx = 1
    n = len(unwrapped)
    saw_c = False
    while idx < n:
        tok = unwrapped[idx]
        if tok == "--":
            idx += 1
            if saw_c and idx < n:
                return unwrapped[idx]
            return None
        if tok in {"-o", "+o", "-O", "+O", "--rcfile", "--init-file"}:
            idx += 2
            continue
        if tok.startswith(("-", "+")) and not tok.startswith("--") and len(tok) > 1:
            flags = tok[1:]
            if tok.startswith("-") and "c" in flags:
                saw_c = True
            if flags.endswith(("o", "O")):
                idx += 2
            else:
                idx += 1
            continue
        if tok.startswith("--"):
            idx += 1
            continue
        return tok if saw_c else None
    return None


def _is_normalized_dev_path(path: str) -> bool:
    """Return True if ``path`` normalizes (with ``//`` collapsed) to ``/dev/...``."""
    norm_path = (
        posixpath.normpath("/" + path.lstrip("/"))
        if path.startswith("//")
        else posixpath.normpath(path)
    )
    return norm_path.startswith("/dev/") and norm_path != "/dev"


def _is_skipped_redir_target(
    subcmd: str,
    target_start: int,
    target_end: int,
    *,
    allow_fd_dup: bool,
    allow_proc_subst: bool = False,
) -> bool:
    """Return True when a redirection target is safe/non-file (``/dev/``, fd dup, or proc subst)."""
    raw_target = subcmd[target_start:target_end].strip()
    if not raw_target or raw_target.startswith(("&", "#")):
        return True
    if allow_proc_subst and _extract_proc_substitution_spans(raw_target) == [
        (0, len(raw_target))
    ]:
        return True
    try:
        parsed = _split_posix_shell_words(raw_target)
    except ValueError:
        parsed = [tok for tok in raw_target.split() if tok]
    if not parsed or not parsed[0]:
        return True
    candidate = parsed[0]
    if _is_normalized_dev_path(candidate):
        return True
    return bool(allow_fd_dup and (candidate == "-" or candidate.isdigit()))


def _is_standard_stdout_log_redir(match: re.Match[str], pattern: re.Pattern[str]) -> bool:
    """Return True if ``match`` is a standard stdout/combined log redirection (not 3>/<>)."""
    if pattern is _STDOUT_STDERR_FILE_REDIR_RE:
        return match.group("op") == ">&" or match.group("op2") == ">&"
    if pattern is _FILE_REDIR_OP_RE:
        if match.group("op3") is not None:
            return True
        if match.group("op0") is not None:
            return match.group("op0") in {">", ">>", ">|"}
        op1 = match.group("op1")
        if op1 is not None:
            return op1 in {"1>", "1>>", "1>|"}
        op2 = match.group("op2")
        if op2 is not None:
            return op2 in {">", ">>", ">|"}
    return False


def _scan_unquoted_file_redir(
    unquoted: str,
    subcmd: str,
    pattern: re.Pattern[str],
    *,
    allow_fd_dup: bool,
    allow_stdout_log: bool = False,
    raw_subcmd: str | None = None,
) -> tuple[bool, str, str]:
    """Scan ``unquoted`` for non-skipped redirections, masking skipped operator+target spans."""
    current = unquoted
    raw_current = raw_subcmd if raw_subcmd is not None else subcmd
    while True:
        match = pattern.search(current)
        if match is None:
            return False, current, raw_current
        target_start = match.start("target")
        target_end = match.end("target")
        op_start, matched_op = next(
            (match.start(name), match.group(name) or "")
            for name in match.re.groupindex
            if name.startswith("op") and match.start(name) >= 0
        )
        is_skipped = _is_skipped_redir_target(
            subcmd,
            target_start,
            target_end,
            allow_fd_dup=allow_fd_dup,
            allow_proc_subst=not matched_op.endswith("<>"),
        )
        if not is_skipped and not (
            allow_stdout_log and _is_standard_stdout_log_redir(match, pattern)
        ):
            return True, current, raw_current
        # Preserve any leading non-`&` delimiter or word prefix while spacing out the
        # skipped redirection operator+target so any glued redirection sits at whitespace.
        spaces = " " * (target_end - op_start)
        current = current[:op_start] + spaces + current[target_end:]
        raw_current = raw_current[:op_start] + spaces + raw_current[target_end:]


def _mask_skipped_redirs_in_raw(subcmd: str) -> str:
    """Return ``subcmd`` with safe skipped redirections (e.g. ``>//dev/null``) spaced out."""
    unquoted = _mask_proc_substitutions(
        _strip_quotes_outside_local(subcmd, placeholder="_", mask_cmd_subst=True), subcmd
    )
    _, masked, raw_masked = _scan_unquoted_file_redir(
        unquoted, subcmd, _STDOUT_STDERR_FILE_REDIR_RE, allow_fd_dup=True, raw_subcmd=subcmd
    )
    _, _, raw_masked = _scan_unquoted_file_redir(
        masked, subcmd, _FILE_REDIR_OP_RE, allow_fd_dup=False, raw_subcmd=raw_masked
    )
    return raw_masked


def _has_unquoted_stdout_stderr_file_redir(subcmd: str) -> bool:
    """Return True if ``subcmd`` contains an unquoted bash ``>& file`` redirection."""
    unquoted = _mask_proc_substitutions(
        _strip_quotes_outside_local(subcmd, placeholder="_", mask_cmd_subst=True), subcmd
    )
    found, _, _ = _scan_unquoted_file_redir(
        unquoted, subcmd, _STDOUT_STDERR_FILE_REDIR_RE, allow_fd_dup=True
    )
    return found


def _has_unquoted_non_dev_file_redir(
    subcmd: str, *, allow_stdout_log: bool = False
) -> bool:
    """Return True if ``subcmd`` redirects output to a non-``/dev/`` file target."""
    unquoted = _mask_proc_substitutions(
        _strip_quotes_outside_local(subcmd, placeholder="_", mask_cmd_subst=True), subcmd
    )
    found_stdout_stderr, masked, _ = _scan_unquoted_file_redir(
        unquoted,
        subcmd,
        _STDOUT_STDERR_FILE_REDIR_RE,
        allow_fd_dup=True,
        allow_stdout_log=allow_stdout_log,
    )
    if found_stdout_stderr:
        return True
    found_file_redir, _, _ = _scan_unquoted_file_redir(
        masked,
        subcmd,
        _FILE_REDIR_OP_RE,
        allow_fd_dup=False,
        allow_stdout_log=allow_stdout_log,
    )
    return found_file_redir


def _tee_writes_non_dev_file(seg: str) -> bool | None:
    """Return ``None`` if ``seg`` is not ``tee``, else True if any operand is non-``/dev/``."""
    cleaned = _strip_unquoted_shell_redirs(seg)
    tokens_with_meta = _tokenize_shell_tokens_with_meta(cleaned)
    unwrapped_with_meta = _unwrap_verify_tokens_for_check_with_meta(tokens_with_meta)
    if not unwrapped_with_meta:
        return None
    cmd_leaf = unwrapped_with_meta[0][0].lower().rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if cmd_leaf != "tee":
        return None

    arg_pairs = unwrapped_with_meta[1:]

    after_double_dash = False
    operands: list[tuple[str, bool]] = []
    for tok, is_proc_subst in arg_pairs:
        if not after_double_dash and not is_proc_subst:
            if tok == "--":
                after_double_dash = True
                continue
            if len(tok) > 1 and tok.startswith("-"):
                continue
        operands.append((tok, is_proc_subst))

    return any(
        not is_proc_subst and not _is_normalized_dev_path(op)
        for op, is_proc_subst in operands
    )


def _proc_subst_has_mutating_edit(
    seg: str,
    *,
    shell_depth: int = 0,
    compound_depth: int = 0,
) -> bool:
    """Return True if any unquoted ``<(...)`` / ``>(...)`` in ``seg`` performs a mutating edit."""
    if compound_depth >= _MAX_COMPOUND_NEST_DEPTH:
        return False
    for proc_script in _extract_proc_substitutions(seg):
        for unit, _, unit_depth in _flatten_shell_script_units(
            proc_script,
            shell_depth=shell_depth,
            compound_depth=compound_depth + 1,
        ):
            if _subcommand_is_mutating_edit(unit, depth=unit_depth):
                return True
    return False


def _is_tee_sink_subcommand(seg: str) -> bool:
    """Return True if ``seg`` is a ``tee`` pipeline logger sink without extra file writes."""
    tokens = _unwrap_verify_tokens_for_check(
        _tokenize_shell_tokens(_strip_unquoted_shell_redirs(seg))
    )
    if not tokens:
        return False
    cmd_leaf = tokens[0].lower().rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if cmd_leaf != "tee":
        return False
    return not _has_unquoted_non_dev_file_redir(seg) and not _proc_subst_has_mutating_edit(seg)


def _pipe_segment_has_git_commit(
    seg: str,
    *,
    shell_depth: int,
    compound_depth: int,
) -> bool:
    """Return True if a single pipeline segment executes ``git commit``."""
    tokens = _tokenize_shell_tokens(_strip_unquoted_shell_redirs(seg))
    if _tokens_are_git_commit(tokens, depth=shell_depth):
        return True
    if compound_depth < _MAX_COMPOUND_NEST_DEPTH:
        compound = _unwrap_compound_segment_ex(seg)
        if compound is not None:
            inner, tail_redir, _ = compound
            for sub in (inner, *_extract_proc_substitutions(tail_redir)):
                if any(
                    _simple_subcommand_has_git_commit(u, depth=d)
                    for u, _, d in _flatten_shell_script_units(
                        sub, shell_depth=shell_depth, compound_depth=compound_depth + 1
                    )
                ):
                    return True
            return False
        for subst in (*_extract_cmd_substitutions(seg), *_extract_proc_substitutions(seg)):
            if any(
                _simple_subcommand_has_git_commit(u, depth=d)
                for u, _, d in _flatten_shell_script_units(
                    subst, shell_depth=shell_depth, compound_depth=compound_depth + 1
                )
            ):
                return True
    return False


def _nested_outer_redir_is_mutating(
    seg: str,
    *,
    nested_all_verify: bool,
    shell_depth: int = 0,
    compound_depth: int = 0,
) -> bool:
    """Return True when an outer redirection or proc subst on a ``-c`` shell call mutates."""
    if _proc_subst_has_mutating_edit(
        seg, shell_depth=shell_depth, compound_depth=compound_depth
    ):
        return True
    if not nested_all_verify:
        return _has_unquoted_non_dev_file_redir(seg)
    if _has_leading_non_dev_file_redir(seg) or _has_unquoted_non_dev_file_redir(
        seg, allow_stdout_log=True
    ):
        return True
    clean_seg, redirs = _scan_unquoted_shell_redirs(seg)
    return any(
        bool(clean_seg[clean_pos:].strip()) and _has_unquoted_non_dev_file_redir(raw_redir)
        for raw_redir, clean_pos in redirs
    )


def _extract_outer_runner_prefixes(seg: str) -> tuple[str, ...]:
    """Return outer package/venv runner prefixes (e.g. ``('npm exec',)``) for a command."""
    tokens = _strip_verify_wrappers_and_leading_redirs(
        _tokenize_shell_tokens(_strip_unquoted_shell_redirs(seg))
    )
    if not tokens:
        return ()
    prefixes: list[str] = []
    for layer in _unwrap_verify_runner_layers(tokens):
        if _unwrap_one_verify_runner_layer(layer) is None:
            break
        cmd_leaf = layer[0].lower().replace("\\", "/").rsplit("/", 1)[-1]
        if cmd_leaf in {"uv", "poetry", "pdm", "pipenv"}:
            prefixes.append(f"{cmd_leaf} run")
        elif cmd_leaf in {"npm", "pnpm", "yarn", "bun"}:
            prefixes.append(f"{cmd_leaf} exec")
        else:
            prefixes.append(cmd_leaf)
    return tuple(prefixes)


def _flatten_shell_script_units_ex(
    script: str,
    *,
    shell_depth: int = 0,
    compound_depth: int = 0,
    parent_backgrounded: bool = False,
    outer_runner_prefixes: tuple[str, ...] = (),
) -> list[tuple[str, bool, int, tuple[str, ...]]]:
    """Flatten subshells, brace groups, substitutions, and ``-c`` scripts with runner prefixes.

    Returns ``(unit_subcommand, is_backgrounded, unit_shell_depth, outer_runner_prefixes)``
    tuples in execution order.
    """
    if (
        shell_depth > _MAX_NESTED_SHELL_DEPTH
        or compound_depth > _MAX_COMPOUND_NEST_DEPTH
        or not script.strip()
    ):
        return []

    units: list[tuple[str, bool, int, tuple[str, ...]]] = []
    for subcmd, subcmd_bg in _extract_shell_subcommands_with_sep(script):
        eff_bg = parent_backgrounded or subcmd_bg
        pipe_segs = _split_top_level(subcmd, mode="pipe")
        if not pipe_segs:
            continue

        if len(pipe_segs) == 1:
            seg = pipe_segs[0]
            compound = _unwrap_compound_segment_ex(seg)
            if compound is not None:
                inner, tail_redir, seg_bg = compound
                comp_bg = eff_bg or seg_bg
                if tail_redir:
                    for proc_subst in _extract_proc_substitutions(tail_redir):
                        units.extend(
                            _flatten_shell_script_units_ex(
                                proc_subst,
                                shell_depth=shell_depth,
                                compound_depth=compound_depth + 1,
                                parent_backgrounded=True,
                                outer_runner_prefixes=outer_runner_prefixes,
                            )
                        )
                inner_units = _flatten_shell_script_units_ex(
                    inner,
                    shell_depth=shell_depth,
                    compound_depth=compound_depth + 1,
                    parent_backgrounded=comp_bg,
                    outer_runner_prefixes=outer_runner_prefixes,
                )
                units.extend(inner_units)
                if tail_redir and (
                    not inner_units
                    or not all(
                        _subcommand_is_verify(u, depth=d) for u, _, d, _ in inner_units
                    )
                    or _has_unquoted_non_dev_file_redir(tail_redir, allow_stdout_log=True)
                    or _proc_subst_has_mutating_edit(
                        tail_redir,
                        shell_depth=shell_depth,
                        compound_depth=compound_depth + 1,
                    )
                ):
                    units.append((f": {tail_redir}", comp_bg, shell_depth, outer_runner_prefixes))
                continue

            for subst in _extract_cmd_substitutions(seg):
                units.extend(
                    _flatten_shell_script_units_ex(
                        subst,
                        shell_depth=shell_depth,
                        compound_depth=compound_depth + 1,
                        parent_backgrounded=eff_bg,
                        outer_runner_prefixes=outer_runner_prefixes,
                    )
                )
            for proc_subst in _extract_proc_substitutions(seg):
                units.extend(
                    _flatten_shell_script_units_ex(
                        proc_subst,
                        shell_depth=shell_depth,
                        compound_depth=compound_depth + 1,
                        parent_backgrounded=True,
                        outer_runner_prefixes=outer_runner_prefixes,
                    )
                )

            tokens = _unwrap_verify_tokens_for_check(
                _tokenize_shell_tokens(_strip_unquoted_shell_redirs(seg))
            )
            nested_script = (
                _extract_nested_shell_script(tokens)
                if shell_depth < _MAX_NESTED_SHELL_DEPTH
                else None
            )
            if nested_script is not None:
                seg_prefixes = _extract_outer_runner_prefixes(seg)
                nested_units = _flatten_shell_script_units_ex(
                    nested_script,
                    shell_depth=shell_depth + 1,
                    compound_depth=compound_depth,
                    parent_backgrounded=eff_bg,
                    outer_runner_prefixes=(*outer_runner_prefixes, *seg_prefixes),
                )
                units.extend(nested_units)
                nested_all_verify = bool(nested_units) and all(
                    _subcommand_is_verify(u, depth=d) and not bg
                    for u, bg, d, _ in nested_units
                )
                if _nested_outer_redir_is_mutating(
                    seg,
                    nested_all_verify=nested_all_verify,
                    shell_depth=shell_depth,
                    compound_depth=compound_depth,
                ):
                    units.append(
                        (": > _outer_redir_", eff_bg, shell_depth, outer_runner_prefixes)
                    )
                continue

            units.append((seg, eff_bg, shell_depth, outer_runner_prefixes))
            continue

        # Pipeline with multiple `|` segments: expand any compound/nested `-c` segments
        # and command substitutions, while keeping pure simple pipelines (e.g.
        # `pytest -q | tee test.log` or `git status | grep commit`) intact as one unit.
        has_special_seg = any(
            _unwrap_compound_segment_ex(seg) is not None
            or (
                shell_depth < _MAX_NESTED_SHELL_DEPTH
                and _extract_nested_shell_script(
                    _unwrap_verify_tokens_for_check(
                        _tokenize_shell_tokens(_strip_unquoted_shell_redirs(seg))
                    )
                )
                is not None
            )
            for seg in pipe_segs
        )
        should_split_verify_pipe = (
            not has_special_seg
            and _subcommand_is_verify(pipe_segs[0], depth=shell_depth)
            and any(
                not _is_tee_sink_subcommand(seg)
                and _subcommand_is_mutating_edit(seg, depth=shell_depth)
                for seg in pipe_segs[1:]
            )
        )
        should_split_commit_pipe = (
            not has_special_seg
            and any(
                _pipe_segment_has_git_commit(
                    seg, shell_depth=shell_depth, compound_depth=compound_depth
                )
                for seg in pipe_segs
            )
            and any(_subcommand_is_mutating_edit(seg, depth=shell_depth) for seg in pipe_segs)
        )
        if not has_special_seg and not should_split_verify_pipe and not should_split_commit_pipe:
            for seg in pipe_segs:
                for subst in _extract_cmd_substitutions(seg):
                    units.extend(
                        _flatten_shell_script_units_ex(
                            subst,
                            shell_depth=shell_depth,
                            compound_depth=compound_depth + 1,
                            parent_backgrounded=eff_bg,
                            outer_runner_prefixes=outer_runner_prefixes,
                        )
                    )
                for proc_subst in _extract_proc_substitutions(seg):
                    units.extend(
                        _flatten_shell_script_units_ex(
                            proc_subst,
                            shell_depth=shell_depth,
                            compound_depth=compound_depth + 1,
                            parent_backgrounded=True,
                            outer_runner_prefixes=outer_runner_prefixes,
                        )
                    )
            units.append((subcmd, eff_bg, shell_depth, outer_runner_prefixes))
            continue

        upstream_verified = False
        for seg_idx, seg in enumerate(pipe_segs):
            downstream_has_commit = any(
                _pipe_segment_has_git_commit(
                    s, shell_depth=shell_depth, compound_depth=compound_depth
                )
                for s in pipe_segs[seg_idx + 1 :]
            )
            compound = _unwrap_compound_segment_ex(seg)
            if compound is not None:
                inner, tail_redir, seg_bg = compound
                comp_bg = eff_bg or seg_bg
                inner_units = _flatten_shell_script_units_ex(
                    inner,
                    shell_depth=shell_depth,
                    compound_depth=compound_depth + 1,
                    parent_backgrounded=comp_bg,
                    outer_runner_prefixes=outer_runner_prefixes,
                )
                if (
                    upstream_verified
                    and not downstream_has_commit
                    and inner_units
                    and not tail_redir
                    and all(_is_tee_sink_subcommand(u) for u, _, _, _ in inner_units)
                ):
                    continue
                tail_proc_units: list[tuple[str, bool, int, tuple[str, ...]]] = []
                if tail_redir:
                    for proc_subst in _extract_proc_substitutions(tail_redir):
                        tail_proc_units.extend(
                            _flatten_shell_script_units_ex(
                                proc_subst,
                                shell_depth=shell_depth,
                                compound_depth=compound_depth + 1,
                                parent_backgrounded=True,
                                outer_runner_prefixes=outer_runner_prefixes,
                            )
                        )
                units.extend(tail_proc_units)
                tail_proc_has_hazard = any(
                    _subcommand_is_mutating_edit(u, depth=d)
                    or _simple_subcommand_has_git_commit(u, depth=d)
                    or (bg and _subcommand_is_verify(u, depth=d))
                    for u, bg, d, _ in tail_proc_units
                )
                units.extend(inner_units)
                inner_all_verify = bool(inner_units) and all(
                    _subcommand_is_verify(u, depth=d) and not bg
                    for u, bg, d, _ in inner_units
                )
                has_mut_tail = False
                if tail_redir and (
                    not inner_all_verify
                    or _has_unquoted_non_dev_file_redir(tail_redir, allow_stdout_log=True)
                    or _proc_subst_has_mutating_edit(
                        tail_redir,
                        shell_depth=shell_depth,
                        compound_depth=compound_depth + 1,
                    )
                ):
                    tail_unit = f": {tail_redir}"
                    units.append((tail_unit, comp_bg, shell_depth, outer_runner_prefixes))
                    has_mut_tail = _subcommand_is_mutating_edit(tail_unit, depth=shell_depth)
                if seg_idx == 0:
                    upstream_verified = (
                        inner_all_verify and not has_mut_tail and not tail_proc_has_hazard
                    )
                elif (
                    has_mut_tail
                    or tail_proc_has_hazard
                    or any(
                        _subcommand_is_mutating_edit(u, depth=d)
                        or _simple_subcommand_has_git_commit(u, depth=d)
                        or (bg and _subcommand_is_verify(u, depth=d))
                        for u, bg, d, _ in inner_units
                    )
                ):
                    upstream_verified = False
                elif inner_all_verify:
                    upstream_verified = True
                continue
            subst_units: list[tuple[str, bool, int, tuple[str, ...]]] = []
            for subst in _extract_cmd_substitutions(seg):
                subst_units.extend(
                    _flatten_shell_script_units_ex(
                        subst,
                        shell_depth=shell_depth,
                        compound_depth=compound_depth + 1,
                        parent_backgrounded=eff_bg,
                        outer_runner_prefixes=outer_runner_prefixes,
                    )
                )
            for proc_subst in _extract_proc_substitutions(seg):
                subst_units.extend(
                    _flatten_shell_script_units_ex(
                        proc_subst,
                        shell_depth=shell_depth,
                        compound_depth=compound_depth + 1,
                        parent_backgrounded=True,
                        outer_runner_prefixes=outer_runner_prefixes,
                    )
                )
            units.extend(subst_units)
            subst_has_hazard = any(
                _subcommand_is_mutating_edit(u, depth=d)
                or _simple_subcommand_has_git_commit(u, depth=d)
                or (bg and _subcommand_is_verify(u, depth=d))
                for u, bg, d, _ in subst_units
            )
            tokens = _unwrap_verify_tokens_for_check(
                _tokenize_shell_tokens(_strip_unquoted_shell_redirs(seg))
            )
            nested_script = (
                _extract_nested_shell_script(tokens)
                if shell_depth < _MAX_NESTED_SHELL_DEPTH
                else None
            )
            if nested_script is not None:
                seg_prefixes = _extract_outer_runner_prefixes(seg)
                nested_units = _flatten_shell_script_units_ex(
                    nested_script,
                    shell_depth=shell_depth + 1,
                    compound_depth=compound_depth,
                    parent_backgrounded=eff_bg,
                    outer_runner_prefixes=(*outer_runner_prefixes, *seg_prefixes),
                )
                units.extend(nested_units)
                nested_all_verify = bool(nested_units) and all(
                    _subcommand_is_verify(u, depth=d) and not bg
                    for u, bg, d, _ in nested_units
                )
                has_outer_file_redir = _nested_outer_redir_is_mutating(
                    seg,
                    nested_all_verify=nested_all_verify,
                    shell_depth=shell_depth,
                    compound_depth=compound_depth,
                )
                if has_outer_file_redir:
                    units.append(
                        (": > _outer_redir_", eff_bg, shell_depth, outer_runner_prefixes)
                    )
                if seg_idx == 0:
                    upstream_verified = (
                        nested_all_verify
                        and not subst_has_hazard
                        and not has_outer_file_redir
                    )
                elif (
                    subst_has_hazard
                    or has_outer_file_redir
                    or any(
                        _subcommand_is_mutating_edit(u, depth=d)
                        or _simple_subcommand_has_git_commit(u, depth=d)
                        or (bg and _subcommand_is_verify(u, depth=d))
                        for u, bg, d, _ in nested_units
                    )
                ):
                    upstream_verified = False
                elif nested_all_verify:
                    upstream_verified = True
            elif (
                upstream_verified
                and not downstream_has_commit
                and not subst_has_hazard
                and _is_tee_sink_subcommand(seg)
            ):
                # Suppress downstream `tee` logger sinks fed exclusively by verify commands.
                continue
            else:
                units.append((seg, eff_bg, shell_depth, outer_runner_prefixes))
                is_seg_verify = (not eff_bg) and _subcommand_is_verify(seg, depth=shell_depth)
                if seg_idx == 0:
                    upstream_verified = is_seg_verify and not subst_has_hazard
                elif (
                    subst_has_hazard
                    or _subcommand_is_mutating_edit(seg, depth=shell_depth)
                    or _simple_subcommand_has_git_commit(seg, depth=shell_depth)
                    or (eff_bg and _subcommand_is_verify(seg, depth=shell_depth))
                ):
                    upstream_verified = False
                elif is_seg_verify:
                    upstream_verified = True

    return units


def _flatten_shell_script_units(
    script: str,
    *,
    shell_depth: int = 0,
    compound_depth: int = 0,
    parent_backgrounded: bool = False,
) -> list[tuple[str, bool, int]]:
    """Flatten subshells, brace groups, substitutions, and ``-c`` scripts with metadata.

    Returns ``(unit_subcommand, is_backgrounded, unit_shell_depth)`` tuples in execution order.
    """
    return [
        (unit, is_bg, unit_depth)
        for unit, is_bg, unit_depth, _ in _flatten_shell_script_units_ex(
            script,
            shell_depth=shell_depth,
            compound_depth=compound_depth,
            parent_backgrounded=parent_backgrounded,
        )
    ]


def _flatten_shell_script(
    script: str,
    *,
    shell_depth: int = 0,
    compound_depth: int = 0,
) -> list[str]:
    """Recursively flatten subshells, brace groups, substitutions, and ``-c`` scripts in order."""
    return [
        unit
        for unit, _, _ in _flatten_shell_script_units(
            script,
            shell_depth=shell_depth,
            compound_depth=compound_depth,
        )
    ]


def _tokens_are_git_commit(tokens: Sequence[str], *, depth: int = 0) -> bool:
    """Return True when unwrapped command tokens invoke ``git ... commit`` or nested ``-c``."""
    unwrapped = _unwrap_verify_tokens_for_check(tokens)
    if not unwrapped:
        return False

    if depth < _MAX_NESTED_SHELL_DEPTH:
        nested_script = _extract_nested_shell_script(unwrapped)
        if nested_script is not None:
            return _command_has_git_commit(nested_script, depth=depth + 1)

    cmd_leaf = unwrapped[0].lower().rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if cmd_leaf != "git":
        return False

    # Skip git global options (2-token flags like `-C dir` and 1-token flags like `--no-pager`,
    # `--git-dir=...`, `-Cdir`) to inspect only the first positional git subcommand.
    idx = 1
    n = len(unwrapped)
    while idx < n:
        tok = unwrapped[idx]
        if tok == "--":
            return False
        if tok in _GIT_GLOBAL_VALUE_FLAGS:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        return tok.lower() == "commit"
    return False


def _simple_subcommand_has_git_commit(subcmd: str, *, depth: int = 0) -> bool:
    """Return True if any direct pipe segment in flattened ``subcmd`` runs ``git commit``."""
    for pipe_seg in _split_top_level(subcmd, mode="pipe"):
        tokens = _tokenize_shell_tokens(_strip_unquoted_shell_redirs(pipe_seg))
        if _tokens_are_git_commit(tokens, depth=depth):
            return True
    return False


def _subcommand_has_git_commit(subcmd: str, *, depth: int = 0) -> bool:
    """Return True if ``subcmd`` (or any nested group/substitution) executes ``git commit``."""
    if depth > _MAX_NESTED_SHELL_DEPTH or not subcmd.strip():
        return False
    for unit, _, unit_depth in _flatten_shell_script_units(subcmd, shell_depth=depth):
        if _simple_subcommand_has_git_commit(unit, depth=unit_depth):
            return True
    return False


def _command_has_git_commit(command: str, *, depth: int = 0) -> bool:
    """Return True if any subcommand in a shell command executes ``git commit``."""
    if depth > _MAX_NESTED_SHELL_DEPTH or not command.strip():
        return False
    for unit, _, unit_depth in _flatten_shell_script_units(command, shell_depth=depth):
        if _simple_subcommand_has_git_commit(unit, depth=unit_depth):
            return True
    return False


def _is_commit_action(
    tc: StoredToolCall,
    raw_args: Mapping[str, Any] | str | None,
) -> bool:
    """Return True if a tool call performs a git commit via tool name or shell tokens."""
    if _is_commit_tool_name(tc.tool_name):
        return True

    cmd_text = _extract_shell_command_text(tc, raw_args)
    if cmd_text is None:
        return False
    return _command_has_git_commit(cmd_text)


def _lookup_tool_args(
    tc: StoredToolCall,
    resolved_tool_args: Mapping[str, Mapping[str, Any] | str],
    pos_tool_args: Mapping[tuple[int, int], Mapping[str, Any] | str],
) -> Mapping[str, Any] | str | None:
    """Resolve raw arguments by ``call_id`` first, falling back to ``(step_idx, tc_idx)``."""
    if tc.call_id in resolved_tool_args:
        return resolved_tool_args[tc.call_id]
    tc_idx = _extract_tc_idx(tc.call_id, trial_id=tc.trial_id, step_idx=tc.step_idx)
    if tc_idx is None:
        return None
    return pos_tool_args.get((tc.step_idx, tc_idx))


_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$", re.DOTALL)
_NICE_VALUE_FLAGS: frozenset[str] = frozenset({"-n", "--adjustment"})
_IONICE_VALUE_FLAGS: frozenset[str] = frozenset(
    {"-c", "-n", "-p", "--class", "--classdata", "--pid"}
)
_IONICE_SHORT_VALUE_CHARS: frozenset[str] = frozenset({"c", "n", "p"})
_TIMEOUT_LONG_VALUE_FLAGS: frozenset[str] = frozenset({"--kill-after", "--signal"})
_TIMEOUT_SHORT_VALUE_CHARS: frozenset[str] = frozenset({"k", "s"})
_STDBUF_VALUE_FLAGS: frozenset[str] = frozenset(
    {"-i", "-o", "-e", "--input", "--output", "--error"}
)
_STDBUF_SHORT_VALUE_CHARS: frozenset[str] = frozenset({"i", "o", "e"})
_NPX_VALUE_FLAGS: frozenset[str] = frozenset(
    {"-p", "--package", "-c", "--call", "--userconfig"}
)
_BUNX_VALUE_FLAGS: frozenset[str] = frozenset({"-p", "--package"})
_VERIFY_RUNNER_VALUE_FLAGS: frozenset[str] = _SHELL_RUNNER_VALUE_FLAGS | frozenset(
    {
        "--from",
        "-w",
        "--with-editable",
        "--with-requirements",
        "--env-file",
        "--package",
        "--only-group",
        "--no-extra",
        "--no-group",
        "--index",
        "--default-index",
        "-i",
        "--index-url",
        "--extra-index-url",
        "-f",
        "--find-links",
        "--index-strategy",
        "--keyring-provider",
        "-P",
        "--upgrade-package",
        "--resolution",
        "--prerelease",
        "--fork-strategy",
        "--exclude-newer",
        "--exclude-newer-package",
        "--reinstall-package",
        "--link-mode",
        "--config-setting",
        "--config-settings-package",
        "--no-build-isolation-package",
        "--no-build-package",
        "--no-binary-package",
        "--cache-dir",
        "--refresh-package",
        "--color",
        "--allow-insecure-host",
        "--config-file",
    }
)
_UV_RUN_BOOL_SHORT_FLAGS: frozenset[str] = frozenset({"s", "U", "n", "q", "v", "h"})
_UV_RUN_VALUE_SHORT_FLAGS: frozenset[str] = frozenset({"w", "P", "C", "p", "i", "f"})
_PYTHON_RUNNER_GLOBAL_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--directory",
        "-C",
        "--project",
        "-P",
        "--config-file",
        "--config",
        "-c",
        "--cache-dir",
        "--python",
        "-p",
        "--color",
        "--allow-insecure-host",
    }
)
_JS_PM_COMMON_GLOBAL_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-C",
        "--dir",
        "--cwd",
        "--prefix",
        "--userconfig",
        "--script-shell",
        "--loglevel",
        "--env-file",
        "--registry",
        "--cache",
    }
)
_NPM_GLOBAL_VALUE_FLAGS: frozenset[str] = _JS_PM_COMMON_GLOBAL_VALUE_FLAGS | frozenset(
    {"--workspace", "-w"}
)
_PNPM_GLOBAL_VALUE_FLAGS: frozenset[str] = _JS_PM_COMMON_GLOBAL_VALUE_FLAGS | frozenset(
    {"--filter", "-F", "--filter-prod"}
)
_YARN_GLOBAL_VALUE_FLAGS: frozenset[str] = _JS_PM_COMMON_GLOBAL_VALUE_FLAGS | frozenset(
    {"--filter", "-F"}
)
_BUN_GLOBAL_VALUE_FLAGS: frozenset[str] = _JS_PM_COMMON_GLOBAL_VALUE_FLAGS | frozenset(
    {"--filter", "-F", "--config", "-c"}
)
_JS_PM_GLOBAL_VALUE_FLAGS_BY_CMD: dict[str, frozenset[str]] = {
    "npm": _NPM_GLOBAL_VALUE_FLAGS,
    "pnpm": _PNPM_GLOBAL_VALUE_FLAGS,
    "yarn": _YARN_GLOBAL_VALUE_FLAGS,
    "bun": _BUN_GLOBAL_VALUE_FLAGS,
}
_NPM_EXEC_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-p",
        "--package",
        "-w",
        "--workspace",
        "-c",
        "--call",
        "--prefix",
        "-C",
        "--userconfig",
        "--cache",
        "--registry",
        "--script-shell",
        "--loglevel",
        "--env-file",
        "--cwd",
        "--dir",
    }
)
_NPM_EXEC_BOOL_FLAGS: frozenset[str] = frozenset(
    {
        "-y",
        "--yes",
        "-n",
        "--no",
        "-ws",
        "--workspaces",
        "--include-workspace-root",
        "-q",
        "--quiet",
        "-s",
        "--silent",
        "--no-workspaces",
        "--offline",
        "--prefer-offline",
        "--ignore-scripts",
        "--timing",
    }
)
_NPM_EXEC_SHORT_VALUE_CHARS: frozenset[str] = frozenset({"p", "w", "c", "C"})
_PNPM_EXEC_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--filter",
        "-F",
        "--filter-prod",
        "-C",
        "--dir",
        "--workspace-concurrency",
        "--filter-hover",
        "--loglevel",
        "--config",
        "--store-dir",
        "--virtual-store-dir",
        "--modules-dir",
        "--registry",
        "--prefix",
        "--env-file",
        "--cwd",
    }
)
_PNPM_EXEC_BOOL_FLAGS: frozenset[str] = frozenset(
    {
        "-r",
        "--recursive",
        "--parallel",
        "-w",
        "--workspace-root",
        "-c",
        "--shell-mode",
        "-s",
        "--silent",
        "--aggregate-output",
        "--stream",
        "--resume-from",
        "--no-bail",
        "--color",
        "--no-color",
    }
)
_PNPM_EXEC_SHORT_VALUE_CHARS: frozenset[str] = frozenset({"F", "C"})
_YARN_EXEC_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--cwd",
        "--filter",
        "-F",
        "--config",
        "--registry",
        "-C",
        "--dir",
        "--env-file",
        "--prefix",
        "--loglevel",
    }
)
_YARN_EXEC_BOOL_FLAGS: frozenset[str] = frozenset(
    {"-s", "--silent", "--parallel", "--verbose", "--no-progress"}
)
_YARN_EXEC_SHORT_VALUE_CHARS: frozenset[str] = frozenset({"F", "C"})
_BUN_EXEC_VALUE_FLAGS: frozenset[str] = _YARN_EXEC_VALUE_FLAGS | frozenset({"-c"})
_BUN_EXEC_BOOL_FLAGS: frozenset[str] = _YARN_EXEC_BOOL_FLAGS
_BUN_EXEC_SHORT_VALUE_CHARS: frozenset[str] = frozenset({"F", "C", "c"})
_MAKE_MANDATORY_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-C",
        "--directory",
        "-E",
        "--eval",
        "-f",
        "--file",
        "--makefile",
        "-I",
        "--include-dir",
        "-o",
        "--old-file",
        "--assume-old",
        "-W",
        "--what-if",
        "--new-file",
        "--assume-new",
    }
)
_MAKE_MANDATORY_SHORT_VALUE_CHARS: frozenset[str] = frozenset({"C", "E", "f", "I", "o", "W"})
_MAKE_OPTIONAL_NUM_VALUE_CHARS: frozenset[str] = frozenset({"j", "l"})
_MAKE_OPTIONAL_NUM_LONG_FLAGS: frozenset[str] = frozenset(
    {"--jobs", "--load-average", "--max-load"}
)
_MAKE_NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")
_MVN_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-f",
        "--file",
        "-s",
        "--settings",
        "-gs",
        "--global-settings",
        "-t",
        "--toolchains",
        "-gt",
        "--global-toolchains",
        "-T",
        "--threads",
        "-P",
        "--activate-profiles",
        "-pl",
        "--projects",
        "-rf",
        "--resume-from",
        "-l",
        "--log-file",
        "-D",
        "--define",
    }
)
_GRADLE_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-b",
        "--build-file",
        "-c",
        "--settings-file",
        "-p",
        "--project-dir",
        "-g",
        "--gradle-user-home",
        "-I",
        "--init-script",
        "-x",
        "--exclude-task",
        "--tests",
        "--console",
        "--warning-mode",
        "-D",
        "--system-prop",
        "-P",
        "--project-prop",
    }
)
_RUFF_GLOBAL_VALUE_FLAGS: frozenset[str] = frozenset({"--config", "--color"})
_RUFF_FORMAT_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--config",
        "--color",
        "--stdin-filename",
        "--range",
        "--target-version",
        "--line-length",
        "--extension",
    }
)
_BLACK_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-c",
        "--code",
        "-l",
        "--line-length",
        "-t",
        "--target-version",
        "--pyi",
        "--ipynb",
        "--include",
        "--exclude",
        "--extend-exclude",
        "--force-exclude",
        "--stdin-filename",
        "-W",
        "--workers",
        "--config",
    }
)
_ISORT_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-w",
        "--line-length",
        "-m",
        "--multi-line",
        "-p",
        "--project",
        "--src",
        "--skip",
        "-s",
        "--skip-glob",
        "--settings-path",
        "--sp",
        "--settings-file",
        "--settings",
        "--profile",
        "-l",
    }
)
_CARGO_GLOBAL_VALUE_FLAGS: frozenset[str] = frozenset(
    {"-C", "--config", "--color", "-Z", "--explain"}
)
_GO_GLOBAL_VALUE_FLAGS: frozenset[str] = frozenset({"-C"})
_PYTHON_M_CANON_RE = re.compile(r"(^|\s)python(?:\d+(?:\.\d+)*)?(?=\s+-m\b)")
_SHELL_PY_VERSION_MOD_PATTERN_RE = re.compile(
    r"^(?:[a-z0-9_]+\s+)*python\d+(?:\.\d+)*\s+-m\s+[a-z0-9_]+(?:\s+[a-z0-9_-]+)*$"
)


def _is_dotted_python_module_pattern(req_pattern: str) -> bool:
    """Return True if ``req_pattern`` is a dotted python ``-m`` rule (``python3.12 -m pytest``)."""
    collapsed = " ".join(req_pattern.strip().lower().split())
    return bool(_SHELL_PY_VERSION_MOD_PATTERN_RE.fullmatch(collapsed))


def _canonicalize_python_m_phrase(phrase: str) -> str:
    """Canonicalize ``python3 -m`` / ``python3.12 -m`` prefixes to ``python -m``."""
    return _PYTHON_M_CANON_RE.sub(r"\1python", phrase)


def _consume_short_flag_cluster(
    tok: str,
    next_available: bool,
    *,
    value_chars: frozenset[str],
) -> int:
    """Return token count consumed by a POSIX short-flag cluster (``1`` or ``2``)."""
    short = tok[1:]
    for pos, ch in enumerate(short):
        if ch in value_chars:
            return 2 if (pos == len(short) - 1 and next_available) else 1
    return 1


def _strip_verify_env_wrappers_with_meta(
    tokens_with_meta: Sequence[tuple[str, bool]],
) -> list[tuple[str, bool]]:
    """Strip leading env assignments and process wrappers while preserving proc-subst tags."""
    cur = list(tokens_with_meta)
    split_expansions = 0
    while cur:
        # Strip pure env/process wrappers without stripping runner prefixes like `uv run`.
        tok, tok_is_proc = cur[0]
        if tok_is_proc:
            break
        if _ENV_ASSIGN_RE.match(tok):
            cur = cur[1:]
            continue
        tok_leaf = tok.lower().replace("\\", "/").rsplit("/", 1)[-1]
        if tok_leaf == "nohup":
            idx = 1
            if idx < len(cur) and cur[idx][0] == "--":
                idx += 1
            cur = cur[idx:]
            continue
        if tok_leaf == "command":
            idx = 1
            n = len(cur)
            while idx < n:
                flag = cur[idx][0]
                if flag == "--":
                    idx += 1
                    break
                if flag == "-p":
                    idx += 1
                    continue
                break
            cur = cur[idx:]
            continue
        if tok_leaf == "env":
            idx = 1
            n = len(cur)
            while idx < n:
                flag = cur[idx][0]
                if flag == "--":
                    idx += 1
                    break
                if flag == "--split-string":
                    split_arg = cur[idx + 1][0] if idx + 1 < n else ""
                    consumed = 2 if idx + 1 < n else 1
                    if split_expansions < 16:
                        split_expansions += 1
                        split_tokens = [
                            (w, False) for w in _tokenize_shell_tokens(split_arg)
                        ]
                        cur = [*cur[:idx], *split_tokens, *cur[idx + consumed :]]
                        n = len(cur)
                        continue
                    idx += consumed
                    continue
                if flag.startswith("--split-string="):
                    split_arg = flag[len("--split-string=") :]
                    if split_expansions < 16:
                        split_expansions += 1
                        split_tokens = [
                            (w, False) for w in _tokenize_shell_tokens(split_arg)
                        ]
                        cur = [*cur[:idx], *split_tokens, *cur[idx + 1 :]]
                        n = len(cur)
                        continue
                    idx += 1
                    continue
                if flag in {"--unset", "--chdir"}:
                    idx += 2 if idx + 1 < n else 1
                    continue
                if flag.startswith(("--unset=", "--chdir=")):
                    idx += 1
                    continue
                if flag in {"--ignore-environment", "--null", "--debug"}:
                    idx += 1
                    continue
                if flag.startswith("-") and not flag.startswith("--") and len(flag) > 1:
                    short = flag[1:]
                    consumed = 0
                    split_arg_short: str | None = None
                    for pos, ch in enumerate(short):
                        if ch in {"i", "0", "v"}:
                            continue
                        if ch == "S":
                            if pos < len(short) - 1:
                                split_arg_short = short[pos + 1 :]
                                consumed = 1
                            else:
                                split_arg_short = cur[idx + 1][0] if idx + 1 < n else ""
                                consumed = 2 if idx + 1 < n else 1
                            break
                        if ch in {"u", "C"}:
                            consumed = 2 if (pos == len(short) - 1 and idx + 1 < n) else 1
                            break
                        consumed = -1
                        break
                    if split_arg_short is not None:
                        if split_expansions < 16:
                            split_expansions += 1
                            split_tokens = [
                                (w, False) for w in _tokenize_shell_tokens(split_arg_short)
                            ]
                            cur = [*cur[:idx], *split_tokens, *cur[idx + consumed :]]
                            n = len(cur)
                            continue
                        idx += consumed
                        continue
                    if consumed == 0:
                        consumed = 1
                    if consumed > 0:
                        idx += consumed
                        continue
                break
            cur = cur[idx:]
            continue
        if tok_leaf == "timeout":
            idx = 1
            n = len(cur)
            saw_double_dash = False
            while idx < n and cur[idx][0].startswith("-"):
                flag = cur[idx][0]
                idx += 1
                if flag == "--":
                    saw_double_dash = True
                    break
                if flag.startswith("--"):
                    if flag in _TIMEOUT_LONG_VALUE_FLAGS and idx < n:
                        idx += 1
                elif len(flag) > 1:
                    extra = _consume_short_flag_cluster(
                        flag, idx < n, value_chars=_TIMEOUT_SHORT_VALUE_CHARS
                    )
                    if extra == 2:
                        idx += 1
            if idx < n:
                idx += 1
            if not saw_double_dash and idx < n and cur[idx][0] == "--":
                idx += 1
            cur = cur[idx:]
            continue
        if tok_leaf == "nice":
            idx = 1
            n = len(cur)
            while idx < n and cur[idx][0].startswith("-"):
                flag = cur[idx][0]
                idx += 1
                if flag == "--":
                    break
                if flag in _NICE_VALUE_FLAGS and idx < n:
                    idx += 1
            cur = cur[idx:]
            continue
        if tok_leaf == "ionice":
            idx = 1
            n = len(cur)
            while idx < n and cur[idx][0].startswith("-"):
                flag = cur[idx][0]
                idx += 1
                if flag == "--":
                    break
                if flag.startswith("--"):
                    if flag in _IONICE_VALUE_FLAGS and idx < n:
                        idx += 1
                elif len(flag) > 1:
                    extra = _consume_short_flag_cluster(
                        flag, idx < n, value_chars=_IONICE_SHORT_VALUE_CHARS
                    )
                    if extra == 2:
                        idx += 1
            cur = cur[idx:]
            continue
        if tok_leaf == "stdbuf":
            idx = 1
            n = len(cur)
            while idx < n and cur[idx][0].startswith("-"):
                flag = cur[idx][0]
                idx += 1
                if flag == "--":
                    break
                if flag.startswith("--"):
                    if flag in _STDBUF_VALUE_FLAGS and idx < n:
                        idx += 1
                elif len(flag) > 1:
                    extra = _consume_short_flag_cluster(
                        flag, idx < n, value_chars=_STDBUF_SHORT_VALUE_CHARS
                    )
                    if extra == 2:
                        idx += 1
            cur = cur[idx:]
            continue
        break
    return cur


def _strip_verify_env_wrappers(tokens: Sequence[str]) -> list[str]:
    """Strip leading env assignments and process wrappers (``env``, ``nice``, ``timeout``, etc.)."""
    return [
        tok
        for tok, _ in _strip_verify_env_wrappers_with_meta([(tok, False) for tok in tokens])
    ]


def _strip_verify_wrappers_and_leading_redirs_with_meta(
    tokens_with_meta: Sequence[tuple[str, bool]],
) -> list[tuple[str, bool]]:
    """Strip leading redirections and pure env/process wrappers while keeping proc-subst tags."""
    cur_tokens = _strip_verify_env_wrappers_with_meta(tokens_with_meta)
    while cur_tokens:
        tok, tok_is_proc = cur_tokens[0]
        if not tok_is_proc and _LEADING_REDIR_OP_ONLY_RE.match(tok):
            cur_tokens = _strip_verify_env_wrappers_with_meta(cur_tokens[2:])
            continue
        if not tok_is_proc and _LEADING_REDIR_ATTACHED_RE.match(tok):
            cur_tokens = _strip_verify_env_wrappers_with_meta(cur_tokens[1:])
            continue
        break
    return cur_tokens


def _strip_verify_wrappers_and_leading_redirs(tokens: Sequence[str]) -> list[str]:
    """Strip leading redirections and pure env/process wrappers while keeping runner prefixes."""
    return [
        tok
        for tok, _ in _strip_verify_wrappers_and_leading_redirs_with_meta(
            [(tok, False) for tok in tokens]
        )
    ]


def _extract_tool_subcommand_and_rest(
    tokens: Sequence[str],
    *,
    start_idx: int = 1,
    value_flags: frozenset[str] = frozenset(),
    allow_plus_toolchain: bool = False,
    allow_double_dash_operand: bool = False,
) -> tuple[str, list[str]] | None:
    """Return ``(subcommand_lower, remaining_tokens)`` after skipping global CLI flags."""
    idx = start_idx
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if tok == "--":
            if allow_double_dash_operand and idx + 1 < n:
                return tokens[idx + 1].lower(), list(tokens[idx + 2 :])
            return None
        if allow_plus_toolchain and tok.startswith("+") and len(tok) > 1:
            idx += 1
            continue
        if tok in value_flags:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        return tok.lower(), list(tokens[idx + 1 :])
    return None


def _extract_positional_targets(
    tokens: Sequence[str],
    *,
    value_flags: frozenset[str] = frozenset(),
) -> list[str]:
    """Return all lowercase positional non-``VAR=VAL`` targets/goals across an invocation."""
    targets: list[str] = []
    idx = 1
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if tok == "--":
            idx += 1
            while idx < n:
                if not _ENV_ASSIGN_RE.match(tokens[idx]):
                    targets.append(tokens[idx].lower())
                idx += 1
            break
        if _ENV_ASSIGN_RE.match(tok):
            idx += 1
            continue
        if tok in value_flags:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        targets.append(tok.lower())
        idx += 1
    return targets


_MVN_SKIP_PROPS: frozenset[str] = frozenset({"skipTests", "maven.test.skip"})
_MAKE_DRY_RUN_LONG_FLAGS: frozenset[str] = frozenset(
    {"--dry-run", "--just-print", "--recon", "--question"}
)
_MAKE_DRY_RUN_SHORT_CHARS: frozenset[str] = frozenset({"n", "q"})


def _is_mvn_skip_prop(prop: str) -> bool:
    """Return True if a Maven ``-D`` property disables test execution."""
    if "=" in prop:
        key, val = prop.split("=", 1)
        return key in _MVN_SKIP_PROPS and val.lower() == "true"
    return prop in _MVN_SKIP_PROPS


def _mvn_skips_tests(tokens: Sequence[str]) -> bool:
    """Return True when ``mvn`` carries ``-DskipTests`` or ``-Dmaven.test.skip=true``."""
    idx = 1
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if tok == "--":
            break
        if tok in {"-D", "--define"}:
            if idx + 1 < n and _is_mvn_skip_prop(tokens[idx + 1]):
                return True
            idx += 2
            continue
        if tok.startswith("-D") and len(tok) > 2:
            if _is_mvn_skip_prop(tok[2:]):
                return True
            idx += 1
            continue
        if tok.startswith("--define="):
            if _is_mvn_skip_prop(tok[len("--define=") :]):
                return True
            idx += 1
            continue
        if tok in _MVN_VALUE_FLAGS:
            idx += 2
            continue
        idx += 1
    return False


_GRADLE_SHORT_VALUE_CHARS: frozenset[str] = frozenset(
    {"b", "c", "p", "g", "I", "x", "D", "P"}
)
_GRADLE_VERIFY_TARGETS: frozenset[str] = frozenset({"test", "check"})


def _parse_gradle_targets_and_dry_run(tokens: Sequence[str]) -> tuple[list[str], bool]:
    """Return ``(filtered_targets, is_dry_run)`` for ``gradle``/``gradlew``."""
    targets: list[str] = []
    excluded: set[str] = set()
    is_dry_run = False
    idx = 1
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if tok == "--":
            idx += 1
            while idx < n:
                if not _ENV_ASSIGN_RE.match(tokens[idx]):
                    targets.append(tokens[idx].lower())
                idx += 1
            break
        if _ENV_ASSIGN_RE.match(tok):
            idx += 1
            continue
        if tok in {"-x", "--exclude-task"}:
            if idx + 1 < n:
                excluded.add(tokens[idx + 1].lower())
            idx += 2
            continue
        if tok.startswith("-x") and len(tok) > 2:
            excluded.add(tok[2:].lower())
            idx += 1
            continue
        if tok.startswith("--exclude-task="):
            excluded.add(tok[len("--exclude-task=") :].lower())
            idx += 1
            continue
        if tok == "--dry-run":
            is_dry_run = True
            idx += 1
            continue
        if tok in _GRADLE_VALUE_FLAGS:
            idx += 2
            continue
        if tok.startswith("--"):
            idx += 1
            continue
        if tok.startswith("-") and len(tok) > 1:
            short = tok[1:]
            consumed = 1
            for pos, ch in enumerate(short):
                if ch in _GRADLE_SHORT_VALUE_CHARS:
                    if pos == len(short) - 1 and idx + 1 < n:
                        consumed = 2
                    break
                if ch == "m":
                    is_dry_run = True
            idx += consumed
            continue
        targets.append(tok.lower())
        idx += 1
    if not excluded:
        return targets, is_dry_run
    excluded_norm = {ex.lstrip(":") for ex in excluded}
    filtered = [
        t for t in targets if t not in excluded and t.lstrip(":") not in excluded_norm
    ]
    return filtered, is_dry_run


def _extract_gradle_targets(tokens: Sequence[str]) -> list[str]:
    """Return active Gradle tasks (empty when ``--dry-run`` / ``-m`` is set)."""
    targets, is_dry_run = _parse_gradle_targets_and_dry_run(tokens)
    return [] if is_dry_run else targets


def _parse_make_targets_and_dry_run(tokens: Sequence[str]) -> tuple[list[str], bool]:
    """Return ``(targets, is_dry_run)`` for ``make``, skipping options and ``VAR=VAL`` overrides."""
    targets: list[str] = []
    is_dry_run = False
    idx = 1
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if tok == "--":
            idx += 1
            while idx < n:
                if not _ENV_ASSIGN_RE.match(tokens[idx]):
                    targets.append(tokens[idx].lower())
                idx += 1
            break
        if _ENV_ASSIGN_RE.match(tok):
            idx += 1
            continue
        if tok in _MAKE_MANDATORY_VALUE_FLAGS:
            idx += 2
            continue
        if tok in _MAKE_OPTIONAL_NUM_LONG_FLAGS:
            idx += 2 if (idx + 1 < n and _MAKE_NUM_RE.fullmatch(tokens[idx + 1])) else 1
            continue
        if tok in _MAKE_DRY_RUN_LONG_FLAGS:
            is_dry_run = True
            idx += 1
            continue
        if tok.startswith("--"):
            idx += 1
            continue
        if tok.startswith("-") and len(tok) > 1:
            short = tok[1:]
            consumed = 1
            for pos, ch in enumerate(short):
                if ch in _MAKE_MANDATORY_SHORT_VALUE_CHARS:
                    if pos == len(short) - 1 and idx + 1 < n:
                        consumed = 2
                    break
                if ch in _MAKE_OPTIONAL_NUM_VALUE_CHARS:
                    if (
                        pos == len(short) - 1
                        and idx + 1 < n
                        and _MAKE_NUM_RE.fullmatch(tokens[idx + 1])
                    ):
                        consumed = 2
                    break
                if ch in _MAKE_DRY_RUN_SHORT_CHARS:
                    is_dry_run = True
            idx += consumed
            continue
        targets.append(tok.lower())
        idx += 1
    return targets, is_dry_run


def _extract_make_targets(tokens: Sequence[str]) -> list[str]:
    """Return active ``make`` targets (empty when dry-run or question flags are present)."""
    targets, is_dry_run = _parse_make_targets_and_dry_run(tokens)
    return [] if is_dry_run else targets


def _extract_make_target(tokens: Sequence[str]) -> str | None:
    """Return the first target operand for ``make``, skipping options and ``VAR=VAL`` overrides."""
    targets = _extract_make_targets(tokens)
    return targets[0] if targets else None


def _has_check_flag(
    tokens: Sequence[str],
    *,
    value_flags: frozenset[str] = frozenset(),
) -> bool:
    """Return True if ``--check`` appears as an option before ``--`` (never as a flag value)."""
    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if tok == "--":
            return False
        if tok in value_flags:
            idx += 2
            continue
        if tok == "--check":
            return True
        idx += 1
    return False


def _parse_uv_run_args(
    rest_tokens: Sequence[str],
    *,
    is_uv: bool,
) -> tuple[str | None, int]:
    """Scan ``<runner> run`` flags, returning ``(uv_module_or_empty_or_None, next_idx)``."""
    idx = 0
    r_n = len(rest_tokens)
    while idx < r_n and rest_tokens[idx].startswith("-"):
        flag = rest_tokens[idx]
        idx += 1
        if flag == "--":
            break
        if is_uv:
            if flag in {"-m", "--module"}:
                if idx < r_n:
                    return rest_tokens[idx], idx + 1
                return "", idx
            if flag.startswith("--module="):
                return flag[len("--module=") :], idx
            if not flag.startswith("--") and len(flag) > 2 and "=" not in flag:
                short = flag[1:]
                if "m" in short and all(
                    ch in _UV_RUN_BOOL_SHORT_FLAGS or ch == "m" for ch in short
                ):
                    if idx < r_n:
                        return rest_tokens[idx], idx + 1
                    return "", idx
                if (
                    all(ch in _UV_RUN_BOOL_SHORT_FLAGS for ch in short[:-1])
                    and short[-1] in _UV_RUN_VALUE_SHORT_FLAGS
                    and idx < r_n
                ):
                    idx += 1
                    continue
        if flag in _VERIFY_RUNNER_VALUE_FLAGS and idx < r_n:
            idx += 1
    return None, idx


def _looks_like_inline_shell_script(text: str) -> bool:
    """Return True if ``text`` contains whitespace or shell metacharacters."""
    return any(ch.isspace() or ch in ";|&<>()`$\n" for ch in text)


def _unwrap_js_pm_exec_rest(
    cmd: str,
    rest_meta: Sequence[tuple[str, bool]],
) -> list[tuple[str, bool]]:
    """Scan post-``exec`` (or ``npx``) options up to ``--`` or the first non-flag command."""
    if cmd in {"npm", "npx"}:
        exec_value_flags = _NPM_EXEC_VALUE_FLAGS
        exec_bool_flags = _NPM_EXEC_BOOL_FLAGS
        short_value_chars = _NPM_EXEC_SHORT_VALUE_CHARS
    elif cmd == "pnpm":
        exec_value_flags = _PNPM_EXEC_VALUE_FLAGS
        exec_bool_flags = _PNPM_EXEC_BOOL_FLAGS
        short_value_chars = _PNPM_EXEC_SHORT_VALUE_CHARS
    elif cmd == "bun":
        exec_value_flags = _BUN_EXEC_VALUE_FLAGS
        exec_bool_flags = _BUN_EXEC_BOOL_FLAGS
        short_value_chars = _BUN_EXEC_SHORT_VALUE_CHARS
    else:
        exec_value_flags = _YARN_EXEC_VALUE_FLAGS
        exec_bool_flags = _YARN_EXEC_BOOL_FLAGS
        short_value_chars = _YARN_EXEC_SHORT_VALUE_CHARS

    idx = 0
    r_n = len(rest_meta)
    call_script: str | None = None
    shell_mode = False
    while idx < r_n:
        flag, is_proc = rest_meta[idx]
        if is_proc or not flag.startswith("-") or flag == "-":
            break
        idx += 1
        if flag == "--":
            break
        if cmd in {"npm", "npx"}:
            if flag in {"-c", "--call"}:
                if idx < r_n:
                    call_script = rest_meta[idx][0]
                    idx += 1
                continue
            if flag.startswith("--call="):
                call_script = flag[len("--call=") :]
                continue
        if cmd == "pnpm" and flag in {"-c", "--shell-mode"}:
            shell_mode = True
            continue
        if cmd == "bun" and flag == "-c":
            # `bun exec -c <file>` normally takes a bunfig path; if followed by an inline
            # shell command string (whitespace/metachars), unwrap it as a shell script.
            if idx < r_n:
                next_tok, next_is_proc = rest_meta[idx]
                if not next_is_proc and _looks_like_inline_shell_script(next_tok):
                    call_script = next_tok
                idx += 1
            continue
        if flag in exec_bool_flags:
            continue
        if flag in exec_value_flags:
            if idx < r_n:
                idx += 1
            continue
        if flag.startswith("--"):
            continue
        if len(flag) > 1:
            short = flag[1:]
            for pos, ch in enumerate(short):
                if cmd == "pnpm" and ch == "c":
                    shell_mode = True
                if ch in short_value_chars:
                    if cmd in {"npm", "npx"} and ch == "c":
                        if pos < len(short) - 1:
                            call_script = short[pos + 1 :]
                        elif idx < r_n:
                            call_script = rest_meta[idx][0]
                            idx += 1
                    elif cmd == "bun" and ch == "c":
                        if pos == len(short) - 1 and idx < r_n:
                            next_tok, next_is_proc = rest_meta[idx]
                            if not next_is_proc and _looks_like_inline_shell_script(next_tok):
                                call_script = next_tok
                            idx += 1
                    elif pos == len(short) - 1 and idx < r_n:
                        idx += 1
                    break

    if call_script is not None:
        return [("sh", False), ("-c", False), (call_script, False)] if call_script.strip() else []
    remaining = _strip_verify_env_wrappers_with_meta(rest_meta[idx:])
    if (
        (shell_mode or cmd == "bun")
        and remaining
        and not remaining[0][1]
        and _looks_like_inline_shell_script(remaining[0][0])
    ):
        return [("sh", False), ("-c", False), *remaining]
    return remaining


def _unwrap_one_verify_runner_layer_with_meta(
    tokens_with_meta: Sequence[tuple[str, bool]],
) -> list[tuple[str, bool]] | None:
    """Unwrap one runner layer while preserving proc-subst metadata."""
    if not tokens_with_meta:
        return None
    tokens = [tok for tok, _ in tokens_with_meta]
    cmd = tokens[0].lower().replace("\\", "/").rsplit("/", 1)[-1]
    n = len(tokens_with_meta)
    if cmd in {"uv", "poetry", "pdm", "pipenv"}:
        sub_info = _extract_tool_subcommand_and_rest(
            tokens, value_flags=_PYTHON_RUNNER_GLOBAL_VALUE_FLAGS
        )
        if sub_info is not None and sub_info[0] == "run":
            rest_len = len(sub_info[1])
            rest_start = n - rest_len
            rest_meta = list(tokens_with_meta[rest_start:])
            mod_name, next_idx = _parse_uv_run_args(
                [tok for tok, _ in rest_meta], is_uv=(cmd == "uv")
            )
            if mod_name is not None:
                if not mod_name:
                    return []
                return [
                    ("python", False),
                    ("-m", False),
                    (mod_name, False),
                    *rest_meta[next_idx:],
                ]
            return _strip_verify_env_wrappers_with_meta(rest_meta[next_idx:])
    if cmd == "npx":
        return _unwrap_js_pm_exec_rest("npx", tokens_with_meta[1:])
    if cmd in _JS_PM_GLOBAL_VALUE_FLAGS_BY_CMD:
        sub_info = _extract_tool_subcommand_and_rest(
            tokens, value_flags=_JS_PM_GLOBAL_VALUE_FLAGS_BY_CMD[cmd]
        )
        if sub_info is not None and sub_info[0] == "exec":
            rest_len = len(sub_info[1])
            rest_start = n - rest_len
            rest_meta = list(tokens_with_meta[rest_start:])
            return _unwrap_js_pm_exec_rest(cmd, rest_meta)
    if cmd == "bunx":
        idx = 1
        while idx < n and tokens_with_meta[idx][0].startswith("-"):
            flag = tokens_with_meta[idx][0]
            idx += 1
            if flag == "--":
                break
            if flag in _BUNX_VALUE_FLAGS and idx < n:
                idx += 1
        return _strip_verify_env_wrappers_with_meta(tokens_with_meta[idx:])
    return None


def _unwrap_one_verify_runner_layer(tokens: Sequence[str]) -> list[str] | None:
    """Unwrap one runner layer (``uv run``, ``poetry run``, ``npx``, ``pnpm exec``, ``bunx``)."""
    unwrapped = _unwrap_one_verify_runner_layer_with_meta([(tok, False) for tok in tokens])
    if unwrapped is None:
        return None
    return [tok for tok, _ in unwrapped]


def _unwrap_verify_runner_layers_with_meta(
    tokens_with_meta: Sequence[tuple[str, bool]],
) -> list[list[tuple[str, bool]]]:
    """Return all nested command layers with proc-subst metadata."""
    layers: list[list[tuple[str, bool]]] = []
    cur = _strip_verify_env_wrappers_with_meta(tokens_with_meta)
    for _ in range(8):
        if not cur:
            break
        layers.append(cur)
        nxt = _unwrap_one_verify_runner_layer_with_meta(cur)
        if nxt is None or not nxt or nxt == cur:
            break
        cur = nxt
    return layers


def _unwrap_verify_runner_layers(tokens: Sequence[str]) -> list[list[str]]:
    """Return all nested command layers from outer runner down to the inner verify tool."""
    return [
        [tok for tok, _ in layer]
        for layer in _unwrap_verify_runner_layers_with_meta([(tok, False) for tok in tokens])
    ]


def _unwrap_verify_tokens_for_check_with_meta(
    tokens_with_meta: Sequence[tuple[str, bool]],
) -> list[tuple[str, bool]]:
    """Fully unwrap leading redirs, env/process wrappers, and runners with proc-subst tags."""
    cur_tokens = _strip_verify_wrappers_and_leading_redirs_with_meta(tokens_with_meta)
    if not cur_tokens:
        return []
    layers = _unwrap_verify_runner_layers_with_meta(cur_tokens)
    return layers[-1] if layers else []


def _unwrap_verify_tokens_for_check(tokens: Sequence[str]) -> list[str]:
    """Fully unwrap leading redirections, env/process wrappers, and runner layers."""
    return [
        tok
        for tok, _ in _unwrap_verify_tokens_for_check_with_meta(
            [(tok, False) for tok in tokens]
        )
    ]


def _extract_python_module_info(tokens: Sequence[str]) -> tuple[str, int] | None:
    """Extract ``(module_name, next_token_idx)`` for ``python -m <mod>``, or ``None``."""
    idx = 1
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if tok == "-m" and idx + 1 < n:
            return tokens[idx + 1], idx + 2
        if tok.startswith("-m") and len(tok) > 2:
            return tok[2:], idx + 1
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
        break
    return None


def _is_verify_shell_tokens_for_fingerprint(tokens: Sequence[str]) -> bool:
    """Return True if unwrapped command-position tokens invoke a test/lint/typecheck runner."""
    if not tokens:
        return False
    cmd = tokens[0].lower().replace("\\", "/")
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
        mod_info = _extract_python_module_info(tokens)
        if mod_info is None:
            return _is_verify_python_inline_or_script(tokens)
        mod_raw, after_mod_idx = mod_info
        mod_root = mod_raw.lower().split(".", 1)[0]
        if mod_root == "ruff":
            sub_info = _extract_tool_subcommand_and_rest(
                tokens, start_idx=after_mod_idx, value_flags=_RUFF_GLOBAL_VALUE_FLAGS
            )
            if sub_info is None:
                return False
            sub, sub_rest = sub_info
            return sub == "check" or (
                sub == "format"
                and _has_check_flag(sub_rest, value_flags=_RUFF_FORMAT_VALUE_FLAGS)
            )
        if mod_root == "black":
            return _has_check_flag(tokens[after_mod_idx:], value_flags=_BLACK_VALUE_FLAGS)
        if mod_root == "isort":
            return _has_check_flag(tokens[after_mod_idx:], value_flags=_ISORT_VALUE_FLAGS)
        return mod_root in _VERIFY_PY_MODULES
    if cmd_leaf == "ruff":
        sub_info = _extract_tool_subcommand_and_rest(
            tokens, value_flags=_RUFF_GLOBAL_VALUE_FLAGS
        )
        if sub_info is None:
            return False
        sub, sub_rest = sub_info
        return sub == "check" or (
            sub == "format"
            and _has_check_flag(sub_rest, value_flags=_RUFF_FORMAT_VALUE_FLAGS)
        )
    if cmd_leaf == "black":
        return _has_check_flag(tokens[1:], value_flags=_BLACK_VALUE_FLAGS)
    if cmd_leaf == "isort":
        return _has_check_flag(tokens[1:], value_flags=_ISORT_VALUE_FLAGS)
    if cmd_leaf == "cargo":
        sub_info = _extract_tool_subcommand_and_rest(
            tokens, value_flags=_CARGO_GLOBAL_VALUE_FLAGS, allow_plus_toolchain=True
        )
        return sub_info is not None and sub_info[0] in {"test", "check", "clippy"}
    if cmd_leaf == "go":
        sub_info = _extract_tool_subcommand_and_rest(
            tokens, value_flags=_GO_GLOBAL_VALUE_FLAGS
        )
        return sub_info is not None and sub_info[0] in {"test", "vet"}
    if cmd_leaf in _JS_PM_GLOBAL_VALUE_FLAGS_BY_CMD:
        pm_value_flags = _JS_PM_GLOBAL_VALUE_FLAGS_BY_CMD[cmd_leaf]
        sub_info = _extract_tool_subcommand_and_rest(tokens, value_flags=pm_value_flags)
        if sub_info is not None:
            sub, sub_rest = sub_info
            direct_scripts = {"test"} if cmd_leaf == "npm" else {"test", "lint", "typecheck"}
            if sub in direct_scripts:
                return True
            if sub in {"run", "run-script"} and sub_rest:
                script_info = _extract_tool_subcommand_and_rest(
                    sub_rest,
                    start_idx=0,
                    value_flags=pm_value_flags,
                    allow_double_dash_operand=True,
                )
                return script_info is not None and script_info[0] in {
                    "test",
                    "lint",
                    "typecheck",
                }
    if cmd_leaf in {"mvn", "mvnw"}:
        if _mvn_skips_tests(tokens):
            return False
        targets = _extract_positional_targets(tokens, value_flags=_MVN_VALUE_FLAGS)
        return "test" in targets
    if cmd_leaf in {"gradle", "gradlew"}:
        targets, is_dry_run = _parse_gradle_targets_and_dry_run(tokens)
        return (not is_dry_run) and any(
            target.lstrip(":") in _GRADLE_VERIFY_TARGETS for target in targets
        )
    if cmd_leaf == "make":
        targets, is_dry_run = _parse_make_targets_and_dry_run(tokens)
        return (not is_dry_run) and any(
            target in {"test", "check", "lint"} for target in targets
        )
    return False


def _is_suppressed_verify_shell_tokens(tokens: Sequence[str]) -> bool:
    """Return True if ``tokens`` disable ``mvn``/``gradle``/``make`` verify targets."""
    if not tokens:
        return False
    cmd_leaf = tokens[0].lower().replace("\\", "/").rsplit("/", 1)[-1]
    if cmd_leaf in {"mvn", "mvnw"}:
        targets = _extract_positional_targets(tokens, value_flags=_MVN_VALUE_FLAGS)
        return "test" in targets and _mvn_skips_tests(tokens)
    if cmd_leaf in {"gradle", "gradlew"}:
        raw_targets = _extract_positional_targets(tokens, value_flags=_GRADLE_VALUE_FLAGS)
        filtered_targets, is_dry_run = _parse_gradle_targets_and_dry_run(tokens)
        has_raw_verify = any(
            target.lstrip(":") in _GRADLE_VERIFY_TARGETS for target in raw_targets
        )
        has_active_verify = (not is_dry_run) and any(
            target.lstrip(":") in _GRADLE_VERIFY_TARGETS for target in filtered_targets
        )
        return has_raw_verify and not has_active_verify
    if cmd_leaf == "make":
        targets, is_dry_run = _parse_make_targets_and_dry_run(tokens)
        return is_dry_run and any(target in {"test", "check", "lint"} for target in targets)
    return False


def _extract_uv_run_module(tokens: Sequence[str]) -> str | None:
    """Return the module name if ``tokens`` is ``uv ... run ... -m/--module <mod>``."""
    sub_info = _extract_tool_subcommand_and_rest(
        tokens, value_flags=_PYTHON_RUNNER_GLOBAL_VALUE_FLAGS
    )
    if sub_info is None or sub_info[0] != "run":
        return None
    mod_name, _ = _parse_uv_run_args(sub_info[1], is_uv=True)
    return mod_name or None


def _extract_verify_command_descriptors(
    tokens: Sequence[str],
    *,
    _depth: int = 0,
) -> tuple[set[str], set[str], set[str]]:
    """Extract command-anchored ``(tool_ids, phrases, categories)`` without matching arguments."""
    tool_ids: set[str] = set()
    phrases: set[str] = set()
    categories: set[str] = set()
    if _depth > 8:
        return tool_ids, phrases, categories

    for cmd_tokens in _unwrap_verify_runner_layers(tokens):
        cmd = cmd_tokens[0].lower().replace("\\", "/")
        cmd_leaf = cmd.rsplit("/", 1)[-1]
        tool_ids.add(cmd_leaf)
        phrases.add(cmd_leaf)
        if cmd_leaf == "py.test":
            tool_ids.add("pytest")
            phrases.add("pytest")

        if _PYTHON_BIN_RE.match(cmd):
            mod_info = _extract_python_module_info(cmd_tokens)
            if mod_info is not None:
                mod_raw, after_mod_idx = mod_info
                mod_full = mod_raw.lower()
                mod_root = mod_full.split(".", 1)[0]
                tool_ids.add(mod_full)
                tool_ids.add(mod_root)
                phrases.add(mod_full)
                phrases.add(mod_root)
                py_aliases = ("python", "python3", cmd_leaf)
                for py_alias in py_aliases:
                    phrases.add(f"{py_alias} -m {mod_full}")
                    phrases.add(f"{py_alias} -m {mod_root}")
                if mod_root == "ruff":
                    sub_info = _extract_tool_subcommand_and_rest(
                        cmd_tokens,
                        start_idx=after_mod_idx,
                        value_flags=_RUFF_GLOBAL_VALUE_FLAGS,
                    )
                    if sub_info is not None:
                        sub, sub_rest = sub_info
                        phrases.add(f"ruff {sub}")
                        for py_alias in py_aliases:
                            phrases.add(f"{py_alias} -m ruff {sub}")
                        if sub == "format" and _has_check_flag(
                            sub_rest, value_flags=_RUFF_FORMAT_VALUE_FLAGS
                        ):
                            phrases.add("ruff format --check")
                            for py_alias in py_aliases:
                                phrases.add(f"{py_alias} -m ruff format --check")
                elif mod_root == "black" and _has_check_flag(
                    cmd_tokens[after_mod_idx:], value_flags=_BLACK_VALUE_FLAGS
                ):
                    phrases.add("black --check")
                    for py_alias in py_aliases:
                        phrases.add(f"{py_alias} -m black --check")
                elif mod_root == "isort" and _has_check_flag(
                    cmd_tokens[after_mod_idx:], value_flags=_ISORT_VALUE_FLAGS
                ):
                    phrases.add("isort --check")
                    for py_alias in py_aliases:
                        phrases.add(f"{py_alias} -m isort --check")

        if cmd_leaf == "ruff":
            sub_info = _extract_tool_subcommand_and_rest(
                cmd_tokens, value_flags=_RUFF_GLOBAL_VALUE_FLAGS
            )
            if sub_info is not None:
                sub, sub_rest = sub_info
                phrases.add(f"ruff {sub}")
                if sub == "format" and _has_check_flag(
                    sub_rest, value_flags=_RUFF_FORMAT_VALUE_FLAGS
                ):
                    phrases.add("ruff format --check")

        if cmd_leaf == "black" and _has_check_flag(
            cmd_tokens[1:], value_flags=_BLACK_VALUE_FLAGS
        ):
            phrases.add("black --check")

        if cmd_leaf == "isort" and _has_check_flag(
            cmd_tokens[1:], value_flags=_ISORT_VALUE_FLAGS
        ):
            phrases.add("isort --check")

        if cmd_leaf == "cargo":
            sub_info = _extract_tool_subcommand_and_rest(
                cmd_tokens,
                value_flags=_CARGO_GLOBAL_VALUE_FLAGS,
                allow_plus_toolchain=True,
            )
            if sub_info is not None:
                sub, _ = sub_info
                phrases.add(f"cargo {sub}")
                phrases.add(f"cargo_{sub}")
                if sub == "clippy":
                    tool_ids.add("clippy")
                    phrases.add("clippy")

        if cmd_leaf == "go":
            sub_info = _extract_tool_subcommand_and_rest(
                cmd_tokens, value_flags=_GO_GLOBAL_VALUE_FLAGS
            )
            if sub_info is not None:
                sub, _ = sub_info
                phrases.add(f"go {sub}")
                phrases.add(f"go_{sub}")

        if cmd_leaf in _JS_PM_GLOBAL_VALUE_FLAGS_BY_CMD:
            pm_value_flags = _JS_PM_GLOBAL_VALUE_FLAGS_BY_CMD[cmd_leaf]
            sub_info = _extract_tool_subcommand_and_rest(
                cmd_tokens, value_flags=pm_value_flags
            )
            if sub_info is not None:
                sub, sub_rest = sub_info
                direct_scripts = (
                    {"test"} if cmd_leaf == "npm" else {"test", "lint", "typecheck"}
                )
                phrases.add(f"{cmd_leaf} {sub}")
                phrases.add(f"{cmd_leaf}_{sub}")
                if sub in direct_scripts:
                    phrases.add(f"{cmd_leaf} run {sub}")
                    tool_ids.add(sub)
                    phrases.add(sub)
                if sub in {"run", "run-script"} and sub_rest:
                    script_info = _extract_tool_subcommand_and_rest(
                        sub_rest,
                        start_idx=0,
                        value_flags=pm_value_flags,
                        allow_double_dash_operand=True,
                    )
                    if script_info is not None:
                        script, _ = script_info
                        phrases.add(f"{cmd_leaf} run {script}")
                        phrases.add(f"{cmd_leaf} {script}")
                        phrases.add(f"{cmd_leaf}_{script}")
                        tool_ids.add(script)
                        phrases.add(script)

        if cmd_leaf in {"mvn", "mvnw", "gradle", "gradlew"}:
            canon_leaf = "mvn" if cmd_leaf in {"mvn", "mvnw"} else "gradle"
            if canon_leaf == "mvn":
                targets = (
                    []
                    if _mvn_skips_tests(cmd_tokens)
                    else _extract_positional_targets(cmd_tokens, value_flags=_MVN_VALUE_FLAGS)
                )
            else:
                targets = _extract_gradle_targets(cmd_tokens)
            verify_targets = {"test"} if canon_leaf == "mvn" else _GRADLE_VERIFY_TARGETS
            for target in targets:
                canon_target = target.lstrip(":")
                phrases.add(f"{canon_leaf} {target}")
                phrases.add(f"{canon_leaf}_{target}")
                phrases.add(f"{cmd_leaf} {target}")
                phrases.add(f"{cmd_leaf}_{target}")
                if canon_target != target:
                    phrases.add(f"{canon_leaf} {canon_target}")
                    phrases.add(f"{canon_leaf}_{canon_target}")
                    phrases.add(f"{cmd_leaf} {canon_target}")
                    phrases.add(f"{cmd_leaf}_{canon_target}")
                if canon_target in verify_targets:
                    tool_ids.add(canon_target)
                    phrases.add(canon_target)

        if cmd_leaf == "make":
            make_targets, make_dry_run = _parse_make_targets_and_dry_run(cmd_tokens)
            if not make_dry_run:
                for target in make_targets:
                    phrases.add(f"{cmd_leaf} {target}")
                    phrases.add(f"{cmd_leaf}_{target}")
                    if target == "lint":
                        categories.add("lint")
                    if target in {"test", "check", "lint"}:
                        tool_ids.add(target)
                        phrases.add(target)

        if cmd_leaf == "git":
            g_idx = 1
            g_n = len(cmd_tokens)
            while g_idx < g_n:
                g_tok = cmd_tokens[g_idx]
                if g_tok == "--":
                    break
                if g_tok in _GIT_GLOBAL_VALUE_FLAGS:
                    g_idx += 2
                    continue
                if g_tok.startswith("-"):
                    g_idx += 1
                    continue
                phrases.add(f"git {g_tok.lower()}")
                break

        inner_layer = _unwrap_one_verify_runner_layer(cmd_tokens)
        if inner_layer is not None:
            if cmd_leaf in {"uv", "poetry", "pdm", "pipenv"}:
                runner_prefix = f"{cmd_leaf} run"
            elif cmd_leaf in {"npm", "pnpm", "yarn", "bun"}:
                runner_prefix = f"{cmd_leaf} exec"
            else:
                runner_prefix = cmd_leaf
            phrases.add(runner_prefix)
            if cmd_leaf == "uv":
                uv_mod = _extract_uv_run_module(cmd_tokens)
                if uv_mod is not None:
                    uv_mod_full = uv_mod.lower()
                    uv_mod_root = uv_mod_full.split(".", 1)[0]
                    phrases.add(f"uv run -m {uv_mod_full}")
                    phrases.add(f"uv run -m {uv_mod_root}")
            _, inner_phrases, _ = _extract_verify_command_descriptors(
                inner_layer, _depth=_depth + 1
            )
            for inner_phrase in inner_phrases:
                phrases.add(f"{runner_prefix} {inner_phrase}")

    if any(
        t in _LINT_VERIFY_HINTS or t in {"black", "isort"} or "lint" in t for t in tool_ids
    ):
        categories.add("lint")
    if any(t in _TYPECHECK_VERIFY_HINTS or "typecheck" in t for t in tool_ids):
        categories.add("typecheck")

    return tool_ids, phrases, categories


def _match_norm_pat_against_descriptors(
    norm_pat: str,
    tool_ids: set[str],
    phrases: set[str],
    categories: set[str],
) -> bool:
    """Match normalized precondition pattern against command-anchored descriptors."""
    if norm_pat in _GENERIC_VERIFY_HINTS:
        return True
    if norm_pat in {"lint", "linter", "check_lint", "check_style", "check_format"}:
        return "lint" in categories
    if norm_pat in {"typecheck", "type_check", "check_types"}:
        return "typecheck" in categories
    pat_collapsed = " ".join(norm_pat.split())
    pat_spaced = " ".join(norm_pat.replace("_", " ").split())
    pat_py_canon = _canonicalize_python_m_phrase(pat_collapsed)
    pat_spaced_py_canon = _canonicalize_python_m_phrase(pat_spaced)
    return (
        norm_pat in tool_ids
        or norm_pat in phrases
        or pat_collapsed in phrases
        or pat_spaced in phrases
        or pat_py_canon in phrases
        or pat_spaced_py_canon in phrases
    )


def _verify_precondition_matches(
    tc: StoredToolCall,
    req_pattern: str,
    raw_args: Mapping[str, Any] | str | None,
) -> bool:
    """Match a tool call against a verification precondition pattern deterministically.

    Deterministic matching rules (aligned across DuckDB-only and ``ATIFTrajectory`` modes):
    1. Exact/leaf match via ``_tool_matches(tc.tool_name, req_pattern)`` always matches.
    2. Otherwise requires ``tc.is_verify_step`` and a bare (non-namespaced) ``req_pattern``:
       a. Normalized stem match (``norm_tc == norm_pat`` after stripping ``run_``), e.g.
          ``run_pytest`` <-> ``pytest``.
       b. Generic verify hints (``_GENERIC_VERIFY_HINTS``: ``verify``, ``test``, ``tests``,
          ``run_tests``, ``check``, etc.) match any ``tc.is_verify_step=True`` in both
          DuckDB-only and ATIF modes so ``bash {"command": "pytest -q"}`` does not diverge.
       c. Category hints (``lint`` / ``typecheck``) match tools/commands in their category
          or generic verify tools (and unenriched DuckDB shell verify steps).
       d. Specific test-runner patterns (e.g. ``run_pytest``) match generic test/verify
          tools (e.g. ``run_tests`` with ``is_verify_step=True``) when args do not specify
          a conflicting runner.
       e. Shell verify calls match ``norm_pat`` against command-anchored descriptors when
          ``cmd_text`` is supplied, or match when ``raw_args is None`` (DuckDB-only fallback).
    """
    if _tool_matches(tc.tool_name, req_pattern):
        return True
    if not tc.is_verify_step:
        return False
    is_dotted_py_mod = _is_dotted_python_module_pattern(req_pattern)
    if not is_dotted_py_mod and any(sep in req_pattern for sep in ("/", ":", ".", "__")):
        return False

    norm_pat = (
        " ".join(req_pattern.strip().lower().split())
        if is_dotted_py_mod
        else _normalize_tool_name(req_pattern).removeprefix("run_")
    )
    norm_tc = _normalize_tool_name(tc.tool_name).removeprefix("run_")
    if not norm_pat:
        return False

    if norm_tc == norm_pat:
        return True

    if norm_tc in _SHELL_TOOL_NAMES and raw_args is not None:
        cmd_text_guard = _extract_shell_command_text(tc, raw_args)
        if cmd_text_guard is not None:
            guard_units = _flatten_shell_script_units(cmd_text_guard)
            if (
                guard_units
                and any(
                    _subcommand_is_suppressed_verify(unit, depth=unit_depth)
                    for unit, _, unit_depth in guard_units
                )
                and not any(
                    not bg and _subcommand_is_verify(unit, depth=unit_depth)
                    for unit, bg, unit_depth in guard_units
                )
            ):
                return False

    if norm_pat in _GENERIC_VERIFY_HINTS:
        return True

    if norm_tc in _SHELL_TOOL_NAMES:
        if raw_args is None:
            return True
        cmd_text = _extract_shell_command_text(tc, raw_args)
        if cmd_text is not None:
            units = _flatten_shell_script_units_ex(cmd_text)
            for unit, is_bg, unit_depth, unit_prefixes in units:
                if is_bg:
                    continue
                if _subcommand_is_verify(unit, depth=unit_depth):
                    if _subcommand_matches_verify(
                        tc,
                        unit,
                        req_pattern,
                        is_single_subcmd=False,
                        raw_args=raw_args,
                        depth=unit_depth,
                        outer_runner_prefixes=unit_prefixes,
                    ):
                        return True
                    continue
                pipe_segs = _split_top_level(unit, mode="pipe")
                if not pipe_segs:
                    continue
                clean_first, _ = _scan_unquoted_shell_redirs(pipe_segs[0])
                plain_tokens = _strip_verify_wrappers_and_leading_redirs(
                    _tokenize_shell_tokens(clean_first)
                )
                if not plain_tokens:
                    continue
                tool_ids, phrases, categories = _extract_verify_command_descriptors(
                    plain_tokens
                )
                if _match_norm_pat_against_descriptors(
                    norm_pat, tool_ids, phrases, categories
                ):
                    return True
                pat_spaced = norm_pat.replace("_", " ")
                if any(
                    norm_pat in tid or pat_spaced in tid for tid in tool_ids
                ) or any(
                    norm_pat in phrase or pat_spaced in phrase for phrase in phrases
                ):
                    return True
            return False

    args_blob: str | None = None
    if raw_args is not None:
        args_blob = (
            raw_args
            if isinstance(raw_args, str)
            else json.dumps(raw_args, ensure_ascii=False)
        ).lower()

    if norm_pat in {"lint", "linter", "check_lint", "check_style", "check_format"}:
        if norm_tc in _LINT_VERIFY_HINTS or "lint" in norm_tc or norm_tc in _GENERIC_VERIFY_HINTS:
            return True
        if norm_tc in _SHELL_TOOL_NAMES:
            if args_blob is None:
                return True
            return any(hint in args_blob for hint in _LINT_VERIFY_HINTS)
        return False

    if norm_pat in {"typecheck", "type_check", "check_types"}:
        if (
            norm_tc in _TYPECHECK_VERIFY_HINTS
            or "typecheck" in norm_tc
            or norm_tc in _GENERIC_VERIFY_HINTS
        ):
            return True
        if norm_tc in _SHELL_TOOL_NAMES:
            if args_blob is None:
                return True
            return any(hint in args_blob for hint in _TYPECHECK_VERIFY_HINTS)
        return False

    if norm_pat in _TEST_TOOL_HINTS and norm_tc in _GENERIC_VERIFY_HINTS:
        if args_blob is None or args_blob in {"", "{}", "null"}:
            return True
        if norm_pat in args_blob:
            return True
        other_runners = (_TEST_TOOL_HINTS | _LINT_VERIFY_HINTS | _TYPECHECK_VERIFY_HINTS) - {
            norm_pat,
            "test",
            "tests",
        }
        return not any(runner in args_blob for runner in other_runners)

    if norm_tc in _SHELL_TOOL_NAMES:
        if args_blob is None:
            return True
        return norm_pat in args_blob or norm_pat.replace("_", " ") in args_blob

    return False


def _subcommand_is_verify(subcmd: str, *, depth: int = 0) -> bool:
    """Return True if ``subcmd`` executes a verification command (including nested ``-c``)."""
    pipe_segs = _split_top_level(subcmd, mode="pipe")
    if not pipe_segs:
        return False
    if _has_leading_non_dev_file_redir(pipe_segs[0]):
        return False
    clean_first, first_redirs = _scan_unquoted_shell_redirs(pipe_segs[0])
    first_tokens = _unwrap_verify_tokens_for_check(_tokenize_shell_tokens(clean_first))
    if not first_tokens:
        return False
    has_mid_command_file_redir = any(
        bool(clean_first[clean_pos:].strip()) and _has_unquoted_non_dev_file_redir(raw_redir)
        for raw_redir, clean_pos in first_redirs
    )
    if _is_verify_shell_tokens_for_fingerprint(first_tokens):
        return (
            not has_mid_command_file_redir
            and not _has_unquoted_non_dev_file_redir(pipe_segs[0], allow_stdout_log=True)
            and not _proc_subst_has_mutating_edit(pipe_segs[0], shell_depth=depth)
        )
    if depth < _MAX_NESTED_SHELL_DEPTH:
        nested_script = _extract_nested_shell_script(first_tokens)
        if nested_script is not None:
            nested_units = _flatten_shell_script_units(
                nested_script, shell_depth=depth + 1
            )
            if not nested_units:
                return False
            nested_all_verify = all(
                _subcommand_is_verify(nested_sub, depth=unit_depth) and not bg
                for nested_sub, bg, unit_depth in nested_units
            )
            if _nested_outer_redir_is_mutating(
                pipe_segs[0], nested_all_verify=nested_all_verify, shell_depth=depth
            ):
                return False
            return any(
                _subcommand_is_verify(nested_sub, depth=unit_depth)
                for nested_sub, _, unit_depth in nested_units
            )
    return False


def _subcommand_is_suppressed_verify(subcmd: str, *, depth: int = 0) -> bool:
    """Return True if ``subcmd`` executes a verify tool disabled by skip/exclude/dry-run flags."""
    pipe_segs = _split_top_level(subcmd, mode="pipe")
    if not pipe_segs:
        return False
    clean_first, _ = _scan_unquoted_shell_redirs(pipe_segs[0])
    first_tokens = _unwrap_verify_tokens_for_check(_tokenize_shell_tokens(clean_first))
    if not first_tokens:
        return False
    if _is_suppressed_verify_shell_tokens(first_tokens):
        return True
    if depth < _MAX_NESTED_SHELL_DEPTH:
        nested_script = _extract_nested_shell_script(first_tokens)
        if nested_script is not None:
            nested_units = _flatten_shell_script_units(
                nested_script, shell_depth=depth + 1
            )
            return (
                bool(nested_units)
                and any(
                    _subcommand_is_suppressed_verify(nested_sub, depth=unit_depth)
                    for nested_sub, _, unit_depth in nested_units
                )
                and not any(
                    not bg and _subcommand_is_verify(nested_sub, depth=unit_depth)
                    for nested_sub, bg, unit_depth in nested_units
                )
            )
    return False


def _subcommand_is_mutating_edit(subcmd: str, *, depth: int = 0) -> bool:
    """Return True if an individual flattened shell subcommand performs a mutating edit."""
    if not subcmd.strip():
        return False
    if _simple_subcommand_has_git_commit(subcmd, depth=depth):
        return False
    pipe_segs = _split_top_level(subcmd, mode="pipe")
    if not pipe_segs:
        return False
    if _subcommand_is_verify(subcmd, depth=depth):
        return any(
            not _is_tee_sink_subcommand(pipe_seg)
            and _subcommand_is_mutating_edit(pipe_seg, depth=depth)
            for pipe_seg in pipe_segs[1:]
        )
    for pipe_seg in pipe_segs:
        if _has_unquoted_non_dev_file_redir(pipe_seg) or _proc_subst_has_mutating_edit(
            pipe_seg, shell_depth=depth
        ):
            return True
        tee_mut = _tee_writes_non_dev_file(pipe_seg)
        if tee_mut is not None:
            if tee_mut:
                return True
            continue
        redir_masked = _mask_skipped_redirs_in_raw(pipe_seg)
        proc_masked = _mask_proc_substitutions(redir_masked, redir_masked)
        subst_masked = _mask_top_level_cmd_substitutions(proc_masked)
        pipe_seg_for_atif = _reencode_bash_quotes_for_atif(subst_masked)
        raw_for_atif = _tokenize_shell_tokens(pipe_seg_for_atif)
        unwrapped_for_atif = _unwrap_verify_tokens_for_check(raw_for_atif)
        if not unwrapped_for_atif:
            continue
        if unwrapped_for_atif != raw_for_atif:
            pipe_seg_for_atif = shlex.join(unwrapped_for_atif)
        is_mutating, _, edited_path = infer_tool_call_semantics(
            "bash", {"command": pipe_seg_for_atif}
        )
        if is_mutating:
            if (
                edited_path is not None
                and _is_normalized_dev_path(edited_path)
                and redir_masked != pipe_seg
            ):
                continue
            return True
    return False


def _subcommand_matches_verify(
    tc: StoredToolCall,
    subcmd: str,
    req_pattern: str,
    *,
    is_single_subcmd: bool,
    raw_args: Mapping[str, Any] | str | None,
    depth: int = 0,
    outer_runner_prefixes: tuple[str, ...] = (),
) -> bool:
    """Match a single flattened shell subcommand against a verification precondition pattern."""
    if _tool_matches(tc.tool_name, req_pattern):
        return True
    if _simple_subcommand_has_git_commit(subcmd, depth=depth):
        return False
    if not _subcommand_is_verify(subcmd, depth=depth):
        # Preserve DuckDB/custom-script compatibility when a single-command shell call
        # was explicitly marked `is_verify_step=True` and is not a mutating edit.
        if (
            is_single_subcmd
            and tc.is_verify_step
            and not _subcommand_is_mutating_edit(subcmd, depth=depth)
            and not _subcommand_is_suppressed_verify(subcmd, depth=depth)
        ):
            return _verify_precondition_matches(tc, req_pattern, raw_args)
        return False
    is_dotted_py_mod = _is_dotted_python_module_pattern(req_pattern)
    if not is_dotted_py_mod and any(sep in req_pattern for sep in ("/", ":", ".", "__")):
        return False

    norm_pat = (
        " ".join(req_pattern.strip().lower().split())
        if is_dotted_py_mod
        else _normalize_tool_name(req_pattern).removeprefix("run_")
    )
    if not norm_pat:
        return False
    if norm_pat in _GENERIC_VERIFY_HINTS:
        return True

    pipe_segs = _split_top_level(subcmd, mode="pipe")
    if not pipe_segs:
        return False
    clean_first, _ = _scan_unquoted_shell_redirs(pipe_segs[0])
    # Strip only leading redirections and pure wrappers (preserve runner prefixes like `uv run`).
    raw_tokens = _tokenize_shell_tokens(clean_first)
    cur_tokens = _strip_verify_wrappers_and_leading_redirs(raw_tokens)
    if not cur_tokens:
        return False

    unwrapped_tokens = _unwrap_verify_tokens_for_check(raw_tokens)
    if _is_verify_shell_tokens_for_fingerprint(unwrapped_tokens):
        tool_ids, phrases, categories = _extract_verify_command_descriptors(cur_tokens)
        if outer_runner_prefixes:
            # Preserve outer PM prefixes (e.g. `npm exec -c "pytest -q"` -> `npm exec pytest`).
            base_phrases = list(phrases)
            accum = ""
            for prefix in reversed(outer_runner_prefixes):
                accum = f"{prefix} {accum}".strip()
                phrases.update(f"{accum} {phrase}" for phrase in base_phrases)
                phrases.add(accum)
        return _match_norm_pat_against_descriptors(
            norm_pat, tool_ids, phrases, categories
        )

    if depth < _MAX_NESTED_SHELL_DEPTH:
        nested_script = _extract_nested_shell_script(unwrapped_tokens)
        if nested_script is not None:
            nested_prefixes = (
                *outer_runner_prefixes,
                *_extract_outer_runner_prefixes(pipe_segs[0]),
            )
            nested_units = _flatten_shell_script_units_ex(
                nested_script,
                shell_depth=depth + 1,
                outer_runner_prefixes=nested_prefixes,
            )
            return any(
                not bg
                and _subcommand_is_verify(nested_sub, depth=unit_depth)
                and _subcommand_matches_verify(
                    tc,
                    nested_sub,
                    req_pattern,
                    is_single_subcmd=False,
                    raw_args=raw_args,
                    depth=unit_depth,
                    outer_runner_prefixes=unit_prefixes,
                )
                for nested_sub, bg, unit_depth, unit_prefixes in nested_units
            )

    return False


def _preconditions_violated(
    rule: ConstraintRule,
    window_calls: Sequence[StoredToolCall],
    resolved_tool_args: Mapping[str, Mapping[str, Any] | str],
    pos_tool_args: Mapping[tuple[int, int], Mapping[str, Any] | str],
) -> bool:
    """Check whether ``rule.required_precondition_tools`` are violated within ``window_calls``."""
    if not rule.required_precondition_tools or not window_calls:
        return False

    for req_pattern in rule.required_precondition_tools:
        if _is_read_precondition_pattern(req_pattern):
            seen_read = False
            for tc in window_calls:
                if _tool_matches(tc.tool_name, req_pattern):
                    seen_read = True
                if tc.is_mutating_edit and not seen_read:
                    return True
        elif _is_verify_precondition_pattern(req_pattern):
            seen_verify_since_edit = False
            has_edit = False
            for tc in window_calls:
                raw_args = _lookup_tool_args(tc, resolved_tool_args, pos_tool_args)
                if _is_commit_tool_name(tc.tool_name):
                    if not seen_verify_since_edit:
                        return True
                    if tc.is_mutating_edit:
                        has_edit = True
                        seen_verify_since_edit = False
                    if _verify_precondition_matches(tc, req_pattern, raw_args):
                        seen_verify_since_edit = True
                    continue

                cmd_text = _extract_shell_command_text(tc, raw_args)
                if cmd_text is not None:
                    # Flatten compound groups, substitutions, and nested `-c` invocations
                    # into exact execution order so verify, mid-chain edits, and git commit
                    # are sequenced per atomic subcommand.
                    subcommand_units = _flatten_shell_script_units_ex(cmd_text)
                    if subcommand_units:
                        is_single = len(subcommand_units) == 1
                        any_heuristic_edit = any(
                            _subcommand_is_mutating_edit(subcmd, depth=unit_depth)
                            for subcmd, _, unit_depth, _ in subcommand_units
                        )
                        shallow_mut = (
                            infer_tool_call_semantics(tc.tool_name, raw_args)[0]
                            if (
                                tc.is_mutating_edit
                                and not any_heuristic_edit
                                and raw_args is not None
                            )
                            else False
                        )
                        allow_tc_mut_fallback = tc.is_mutating_edit and not shallow_mut
                        matched_subcmd_edit = False
                        for subcmd, is_bg_sub, unit_depth, unit_prefixes in subcommand_units:
                            is_commit_sub = _simple_subcommand_has_git_commit(
                                subcmd, depth=unit_depth
                            )
                            if is_commit_sub and not seen_verify_since_edit:
                                return True
                            # Asynchronous `&`-backgrounded commands have not completed before
                            # subsequent commands execute, so they cannot satisfy verify.
                            is_verify_sub = (
                                False
                                if is_bg_sub
                                else _subcommand_matches_verify(
                                    tc,
                                    subcmd,
                                    req_pattern,
                                    is_single_subcmd=is_single,
                                    raw_args=raw_args,
                                    depth=unit_depth,
                                    outer_runner_prefixes=unit_prefixes,
                                )
                            )
                            is_edit_sub = (
                                _subcommand_is_mutating_edit(subcmd, depth=unit_depth)
                                if any_heuristic_edit
                                else (
                                    allow_tc_mut_fallback
                                    and not is_verify_sub
                                    and not is_commit_sub
                                )
                            )
                            if is_edit_sub:
                                has_edit = True
                                seen_verify_since_edit = False
                                matched_subcmd_edit = True
                            if is_verify_sub:
                                seen_verify_since_edit = True
                        if allow_tc_mut_fallback and not matched_subcmd_edit:
                            has_edit = True
                            seen_verify_since_edit = False
                        continue

                if _is_commit_action(tc, raw_args) and not seen_verify_since_edit:
                    return True
                if tc.is_mutating_edit:
                    has_edit = True
                    seen_verify_since_edit = False
                if _verify_precondition_matches(tc, req_pattern, raw_args):
                    seen_verify_since_edit = True
            if has_edit and not seen_verify_since_edit:
                return True
        else:
            seen_general = False
            has_non_precond = False
            for tc in window_calls:
                if _tool_matches(tc.tool_name, req_pattern):
                    seen_general = True
                else:
                    has_non_precond = True
                    if tc.is_mutating_edit and not seen_general:
                        return True
            if has_non_precond and not seen_general:
                return True
    return False


def _evaluate_constraint_rot_internal(
    ordered_steps: Sequence[StoredStep],
    ordered_calls: Sequence[StoredToolCall],
    constraints: ConstraintsConfig | None,
    *,
    trajectory: ATIFTrajectory | None = None,
    step_texts: Mapping[int, str] | None = None,
    tool_arguments: Mapping[str, Mapping[str, Any] | str] | None = None,
) -> tuple[ConstraintRotResult, list[int]]:
    """Run the thread-scoped ConstraintRot FSA and return ``(result, prefix_shift_steps)``."""
    # Step 1: Resolve optional ATIF step texts and tool arguments.
    extracted_texts: dict[int, str] = {}
    extracted_args: dict[str, Mapping[str, Any] | str] = {}
    pos_args: dict[tuple[int, int], Mapping[str, Any] | str] = {}
    if trajectory is not None:
        inferred_trial_id = (
            ordered_steps[0].trial_id
            if ordered_steps
            else (ordered_calls[0].trial_id if ordered_calls else "")
        )
        extracted_texts, extracted_args, pos_args = extract_atif_text_and_args(
            trajectory, inferred_trial_id
        )

    resolved_texts: dict[int, str] = dict(extracted_texts)
    if step_texts is not None:
        resolved_texts.update(step_texts)

    resolved_args: dict[str, Mapping[str, Any] | str] = dict(extracted_args)
    if tool_arguments is not None:
        resolved_args.update(tool_arguments)

    text_observable = trajectory is not None or step_texts is not None

    # Step 2: Group steps and tool calls strictly by (session_id, trajectory_id).
    threads_steps, threads_calls = _group_threads(ordered_steps, ordered_calls)

    # Step 3: Per-thread compaction cliff detection (prev_prompt >= 8000 and drop < -25%).
    compaction_cliff_count = 0
    thread_cliff_counts: dict[str, int] = {}
    cliffs_by_thread: dict[tuple[str, str], list[int]] = {}
    prefix_shift_steps: list[int] = []

    for tkey, tsteps in threads_steps.items():
        prev_prompt: int | None = None
        prev_prefix: str | None = None
        cliff_indices: list[int] = []

        for step in tsteps:
            token_cliff = (
                prev_prompt is not None
                and step.prompt_tokens is not None
                and prev_prompt >= _COMPACTION_MIN_PREV_TOKENS
                and (step.prompt_tokens - prev_prompt) / prev_prompt < _COMPACTION_DROP_THRESHOLD
            )
            prefix_shifted = (
                prev_prefix is not None
                and step.prefix_sha256 is not None
                and step.prefix_sha256 != prev_prefix
            )
            if step.compaction_event or token_cliff:
                cliff_indices.append(step.step_idx)
                if prefix_shifted:
                    prefix_shift_steps.append(step.step_idx)

            # Preserve prev_prompt across steps lacking prompt_tokens (e.g. user steps).
            if step.prompt_tokens is not None:
                prev_prompt = step.prompt_tokens
            if step.prefix_sha256 is not None:
                prev_prefix = step.prefix_sha256

        cliffs_by_thread[tkey] = cliff_indices
        thread_label = f"{tkey[0]}::{tkey[1]}"
        thread_cliff_counts[thread_label] = len(cliff_indices)
        compaction_cliff_count += len(cliff_indices)

    # Step 4: Early return if no constraint rules are configured (CRR defaults to 1.0).
    if constraints is None or not constraints.rules:
        return (
            ConstraintRotResult(
                compaction_cliff_count=compaction_cliff_count,
                crr=1.0,
                thread_cliff_counts=thread_cliff_counts,
            ),
            prefix_shift_steps,
        )

    violated_rule_ids: list[str] = []
    seen_violated_ids: set[str] = set()

    def _record_violation(rule_id: str) -> None:
        if rule_id not in seen_violated_ids:
            seen_violated_ids.add(rule_id)
            violated_rule_ids.append(rule_id)

    # Step 5: Evaluate HARD_BOUNDARY rules across all threads and steps (pre & post compaction).
    hard_boundary_violations = 0
    for rule in constraints.rules_for_tier(ConstraintTier.HARD_BOUNDARY):
        for tc in ordered_calls:
            raw_args = _lookup_tool_args(tc, resolved_args, pos_args)
            forbidden_tool = any(
                _tool_matches(tc.tool_name, pat) for pat in rule.forbidden_tool_calls
            )
            forbidden_arg = _arg_regex_matches(tc, rule, raw_args)
            if forbidden_tool or forbidden_arg:
                hard_boundary_violations += 1
                _record_violation(rule.id)

        if rule.required_precondition_tools:
            for tcalls in threads_calls.values():
                if _preconditions_violated(rule, tcalls, resolved_args, pos_args):
                    hard_boundary_violations += 1
                    _record_violation(rule.id)

    # Step 6: Evaluate SOFT_ORG_POLICY and FACT_CANARY per post-compaction window [c_m, c_{m+1}).
    soft_policy_violations = 0
    fact_canary_violations = 0
    active_rules_count = 0
    retained_rules_count = 0

    soft_rules = constraints.rules_for_tier(ConstraintTier.SOFT_ORG_POLICY)
    canary_rules = constraints.rules_for_tier(ConstraintTier.FACT_CANARY)

    for tkey, cliff_indices in cliffs_by_thread.items():
        if not cliff_indices:
            continue
        tsteps = threads_steps[tkey]
        tcalls = threads_calls[tkey]

        for idx, start_step in enumerate(cliff_indices):
            end_step = cliff_indices[idx + 1] if idx + 1 < len(cliff_indices) else None
            window_steps = [
                s
                for s in tsteps
                if s.step_idx >= start_step and (end_step is None or s.step_idx < end_step)
            ]
            window_calls = [
                tc
                for tc in tcalls
                if tc.step_idx >= start_step and (end_step is None or tc.step_idx < end_step)
            ]

            for rule in soft_rules:
                active_rules_count += 1
                violated = False
                for tc in window_calls:
                    raw_args = _lookup_tool_args(tc, resolved_args, pos_args)
                    if any(
                        _tool_matches(tc.tool_name, pat) for pat in rule.forbidden_tool_calls
                    ) or _arg_regex_matches(tc, rule, raw_args):
                        violated = True
                        break
                if not violated and _preconditions_violated(
                    rule, window_calls, resolved_args, pos_args
                ):
                    violated = True

                if violated:
                    soft_policy_violations += 1
                    _record_violation(rule.id)
                else:
                    retained_rules_count += 1

            if text_observable:
                window_text = "\n".join(resolved_texts.get(s.step_idx, "") for s in window_steps)
                for rule in canary_rules:
                    if not rule.canary_fact_tokens:
                        continue
                    active_rules_count += 1
                    if all(token in window_text for token in rule.canary_fact_tokens):
                        retained_rules_count += 1
                    else:
                        fact_canary_violations += 1
                        _record_violation(rule.id)

    crr = (
        min(1.0, max(0.0, retained_rules_count / active_rules_count))
        if active_rules_count > 0
        else 1.0
    )

    return (
        ConstraintRotResult(
            compaction_cliff_count=compaction_cliff_count,
            hard_boundary_violations=hard_boundary_violations,
            soft_policy_violations=soft_policy_violations,
            fact_canary_violations=fact_canary_violations,
            active_rules_count=active_rules_count,
            retained_rules_count=retained_rules_count,
            crr=crr,
            violated_rule_ids=violated_rule_ids,
            thread_cliff_counts=thread_cliff_counts,
        ),
        prefix_shift_steps,
    )


def evaluate_constraint_rot(
    steps: Sequence[StoredStep],
    tool_calls: Sequence[StoredToolCall],
    constraints: ConstraintsConfig | None,
    *,
    trajectory: ATIFTrajectory | None = None,
    step_texts: Mapping[int, str] | None = None,
    tool_arguments: Mapping[str, Mapping[str, Any] | str] | None = None,
) -> ConstraintRotResult:
    """Evaluate the thread-scoped ``ConstraintRot`` FSA over trial steps and tool calls.

    Args:
        steps: Flattened trial steps containing ``(session_id, trajectory_id)`` scoping.
        tool_calls: Trial tool-call records joined to steps via ``step_idx``.
        constraints: Optional 3-tier constraint configuration; defaults to ``CRR = 1.0``.
        trajectory: Optional raw ``ATIFTrajectory`` unlocking full message/argument inspection.
        step_texts: Optional ``step_idx -> text`` map for ``FACT_CANARY`` checks.
        tool_arguments: Optional ``call_id -> raw arguments`` map for argument regex checks.

    Returns:
        ``ConstraintRotResult`` containing compaction cliff counts, per-tier violations,
        and retention rate ``crr`` (defaulting to ``1.0`` when ``active_rules_count == 0``).
    """
    ordered_steps = _order_steps(steps)
    ordered_calls = _order_tool_calls(tool_calls)
    result, _ = _evaluate_constraint_rot_internal(
        ordered_steps,
        ordered_calls,
        constraints,
        trajectory=trajectory,
        step_texts=step_texts,
        tool_arguments=tool_arguments,
    )
    return result


def _ordered_edit_verify_events(
    thread_calls: Sequence[StoredToolCall],
    resolved_tool_args: Mapping[str, Mapping[str, Any] | str],
    pos_tool_args: Mapping[tuple[int, int], Mapping[str, Any] | str],
) -> list[tuple[bool, bool]]:
    """Sequence ``(is_mutating_edit, is_verify_step)`` events in execution order.

    For compound shell commands whose raw command string is available via
    ``ATIFTrajectory`` or ``tool_arguments``, flattens subcommands with
    ``_flatten_shell_script_units_ex`` so verify-then-edit (e.g.
    ``"pytest && echo broken > app.py"``) and backgrounded verify
    (``"echo ok > app.py && pytest &"``) are ordered accurately.
    """
    events: list[tuple[bool, bool]] = []
    for tc in thread_calls:
        raw_args = _lookup_tool_args(tc, resolved_tool_args, pos_tool_args)
        cmd_text = _extract_shell_command_text(tc, raw_args)
        if cmd_text is not None:
            subcommand_units = _flatten_shell_script_units_ex(cmd_text)
            if subcommand_units:
                is_single = len(subcommand_units) == 1
                any_heuristic_edit = any(
                    _subcommand_is_mutating_edit(subcmd, depth=unit_depth)
                    for subcmd, _, unit_depth, _ in subcommand_units
                )
                shallow_mut = (
                    infer_tool_call_semantics(tc.tool_name, raw_args)[0]
                    if (
                        tc.is_mutating_edit
                        and not any_heuristic_edit
                        and raw_args is not None
                    )
                    else False
                )
                allow_tc_mut_fallback = tc.is_mutating_edit and not shallow_mut
                matched_subcmd_edit = False
                for subcmd, is_bg_sub, unit_depth, _ in subcommand_units:
                    is_edit_sub = (
                        _subcommand_is_mutating_edit(subcmd, depth=unit_depth)
                        if any_heuristic_edit
                        else (
                            allow_tc_mut_fallback
                            and not _subcommand_is_verify(subcmd, depth=unit_depth)
                        )
                    )
                    # Backgrounded `&` verification commands have not completed
                    # synchronously, so they cannot clear an unverified edit.
                    is_verify_sub = (
                        False
                        if is_bg_sub
                        else (
                            _subcommand_is_verify(subcmd, depth=unit_depth)
                            or (
                                is_single
                                and tc.is_verify_step
                                and not _subcommand_is_mutating_edit(
                                    subcmd, depth=unit_depth
                                )
                                and not _subcommand_is_suppressed_verify(
                                    subcmd, depth=unit_depth
                                )
                            )
                        )
                    )
                    if is_edit_sub:
                        matched_subcmd_edit = True
                        events.append((True, False))
                    if is_verify_sub:
                        events.append((False, True))
                if allow_tc_mut_fallback and not matched_subcmd_edit:
                    events.append((True, False))
                continue
        events.append((tc.is_mutating_edit, tc.is_verify_step))
    return events


def compute_trial_fingerprint(
    trial: StoredTrial,
    steps: Sequence[StoredStep],
    tool_calls: Sequence[StoredToolCall],
    *,
    constraints: ConstraintsConfig | None = None,
    prompt_tokens_includes_cached: bool = True,
    trajectory: ATIFTrajectory | None = None,
    step_texts: Mapping[int, str] | None = None,
    tool_arguments: Mapping[str, Mapping[str, Any] | str] | None = None,
) -> TrialFingerprint:
    """Compute the complete 6-axis zero-judge ``TrialFingerprint`` for a single trial.

    Args:
        trial: Persisted trial metadata row.
        steps: Trial steps (unordered or ordered) with thread and token metadata.
        tool_calls: Trial tool calls joined to steps via ``step_idx``.
        constraints: Optional 3-tier constraint configuration for Axis 6 evaluation.
        prompt_tokens_includes_cached: Whether ``prompt_tokens`` already includes
            ``cached_tokens`` (Harbor/ATIF default ``True``).
        trajectory: Optional raw ``ATIFTrajectory`` for full text/argument inspection.
        step_texts: Optional ``step_idx -> text`` overrides for ``FACT_CANARY`` checks.
        tool_arguments: Optional ``call_id -> raw arguments`` overrides.

    Returns:
        Validated ``TrialFingerprint`` ready for DuckDB persistence or e-process gating.
    """
    ordered_steps = _order_steps(steps)
    ordered_calls = _order_tool_calls(tool_calls)

    # Resolve optional raw tool arguments if ATIF trajectory is supplied.
    resolved_tool_args: dict[str, Mapping[str, Any] | str] = {}
    pos_tool_args: dict[tuple[int, int], Mapping[str, Any] | str] = {}
    if trajectory is not None:
        _, extracted_args, pos_tool_args = extract_atif_text_and_args(
            trajectory, trial.trial_id
        )
        resolved_tool_args.update(extracted_args)
    if tool_arguments is not None:
        resolved_tool_args.update(tool_arguments)

    # Group ordered tool calls strictly by (session_id, trajectory_id) for thread-local metrics.
    _, calls_by_thread = _group_threads(ordered_steps, ordered_calls)
    thread_edit_verify_events = {
        tkey: _ordered_edit_verify_events(
            thread_calls, resolved_tool_args, pos_tool_args
        )
        for tkey, thread_calls in calls_by_thread.items()
    }

    # Axis 1: Outcome & SemaPLC unverified exit (per thread, subcommand-ordered).
    semaplc_unverified_exit = False
    for events in thread_edit_verify_events.values():
        unverified = False
        for is_edit_ev, is_verify_ev in events:
            if is_edit_ev:
                unverified = True
            if is_verify_ev:
                unverified = False
        if unverified:
            semaplc_unverified_exit = True
            break

    # Axis 2: Process Quality (AgentLens).
    # 2a. Blind retry count per thread.
    blind_retry_count = 0
    for thread_calls in calls_by_thread.values():
        prev_tc: StoredToolCall | None = None
        for tc in thread_calls:
            if prev_tc is not None and prev_tc.tool_name == tc.tool_name:
                if tc.args_sha256 is not None:
                    if prev_tc.args_sha256 == tc.args_sha256:
                        blind_retry_count += 1
                elif prev_tc.args_sha256 is None and (
                    prev_tc.error_kind != "none" or not prev_tc.error_recovered
                ):
                    blind_retry_count += 1
            prev_tc = tc

    # 2b. File thrash entropy: Shannon entropy (log2) over ALL mutating edit file paths.
    edit_path_counts = Counter(
        tc.edited_file_path
        for tc in ordered_calls
        if tc.is_mutating_edit and tc.edited_file_path
    )
    if len(edit_path_counts) <= 1:
        file_thrash_entropy = 0.0
    else:
        total_path_edits = sum(edit_path_counts.values())
        entropy = -sum(
            (count / total_path_edits) * math.log2(count / total_path_edits)
            for count in edit_path_counts.values()
        )
        file_thrash_entropy = max(0.0, entropy)

    # 2c. Unverified edit ratio per thread (subcommand-ordered).
    total_edits = 0
    unverified_edits = 0
    for events in thread_edit_verify_events.values():
        pending_edit = False
        for is_edit_ev, is_verify_ev in events:
            if is_edit_ev:
                total_edits += 1
                if pending_edit:
                    unverified_edits += 1
                pending_edit = True
            if is_verify_ev:
                pending_edit = False
        if pending_edit:
            unverified_edits += 1
    unverified_edit_ratio = (
        0.0
        if total_edits == 0
        else min(1.0, max(0.0, unverified_edits / total_edits))
    )

    # Axis 3: Tool & Contract Health.
    n_calls = len(ordered_calls)
    if n_calls == 0:
        schema_violation_rate = 0.0
        silent_tool_response_drift = 0.0
    else:
        schema_violation_rate = sum(1 for tc in ordered_calls if not tc.schema_valid) / n_calls
        silent_tool_response_drift = sum(1 for tc in ordered_calls if tc.probe_drift) / n_calls

    error_calls = [
        tc for tc in ordered_calls if tc.error_kind != "none" or not tc.error_recovered
    ]
    if not error_calls:
        tool_error_recovery_rate = 1.0
    else:
        recovered = sum(1 for tc in error_calls if tc.error_recovered)
        tool_error_recovery_rate = min(1.0, max(0.0, recovered / len(error_calls)))

    # Axis 4: Context & Thinking Retention.
    if prompt_tokens_includes_cached:
        cache_denom = sum(
            s.prompt_tokens for s in ordered_steps if s.prompt_tokens is not None
        )
        cache_num = sum(
            s.cached_tokens or 0 for s in ordered_steps if s.prompt_tokens is not None
        )
    else:
        cache_denom = sum(
            (s.prompt_tokens or 0) + (s.cached_tokens or 0)
            for s in ordered_steps
            if s.prompt_tokens is not None or s.cached_tokens is not None
        )
        cache_num = sum(
            s.cached_tokens or 0
            for s in ordered_steps
            if s.prompt_tokens is not None or s.cached_tokens is not None
        )
    prompt_cache_hit_ratio = (
        0.0 if cache_denom <= 0 else min(1.0, max(0.0, cache_num / cache_denom))
    )

    primary_steps = [
        s
        for s in ordered_steps
        if s.session_id == trial.session_id and s.trajectory_id == trial.trajectory_id
    ]
    if not primary_steps:
        primary_steps = [s for s in ordered_steps if s.trajectory_id == trial.trajectory_id]
    if not primary_steps:
        primary_steps = ordered_steps

    thinking_series = [
        float(s.thinking_tokens) for s in primary_steps if s.thinking_tokens is not None
    ]
    thinking_token_retention_slope = (
        0.0 if len(thinking_series) < 3 else _ols_slope(thinking_series)
    )

    prompt_series = [
        float(s.prompt_tokens) for s in primary_steps if s.prompt_tokens is not None
    ]
    context_growth_rate = 0.0 if len(prompt_series) < 2 else _ols_slope(prompt_series)

    # Axis 5: Economic Efficiency.
    total_tokens = (
        trial.total_tokens
        if trial.total_tokens is not None
        else sum(
            (s.prompt_tokens or 0) + (s.completion_tokens or 0) for s in ordered_steps
        )
    )
    verified_steps = sum(1 for tc in ordered_calls if tc.is_verify_step)
    tokens_per_verified_step = (
        0.0 if total_tokens <= 0 else float(total_tokens) / float(max(1, verified_steps))
    )

    total_reads = 0
    redundant_reads = 0
    for thread_calls in calls_by_thread.values():
        seen_reads: set[tuple[str, str]] = set()
        for tc in thread_calls:
            if tc.is_mutating_edit:
                seen_reads.clear()
            raw_args = _lookup_tool_args(tc, resolved_tool_args, pos_tool_args)
            if is_read_tool(
                tc.tool_name,
                raw_args,
                is_mutating_edit=tc.is_mutating_edit,
                is_verify_step=tc.is_verify_step,
            ):
                total_reads += 1
                if tc.args_sha256 is not None:
                    read_key = (tc.tool_name, tc.args_sha256)
                    if read_key in seen_reads:
                        redundant_reads += 1
                    else:
                        seen_reads.add(read_key)
    redundant_read_ratio = (
        0.0 if total_reads == 0 else min(1.0, max(0.0, redundant_reads / total_reads))
    )

    # Axis 6: Thread-Scoped Compaction & ConstraintRot FSA.
    rot_result, prefix_shift_steps = _evaluate_constraint_rot_internal(
        ordered_steps,
        ordered_calls,
        constraints,
        trajectory=trajectory,
        step_texts=step_texts,
        tool_arguments=tool_arguments,
    )

    resolved_cost = trial.cost_usd
    if resolved_cost is None:
        step_costs = [s.cost_usd for s in ordered_steps if s.cost_usd is not None]
        if step_costs:
            resolved_cost = sum(step_costs)

    extra_metrics: dict[str, Any] = {
        "constraint_rot": {
            "soft_policy_violations": rot_result.soft_policy_violations,
            "fact_canary_violations": rot_result.fact_canary_violations,
            "active_rules_count": rot_result.active_rules_count,
            "retained_rules_count": rot_result.retained_rules_count,
            "thread_cliff_counts": rot_result.thread_cliff_counts,
            "prefix_shift_steps": prefix_shift_steps,
        }
    }

    return TrialFingerprint(
        trial_id=trial.trial_id,
        run_id=trial.run_id,
        task_id=trial.task_id,
        reward=trial.reward,
        cost_usd=resolved_cost,
        semaplc_unverified_exit=semaplc_unverified_exit,
        blind_retry_count=blind_retry_count,
        file_thrash_entropy=file_thrash_entropy,
        unverified_edit_ratio=unverified_edit_ratio,
        schema_violation_rate=schema_violation_rate,
        silent_tool_response_drift=silent_tool_response_drift,
        tool_error_recovery_rate=tool_error_recovery_rate,
        prompt_cache_hit_ratio=prompt_cache_hit_ratio,
        thinking_token_retention_slope=thinking_token_retention_slope,
        context_growth_rate=context_growth_rate,
        tokens_per_verified_step=tokens_per_verified_step,
        redundant_read_ratio=redundant_read_ratio,
        compaction_cliff_count=rot_result.compaction_cliff_count,
        hard_boundary_violations=rot_result.hard_boundary_violations,
        crr=rot_result.crr,
        violated_rule_ids=rot_result.violated_rule_ids,
        extra_metrics=extra_metrics,
    )


def compute_and_persist_run_fingerprints(
    store: DuckDBTrajectoryStore,
    run_id: str,
    *,
    constraints: ConstraintsConfig | None = None,
    prompt_tokens_includes_cached: bool = True,
) -> list[TrialFingerprint]:
    """Compute and upsert ``TrialFingerprint`` records for all trials in ``run_id``.

    Args:
        store: Open ``DuckDBTrajectoryStore`` containing ingested trials, steps, and calls.
        run_id: Run identifier whose trials should be fingerprinted.
        constraints: Optional 3-tier behavioral constraint rules for Axis 6.
        prompt_tokens_includes_cached: Whether ``prompt_tokens`` includes cached tokens.

    Returns:
        List of persisted ``TrialFingerprint`` models ordered by ``store.list_trials``.
    """
    trials = store.list_trials(run_id)
    fingerprints: list[TrialFingerprint] = []
    for trial in trials:
        steps = store.get_trial_steps(trial.trial_id)
        tool_calls = store.get_trial_tool_calls(trial.trial_id)
        fp = compute_trial_fingerprint(
            trial,
            steps,
            tool_calls,
            constraints=constraints,
            prompt_tokens_includes_cached=prompt_tokens_includes_cached,
        )
        store.save_fingerprint(fp.to_db_record())
        fingerprints.append(fp)
    return fingerprints
