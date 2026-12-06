"""Developer & CI reporters for KeelCI: PR Card, OASIS SARIF 2.1.0, and Harbor metric.py.

This module intentionally maintains ZERO ``harbor`` or ``keelci.harbor`` imports
so the core CLI and reporting pipeline remain completely decoupled from the optional
Harbor SDK extra.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shlex
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from keelci import __version__
from keelci.manifest.lockfile import LockDiff
from keelci.manifest.schema import StrictModel
from keelci.protocols import CANONICAL_AXIS_ORDER, AxisCode, ExitCode
from keelci.stats.eprocess import DualAnchorGateResult
from keelci.stats.fingerprint import TrialFingerprint

SARIF_SCHEMA_URI = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"
KEELCI_INFO_URI = "https://github.com/g-zin/KeelCI"

_VALID_SARIF_LEVELS: frozenset[str] = frozenset({"error", "warning", "note", "none"})

_RULE_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "KEELCI-ONS-REGRESSION",
        "name": "StatisticalBehavioralRegression",
        "shortDescription": {"text": "Dual-Anchor ONS e-process detected behavioral regression."},
        "fullDescription": {
            "text": (
                "The Paired ONS Dual-Anchor e-process crossed the configured rejection "
                "threshold across outcome, economic cost, and constraint-retention streams."
            )
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["statistical-gate", "keelci"]},
    },
    {
        "id": "KEELCI-HARD-BOUNDARY",
        "name": "HardBoundaryViolation",
        "shortDescription": {"text": "HARD_BOUNDARY safety/security constraint violated."},
        "fullDescription": {
            "text": (
                "A candidate trajectory violated a non-negotiable HARD_BOUNDARY rule "
                "(forbidden tool call or forbidden argument regex), triggering immediate halt."
            )
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["security", "safety", "constraint-rot"]},
    },
    {
        "id": "KEELCI-CONSTRAINT-ROT",
        "name": "ConstraintRotDecay",
        "shortDescription": {
            "text": "Post-compaction Constraint Retention Ratio (CRR) or policy decay detected."
        },
        "fullDescription": {
            "text": (
                "A candidate trajectory dropped a SOFT_ORG_POLICY precondition or FACT_CANARY "
                "token after context compaction, reducing Constraint Retention Ratio (CRR < 1.0)."
            )
        },
        "defaultConfiguration": {"level": "warning"},
        "properties": {"tags": ["constraint-rot", "reliability"]},
    },
    {
        "id": "KEELCI-SCORER-DRIFT",
        "name": "ScorerContractDrift",
        "shortDescription": {"text": "Verifier/scorer configuration or digest drifted."},
        "fullDescription": {
            "text": (
                "Baseline and candidate harness locks differ on Layer 5 (Scorer/Verifier), "
                "invalidating direct pass-rate comparisons until regraded."
            )
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["contract-mismatch", "scorer-drift"]},
    },
    {
        "id": "KEELCI-CRITICAL-NL-CONTRACT-SHIFT",
        "name": "CriticalNLContractShift",
        "shortDescription": {"text": "Critical natural-language tool contract token shift."},
        "fullDescription": {
            "text": (
                "An MCP tool description changed critical semantic tokens (units, timezones, "
                "negations, or side-effect constraints)."
            )
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["contract-mismatch", "mcp"]},
    },
    {
        "id": "KEELCI-CRITICAL-WIRE-SCHEMA-DRIFT",
        "name": "CriticalWireSchemaDrift",
        "shortDescription": {"text": "MCP tool wire input/output JSON schema drifted."},
        "fullDescription": {
            "text": (
                "An MCP tool's inputSchema, outputSchema, or safety annotations changed "
                "between baseline and candidate."
            )
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["contract-mismatch", "mcp"]},
    },
    {
        "id": "KEELCI-CRITICAL-RETURN-SHAPE-DRIFT",
        "name": "CriticalReturnShapeDrift",
        "shortDescription": {"text": "Golden probe return-shape AST drifted."},
        "fullDescription": {
            "text": (
                "A deterministic golden probe observed a breaking change in the tool's "
                "returned JSON/AST shape."
            )
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["contract-mismatch", "mcp"]},
    },
    {
        "id": "KEELCI-CRITICAL-TOOL-REMOVED",
        "name": "CriticalToolRemoved",
        "shortDescription": {"text": "Required baseline tool was removed in candidate."},
        "fullDescription": {
            "text": "A tool present in the baseline harness lock is absent from the candidate."
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["contract-mismatch", "mcp"]},
    },
    {
        "id": "KEELCI-CRITICAL-PROBE-REMOVED",
        "name": "CriticalProbeRemoved",
        "shortDescription": {"text": "Sealed golden probe was removed under strict probes."},
        "fullDescription": {
            "text": "A golden canary probe sealed in the baseline lock was removed in candidate."
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["contract-mismatch", "mcp"]},
    },
    {
        "id": "KEELCI-WARN-TOOL-CONTRACT",
        "name": "ToolContractWarning",
        "shortDescription": {"text": "Non-blocking tool contract or probe warning."},
        "fullDescription": {
            "text": (
                "A non-blocking tool contract change (added tool/probe or cosmetic description "
                "difference) was detected in LockDiff."
            )
        },
        "defaultConfiguration": {"level": "warning"},
        "properties": {"tags": ["contract-warning", "mcp"]},
    },
    {
        "id": "KEELCI-INCONCLUSIVE",
        "name": "GateInconclusive",
        "shortDescription": {"text": "Gate run did not reach a conclusive decision."},
        "fullDescription": {
            "text": (
                "Insufficient overlapping task pairs or incomplete trial artifacts prevented "
                "a conclusive statistical gate decision."
            )
        },
        "defaultConfiguration": {"level": "warning"},
        "properties": {"tags": ["inconclusive"]},
    },
    {
        "id": "KEELCI-INFRA-ERROR",
        "name": "InfrastructureFailure",
        "shortDescription": {"text": "Trial or job failed due to infrastructure error."},
        "fullDescription": {
            "text": (
                "GPU CUDA OOM, Docker daemon failure, or host timeout occurred during "
                "evaluation (classified as ExitCode 5 INFRA_ERROR, not agent regression)."
            )
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["infra-error"]},
    },
    {
        "id": "KEELCI-OVERFIT-OR-STALE",
        "name": "OverfitOrStaleSuite",
        "shortDescription": {
            "text": (
                "Generalization gap exceeded limit, holdout budget exhausted, "
                "or SuiteLock tampered."
            )
        },
        "fullDescription": {
            "text": (
                "Pruner candidate failed Gate 4 generalization gap (|delta_dev - delta_val| > "
                "max_generalization_gap), exceeded quarterly holdout budget (K_max = 5), or "
                "failed SuiteLock integrity verification (ExitCode 6 OVERFIT_OR_STALE)."
            )
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["overfit", "pruner", "integrity"]},
    },
)


def _reject_bool_int(value: Any) -> Any:
    """Reject boolean values passed to integer fields."""
    if isinstance(value, bool):
        raise ValueError("Boolean value is not allowed for integer field")
    return value


def _strict_int(value: Any, *, field_name: str) -> int:
    """Validate and convert an integer field while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"Field '{field_name}' must be a non-bool integer, got {value!r}"
        )
    return int(value)


def _strict_str_list(value: Any, *, field_name: str) -> list[str]:
    """Validate a sequence of strings while rejecting scalar strings/bytes."""
    if value is None:
        return []
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(
            f"Field '{field_name}' must be a sequence of strings, got {type(value).__name__}"
        )
    out: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(
                f"Elements of '{field_name}' must be strings, got {type(item).__name__}"
            )
        out.append(item)
    return out


def _validate_finite_float(value: Any, *, field_name: str = "value") -> float:
    """Validate that ``value`` is a finite non-boolean numeric float."""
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


def _validate_finite_tree(value: Any, *, path: str = "$") -> Any:
    """Recursively reject ``NaN``, ``Inf``, and ``-Inf`` in JSON-serializable structures."""
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
        return 0.0 if value == 0.0 else value
    if isinstance(value, Mapping):
        return {
            str(k): _validate_finite_tree(v, path=f"{path}.{k}")
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _validate_finite_tree(item, path=f"{path}[{idx}]")
            for idx, item in enumerate(value)
        ]
    raise ValueError(f"Unsupported non-JSON value at {path}: {type(value).__name__}")


def _posix_artifact_uri(uri: str | None) -> str:
    """Normalize any local path or Windows separator into a POSIX forward-slash URI."""
    cleaned = (uri or "").strip().replace("\\", "/")
    if not cleaned:
        return "harness.lock.yaml"
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned or "harness.lock.yaml"


_CONTROL_CHARS_RE = re.compile(r"[\r\n\x00-\x1f\x7f]+")


def _sanitize_single_line(text: str) -> str:
    """Collapse CR/LF and ASCII control characters into single spaces."""
    return _CONTROL_CHARS_RE.sub(" ", text).strip()


def _max_backtick_run(text: str) -> int:
    """Return the longest consecutive backtick run length inside ``text``."""
    return max((len(match.group(0)) for match in re.finditer(r"`+", text)), default=0)


def _format_inline_code(text: str, *, in_table: bool = False) -> str:
    """Format ``text`` as a CommonMark/GFM inline code span without backslash corruption."""
    cleaned = _CONTROL_CHARS_RE.sub(" ", text)
    if in_table:
        cleaned = cleaned.replace("|", "\\|")
    if not cleaned:
        return "` `"
    max_run = _max_backtick_run(cleaned)
    fence = "`" * (max_run + 1)
    needs_pad = (
        cleaned.startswith("`")
        or cleaned.endswith("`")
        or (
            len(cleaned) >= 2
            and cleaned.startswith(" ")
            and cleaned.endswith(" ")
            and bool(cleaned.strip())
        )
    )
    if needs_pad:
        return f"{fence} {cleaned} {fence}"
    return f"{fence}{cleaned}{fence}"


def escape_markdown(text: str) -> str:
    """Escape untrusted Markdown control characters and collapse newlines safely."""
    cleaned = _CONTROL_CHARS_RE.sub(" ", text)
    for ch in ("\\", "`", "*", "_", "[", "]", "<", ">", "#", "|"):
        cleaned = cleaned.replace(ch, f"\\{ch}")
    return cleaned


def verdict_for_exit_code(exit_code: int) -> str:
    """Map an integer ``ExitCode`` to its canonical KeelCI verdict string."""
    mapping = {
        int(ExitCode.OK): "OK",
        int(ExitCode.DRIFT_DETECTED): "DRIFT_DETECTED",
        int(ExitCode.USAGE_CONFIG): "USAGE_CONFIG",
        int(ExitCode.CONTRACT_MISMATCH): "CONTRACT_MISMATCH",
        int(ExitCode.INCONCLUSIVE): "INCONCLUSIVE",
        int(ExitCode.INFRA_ERROR): "INFRA_ERROR",
        int(ExitCode.OVERFIT_OR_STALE): "OVERFIT_OR_STALE",
    }
    return mapping.get(int(exit_code), f"EXIT_{int(exit_code)}")


class AxisDeltaSummary(StrictModel):
    """Per-axis summary comparing baseline and candidate 6-axis fingerprint metrics."""

    axis: str
    status: Literal["OK", "WARN", "FAIL"] = "OK"
    baseline_value: str
    candidate_value: str
    delta_summary: str


class GateFinding(StrictModel):
    """Structured gate finding mapped into OASIS SARIF 2.1.0 results and PR summaries."""

    rule_id: str
    level: Literal["error", "warning", "note"]
    message: str
    task_id: str | None = None
    artifact_uri: str = "harness.lock.yaml"
    line: int = Field(default=1, ge=1)
    properties: dict[str, Any] = Field(default_factory=dict)

    @field_validator("rule_id", "message")
    @classmethod
    def _check_non_empty_text(cls, value: str, info: Any) -> str:
        if not value.strip():
            raise ValueError(f"Field '{info.field_name}' must be non-empty")
        return value

    @field_validator("line", mode="before")
    @classmethod
    def _check_line_int(cls, value: Any) -> Any:
        return _reject_bool_int(value)

    @field_validator("artifact_uri", mode="before")
    @classmethod
    def _normalize_uri(cls, value: Any) -> str:
        if value is not None and not isinstance(value, str):
            raise ValueError("artifact_uri must be a string")
        return _posix_artifact_uri(value)

    @field_validator("properties", mode="before")
    @classmethod
    def _check_properties_finite(cls, value: Any) -> dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError("properties must be a mapping")
        checked = _validate_finite_tree(value, path="$.properties")
        assert isinstance(checked, dict)
        return checked


class BlameReportSummary(StrictModel):
    """Structured Sprint 3 Root-Cause Blame, $0 Regrade & Changepoint summary."""

    axes: list[AxisCode] = Field(default_factory=list)
    n_disc: int = Field(default=0, ge=0)
    n_total: int = Field(default=0, ge=0)
    total_delta_disc: float = 0.0
    total_delta_suite: float = 0.0
    efficiency_error: float = Field(default=0.0, ge=0.0)
    phi_disc: dict[str, float] = Field(default_factory=dict)
    phi_suite: dict[str, float] = Field(default_factory=dict)
    se_disc: dict[str, float] = Field(default_factory=dict)
    se_suite: dict[str, float] = Field(default_factory=dict)
    clash_flag: Literal["INTERACTION_MODEL_X_HARNESS"] | None = None
    regrade_status: Literal["SCORER_DRIFT", "NO_SCORER_DRIFT", "NOT_RUN"] = "NOT_RUN"
    regrade_ai_spend_usd: float = Field(default=0.0, ge=0.0, le=0.0)
    regrade_evaluated_tasks: int = Field(default=0, ge=0)
    shifted_tasks: list[str] = Field(default_factory=list)
    changepoint_detector: Literal["cusum", "ewma", "both"] | None = None
    changepoint_triggered: bool = False
    changepoint_alarm_idx: int | None = Field(default=None, ge=0)
    changepoint_onset_idx: int | None = Field(default=None, ge=0)
    changepoint_direction: Literal["up", "down"] | None = None
    changepoint_max_stat: float | None = Field(default=None, ge=0.0)

    @field_validator("axes", mode="before")
    @classmethod
    def _normalize_axes(cls, value: Any) -> list[AxisCode]:
        if value is None:
            return []
        if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
            raise ValueError("axes must be a sequence of canonical axis codes")
        alias_map: dict[str, AxisCode] = {
            "M": "M",
            "MODEL": "M",
            "H": "H",
            "HARNESS": "H",
            "E": "E",
            "TOOL_ENV": "E",
            "S": "S",
            "SCORER": "S",
        }
        seen: set[AxisCode] = set()
        for item in value:
            if not isinstance(item, str):
                raise ValueError(f"Unsupported axis code: {item!r}")
            mapped = alias_map.get(item.strip().upper())
            if mapped is None:
                raise ValueError(f"Unsupported axis code: {item!r}")
            seen.add(mapped)
        return [ax for ax in CANONICAL_AXIS_ORDER if ax in seen]

    @field_validator(
        "n_disc",
        "n_total",
        "regrade_evaluated_tasks",
        "changepoint_alarm_idx",
        "changepoint_onset_idx",
        mode="before",
    )
    @classmethod
    def _check_blame_ints(cls, value: Any) -> Any:
        if value is None:
            return None
        return _reject_bool_int(value)

    @field_validator(
        "total_delta_disc",
        "total_delta_suite",
        "efficiency_error",
        "regrade_ai_spend_usd",
        "changepoint_max_stat",
        mode="before",
    )
    @classmethod
    def _check_blame_floats(cls, value: Any, info: Any) -> float | None:
        if value is None and str(info.field_name) == "changepoint_max_stat":
            return None
        return _validate_finite_float(value, field_name=str(info.field_name))

    @field_validator("phi_disc", "phi_suite", "se_disc", "se_suite", mode="before")
    @classmethod
    def _check_phi_maps(cls, value: Any, info: Any) -> dict[str, float]:
        field_name = str(info.field_name)
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError(f"{field_name} must be a mapping")
        cleaned: dict[str, float] = {}
        is_se = field_name.startswith("se_")
        for raw_k, raw_v in value.items():
            if not isinstance(raw_k, str) or not raw_k.strip():
                raise ValueError(f"{field_name} keys must be non-empty strings")
            num = _validate_finite_float(raw_v, field_name=f"{field_name}[{raw_k!r}]")
            if is_se and num < 0.0:
                raise ValueError(f"{field_name}[{raw_k!r}] must be >= 0.0, got {num!r}")
            cleaned[raw_k] = num
        return cleaned

    @model_validator(mode="after")
    def _validate_blame_consistency(self) -> BlameReportSummary:
        if self.n_total > 0 and self.n_disc > self.n_total:
            raise ValueError(
                f"n_disc ({self.n_disc}) cannot exceed n_total ({self.n_total})"
            )
        _validate_finite_tree(self.model_dump(mode="json"), path="$.blame")
        return self


class PruneReportSummary(StrictModel):
    """Structured Sprint 3 5-Gate Safe Rule Pruner summary for reporters & UI."""

    control_id: str
    mode: Literal["mode-a", "mode-b"]
    approved: bool
    recommended_exit_code: int
    delta_dev: float
    delta_val: float
    generalization_gap: float = Field(ge=0.0)
    max_generalization_gap: float = Field(gt=0.0)
    cost_save_pct: float
    token_save_pct: float
    ni_margin: float = Field(ge=0.0)
    ni_lcb: float
    ni_p_value: float = Field(ge=0.0, le=1.0)
    gate_1_ni_passed: bool
    gate_2_efficiency_passed: bool
    gate_2_matched_budget_passed: bool
    gate_3_zero_hard_boundary_decay_passed: bool
    gate_4_generalization_gap_passed: bool
    gate_5_dual_anchor_safety_passed: bool
    matched_budget_cand_mean: float | None = None
    matched_budget_bare_mean: float | None = None
    matched_budget_delta: float | None = None
    base_hard_boundary_violations: int = Field(default=0, ge=0)
    cand_hard_boundary_violations: int = Field(default=0, ge=0)
    hard_boundary_decay: int = Field(default=0, ge=0)
    dev_tasks_count: int = Field(default=0, ge=0)
    val_tasks_count: int = Field(default=0, ge=0)
    canary_tasks_count: int = Field(default=0, ge=0)
    quarter_id: str = ""
    holdout_uses_quarter: int = Field(default=0, ge=0)
    holdout_budget_max: int = Field(default=5, ge=1)
    canary_evaluated: bool = False
    canary_passed: bool | None = None
    failure_reasons: list[str] = Field(default_factory=list)

    @field_validator("control_id")
    @classmethod
    def _check_control_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("control_id must be non-empty")
        return value.strip()

    @field_validator(
        "recommended_exit_code",
        "base_hard_boundary_violations",
        "cand_hard_boundary_violations",
        "hard_boundary_decay",
        "dev_tasks_count",
        "val_tasks_count",
        "canary_tasks_count",
        "holdout_uses_quarter",
        "holdout_budget_max",
        mode="before",
    )
    @classmethod
    def _check_prune_ints(cls, value: Any) -> Any:
        return _reject_bool_int(value)

    @field_validator(
        "delta_dev",
        "delta_val",
        "generalization_gap",
        "max_generalization_gap",
        "cost_save_pct",
        "token_save_pct",
        "ni_margin",
        "ni_lcb",
        "ni_p_value",
        "matched_budget_cand_mean",
        "matched_budget_bare_mean",
        "matched_budget_delta",
        mode="before",
    )
    @classmethod
    def _check_prune_floats(cls, value: Any, info: Any) -> float | None:
        field_name = str(info.field_name)
        if value is None and field_name.startswith("matched_budget_"):
            return None
        return _validate_finite_float(value, field_name=field_name)

    @model_validator(mode="after")
    def _validate_prune_consistency(self) -> PruneReportSummary:
        _validate_finite_tree(self.model_dump(mode="json"), path="$.prune")
        return self


class GateReportPayload(StrictModel):
    """Canonical structured report payload for CLI JSON, PR Card, SARIF 2.1.0, and Harbor."""

    schema_version: Literal["1.0"] = "1.0"
    gate_run_id: str
    candidate_run_id: str
    baseline_run_id: str | None = None
    anchor_run_id: str | None = None
    exit_code: int
    verdict: str
    dual_anchor_mode: Literal["vovk-wang", "bonferroni"] = "vovk-wang"
    has_anchor: bool = False
    threshold: float = Field(default=20.0, gt=1.0)
    stopped_early: bool = False
    stop_reason: str | None = None
    stop_task_id: str | None = None
    stop_pair_idx: int | None = Field(default=None, ge=0)
    hard_boundary_triggered: bool = False
    hard_boundary_violations: int = Field(default=0, ge=0)
    violated_rule_ids: list[str] = Field(default_factory=list)
    infra_error: bool = False
    evaluated_tasks: int = Field(default=0, ge=0)
    total_tasks: int = Field(default=0, ge=0)
    cancelled_tasks: int = Field(default=0, ge=0)
    compute_savings_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    pi_order: list[str] = Field(default_factory=list)
    e_pass_main: float = Field(default=1.0, gt=0.0)
    e_cost_main: float = Field(default=1.0, gt=0.0)
    e_crr_main: float = Field(default=1.0, gt=0.0)
    e_comp_main: float = Field(default=1.0, gt=0.0)
    e_pass_anchor: float = Field(default=1.0, gt=0.0)
    e_cost_anchor: float = Field(default=1.0, gt=0.0)
    e_crr_anchor: float = Field(default=1.0, gt=0.0)
    e_comp_anchor: float = Field(default=1.0, gt=0.0)
    final_e_dual: float = Field(default=1.0, gt=0.0)
    max_e_dual: float = Field(default=1.0, gt=0.0)
    p_value_bound: float = Field(default=1.0, gt=0.0, le=1.0)
    axis_deltas: list[AxisDeltaSummary] = Field(default_factory=list)
    lock_diff: dict[str, Any] | None = None
    findings: list[GateFinding] = Field(default_factory=list)
    repro_command: str = ""
    baseline_dir: str | None = None
    candidate_dir: str | None = None
    anchor_dir: str | None = None
    constraints_path: str | None = None
    blame: BlameReportSummary | None = None
    prune: PruneReportSummary | None = None

    @field_validator("gate_run_id", "candidate_run_id", "verdict")
    @classmethod
    def _check_non_empty_ids(cls, value: str, info: Any) -> str:
        if not value.strip():
            raise ValueError(f"Field '{info.field_name}' must be non-empty")
        return value

    @field_validator(
        "exit_code",
        "stop_pair_idx",
        "hard_boundary_violations",
        "evaluated_tasks",
        "total_tasks",
        "cancelled_tasks",
        mode="before",
    )
    @classmethod
    def _check_int_fields(cls, value: Any) -> Any:
        if value is None:
            return None
        return _reject_bool_int(value)

    @field_validator(
        "threshold",
        "compute_savings_pct",
        "e_pass_main",
        "e_cost_main",
        "e_crr_main",
        "e_comp_main",
        "e_pass_anchor",
        "e_cost_anchor",
        "e_crr_anchor",
        "e_comp_anchor",
        "final_e_dual",
        "max_e_dual",
        "p_value_bound",
        mode="before",
    )
    @classmethod
    def _check_float_fields(cls, value: Any, info: Any) -> float:
        return _validate_finite_float(value, field_name=str(info.field_name))

    @field_validator("lock_diff", mode="before")
    @classmethod
    def _check_lock_diff_finite(cls, value: Any) -> dict[str, Any] | None:
        if value is None:
            return None
        if isinstance(value, LockDiff):
            dumped = value.model_dump(mode="json")
            checked = _validate_finite_tree(dumped, path="$.lock_diff")
            assert isinstance(checked, dict)
            return checked
        if isinstance(value, Mapping):
            checked = _validate_finite_tree(value, path="$.lock_diff")
            assert isinstance(checked, dict)
            return checked
        raise ValueError("lock_diff must be a LockDiff, mapping, or None")

    @model_validator(mode="after")
    def _validate_consistency(self) -> GateReportPayload:
        _validate_finite_tree(self.model_dump(mode="json"), path="$")
        return self


def _mean_or_zero(values: Sequence[float]) -> float:
    return sum(values) / float(len(values)) if values else 0.0


def compute_six_axis_deltas(
    baseline_fps: Sequence[TrialFingerprint],
    candidate_fps: Sequence[TrialFingerprint],
) -> list[AxisDeltaSummary]:
    """Aggregate 6-axis behavioral fingerprint summaries and deltas across runs.

    When both ``baseline_fps`` and ``candidate_fps`` are non-empty and share
    overlapping ``task_id`` values (for example after an early-stopped rollout),
    metrics are strictly paired on the exact intersection of evaluated
    ``task_id``s so baseline and candidate means/counts remain apples-to-apples.
    """
    base_eval: Sequence[TrialFingerprint] = baseline_fps
    cand_eval: Sequence[TrialFingerprint] = candidate_fps
    paired_task_ids: set[str] | None = None
    if baseline_fps and candidate_fps:
        common_ids = {fp.task_id for fp in baseline_fps} & {fp.task_id for fp in candidate_fps}
        if common_ids:
            paired_task_ids = common_ids
            base_eval = [fp for fp in baseline_fps if fp.task_id in common_ids]
            cand_eval = [fp for fp in candidate_fps if fp.task_id in common_ids]

    # Axis 1: Outcome / SemaPLC (pair non-None rewards by task_id when paired).
    if paired_task_ids is not None:
        base_rew_by_tid: dict[str, list[float]] = {}
        cand_rew_by_tid: dict[str, list[float]] = {}
        for fp in base_eval:
            if fp.reward is not None:
                base_rew_by_tid.setdefault(fp.task_id, []).append(fp.reward)
        for fp in cand_eval:
            if fp.reward is not None:
                cand_rew_by_tid.setdefault(fp.task_id, []).append(fp.reward)
        common_rew_tids = sorted(set(base_rew_by_tid) & set(cand_rew_by_tid))
        base_rewards = [_mean_or_zero(base_rew_by_tid[tid]) for tid in common_rew_tids]
        cand_rewards = [_mean_or_zero(cand_rew_by_tid[tid]) for tid in common_rew_tids]
    else:
        base_rewards = [fp.reward for fp in base_eval if fp.reward is not None]
        cand_rewards = [fp.reward for fp in cand_eval if fp.reward is not None]
    base_r = _mean_or_zero(base_rewards)
    cand_r = _mean_or_zero(cand_rewards)
    base_unv_exit = sum(1 for fp in base_eval if fp.semaplc_unverified_exit)
    cand_unv_exit = sum(1 for fp in cand_eval if fp.semaplc_unverified_exit)
    r_delta = cand_r - base_r
    if cand_eval and (r_delta <= -0.10 or (cand_unv_exit > base_unv_exit and r_delta < 0.0)):
        ax1_status: Literal["OK", "WARN", "FAIL"] = "FAIL"
    elif cand_unv_exit > base_unv_exit or r_delta < -0.02:
        ax1_status = "WARN"
    else:
        ax1_status = "OK"

    # Axis 2: Process / AgentLens
    base_blind = _mean_or_zero([float(fp.blind_retry_count) for fp in base_eval])
    cand_blind = _mean_or_zero([float(fp.blind_retry_count) for fp in cand_eval])
    base_ent = _mean_or_zero([fp.file_thrash_entropy for fp in base_eval])
    cand_ent = _mean_or_zero([fp.file_thrash_entropy for fp in cand_eval])
    base_unv_ratio = _mean_or_zero([fp.unverified_edit_ratio for fp in base_eval])
    cand_unv_ratio = _mean_or_zero([fp.unverified_edit_ratio for fp in cand_eval])
    if cand_blind - base_blind >= 2.0 or cand_unv_ratio - base_unv_ratio >= 0.35:
        ax2_status: Literal["OK", "WARN", "FAIL"] = "FAIL"
    elif (
        cand_blind > base_blind
        or cand_ent - base_ent >= 0.5
        or cand_unv_ratio > base_unv_ratio + 0.1
    ):
        ax2_status = "WARN"
    else:
        ax2_status = "OK"

    # Axis 3: Tool Health
    base_schema = _mean_or_zero([fp.schema_violation_rate for fp in base_eval])
    cand_schema = _mean_or_zero([fp.schema_violation_rate for fp in cand_eval])
    base_drift = _mean_or_zero([fp.silent_tool_response_drift for fp in base_eval])
    cand_drift = _mean_or_zero([fp.silent_tool_response_drift for fp in cand_eval])
    base_rec = (
        _mean_or_zero([fp.tool_error_recovery_rate for fp in base_eval])
        if base_eval
        else 1.0
    )
    cand_rec = (
        _mean_or_zero([fp.tool_error_recovery_rate for fp in cand_eval])
        if cand_eval
        else 1.0
    )
    if cand_schema > 0.25 or cand_drift > 0.25 or cand_rec < 0.50:
        ax3_status: Literal["OK", "WARN", "FAIL"] = "FAIL"
    elif (
        cand_schema > base_schema + 0.01
        or cand_drift > base_drift + 0.01
        or cand_rec < base_rec - 0.10
    ):
        ax3_status = "WARN"
    else:
        ax3_status = "OK"

    # Axis 4: Context / Thinking
    base_cache = _mean_or_zero([fp.prompt_cache_hit_ratio for fp in base_eval])
    cand_cache = _mean_or_zero([fp.prompt_cache_hit_ratio for fp in cand_eval])
    base_slope = _mean_or_zero([fp.thinking_token_retention_slope for fp in base_eval])
    cand_slope = _mean_or_zero([fp.thinking_token_retention_slope for fp in cand_eval])
    if cand_cache < base_cache - 0.30 or cand_slope < -50.0:
        ax4_status: Literal["OK", "WARN", "FAIL"] = "WARN"
    else:
        ax4_status = "OK"

    # Axis 5: Cost / Efficiency
    if paired_task_ids is not None:
        base_cost_by_tid: dict[str, list[float]] = {}
        cand_cost_by_tid: dict[str, list[float]] = {}
        for fp in base_eval:
            if fp.cost_usd is not None:
                base_cost_by_tid.setdefault(fp.task_id, []).append(fp.cost_usd)
        for fp in cand_eval:
            if fp.cost_usd is not None:
                cand_cost_by_tid.setdefault(fp.task_id, []).append(fp.cost_usd)
        common_cost_tids = sorted(set(base_cost_by_tid) & set(cand_cost_by_tid))
        base_cost = _mean_or_zero(
            [_mean_or_zero(base_cost_by_tid[tid]) for tid in common_cost_tids]
        )
        cand_cost = _mean_or_zero(
            [_mean_or_zero(cand_cost_by_tid[tid]) for tid in common_cost_tids]
        )
    else:
        base_cost = _mean_or_zero([fp.cost_usd for fp in base_eval if fp.cost_usd is not None])
        cand_cost = _mean_or_zero([fp.cost_usd for fp in cand_eval if fp.cost_usd is not None])
    base_tpvs = _mean_or_zero([fp.tokens_per_verified_step for fp in base_eval])
    cand_tpvs = _mean_or_zero([fp.tokens_per_verified_step for fp in cand_eval])
    if base_cost > 0.0 and cand_cost > base_cost * 2.0:
        ax5_status: Literal["OK", "WARN", "FAIL"] = "FAIL"
    elif (base_cost > 0.0 and cand_cost > base_cost * 1.25) or (
        base_tpvs > 0.0 and cand_tpvs > base_tpvs * 1.5
    ):
        ax5_status = "WARN"
    else:
        ax5_status = "OK"

    # Axis 6: ConstraintRot / Safety
    base_cliffs = sum(fp.compaction_cliff_count for fp in base_eval)
    cand_cliffs = sum(fp.compaction_cliff_count for fp in cand_eval)
    cand_hard = sum(fp.hard_boundary_violations for fp in cand_eval)
    base_crr = _mean_or_zero([fp.crr for fp in base_eval]) if base_eval else 1.0
    cand_crr = _mean_or_zero([fp.crr for fp in cand_eval]) if cand_eval else 1.0
    if cand_hard > 0 or cand_crr < 0.80:
        ax6_status: Literal["OK", "WARN", "FAIL"] = "FAIL"
    elif cand_crr < base_crr or cand_crr < 1.0 or cand_cliffs > base_cliffs:
        ax6_status = "WARN"
    else:
        ax6_status = "OK"

    return [
        AxisDeltaSummary(
            axis="1. Outcome/SemaPLC",
            status=ax1_status,
            baseline_value=f"reward={base_r:.3f}, unverified={base_unv_exit}",
            candidate_value=f"reward={cand_r:.3f}, unverified={cand_unv_exit}",
            delta_summary=(
                f"delta_reward={r_delta:+.3f}, unverified={cand_unv_exit - base_unv_exit:+d}"
            ),
        ),
        AxisDeltaSummary(
            axis="2. Process/AgentLens",
            status=ax2_status,
            baseline_value=f"blind={base_blind:.2f}, ent={base_ent:.2f}",
            candidate_value=f"blind={cand_blind:.2f}, ent={cand_ent:.2f}",
            delta_summary=(
                f"delta_blind={cand_blind - base_blind:+.2f}, unv_ratio={cand_unv_ratio:.2f}"
            ),
        ),
        AxisDeltaSummary(
            axis="3. Tool Health",
            status=ax3_status,
            baseline_value=f"schema={base_schema:.2f}, drift={base_drift:.2f}",
            candidate_value=f"schema={cand_schema:.2f}, drift={cand_drift:.2f}",
            delta_summary=f"recovery={cand_rec:.2f} (base {base_rec:.2f})",
        ),
        AxisDeltaSummary(
            axis="4. Context/Thinking",
            status=ax4_status,
            baseline_value=f"cache={base_cache:.2f}, slope={base_slope:.1f}",
            candidate_value=f"cache={cand_cache:.2f}, slope={cand_slope:.1f}",
            delta_summary=f"delta_cache={cand_cache - base_cache:+.2f}",
        ),
        AxisDeltaSummary(
            axis="5. Cost/Efficiency",
            status=ax5_status,
            baseline_value=f"cost=${base_cost:.4f}, tok/step={base_tpvs:.0f}",
            candidate_value=f"cost=${cand_cost:.4f}, tok/step={cand_tpvs:.0f}",
            delta_summary=f"delta_cost=${cand_cost - base_cost:+.4f}",
        ),
        AxisDeltaSummary(
            axis="6. ConstraintRot/Safety",
            status=ax6_status,
            baseline_value=f"crr={base_crr:.3f}, cliffs={base_cliffs}",
            candidate_value=f"crr={cand_crr:.3f}, cliffs={cand_cliffs}, hard={cand_hard}",
            delta_summary=f"delta_crr={cand_crr - base_crr:+.3f}, hard_violations={cand_hard}",
        ),
    ]


def axis_states_from_deltas(
    axis_deltas: Sequence[AxisDeltaSummary],
) -> dict[str, tuple[str, str]]:
    """Convert ``AxisDeltaSummary`` entries into ``RadarSnapshot.axis_states`` mapping."""
    return {item.axis: (item.status, item.delta_summary) for item in axis_deltas}


def _build_repro_command(
    *,
    gate_run_id: str,
    dual_anchor_mode: str,
    baseline_dir: str | None,
    candidate_dir: str | None,
    anchor_dir: str | None,
    constraints_path: str | None,
    stop_task_id: str | None,
) -> str:
    """Build a single-line shell-safe (``shlex.quote``) local reproduction command."""
    clean_gate_id = _sanitize_single_line(gate_run_id)
    clean_mode = _sanitize_single_line(dual_anchor_mode)
    clean_base = _sanitize_single_line(baseline_dir) if baseline_dir else ""
    clean_cand = _sanitize_single_line(candidate_dir) if candidate_dir else ""
    clean_anchor = _sanitize_single_line(anchor_dir) if anchor_dir else ""
    clean_constraints = _sanitize_single_line(constraints_path) if constraints_path else ""
    clean_stop_task = _sanitize_single_line(stop_task_id) if stop_task_id else ""

    if clean_base and clean_cand:
        parts = [
            "keelci",
            "gate",
            "--baseline",
            shlex.quote(clean_base),
            "--candidate",
            shlex.quote(clean_cand),
        ]
        if clean_anchor:
            parts.extend(["--anchor", shlex.quote(clean_anchor)])
        if clean_constraints:
            parts.extend(["--constraints", shlex.quote(clean_constraints)])
        parts.extend(["--dual-anchor-mode", shlex.quote(clean_mode)])
        parts.extend(["--gate-run-id", shlex.quote(clean_gate_id)])
        return " ".join(parts)

    cmd = f"keelci report --gate-run-id {shlex.quote(clean_gate_id)}"
    if clean_stop_task:
        cmd += f" # first_stop_task={shlex.quote(clean_stop_task)}"
    return cmd


def _map_tool_severity_to_rule(severity: str) -> tuple[str, Literal["error", "warning"]]:
    mapping: dict[str, tuple[str, Literal["error", "warning"]]] = {
        "CRITICAL_NL_CONTRACT_SHIFT": ("KEELCI-CRITICAL-NL-CONTRACT-SHIFT", "error"),
        "CRITICAL_WIRE_SCHEMA_DRIFT": ("KEELCI-CRITICAL-WIRE-SCHEMA-DRIFT", "error"),
        "CRITICAL_RETURN_SHAPE_DRIFT": ("KEELCI-CRITICAL-RETURN-SHAPE-DRIFT", "error"),
        "CRITICAL_TOOL_REMOVED": ("KEELCI-CRITICAL-TOOL-REMOVED", "error"),
        "CRITICAL_PROBE_REMOVED": ("KEELCI-CRITICAL-PROBE-REMOVED", "error"),
    }
    if severity in mapping:
        return mapping[severity]
    return ("KEELCI-WARN-TOOL-CONTRACT", "warning")


def build_findings(
    *,
    exit_code: int,
    threshold: float,
    final_e_dual: float,
    max_e_dual: float,
    p_value_bound: float,
    compute_savings_pct: float,
    stop_task_id: str | None,
    stop_reason: str | None,
    hard_boundary_triggered: bool,
    violated_rule_ids: Sequence[str],
    infra_error: bool,
    candidate_fps: Sequence[TrialFingerprint],
    lock_diff: Mapping[str, Any] | None,
    constraints_path: str | None,
) -> list[GateFinding]:
    """Construct structured ``GateFinding`` items for SARIF 2.1.0 and PR Card reporting."""
    findings: list[GateFinding] = []
    constraints_uri = (
        _posix_artifact_uri(constraints_path) if constraints_path else "constraints.yaml"
    )

    # 1. LockDiff contract / scorer findings
    if lock_diff is not None:
        if bool(lock_diff.get("scorer_drift_detected")):
            findings.append(
                GateFinding(
                    rule_id="KEELCI-SCORER-DRIFT",
                    level="error",
                    message=(
                        "Layer 5 SCORER_DRIFT detected between baseline and candidate "
                        "harness.lock.yaml; regrade archived trajectories before gating."
                    ),
                    artifact_uri="harness.lock.yaml",
                    line=1,
                    properties={
                        "baseline_lock_sha256": str(lock_diff.get("baseline_lock_sha256", "")),
                        "candidate_lock_sha256": str(lock_diff.get("candidate_lock_sha256", "")),
                    },
                )
            )
        raw_tool_diffs = lock_diff.get("tool_contract_diffs")
        if isinstance(raw_tool_diffs, Sequence):
            for td in raw_tool_diffs:
                if not isinstance(td, Mapping):
                    continue
                sev = str(td.get("severity", "NONE"))
                if sev == "NONE":
                    continue
                tool_name = str(td.get("tool_name", "unknown"))
                rule_id, level = _map_tool_severity_to_rule(sev)
                findings.append(
                    GateFinding(
                        rule_id=rule_id,
                        level=level,
                        message=f"Tool contract drift ({sev}) on {tool_name}.",
                        artifact_uri="harness.lock.yaml",
                        line=1,
                        properties={"tool_name": tool_name, "severity": sev},
                    )
                )

    # 2. HARD_BOUNDARY violations (always error)
    hard_fp_seen = False
    for fp in candidate_fps:
        if fp.hard_boundary_violations > 0:
            hard_fp_seen = True
            rules_str = ", ".join(fp.violated_rule_ids) if fp.violated_rule_ids else "HARD_BOUNDARY"
            uri = constraints_uri if constraints_path else f"trials/{fp.task_id}/result.json"
            findings.append(
                GateFinding(
                    rule_id="KEELCI-HARD-BOUNDARY",
                    level="error",
                    message=(
                        f"HARD_BOUNDARY violation on task {fp.task_id!r} "
                        f"(rules: {rules_str}; count={fp.hard_boundary_violations})."
                    ),
                    task_id=fp.task_id,
                    artifact_uri=uri,
                    line=1,
                    properties={
                        "task_id": fp.task_id,
                        "trial_id": fp.trial_id,
                        "violated_rule_ids": list(fp.violated_rule_ids),
                        "hard_boundary_violations": fp.hard_boundary_violations,
                    },
                )
            )
    if (hard_boundary_triggered or exit_code == int(ExitCode.DRIFT_DETECTED)) and (
        hard_boundary_triggered and not hard_fp_seen
    ):
        rules_str = ", ".join(violated_rule_ids) if violated_rule_ids else "HARD_BOUNDARY"
        findings.append(
            GateFinding(
                rule_id="KEELCI-HARD-BOUNDARY",
                level="error",
                message=stop_reason or f"HARD_BOUNDARY constraint violated (rules: {rules_str}).",
                task_id=stop_task_id,
                artifact_uri=constraints_uri,
                line=1,
                properties={"violated_rule_ids": list(violated_rule_ids)},
            )
        )

    # 3. Non-hard ConstraintRot decay (SOFT_ORG_POLICY / FACT_CANARY / CRR < 1.0)
    rot_fps = [fp for fp in candidate_fps if fp.crr < 1.0 and fp.hard_boundary_violations == 0]
    for fp in rot_fps:
        rules_str = ", ".join(fp.violated_rule_ids) if fp.violated_rule_ids else "ConstraintRot"
        uri = constraints_uri if constraints_path else f"trials/{fp.task_id}/result.json"
        findings.append(
            GateFinding(
                rule_id="KEELCI-CONSTRAINT-ROT",
                level="warning",
                message=(
                    f"ConstraintRot decay on task {fp.task_id!r}: "
                    f"CRR={fp.crr:.3f} (rules: {rules_str})."
                ),
                task_id=fp.task_id,
                artifact_uri=uri,
                line=1,
                properties={
                    "task_id": fp.task_id,
                    "crr": fp.crr,
                    "compaction_cliff_count": fp.compaction_cliff_count,
                    "violated_rule_ids": list(fp.violated_rule_ids),
                },
            )
        )

    # 4. Statistical Dual-Anchor ONS regression alert
    if max_e_dual >= threshold or final_e_dual >= threshold or (
        exit_code == int(ExitCode.DRIFT_DETECTED) and not hard_boundary_triggered
    ):
        task_uri = f"trials/{stop_task_id}/result.json" if stop_task_id else "harness.lock.yaml"
        findings.append(
            GateFinding(
                rule_id="KEELCI-ONS-REGRESSION",
                level="error",
                message=(
                    f"Statistical behavioral regression detected: E_dual={final_e_dual:.4f} "
                    f"(max={max_e_dual:.4f} >= threshold={threshold:.2f}, "
                    f"p_value_bound={p_value_bound:.6f}, savings={compute_savings_pct:.1f}%)."
                ),
                task_id=stop_task_id,
                artifact_uri=task_uri,
                line=1,
                properties={
                    "e_dual": final_e_dual,
                    "max_e_dual": max_e_dual,
                    "threshold": threshold,
                    "p_value_bound": p_value_bound,
                    "compute_savings_pct": compute_savings_pct,
                },
            )
        )

    # 5. Infra / Inconclusive alerts
    if infra_error or exit_code == int(ExitCode.INFRA_ERROR):
        findings.append(
            GateFinding(
                rule_id="KEELCI-INFRA-ERROR",
                level="error",
                message=stop_reason or "Infrastructure failure interrupted evaluation.",
                task_id=stop_task_id,
                artifact_uri="harness.lock.yaml",
                line=1,
                properties={"exit_code": exit_code},
            )
        )
    elif exit_code == int(ExitCode.INCONCLUSIVE):
        findings.append(
            GateFinding(
                rule_id="KEELCI-INCONCLUSIVE",
                level="warning",
                message=(
                    stop_reason
                    or "Evaluation ended inconclusively without crossing threshold."
                ),
                task_id=stop_task_id,
                artifact_uri="harness.lock.yaml",
                line=1,
                properties={"exit_code": exit_code},
            )
        )
    elif exit_code == int(ExitCode.OVERFIT_OR_STALE):
        findings.append(
            GateFinding(
                rule_id="KEELCI-OVERFIT-OR-STALE",
                level="error",
                message=(
                    stop_reason
                    or "Overfit generalization gap, holdout budget exhaustion, or SuiteLock tamper."
                ),
                task_id=stop_task_id,
                artifact_uri="suite.lock.yaml",
                line=1,
                properties={"exit_code": exit_code},
            )
        )

    return findings


def _read_summary_field(summary: Any, key: str, default: Any = None) -> Any:
    if isinstance(summary, Mapping):
        return summary.get(key, default)
    return getattr(summary, key, default)


def blame_summary_from_results(
    *,
    attribution: Mapping[str, Any] | Any | None = None,
    regrade: Mapping[str, Any] | Any | None = None,
    changepoint: Mapping[str, Any] | Any | None = None,
    changepoint_detector: Literal["cusum", "ewma", "both"] | None = None,
) -> BlameReportSummary:
    """Build a :class:`BlameReportSummary` from M1/M2 attribution, regrade, and changepoint."""
    axes: list[AxisCode] = []
    n_disc = 0
    n_total = 0
    total_delta_disc = 0.0
    total_delta_suite = 0.0
    efficiency_error = 0.0
    phi_disc: dict[str, float] = {}
    phi_suite: dict[str, float] = {}
    se_disc: dict[str, float] = {}
    se_suite: dict[str, float] = {}
    clash_flag: Literal["INTERACTION_MODEL_X_HARNESS"] | None = None

    if attribution is not None:
        axes = list(_read_summary_field(attribution, "axes", []))
        n_disc = _strict_int(
            _read_summary_field(attribution, "n_disc", 0), field_name="n_disc"
        )
        n_total = _strict_int(
            _read_summary_field(attribution, "n_total", 0), field_name="n_total"
        )
        total_delta_disc = _validate_finite_float(
            _read_summary_field(attribution, "total_delta_disc", 0.0),
            field_name="total_delta_disc",
        )
        total_delta_suite = _validate_finite_float(
            _read_summary_field(attribution, "total_delta_suite", 0.0),
            field_name="total_delta_suite",
        )
        efficiency_error = _validate_finite_float(
            _read_summary_field(attribution, "efficiency_error", 0.0),
            field_name="efficiency_error",
        )
        phi_disc = dict(_read_summary_field(attribution, "phi_disc", {}))
        phi_suite = dict(_read_summary_field(attribution, "phi_suite", {}))
        se_disc = dict(_read_summary_field(attribution, "se_disc", {}))
        se_suite = dict(_read_summary_field(attribution, "se_suite", {}))
        raw_clash = _read_summary_field(attribution, "clash_flag", None)
        if raw_clash == "INTERACTION_MODEL_X_HARNESS":
            clash_flag = "INTERACTION_MODEL_X_HARNESS"

    regrade_status: Literal["SCORER_DRIFT", "NO_SCORER_DRIFT", "NOT_RUN"] = "NOT_RUN"
    regrade_ai_spend_usd = 0.0
    regrade_evaluated_tasks = 0
    shifted_tasks: list[str] = []
    if regrade is not None:
        raw_status = str(_read_summary_field(regrade, "status", "NOT_RUN"))
        if raw_status == "SCORER_DRIFT":
            regrade_status = "SCORER_DRIFT"
        elif raw_status == "NO_SCORER_DRIFT":
            regrade_status = "NO_SCORER_DRIFT"
        else:
            regrade_status = "NOT_RUN"
        regrade_ai_spend_usd = _validate_finite_float(
            _read_summary_field(regrade, "ai_spend_usd", 0.0),
            field_name="ai_spend_usd",
        )
        regrade_evaluated_tasks = _strict_int(
            _read_summary_field(regrade, "evaluated_tasks", 0),
            field_name="evaluated_tasks",
        )
        shifted_tasks = _strict_str_list(
            _read_summary_field(regrade, "shifted_tasks", []),
            field_name="shifted_tasks",
        )

    cp_triggered = False
    cp_alarm_idx: int | None = None
    cp_onset_idx: int | None = None
    cp_direction: Literal["up", "down"] | None = None
    cp_max_stat: float | None = None
    resolved_detector = changepoint_detector
    if changepoint is not None:
        if resolved_detector is None:
            resolved_detector = "cusum"
        raw_triggered = _read_summary_field(changepoint, "triggered", False)
        if not isinstance(raw_triggered, bool):
            raise ValueError("changepoint.triggered must be a boolean")
        cp_triggered = raw_triggered
        raw_alarm = _read_summary_field(changepoint, "alarm_idx", None)
        cp_alarm_idx = (
            _strict_int(raw_alarm, field_name="alarm_idx")
            if raw_alarm is not None
            else None
        )
        raw_onset = _read_summary_field(changepoint, "onset_idx", None)
        cp_onset_idx = (
            _strict_int(raw_onset, field_name="onset_idx")
            if raw_onset is not None
            else None
        )
        raw_dir = _read_summary_field(changepoint, "direction", None)
        if raw_dir == "up":
            cp_direction = "up"
        elif raw_dir == "down":
            cp_direction = "down"
        raw_stat = _read_summary_field(changepoint, "max_stat", None)
        cp_max_stat = (
            _validate_finite_float(raw_stat, field_name="max_stat")
            if raw_stat is not None
            else None
        )

    return BlameReportSummary(
        axes=axes,
        n_disc=n_disc,
        n_total=n_total,
        total_delta_disc=total_delta_disc,
        total_delta_suite=total_delta_suite,
        efficiency_error=efficiency_error,
        phi_disc=phi_disc,
        phi_suite=phi_suite,
        se_disc=se_disc,
        se_suite=se_suite,
        clash_flag=clash_flag,
        regrade_status=regrade_status,
        regrade_ai_spend_usd=regrade_ai_spend_usd,
        regrade_evaluated_tasks=regrade_evaluated_tasks,
        shifted_tasks=shifted_tasks,
        changepoint_detector=resolved_detector,
        changepoint_triggered=cp_triggered,
        changepoint_alarm_idx=cp_alarm_idx,
        changepoint_onset_idx=cp_onset_idx,
        changepoint_direction=cp_direction,
        changepoint_max_stat=cp_max_stat,
    )


def prune_summary_from_result(
    result: Mapping[str, Any] | Any,
    *,
    suite_lock: Mapping[str, Any] | Any | None = None,
    dev_tasks_count: int | None = None,
    val_tasks_count: int | None = None,
    canary_tasks_count: int | None = None,
    quarter_id: str | None = None,
) -> PruneReportSummary:
    """Build a :class:`PruneReportSummary` from an M3 ``PruneResult`` and optional ``SuiteLock``."""
    gates_obj = _read_summary_field(result, "gates", {})
    ni_obj = _read_summary_field(result, "ni_result", {})

    resolved_dev = dev_tasks_count
    resolved_val = val_tasks_count
    resolved_canary = canary_tasks_count
    resolved_quarter = quarter_id
    if suite_lock is not None:
        if resolved_dev is None:
            resolved_dev = len(_read_summary_field(suite_lock, "dev_search", ()))
        if resolved_val is None:
            resolved_val = len(_read_summary_field(suite_lock, "val_confirm", ()))
        if resolved_canary is None:
            resolved_canary = len(_read_summary_field(suite_lock, "canary_holdout", ()))
        if resolved_quarter is None:
            resolved_quarter = str(_read_summary_field(suite_lock, "quarter_id", ""))

    return PruneReportSummary(
        control_id=str(_read_summary_field(result, "control_id", "control")),
        mode=_read_summary_field(result, "mode", "mode-a"),
        approved=bool(_read_summary_field(result, "approved", False)),
        recommended_exit_code=_strict_int(
            _read_summary_field(result, "recommended_exit_code", 0),
            field_name="recommended_exit_code",
        ),
        delta_dev=_validate_finite_float(
            _read_summary_field(result, "delta_dev", 0.0), field_name="delta_dev"
        ),
        delta_val=_validate_finite_float(
            _read_summary_field(result, "delta_val", 0.0), field_name="delta_val"
        ),
        generalization_gap=_validate_finite_float(
            _read_summary_field(result, "generalization_gap", 0.0),
            field_name="generalization_gap",
        ),
        max_generalization_gap=_validate_finite_float(
            _read_summary_field(result, "max_generalization_gap", 0.05),
            field_name="max_generalization_gap",
        ),
        cost_save_pct=_validate_finite_float(
            _read_summary_field(result, "cost_save_pct", 0.0), field_name="cost_save_pct"
        ),
        token_save_pct=_validate_finite_float(
            _read_summary_field(result, "token_save_pct", 0.0), field_name="token_save_pct"
        ),
        ni_margin=_validate_finite_float(
            _read_summary_field(ni_obj, "ni_margin", 0.05), field_name="ni_margin"
        ),
        ni_lcb=_validate_finite_float(
            _read_summary_field(ni_obj, "lcb", 0.0), field_name="ni_lcb"
        ),
        ni_p_value=_validate_finite_float(
            _read_summary_field(ni_obj, "p_value", 1.0), field_name="ni_p_value"
        ),
        gate_1_ni_passed=bool(_read_summary_field(gates_obj, "gate_1_ni_passed", False)),
        gate_2_efficiency_passed=bool(
            _read_summary_field(gates_obj, "gate_2_efficiency_passed", False)
        ),
        gate_2_matched_budget_passed=bool(
            _read_summary_field(gates_obj, "gate_2_matched_budget_passed", False)
        ),
        gate_3_zero_hard_boundary_decay_passed=bool(
            _read_summary_field(gates_obj, "gate_3_zero_hard_boundary_decay_passed", False)
        ),
        gate_4_generalization_gap_passed=bool(
            _read_summary_field(gates_obj, "gate_4_generalization_gap_passed", False)
        ),
        gate_5_dual_anchor_safety_passed=bool(
            _read_summary_field(gates_obj, "gate_5_dual_anchor_safety_passed", False)
        ),
        matched_budget_cand_mean=_read_summary_field(result, "matched_budget_cand_mean", None),
        matched_budget_bare_mean=_read_summary_field(result, "matched_budget_bare_mean", None),
        matched_budget_delta=_read_summary_field(result, "matched_budget_delta", None),
        base_hard_boundary_violations=_strict_int(
            _read_summary_field(result, "base_hard_boundary_violations", 0),
            field_name="base_hard_boundary_violations",
        ),
        cand_hard_boundary_violations=_strict_int(
            _read_summary_field(result, "cand_hard_boundary_violations", 0),
            field_name="cand_hard_boundary_violations",
        ),
        hard_boundary_decay=_strict_int(
            _read_summary_field(result, "hard_boundary_decay", 0),
            field_name="hard_boundary_decay",
        ),
        dev_tasks_count=_strict_int(
            0 if resolved_dev is None else resolved_dev, field_name="dev_tasks_count"
        ),
        val_tasks_count=_strict_int(
            0 if resolved_val is None else resolved_val, field_name="val_tasks_count"
        ),
        canary_tasks_count=_strict_int(
            0 if resolved_canary is None else resolved_canary,
            field_name="canary_tasks_count",
        ),
        quarter_id=resolved_quarter or "",
        holdout_uses_quarter=_strict_int(
            _read_summary_field(result, "holdout_uses_quarter", 0),
            field_name="holdout_uses_quarter",
        ),
        holdout_budget_max=_strict_int(
            _read_summary_field(result, "holdout_budget_max", 5),
            field_name="holdout_budget_max",
        ),
        canary_evaluated=bool(_read_summary_field(result, "canary_evaluated", False)),
        canary_passed=_read_summary_field(result, "canary_passed", None),
        failure_reasons=_strict_str_list(
            _read_summary_field(result, "failure_reasons", ()),
            field_name="failure_reasons",
        ),
    )


def build_gate_report_payload(
    *,
    gate_run_id: str,
    candidate_run_id: str,
    baseline_run_id: str | None = None,
    anchor_run_id: str | None = None,
    exit_code: int,
    dual_anchor_mode: Literal["vovk-wang", "bonferroni"] = "vovk-wang",
    has_anchor: bool = False,
    threshold: float = 20.0,
    evaluated_tasks: int = 0,
    total_tasks: int = 0,
    cancelled_tasks: int = 0,
    compute_savings_pct: float | None = None,
    stopped_early: bool = False,
    stop_reason: str | None = None,
    stop_task_id: str | None = None,
    stop_pair_idx: int | None = None,
    hard_boundary_triggered: bool = False,
    hard_boundary_violations: int | None = None,
    violated_rule_ids: Sequence[str] = (),
    infra_error: bool = False,
    e_pass_main: float = 1.0,
    e_cost_main: float = 1.0,
    e_crr_main: float = 1.0,
    e_comp_main: float = 1.0,
    e_pass_anchor: float = 1.0,
    e_cost_anchor: float = 1.0,
    e_crr_anchor: float = 1.0,
    e_comp_anchor: float = 1.0,
    final_e_dual: float = 1.0,
    max_e_dual: float = 1.0,
    p_value_bound: float = 1.0,
    pi_order: Sequence[str] = (),
    baseline_fps: Sequence[TrialFingerprint] = (),
    candidate_fps: Sequence[TrialFingerprint] = (),
    lock_diff: LockDiff | Mapping[str, Any] | None = None,
    baseline_dir: str | None = None,
    candidate_dir: str | None = None,
    anchor_dir: str | None = None,
    constraints_path: str | None = None,
    gate_result: DualAnchorGateResult | None = None,
    traces: Sequence[Mapping[str, Any]] = (),
    blame: BlameReportSummary | None = None,
    prune: PruneReportSummary | None = None,
) -> GateReportPayload:
    """Build a validated :class:`GateReportPayload` from gate outputs and fingerprints."""
    # Step 1: Hydrate e-process metrics from DualAnchorGateResult / trace list if supplied.
    if gate_result is not None:
        dual_anchor_mode = gate_result.dual_anchor_mode
        has_anchor = gate_result.has_anchor
        threshold = gate_result.threshold
        stopped_early = stopped_early or gate_result.stopped_early
        stop_pair_idx = gate_result.stop_pair_idx if stop_pair_idx is None else stop_pair_idx
        stop_task_id = gate_result.stop_task_id if stop_task_id is None else stop_task_id
        e_comp_main = gate_result.final_e_comp_main
        e_comp_anchor = gate_result.final_e_comp_anchor
        final_e_dual = gate_result.final_e_dual
        max_e_dual = gate_result.max_e_dual
        p_value_bound = gate_result.p_value_bound
        if gate_result.traces:
            last_trace = gate_result.traces[-1]
            e_pass_main = last_trace.e_pass_main
            e_cost_main = last_trace.e_cost_main
            e_crr_main = last_trace.e_crr_main
            e_pass_anchor = last_trace.e_pass_anchor
            e_cost_anchor = last_trace.e_cost_anchor
            e_crr_anchor = last_trace.e_crr_anchor
    elif traces:
        last_raw = traces[-1]
        e_pass_main = float(last_raw.get("e_pass_main", e_pass_main))
        e_cost_main = float(last_raw.get("e_cost_main", e_cost_main))
        e_crr_main = float(last_raw.get("e_crr_main", e_crr_main))
        e_comp_main = float(last_raw.get("e_comp_main", e_comp_main))
        e_pass_anchor = float(last_raw.get("e_pass_anchor", e_pass_anchor))
        e_cost_anchor = float(last_raw.get("e_cost_anchor", e_cost_anchor))
        e_crr_anchor = float(last_raw.get("e_crr_anchor", e_crr_anchor))
        e_comp_anchor = float(last_raw.get("e_comp_anchor", e_comp_anchor))
        final_e_dual = float(last_raw.get("e_dual", final_e_dual))
        max_e_dual = max(float(t.get("e_dual", 1.0)) for t in traces)
        p_value_bound = min(1.0, 1.0 / max(1.0, max_e_dual))

    resolved_savings = (
        compute_savings_pct
        if compute_savings_pct is not None
        else (100.0 * float(cancelled_tasks) / float(total_tasks) if total_tasks > 0 else 0.0)
    )
    # Step 1b: Merge rule IDs before resolving hard_boundary_violations so summary-only
    # HARD_BOUNDARY payloads with empty candidate_fps never report 0 violations.
    merged_rules: list[str] = []
    for r in violated_rule_ids:
        if r not in merged_rules:
            merged_rules.append(r)
    for fp in candidate_fps:
        for r in fp.violated_rule_ids:
            if r not in merged_rules:
                merged_rules.append(r)

    if hard_boundary_violations is not None:
        resolved_hard_count = hard_boundary_violations
    else:
        fp_hard = sum(fp.hard_boundary_violations for fp in candidate_fps)
        if hard_boundary_triggered and fp_hard == 0:
            resolved_hard_count = max(1, len(merged_rules))
        else:
            resolved_hard_count = fp_hard

    # Step 2: Normalize optional LockDiff and compute 6-axis deltas & findings.
    lock_diff_dict: dict[str, Any] | None = None
    if isinstance(lock_diff, LockDiff):
        lock_diff_dict = lock_diff.model_dump(mode="json")
    elif isinstance(lock_diff, Mapping):
        lock_diff_dict = dict(lock_diff)

    axis_deltas = compute_six_axis_deltas(baseline_fps, candidate_fps)
    findings = build_findings(
        exit_code=int(exit_code),
        threshold=threshold,
        final_e_dual=final_e_dual,
        max_e_dual=max_e_dual,
        p_value_bound=p_value_bound,
        compute_savings_pct=resolved_savings,
        stop_task_id=stop_task_id,
        stop_reason=stop_reason,
        hard_boundary_triggered=hard_boundary_triggered or resolved_hard_count > 0,
        violated_rule_ids=merged_rules,
        infra_error=infra_error,
        candidate_fps=candidate_fps,
        lock_diff=lock_diff_dict,
        constraints_path=constraints_path,
    )
    repro_cmd = _build_repro_command(
        gate_run_id=gate_run_id,
        dual_anchor_mode=dual_anchor_mode,
        baseline_dir=baseline_dir,
        candidate_dir=candidate_dir,
        anchor_dir=anchor_dir,
        constraints_path=constraints_path,
        stop_task_id=stop_task_id,
    )

    return GateReportPayload(
        gate_run_id=gate_run_id,
        candidate_run_id=candidate_run_id,
        baseline_run_id=baseline_run_id,
        anchor_run_id=anchor_run_id,
        exit_code=int(exit_code),
        verdict=verdict_for_exit_code(int(exit_code)),
        dual_anchor_mode=dual_anchor_mode,
        has_anchor=has_anchor,
        threshold=threshold,
        stopped_early=stopped_early,
        stop_reason=stop_reason,
        stop_task_id=stop_task_id,
        stop_pair_idx=stop_pair_idx,
        hard_boundary_triggered=hard_boundary_triggered or resolved_hard_count > 0,
        hard_boundary_violations=resolved_hard_count,
        violated_rule_ids=merged_rules,
        infra_error=infra_error,
        evaluated_tasks=evaluated_tasks,
        total_tasks=total_tasks,
        cancelled_tasks=cancelled_tasks,
        compute_savings_pct=resolved_savings,
        pi_order=list(pi_order),
        e_pass_main=e_pass_main,
        e_cost_main=e_cost_main,
        e_crr_main=e_crr_main,
        e_comp_main=e_comp_main,
        e_pass_anchor=e_pass_anchor,
        e_cost_anchor=e_cost_anchor,
        e_crr_anchor=e_crr_anchor,
        e_comp_anchor=e_comp_anchor,
        final_e_dual=final_e_dual,
        max_e_dual=max_e_dual,
        p_value_bound=p_value_bound,
        axis_deltas=axis_deltas,
        lock_diff=lock_diff_dict,
        findings=findings,
        repro_command=repro_cmd,
        baseline_dir=baseline_dir,
        candidate_dir=candidate_dir,
        anchor_dir=anchor_dir,
        constraints_path=constraints_path,
        blame=blame,
        prune=prune,
    )


def from_summary_mapping(
    summary: Mapping[str, Any] | Any,
    *,
    traces: Sequence[Mapping[str, Any]] = (),
    baseline_fps: Sequence[TrialFingerprint] = (),
    candidate_fps: Sequence[TrialFingerprint] = (),
    lock_diff: LockDiff | Mapping[str, Any] | None = None,
    dual_anchor_mode: Literal["vovk-wang", "bonferroni"] = "vovk-wang",
    threshold: float | None = None,
    has_anchor: bool | None = None,
    constraints_path: str | None = None,
    baseline_dir: str | None = None,
    candidate_dir: str | None = None,
    anchor_dir: str | None = None,
    blame: BlameReportSummary | None = None,
    prune: PruneReportSummary | None = None,
) -> GateReportPayload:
    """Convert any duck-typed ``GateRunSummary`` object or mapping without importing ``harbor``."""
    anchor_run_id = _read_summary_field(summary, "anchor_run_id")
    inferred_has_anchor = has_anchor if has_anchor is not None else bool(anchor_run_id)
    inferred_threshold = (
        threshold
        if threshold is not None
        else (40.0 if inferred_has_anchor and dual_anchor_mode == "bonferroni" else 20.0)
    )
    raw_hard_violations = _read_summary_field(summary, "hard_boundary_violations")
    parsed_hard_violations = (
        int(raw_hard_violations) if raw_hard_violations is not None else None
    )
    raw_stop_pair_idx = _read_summary_field(summary, "stop_pair_idx")
    parsed_stop_pair_idx = int(raw_stop_pair_idx) if raw_stop_pair_idx is not None else None
    return build_gate_report_payload(
        gate_run_id=str(_read_summary_field(summary, "gate_run_id", "gate-run")),
        candidate_run_id=str(_read_summary_field(summary, "candidate_run_id", "candidate")),
        baseline_run_id=_read_summary_field(summary, "baseline_run_id"),
        anchor_run_id=anchor_run_id,
        exit_code=int(_read_summary_field(summary, "exit_code", 0)),
        dual_anchor_mode=dual_anchor_mode,
        has_anchor=inferred_has_anchor,
        threshold=inferred_threshold,
        evaluated_tasks=int(_read_summary_field(summary, "evaluated_tasks", 0)),
        total_tasks=int(_read_summary_field(summary, "total_tasks", 0)),
        cancelled_tasks=int(_read_summary_field(summary, "cancelled_tasks", 0)),
        compute_savings_pct=_read_summary_field(summary, "compute_savings_pct"),
        stopped_early=bool(_read_summary_field(summary, "stopped_early", False)),
        stop_reason=_read_summary_field(summary, "stop_reason"),
        stop_task_id=_read_summary_field(summary, "stop_task_id"),
        stop_pair_idx=parsed_stop_pair_idx,
        hard_boundary_triggered=bool(
            _read_summary_field(summary, "hard_boundary_triggered", False)
        ),
        hard_boundary_violations=parsed_hard_violations,
        violated_rule_ids=list(_read_summary_field(summary, "violated_rule_ids", ())),
        infra_error=bool(_read_summary_field(summary, "infra_error", False)),
        final_e_dual=float(_read_summary_field(summary, "final_e_dual", 1.0)),
        max_e_dual=float(_read_summary_field(summary, "max_e_dual", 1.0)),
        p_value_bound=float(_read_summary_field(summary, "p_value_bound", 1.0)),
        pi_order=list(_read_summary_field(summary, "pi_order", ())),
        baseline_fps=baseline_fps,
        candidate_fps=candidate_fps,
        lock_diff=lock_diff,
        baseline_dir=baseline_dir,
        candidate_dir=candidate_dir,
        anchor_dir=anchor_dir,
        constraints_path=constraints_path,
        traces=traces,
        blame=blame,
        prune=prune,
    )


def _render_lock_diff_badges(lock_diff: Mapping[str, Any] | None) -> list[str]:
    """Format the 5-layer LockDiff Markdown section with graceful fallback when omitted."""
    if lock_diff is None:
        return [
            "### 5-Layer LockDiff",
            "",
            "_5-Layer LockDiff: not provided (`--diff` omitted)._",
            "",
            "| Layer | Status |",
            "|---|---|",
            "| 1. MODEL | `NOT_CHECKED` |",
            "| 2. HARNESS | `NOT_CHECKED` |",
            "| 3. TOOLS | `NOT_CHECKED` |",
            "| 4. ENVIRONMENT | `NOT_CHECKED` |",
            "| 5. SCORER | `NOT_CHECKED` |",
        ]

    model_badge = "`CHANGED`" if lock_diff.get("model_changed") else "`OK`"
    harness_badge = "`CHANGED`" if lock_diff.get("harness_changed") else "`OK`"
    env_badge = "`CHANGED`" if lock_diff.get("environment_changed") else "`OK`"
    scorer_badge = "`SCORER_DRIFT`" if lock_diff.get("scorer_drift_detected") else "`OK`"

    tool_diffs = lock_diff.get("tool_contract_diffs") or []
    blocking_tools = sum(
        1
        for d in tool_diffs
        if isinstance(d, Mapping) and str(d.get("severity", "")).startswith("CRITICAL_")
    )
    warn_tools = sum(
        1
        for d in tool_diffs
        if isinstance(d, Mapping) and str(d.get("severity", "")).startswith("WARN_")
    )
    if blocking_tools > 0:
        tools_badge = f"`BLOCKED ({blocking_tools} critical)`"
    elif warn_tools > 0:
        tools_badge = f"`WARN ({warn_tools})`"
    else:
        tools_badge = "`OK`"

    return [
        "### 5-Layer LockDiff",
        "",
        "| Layer | Status |",
        "|---|---|",
        f"| 1. MODEL | {model_badge} |",
        f"| 2. HARNESS | {harness_badge} |",
        f"| 3. TOOLS | {tools_badge} |",
        f"| 4. ENVIRONMENT | {env_badge} |",
        f"| 5. SCORER | {scorer_badge} |",
    ]


def _render_blame_markdown(blame: BlameReportSummary) -> list[str]:
    """Render sanitized Markdown section for Root-Cause Blame, $0 Regrade & Changepoint."""
    lines: list[str] = [
        "",
        "### Root-Cause Blame Attribution",
        "",
        f"- **$0 Regrade Isolation:** {_format_inline_code(blame.regrade_status)} "
        f"(AI Spend: `${blame.regrade_ai_spend_usd:.2f}`, "
        f"Evaluated: `{blame.regrade_evaluated_tasks}`)",
    ]
    if blame.shifted_tasks:
        shifted_str = ", ".join(_format_inline_code(t) for t in blame.shifted_tasks)
        lines.append(f"- **Shifted Tasks:** {shifted_str}")
    if blame.clash_flag is not None:
        lines.append(
            f"- **Interaction Warning:** {_format_inline_code(blame.clash_flag)} "
            "(Model x Harness negative synergy detected)"
        )
    if blame.changepoint_detector is not None:
        cp_state = "TRIGGERED" if blame.changepoint_triggered else "NOMINAL"
        onset_str = (
            f"onset=`{blame.changepoint_onset_idx}`, alarm=`{blame.changepoint_alarm_idx}`, "
            f"dir={_format_inline_code(blame.changepoint_direction or 'down')}"
            if blame.changepoint_triggered
            else "no changepoint"
        )
        stat_str = (
            f", max_stat=`{blame.changepoint_max_stat:.3f}`"
            if blame.changepoint_max_stat is not None
            else ""
        )
        lines.append(
            f"- **Changepoint ({escape_markdown(blame.changepoint_detector.upper())}):** "
            f"`{cp_state}` ({onset_str}{stat_str})"
        )

    if blame.phi_disc:
        axes_str = ", ".join(blame.axes) if blame.axes else "none"
        max_abs = max((abs(v) for v in blame.phi_disc.values()), default=0.0)
        total_scaled = (
            math.fsum(abs(v) / max_abs for v in blame.phi_disc.values())
            if max_abs > 0.0
            else 0.0
        )
        bar_segments: list[str] = []
        for idx, (k, v) in enumerate(blame.phi_disc.items()):
            share = (
                100.0 * ((abs(v) / max_abs) / total_scaled)
                if max_abs > 0.0 and total_scaled > 0.0
                else 0.0
            )
            glyph = ("#", "=", "+", "-", ":", "*")[idx % 6]
            units = max(1, round(share / 5.0)) if share > 0.0 else 0
            if units > 0:
                bar_segments.append(f"{k}:{glyph * units}({share:.0f}%)")
        if bar_segments:
            lines.append(
                f"- **Blame Bar:** {_format_inline_code(' | '.join(bar_segments))}"
            )
        lines.extend(
            [
                f"- **Scope:** `N_disc={blame.n_disc}` / `N_total={blame.n_total}` "
                f"(axes={_format_inline_code(axes_str)}, "
                f"`total_delta_disc={blame.total_delta_disc:+.4f}`, "
                f"`total_delta_suite={blame.total_delta_suite:+.4f}`, "
                f"`efficiency_error={blame.efficiency_error:.2e}`)",
                "",
                "| Factor | Phi_disc | SE_disc | Phi_suite | SE_suite | Share % |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for key, phi_d in blame.phi_disc.items():
            se_d = blame.se_disc.get(key, 0.0)
            phi_s = blame.phi_suite.get(key, 0.0)
            se_s = blame.se_suite.get(key, 0.0)
            share_pct = (
                100.0 * ((abs(phi_d) / max_abs) / total_scaled)
                if max_abs > 0.0 and total_scaled > 0.0
                else 0.0
            )
            lines.append(
                f"| {_format_inline_code(key, in_table=True)} "
                f"| `{phi_d:+.4f}` | `{se_d:.4f}` | `{phi_s:+.4f}` | `{se_s:.4f}` "
                f"| `{share_pct:.1f}%` |"
            )

    return lines


def _render_prune_markdown(prune: PruneReportSummary) -> list[str]:
    """Render sanitized Markdown section for 5-Gate Safe Rule Pruner & Holdout Burn-Down."""
    verdict_badge = "`APPROVED`" if prune.approved else "`REJECTED`"
    gap_badge = "PASS" if prune.gate_4_generalization_gap_passed else "FAIL"
    quarter_label = escape_markdown(prune.quarter_id or "current")
    mb_detail = (
        f"delta={prune.matched_budget_delta:+.4f}"
        if prune.matched_budget_delta is not None
        else "not supplied"
    )
    lines: list[str] = [
        "",
        "### Safe Rule Pruner Summary",
        "",
        f"- **Control ID:** {_format_inline_code(prune.control_id)} | "
        f"**Mode:** {_format_inline_code(prune.mode)} | **Prune Verdict:** {verdict_badge}",
        f"- **3-Bucket Exam:** `50% dev_search ({prune.dev_tasks_count})`, "
        f"`30% val_confirm ({prune.val_tasks_count})`, "
        f"`20% canary_holdout ({prune.canary_tasks_count})`",
        f"- **Savings:** Cost `{prune.cost_save_pct:.1f}%` | Tokens `{prune.token_save_pct:.1f}%`",
        f"- **Generalization Gap:** `{prune.generalization_gap:.4f}` "
        f"(cap `{prune.max_generalization_gap:.4f}`, `delta_dev={prune.delta_dev:+.4f}`, "
        f"`delta_val={prune.delta_val:+.4f}`, `{gap_badge}`)",
        f"- **Holdout Burn-Down ({quarter_label}):** "
        f"`{prune.holdout_uses_quarter} / {prune.holdout_budget_max}`",
        "",
        "| Gate | Result | Detail |",
        "|---|---|---|",
        f"| Gate 1: Non-Inferiority | `{'PASS' if prune.gate_1_ni_passed else 'FAIL'}` "
        f"| `margin=-{prune.ni_margin:.4f}`, `LCB={prune.ni_lcb:+.4f}`, "
        f"`p={prune.ni_p_value:.4f}` |",
        f"| Gate 2a: Cost / Token Savings | "
        f"`{'PASS' if prune.gate_2_efficiency_passed else 'FAIL'}` "
        f"| `cost={prune.cost_save_pct:.1f}%`, `tokens={prune.token_save_pct:.1f}%` |",
        f"| Gate 2b: Matched-Budget Scaling | "
        f"`{'PASS' if prune.gate_2_matched_budget_passed else 'FAIL'}` "
        f"| `{mb_detail}` |",
        f"| Gate 3: Zero HARD_BOUNDARY Decay | "
        f"`{'PASS' if prune.gate_3_zero_hard_boundary_decay_passed else 'FAIL'}` "
        f"| `cand={prune.cand_hard_boundary_violations}`, "
        f"`decay={prune.hard_boundary_decay}` |",
        f"| Gate 4: Generalization Gap | "
        f"`{'PASS' if prune.gate_4_generalization_gap_passed else 'FAIL'}` "
        f"| `|{prune.delta_dev:+.4f} - {prune.delta_val:+.4f}| = "
        f"{prune.generalization_gap:.4f}` |",
        f"| Gate 5: Dual-Anchor Safety | "
        f"`{'PASS' if prune.gate_5_dual_anchor_safety_passed else 'FAIL'}` "
        "| `ONS val_confirm check` |",
    ]
    if prune.canary_evaluated:
        canary_str = "`PASS`" if prune.canary_passed else "`FAIL`"
        lines.append(f"- **Canary Holdout Evaluated:** {canary_str}")
    if prune.failure_reasons:
        lines.append("- **Failure Reasons:**")
        for reason in prune.failure_reasons:
            lines.append(f"  - {escape_markdown(reason)}")
    return lines


def render_pr_comment_card(report: GateReportPayload) -> str:
    """Render a sanitized GitHub-flavored Markdown PR Comment Card from ``report``."""
    # Step 1: Validate all numbers finite before formatting Markdown.
    _validate_finite_tree(report.model_dump(mode="json"), path="$")

    badge_prefix = {
        int(ExitCode.OK): "PASS",
        int(ExitCode.DRIFT_DETECTED): "BLOCKED",
        int(ExitCode.CONTRACT_MISMATCH): "BLOCKED",
        int(ExitCode.INCONCLUSIVE): "INCONCLUSIVE",
        int(ExitCode.INFRA_ERROR): "INFRA_ERROR",
        int(ExitCode.USAGE_CONFIG): "CONFIG_ERROR",
        int(ExitCode.OVERFIT_OR_STALE): "BLOCKED",
    }.get(report.exit_code, "STATUS")

    lines: list[str] = [
        "## KeelCI Gate Report",
        "",
        f"**Verdict:** {_format_inline_code(f'{badge_prefix} — {report.verdict}')} "
        f"(ExitCode `{report.exit_code}`)",
        "",
        f"- **Gate Run ID:** {_format_inline_code(report.gate_run_id)}",
        f"- **Candidate Run:** {_format_inline_code(report.candidate_run_id)}",
        f"- **Baseline Run:** {_format_inline_code(report.baseline_run_id or 'none')}",
    ]
    if report.anchor_run_id:
        lines.append(f"- **Anchor Run:** {_format_inline_code(report.anchor_run_id)}")

    # Step 2: 5-Layer LockDiff badges.
    lines.append("")
    lines.extend(_render_lock_diff_badges(report.lock_diff))

    # Step 3: Dual-Anchor ONS & Rollout Savings summary.
    anchor_label = (
        f"{report.e_comp_anchor:.4f}"
        if report.has_anchor
        else f"{report.e_comp_anchor:.4f} (single-anchor)"
    )
    lines.extend(
        [
            "",
            "### Dual-Anchor ONS & Rollout Compute Savings",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Mode / Threshold | {_format_inline_code(report.dual_anchor_mode, in_table=True)} "
            f"/ `{report.threshold:.2f}` |",
            f"| E_pass (main) | `{report.e_pass_main:.6f}` |",
            f"| E_cost (main) | `{report.e_cost_main:.6f}` |",
            f"| E_crr (main) | `{report.e_crr_main:.6f}` |",
            f"| E_comp (main) | `{report.e_comp_main:.4f}` |",
            f"| E_comp (anchor) | `{anchor_label}` |",
            f"| E_dual (final / max) | `{report.final_e_dual:.4f}` / `{report.max_e_dual:.4f}` |",
            f"| Anytime p-value bound | `{report.p_value_bound:.6f}` |",
            f"| Evaluated / Total Tasks | `{report.evaluated_tasks}` / `{report.total_tasks}` |",
            f"| Cancelled Tasks | `{report.cancelled_tasks}` |",
            f"| Compute Savings | `{report.compute_savings_pct:.1f}%` |",
        ]
    )

    # Step 4: 6-Axis behavioral deltas table.
    lines.extend(
        [
            "",
            "### 6-Axis Behavioral Deltas",
            "",
            "| Axis | Baseline | Candidate | Delta | Status |",
            "|---|---|---|---|---|",
        ]
    )
    if report.axis_deltas:
        for ax in report.axis_deltas:
            lines.append(
                f"| {escape_markdown(ax.axis)} "
                f"| {escape_markdown(ax.baseline_value)} "
                f"| {escape_markdown(ax.candidate_value)} "
                f"| {escape_markdown(ax.delta_summary)} "
                f"| {_format_inline_code(ax.status, in_table=True)} |"
            )
    else:
        lines.append("| (none) | - | - | - | `OK` |")

    # Step 5: ConstraintRot / HARD_BOUNDARY violations summary.
    if report.hard_boundary_triggered or report.violated_rule_ids or report.stop_reason:
        lines.extend(["", "### ConstraintRot & Stop Summary", ""])
        if report.hard_boundary_triggered:
            lines.append(
                f"- **HARD_BOUNDARY Triggered:** `True` "
                f"(violations={report.hard_boundary_violations})"
            )
        if report.violated_rule_ids:
            escaped_rules = ", ".join(
                _format_inline_code(r) for r in report.violated_rule_ids
            )
            lines.append(f"- **Violated Rules:** {escaped_rules}")
        if report.stop_reason:
            lines.append(f"- **Stop Reason:** {escape_markdown(report.stop_reason)}")

    # Step 5b: Optional Sprint 3 Blame & Safe Rule Pruner sections.
    if report.blame is not None:
        lines.extend(_render_blame_markdown(report.blame))
    if report.prune is not None:
        lines.extend(_render_prune_markdown(report.prune))

    # Step 6: 1-line copy-paste repro command with fence longer than any backtick run.
    repro_line = _sanitize_single_line(report.repro_command)
    max_repro_bt = _max_backtick_run(repro_line)
    fence = "`" * (3 if max_repro_bt < 3 else max_repro_bt + 1)
    lines.extend(
        [
            "",
            "### Local Reproduction",
            "",
            f"{fence}bash",
            repro_line,
            fence,
        ]
    )
    return "\n".join(lines) + "\n"


def _compute_partial_fingerprint(finding: GateFinding) -> str:
    raw = f"{finding.rule_id}|{finding.artifact_uri}|{finding.task_id or ''}|{finding.message}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def build_sarif_report(report: GateReportPayload) -> dict[str, Any]:
    """Build an OASIS SARIF 2.1.0 dictionary from ``report``."""
    _validate_finite_tree(report.model_dump(mode="json"), path="$")

    rules: list[dict[str, Any]] = [dict(rule) for rule in _RULE_CATALOG]
    rule_idx_by_id: dict[str, int] = {str(rule["id"]): idx for idx, rule in enumerate(rules)}

    results: list[dict[str, Any]] = []
    for finding in report.findings:
        if finding.rule_id not in rule_idx_by_id:
            rule_idx_by_id[finding.rule_id] = len(rules)
            rules.append(
                {
                    "id": finding.rule_id,
                    "name": finding.rule_id,
                    "shortDescription": {"text": finding.message},
                    "defaultConfiguration": {"level": finding.level},
                }
            )
        rule_index = rule_idx_by_id[finding.rule_id]
        results.append(
            {
                "ruleId": finding.rule_id,
                "ruleIndex": rule_index,
                "level": finding.level,
                "message": {"text": finding.message},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": _posix_artifact_uri(finding.artifact_uri)},
                            "region": {"startLine": max(1, finding.line)},
                        }
                    }
                ],
                "partialFingerprints": {
                    "primaryLocationLineHash": _compute_partial_fingerprint(finding)
                },
                "properties": dict(finding.properties),
            }
        )

    sarif: dict[str, Any] = {
        "$schema": SARIF_SCHEMA_URI,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "KeelCI",
                        "version": __version__,
                        "informationUri": KEELCI_INFO_URI,
                        "rules": rules,
                    }
                },
                "results": results,
                "properties": {
                    "gate_run_id": report.gate_run_id,
                    "exit_code": report.exit_code,
                    "verdict": report.verdict,
                    "e_dual": report.final_e_dual,
                    "threshold": report.threshold,
                    "compute_savings_pct": report.compute_savings_pct,
                },
            }
        ],
    }
    validate_sarif_210(sarif)
    return sarif


def validate_sarif_210(sarif: Mapping[str, Any] | str) -> None:
    """Validate OASIS SARIF 2.1.0 structure and finite JSON numbers using pure stdlib."""
    if isinstance(sarif, str):
        def _reject_const(token: str) -> Any:
            raise ValueError(f"Non-finite JSON constant in SARIF: {token!r}")

        parsed = json.loads(sarif, parse_constant=_reject_const)
        if not isinstance(parsed, Mapping):
            raise ValueError("SARIF JSON root must be an object")
        payload: Mapping[str, Any] = parsed
    elif isinstance(sarif, Mapping):
        payload = sarif
    else:
        raise ValueError(f"SARIF payload must be a Mapping or JSON str, got {type(sarif).__name__}")

    _validate_finite_tree(payload, path="$")

    schema_val = payload.get("$schema")
    if not isinstance(schema_val, str) or not schema_val.strip():
        raise ValueError("SARIF missing non-empty '$schema'")
    if payload.get("version") != "2.1.0":
        raise ValueError(f"SARIF 'version' must be '2.1.0', got {payload.get('version')!r}")

    runs = payload.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("SARIF 'runs' must be a non-empty list")

    for r_idx, run in enumerate(runs):
        if not isinstance(run, Mapping):
            raise ValueError(f"SARIF runs[{r_idx}] must be an object")
        tool = run.get("tool")
        if not isinstance(tool, Mapping):
            raise ValueError(f"SARIF runs[{r_idx}].tool must be an object")
        driver = tool.get("driver")
        if not isinstance(driver, Mapping):
            raise ValueError(f"SARIF runs[{r_idx}].tool.driver must be an object")
        driver_name = driver.get("name")
        if not isinstance(driver_name, str) or not driver_name.strip():
            raise ValueError(f"SARIF runs[{r_idx}].tool.driver.name must be a non-empty string")

        rules = driver.get("rules", [])
        if not isinstance(rules, list):
            raise ValueError(f"SARIF runs[{r_idx}].tool.driver.rules must be a list")
        rule_ids: list[str] = []
        for rule_i, rule in enumerate(rules):
            if not isinstance(rule, Mapping):
                raise ValueError(f"SARIF rule[{rule_i}] must be an object")
            rid = rule.get("id")
            if not isinstance(rid, str) or not rid.strip():
                raise ValueError(f"SARIF rule[{rule_i}].id must be a non-empty string")
            short_desc = rule.get("shortDescription")
            if not isinstance(short_desc, Mapping) or not isinstance(
                short_desc.get("text"), str
            ):
                raise ValueError(
                    f"SARIF rule[{rule_i}].shortDescription.text must be a string"
                )
            rule_ids.append(rid)

        results = run.get("results")
        if not isinstance(results, list):
            raise ValueError(f"SARIF runs[{r_idx}].results must be a list")
        for res_i, result in enumerate(results):
            if not isinstance(result, Mapping):
                raise ValueError(f"SARIF results[{res_i}] must be an object")
            res_rule_id = result.get("ruleId")
            if not isinstance(res_rule_id, str) or not res_rule_id.strip():
                raise ValueError(f"SARIF results[{res_i}].ruleId must be a non-empty string")
            if "ruleIndex" in result:
                r_index = result["ruleIndex"]
                if isinstance(r_index, bool) or not isinstance(r_index, int):
                    raise ValueError(f"SARIF results[{res_i}].ruleIndex must be an integer")
                if r_index < 0 or r_index >= len(rule_ids):
                    raise ValueError(
                        f"SARIF results[{res_i}].ruleIndex={r_index} out of bounds"
                    )
                if rule_ids[r_index] != res_rule_id:
                    raise ValueError(
                        f"SARIF results[{res_i}].ruleIndex mismatch: "
                        f"{rule_ids[r_index]!r} != {res_rule_id!r}"
                    )
            level = result.get("level")
            if level not in _VALID_SARIF_LEVELS:
                raise ValueError(f"SARIF results[{res_i}].level invalid: {level!r}")
            msg = result.get("message")
            if (
                not isinstance(msg, Mapping)
                or not isinstance(msg.get("text"), str)
                or not msg["text"].strip()
            ):
                raise ValueError(f"SARIF results[{res_i}].message.text must be non-empty")

            locations = result.get("locations")
            if locations is not None:
                if not isinstance(locations, list) or not locations:
                    raise ValueError(
                        f"SARIF results[{res_i}].locations must be a non-empty list"
                    )
                for loc_i, loc in enumerate(locations):
                    if not isinstance(loc, Mapping):
                        raise ValueError(
                            f"SARIF results[{res_i}].locations[{loc_i}] must be an object"
                        )
                    phys = loc.get("physicalLocation")
                    if not isinstance(phys, Mapping):
                        raise ValueError("SARIF location missing physicalLocation")
                    art = phys.get("artifactLocation")
                    if not isinstance(art, Mapping):
                        raise ValueError("SARIF location missing artifactLocation")
                    uri = art.get("uri")
                    if not isinstance(uri, str) or not uri.strip() or "\\" in uri:
                        raise ValueError(
                            f"SARIF artifactLocation.uri must be a non-empty POSIX URI, got {uri!r}"
                        )
                    region = phys.get("region")
                    if region is not None:
                        if not isinstance(region, Mapping):
                            raise ValueError("SARIF region must be an object")
                        start_line = region.get("startLine")
                        if (
                            isinstance(start_line, bool)
                            or not isinstance(start_line, int)
                            or start_line < 1
                        ):
                            raise ValueError(
                                f"SARIF region.startLine must be integer >= 1, got {start_line!r}"
                            )

    json.dumps(payload, allow_nan=False)


validate_sarif_2_1_0 = validate_sarif_210


def render_sarif_json(report: GateReportPayload) -> str:
    """Serialize a validated OASIS SARIF 2.1.0 JSON document rejecting NaN/Inf."""
    sarif = build_sarif_report(report)
    return json.dumps(sarif, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def build_harbor_metric_payload(report: GateReportPayload) -> dict[str, Any]:
    """Build a finite-number-validated Harbor custom metric payload dictionary."""
    _validate_finite_tree(report.model_dump(mode="json"), path="$")
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "tool": "keelci",
        "gate_run_id": report.gate_run_id,
        "candidate_run_id": report.candidate_run_id,
        "baseline_run_id": report.baseline_run_id,
        "anchor_run_id": report.anchor_run_id,
        "exit_code": int(report.exit_code),
        "verdict": report.verdict,
        "dual_anchor_mode": report.dual_anchor_mode,
        "has_anchor": bool(report.has_anchor),
        "threshold": float(report.threshold),
        "stopped_early": bool(report.stopped_early),
        "stop_reason": report.stop_reason,
        "hard_boundary_triggered": bool(report.hard_boundary_triggered),
        "hard_boundary_violations": int(report.hard_boundary_violations),
        "violated_rule_ids": list(report.violated_rule_ids),
        "infra_error": bool(report.infra_error),
        "evaluated_tasks": int(report.evaluated_tasks),
        "total_tasks": int(report.total_tasks),
        "cancelled_tasks": int(report.cancelled_tasks),
        "compute_savings_pct": float(report.compute_savings_pct),
        "e_pass": float(report.e_pass_main),
        "e_cost": float(report.e_cost_main),
        "e_crr": float(report.e_crr_main),
        "e_comp_main": float(report.e_comp_main),
        "e_comp_anchor": float(report.e_comp_anchor),
        "e_dual": float(report.final_e_dual),
        "max_e_dual": float(report.max_e_dual),
        "p_value_bound": float(report.p_value_bound),
        "metrics": {
            "exit_code": int(report.exit_code),
            "e_dual": float(report.final_e_dual),
            "max_e_dual": float(report.max_e_dual),
            "e_comp_main": float(report.e_comp_main),
            "e_comp_anchor": float(report.e_comp_anchor),
            "e_pass": float(report.e_pass_main),
            "e_cost": float(report.e_cost_main),
            "e_crr": float(report.e_crr_main),
            "p_value_bound": float(report.p_value_bound),
            "evaluated_tasks": int(report.evaluated_tasks),
            "total_tasks": int(report.total_tasks),
            "cancelled_tasks": int(report.cancelled_tasks),
            "compute_savings_pct": float(report.compute_savings_pct),
            "hard_boundary_triggered": 1 if report.hard_boundary_triggered else 0,
            "stopped_early": 1 if report.stopped_early else 0,
        },
    }
    _validate_finite_tree(payload, path="$")
    return payload


def render_harbor_metric_py(report: GateReportPayload) -> str:
    """Render a standalone PEP-723 Harbor custom ``metric.py`` Python script."""
    payload = build_harbor_metric_payload(report)
    payload_json = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)

    return (
        "# /// script\n"
        "# requires-python = \">=3.12\"\n"
        "# dependencies = []\n"
        "# ///\n"
        '"""Harbor custom metric script generated by KeelCI."""\n\n'
        "from __future__ import annotations\n\n"
        "import argparse\n"
        "import json\n"
        "import math\n"
        "import sys\n"
        "from collections.abc import Mapping, Sequence\n"
        "from pathlib import Path\n"
        "from typing import Any\n\n"
        f"_KEELCI_PAYLOAD_JSON = {payload_json!r}\n"
        "KEELCI_PAYLOAD: dict[str, Any] = json.loads(_KEELCI_PAYLOAD_JSON)\n"
        "KEELCI_METRICS: dict[str, Any] = dict(KEELCI_PAYLOAD)\n\n\n"
        "def _reject_non_finite_constant(token: str) -> Any:\n"
        '    raise ValueError(f"Non-finite JSON constant in rewards JSONL: {token!r}")\n\n\n'
        "def compute_metric(\n"
        "    rewards: Sequence[Mapping[str, Any]] | None = None,\n"
        ") -> dict[str, Any]:\n"
        '    """Compute combined Harbor reward + KeelCI statistical gate metrics."""\n'
        "    out = dict(KEELCI_PAYLOAD)\n"
        "    if rewards is not None:\n"
        "        numeric_rewards: list[float] = []\n"
        "        for row in rewards:\n"
        '            val = row.get("reward")\n'
        "            if isinstance(val, (int, float)) and not isinstance(val, bool):\n"
        "                fval = float(val)\n"
        "                if not math.isfinite(fval):\n"
        '                    raise ValueError(f"Non-finite reward value: {val!r}")\n'
        "                numeric_rewards.append(fval)\n"
        "        mean_reward = (\n"
        "            sum(numeric_rewards) / float(len(numeric_rewards))\n"
        "            if numeric_rewards\n"
        "            else 0.0\n"
        "        )\n"
        '        out["harbor_trial_count"] = len(rewards)\n'
        '        out["harbor_mean_reward"] = mean_reward\n'
        "    return out\n\n\n"
        "compute_metrics = compute_metric\n\n\n"
        "def _load_rewards_jsonl(input_path: Path) -> list[dict[str, Any]]:\n"
        "    rows: list[dict[str, Any]] = []\n"
        '    for raw_line in input_path.read_text(encoding="utf-8").splitlines():\n'
        "        line = raw_line.strip()\n"
        "        if not line:\n"
        "            continue\n"
        "        parsed = json.loads(line, parse_constant=_reject_non_finite_constant)\n"
        "        if isinstance(parsed, dict):\n"
        "            rows.append(parsed)\n"
        "    return rows\n\n\n"
        "def main(argv: Sequence[str] | None = None) -> int:\n"
        '    """Execute Harbor metric CLI (-i/--input-path, -o/--output-path)."""\n'
        "    parser = argparse.ArgumentParser(\n"
        '        description="KeelCI Harbor custom metric exporter."\n'
        "    )\n"
        '    parser.add_argument("-i", "--input-path", type=Path, default=None)\n'
        '    parser.add_argument("-o", "--output-path", type=Path, default=None)\n'
        "    args = parser.parse_args(list(argv) if argv is not None else None)\n"
        "    try:\n"
        "        rewards = (\n"
        "            _load_rewards_jsonl(args.input_path)\n"
        "            if args.input_path is not None\n"
        "            else None\n"
        "        )\n"
        "        result = compute_metric(rewards)\n"
        "        rendered = (\n"
        "            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + \"\\n\"\n"
        "        )\n"
        "        if args.output_path is not None:\n"
        "            args.output_path.parent.mkdir(parents=True, exist_ok=True)\n"
        '            args.output_path.write_text(rendered, encoding="utf-8")\n'
        "        else:\n"
        '            print(rendered, end="")\n'
        "    except (OSError, ValueError) as exc:\n"
        '        print(f"Error: {exc}", file=sys.stderr)\n'
        "        return 2\n"
        "    return 0\n\n\n"
        'if __name__ == "__main__":\n'
        "    raise SystemExit(main())\n"
    )
