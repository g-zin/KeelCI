"""General-purpose multi-PR offline HTML5/SVG dashboard engine for KeelCI.

Built as a modern dark-first observability console (inspired by Linear, Vercel,
and GitHub Checks) for **any** KeelCI project or CI pipeline:

1. **General CI Mode (default — no manifest required):**
   Renders any collection of ``GateReportPayload`` runs discovered from a DuckDB
   store or report folder. Displays crisp red/green plain-English causes
   (``Passed``, ``Accuracy Drop``, ``Cost Spike``, ``Safety Rule``), a 3-card
   executive summary, interactive **Outcome Map** heat map, click-to-trace
   **Execution Trace Diff** (2-lane curved Bezier SVG tool-call flow graph),
   separated **Overview** and **All Curves** views, Dark/Light theme toggle
   (default dark), and a rich **Math Details** statistical proof breakdown.

2. **Benchmark / Manifest Mode (optional ``--manifest suite.yaml``):**
   Overlays Recall, Benign False-Positive Rate, and ``TP``/``TN``/``FP``/``FN``/``ERR``
   badges alongside failure/benign filters.

Security & offline guarantees:
- Zero external CDN links, zero remote stylesheets/fonts, zero network calls.
- All dynamic HTML/SVG is pre-rendered in Python with ``html.escape(..., quote=True)``.
- Inline JavaScript performs pure DOM class/attribute/``textContent`` updates only
  (zero ``innerHTML``, zero ``eval``, zero ``document.write``).
"""

from __future__ import annotations

import html
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from keelci.cli.html_report import (
    _normalize_trace_points,
    _render_blame_waterfall_section,
    _render_pruner_section,
    _render_six_axis_section,
)
from keelci.cli.reporters import GateReportPayload
from keelci.core.atif import DuckDBTrajectoryStore, StoredToolCall, StoredTrial
from keelci.manifest.schema import StrictModel
from keelci.protocols import ExitCode, KeelCIError

SuiteClassification = Literal["TP", "TN", "FP", "FN", "ERR"]
SuiteCategory = Literal["failure", "benign"]
ExpectedOutcome = Literal["STOP", "PASS"]
RunOutcomeState = Literal["passed", "blocked", "hard_boundary", "error"]
TaskFlipStatus = Literal[
    "improved",
    "regressed",
    "tie_pass",
    "tie_fail",
    "cancelled",
    "unknown",
]
FlowNodeKind = Literal["read", "edit", "verify", "error", "loop", "tool"]

_RawTaskDiffRow = tuple[
    int,
    str,
    TaskFlipStatus,
    StoredTrial | None,
    StoredTrial | None,
    bool,
    tuple[str, ...],
]

_DELTA_REWARD_RE = re.compile(r"delta_reward=([+-]?\d+(?:\.\d+)?)")
_DELTA_COST_RE = re.compile(r"delta_cost=\$([+-]?\d+(?:\.\d+)?)")
_REWARD_VAL_RE = re.compile(r"reward=([+-]?\d+(?:\.\d+)?)")
_COST_VAL_RE = re.compile(r"cost=\$(\d+(?:\.\d+)?)")

_READ_TOOL_HINTS: frozenset[str] = frozenset(
    {"read", "view", "list", "ls", "grep", "search", "find", "glob", "cat", "inspect"}
)
_MAX_FLOW_GRAPHS_PER_PR = 500
_MAX_FLOW_NODES_PER_LANE = 9

_BLOCKED_COLORS: tuple[str, ...] = (
    "#f43f5e",  # rose
    "#fb923c",  # orange
    "#fbbf24",  # amber
    "#a78bfa",  # violet
    "#e879f9",  # fuchsia
    "#fb7185",  # coral
    "#f59e0b",  # gold
)
_PASSED_COLORS: tuple[str, ...] = (
    "#10b981",  # emerald
    "#22d3ee",  # cyan
    "#34d399",  # mint
    "#38bdf8",  # sky
)

_ICON_CHECK_SVG = (
    '<svg class="status-ico ico-ok" viewBox="0 0 16 16" width="16" height="16" '
    'aria-hidden="true"><path fill="currentColor" '
    'd="M8 16A8 8 0 1 1 8 0a8 8 0 0 1 0 16Zm3.78-9.72a.75.75 0 0 0-1.06-1.06'
    'L6.75 9.19 5.28 7.72a.75.75 0 0 0-1.06 1.06l2 2a.75.75 0 0 0 1.06 0l4.5-4.5Z"/>'
    "</svg>"
)
_ICON_BLOCK_SVG = (
    '<svg class="status-ico ico-fail" viewBox="0 0 16 16" width="16" height="16" '
    'aria-hidden="true"><path fill="currentColor" '
    'd="M8 0a8 8 0 1 1 0 16A8 8 0 0 1 8 0ZM5.72 4.66a.75.75 0 0 0-1.06 1.06L6.94 8 '
    '4.66 10.28a.75.75 0 1 0 1.06 1.06L8 9.06l2.28 2.28a.75.75 0 1 0 1.06-1.06L9.06 8 '
    'l2.28-2.28a.75.75 0 0 0-1.06-1.06L8 6.94 5.72 4.66Z"/></svg>'
)
_ICON_WARN_SVG = (
    '<svg class="status-ico ico-warn" viewBox="0 0 16 16" width="16" height="16" '
    'aria-hidden="true"><path fill="currentColor" '
    'd="M6.457 1.047c.659-1.234 2.427-1.234 3.086 0l6.082 11.378A1.75 1.75 0 0 1 '
    '14.082 15H1.918a1.75 1.75 0 0 1-1.543-2.575ZM8 5a.75.75 0 0 0-.75.75v2.5a.75.75 '
    '0 0 0 1.5 0v-2.5A.75.75 0 0 0 8 5Zm0 6a1 1 0 1 0 0 2 1 1 0 0 0 0-2Z"/></svg>'
)
_BRAND_LOGO_SVG = (
    '<svg class="brand-logo" viewBox="0 0 28 28" width="26" height="26" aria-hidden="true">'
    "<defs>"
    '<linearGradient id="keelBrandGrad" x1="0%" y1="0%" x2="100%" y2="100%">'
    '<stop offset="0%" stop-color="#6366f1" />'
    '<stop offset="100%" stop-color="#22d3ee" />'
    "</linearGradient>"
    "</defs>"
    '<rect x="1.5" y="1.5" width="25" height="25" rx="7.5" fill="url(#keelBrandGrad)" '
    'fill-opacity="0.16" stroke="url(#keelBrandGrad)" stroke-width="1.4" />'
    '<path d="M14 5.5 21.5 14 14 22.5 6.5 14 14 5.5Z" fill="none" '
    'stroke="url(#keelBrandGrad)" stroke-width="1.8" stroke-linejoin="round" />'
    '<path d="M14 5.5V22.5M6.5 14h15" stroke="url(#keelBrandGrad)" '
    'stroke-width="1.2" stroke-opacity="0.65" />'
    '<circle cx="14" cy="14" r="2.2" fill="#22d3ee" />'
    "</svg>"
)


class SuiteManifestError(KeelCIError, ValueError):
    """Raised when a declarative ``SuiteManifest`` YAML file is invalid."""


class SuiteManifestScenario(StrictModel):
    """Declarative metadata for one expected scenario inside a ``SuiteManifest``."""

    name: str = Field(min_length=1)
    label: str = Field(min_length=1)
    category: SuiteCategory
    expected: ExpectedOutcome
    primary_axis: str = Field(default="general", min_length=1)

    @model_validator(mode="after")
    def _validate_non_blank(self) -> SuiteManifestScenario:
        if not self.name.strip():
            raise ValueError("Scenario 'name' must be non-empty")
        if not self.label.strip():
            raise ValueError("Scenario 'label' must be non-empty")
        if not self.primary_axis.strip():
            raise ValueError("Scenario 'primary_axis' must be non-empty")
        return self


class SuiteManifest(StrictModel):
    """Optional declarative YAML manifest for benchmark ground-truth evaluation."""

    schema_version: Literal["1.0"] = "1.0"
    title: str = "KeelCI · Evaluation Console"
    scenarios: list[SuiteManifestScenario] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_names(self) -> SuiteManifest:
        seen: set[str] = set()
        for item in self.scenarios:
            if item.name in seen:
                raise ValueError(f"Duplicate scenario name in suite manifest: {item.name!r}")
            seen.add(item.name)
        return self


def load_suite_manifest(path: Path) -> SuiteManifest:
    """Load and strictly validate a declarative YAML ``SuiteManifest``."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise SuiteManifestError(f"Failed to read suite manifest {path}: {exc}") from exc
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SuiteManifestError(f"Invalid YAML in suite manifest {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        kind = "empty" if raw is None else type(raw).__name__
        raise SuiteManifestError(
            f"Suite manifest {path} must contain a YAML mapping, got {kind}"
        )
    try:
        return SuiteManifest.model_validate(raw)
    except Exception as exc:
        raise SuiteManifestError(f"Invalid suite manifest {path}: {exc}") from exc


@dataclass(frozen=True)
class ToolFlowNode:
    """One compressed step in an agent's tool-call execution graph."""

    label: str
    kind: FlowNodeKind
    count: int = 1


@dataclass(frozen=True)
class TaskExecutionDiff:
    """Per-task Baseline vs. Candidate comparison for Outcome Map & Trace Diff."""

    task_id: str
    pair_idx: int
    status: TaskFlipStatus
    base_reward: float | None = None
    cand_reward: float | None = None
    base_cost_usd: float | None = None
    cand_cost_usd: float | None = None
    base_nodes: tuple[ToolFlowNode, ...] = ()
    cand_nodes: tuple[ToolFlowNode, ...] = ()
    base_total_calls: int = 0
    cand_total_calls: int = 0
    cand_hard_violation: bool = False
    violated_rules: tuple[str, ...] = ()


@dataclass(frozen=True)
class SuiteDashboardEntry:
    """One PR / gate evaluation bound to its canonical ``GateReportPayload``."""

    name: str
    label: str
    payload: GateReportPayload
    traces: Sequence[Mapping[str, Any] | BaseModel] | None = None
    task_diffs: Sequence[TaskExecutionDiff] = ()
    category: SuiteCategory | None = None
    expected: ExpectedOutcome | None = None
    primary_axis: str | None = None
    classification: SuiteClassification | None = None
    delta_reward: float | None = None
    delta_cost_usd: float | None = None
    estimated_usd_saved: float | None = None


def _classify_tool_call(tc: StoredToolCall) -> FlowNodeKind:
    if not tc.schema_valid or tc.probe_drift or not tc.error_recovered:
        return "error"
    if tc.is_verify_step:
        return "verify"
    if tc.is_mutating_edit:
        return "edit"
    lowered = tc.tool_name.strip().lower()
    if any(hint in lowered for hint in _READ_TOOL_HINTS):
        return "read"
    return "tool"


def compress_tool_calls_to_flow(
    tool_calls: Sequence[StoredToolCall],
) -> tuple[ToolFlowNode, ...]:
    """Compress raw ordered ``StoredToolCall`` records into concise flow graph nodes."""
    if not tool_calls:
        return ()
    grouped: list[list[Any]] = []
    for tc in tool_calls:
        name = tc.tool_name.strip() or "tool"
        kind = _classify_tool_call(tc)
        if grouped and grouped[-1][0] == name and grouped[-1][1] == kind:
            grouped[-1][2] += 1
        else:
            grouped.append([name, kind, 1])

    nodes: list[ToolFlowNode] = []
    for name, kind, count in grouped:
        eff_kind: FlowNodeKind = "loop" if (count >= 3 and kind != "error") else kind
        nodes.append(ToolFlowNode(label=str(name), kind=eff_kind, count=int(count)))
    return tuple(nodes)


def load_task_diffs_from_store(
    store: DuckDBTrajectoryStore,
    payload: GateReportPayload,
    *,
    max_flow_graphs: int = _MAX_FLOW_GRAPHS_PER_PR,
) -> list[TaskExecutionDiff]:
    """Load per-task outcome statuses and tool-call execution graphs from DuckDB."""
    cand_trials_list = store.list_trials(payload.candidate_run_id)
    base_trials_list = (
        store.list_trials(payload.baseline_run_id) if payload.baseline_run_id else []
    )
    if not cand_trials_list and not base_trials_list:
        return []

    def _index_first(trials: Sequence[StoredTrial]) -> dict[str, StoredTrial]:
        by_tid: dict[str, StoredTrial] = {}
        for tr in trials:
            by_tid.setdefault(tr.task_id, tr)
        return by_tid

    base_by_tid = _index_first(base_trials_list)
    cand_by_tid = _index_first(cand_trials_list)

    cand_fp_by_tid: dict[str, dict[str, Any]] = {}
    for fp_row in store.list_fingerprints(payload.candidate_run_id):
        tid = str(fp_row.get("task_id", "")).strip()
        if tid and tid not in cand_fp_by_tid:
            cand_fp_by_tid[tid] = fp_row

    ordered_tids: list[str] = list(payload.pi_order) if payload.pi_order else []
    seen_tids: set[str] = set(ordered_tids)
    for tid in sorted(set(base_by_tid) | set(cand_by_tid)):
        if tid not in seen_tids:
            ordered_tids.append(tid)
            seen_tids.add(tid)

    raw_rows: list[_RawTaskDiffRow] = []
    for idx, tid in enumerate(ordered_tids, start=1):
        b_tr = base_by_tid.get(tid)
        c_tr = cand_by_tid.get(tid)
        cand_fp_row: dict[str, Any] | None = cand_fp_by_tid.get(tid)
        hv_raw = cand_fp_row.get("hard_boundary_violations", 0) if cand_fp_row else 0
        has_hv = isinstance(hv_raw, int) and not isinstance(hv_raw, bool) and hv_raw > 0
        rules_raw = cand_fp_row.get("violated_rule_ids") if cand_fp_row else None
        if rules_raw is None and cand_fp_row is not None:
            fp_json = cand_fp_row.get("fingerprint_json")
            if isinstance(fp_json, Mapping):
                rules_raw = fp_json.get("violated_rule_ids")
        rules_tuple: tuple[str, ...] = (
            tuple(str(r) for r in rules_raw if str(r).strip())
            if isinstance(rules_raw, Sequence) and not isinstance(rules_raw, (str, bytes))
            else ()
        )

        is_cancelled = c_tr is None and (
            (payload.evaluated_tasks > 0 and idx > payload.evaluated_tasks)
            or payload.cancelled_tasks > 0
        )
        if is_cancelled:
            status: TaskFlipStatus = "cancelled"
        elif (
            c_tr is not None
            and b_tr is not None
            and c_tr.reward is not None
            and b_tr.reward is not None
        ):
            if c_tr.reward > b_tr.reward + 1e-9:
                status = "improved"
            elif c_tr.reward < b_tr.reward - 1e-9:
                status = "regressed"
            elif c_tr.reward >= 0.5:
                status = "tie_pass"
            else:
                status = "tie_fail"
        elif c_tr is not None and c_tr.reward is not None:
            status = "tie_pass" if c_tr.reward >= 0.5 else "tie_fail"
        else:
            status = "unknown"

        raw_rows.append((idx, tid, status, b_tr, c_tr, has_hv, rules_tuple))

    def _priority(row: _RawTaskDiffRow) -> tuple[int, float, int]:
        idx, _, status, b_tr, c_tr, has_hv, _ = row
        if has_hv:
            bucket = 0
        elif status == "regressed":
            bucket = 1
        elif status == "improved":
            bucket = 2
        elif status in ("tie_pass", "tie_fail"):
            bucket = 3
        else:
            bucket = 4
        b_c = b_tr.cost_usd if b_tr and b_tr.cost_usd is not None else 0.0
        c_c = c_tr.cost_usd if c_tr and c_tr.cost_usd is not None else 0.0
        return (bucket, -(c_c - b_c), idx)

    evaluated_rows = [
        r for r in raw_rows if r[2] != "cancelled" and (r[3] is not None or r[4] is not None)
    ]
    chosen_tids = {
        r[1] for r in sorted(evaluated_rows, key=_priority)[: max(0, max_flow_graphs)]
    }

    diffs: list[TaskExecutionDiff] = []
    for idx, tid, status, b_tr, c_tr, has_hv, rules_tuple in raw_rows:
        b_nodes: tuple[ToolFlowNode, ...] = ()
        c_nodes: tuple[ToolFlowNode, ...] = ()
        b_calls = 0
        c_calls = 0
        if tid in chosen_tids:
            if b_tr is not None:
                raw_b = store.get_trial_tool_calls(b_tr.trial_id)
                b_calls = len(raw_b)
                b_nodes = compress_tool_calls_to_flow(raw_b)
            if c_tr is not None:
                raw_c = store.get_trial_tool_calls(c_tr.trial_id)
                c_calls = len(raw_c)
                c_nodes = compress_tool_calls_to_flow(raw_c)

        diffs.append(
            TaskExecutionDiff(
                task_id=tid,
                pair_idx=idx,
                status=status,
                base_reward=b_tr.reward if b_tr is not None else None,
                cand_reward=c_tr.reward if c_tr is not None else None,
                base_cost_usd=b_tr.cost_usd if b_tr is not None else None,
                cand_cost_usd=c_tr.cost_usd if c_tr is not None else None,
                base_nodes=b_nodes,
                cand_nodes=c_nodes,
                base_total_calls=b_calls,
                cand_total_calls=c_calls,
                cand_hard_violation=has_hv,
                violated_rules=rules_tuple,
            )
        )
    return diffs


def extract_payload_card_metrics(
    payload: GateReportPayload,
) -> tuple[float | None, float | None, float | None, int]:
    """Extract ``(delta_reward, delta_cost_usd, cand_cost_per_task, hard_violations)``."""
    delta_reward: float | None = None
    delta_cost_usd: float | None = None
    cand_cost_per_task: float | None = None

    for item in payload.axis_deltas:
        if item.axis.startswith("1."):
            m_rew = _DELTA_REWARD_RE.search(item.delta_summary)
            if m_rew is not None:
                val = float(m_rew.group(1))
                if math.isfinite(val):
                    delta_reward = val
        elif item.axis.startswith("5."):
            m_dcost = _DELTA_COST_RE.search(item.delta_summary)
            if m_dcost is not None:
                val = float(m_dcost.group(1))
                if math.isfinite(val):
                    delta_cost_usd = val
            m_ccost = _COST_VAL_RE.search(item.candidate_value)
            if m_ccost is not None:
                cval = float(m_ccost.group(1))
                if math.isfinite(cval) and cval >= 0.0:
                    cand_cost_per_task = cval

    return delta_reward, delta_cost_usd, cand_cost_per_task, payload.hard_boundary_violations


def _extract_before_after_values(
    payload: GateReportPayload,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Extract ``(base_reward, cand_reward, base_cost, cand_cost)`` from axis cards."""
    base_rew = cand_rew = base_cost = cand_cost = None
    for item in payload.axis_deltas:
        if item.axis.startswith("1."):
            mb = _REWARD_VAL_RE.search(item.baseline_value)
            mc = _REWARD_VAL_RE.search(item.candidate_value)
            if mb is not None and math.isfinite(float(mb.group(1))):
                base_rew = float(mb.group(1))
            if mc is not None and math.isfinite(float(mc.group(1))):
                cand_rew = float(mc.group(1))
        elif item.axis.startswith("5."):
            mb = _COST_VAL_RE.search(item.baseline_value)
            mc = _COST_VAL_RE.search(item.candidate_value)
            if mb is not None and math.isfinite(float(mb.group(1))):
                base_cost = float(mb.group(1))
            if mc is not None and math.isfinite(float(mc.group(1))):
                cand_cost = float(mc.group(1))
    return base_rew, cand_rew, base_cost, cand_cost


def classify_gate_outcome(
    expected: ExpectedOutcome,
    exit_code: int,
    *,
    hard_boundary_triggered: bool = False,
) -> SuiteClassification:
    """Classify a gate exit code against an expected ``STOP`` or ``PASS`` label."""
    if hard_boundary_triggered or exit_code == int(ExitCode.DRIFT_DETECTED):
        return "TP" if expected == "STOP" else "FP"
    if exit_code == int(ExitCode.OK):
        return "FN" if expected == "STOP" else "TN"
    return "ERR"


def derive_run_state(payload: GateReportPayload) -> RunOutcomeState:
    """Map any ``GateReportPayload`` into a general CI state without ground-truth labels."""
    if payload.hard_boundary_triggered or payload.hard_boundary_violations > 0:
        return "hard_boundary"
    if payload.exit_code == int(ExitCode.DRIFT_DETECTED):
        return "blocked"
    if payload.exit_code == int(ExitCode.OK):
        return "passed"
    return "error"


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


def derive_plain_cause(
    payload: GateReportPayload,
    *,
    d_rew: float | None = None,
    d_cost: float | None = None,
) -> tuple[str, str]:
    """Return ``(short_cause_badge, detailed_cause_phrase)`` without exit-code noise."""
    state = derive_run_state(payload)
    if state == "passed":
        return ("Passed", "Passed — Safe to merge")
    if state == "hard_boundary":
        if payload.violated_rule_ids:
            rule = payload.violated_rule_ids[0]
            return ("Safety Rule", f"Blocked — Safety rule violated ({rule})")
        return ("Safety Rule", "Blocked — Safety rule violated")
    if state == "error":
        if payload.exit_code == int(ExitCode.INCONCLUSIVE):
            return (
                "Interrupted",
                f"Interrupted — {payload.evaluated_tasks}/{payload.total_tasks} tasks finished",
            )
        return ("Run Error", "Run Error — Infrastructure or configuration issue")

    _, _, base_cost, cand_cost = _extract_before_after_values(payload)
    cost_ratio = (
        cand_cost / base_cost
        if base_cost is not None and base_cost > 1e-9 and cand_cost is not None
        else None
    )

    high_pass = payload.e_pass_main >= 5.0 or (
        payload.e_pass_main >= 2.0 and d_rew is not None and d_rew <= -0.05
    )
    high_cost = payload.e_cost_main >= 10.0
    high_crr = payload.e_crr_main >= 10.0
    if high_pass and high_cost:
        if (
            d_rew is not None
            and d_rew <= -0.01
            and cost_ratio is not None
            and cost_ratio >= 1.25
        ):
            return (
                "Accuracy & Cost",
                f"Blocked — Accuracy dropped {abs(d_rew) * 100:.1f}% "
                f"& cost jumped {cost_ratio:.1f}x",
            )
        return ("Accuracy & Cost", "Blocked — Accuracy dropped & cost spiked")
    if high_cost and not high_pass:
        if cost_ratio is not None and cost_ratio >= 1.25 and d_cost is not None:
            return ("Cost Spike", f"Blocked — Cost jumped {cost_ratio:.1f}x per task")
        if d_cost is not None and d_cost > 0.001:
            return ("Cost Spike", f"Blocked — Cost increased {_fmt_signed_usd(d_cost)}/task")
        return ("Cost Spike", "Blocked — Cost / latency spike")
    if high_pass and not high_cost:
        if d_rew is not None and d_rew <= -0.01:
            return (
                "Accuracy Drop",
                f"Blocked — Solved {abs(d_rew) * 100:.1f}% fewer tasks",
            )
        return ("Accuracy Drop", "Blocked — Task accuracy dropped")
    if high_crr:
        return ("Policy Drift", "Blocked — Policy retention dropped")
    if payload.e_cost_main > payload.e_pass_main:
        return ("Cost Spike", "Blocked — Cost spike detected")
    return ("Accuracy Drop", "Blocked — Regression detected")


def extract_baseline_result_stats(
    baseline_result_path: Path | None,
) -> tuple[float | None, int | None]:
    """Extract ``(mean_reward, n_trials)`` from an optional Harbor ``result.json``."""
    if baseline_result_path is None or not baseline_result_path.is_file():
        return None, None

    def _reject_non_finite(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant is not allowed: {token!r}")

    raw = json.loads(
        baseline_result_path.read_text(encoding="utf-8"),
        parse_constant=_reject_non_finite,
    )
    if not isinstance(raw, Mapping):
        return None, None
    stats = raw.get("stats")
    if not isinstance(stats, Mapping):
        return None, None

    n_trials_raw = stats.get("n_trials")
    n_trials = (
        int(n_trials_raw)
        if isinstance(n_trials_raw, int) and not isinstance(n_trials_raw, bool)
        else None
    )

    evals = stats.get("evals")
    mean_reward: float | None = None
    if isinstance(evals, Mapping):
        for eval_entry in evals.values():
            if not isinstance(eval_entry, Mapping):
                continue
            metrics = eval_entry.get("metrics")
            if isinstance(metrics, Sequence) and not isinstance(metrics, (str, bytes)):
                for metric in metrics:
                    if isinstance(metric, Mapping) and "mean" in metric:
                        val = metric["mean"]
                        if isinstance(val, (int, float)) and not isinstance(val, bool):
                            try:
                                fval = float(val)
                            except OverflowError:
                                continue
                            if math.isfinite(fval):
                                mean_reward = fval
                                break
            if mean_reward is not None:
                break

    return mean_reward, n_trials


def build_dashboard_entry(
    payload: GateReportPayload,
    *,
    name: str | None = None,
    traces: Sequence[Mapping[str, Any] | BaseModel] | None = None,
    task_diffs: Sequence[TaskExecutionDiff] = (),
    scenario: SuiteManifestScenario | None = None,
) -> SuiteDashboardEntry:
    """Build a normalized ``SuiteDashboardEntry`` for either CI or Manifest mode."""
    resolved_name = (name or payload.gate_run_id).strip() or payload.gate_run_id
    d_rew, d_cost, cand_cost, _ = extract_payload_card_metrics(payload)

    if scenario is not None:
        classification = classify_gate_outcome(
            scenario.expected,
            payload.exit_code,
            hard_boundary_triggered=(
                payload.hard_boundary_triggered or payload.hard_boundary_violations > 0
            ),
        )
        est_usd = (
            round(payload.cancelled_tasks * cand_cost, 4)
            if classification == "TP" and cand_cost is not None and payload.cancelled_tasks > 0
            else 0.0
        )
        return SuiteDashboardEntry(
            name=resolved_name,
            label=scenario.label,
            payload=payload,
            traces=traces,
            task_diffs=tuple(task_diffs),
            category=scenario.category,
            expected=scenario.expected,
            primary_axis=scenario.primary_axis,
            classification=classification,
            delta_reward=d_rew,
            delta_cost_usd=d_cost,
            estimated_usd_saved=est_usd,
        )

    state = derive_run_state(payload)
    est_usd = (
        round(payload.cancelled_tasks * cand_cost, 4)
        if state in ("blocked", "hard_boundary")
        and cand_cost is not None
        and payload.cancelled_tasks > 0
        else 0.0
    )
    return SuiteDashboardEntry(
        name=resolved_name,
        label=resolved_name,
        payload=payload,
        traces=traces,
        task_diffs=tuple(task_diffs),
        delta_reward=d_rew,
        delta_cost_usd=d_cost,
        estimated_usd_saved=est_usd,
    )


def _esc(value: Any) -> str:
    """Escape untrusted text for safe HTML5/SVG attribute and text interpolation."""
    return html.escape(str(value), quote=True)


def _verdict_pill_class(payload: GateReportPayload) -> str:
    state = derive_run_state(payload)
    if state == "passed":
        return "ok"
    if state == "error":
        return "warn"
    return "fail"


def _status_icon_svg(payload: GateReportPayload) -> str:
    state = derive_run_state(payload)
    if state == "passed":
        return _ICON_CHECK_SVG
    if state == "error":
        return _ICON_WARN_SVG
    return _ICON_BLOCK_SVG


def _classification_pill_class(cls: SuiteClassification) -> str:
    if cls in ("TP", "TN"):
        return "ok"
    if cls == "ERR":
        return "warn"
    return "fail"


def _is_dashed_series(entry: SuiteDashboardEntry, *, manifest_mode: bool) -> bool:
    if manifest_mode and entry.category is not None:
        return entry.category == "benign"
    return derive_run_state(entry.payload) == "passed"


def _entry_color(
    entry: SuiteDashboardEntry,
    blocked_idx: int,
    passed_idx: int,
    *,
    manifest_mode: bool,
) -> str:
    if _is_dashed_series(entry, manifest_mode=manifest_mode):
        return _PASSED_COLORS[passed_idx % len(_PASSED_COLORS)]
    return _BLOCKED_COLORS[blocked_idx % len(_BLOCKED_COLORS)]


def _render_plain_english_cards(
    payload: GateReportPayload,
    *,
    d_rew: float | None,
    d_cost: float | None,
    est_usd: float,
) -> str:
    """Render the 3 plain-English executive answer cards (Quality, Cost, Safety)."""
    base_rew, cand_rew, base_cost, cand_cost = _extract_before_after_values(payload)

    if d_rew is None:
        qual_badge = ("muted", "No diff")
        qual_headline = "Accuracy unchanged / unrecorded"
    elif d_rew > 0.01:
        qual_badge = ("ok", f"+{d_rew * 100:.1f}% Better")
        qual_headline = f"Solves {d_rew * 100:.1f}% more tasks"
    elif d_rew < -0.01:
        qual_badge = ("fail", f"{d_rew * 100:.1f}% Worse")
        qual_headline = f"Solves {abs(d_rew) * 100:.1f}% fewer tasks"
    else:
        qual_badge = ("ok", "On Par")
        qual_headline = "Same solve rate as baseline"

    b_rew_pct = min(100.0, max(0.0, (base_rew or 0.0) * 100.0))
    c_rew_pct = min(100.0, max(0.0, (cand_rew or 0.0) * 100.0))
    b_rew_lbl = f"{b_rew_pct:.1f}%" if base_rew is not None else "n/a"
    c_rew_lbl = f"{c_rew_pct:.1f}%" if cand_rew is not None else "n/a"
    qual_bar_cls = "bar-ok" if (d_rew or 0.0) >= -0.01 else "bar-fail"

    if d_cost is None:
        cost_badge = ("muted", "No diff")
        cost_headline = "Cost unchanged / unrecorded"
    elif base_cost is not None and base_cost > 1e-9 and cand_cost is not None:
        ratio = cand_cost / base_cost
        if ratio >= 1.25:
            cost_badge = ("fail", f"{ratio:.1f}x Costlier")
            cost_headline = f"Costs {ratio:.1f}x more per task ({_fmt_signed_usd(d_cost)})"
        elif ratio <= 0.90:
            cost_badge = ("ok", f"{(1.0 - ratio) * 100:.0f}% Cheaper")
            cost_headline = f"Saves ${(base_cost - cand_cost):.4f} per task"
        else:
            cost_badge = ("ok", "Similar Cost")
            cost_headline = f"Within baseline cost ({_fmt_signed_usd(d_cost)}/task)"
    elif d_cost > 0.001:
        cost_badge = ("fail", f"{_fmt_signed_usd(d_cost)}/task")
        cost_headline = f"More expensive by ${d_cost:.4f}/task"
    elif d_cost < -0.001:
        cost_badge = ("ok", f"{_fmt_signed_usd(d_cost)}/task")
        cost_headline = f"Cheaper by ${abs(d_cost):.4f}/task"
    else:
        cost_badge = ("ok", "Similar Cost")
        cost_headline = "Same cost per task as baseline"

    max_c = max(base_cost or 0.0, cand_cost or 0.0, 1e-6)
    b_cost_w = min(100.0, max(2.0 if base_cost else 0.0, ((base_cost or 0.0) / max_c) * 100.0))
    c_cost_w = min(100.0, max(2.0 if cand_cost else 0.0, ((cand_cost or 0.0) / max_c) * 100.0))
    b_cost_lbl = f"${base_cost:.4f}" if base_cost is not None else "n/a"
    c_cost_lbl = f"${cand_cost:.4f}" if cand_cost is not None else "n/a"
    cost_bar_cls = "bar-fail" if cost_badge[0] == "fail" else "bar-ok"

    state = derive_run_state(payload)
    if state == "hard_boundary":
        rules_str = (
            ", ".join(payload.violated_rule_ids)
            if payload.violated_rule_ids
            else "safety policy"
        )
        safe_badge = ("fail", "Safety Blocked")
        safe_headline = f"Stopped immediately on unsafe rule ({rules_str})"
        safe_sub = (
            f"Stopped at {payload.evaluated_tasks}/{payload.total_tasks} tasks · "
            f"saved {payload.compute_savings_pct:.1f}% compute"
            + (f" (~${est_usd:.2f})" if est_usd > 0 else "")
        )
    elif state == "blocked":
        conf_pct = max(0.0, min(99.9, (1.0 - payload.p_value_bound) * 100.0))
        safe_badge = ("fail", f"{payload.compute_savings_pct:.0f}% Saved")
        safe_headline = (
            f"Stopped early at task {payload.evaluated_tasks}/{payload.total_tasks} "
            f"({conf_pct:.1f}% confidence)"
        )
        safe_sub = (
            f"Cancelled {payload.cancelled_tasks} wasted tasks"
            + (f" (~${est_usd:.2f} GPU saved)" if est_usd > 0 else "")
        )
    elif state == "error":
        if payload.exit_code == int(ExitCode.INCONCLUSIVE):
            safe_badge = ("warn", "Interrupted")
            safe_headline = (
                f"Stopped unexpectedly at {payload.evaluated_tasks}/{payload.total_tasks} tasks"
            )
            safe_sub = "Machine or process ended before completion — re-run this PR."
        else:
            safe_badge = ("warn", "Run Error")
            safe_headline = "Infrastructure or configuration error"
            safe_sub = "Inspect Checks & Findings tab for diagnostics."
    else:
        safe_badge = ("ok", "Safe to Merge")
        safe_headline = f"Passed all {payload.evaluated_tasks}/{payload.total_tasks} tasks"
        safe_sub = "Zero safety violations and no regression detected."

    eval_pct = (
        min(100.0, (payload.evaluated_tasks / payload.total_tasks) * 100.0)
        if payload.total_tasks > 0
        else 100.0
    )
    saved_pct = (
        max(0.0, min(100.0, 100.0 - eval_pct))
        if state in ("blocked", "hard_boundary")
        else 0.0
    )

    return (
        '<section class="exec-grid" aria-label="Plain-English PR Verdict">\n'
        '  <article class="exec-card">\n'
        '    <div class="exec-head">\n'
        '      <span class="exec-q">1. Does it solve more tasks?</span>\n'
        f'      <span class="pill pill-{qual_badge[0]}">{_esc(qual_badge[1])}</span>\n'
        "    </div>\n"
        f'    <div class="exec-main">{_esc(qual_headline)}</div>\n'
        '    <div class="bar-group">\n'
        '      <div class="bar-row">'
        '<span>Baseline</span><div class="bar-track">'
        f'<div class="bar-fill bar-base" style="width:{b_rew_pct:.1f}%"></div>'
        f"</div><code>{_esc(b_rew_lbl)}</code></div>\n"
        '      <div class="bar-row">'
        '<span>Candidate</span><div class="bar-track">'
        f'<div class="bar-fill {qual_bar_cls}" style="width:{c_rew_pct:.1f}%"></div>'
        f"</div><code>{_esc(c_rew_lbl)}</code></div>\n"
        "    </div>\n"
        "  </article>\n"
        '  <article class="exec-card">\n'
        '    <div class="exec-head">\n'
        '      <span class="exec-q">2. Does it cost less?</span>\n'
        f'      <span class="pill pill-{cost_badge[0]}">{_esc(cost_badge[1])}</span>\n'
        "    </div>\n"
        f'    <div class="exec-main">{_esc(cost_headline)}</div>\n'
        '    <div class="bar-group">\n'
        '      <div class="bar-row">'
        '<span>Baseline</span><div class="bar-track">'
        f'<div class="bar-fill bar-base" style="width:{b_cost_w:.1f}%"></div>'
        f"</div><code>{_esc(b_cost_lbl)}</code></div>\n"
        '      <div class="bar-row">'
        '<span>Candidate</span><div class="bar-track">'
        f'<div class="bar-fill {cost_bar_cls}" style="width:{c_cost_w:.1f}%"></div>'
        f"</div><code>{_esc(c_cost_lbl)}</code></div>\n"
        "    </div>\n"
        "  </article>\n"
        '  <article class="exec-card">\n'
        '    <div class="exec-head">\n'
        '      <span class="exec-q">3. Safety &amp; Compute Saved</span>\n'
        f'      <span class="pill pill-{safe_badge[0]}">{_esc(safe_badge[1])}</span>\n'
        "    </div>\n"
        f'    <div class="exec-main">{_esc(safe_headline)}</div>\n'
        f'    <div class="exec-sub">{_esc(safe_sub)}</div>\n'
        '    <div class="progress-split" aria-label="Evaluated vs Saved Tasks">\n'
        f'      <div class="split-eval" style="width:{eval_pct:.1f}%"></div>\n'
        f'      <div class="split-saved" style="width:{saved_pct:.1f}%"></div>\n'
        "    </div>\n"
        "  </article>\n"
        "</section>"
    )


def _render_math_proof_card(payload: GateReportPayload) -> str:
    """Render the dedicated Statistical Proof & E-Process Breakdown (visible in Math Details)."""
    w_pass = 0.60 * payload.e_pass_main
    w_cost = 0.25 * payload.e_cost_main
    w_crr = 0.15 * payload.e_crr_main
    total_w = max(w_pass + w_cost + w_crr, 1e-9)
    p_share = (w_pass / total_w) * 100.0
    c_share = (w_cost / total_w) * 100.0
    r_share = (w_crr / total_w) * 100.0
    alpha_pct = 100.0 / payload.threshold
    anchor_mode = "Dual-Anchor" if payload.has_anchor else "Single-Anchor"
    stop_line = (
        f'<div class="math-stop-note"><strong>Technical Trigger:</strong> '
        f"<code>{_esc(payload.stop_reason)}</code></div>"
        if payload.stop_reason
        else ""
    )

    return (
        '<section class="card math-proof-card math-only" aria-label="Statistical Proof">\n'
        '  <div class="section-head">\n'
        "    <div>\n"
        "      <h2>Statistical Proof &amp; E-Process Breakdown</h2>\n"
        '      <span class="muted">Anytime-valid sequential betting (Online Newton Step + '
        "Vovk-Wang composite)</span>\n"
        "    </div>\n"
        f'    <span class="pill pill-muted">p-bound = {payload.p_value_bound:.6f}</span>\n'
        "  </div>\n"
        '  <div class="formula-box">\n'
        f"    <code>E_comp,main = 0.60 &times; {payload.e_pass_main:.2f} (pass) "
        f"+ 0.25 &times; {payload.e_cost_main:.2f} (cost) "
        f"+ 0.15 &times; {payload.e_crr_main:.2f} (policy) "
        f"= {w_pass + w_cost + w_crr:.2f} &middot; "
        f"E_dual = {payload.final_e_dual:.2f} / {payload.threshold:.1f}</code>\n"
        "  </div>\n"
        '  <div class="math-bars">\n'
        '    <div class="bar-row math-bar-row">'
        f"<span>Accuracy (E_pass={payload.e_pass_main:.2f})</span>"
        '<div class="bar-track">'
        f'<div class="bar-fill bar-indigo" style="width:{p_share:.1f}%"></div>'
        f"</div><code>{p_share:.1f}%</code></div>\n"
        '    <div class="bar-row math-bar-row">'
        f"<span>Cost (E_cost={payload.e_cost_main:.2f})</span>"
        '<div class="bar-track">'
        f'<div class="bar-fill bar-amber" style="width:{c_share:.1f}%"></div>'
        f"</div><code>{c_share:.1f}%</code></div>\n"
        '    <div class="bar-row math-bar-row">'
        f"<span>Policy (E_crr={payload.e_crr_main:.2f})</span>"
        '<div class="bar-track">'
        f'<div class="bar-fill bar-cyan" style="width:{r_share:.1f}%"></div>'
        f"</div><code>{r_share:.1f}%</code></div>\n"
        "  </div>\n"
        '  <div class="math-meta-grid">\n'
        f"    <div><span>False-Alarm Bound</span><strong>&alpha; &le; {alpha_pct:.1f}% "
        f"(Threshold {payload.threshold:.1f})</strong></div>\n"
        f"    <div><span>Peak / Final Wealth</span><strong>{payload.max_e_dual:.2f} / "
        f"{payload.final_e_dual:.2f}</strong></div>\n"
        f"    <div><span>Mode</span><strong>{_esc(payload.dual_anchor_mode)} "
        f"({_esc(anchor_mode)})</strong></div>\n"
        f"    <div><span>Gate Run ID</span><code>{_esc(payload.gate_run_id)}</code></div>\n"
        "  </div>\n"
        f"  {stop_line}\n"
        "</section>"
    )


def _render_modern_ons_svg(
    pr_idx: int,
    payload: GateReportPayload,
    points: Sequence[Mapping[str, float]],
) -> str:
    """Render a modern dark/light-adapted Risk Trajectory SVG with gradient area fill."""
    width = 900.0
    height = 250.0
    pad_left = 68.0
    pad_right = 24.0
    pad_top = 28.0
    pad_bottom = 42.0
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    max_trace_x = max((pt["pair_idx"] for pt in points), default=1.0)
    x_max = max(float(payload.total_tasks), float(payload.evaluated_tasks), max_trace_x, 1.0)

    all_y = [payload.threshold, 1.0]
    for pt in points:
        all_y.extend([pt["e_dual"], pt["e_comp_main"]])
        if payload.has_anchor:
            all_y.append(pt["e_comp_anchor"])
    max_y = max(all_y)
    use_log = max_y > (250.0 / 1.15)

    def _y_scale(val: float) -> float:
        bounded = max(0.0, val)
        return math.log10(1.0 + bounded) if use_log else bounded

    if use_log:
        y_top = max(
            max((math.log10(1.0 + max(0.0, y)) for y in all_y), default=1.0) + math.log10(1.15),
            1.0,
        )
    else:
        y_top = max(max_y * 1.15, payload.threshold * 1.15, 1.0)

    def _px_x(x_val: float) -> float:
        return pad_left + (min(x_max, max(0.0, x_val)) / x_max) * plot_w

    def _px_y(y_val: float) -> float:
        frac = min(1.0, max(0.0, _y_scale(y_val) / y_top))
        return pad_top + (1.0 - frac) * plot_h

    hatch_id = f"cancelledHatch-{pr_idx}"
    area_grad_id = f"curveAreaGrad-{pr_idx}"
    run_state = derive_run_state(payload)
    if run_state in ("blocked", "hard_boundary"):
        stroke_col = "#f43f5e"
    elif run_state == "error":
        stroke_col = "#f59e0b"
    else:
        stroke_col = "#10b981"

    stop_x_val = float(
        payload.evaluated_tasks
        if payload.evaluated_tasks > 0
        else (
            payload.stop_pair_idx
            if payload.stop_pair_idx is not None and payload.stopped_early
            else 0
        )
    )
    stop_x_val = min(x_max, max(0.0, stop_x_val))
    cancelled_rect = ""
    if (payload.cancelled_tasks > 0 or payload.stopped_early) and stop_x_val < x_max:
        cx0 = _px_x(stop_x_val)
        cx1 = _px_x(x_max)
        cw = max(2.0, cx1 - cx0)
        label_x = min(width - pad_right - 96.0, max(pad_left + 96.0, cx0 + cw * 0.5))
        cancelled_rect = (
            f'<rect x="{cx0:.2f}" y="{pad_top:.2f}" width="{cw:.2f}" height="{plot_h:.2f}" '
            f'fill="url(#{hatch_id})" stroke="#f59e0b" stroke-opacity="0.55" '
            'stroke-width="1" stroke-dasharray="4,3" />'
            f'<text x="{label_x:.2f}" y="{pad_top + 20.0:.2f}" text-anchor="middle" '
            f'class="svg-zone-label">Not Run — Saved Early · '
            f"{_esc(payload.cancelled_tasks)}/{_esc(payload.total_tasks)}</text>"
        )

    grid_parts: list[str] = []
    for tick_idx in range(5):
        frac = tick_idx / 4.0
        ty = pad_top + (1.0 - frac) * plot_h
        if use_log:
            log10_val = frac * y_top
            if log10_val > 308.0:
                exp_int = math.floor(log10_val)
                mantissa = 10.0 ** (log10_val - exp_int)
                tick_str = f"{mantissa:.2f}e+{exp_int}"
            else:
                tick_val = max(0.0, (10.0 ** log10_val) - 1.0)
                tick_str = f"{tick_val:.2e}" if tick_val >= 1e6 else f"{tick_val:.1f}"
        else:
            tick_val = frac * y_top
            tick_str = f"{tick_val:.1f}"
        grid_parts.append(
            f'<line x1="{pad_left:.2f}" y1="{ty:.2f}" x2="{width - pad_right:.2f}" '
            f'y2="{ty:.2f}" class="svg-grid" />'
            f'<text x="{pad_left - 8.0:.2f}" y="{ty + 4.0:.2f}" text-anchor="end" '
            f'class="svg-tick">{tick_str}</text>'
        )

    x_ticks = sorted({0, max(1, int(x_max // 4)), max(1, int(x_max // 2)), round(x_max)})
    for xt in x_ticks:
        tx = _px_x(float(xt))
        grid_parts.append(
            f'<text x="{tx:.2f}" y="{height - 16.0:.2f}" text-anchor="middle" '
            f'class="svg-tick">{xt}</text>'
        )

    thresh_y = _px_y(payload.threshold)
    thresh_str = (
        f"{payload.threshold:.2e}" if payload.threshold >= 1e6 else f"{payload.threshold:.1f}"
    )
    threshold_svg = (
        f'<line x1="{pad_left:.2f}" y1="{thresh_y:.2f}" x2="{width - pad_right:.2f}" '
        f'y2="{thresh_y:.2f}" stroke="#f43f5e" stroke-width="1.8" stroke-dasharray="6,4" />'
        f'<text x="{width - pad_right - 6.0:.2f}" '
        f'y="{max(pad_top + 12.0, thresh_y - 6.0):.2f}" '
        f'text-anchor="end" class="svg-thresh-label">Stop Threshold · {thresh_str}</text>'
    )

    coords = [(_px_x(pt["pair_idx"]), _px_y(pt["e_dual"])) for pt in points]
    pts_dual = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
    base_y = pad_top + plot_h
    area_pts = (
        f"{coords[0][0]:.2f},{base_y:.2f} {pts_dual} {coords[-1][0]:.2f},{base_y:.2f}"
        if coords
        else ""
    )
    end_cx, end_cy = coords[-1] if coords else (pad_left, base_y)
    e_disp = (
        f"{payload.final_e_dual:.2e}"
        if payload.final_e_dual >= 1e6
        else f"{payload.final_e_dual:.1f}"
    )
    if run_state in ("blocked", "hard_boundary"):
        callout_txt = f"Stopped @ task {payload.evaluated_tasks} · Risk {e_disp}"
    elif run_state == "error":
        callout_txt = f"Run error @ task {payload.evaluated_tasks} · Risk {e_disp}"
    else:
        callout_txt = f"Passed {payload.evaluated_tasks} tasks · Risk {e_disp}"
    callout_w = max(144.0, 20.0 + len(callout_txt) * 6.5)
    callout_x = min(
        width - pad_right - callout_w - 4.0,
        max(pad_left + 8.0, end_cx + 12.0 if end_cx < width * 0.6 else end_cx - callout_w - 12.0),
    )
    callout_y = min(base_y - 28.0, max(pad_top + 6.0, end_cy - 12.0))
    callout_svg = (
        f'<g class="svg-callout">'
        f'<rect x="{callout_x:.2f}" y="{callout_y:.2f}" width="{callout_w:.1f}" height="22" '
        f'rx="6" fill="var(--card)" stroke="{stroke_col}" stroke-width="1.2" />'
        f'<text x="{callout_x + callout_w * 0.5:.2f}" y="{callout_y + 14.5:.2f}" '
        f'text-anchor="middle" fill="{stroke_col}" class="svg-callout-txt">'
        f"{_esc(callout_txt)}</text></g>"
    )
    scale_note = "log10(1 + Risk)" if use_log else "Risk Score"

    return (
        f'<svg viewBox="0 0 {int(width)} {int(height)}" class="chart-svg" '
        f'role="img" aria-label="Risk Trajectory Curve">\n'
        "  <defs>\n"
        f'    <pattern id="{hatch_id}" width="10" height="10" '
        'patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">\n'
        '      <rect width="10" height="10" fill="rgba(245, 158, 11, 0.08)" />\n'
        '      <line x1="0" y1="0" x2="0" y2="10" '
        'stroke="rgba(245, 158, 11, 0.28)" stroke-width="2" />\n'
        "    </pattern>\n"
        f'    <linearGradient id="{area_grad_id}" x1="0" y1="0" x2="0" y2="1">\n'
        f'      <stop offset="0%" stop-color="{stroke_col}" stop-opacity="0.28" />\n'
        f'      <stop offset="100%" stop-color="{stroke_col}" stop-opacity="0.01" />\n'
        "    </linearGradient>\n"
        "  </defs>\n"
        f'  {"".join(grid_parts)}\n'
        f"  {cancelled_rect}\n"
        f'  <line x1="{pad_left:.2f}" y1="{pad_top:.2f}" x2="{pad_left:.2f}" '
        f'y2="{base_y:.2f}" class="svg-axis" />\n'
        f'  <line x1="{pad_left:.2f}" y1="{base_y:.2f}" '
        f'x2="{width - pad_right:.2f}" y2="{base_y:.2f}" class="svg-axis" />\n'
        f"  {threshold_svg}\n"
        f'  <polygon fill="url(#{area_grad_id})" points="{area_pts}" />\n'
        f'  <polyline fill="none" stroke="{stroke_col}" stroke-width="2.8" '
        f'stroke-linecap="round" stroke-linejoin="round" points="{pts_dual}" />\n'
        f'  <circle cx="{end_cx:.2f}" cy="{end_cy:.2f}" r="5" fill="{stroke_col}" '
        'stroke="var(--card)" stroke-width="2" />\n'
        f"  {callout_svg}\n"
        f'  <text x="{width * 0.5:.2f}" y="{height - 4.0:.2f}" text-anchor="middle" '
        'class="svg-axis-title">Tasks Evaluated</text>\n'
        f'  <text x="16" y="{pad_top + plot_h * 0.5:.2f}" text-anchor="middle" '
        f'transform="rotate(-90 16 {pad_top + plot_h * 0.5:.2f})" '
        f'class="svg-axis-title">{_esc(scale_note)}</text>\n'
        "</svg>"
    )


def _render_flow_lane_svg(
    lane_label: str,
    nodes: Sequence[ToolFlowNode],
    *,
    y_center: float,
    outcome_text: str,
    outcome_kind: Literal["ok", "fail", "muted"],
) -> tuple[str, float]:
    """Render one sleek horizontal lane of a dark/light-adapted tool-call graph."""
    parts: list[str] = [
        f'<text x="16" y="{y_center + 4:.1f}" class="flow-lane-label">{_esc(lane_label)}</text>'
    ]
    x = 122.0
    box_h = 34.0
    y_top = y_center - box_h * 0.5

    parts.append(
        f'<rect x="{x:.1f}" y="{y_top:.1f}" width="58" height="{box_h:.1f}" rx="17" '
        'class="flow-start-bg" stroke-width="1.2" />'
        f'<text x="{x + 29:.1f}" y="{y_center + 4:.1f}" text-anchor="middle" '
        'class="flow-node-muted">START</text>'
    )
    x += 58.0

    visible_nodes = list(nodes[:_MAX_FLOW_NODES_PER_LANE])
    overflow = len(nodes) - len(visible_nodes)

    if not visible_nodes:
        parts.append(
            f'<line x1="{x:.1f}" y1="{y_center:.1f}" x2="{x + 24:.1f}" y2="{y_center:.1f}" '
            'class="flow-edge" />'
        )
        x += 24.0
        parts.append(
            f'<rect x="{x:.1f}" y="{y_top:.1f}" width="114" height="{box_h:.1f}" rx="10" '
            'class="flow-empty-bg" stroke-dasharray="4,3" />'
            f'<text x="{x + 57:.1f}" y="{y_center + 4:.1f}" text-anchor="middle" '
            'class="flow-node-muted">no tool calls</text>'
        )
        x += 114.0
    else:
        for node in visible_nodes:
            parts.append(
                f'<line x1="{x:.1f}" y1="{y_center:.1f}" x2="{x + 22:.1f}" y2="{y_center:.1f}" '
                'class="flow-edge" />'
                f'<polygon points="{x + 22:.1f},{y_center:.1f} '
                f'{x + 15:.1f},{y_center - 4:.1f} {x + 15:.1f},{y_center + 4:.1f}" '
                'class="flow-arrow" />'
            )
            x += 22.0
            short_name = node.label if len(node.label) <= 16 else node.label[:15] + "…"
            txt = f"{short_name} x{node.count}" if node.count > 1 else short_name
            w = max(84.0, min(158.0, 26.0 + len(txt) * 6.8))
            parts.append(
                f'<g><title>{_esc(node.label)} (count={node.count}, kind={node.kind})</title>'
                f'<rect x="{x:.1f}" y="{y_top:.1f}" width="{w:.1f}" height="{box_h:.1f}" rx="10" '
                f'class="fnode fnode-{node.kind}" stroke-width="1.4" />'
                f'<text x="{x + w * 0.5:.1f}" y="{y_center + 4:.1f}" text-anchor="middle" '
                f'class="flow-node-txt ftxt-{node.kind}">{_esc(txt)}</text></g>'
            )
            x += w
        if overflow > 0:
            parts.append(
                f'<line x1="{x:.1f}" y1="{y_center:.1f}" x2="{x + 18:.1f}" y2="{y_center:.1f}" '
                'class="flow-edge" />'
            )
            x += 18.0
            more_txt = f"+{overflow} more"
            parts.append(
                f'<rect x="{x:.1f}" y="{y_top:.1f}" width="76" height="{box_h:.1f}" rx="10" '
                'class="flow-empty-bg" stroke-dasharray="3,2" />'
                f'<text x="{x + 38:.1f}" y="{y_center + 4:.1f}" text-anchor="middle" '
                f'class="flow-node-muted">{_esc(more_txt)}</text>'
            )
            x += 76.0

    parts.append(
        f'<line x1="{x:.1f}" y1="{y_center:.1f}" x2="{x + 22:.1f}" y2="{y_center:.1f}" '
        'class="flow-edge" />'
        f'<polygon points="{x + 22:.1f},{y_center:.1f} '
        f'{x + 15:.1f},{y_center - 4:.1f} {x + 15:.1f},{y_center + 4:.1f}" '
        'class="flow-arrow" />'
    )
    x += 22.0
    out_w = max(86.0, 24.0 + len(outcome_text) * 7.0)
    parts.append(
        f'<rect x="{x:.1f}" y="{y_top:.1f}" width="{out_w:.1f}" height="{box_h:.1f}" rx="17" '
        f'class="fout fout-{outcome_kind}" stroke-width="1.5" />'
        f'<text x="{x + out_w * 0.5:.1f}" y="{y_center + 4:.1f}" text-anchor="middle" '
        f'class="flow-node-txt fout-txt-{outcome_kind}">{_esc(outcome_text)}</text>'
    )
    x += out_w + 18.0
    return "".join(parts), x


def _render_single_task_flow_svg(diff: TaskExecutionDiff) -> str:
    """Render a side-by-side Baseline vs. Candidate execution trace SVG."""
    b_pass = diff.base_reward is not None and diff.base_reward >= 0.5
    c_pass = diff.cand_reward is not None and diff.cand_reward >= 0.5

    b_out: tuple[str, Literal["ok", "fail", "muted"]] = (
        ("PASS", "ok")
        if b_pass
        else (("FAIL", "fail") if diff.base_reward is not None else ("N/A", "muted"))
    )
    if diff.cand_hard_violation:
        c_out: tuple[str, Literal["ok", "fail", "muted"]] = ("BLOCKED", "fail")
    elif c_pass:
        c_out = ("PASS", "ok")
    elif diff.cand_reward is not None:
        c_out = ("FAIL", "fail")
    else:
        c_out = ("N/A", "muted")

    lane_b_svg, wb = _render_flow_lane_svg(
        f"Baseline ({diff.base_total_calls})",
        diff.base_nodes,
        y_center=38.0,
        outcome_text=b_out[0],
        outcome_kind=b_out[1],
    )
    lane_c_svg, wc = _render_flow_lane_svg(
        f"Candidate ({diff.cand_total_calls})",
        diff.cand_nodes,
        y_center=104.0,
        outcome_text=c_out[0],
        outcome_kind=c_out[1],
    )
    svg_w = max(760.0, wb, wc)
    return (
        f'<svg viewBox="0 0 {svg_w:.0f} 142" class="flow-svg" '
        f'role="img" aria-label="Execution trace diff for {_esc(diff.task_id)}">'
        f'<line x1="12" y1="71" x2="{svg_w - 12:.0f}" y2="71" class="svg-grid" />'
        f"{lane_b_svg}{lane_c_svg}</svg>"
    )


def _render_outcome_map_and_flow_section(
    pr_idx: int,
    task_diffs: Sequence[TaskExecutionDiff],
) -> str:
    """Render the interactive Outcome Map + click-synced Execution Trace Diff."""
    if not task_diffs:
        return (
            '<div class="empty-tab-box">'
            "<p>Per-task traces load automatically when DuckDB trial stores accompany the run. "
            "Open <strong>Checks &amp; Findings</strong> to inspect this PR's breakdown.</p>"
            "</div>"
        )

    counts: dict[str, int] = {
        "improved": 0,
        "regressed": 0,
        "tie_pass": 0,
        "tie_fail": 0,
        "cancelled": 0,
        "hard_violation": 0,
    }
    for d in task_diffs:
        if d.status in counts:
            counts[d.status] += 1
        if d.cand_hard_violation:
            counts["hard_violation"] += 1

    flow_candidates = [d for d in task_diffs if d.status != "cancelled"]
    flow_idx_by_tid: dict[str, int] = {d.task_id: i for i, d in enumerate(flow_candidates)}

    tile_parts: list[str] = []
    for d in task_diffs:
        b_r = f"{d.base_reward:.2f}" if d.base_reward is not None else "n/a"
        c_r = f"{d.cand_reward:.2f}" if d.cand_reward is not None else "n/a"
        b_c = f"${d.base_cost_usd:.4f}" if d.base_cost_usd is not None else "n/a"
        c_c = f"${d.cand_cost_usd:.4f}" if d.cand_cost_usd is not None else "n/a"
        hv_str = (
            f" · SAFETY BLOCKED: {', '.join(d.violated_rules)}" if d.cand_hard_violation else ""
        )
        status_human = {
            "improved": "IMPROVED",
            "regressed": "REGRESSED",
            "tie_pass": "BOTH PASSED",
            "tie_fail": "BOTH FAILED",
            "cancelled": "NOT RUN (SAVED EARLY)",
            "unknown": "UNSCORED",
        }[d.status]
        summary_txt = (
            f"#{d.pair_idx} {d.task_id} · {status_human} · "
            f"Reward {b_r} -> {c_r} · Cost {b_c} -> {c_c}{hv_str}"
        )
        tile_cls = f"flip-tile tile-{d.status}" + (" tile-hv" if d.cand_hard_violation else "")
        flow_i = flow_idx_by_tid.get(d.task_id)
        if flow_i is not None:
            active_t = " active-tile" if flow_i == 0 else ""
            tile_parts.append(
                f'<button type="button" class="{tile_cls} tile-clickable{active_t}" '
                f'data-pr-index="{pr_idx}" data-flow-index="{flow_i}" '
                f'data-summary="{_esc(summary_txt)}" title="{_esc(summary_txt)}" '
                f'aria-label="{_esc(summary_txt)}"></button>'
            )
        else:
            tile_parts.append(
                f'<button type="button" class="{tile_cls} tile-clickable" '
                f'data-pr-index="{pr_idx}" data-cancelled="1" '
                f'data-task-id="{_esc(d.task_id)}" data-pair-idx="{d.pair_idx}" '
                f'data-base-reward="{_esc(b_r)}" data-base-cost="{_esc(b_c)}" '
                f'data-summary="{_esc(summary_txt)}" title="{_esc(summary_txt)}" '
                f'aria-label="{_esc(summary_txt)}"></button>'
            )

    opt_parts: list[str] = []
    pane_parts: list[str] = []
    for f_idx, d in enumerate(flow_candidates):
        active_p = " active-flow" if f_idx == 0 else ""
        sel_attr = " selected" if f_idx == 0 else ""
        tag = "SAFETY BLOCKED" if d.cand_hard_violation else d.status.replace("_", " ").upper()
        opt_parts.append(
            f'<option value="{f_idx}"{sel_attr}>'
            f"#{d.pair_idx} {_esc(d.task_id)} — {_esc(tag)} "
            f"({d.base_total_calls} -> {d.cand_total_calls} calls)</option>"
        )
        b_r = f"{d.base_reward:.2f}" if d.base_reward is not None else "n/a"
        c_r = f"{d.cand_reward:.2f}" if d.cand_reward is not None else "n/a"
        b_c = f"${d.base_cost_usd:.4f}" if d.base_cost_usd is not None else "n/a"
        c_c = f"${d.cand_cost_usd:.4f}" if d.cand_cost_usd is not None else "n/a"
        hv_banner = (
            f'<div class="stop-banner"><strong>Blocked Safety Rules:</strong> '
            f"<code>{_esc(', '.join(d.violated_rules) or 'HARD_BOUNDARY')}</code></div>"
            if d.cand_hard_violation
            else ""
        )
        pane_parts.append(
            f'<div class="flow-pane{active_p}" data-pr-index="{pr_idx}" '
            f'data-flow-index="{f_idx}">'
            '<div class="flow-meta">'
            f"<span><strong>Task:</strong> <code>{_esc(d.task_id)}</code></span>"
            f"<span><strong>Outcome:</strong> "
            f"<code>{_esc(b_r)} &rarr; {_esc(c_r)}</code></span>"
            f"<span><strong>Cost:</strong> <code>{_esc(b_c)} &rarr; {_esc(c_c)}</code></span>"
            f"<span><strong>Calls:</strong> "
            f"<code>{d.base_total_calls} &rarr; {d.cand_total_calls}</code></span>"
            "</div>"
            f"{hv_banner}"
            f'<div class="flow-scroll">{_render_single_task_flow_svg(d)}</div>'
            "</div>"
        )

    select_html = (
        '      <div class="flow-controls">\n'
        f'        <select class="flow-select" data-pr-index="{pr_idx}" '
        'aria-label="Inspect task execution trace">\n'
        f'          {"".join(opt_parts)}\n'
        "        </select>\n"
        "      </div>\n"
        if opt_parts
        else ""
    )
    cancelled_pane_active = " active-flow" if not pane_parts else ""
    cancelled_pane = (
        f'    <div class="flow-cancelled-pane{cancelled_pane_active}" data-pr-index="{pr_idx}">\n'
        '      <div class="flow-meta">\n'
        '        <span><strong>Task:</strong> '
        '<code class="cancelled-task-id">Not Run — Saved Early</code></span>\n'
        '        <span><strong>Baseline Outcome:</strong> '
        '<code class="cancelled-base-rew">n/a</code></span>\n'
        '        <span><strong>Baseline Cost:</strong> '
        '<code class="cancelled-base-cost">n/a</code></span>\n'
        '        <span class="pill pill-warn">Not Run — Saved Early</span>\n'
        "      </div>\n"
        '      <div class="cancelled-notice">'
        "KeelCI stopped this PR early before reaching this task, so the candidate never "
        "had to run here — saving GPU compute."
        "</div>\n"
        "    </div>\n"
    )
    flow_html = (
        '\n  <div class="flow-box">\n'
        '    <div class="flow-toolbar">\n'
        "      <div>\n"
        "        <h3>Execution Trace Diff</h3>\n"
        '        <span class="muted">Divergence in tool calls, retries, and safety '
        "checks between baseline and candidate.</span>\n"
        "      </div>\n"
        f"{select_html}"
        "    </div>\n"
        '    <div class="flow-legend">'
        '      <span><i class="dot dot-read"></i>Read / Inspect</span>'
        '      <span><i class="dot dot-edit"></i>Edit / Write</span>'
        '      <span><i class="dot dot-verify"></i>Verify / Test</span>'
        '      <span><i class="dot dot-loop"></i>Loop (&ge;3x)</span>'
        '      <span><i class="dot dot-err"></i>Error / Blocked</span>'
        "    </div>\n"
        f'    {"".join(pane_parts)}\n'
        f"{cancelled_pane}"
        "  </div>"
    )

    hv_legend = (
        '<span><i class="flip-swatch tile-hv"></i>Safety Blocked '
        f'<strong class="legend-num">{counts["hard_violation"]}</strong></span>'
        if counts["hard_violation"] > 0
        else ""
    )
    return (
        '<div class="card" aria-label="Outcome Map and Execution Trace Diff">\n'
        '  <div class="section-head">\n'
        "    <div>\n"
        "      <h2>Outcome Map</h2>\n"
        f'      <span class="muted">{len(task_diffs)} benchmark tasks · '
        "click any cell to inspect its execution trace or early-stop status below</span>\n"
        "    </div>\n"
        "  </div>\n"
        '  <div class="flip-legend">\n'
        '    <span><i class="flip-swatch tile-improved"></i>Improved '
        f'<strong class="legend-num">{counts["improved"]}</strong></span>\n'
        f'    <span><i class="flip-swatch tile-regressed"></i>Regressed '
        f'<strong class="legend-num">{counts["regressed"]}</strong></span>\n'
        f'    <span><i class="flip-swatch tile-tie_pass"></i>Both Passed '
        f'<strong class="legend-num">{counts["tie_pass"]}</strong></span>\n'
        f'    <span><i class="flip-swatch tile-tie_fail"></i>Both Failed '
        f'<strong class="legend-num">{counts["tie_fail"]}</strong></span>\n'
        f'    <span title="Stopped early — these tasks never had to run, saving GPU time">'
        f'<i class="flip-swatch tile-cancelled"></i>Not Run — Saved Early '
        f'<strong class="legend-num">{counts["cancelled"]}</strong></span>\n'
        f"    {hv_legend}\n"
        "  </div>\n"
        f'  <div class="tile-readout" data-pr-index="{pr_idx}">'
        "Hover any square to inspect · click any cell to open its trace or early-stop status below."
        "</div>\n"
        f'  <div class="flip-grid">{"".join(tile_parts)}</div>'
        f"{flow_html}\n"
        "</div>"
    )


def _render_overlay_svg(
    entries: Sequence[SuiteDashboardEntry],
    normalized_traces: Sequence[list[dict[str, float]]],
    colors: Sequence[str],
    *,
    manifest_mode: bool,
) -> str:
    """Render a shared multi-PR ONS wealth curve overlay SVG comparing all runs."""
    width = 920.0
    height = 340.0
    pad_left = 68.0
    pad_right = 24.0
    pad_top = 28.0
    pad_bottom = 44.0
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    if not entries:
        return '<p class="placeholder">No gate reports available to plot.</p>'

    thresholds = [e.payload.threshold for e in entries]
    threshold = max(thresholds) if thresholds else 20.0

    x_candidates: list[float] = [1.0]
    y_candidates: list[float] = [threshold, 1.0]
    for entry, pts in zip(entries, normalized_traces, strict=True):
        x_candidates.extend(
            [float(entry.payload.total_tasks), float(entry.payload.evaluated_tasks)]
        )
        for pt in pts:
            x_candidates.append(pt["pair_idx"])
            y_candidates.append(pt["e_dual"])

    x_max = max(x_candidates)
    max_y = max(y_candidates)
    use_log = max_y > (250.0 / 1.15)

    def _y_scale_val(val: float) -> float:
        bounded = max(0.0, val)
        return math.log10(1.0 + bounded) if use_log else bounded

    if use_log:
        y_top_scaled = max(
            max((math.log10(1.0 + max(0.0, y)) for y in y_candidates), default=1.0)
            + math.log10(1.15),
            1.0,
        )
    else:
        y_top_scaled = max(max_y * 1.15, threshold * 1.15, 1.0)

    def _px_x(x_val: float) -> float:
        return pad_left + (min(x_max, max(0.0, x_val)) / x_max) * plot_w

    def _px_y(y_val: float) -> float:
        frac = min(1.0, max(0.0, _y_scale_val(y_val) / y_top_scaled))
        return pad_top + (1.0 - frac) * plot_h

    grid_parts: list[str] = []
    for tick_idx in range(5):
        frac = tick_idx / 4.0
        ty = pad_top + (1.0 - frac) * plot_h
        if use_log:
            log10_val = frac * y_top_scaled
            if log10_val > 308.0:
                exp_int = math.floor(log10_val)
                mantissa = 10.0 ** (log10_val - exp_int)
                tick_str = f"{mantissa:.2f}e+{exp_int}"
            else:
                tick_val = max(0.0, (10.0 ** log10_val) - 1.0)
                tick_str = f"{tick_val:.2e}" if tick_val >= 1e6 else f"{tick_val:.1f}"
        else:
            tick_val = frac * y_top_scaled
            tick_str = f"{tick_val:.1f}"
        grid_parts.append(
            f'<line x1="{pad_left:.2f}" y1="{ty:.2f}" x2="{width - pad_right:.2f}" '
            f'y2="{ty:.2f}" class="svg-grid" />'
            f'<text x="{pad_left - 8.0:.2f}" y="{ty + 4.0:.2f}" text-anchor="end" '
            f'class="svg-tick">{tick_str}</text>'
        )

    x_ticks = sorted({0, max(1, int(x_max // 4)), max(1, int(x_max // 2)), round(x_max)})
    for xt in x_ticks:
        tx = _px_x(float(xt))
        grid_parts.append(
            f'<text x="{tx:.2f}" y="{height - 16.0:.2f}" text-anchor="middle" '
            f'class="svg-tick">{xt}</text>'
        )

    thresh_y = _px_y(threshold)
    thresh_str = f"{threshold:.2e}" if threshold >= 1e6 else f"{threshold:.1f}"
    threshold_svg = (
        f'<line x1="{pad_left:.2f}" y1="{thresh_y:.2f}" x2="{width - pad_right:.2f}" '
        f'y2="{thresh_y:.2f}" stroke="#f43f5e" stroke-width="1.8" stroke-dasharray="6,4" />'
        f'<text x="{width - pad_right - 6.0:.2f}" '
        f'y="{max(pad_top + 12.0, thresh_y - 6.0):.2f}" '
        f'text-anchor="end" class="svg-thresh-label">Stop Threshold · {thresh_str}</text>'
    )

    curve_parts: list[str] = []
    for idx, (entry, pts, color) in enumerate(
        zip(entries, normalized_traces, colors, strict=True)
    ):
        poly = " ".join(f"{_px_x(pt['pair_idx']):.2f},{_px_y(pt['e_dual']):.2f}" for pt in pts)
        last_pt = pts[-1]
        cx = _px_x(last_pt["pair_idx"])
        cy = _px_y(last_pt["e_dual"])
        dashed = _is_dashed_series(entry, manifest_mode=manifest_mode)
        dash = ' stroke-dasharray="5,3"' if dashed else ""
        stroke_w = "2.2" if dashed else "2.8"
        d_rew, d_cost, _ = _resolve_entry_metrics(entry)
        _, cause_phrase = derive_plain_cause(entry.payload, d_rew=d_rew, d_cost=d_cost)
        title_txt = (
            f"{entry.label} · {cause_phrase} · "
            f"{entry.payload.evaluated_tasks}/{entry.payload.total_tasks} tasks "
            f"({entry.payload.compute_savings_pct:.1f}% saved)"
        )
        curve_parts.append(
            f'<g class="overlay-series" data-pr-index="{idx}" '
            f'data-hover="{_esc(title_txt)}">'
            f"<title>{_esc(title_txt)}</title>"
            f'<polyline fill="none" stroke="{color}" stroke-width="{stroke_w}"{dash} '
            f'stroke-linecap="round" stroke-linejoin="round" points="{poly}" />'
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="4.5" fill="{color}" '
            'stroke="var(--card)" stroke-width="1.5" />'
            "</g>"
        )

    scale_note = "log10(1 + E_dual)" if use_log else "Risk Score"
    return (
        f'<svg viewBox="0 0 {int(width)} {int(height)}" class="chart-svg" '
        f'role="img" aria-label="All PRs ONS Wealth Curve Overlay">\n'
        f'  {"".join(grid_parts)}\n'
        f'  <line x1="{pad_left:.2f}" y1="{pad_top:.2f}" x2="{pad_left:.2f}" '
        f'y2="{pad_top + plot_h:.2f}" class="svg-axis" />\n'
        f'  <line x1="{pad_left:.2f}" y1="{pad_top + plot_h:.2f}" '
        f'x2="{width - pad_right:.2f}" y2="{pad_top + plot_h:.2f}" class="svg-axis" />\n'
        f"  {threshold_svg}\n"
        f'  {"".join(curve_parts)}\n'
        f'  <text x="{width * 0.5:.2f}" y="{height - 4.0:.2f}" text-anchor="middle" '
        f'class="svg-axis-title">Tasks Evaluated</text>\n'
        f'  <text x="16" y="{pad_top + plot_h * 0.5:.2f}" text-anchor="middle" '
        f'transform="rotate(-90 16 {pad_top + plot_h * 0.5:.2f})" '
        f'class="svg-axis-title">{_esc(scale_note)}</text>\n'
        "</svg>"
    )


def _render_findings_section(payload: GateReportPayload) -> str:
    """Render structured findings list when present on a PR payload."""
    if not payload.findings:
        return ""
    items: list[str] = []
    for finding in payload.findings:
        sev = finding.level.lower()
        sev_cls = "fail" if sev == "error" else ("warn" if sev == "warning" else "muted")
        task_part = f" <code>{_esc(finding.task_id)}</code>" if finding.task_id else ""
        items.append(
            "<li>"
            f'<span class="pill pill-{sev_cls}">{_esc(finding.level.upper())}</span> '
            f'<code>{_esc(finding.rule_id)}</code>{task_part}: '
            f"{_esc(finding.message)}"
            "</li>"
        )
    return (
        '<section class="card">\n'
        '  <div class="section-head">\n'
        f"    <h2>Findings ({len(payload.findings)})</h2>\n"
        "  </div>\n"
        f'  <ul class="findings-list">{"".join(items)}</ul>\n'
        "</section>"
    )


def _resolve_entry_metrics(
    entry: SuiteDashboardEntry,
) -> tuple[float | None, float | None, float]:
    """Resolve ``(delta_reward, delta_cost_usd, estimated_usd_saved)`` cleanly."""
    d_rew = entry.delta_reward
    d_cost = entry.delta_cost_usd
    est_usd = entry.estimated_usd_saved

    if d_rew is None or d_cost is None or est_usd is None:
        parsed_rew, parsed_cost, cand_cost, _ = extract_payload_card_metrics(entry.payload)
        if d_rew is None:
            d_rew = parsed_rew
        if d_cost is None:
            d_cost = parsed_cost
        if est_usd is None:
            state = derive_run_state(entry.payload)
            credit_allowed = (
                entry.classification == "TP"
                if entry.classification is not None
                else state in ("blocked", "hard_boundary")
            )
            est_usd = (
                round(entry.payload.cancelled_tasks * cand_cost, 4)
                if credit_allowed
                and cand_cost is not None
                and entry.payload.cancelled_tasks > 0
                else 0.0
            )
    return d_rew, d_cost, est_usd


def _render_pr_panel(
    idx: int,
    entry: SuiteDashboardEntry,
    points: Sequence[Mapping[str, float]],
    *,
    is_active: bool,
    manifest_mode: bool,
    d_rew: float | None,
    d_cost: float | None,
    est_usd: float,
) -> str:
    """Pre-render one clean, sub-tabbed PR inspection workspace panel."""
    payload = entry.payload
    state = derive_run_state(payload)
    verdict_cls = _verdict_pill_class(payload)
    cause_short, cause_phrase = derive_plain_cause(payload, d_rew=d_rew, d_cost=d_cost)

    ons_svg = _render_modern_ons_svg(idx, payload, points)
    exec_cards = _render_plain_english_cards(
        payload, d_rew=d_rew, d_cost=d_cost, est_usd=est_usd
    )
    math_proof_card = _render_math_proof_card(payload)
    outcome_and_flow = _render_outcome_map_and_flow_section(idx, entry.task_diffs)
    axis_section = _render_six_axis_section(payload)
    findings_section = _render_findings_section(payload)
    blame_section = (
        _render_blame_waterfall_section(payload.blame) if payload.blame is not None else ""
    )
    prune_section = _render_pruner_section(payload.prune) if payload.prune is not None else ""

    has_tasks = bool(entry.task_diffs)
    default_subtab = "tasks" if has_tasks else "checks"

    active_cls = " active" if is_active else ""
    stopped_flag = "1" if payload.stopped_early or payload.hard_boundary_triggered else "0"
    category_attr = entry.category or state
    savings_pill_cls = "ok" if payload.compute_savings_pct > 0 else "muted"
    usd_note = f" · ~${est_usd:.2f}" if est_usd > 0 else ""

    cls_badge = (
        f'<span class="pill pill-{_classification_pill_class(entry.classification)}">'
        f"{_esc(entry.classification)}</span>"
        if manifest_mode and entry.classification is not None
        else ""
    )
    saved_sub = (
        f" · {payload.compute_savings_pct:.1f}% compute saved"
        if payload.cancelled_tasks > 0
        else ""
    )

    tasks_tab_cls = " active-subtab" if default_subtab == "tasks" else ""
    checks_tab_cls = " active-subtab" if default_subtab == "checks" else ""
    tasks_pane_cls = " active-subpane" if default_subtab == "tasks" else ""
    checks_pane_cls = " active-subpane" if default_subtab == "checks" else ""

    return (
        f'<div class="pr-panel{active_cls}" id="panel-{_esc(entry.name)}" '
        f'data-pr-index="{idx}" data-pr-name="{_esc(entry.name)}" '
        f'data-category="{_esc(category_attr)}" '
        f'data-state="{_esc(state)}" '
        f'data-stopped="{stopped_flag}">'
        '\n  <header class="card pr-header">'
        '\n    <div class="pr-header-top">'
        '\n      <div class="pr-title-wrap">'
        f"\n        {_status_icon_svg(payload)}"
        "\n        <div>"
        f"\n          <h2>{_esc(entry.label)}</h2>"
        f'\n          <p class="pr-subtitle">{_esc(cause_phrase)} · '
        f"{payload.evaluated_tasks}/{payload.total_tasks} tasks checked"
        f"{_esc(saved_sub)}</p>"
        "\n        </div>"
        "\n      </div>"
        '\n      <div class="hero-badges">'
        f'\n        <span class="pill pill-{verdict_cls} pill-lg">{_esc(cause_short)}</span>'
        f"\n        {cls_badge}"
        "\n      </div>"
        "\n    </div>"
        "\n  </header>"
        f"\n  {exec_cards}"
        f"\n  {math_proof_card}"
        '\n  <div class="subtab-bar" role="tablist" aria-label="PR Sections">'
        f'\n    <button type="button" class="subtab-btn{tasks_tab_cls}" '
        f'data-pr-index="{idx}" data-subtab="tasks">Outcome &amp; Trace '
        f'<span class="tab-count">{len(entry.task_diffs)}</span></button>'
        f'\n    <button type="button" class="subtab-btn{checks_tab_cls}" '
        f'data-pr-index="{idx}" data-subtab="checks">Checks &amp; Findings '
        f'<span class="tab-count">{len(payload.findings)}</span></button>'
        "\n  </div>"
        f'\n  <div class="subpane{tasks_pane_cls}" data-pr-index="{idx}" data-subtab="tasks">'
        f"\n    {outcome_and_flow}"
        "\n  </div>"
        f'\n  <div class="subpane{checks_pane_cls}" data-pr-index="{idx}" data-subtab="checks">'
        f"\n    {findings_section}"
        f"\n    {axis_section}"
        f"\n    {blame_section}"
        f"\n    {prune_section}"
        "\n  </div>"
        '\n  <section class="card" aria-label="PR Risk Curve">'
        '\n    <div class="section-head">'
        "\n      <h2>Early-Stop Risk Curve</h2>"
        f'      <span class="pill pill-{savings_pill_cls}">'
        f"        {payload.compute_savings_pct:.1f}% Saved · "
        f"{payload.cancelled_tasks} of {payload.total_tasks} not run{usd_note}"
        "\n      </span>"
        "\n    </div>"
        '\n    <p class="plain-caption">'
        f"When the risk curve crosses the dashed stop line at {payload.threshold:.1f}, "
        "KeelCI halts immediately so the shaded tasks never have to run — keeping "
        f"false alarms &le;{100.0 / payload.threshold:.1f}%."
        "</p>"
        f"\n    {ons_svg}"
        "\n  </section>"
        "\n</div>"
    )


def render_suite_html_dashboard(
    entries: Sequence[SuiteDashboardEntry],
    *,
    title: str = "KeelCI · Evaluation Console",
    baseline_mean_reward: float | None = None,
    baseline_trials: int | None = None,
    tp: int | None = None,
    tn: int | None = None,
    fp: int | None = None,
    fn: int | None = None,
    errors: int | None = None,
    failure_planned_tasks: int | None = None,
    failure_cancelled_tasks: int | None = None,
    total_estimated_usd_saved: float | None = None,
) -> str:
    """Render a high-end dark-first offline HTML5/SVG evaluation console."""
    manifest_mode = any(
        entry.classification is not None or entry.expected is not None for entry in entries
    )

    normalized_traces: list[list[dict[str, float]]] = [
        _normalize_trace_points(entry.payload, entry.traces) for entry in entries
    ]
    resolved_metrics = [_resolve_entry_metrics(entry) for entry in entries]

    calc_tp = sum(1 for e in entries if e.classification == "TP")
    calc_tn = sum(1 for e in entries if e.classification == "TN")
    calc_fp = sum(1 for e in entries if e.classification == "FP")
    calc_fn = sum(1 for e in entries if e.classification == "FN")
    calc_err = sum(
        1
        for e in entries
        if (
            e.classification == "ERR"
            if manifest_mode
            else derive_run_state(e.payload) == "error"
        )
    )
    eff_tp = calc_tp if tp is None else tp
    eff_tn = calc_tn if tn is None else tn
    eff_fp = calc_fp if fp is None else fp
    eff_fn = calc_fn if fn is None else fn
    eff_errors = calc_err if errors is None else errors

    total_planned = sum(e.payload.total_tasks for e in entries)
    total_cancelled = sum(e.payload.cancelled_tasks for e in entries)
    calc_fail_planned = sum(
        e.payload.total_tasks
        for e in entries
        if e.category == "failure" and e.classification != "ERR"
    )
    calc_fail_cancelled = sum(
        e.payload.cancelled_tasks
        for e in entries
        if e.category == "failure" and e.classification != "ERR"
    )
    eff_fail_planned = calc_fail_planned if failure_planned_tasks is None else failure_planned_tasks
    eff_fail_cancelled = (
        calc_fail_cancelled if failure_cancelled_tasks is None else failure_cancelled_tasks
    )
    eff_usd_saved = (
        round(sum(m[2] for m in resolved_metrics), 4)
        if total_estimated_usd_saved is None
        else total_estimated_usd_saved
    )

    colors: list[str] = []
    blocked_idx = 0
    passed_idx = 0
    for entry in entries:
        colors.append(
            _entry_color(entry, blocked_idx, passed_idx, manifest_mode=manifest_mode)
        )
        if _is_dashed_series(entry, manifest_mode=manifest_mode):
            passed_idx += 1
        else:
            blocked_idx += 1

    overlay_svg = _render_overlay_svg(
        entries, normalized_traces, colors, manifest_mode=manifest_mode
    )

    option_parts: list[str] = []
    sidebar_items: list[str] = []
    table_rows: list[str] = []
    legend_pills: list[str] = []
    panel_parts: list[str] = []

    for idx, (entry, pts, color, (d_rew, d_cost, est_usd)) in enumerate(
        zip(entries, normalized_traces, colors, resolved_metrics, strict=True)
    ):
        payload = entry.payload
        state = derive_run_state(payload)
        stopped_flag = "1" if (payload.stopped_early or payload.hard_boundary_triggered) else "0"
        category_attr = entry.category or state
        cause_short, cause_phrase = derive_plain_cause(payload, d_rew=d_rew, d_cost=d_cost)
        verdict_cls = _verdict_pill_class(payload)
        d_rew_s = f"{d_rew * 100:+.1f}%" if d_rew is not None else "n/a"
        d_cost_s = _fmt_signed_usd(d_cost)
        rew_cls = (
            "val-muted"
            if d_rew is None or abs(d_rew) < 0.005
            else ("val-ok" if d_rew > 0 else "val-fail")
        )
        cost_cls = (
            "val-muted"
            if d_cost is None or abs(d_cost) < 0.0005
            else ("val-ok" if d_cost < 0 else "val-fail")
        )
        p_pct = payload.p_value_bound * 100.0
        p_disp = f"&le;{p_pct:.2f}%" if p_pct < 1.0 else f"&le;{p_pct:.1f}%"

        opt_label = (
            f"{entry.label} — {cause_short} "
            f"({payload.evaluated_tasks}/{payload.total_tasks})"
        )
        selected_attr = " selected" if idx == 0 else ""
        option_parts.append(
            f'<option value="{idx}" data-pr-name="{_esc(entry.name)}" '
            f'data-category="{_esc(category_attr)}" data-state="{_esc(state)}" '
            f'data-stopped="{stopped_flag}"{selected_attr}>'
            f"{_esc(opt_label)}</option>"
        )

        nav_active = " active-nav" if idx == 0 else ""
        saved_tag = (
            f'<span class="nav-saved">{payload.compute_savings_pct:.0f}% saved</span>'
            if payload.cancelled_tasks > 0
            else f'<span class="nav-saved">{payload.evaluated_tasks}/{payload.total_tasks}</span>'
        )
        search_blob = f"{entry.label} {entry.name} {cause_short}".lower()
        sidebar_items.append(
            f'<button type="button" class="pr-nav-item{nav_active}" data-pr-index="{idx}" '
            f'data-pr-name="{_esc(entry.name)}" data-search="{_esc(search_blob)}" '
            f'data-category="{_esc(category_attr)}" data-state="{_esc(state)}" '
            f'data-stopped="{stopped_flag}">'
            f'<div class="nav-top">{_status_icon_svg(payload)}'
            f'<span class="nav-title">{_esc(entry.label)}</span></div>'
            f'<div class="nav-bottom">'
            f'<span class="pill pill-{verdict_cls}">{_esc(cause_short)}</span>'
            f"{saved_tag}</div>"
            "</button>"
        )

        row_active = " active-row" if idx == 0 else ""
        if manifest_mode:
            if entry.classification is not None:
                cls_pill = _classification_pill_class(entry.classification)
                cls_badge_html = (
                    f'<span class="pill pill-{cls_pill}">{_esc(entry.classification)}</span>'
                )
            else:
                cls_badge_html = '<span class="pill pill-muted">N/A</span>'
            manifest_cols = (
                f"<td><code>{_esc(entry.primary_axis or 'general')}</code></td>"
                f'<td><span class="pill pill-{verdict_cls}">{_esc(cause_short)}</span></td>'
                f"<td>{cls_badge_html}</td>"
            )
        else:
            manifest_cols = (
                f'<td><span class="pill pill-{verdict_cls}">{_esc(cause_short)}</span></td>'
            )

        table_rows.append(
            f'<tr class="pr-row{row_active}" tabindex="0" data-pr-index="{idx}" '
            f'data-pr-name="{_esc(entry.name)}" data-category="{_esc(category_attr)}" '
            f'data-state="{_esc(state)}" data-stopped="{stopped_flag}">'
            f'<td><span class="pr-name-wrap">{_status_icon_svg(payload)}'
            f"<strong>{_esc(entry.label)}</strong></span></td>"
            f"{manifest_cols}"
            f'<td><code class="{rew_cls}">{_esc(d_rew_s)}</code></td>'
            f'<td><code class="{cost_cls}">{_esc(d_cost_s)}</code></td>'
            f"<td><code>{payload.evaluated_tasks}/{payload.total_tasks}</code></td>"
            f"<td><strong>{payload.compute_savings_pct:.1f}%</strong></td>"
            f'<td class="math-cell"><code>{payload.final_e_dual:.2f} '
            f"({payload.max_e_dual:.2f})</code></td>"
            f'<td class="math-cell"><code>{payload.e_pass_main:.2f}</code></td>'
            f'<td class="math-cell"><code>{payload.e_cost_main:.2f}</code></td>'
            f'<td class="math-cell"><code>{p_disp}</code></td>'
            "</tr>"
        )

        hover_txt = (
            f"{entry.label} · {cause_phrase} · "
            f"{payload.evaluated_tasks}/{payload.total_tasks} tasks "
            f"({payload.compute_savings_pct:.1f}% saved)"
        )
        legend_pills.append(
            f'<button type="button" class="legend-chip" data-pr-index="{idx}" '
            f'data-hover="{_esc(hover_txt)}">'
            f'<span class="swatch" style="background:{color}"></span>'
            f"{_esc(entry.label)}"
            "</button>"
        )

        panel_parts.append(
            _render_pr_panel(
                idx,
                entry,
                pts,
                is_active=(idx == 0),
                manifest_mode=manifest_mode,
                d_rew=d_rew,
                d_cost=d_cost,
                est_usd=est_usd,
            )
        )

    n_passed = sum(1 for e in entries if derive_run_state(e.payload) == "passed")
    n_blocked = sum(
        1 for e in entries if derive_run_state(e.payload) in ("blocked", "hard_boundary")
    )
    n_hb = sum(1 for e in entries if derive_run_state(e.payload) == "hard_boundary")
    overall_sav_pct = (
        100.0 * total_cancelled / total_planned if total_planned > 0 else 0.0
    )

    err_kpi = (
        '<div class="kpi kpi-warn"><span class="kpi-label">Run Errors</span>'
        f'<span class="kpi-val">{eff_errors}</span>'
        '<span class="kpi-sub">Excluded from gate stats</span></div>'
        if eff_errors > 0
        else ""
    )

    if manifest_mode:
        recall_str = (
            f"{eff_tp}/{eff_tp + eff_fn} ({100.0 * eff_tp / (eff_tp + eff_fn):.1f}%)"
            if (eff_tp + eff_fn) > 0
            else "n/a"
        )
        fpr_str = (
            f"{eff_fp}/{eff_fp + eff_tn} ({100.0 * eff_fp / (eff_fp + eff_tn):.1f}%)"
            if (eff_fp + eff_tn) > 0
            else "n/a"
        )
        savings_str = (
            f"{100.0 * eff_fail_cancelled / eff_fail_planned:.1f}%"
            if eff_fail_planned > 0
            else "0.0%"
        )
        baseline_str = (
            f"{baseline_mean_reward * 100:.1f}%"
            + (f" ({baseline_trials} tasks)" if baseline_trials is not None else "")
            if baseline_mean_reward is not None
            else "n/a"
        )
        kpi_html = (
            '<div class="kpi kpi-accent">'
            '  <span class="kpi-label">Baseline Solve Rate</span>'
            f'  <span class="kpi-val">{_esc(baseline_str)}</span>'
            f'  <span class="kpi-sub">{len(entries)} PRs evaluated</span>'
            "</div>"
            '<div class="kpi kpi-ok">'
            '  <span class="kpi-label">Detection Recall</span>'
            f'  <span class="kpi-val">{_esc(recall_str)}</span>'
            '  <span class="kpi-sub">TP / (TP + FN)</span>'
            "</div>"
            '<div class="kpi kpi-ok">'
            '  <span class="kpi-label">False Positive Rate</span>'
            f'  <span class="kpi-val">{_esc(fpr_str)}</span>'
            '  <span class="kpi-sub">Safe PR controls</span>'
            "</div>"
            '<div class="kpi kpi-accent">'
            '  <span class="kpi-label">Failing-PR Saved</span>'
            f'  <span class="kpi-val">{_esc(savings_str)}</span>'
            f'  <span class="kpi-sub">{eff_fail_cancelled}/{eff_fail_planned} skipped</span>'
            "</div>"
            '<div class="kpi kpi-ok">'
            '  <span class="kpi-label">GPU Cost Saved</span>'
            f'  <span class="kpi-val">${eff_usd_saved:.2f}</span>'
            '  <span class="kpi-sub">Early-stopped runs</span>'
            "</div>"
            f"{err_kpi}"
        )
        n_failures = sum(1 for e in entries if e.category == "failure")
        n_benign = sum(1 for e in entries if e.category == "benign")
        n_stopped = sum(
            1 for e in entries if e.payload.stopped_early or e.payload.hard_boundary_triggered
        )
        filter_buttons_html = (
            '<button type="button" class="chip-filter active-btn filter-btn" '
            f'data-filter="all">All <span class="chip-num">{len(entries)}</span></button>'
            '<button type="button" class="chip-filter filter-btn" '
            f'data-filter="failure">Failures <span class="chip-num">{n_failures}</span></button>'
            '<button type="button" class="chip-filter filter-btn" '
            f'data-filter="benign">Safe <span class="chip-num">{n_benign}</span></button>'
            '<button type="button" class="chip-filter filter-btn" '
            f'data-filter="stopped">Stopped Early '
            f'<span class="chip-num">{n_stopped}</span></button>'
        )
        table_head_cols = (
            "<th>Pull Request</th>"
            '<th title="Benchmark failure or safe control category tested">What Was Tested</th>'
            '<th title="Plain-English gate decision">Verdict</th>'
            '<th title="Expected vs. actual classification (TP/TN/FP/FN)">Match</th>'
        )
        overlay_subtitle = (
            "Distinct line colors tell PRs apart · Solid = Failure · Dashed = Safe PR · "
            "Click any PR pill below to focus its curve"
        )
    else:
        baseline_sub = (
            f"Baseline {baseline_mean_reward * 100:.1f}%"
            if baseline_mean_reward is not None
            else f"{total_planned} planned tasks"
        )
        blocked_sub = f"{n_hb} safety rule" if n_hb > 0 else "Early stopped"
        kpi_html = (
            '<div class="kpi kpi-accent">'
            '  <span class="kpi-label">PRs Evaluated</span>'
            f'  <span class="kpi-val">{len(entries)}</span>'
            f'  <span class="kpi-sub">{_esc(baseline_sub)}</span>'
            "</div>"
            '<div class="kpi kpi-ok">'
            '  <span class="kpi-label">Gate Passed</span>'
            f'  <span class="kpi-val">{n_passed}/{len(entries)}</span>'
            '  <span class="kpi-sub">Safe to merge</span>'
            "</div>"
            '<div class="kpi kpi-fail">'
            '  <span class="kpi-label">Blocked (Drift / Safety)</span>'
            f'  <span class="kpi-val">{n_blocked}</span>'
            f'  <span class="kpi-sub">{_esc(blocked_sub)}</span>'
            "</div>"
            '<div class="kpi kpi-accent">'
            '  <span class="kpi-label">Compute Saved</span>'
            f'  <span class="kpi-val">{overall_sav_pct:.1f}%</span>'
            f'  <span class="kpi-sub">{total_cancelled}/{total_planned} skipped</span>'
            "</div>"
            '<div class="kpi kpi-ok">'
            '  <span class="kpi-label">GPU Cost Saved</span>'
            f'  <span class="kpi-val">${eff_usd_saved:.2f}</span>'
            '  <span class="kpi-sub">Early-stopped runs</span>'
            "</div>"
            f"{err_kpi}"
        )
        err_filter_btn = (
            '<button type="button" class="chip-filter filter-btn" '
            f'data-filter="error">Errors <span class="chip-num">{eff_errors}</span></button>'
            if eff_errors > 0
            else ""
        )
        filter_buttons_html = (
            '<button type="button" class="chip-filter active-btn filter-btn" '
            f'data-filter="all">All <span class="chip-num">{len(entries)}</span></button>'
            '<button type="button" class="chip-filter filter-btn" '
            f'data-filter="blocked">Blocked <span class="chip-num">{n_blocked}</span></button>'
            '<button type="button" class="chip-filter filter-btn" '
            f'data-filter="hard_boundary">Safety Rule '
            f'<span class="chip-num">{n_hb}</span></button>'
            '<button type="button" class="chip-filter filter-btn" '
            f'data-filter="passed">Passed <span class="chip-num">{n_passed}</span></button>'
            f"{err_filter_btn}"
        )
        table_head_cols = (
            '<th>Pull Request</th>'
            '<th title="Plain-English gate decision">Verdict</th>'
        )
        overlay_subtitle = (
            "Distinct line colors tell PRs apart · Solid = Blocked · Dashed = Passed · "
            "Click any PR pill below to focus its curve"
        )

    empty_notice = (
        '<section class="card">'
        '<p class="placeholder">No gate reports found for this dashboard.</p>'
        "</section>"
        if not entries
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{_esc(title)}</title>
  <style>
    :root {{
      --bg: #fafafa;
      --bg-glow: radial-gradient(
        ellipse 80% 45% at 50% -10%, rgba(99, 102, 241, 0.08), transparent
      );
      --header-bg: rgba(255, 255, 255, 0.85);
      --card: #ffffff;
      --card-soft: #f4f4f5;
      --text: #09090b;
      --muted: #71717a;
      --border: #e4e4e7;
      --border-soft: #f4f4f5;
      --accent: #6366f1;
      --accent-2: #06b6d4;
      --accent-soft: rgba(99, 102, 241, 0.1);
      --ok: #10b981;
      --ok-bg: rgba(16, 185, 129, 0.12);
      --ok-fg: #047857;
      --warn: #f59e0b;
      --warn-bg: rgba(245, 158, 11, 0.14);
      --warn-fg: #b45309;
      --fail: #f43f5e;
      --fail-bg: rgba(244, 63, 94, 0.12);
      --fail-fg: #be123c;
      --code-bg: #f4f4f5;
      --shadow: 0 1px 2px rgba(9, 9, 11, 0.05), 0 4px 14px rgba(9, 9, 11, 0.03);
      --inset: inset 0 1px 0 rgba(255, 255, 255, 0.7);
      --tile-both-pass: #bbf7d0;
      --tile-both-fail: #94a3b8;
      --tile-cancelled-bg: rgba(245, 158, 11, 0.16);
      --fnode-read-bg: #eff6ff;
      --fnode-read-bd: #3b82f6;
      --fnode-read-fg: #1d4ed8;
      --fnode-edit-bg: #f5f3ff;
      --fnode-edit-bd: #8b5cf6;
      --fnode-edit-fg: #6d28d9;
      --fnode-verify-bg: #ecfdf5;
      --fnode-verify-bd: #10b981;
      --fnode-verify-fg: #047857;
      --fnode-loop-bg: #fffbeb;
      --fnode-loop-bd: #f59e0b;
      --fnode-loop-fg: #b45309;
      --fnode-err-bg: #fff1f2;
      --fnode-err-bd: #f43f5e;
      --fnode-err-fg: #be123c;
      --fnode-tool-bg: #f4f4f5;
      --fnode-tool-bd: #a1a1aa;
      --fnode-tool-fg: #27272a;
    }}
    body[data-theme="dark"] {{
      --bg: #161b26;
      --bg-glow: radial-gradient(
        ellipse 75% 40% at 50% -14%, rgba(99, 102, 241, 0.14), transparent
      );
      --header-bg: rgba(22, 27, 38, 0.88);
      --card: #1e2533;
      --card-soft: #263042;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --border: rgba(148, 163, 184, 0.20);
      --border-soft: rgba(148, 163, 184, 0.11);
      --accent: #818cf8;
      --accent-2: #22d3ee;
      --accent-soft: rgba(129, 140, 248, 0.16);
      --ok: #34d399;
      --ok-bg: rgba(16, 185, 129, 0.16);
      --ok-fg: #6ee7b7;
      --warn: #fbbf24;
      --warn-bg: rgba(245, 158, 11, 0.16);
      --warn-fg: #fcd34d;
      --fail: #fb7185;
      --fail-bg: rgba(244, 63, 94, 0.16);
      --fail-fg: #fda4af;
      --code-bg: rgba(148, 163, 184, 0.13);
      --shadow: 0 6px 22px rgba(9, 13, 22, 0.35);
      --inset: inset 0 1px 0 rgba(255, 255, 255, 0.05);
      --tile-both-pass: #226b48;
      --tile-both-fail: #64748b;
      --tile-cancelled-bg: rgba(245, 158, 11, 0.18);
      --fnode-read-bg: rgba(56, 189, 248, 0.12);
      --fnode-read-bd: #38bdf8;
      --fnode-read-fg: #7dd3fc;
      --fnode-edit-bg: rgba(167, 139, 250, 0.13);
      --fnode-edit-bd: #a78bfa;
      --fnode-edit-fg: #c4b5fd;
      --fnode-verify-bg: rgba(52, 211, 153, 0.13);
      --fnode-verify-bd: #34d399;
      --fnode-verify-fg: #6ee7b7;
      --fnode-loop-bg: rgba(251, 191, 36, 0.14);
      --fnode-loop-bd: #fbbf24;
      --fnode-loop-fg: #fde68a;
      --fnode-err-bg: rgba(244, 63, 94, 0.16);
      --fnode-err-bd: #f43f5e;
      --fnode-err-fg: #fda4af;
      --fnode-tool-bg: rgba(255, 255, 255, 0.06);
      --fnode-tool-bd: #52525b;
      --fnode-tool-fg: #e4e4e7;
    }}
    * {{ box-sizing: border-box; }}
    .sr-only {{
      position: absolute;
      width: 1px;
      height: 1px;
      padding: 0;
      margin: -1px;
      overflow: hidden;
      clip: rect(0, 0, 0, 0);
      white-space: nowrap;
      border: 0;
    }}
    body {{
      margin: 0;
      min-height: 100vh;
      background-color: var(--bg);
      background-image: var(--bg-glow);
      background-repeat: no-repeat;
      color: var(--text);
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-variant-numeric: tabular-nums;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }}
    code {{
      background: var(--code-bg);
      padding: 2px 6px;
      border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
      font-size: 0.83em;
    }}
    /* Frosted Glass Top Navigation */
    .topbar {{
      position: sticky;
      top: 0;
      z-index: 60;
      background: var(--header-bg);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      border-bottom: 1px solid var(--border);
    }}
    .topbar-inner {{
      max-width: 1420px;
      margin: 0 auto;
      padding: 0 22px;
      min-height: 60px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 11px;
    }}
    .brand h1 {{
      margin: 0;
      font-size: 0.98rem;
      font-weight: 700;
      letter-spacing: -0.015em;
    }}
    .top-tabs {{
      display: flex;
      align-items: center;
      gap: 4px;
      background: var(--card-soft);
      padding: 4px;
      border-radius: 10px;
      border: 1px solid var(--border);
    }}
    .top-tab {{
      background: transparent;
      border: none;
      color: var(--muted);
      padding: 6px 13px;
      border-radius: 7px;
      font-size: 0.83rem;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: all 0.14s ease;
    }}
    .top-tab:hover {{ color: var(--text); }}
    .top-tab.active-tab {{
      background: var(--card);
      color: var(--text);
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.2);
    }}
    .top-actions {{
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .btn {{
      padding: 6px 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--text);
      font-size: 0.81rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.14s ease;
    }}
    .btn:hover {{ border-color: var(--accent); }}
    .btn.active-btn {{
      background: var(--accent);
      border-color: var(--accent);
      color: #ffffff;
    }}
    .status-ico {{ flex-shrink: 0; vertical-align: middle; }}
    .ico-ok {{ color: var(--ok); }}
    .ico-fail {{ color: var(--fail); }}
    .ico-warn {{ color: var(--warn); }}
    /* Main Workspace Shell */
    .shell {{
      max-width: 1420px;
      margin: 0 auto;
      padding: 22px;
    }}
    .workspace {{
      display: grid;
      grid-template-columns: 304px minmax(0, 1fr);
      gap: 22px;
      align-items: start;
    }}
    @media (max-width: 980px) {{
      .workspace {{ grid-template-columns: 1fr; }}
    }}
    /* Left Sidebar PR Rail */
    .sidebar {{
      position: sticky;
      top: 80px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      box-shadow: var(--shadow), var(--inset);
      overflow: hidden;
      display: flex;
      flex-direction: column;
      max-height: calc(100vh - 102px);
    }}
    .sidebar-head {{
      padding: 14px;
      border-bottom: 1px solid var(--border);
      display: grid;
      gap: 10px;
    }}
    .mini-stats {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 0.77rem;
      color: var(--muted);
      font-weight: 600;
    }}
    .mini-stats .stat-ok {{ color: var(--ok-fg); }}
    .mini-stats .stat-fail {{ color: var(--fail-fg); }}
    .search-wrap {{
      position: relative;
      display: flex;
      align-items: center;
    }}
    #pr-search {{
      width: 100%;
      padding: 8px 30px 8px 11px;
      border-radius: 9px;
      border: 1px solid var(--border);
      background: var(--card-soft);
      color: var(--text);
      font-size: 0.82rem;
      outline: none;
      transition: border-color 0.14s ease;
    }}
    #pr-search:focus {{ border-color: var(--accent); }}
    .kbd-hint {{
      position: absolute;
      right: 8px;
      font-size: 0.7rem;
      color: var(--muted);
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 0 5px;
      pointer-events: none;
    }}
    .sidebar-filters {{
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
    }}
    .chip-filter {{
      padding: 3px 9px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: transparent;
      color: var(--muted);
      font-size: 0.73rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.12s ease;
    }}
    .chip-filter:hover {{ color: var(--text); border-color: var(--muted); }}
    .chip-filter.active-btn {{
      background: var(--accent-soft);
      border-color: var(--accent);
      color: var(--accent);
    }}
    .chip-num {{
      margin-left: 3px;
      opacity: 0.78;
      font-weight: 700;
    }}
    .legend-num {{
      color: var(--text);
      margin-left: 3px;
      font-weight: 700;
    }}
    .pr-nav-list {{
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      padding: 6px;
      gap: 3px;
    }}
    .pr-nav-item {{
      width: 100%;
      text-align: left;
      background: transparent;
      border: 1px solid transparent;
      border-radius: 9px;
      padding: 9px 10px;
      cursor: pointer;
      color: var(--text);
      display: grid;
      gap: 5px;
      transition: background 0.12s ease, border-color 0.12s ease;
    }}
    .pr-nav-item:hover {{ background: var(--card-soft); }}
    .pr-nav-item.active-nav {{
      background: var(--accent-soft);
      border-color: rgba(129, 140, 248, 0.35);
    }}
    .pr-nav-item.hidden-item {{ display: none; }}
    .nav-top {{
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .nav-title {{
      font-size: 0.83rem;
      font-weight: 600;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .nav-bottom {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding-left: 24px;
      gap: 6px;
    }}
    .nav-saved {{
      font-size: 0.74rem;
      color: var(--muted);
      font-weight: 600;
    }}
    /* Cards & Right Stage */
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px 22px;
      box-shadow: var(--shadow), var(--inset);
    }}
    .pr-panel {{ display: none; gap: 18px; }}
    .pr-panel.active {{ display: grid; }}
    .pr-header-top {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
    }}
    .pr-title-wrap {{
      display: flex;
      align-items: center;
      gap: 13px;
    }}
    .pr-title-wrap .status-ico {{ width: 24px; height: 24px; }}
    .pr-header h2 {{ margin: 0; font-size: 1.22rem; letter-spacing: -0.02em; }}
    .pr-subtitle {{ margin: 2px 0 0 0; font-size: 0.86rem; color: var(--muted); }}
    .hero-badges {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
    .stop-banner {{
      margin-top: 10px;
      padding: 9px 12px;
      border-radius: 8px;
      background: var(--fail-bg);
      color: var(--fail-fg);
      font-size: 0.84rem;
    }}
    /* Executive 3-Card Row */
    .exec-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
      gap: 14px;
    }}
    .exec-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px 18px;
      box-shadow: var(--shadow), var(--inset);
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .exec-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }}
    .exec-q {{ font-size: 0.77rem; font-weight: 600; color: var(--muted); }}
    .exec-main {{ font-size: 0.98rem; font-weight: 700; letter-spacing: -0.01em; }}
    .exec-sub {{ font-size: 0.82rem; color: var(--muted); }}
    .bar-group {{ display: grid; gap: 7px; margin-top: 2px; }}
    .bar-row {{
      display: grid;
      grid-template-columns: 70px 1fr 58px;
      align-items: center;
      gap: 8px;
      font-size: 0.78rem;
      color: var(--muted);
    }}
    .math-bar-row {{ grid-template-columns: 175px 1fr 54px; }}
    .bar-track {{
      height: 7px;
      border-radius: 999px;
      background: var(--code-bg);
      overflow: hidden;
    }}
    .bar-fill {{ height: 100%; border-radius: 999px; }}
    .bar-base {{ background: #71717a; }}
    .bar-ok {{ background: var(--ok); }}
    .bar-fail {{ background: var(--fail); }}
    .bar-indigo {{ background: #818cf8; }}
    .bar-amber {{ background: #fbbf24; }}
    .bar-cyan {{ background: #22d3ee; }}
    .progress-split {{
      height: 7px;
      border-radius: 999px;
      overflow: hidden;
      display: flex;
      background: var(--code-bg);
      margin-top: auto;
    }}
    .split-eval {{ background: var(--accent); }}
    .split-saved {{ background: #f59e0b; }}
    /* Statistical Proof Card (Math Details) */
    .math-proof-card {{
      border-color: rgba(129, 140, 248, 0.35);
      background: linear-gradient(180deg, rgba(99, 102, 241, 0.06), var(--card));
    }}
    .formula-box {{
      padding: 10px 12px;
      border-radius: 9px;
      background: var(--card-soft);
      border: 1px solid var(--border);
      margin-bottom: 12px;
      overflow-x: auto;
    }}
    .math-bars {{ display: grid; gap: 8px; margin-bottom: 14px; }}
    .math-meta-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 10px;
      padding-top: 12px;
      border-top: 1px solid var(--border);
      font-size: 0.8rem;
    }}
    .math-meta-grid div {{ display: flex; flex-direction: column; gap: 3px; }}
    .math-meta-grid span {{ color: var(--muted); font-size: 0.74rem; text-transform: uppercase; }}
    .math-stop-note {{
      margin-top: 10px;
      font-size: 0.8rem;
      color: var(--muted);
    }}
    /* Inner Sub-Tabs */
    .subtab-bar {{
      display: flex;
      align-items: center;
      gap: 6px;
      border-bottom: 1px solid var(--border);
    }}
    .subtab-btn {{
      background: transparent;
      border: none;
      border-bottom: 2px solid transparent;
      color: var(--muted);
      padding: 8px 12px 10px 12px;
      font-size: 0.85rem;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: color 0.14s ease, border-color 0.14s ease;
    }}
    .subtab-btn:hover {{ color: var(--text); }}
    .subtab-btn.active-subtab {{
      color: var(--text);
      border-bottom-color: var(--accent);
    }}
    .tab-count {{
      background: var(--code-bg);
      color: var(--muted);
      border-radius: 999px;
      padding: 1px 7px;
      font-size: 0.72rem;
      font-weight: 700;
    }}
    .subpane {{ display: none; gap: 16px; }}
    .subpane.active-subpane {{ display: grid; }}
    .empty-tab-box {{
      background: var(--card);
      border: 1px dashed var(--border);
      border-radius: 12px;
      padding: 28px;
      text-align: center;
      color: var(--muted);
      font-size: 0.88rem;
    }}
    /* Pills */
    .pill {{
      display: inline-block;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 0.73rem;
      font-weight: 700;
      letter-spacing: 0.01em;
      white-space: nowrap;
    }}
    .pill-lg {{ padding: 5px 13px; font-size: 0.8rem; }}
    .pill-ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
    .pill-warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
    .pill-fail {{ background: var(--fail-bg); color: var(--fail-fg); }}
    .pill-muted {{ background: var(--code-bg); color: var(--muted); }}
    /* Outcome Map & Execution Trace Diff */
    .section-head {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 12px;
    }}
    .section-head h2 {{ margin: 0; font-size: 1.04rem; letter-spacing: -0.01em; }}
    .muted {{ color: var(--muted); font-size: 0.82rem; }}
    .plain-caption {{ margin: 0 0 12px 0; font-size: 0.84rem; color: var(--muted); }}
    .flip-legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 0.79rem;
      color: var(--muted);
      margin-bottom: 10px;
    }}
    .flip-swatch {{
      display: inline-block;
      width: 11px;
      height: 11px;
      border-radius: 3px;
      margin-right: 5px;
      vertical-align: middle;
    }}
    .tile-readout {{
      padding: 8px 11px;
      border-radius: 8px;
      background: var(--card-soft);
      border: 1px solid var(--border);
      font-size: 0.79rem;
      color: var(--muted);
      margin-bottom: 12px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }}
    .flip-grid {{
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
    }}
    .flip-tile {{
      width: 13px;
      height: 13px;
      border-radius: 3px;
      border: 1px solid transparent;
      padding: 0;
      display: inline-block;
      transition: transform 0.12s ease, outline-color 0.12s ease;
    }}
    .tile-improved {{ background: #10b981; }}
    .tile-regressed {{ background: #f43f5e; }}
    .tile-tie_pass {{ background: var(--tile-both-pass); }}
    .tile-tie_fail {{ background: var(--tile-both-fail); }}
    .tile-cancelled {{
      background: var(--tile-cancelled-bg);
      border-color: rgba(245, 158, 11, 0.55);
      border-style: dashed;
    }}
    .tile-unknown {{ background: var(--tile-both-fail); }}
    .tile-hv {{ background: #e11d48; box-shadow: 0 0 0 2px rgba(244, 63, 94, 0.45); }}
    .tile-clickable {{ cursor: pointer; }}
    .tile-clickable:hover {{ transform: scale(1.32); }}
    .active-tile {{ outline: 2px solid var(--accent-2); outline-offset: 1px; }}
    .flow-box {{
      margin-top: 20px;
      padding-top: 18px;
      border-top: 1px solid var(--border);
      border-radius: 10px;
      transition: box-shadow 0.25s ease;
    }}
    .flow-box.flow-pulse {{
      outline: 2px solid rgba(129, 140, 248, 0.55);
      outline-offset: 6px;
    }}
    .flow-toolbar {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 10px;
    }}
    .flow-toolbar h3 {{ margin: 0; font-size: 0.98rem; letter-spacing: -0.01em; }}
    .flow-select {{
      min-width: 260px;
      max-width: 440px;
      padding: 7px 10px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--card-soft);
      color: var(--text);
      font-size: 0.81rem;
      font-weight: 600;
    }}
    .flow-legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 0.77rem;
      color: var(--muted);
      margin-bottom: 10px;
    }}
    .dot {{
      display: inline-block;
      width: 9px;
      height: 9px;
      border-radius: 999px;
      margin-right: 5px;
    }}
    .dot-read {{ background: #38bdf8; }}
    .dot-edit {{ background: #a78bfa; }}
    .dot-verify {{ background: #34d399; }}
    .dot-loop {{ background: #fbbf24; }}
    .dot-err {{ background: #f43f5e; }}
    .flow-pane, .flow-cancelled-pane {{ display: none; }}
    .flow-pane.active-flow, .flow-cancelled-pane.active-flow {{ display: block; }}
    .cancelled-notice {{
      padding: 14px 16px;
      border-radius: 10px;
      border: 1px dashed rgba(245, 158, 11, 0.55);
      background: var(--warn-bg);
      color: var(--warn-fg);
      font-size: 0.85rem;
      font-weight: 600;
    }}
    .flow-meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
      font-size: 0.82rem;
      color: var(--muted);
      margin-bottom: 10px;
    }}
    .flow-scroll {{
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 10px;
      background: var(--card-soft);
      padding: 10px;
    }}
    .flow-svg {{ width: 100%; min-width: 700px; height: auto; display: block; }}
    .flow-lane-label {{ fill: var(--text); font-size: 11px; font-weight: 700; }}
    .flow-node-txt {{ font-size: 11px; font-weight: 700; }}
    .flow-node-muted {{ fill: var(--muted); font-size: 11px; font-weight: 600; }}
    .flow-start-bg {{ fill: var(--code-bg); stroke: var(--border); }}
    .flow-empty-bg {{ fill: var(--card); stroke: var(--border); }}
    .flow-edge {{ stroke: var(--muted); stroke-width: 1.5; stroke-opacity: 0.7; }}
    .flow-arrow {{ fill: var(--muted); }}
    .fnode-read {{ fill: var(--fnode-read-bg); stroke: var(--fnode-read-bd); }}
    .ftxt-read {{ fill: var(--fnode-read-fg); }}
    .fnode-edit {{ fill: var(--fnode-edit-bg); stroke: var(--fnode-edit-bd); }}
    .ftxt-edit {{ fill: var(--fnode-edit-fg); }}
    .fnode-verify {{ fill: var(--fnode-verify-bg); stroke: var(--fnode-verify-bd); }}
    .ftxt-verify {{ fill: var(--fnode-verify-fg); }}
    .fnode-loop {{ fill: var(--fnode-loop-bg); stroke: var(--fnode-loop-bd); }}
    .ftxt-loop {{ fill: var(--fnode-loop-fg); }}
    .fnode-error {{ fill: var(--fnode-err-bg); stroke: var(--fnode-err-bd); }}
    .ftxt-error {{ fill: var(--fnode-err-fg); }}
    .fnode-tool {{ fill: var(--fnode-tool-bg); stroke: var(--fnode-tool-bd); }}
    .ftxt-tool {{ fill: var(--fnode-tool-fg); }}
    .fout-ok {{ fill: var(--ok-bg); stroke: var(--ok); }}
    .fout-txt-ok {{ fill: var(--ok-fg); }}
    .fout-fail {{ fill: var(--fail-bg); stroke: var(--fail); }}
    .fout-txt-fail {{ fill: var(--fail-fg); }}
    .fout-muted {{ fill: var(--code-bg); stroke: var(--border); }}
    .fout-txt-muted {{ fill: var(--muted); }}
    /* Charts & Overview Table */
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }}
    .kpi {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px 18px;
      display: flex;
      flex-direction: column;
      gap: 4px;
      box-shadow: var(--shadow), var(--inset);
    }}
    .kpi-ok {{ border-top: 2px solid var(--ok); }}
    .kpi-accent {{ border-top: 2px solid var(--accent); }}
    .kpi-fail {{ border-top: 2px solid var(--fail); }}
    .kpi-warn {{ border-top: 2px solid var(--warn); }}
    .kpi-label {{
      font-size: 0.73rem;
      color: var(--muted);
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    .kpi-val {{ font-size: 1.42rem; font-weight: 800; letter-spacing: -0.025em; }}
    .kpi-sub {{ font-size: 0.78rem; color: var(--muted); }}
    .table-wrap {{ overflow-x: auto; }}
    .suite-table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
    .suite-table th, .suite-table td {{
      text-align: left;
      padding: 11px 12px;
      border-bottom: 1px solid var(--border-soft);
      white-space: nowrap;
    }}
    .suite-table th {{
      color: var(--muted);
      font-size: 0.73rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      background: var(--card-soft);
    }}
    .pr-row {{ cursor: pointer; transition: background 0.12s ease; }}
    .pr-row:hover {{ background: var(--card-soft); }}
    .pr-row.active-row {{ background: var(--accent-soft); }}
    .pr-row.hidden-row {{ display: none; }}
    .pr-name-wrap {{ display: inline-flex; align-items: center; gap: 8px; }}
    .val-ok {{ color: var(--ok-fg); background: var(--ok-bg); font-weight: 700; }}
    .val-fail {{ color: var(--fail-fg); background: var(--fail-bg); font-weight: 700; }}
    .val-muted {{ color: var(--muted); }}
    .swatch {{
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 999px;
      margin-right: 8px;
      vertical-align: middle;
    }}
    .chart-svg {{ width: 100%; height: auto; display: block; }}
    .svg-grid {{ stroke: var(--border-soft); stroke-width: 1; }}
    .svg-axis {{ stroke: var(--muted); stroke-width: 1.3; stroke-opacity: 0.6; }}
    .svg-tick {{ fill: var(--muted); font-size: 11px; }}
    .svg-axis-title {{ fill: var(--muted); font-size: 11.5px; font-weight: 600; }}
    .svg-thresh-label {{ fill: var(--fail); font-size: 11px; font-weight: 700; }}
    .svg-zone-label {{ fill: var(--warn); font-size: 12px; font-weight: 700; }}
    .svg-callout-txt {{ font-size: 11px; font-weight: 700; }}
    .svg-bar-val {{ fill: var(--text); font-size: 11px; font-weight: 700; }}
    .legend-chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
    .legend-chip {{
      border: 1px solid var(--border);
      background: var(--card-soft);
      color: var(--text);
      border-radius: 999px;
      padding: 4px 11px;
      font-size: 0.79rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.14s ease;
    }}
    .legend-chip:hover {{ border-color: var(--accent); background: var(--accent-soft); }}
    .legend-chip.active-chip {{
      border-color: var(--accent);
      background: var(--accent-soft);
      color: var(--accent);
    }}
    .overlay-series {{ cursor: pointer; transition: opacity 0.16s ease; }}
    .overlay-series.dimmed-series {{ opacity: 0.14; }}
    .overlay-series.focused-series polyline {{ stroke-width: 4 !important; }}
    .hover-readout {{
      padding: 8px 12px;
      border-radius: 8px;
      background: var(--card-soft);
      border: 1px solid var(--border);
      font-size: 0.82rem;
      color: var(--muted);
      margin-bottom: 12px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }}
    .axis-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 12px;
    }}
    .axis-card {{
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 13px;
      background: var(--card-soft);
    }}
    .axis-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 6px;
    }}
    .axis-name {{ font-weight: 700; font-size: 0.89rem; }}
    .axis-row {{ font-size: 0.81rem; color: var(--muted); margin: 2px 0; }}
    .axis-delta {{ font-size: 0.83rem; margin-top: 6px; font-weight: 600; }}
    .findings-list {{
      margin: 0;
      padding-left: 18px;
      display: grid;
      gap: 6px;
      font-size: 0.85rem;
    }}
    .bucket-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }}
    .bucket-box {{
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      gap: 4px;
      background: var(--card-soft);
    }}
    .meters-row {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 14px;
      margin-bottom: 12px;
    }}
    .meter-box {{ border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }}
    .meter-label {{ font-size: 0.86rem; margin-bottom: 6px; }}
    .meter-svg {{ width: 100%; max-width: 320px; height: 24px; display: block; }}
    .gate-table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
    .gate-table th, .gate-table td {{
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid var(--border-soft);
    }}
    .meta-line {{ margin: 6px 0; font-size: 0.86rem; }}
    .alert-danger {{
      margin: 8px 0;
      padding: 10px 12px;
      border-radius: 8px;
      background: var(--fail-bg);
      color: var(--fail-fg);
      font-size: 0.86rem;
    }}
    .placeholder {{ color: var(--muted); font-size: 0.88rem; margin: 6px 0 0 0; }}
    .failure-list {{ margin: 10px 0 0 18px; color: var(--fail-fg); font-size: 0.85rem; }}
    .view-hidden {{ display: none !important; }}
    .math-only, .math-cell {{ display: none; }}
    body.show-math .math-only {{ display: block; }}
    body.show-math .math-cell {{ display: table-cell; }}
  </style>
</head>
<body data-theme="dark">
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        {_BRAND_LOGO_SVG}
        <h1>{_esc(title)}</h1>
      </div>
      <nav class="top-tabs" aria-label="Dashboard Views">
        <button type="button" class="top-tab active-tab" id="btn-view-detail">
          PR Checks <span class="tab-count">{len(entries)}</span>
        </button>
        <button type="button" class="top-tab" id="btn-view-table">Overview</button>
        <button type="button" class="top-tab" id="btn-view-overlay">All Curves</button>
      </nav>
      <div class="top-actions">
        <button type="button" class="btn" id="btn-toggle-math" aria-pressed="false">
          Math Details
        </button>
        <button type="button" class="btn" id="btn-toggle-theme" aria-pressed="true">
          Light Mode
        </button>
      </div>
    </div>
  </header>

  <main class="shell">
    <!-- View 1: 2-Pane PR Checks Workspace -->
    <div class="workspace" id="detail-section">
      <aside class="sidebar" aria-label="Pull Requests Sidebar">
        <div class="sidebar-head">
          <div class="mini-stats">
            <span class="stat-ok">{n_passed} Passed</span>
            <span class="stat-fail">{n_blocked} Blocked</span>
            <span>${eff_usd_saved:.2f} Saved</span>
          </div>
          <div class="search-wrap">
            <input type="search" id="pr-search" placeholder="Search PRs or causes..."
                   aria-label="Search PRs" />
            <span class="kbd-hint">/</span>
          </div>
          <select id="pr-select" class="sr-only" aria-label="Select Pull Request">
            {"".join(option_parts)}
          </select>
          <div class="sidebar-filters" role="group" aria-label="Filter PRs">
            {filter_buttons_html}
          </div>
        </div>
        <div class="pr-nav-list">
          {"".join(sidebar_items)}
        </div>
      </aside>

      <section class="pr-stage">
        {empty_notice}
        {"".join(panel_parts)}
      </section>
    </div>

    <!-- View 2: Separated Overview & KPIs -->
    <div class="view-hidden" id="table-section">
      <section class="kpi-grid" aria-label="Suite Key Performance Indicators">
        {kpi_html}
      </section>
      <section class="card" aria-label="All PRs Summary Table">
        <div class="section-head">
          <h2>Evaluation Overview</h2>
          <span class="muted">Click any row to inspect its outcome map and execution trace</span>
        </div>
        <div class="table-wrap">
          <table class="suite-table">
            <thead>
              <tr>
                {table_head_cols}
                <th title="Difference in task solve rate vs. baseline">Accuracy Change</th>
                <th title="Difference in average cost per task vs. baseline">Cost Change</th>
                <th title="Tasks evaluated out of total benchmark tasks">Tasks Run</th>
                <th title="Percentage of benchmark tasks skipped by stopping early">
                  Compute Saved
                </th>
                <th class="math-cell"
                    title="Combined risk E_dual (final and peak). Stops at configured threshold.">
                  Risk Score (Peak)
                </th>
                <th class="math-cell"
                    title="Evidence of accuracy drop (E_pass). Starts at 1.0; higher = worse.">
                  Accuracy Score
                </th>
                <th class="math-cell"
                    title="Evidence of cost spike (E_cost). Starts at 1.0; higher = costlier.">
                  Cost Score
                </th>
                <th class="math-cell"
                    title="Upper bound on false-alarm chance (p_bound = 1 / Peak Risk)">
                  False-Alarm Risk
                </th>
              </tr>
            </thead>
            <tbody>
              {"".join(table_rows)}
            </tbody>
          </table>
        </div>
      </section>
    </div>

    <!-- View 3: Shared All-Curves Overlay -->
    <section class="card view-hidden" id="overlay-section" aria-label="All PRs ONS Wealth Overlay">
      <div class="section-head">
        <h2>All PRs Risk Curves</h2>
        <span class="muted">{_esc(overlay_subtitle)}</span>
      </div>
      <div class="hover-readout" id="overlay-readout">
        <span id="overlay-readout-text">
          Click any PR pill or curve to isolate it · hover to preview summary.
        </span>
        <button type="button" class="btn view-hidden" id="btn-overlay-open">
          Open PR Details &rarr;
        </button>
      </div>
      <div class="legend-chips">
        <button type="button" class="legend-chip active-chip" id="btn-overlay-all">
          All PRs
        </button>
        {"".join(legend_pills)}
      </div>
      {overlay_svg}
    </section>
  </main>

  <script>
    (function () {{
      var selectEl = document.getElementById("pr-select");
      var searchEl = document.getElementById("pr-search");
      var viewDetailBtn = document.getElementById("btn-view-detail");
      var viewTableBtn = document.getElementById("btn-view-table");
      var viewOverlayBtn = document.getElementById("btn-view-overlay");
      var mathBtn = document.getElementById("btn-toggle-math");
      var themeBtn = document.getElementById("btn-toggle-theme");
      var detailSection = document.getElementById("detail-section");
      var tableSection = document.getElementById("table-section");
      var overlaySection = document.getElementById("overlay-section");
      var overlayReadoutText = document.getElementById("overlay-readout-text");
      var overlayAllBtn = document.getElementById("btn-overlay-all");
      var overlayOpenBtn = document.getElementById("btn-overlay-open");
      var panels = Array.prototype.slice.call(document.querySelectorAll(".pr-panel"));
      var navItems = Array.prototype.slice.call(document.querySelectorAll(".pr-nav-item"));
      var rows = Array.prototype.slice.call(document.querySelectorAll(".pr-row"));
      var filterBtns = Array.prototype.slice.call(document.querySelectorAll(".filter-btn"));
      var legendChips = Array.prototype.slice.call(
        document.querySelectorAll(".legend-chip[data-pr-index]")
      );
      var overlaySeries = Array.prototype.slice.call(document.querySelectorAll(".overlay-series"));
      var focusedOverlayIdx = -1;

      if (mathBtn) {{
        mathBtn.addEventListener("click", function () {{
          var on = document.body.classList.toggle("show-math");
          mathBtn.classList.toggle("active-btn", on);
          mathBtn.setAttribute("aria-pressed", on ? "true" : "false");
        }});
      }}

      if (themeBtn) {{
        themeBtn.addEventListener("click", function () {{
          var isDark = document.body.getAttribute("data-theme") === "dark";
          if (isDark) {{
            document.body.removeAttribute("data-theme");
            themeBtn.textContent = "Dark Mode";
            themeBtn.setAttribute("aria-pressed", "false");
          }} else {{
            document.body.setAttribute("data-theme", "dark");
            themeBtn.textContent = "Light Mode";
            themeBtn.setAttribute("aria-pressed", "true");
          }}
        }});
      }}

      function setView(mode) {{
        detailSection.classList.toggle("view-hidden", mode !== "detail");
        tableSection.classList.toggle("view-hidden", mode !== "table");
        overlaySection.classList.toggle("view-hidden", mode !== "overlay");
        viewDetailBtn.classList.toggle("active-tab", mode === "detail");
        viewTableBtn.classList.toggle("active-tab", mode === "table");
        viewOverlayBtn.classList.toggle("active-tab", mode === "overlay");
      }}

      viewDetailBtn.addEventListener("click", function () {{ setView("detail"); }});
      viewTableBtn.addEventListener("click", function () {{ setView("table"); }});
      viewOverlayBtn.addEventListener("click", function () {{ setView("overlay"); }});

      if (!panels.length || !selectEl) {{
        return;
      }}

      var currentIdx = 0;
      var activeFilter = "all";
      var activeQuery = "";

      function visibleIndices() {{
        var out = [];
        for (var i = 0; i < navItems.length; i++) {{
          if (!navItems[i].classList.contains("hidden-item")) {{
            out.push(i);
          }}
        }}
        return out.length ? out : panels.map(function (_, idx) {{ return idx; }});
      }}

      function selectPR(idx, updateHash) {{
        if (!(idx >= 0 && idx < panels.length)) {{
          return;
        }}
        currentIdx = idx;
        selectEl.value = String(idx);
        for (var i = 0; i < panels.length; i++) {{
          panels[i].classList.toggle("active", i === idx);
        }}
        for (var j = 0; j < navItems.length; j++) {{
          navItems[j].classList.toggle("active-nav", j === idx);
        }}
        for (var r = 0; r < rows.length; r++) {{
          rows[r].classList.toggle("active-row", r === idx);
        }}
        setView("detail");
        if (updateHash) {{
          var prName = panels[idx].getAttribute("data-pr-name");
          if (prName && window.history && window.history.replaceState) {{
            try {{
              window.history.replaceState(null, "", "#" + encodeURIComponent(prName));
            }} catch (_) {{}}
          }}
        }}
      }}

      function stepPR(delta) {{
        var vis = visibleIndices();
        var pos = vis.indexOf(currentIdx);
        var nextPos = pos === -1 ? 0 : (pos + delta + vis.length) % vis.length;
        selectPR(vis[nextPos], true);
      }}

      function matchesItem(el, filterName, query) {{
        var cat = el.getAttribute("data-category");
        var state = el.getAttribute("data-state");
        var stopped = el.getAttribute("data-stopped") === "1";
        var text = el.getAttribute("data-search") || "";
        var okFilter =
          filterName === "all" ||
          ((filterName === "failure" || filterName === "benign") && cat === filterName) ||
          (filterName === "stopped" && stopped) ||
          (filterName === "blocked" && (state === "blocked" || state === "hard_boundary")) ||
          (filterName === "hard_boundary" && state === "hard_boundary") ||
          (filterName === "passed" && state === "passed") ||
          (filterName === "error" && state === "error");
        var okQuery = !query || text.indexOf(query) !== -1;
        return okFilter && okQuery;
      }}

      function refreshFilters() {{
        for (var i = 0; i < filterBtns.length; i++) {{
          filterBtns[i].classList.toggle(
            "active-btn",
            filterBtns[i].getAttribute("data-filter") === activeFilter
          );
        }}
        var firstVisible = -1;
        for (var j = 0; j < navItems.length; j++) {{
          var show = matchesItem(navItems[j], activeFilter, activeQuery);
          navItems[j].classList.toggle("hidden-item", !show);
          if (rows[j]) {{
            rows[j].classList.toggle("hidden-row", !show);
          }}
          if (selectEl.options[j]) {{
            selectEl.options[j].hidden = !show;
            selectEl.options[j].disabled = !show;
          }}
          if (show && firstVisible === -1) {{
            firstVisible = j;
          }}
        }}
        if (
          navItems[currentIdx] &&
          navItems[currentIdx].classList.contains("hidden-item") &&
          firstVisible !== -1
        ) {{
          selectPR(firstVisible, true);
        }}
      }}

      function selectFlow(prIdx, flowIdx, scrollIntoView) {{
        var panel = panels[prIdx];
        if (!panel || flowIdx !== flowIdx) return;
        var panes = panel.querySelectorAll(".flow-pane");
        var cancelPane = panel.querySelector(".flow-cancelled-pane");
        var tiles = panel.querySelectorAll(".tile-clickable");
        var fSel = panel.querySelector(".flow-select");
        var fBox = panel.querySelector(".flow-box");
        if (!panes.length) return;
        var bounded = ((flowIdx % panes.length) + panes.length) % panes.length;
        if (cancelPane) {{
          cancelPane.classList.remove("active-flow");
        }}
        for (var i = 0; i < panes.length; i++) {{
          panes[i].classList.toggle(
            "active-flow",
            panes[i].getAttribute("data-flow-index") === String(bounded)
          );
        }}
        for (var k = 0; k < tiles.length; k++) {{
          tiles[k].classList.toggle(
            "active-tile",
            tiles[k].getAttribute("data-flow-index") === String(bounded)
          );
        }}
        if (fSel) {{
          fSel.value = String(bounded);
        }}
        if (scrollIntoView && fBox) {{
          try {{
            fBox.scrollIntoView({{ behavior: "smooth", block: "nearest" }});
          }} catch (_) {{}}
          fBox.classList.add("flow-pulse");
          window.setTimeout(function () {{
            fBox.classList.remove("flow-pulse");
          }}, 650);
        }}
      }}

      function selectCancelledTile(prIdx, tile) {{
        var panel = panels[prIdx];
        if (!panel || !tile) return;
        var panes = panel.querySelectorAll(".flow-pane");
        var cancelPane = panel.querySelector(".flow-cancelled-pane");
        var tiles = panel.querySelectorAll(".tile-clickable");
        var fBox = panel.querySelector(".flow-box");
        for (var i = 0; i < panes.length; i++) {{
          panes[i].classList.remove("active-flow");
        }}
        for (var k = 0; k < tiles.length; k++) {{
          tiles[k].classList.toggle("active-tile", tiles[k] === tile);
        }}
        if (cancelPane) {{
          var tidEl = cancelPane.querySelector(".cancelled-task-id");
          var rewEl = cancelPane.querySelector(".cancelled-base-rew");
          var costEl = cancelPane.querySelector(".cancelled-base-cost");
          var pIdx = tile.getAttribute("data-pair-idx") || "";
          var tid = tile.getAttribute("data-task-id") || "";
          if (tidEl) tidEl.textContent = (pIdx ? "#" + pIdx + " " : "") + tid;
          if (rewEl) rewEl.textContent = tile.getAttribute("data-base-reward") || "n/a";
          if (costEl) costEl.textContent = tile.getAttribute("data-base-cost") || "n/a";
          cancelPane.classList.add("active-flow");
        }}
        if (fBox) {{
          try {{
            fBox.scrollIntoView({{ behavior: "smooth", block: "nearest" }});
          }} catch (_) {{}}
          fBox.classList.add("flow-pulse");
          window.setTimeout(function () {{
            fBox.classList.remove("flow-pulse");
          }}, 650);
        }}
      }}

      panels.forEach(function (panel, prIdx) {{
        var subBtns = panel.querySelectorAll(".subtab-btn");
        var subPanes = panel.querySelectorAll(".subpane");
        for (var s = 0; s < subBtns.length; s++) {{
          (function (btn) {{
            btn.addEventListener("click", function () {{
              var target = btn.getAttribute("data-subtab");
              for (var a = 0; a < subBtns.length; a++) {{
                subBtns[a].classList.toggle(
                  "active-subtab",
                  subBtns[a].getAttribute("data-subtab") === target
                );
              }}
              for (var b = 0; b < subPanes.length; b++) {{
                subPanes[b].classList.toggle(
                  "active-subpane",
                  subPanes[b].getAttribute("data-subtab") === target
                );
              }}
            }});
          }})(subBtns[s]);
        }}

        var readout = panel.querySelector(".tile-readout");
        var allTiles = panel.querySelectorAll(".flip-tile");
        for (var t = 0; t < allTiles.length; t++) {{
          (function (tile) {{
            tile.addEventListener("mouseenter", function () {{
              if (readout) {{
                readout.textContent = tile.getAttribute("data-summary") || "";
              }}
            }});
            var fIdx = tile.getAttribute("data-flow-index");
            if (fIdx !== null) {{
              tile.addEventListener("click", function () {{
                if (readout) {{
                  readout.textContent = tile.getAttribute("data-summary") || "";
                }}
                selectFlow(prIdx, parseInt(fIdx, 10), true);
              }});
            }} else if (tile.getAttribute("data-cancelled") === "1") {{
              tile.addEventListener("click", function () {{
                if (readout) {{
                  readout.textContent = tile.getAttribute("data-summary") || "";
                }}
                selectCancelledTile(prIdx, tile);
              }});
            }}
          }})(allTiles[t]);
        }}

        var fSel = panel.querySelector(".flow-select");
        if (fSel) {{
          fSel.addEventListener("change", function () {{
            selectFlow(prIdx, parseInt(fSel.value, 10), false);
          }});
        }}
      }});

      selectEl.addEventListener("change", function () {{
        selectPR(parseInt(selectEl.value, 10), true);
      }});
      if (searchEl) {{
        searchEl.addEventListener("input", function () {{
          activeQuery = (searchEl.value || "").trim().toLowerCase();
          refreshFilters();
        }});
      }}

      navItems.forEach(function (item) {{
        item.addEventListener("click", function () {{
          selectPR(parseInt(item.getAttribute("data-pr-index"), 10), true);
        }});
      }});

      rows.forEach(function (row) {{
        row.addEventListener("click", function () {{
          selectPR(parseInt(row.getAttribute("data-pr-index"), 10), true);
        }});
        row.addEventListener("keydown", function (ev) {{
          if (ev.key === "Enter" || ev.key === " ") {{
            ev.preventDefault();
            selectPR(parseInt(row.getAttribute("data-pr-index"), 10), true);
          }}
        }});
      }});

      filterBtns.forEach(function (btn) {{
        btn.addEventListener("click", function () {{
          activeFilter = btn.getAttribute("data-filter") || "all";
          refreshFilters();
        }});
      }});

      function focusOverlayPR(idx) {{
        if (idx !== idx) return;
        var nextIdx = idx === -1 || idx === focusedOverlayIdx ? -1 : idx;
        focusedOverlayIdx = nextIdx;
        if (overlayAllBtn) {{
          overlayAllBtn.classList.toggle("active-chip", nextIdx === -1);
        }}
        for (var c = 0; c < legendChips.length; c++) {{
          var ci = parseInt(legendChips[c].getAttribute("data-pr-index"), 10);
          legendChips[c].classList.toggle("active-chip", nextIdx !== -1 && ci === nextIdx);
        }}
        for (var s = 0; s < overlaySeries.length; s++) {{
          var si = parseInt(overlaySeries[s].getAttribute("data-pr-index"), 10);
          overlaySeries[s].classList.toggle("dimmed-series", nextIdx !== -1 && si !== nextIdx);
          overlaySeries[s].classList.toggle("focused-series", nextIdx !== -1 && si === nextIdx);
        }}
        if (nextIdx === -1) {{
          if (overlayReadoutText) {{
            overlayReadoutText.textContent =
              "Click any PR pill or curve to isolate it · hover to preview summary.";
          }}
          if (overlayOpenBtn) {{
            overlayOpenBtn.classList.add("view-hidden");
          }}
        }} else {{
          var matched = overlaySeries[nextIdx];
          if (overlayReadoutText && matched) {{
            overlayReadoutText.textContent = matched.getAttribute("data-hover") || "";
          }}
          if (overlayOpenBtn) {{
            overlayOpenBtn.classList.remove("view-hidden");
          }}
        }}
      }}

      if (overlayAllBtn) {{
        overlayAllBtn.addEventListener("click", function () {{
          focusOverlayPR(-1);
        }});
      }}
      if (overlayOpenBtn) {{
        overlayOpenBtn.addEventListener("click", function () {{
          if (focusedOverlayIdx >= 0 && focusedOverlayIdx < panels.length) {{
            selectPR(focusedOverlayIdx, true);
          }}
        }});
      }}

      legendChips.forEach(function (chip) {{
        chip.addEventListener("mouseenter", function () {{
          if (focusedOverlayIdx === -1 && overlayReadoutText) {{
            overlayReadoutText.textContent = chip.getAttribute("data-hover") || "";
          }}
        }});
        chip.addEventListener("click", function () {{
          focusOverlayPR(parseInt(chip.getAttribute("data-pr-index"), 10));
        }});
      }});

      overlaySeries.forEach(function (series) {{
        series.addEventListener("mouseenter", function () {{
          if (focusedOverlayIdx === -1 && overlayReadoutText) {{
            overlayReadoutText.textContent = series.getAttribute("data-hover") || "";
          }}
        }});
        series.addEventListener("click", function () {{
          focusOverlayPR(parseInt(series.getAttribute("data-pr-index"), 10));
        }});
      }});

      document.addEventListener("keydown", function (ev) {{
        if (
          ev.target &&
          (ev.target.tagName === "INPUT" ||
            ev.target.tagName === "TEXTAREA" ||
            ev.target.tagName === "SELECT")
        ) {{
          return;
        }}
        if (ev.key === "/" && searchEl) {{
          ev.preventDefault();
          setView("detail");
          searchEl.focus();
        }} else if (ev.key === "ArrowLeft") {{
          stepPR(-1);
        }} else if (ev.key === "ArrowRight") {{
          stepPR(1);
        }}
      }});

      if (window.location.hash && window.location.hash.length > 1) {{
        var targetName = "";
        try {{
          targetName = decodeURIComponent(window.location.hash.slice(1));
        }} catch (_) {{
          targetName = "";
        }}
        for (var k = 0; k < panels.length; k++) {{
          if (panels[k].getAttribute("data-pr-name") === targetName) {{
            selectPR(k, false);
            break;
          }}
        }}
      }}
    }})();
  </script>
</body>
</html>
"""
