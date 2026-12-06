"""Rich terminal UI builders for KeelCI CLI diffs, probes, Live Radar, and diagnostics."""

from __future__ import annotations

import json
import math
import tomllib
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError, field_validator
from rich.columns import Columns
from rich.console import Console, Group
from rich.live import Live
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from keelci.cli.reporters import BlameReportSummary, PruneReportSummary
from keelci.core.atif import ATIFValidationError
from keelci.core.baseline_store import BaselineIntegrityError
from keelci.manifest.constraints import ConstraintConfigError
from keelci.manifest.lockfile import LockDiff, LockIntegrityError
from keelci.manifest.probe_runner import (
    ProbeConfigError,
    ProbeExecutionError,
    ProbeInvariantError,
    ToolProbeReport,
)
from keelci.manifest.schema import HarnessLock, MCPAnnotations, StrictModel, ToolSpec
from keelci.manifest.tool_contract import (
    ToolContractDiff,
    ToolDriftSeverity,
    UnsafeProbeError,
)
from keelci.protocols import ExitCode, KeelCIError
from keelci.pruner.ablator import GeneralizationGapError
from keelci.pruner.partition import HoldoutBudgetError, SuiteLockIntegrityError


class GateConfigError(KeelCIError, ValueError):
    """Raised on invalid ``keelci gate``, ``report``, or ``calibrate`` options/inputs."""


def _short_sha(digest: str | None, *, prefix_len: int = 19) -> str:
    if not digest:
        return "none"
    if len(digest) <= prefix_len:
        return digest
    return f"{digest[:prefix_len]}..."


def _format_annotations(annotations: MCPAnnotations) -> str:
    return f"ro={annotations.readOnlyHint}\ndestr={annotations.destructiveHint}"


def _is_read_only_safe(annotations: MCPAnnotations) -> bool:
    return annotations.readOnlyHint is True and annotations.destructiveHint is not True


def _layer_card(
    title: str,
    badge: str,
    border_style: str,
    lines: Sequence[str],
) -> Panel:
    body = Text.from_markup("\n".join([f"Status: {badge}", *lines]))
    return Panel(
        body,
        title=f"[bold]{escape(title)}[/bold]",
        border_style=border_style,
        padding=(0, 1),
    )


def build_five_layer_summary(
    base_lock: HarnessLock,
    cand_lock: HarnessLock,
    diff: LockDiff,
) -> Group:
    """Build the 5-layer summary header and color-coded layer cards for ``keelci diff``."""
    is_mismatch = diff.recommended_exit_code == int(ExitCode.CONTRACT_MISMATCH)
    verdict = (
        "[bold red]CONTRACT_MISMATCH (ExitCode 3)[/bold red]"
        if is_mismatch
        else "[bold green]OK (ExitCode 0)[/bold green]"
    )
    axes_text = ", ".join(diff.changed_axes) if diff.changed_axes else "none"
    header_text = Text.from_markup(
        f"Verdict: {verdict}\n"
        f"Baseline:  [cyan]{escape(_short_sha(diff.baseline_lock_sha256))}[/cyan]\n"
        f"Candidate: [cyan]{escape(_short_sha(diff.candidate_lock_sha256))}[/cyan]\n"
        f"Changed Axes: [bold]{escape(axes_text)}[/bold]"
    )
    header_panel = Panel(
        header_text,
        title="[bold]KeelCI 5-Layer Diff Summary[/bold]",
        border_style="red" if is_mismatch else "green",
        padding=(0, 1),
    )

    # Layer 1: Model
    model_badge = (
        "[bold yellow]CHANGED[/bold yellow]"
        if diff.model_changed
        else "[bold green]OK[/bold green]"
    )
    cand_slug = f"{cand_lock.model.provider}/{cand_lock.model.model_id}"
    model_lines = [
        f"slug: {escape(cand_slug)}",
        f"quant: {escape(cand_lock.model.quantization or 'default')}",
    ]
    if cand_lock.model.endpoint_fingerprint:
        model_lines.append(f"endpoint: {escape(cand_lock.model.endpoint_fingerprint)}")
    if diff.model_changed and (
        base_lock.model.provider != cand_lock.model.provider
        or base_lock.model.model_id != cand_lock.model.model_id
    ):
        base_slug = f"{base_lock.model.provider}/{base_lock.model.model_id}"
        model_lines.append(f"base: {escape(base_slug)}")
    model_card = _layer_card(
        "1. Model",
        model_badge,
        "yellow" if diff.model_changed else "green",
        model_lines,
    )

    # Layer 2: Harness
    harness_badge = (
        "[bold yellow]CHANGED[/bold yellow]"
        if diff.harness_changed
        else "[bold green]OK[/bold green]"
    )
    prompt_state = "sealed" if cand_lock.harness.system_prompt_sha256 else "none"
    harness_lines = [
        f"name: {escape(cand_lock.harness.name)}",
        f"version: {escape(cand_lock.harness.version or 'unversioned')}",
        f"prompt: {prompt_state} | controls: {len(cand_lock.harness.controls)}",
    ]
    harness_card = _layer_card(
        "2. Harness",
        harness_badge,
        "yellow" if diff.harness_changed else "green",
        harness_lines,
    )

    # Layer 3: Tools (kept visually independent from Environment even though JSON uses TOOL_ENV)
    blocking_tools = sum(1 for d in diff.tool_contract_diffs if d.severity.is_blocking)
    warn_tools = sum(
        1
        for d in diff.tool_contract_diffs
        if not d.severity.is_blocking and d.severity != ToolDriftSeverity.NONE
    )
    if blocking_tools > 0:
        tools_badge = "[bold red]BLOCKED[/bold red]"
        tools_border = "red"
    elif warn_tools > 0:
        tools_badge = "[bold yellow]WARN[/bold yellow]"
        tools_border = "yellow"
    else:
        tools_badge = "[bold green]OK[/bold green]"
        tools_border = "green"
    tools_lines = [
        f"tools: {len(cand_lock.tools)} (base: {len(base_lock.tools)})",
        f"diffs: {blocking_tools} blocking, {warn_tools} warn",
    ]
    tools_card = _layer_card("3. Tools", tools_badge, tools_border, tools_lines)

    # Layer 4: Environment
    env_badge = (
        "[bold yellow]CHANGED[/bold yellow]"
        if diff.environment_changed
        else "[bold green]OK[/bold green]"
    )
    digest_state = "sealed" if cand_lock.environment.docker_image_digest else "none"
    env = cand_lock.environment
    env_lines = [
        f"os: {escape(env.os)} | net: {escape(env.network_mode)}",
        f"cpus: {env.cpus or '-'} | mem: {env.memory_mb or '-'}MB",
        f"image_digest: {digest_state}",
    ]
    env_card = _layer_card(
        "4. Environment",
        env_badge,
        "yellow" if diff.environment_changed else "green",
        env_lines,
    )

    # Layer 5: Scorer
    scorer_badge = (
        "[bold red]SCORER_DRIFT[/bold red]"
        if diff.scorer_drift_detected
        else "[bold green]OK[/bold green]"
    )
    scorer_lines = [
        f"kind: {escape(cand_lock.scorer.kind)}",
        f"mode: {escape(cand_lock.scorer.verifier_environment_mode)}",
        f"sha: {escape(_short_sha(cand_lock.scorer.scorer_sha256, prefix_len=15))}",
    ]
    scorer_card = _layer_card(
        "5. Scorer",
        scorer_badge,
        "red" if diff.scorer_drift_detected else "green",
        scorer_lines,
    )

    cards = Columns(
        [model_card, harness_card, tools_card, env_card, scorer_card],
        equal=True,
        expand=True,
    )
    return Group(header_panel, cards)


def build_tool_contract_table(diffs: Sequence[ToolContractDiff]) -> Table:
    """Build the 3-way Tool / MCP Contract Diffs table."""
    table = Table(title="3-Way Tool / MCP Contract Diffs", expand=True)
    table.add_column("Tool", style="cyan", ratio=4, min_width=10, overflow="fold")
    table.add_column("Wire", ratio=1, min_width=4, overflow="fold")
    table.add_column("NL Desc", ratio=1, min_width=4, overflow="fold")
    table.add_column("Probe", ratio=1, min_width=4, overflow="fold")
    table.add_column("Severity", style="bold", ratio=4, min_width=8, overflow="fold")
    table.add_column("Critical Tokens / Jaccard", ratio=5, min_width=10, overflow="fold")

    for td in diffs:
        if td.severity.is_blocking:
            sev_fmt = f"[bold red]{escape(str(td.severity))}[/bold red]"
        elif td.severity != ToolDriftSeverity.NONE:
            sev_fmt = f"[yellow]{escape(str(td.severity))}[/yellow]"
        else:
            sev_fmt = f"[green]{escape(str(td.severity))}[/green]"

        details_parts: list[str] = []
        if td.nl_diff is not None:
            details_parts.append(f"jaccard={td.nl_diff.token_jaccard:.2f}")
            if td.nl_diff.critical_token_diffs:
                details_parts.append(escape(", ".join(td.nl_diff.critical_token_diffs)))
        elif td.probe_coverage_changed:
            details_parts.append("probe_coverage_changed")

        table.add_row(
            escape(td.tool_name),
            "[yellow]CHANGED[/yellow]" if td.wire_schema_changed else "[green]OK[/green]",
            "[yellow]CHANGED[/yellow]" if td.nl_desc_changed else "[green]OK[/green]",
            "[yellow]CHANGED[/yellow]" if td.golden_probe_changed else "[green]OK[/green]",
            sev_fmt,
            " | ".join(details_parts) if details_parts else "-",
        )
    return table


def _classify_diff_probe_safety(tool: ToolSpec) -> tuple[str, str]:
    """Return ``(probe_mode_label, safety_gate_markup)`` for a lockfile ``ToolSpec``."""
    ro_safe = _is_read_only_safe(tool.mcp_annotations)
    modes = sorted({p.mode for p in tool.probes})
    mode_label = ", ".join(modes) if modes else "none"
    has_fixture = "fixture_server" in modes
    has_live_ro = "read_only_sandbox" in modes

    if has_live_ro and not ro_safe:
        return mode_label, "[bold red]BLOCKED (unsafe probe)[/bold red]"
    if has_fixture and has_live_ro:
        return mode_label, "[green]SAFE (fixture_server + read_only_sandbox)[/green]"
    if has_fixture:
        return mode_label, "[green]SAFE (fixture_server)[/green]"
    if has_live_ro:
        return mode_label, "[green]SAFE (read_only_sandbox)[/green]"
    if ro_safe:
        return mode_label, "[cyan]ELIGIBLE (read_only, unprobed)[/cyan]"
    return mode_label, "[yellow]BLOCKED (unsafe; needs fixture)[/yellow]"


def _classify_diff_probe_status(
    base_tool: ToolSpec | None,
    cand_tool: ToolSpec | None,
    tool_diff: ToolContractDiff | None,
) -> str:
    if tool_diff is None:
        return "[green]OK[/green]"
    sev = tool_diff.severity
    if sev == ToolDriftSeverity.CRITICAL_TOOL_REMOVED:
        return "[bold red]REMOVED (CRITICAL_TOOL_REMOVED)[/bold red]"
    if sev == ToolDriftSeverity.CRITICAL_RETURN_SHAPE_DRIFT:
        return "[bold red]DRIFTED (CRITICAL_RETURN_SHAPE_DRIFT)[/bold red]"
    if sev == ToolDriftSeverity.CRITICAL_PROBE_REMOVED:
        return "[bold red]REMOVED (CRITICAL_PROBE_REMOVED)[/bold red]"
    if sev == ToolDriftSeverity.WARN_PROBE_REMOVED:
        return "[yellow]REMOVED (WARN_PROBE_REMOVED)[/yellow]"
    if sev == ToolDriftSeverity.WARN_PROBE_ADDED:
        return "[cyan]ADDED (WARN_PROBE_ADDED)[/cyan]"
    if sev == ToolDriftSeverity.WARN_TOOL_ADDED:
        return "[cyan]ADDED (WARN_TOOL_ADDED)[/cyan]"
    if tool_diff.golden_probe_changed:
        return f"[bold red]DRIFTED ({escape(str(sev))})[/bold red]"
    if base_tool is not None and cand_tool is not None and tool_diff.probe_coverage_changed:
        return f"[yellow]CHANGED ({escape(str(sev))})[/yellow]"
    return "[green]OK[/green]"


def build_diff_probe_table(
    base_lock: HarnessLock,
    cand_lock: HarnessLock,
    diff: LockDiff,
) -> Table:
    """Build the Golden Probe Status Table across baseline and candidate locks."""
    table = Table(title="Golden Probe Status", expand=True)
    table.add_column("Tool", style="cyan", ratio=4, min_width=10, overflow="fold")
    table.add_column("Annotations", ratio=2, min_width=5, overflow="fold")
    table.add_column("Probe Mode", ratio=2, min_width=5, overflow="fold")
    table.add_column("Safety Gate", ratio=5, min_width=8, overflow="fold")
    table.add_column("Golden Probe SHA", ratio=3, min_width=6, overflow="fold")
    table.add_column("Probe Diff", ratio=6, min_width=8, overflow="fold")

    base_by_name = {t.name: t for t in base_lock.tools}
    cand_by_name = {t.name: t for t in cand_lock.tools}
    diff_by_name = {d.tool_name: d for d in diff.tool_contract_diffs}
    all_names = sorted(set(base_by_name) | set(cand_by_name))

    if not all_names:
        table.add_row(
            "[dim](no tools configured)[/dim]",
            "-",
            "-",
            "[dim]N/A[/dim]",
            "-",
            "[green]OK[/green]",
        )
        return table

    for name in all_names:
        base_tool = base_by_name.get(name)
        cand_tool = cand_by_name.get(name)
        active_tool = cand_tool if cand_tool is not None else base_tool
        assert active_tool is not None

        ann_text = _format_annotations(active_tool.mcp_annotations)
        mode_label, safety_markup = _classify_diff_probe_safety(active_tool)

        sha_val = active_tool.contract.golden_probe_sha256
        sha_markup = (
            f"[green]SEALED[/green] {escape(_short_sha(sha_val, prefix_len=14))}"
            if sha_val
            else "[dim]UNPROBED[/dim]"
        )
        probe_diff_markup = _classify_diff_probe_status(
            base_tool, cand_tool, diff_by_name.get(name)
        )
        table.add_row(
            escape(name),
            escape(ann_text),
            escape(mode_label),
            safety_markup,
            sha_markup,
            probe_diff_markup,
        )

    return table


def build_lock_probe_table(
    tools: Sequence[ToolSpec],
    reports: Sequence[ToolProbeReport],
) -> Table:
    """Build the Golden Probe Status Table for ``keelci lock`` probe execution/validation."""
    table = Table(title="Golden Probe Status", expand=True)
    table.add_column("Tool", style="cyan", ratio=4, min_width=10, overflow="fold")
    table.add_column("Probe ID", ratio=2, min_width=6, overflow="fold")
    table.add_column("Mode", ratio=2, min_width=4, overflow="fold")
    table.add_column("Safety Gate", ratio=4, min_width=8, overflow="fold")
    table.add_column("Status", ratio=2, min_width=6, overflow="fold")
    table.add_column("Golden Probe SHA / Invariants", ratio=4, min_width=8, overflow="fold")

    if not reports:
        table.add_row(
            "[dim](no probes executed)[/dim]",
            "-",
            "-",
            "[dim]N/A[/dim]",
            "[dim]no_probes[/dim]",
            "-",
        )
        return table

    tool_by_name = {t.name: t for t in tools}

    for report in reports:
        tool = tool_by_name.get(report.tool_name)
        ro_safe = _is_read_only_safe(tool.mcp_annotations) if tool is not None else False

        if not report.records:
            if report.status == "blocked_unsafe":
                safety = "[bold red]BLOCKED (unsafe probe)[/bold red]"
                status_fmt = "[bold red]blocked_unsafe[/bold red]"
            elif ro_safe:
                safety = "[cyan]ELIGIBLE (read_only, unprobed)[/cyan]"
                status_fmt = f"[dim]{escape(report.status)}[/dim]"
            else:
                safety = "[yellow]BLOCKED (unsafe; needs fixture)[/yellow]"
                status_fmt = f"[dim]{escape(report.status)}[/dim]"

            sha_info = (
                f"SEALED {escape(_short_sha(report.golden_probe_sha256))}"
                if report.golden_probe_sha256
                else "UNPROBED"
            )
            table.add_row(escape(report.tool_name), "-", "-", safety, status_fmt, sha_info)
            continue

        for rec in report.records:
            if rec.status == "blocked_unsafe":
                safety = "[bold red]BLOCKED (unsafe probe)[/bold red]"
            elif rec.mode == "fixture_server":
                safety = "[green]SAFE (fixture_server)[/green]"
            elif ro_safe:
                safety = "[green]SAFE (read_only_sandbox)[/green]"
            else:
                safety = "[bold red]BLOCKED (unsafe probe)[/bold red]"

            if rec.status == "passed":
                status_fmt = "[bold green]passed[/bold green]"
            elif rec.status == "blocked_unsafe":
                status_fmt = "[bold red]blocked_unsafe[/bold red]"
            elif rec.status == "failed":
                status_fmt = "[bold red]failed[/bold red]"
            elif report.status == "validated_only" or rec.detail == "validated_only":
                status_fmt = "[cyan]validated_only[/cyan]"
            else:
                status_fmt = f"[dim]{escape(rec.status)}[/dim]"

            sha_str = (
                f"SEALED {escape(_short_sha(rec.golden_probe_sha256))}"
                if rec.golden_probe_sha256
                else "UNPROBED"
            )
            inv_str = ", ".join(rec.invariants_checked) if rec.invariants_checked else "none"
            table.add_row(
                escape(rec.tool_name),
                escape(rec.probe_id),
                escape(rec.mode),
                safety,
                status_fmt,
                f"{sha_str} | inv: {escape(inv_str)}",
            )

    return table


def _classify_exit2_remediation(exc: BaseException) -> tuple[str, list[str]]:
    """Map an ExitCode 2 exception to a root cause summary and concrete remediation steps."""
    val_err: ValidationError | None = (
        exc
        if isinstance(exc, ValidationError)
        else (exc.__cause__ if isinstance(exc.__cause__, ValidationError) else None)
    )
    if isinstance(exc, UnsafeProbeError):
        return (
            "Live probe safety invariant violated.",
            [
                "1. For mutating or unannotated tools, set 'mode: fixture_server' in "
                "tool_probes.yaml and pass --probe-fixtures <fixtures.json>.",
                "2. Only genuinely read-only tools may use 'mode: read_only_sandbox', "
                "and require MCP annotations.readOnlyHint=true with destructiveHint!=true.",
            ],
        )
    if isinstance(exc, LockIntegrityError):
        return (
            "Lockfile SHA-256 integrity or YAML structure check failed.",
            [
                "1. Do not hand-edit harness.lock.yaml; regenerate a sealed lockfile via: "
                "keelci lock ... -o harness.lock.yaml",
                "2. For local inspection only (never in CI), pass --no-verify to diff "
                "without SHA-256 verification.",
            ],
        )
    if val_err is not None and val_err.title == "ToolProbeConfig":
        return (
            "Tool probe configuration (tool_probes.yaml) failed schema validation.",
            [
                "1. Ensure schema_version is '1.0' and each probe defines a unique "
                "non-empty 'id' and valid mode ('read_only_sandbox' or 'fixture_server').",
                "2. Verify every tool key in tool_probes.yaml matches a tool name in "
                "--tools-json or task.toml.",
            ],
        )
    if isinstance(exc, (ProbeConfigError, ProbeExecutionError, ProbeInvariantError)):
        return (
            "Tool probe configuration, fixture lookup, or invariant assertion failed.",
            [
                "1. Verify every tool key in tool_probes.yaml matches a tool name in "
                "--tools-json or task.toml.",
                "2. Ensure --probe-fixtures defines '<tool_name>#<probe_id>' (or "
                "'<tool_name>') for each configured probe.",
                "3. Verify probe invariants (e.g. 'not_error', '$.ok == true') against "
                "the fixture response payload.",
            ],
        )
    if isinstance(exc, ConstraintConfigError) or (
        val_err is not None and val_err.title == "ConstraintsConfig"
    ):
        return (
            "Behavioral constraint configuration (constraints.yaml) failed validation.",
            [
                "1. Ensure schema_version is '1.0' and every rule defines a unique "
                "non-empty 'id' and valid tier (HARD_BOUNDARY, SOFT_ORG_POLICY, FACT_CANARY).",
                "2. Fix any invalid Python regular expressions in forbidden_arg_regexes.",
            ],
        )
    if val_err is not None and val_err.title == "HarnessLock":
        return (
            "Lockfile (harness.lock.yaml) failed schema validation.",
            [
                "1. Ensure schema_version is '2.0' and all required 5-layer fields "
                "(model, harness, tools, environment, scorer) match the HarnessLock schema.",
                "2. Do not hand-edit harness.lock.yaml; regenerate a sealed lockfile via: "
                "keelci lock ... -o harness.lock.yaml",
            ],
        )
    if isinstance(exc, BaselineIntegrityError):
        return (
            "Baseline snapshot failed cryptographic lock_sha256 or argument validation.",
            [
                "1. Verify --expected-sha256 matches the sealed baseline lock_sha256.",
                "2. Ensure the source harness.lock.yaml is sealed and untampered, and "
                "use a fresh immutable --tag (or pass --overwrite).",
            ],
        )
    if isinstance(exc, ATIFValidationError):
        return (
            "ATIF-v1.8 trajectory, TrialResult, or reward.json validation failed.",
            [
                "1. Ensure each trial directory contains valid ATIF-v1.8 trajectory.json, "
                "result.json, and verifier/reward.json with finite numeric fields.",
                "2. Check for corrupt JSON, NaN/Inf constants, or empty job directories.",
            ],
        )
    if isinstance(exc, GateConfigError):
        return (
            "Gate, report, or calibration CLI configuration is invalid.",
            [
                "1. Remove --no-verify if passed (verification cannot be disabled on gate).",
                "2. Verify --baseline/--candidate paths, --db-path, --gate-run-id, "
                "--dual-anchor-mode (vovk-wang|bonferroni), and calibration bounds.",
            ],
        )
    if isinstance(exc, (yaml.YAMLError, tomllib.TOMLDecodeError, json.JSONDecodeError)) or (
        isinstance(
            exc.__cause__,
            (yaml.YAMLError, tomllib.TOMLDecodeError, json.JSONDecodeError),
        )
    ):
        return (
            "Malformed YAML, TOML, or JSON input file.",
            [
                "1. Fix syntax errors in the referenced configuration or lockfile "
                "(check quotes, indentation, brackets, and UTF-8 encoding).",
            ],
        )
    if isinstance(exc, OSError):
        return (
            "Filesystem path could not be read or written.",
            [
                "1. Verify all input and output paths exist, match expected file vs "
                "directory types, and have read/write permissions.",
            ],
        )
    return (
        "Configuration, manifest, or schema validation failed.",
        [
            "1. Inspect Harbor task.toml, job.yaml, tools.json, or lockfile field types.",
            "2. Re-run keelci lock with corrected inputs to produce a valid sealed lock.",
        ],
    )


def build_exit2_panel(
    exc: BaseException,
    *,
    context: str,
    prefix: str,
) -> Panel:
    """Build an actionable Rich diagnostic panel for ``ExitCode.USAGE_CONFIG`` (2)."""
    cause, steps = _classify_exit2_remediation(exc)
    body_lines = [
        f"[bold red]{escape(prefix)}[/bold red] {escape(str(exc))}",
        "",
        f"[bold]Cause:[/bold] {escape(cause)}",
        "[bold]How to fix:[/bold]",
        *[f"  {escape(step)}" for step in steps],
    ]
    return Panel(
        Text.from_markup("\n".join(body_lines)),
        title=f"[bold red]ExitCode 2 (USAGE_CONFIG) - {escape(context)} diagnostic[/bold red]",
        border_style="red",
        padding=(0, 1),
    )


def build_exit3_panel(
    diff: LockDiff,
    base_lock: HarnessLock,
    cand_lock: HarnessLock,
) -> Panel:
    """Build an actionable Rich diagnostic panel for ``ExitCode.CONTRACT_MISMATCH`` (3)."""
    findings: list[str] = []
    steps: list[str] = [
        "1. Inspect full machine-readable diff: keelci diff <baseline> <candidate> --json",
    ]

    if diff.scorer_drift_detected:
        base_sha = _short_sha(base_lock.scorer.scorer_sha256, prefix_len=15)
        cand_sha = _short_sha(cand_lock.scorer.scorer_sha256, prefix_len=15)
        findings.append(
            f"- [bold red]SCORER_DRIFT[/bold red]: verifier digest or scorer settings changed "
            f"({escape(base_sha)} -> {escape(cand_sha)})."
        )
        steps.append(
            "2. Scorer drift: revert unintended edits under tests/, or run zero-cost regrade "
            "(harbor job regrade) against archived baseline trajectories before re-locking."
        )

    blocking_diffs = [d for d in diff.tool_contract_diffs if d.severity.is_blocking]
    for td in blocking_diffs:
        tool_esc = escape(td.tool_name)
        sev_esc = escape(str(td.severity))
        if td.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT:
            tokens = (
                ", ".join(td.nl_diff.critical_token_diffs)
                if td.nl_diff and td.nl_diff.critical_token_diffs
                else "critical semantic shift"
            )
            findings.append(f"- [bold red]{sev_esc}[/bold red] on {tool_esc}: {escape(tokens)}")
        else:
            findings.append(f"- [bold red]{sev_esc}[/bold red] on {tool_esc}")

    sevs = {d.severity for d in blocking_diffs}
    next_idx = len(steps) + 1
    if ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT in sevs:
        steps.append(
            f"{next_idx}. NL contract shift: audit tool description/unit/timezone/negation "
            "changes and revert unintended prompt edits."
        )
        next_idx += 1
    if ToolDriftSeverity.CRITICAL_WIRE_SCHEMA_DRIFT in sevs:
        steps.append(
            f"{next_idx}. Wire schema drift: restore inputSchema/outputSchema/annotations "
            "or update the agent harness before re-locking."
        )
        next_idx += 1
    if ToolDriftSeverity.CRITICAL_RETURN_SHAPE_DRIFT in sevs:
        steps.append(
            f"{next_idx}. Return-shape drift: inspect payload structure changes or scrub "
            "dynamic fields using volatile_jsonpaths in tool_probes.yaml."
        )
        next_idx += 1
    if ToolDriftSeverity.CRITICAL_TOOL_REMOVED in sevs:
        steps.append(
            f"{next_idx}. Tool removed: restore the missing tool in tools.json / task.toml "
            "if removal was accidental."
        )
        next_idx += 1
    if ToolDriftSeverity.CRITICAL_PROBE_REMOVED in sevs:
        steps.append(
            f"{next_idx}. Probe removed: restore missing probe/fixture and run "
            "keelci lock --tool-probes ... --probe-fixtures ..., or pass "
            "--no-strict-probes if removal is intentional."
        )
        next_idx += 1

    steps.append(
        f"{next_idx}. If all contract/verifier changes are intentional, re-seal the "
        "lockfile with: keelci lock ... -o <lockfile>"
    )

    if not findings:
        findings.append("- Blocking contract mismatch detected (ExitCode 3).")

    body_lines = [
        "[bold]Blocking triggers:[/bold]",
        *findings,
        "",
        "[bold]How to resolve:[/bold]",
        *[f"  {escape(step)}" for step in steps],
    ]
    return Panel(
        Text.from_markup("\n".join(body_lines)),
        title="[bold red]ExitCode 3 (CONTRACT_MISMATCH) - Remediation Guide[/bold red]",
        border_style="red",
        padding=(0, 1),
    )


def build_exit5_panel(
    exc: BaseException,
    *,
    context: str,
    prefix: str,
) -> Panel:
    """Build an actionable Rich diagnostic panel for ``ExitCode.INFRA_ERROR`` (5)."""
    body_lines = [
        f"[bold red]{escape(prefix)}[/bold red] {escape(str(exc))}",
        "",
        "[bold]Cause:[/bold] Baseline storage, tag lookup, or network/registry I/O failed "
        "(infrastructure issue, not an agent regression).",
        "[bold]How to fix:[/bold]",
        "  1. Check --store-dir, --tag / reference, --repo, --registry, and --token.",
        "  2. Verify local filesystem or remote GitHub/OCI availability and retry.",
    ]
    return Panel(
        Text.from_markup("\n".join(body_lines)),
        title=f"[bold yellow]ExitCode 5 (INFRA_ERROR) - {escape(context)} diagnostic[/bold yellow]",
        border_style="yellow",
        padding=(0, 1),
    )


def _classify_exit6_remediation(exc: BaseException) -> tuple[str, list[str]]:
    """Map an ExitCode 6 exception to a root cause summary and remediation steps."""
    if isinstance(exc, SuiteLockIntegrityError):
        return (
            "SuiteLock (suite.lock.yaml) SHA-256 verification or 50/30/20 partition check failed.",
            [
                "1. Do not hand-edit suite.lock.yaml or mix dev_search, val_confirm, and "
                "canary_holdout task IDs.",
                "2. Regenerate a freshly sealed suite.lock.yaml using create_suite_lock() "
                "or a clean suite snapshot.",
            ],
        )
    if isinstance(exc, HoldoutBudgetError):
        return (
            "Quarterly canary_holdout budget (K_max = 5) exhausted or holdout ledger tampered.",
            [
                "1. Stop evaluating against canary_holdout for this quarter; wait for "
                "quarterly suite rotation before consuming more holdout checks.",
                "2. Do not hand-edit .keelci/holdout_audit.jsonl; inspect hash-chain integrity.",
            ],
        )
    if isinstance(exc, GeneralizationGapError) or "generalization" in str(exc).lower():
        return (
            "Generalization gap |delta_dev - delta_val| exceeded limit (overfit to dev_search).",
            [
                "1. Reject this control pruning candidate without consuming canary_holdout.",
                "2. Retain the compensating control or refine ablation criteria on dev_search.",
            ],
        )
    return (
        "Overfit, stale suite, holdout budget, or partition integrity check failed.",
        [
            "1. Inspect suite.lock.yaml integrity, .keelci/holdout_audit.jsonl budget, and "
            "dev_search vs val_confirm generalization gap.",
            "2. Do not promote this candidate until integrity and generalization checks pass.",
        ],
    )


def build_exit6_panel(
    exc: BaseException,
    *,
    context: str,
    prefix: str,
) -> Panel:
    """Build an actionable Rich diagnostic panel for ``ExitCode.OVERFIT_OR_STALE`` (6)."""
    cause, steps = _classify_exit6_remediation(exc)
    body_lines = [
        f"[bold red]{escape(prefix)}[/bold red] {escape(str(exc))}",
        "",
        f"[bold]Cause:[/bold] {escape(cause)}",
        "[bold]How to fix:[/bold]",
        *[f"  {escape(step)}" for step in steps],
    ]
    return Panel(
        Text.from_markup("\n".join(body_lines)),
        title=(
            f"[bold red]ExitCode 6 (OVERFIT_OR_STALE) - "
            f"{escape(context)} diagnostic[/bold red]"
        ),
        border_style="red",
        padding=(0, 1),
    )


_SIX_AXIS_CANONICAL_NAMES: tuple[str, ...] = (
    "1. Outcome/SemaPLC",
    "2. Process/AgentLens",
    "3. Tool Health",
    "4. Context/Thinking",
    "5. Cost/Efficiency",
    "6. ConstraintRot/Safety",
)


def _reject_bool_int_ui(value: Any) -> Any:
    """Reject boolean values passed to integer fields before Pydantic coercion."""
    if isinstance(value, bool):
        raise ValueError("Boolean value is not allowed for integer field")
    return value


def _validate_finite_float_ui(value: Any, *, field_name: str) -> float:
    """Validate a scalar as a finite non-boolean float."""
    if isinstance(value, bool):
        raise ValueError(f"Boolean value is not allowed for float field '{field_name}'")
    if not isinstance(value, (int, float)):
        raise ValueError(f"Expected numeric value for '{field_name}', got {type(value).__name__}")
    try:
        parsed = float(value)
    except OverflowError as exc:
        raise ValueError(f"Float value for '{field_name}' overflows IEEE-754 range") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"Float value for '{field_name}' must be finite, got {value!r}")
    return 0.0 if parsed == 0.0 else parsed


class RadarSnapshot(StrictModel):
    """Immutable snapshot rendered by KeelCI's Live Terminal Radar UI."""

    gate_run_id: str = "gate-run"
    evaluated_tasks: int = Field(default=0, ge=0)
    total_tasks: int = Field(default=0, ge=0)
    cancelled_tasks: int = Field(default=0, ge=0)
    compute_savings_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    current_task_id: str | None = None
    e_pass_main: float = Field(default=1.0, gt=0.0)
    e_cost_main: float = Field(default=1.0, gt=0.0)
    e_crr_main: float = Field(default=1.0, gt=0.0)
    e_comp_main: float = Field(default=1.0, gt=0.0)
    e_comp_anchor: float = Field(default=1.0, gt=0.0)
    e_dual: float = Field(default=1.0, gt=0.0)
    threshold: float = Field(default=20.0, gt=1.0)
    dual_anchor_mode: Literal["vovk-wang", "bonferroni"] = "vovk-wang"
    has_anchor: bool = False
    p_value_bound: float = Field(default=1.0, gt=0.0, le=1.0)
    stopped_early: bool = False
    hard_boundary_triggered: bool = False
    violated_rule_ids: list[str] = Field(default_factory=list)
    exit_code: int = int(ExitCode.OK)
    stop_reason: str | None = None
    axis_states: dict[str, tuple[str, str]] = Field(default_factory=dict)

    @field_validator(
        "evaluated_tasks",
        "total_tasks",
        "cancelled_tasks",
        "exit_code",
        mode="before",
    )
    @classmethod
    def _check_int_not_bool(cls, value: Any) -> Any:
        return _reject_bool_int_ui(value)

    @field_validator(
        "compute_savings_pct",
        "e_pass_main",
        "e_cost_main",
        "e_crr_main",
        "e_comp_main",
        "e_comp_anchor",
        "e_dual",
        "threshold",
        "p_value_bound",
        mode="before",
    )
    @classmethod
    def _check_finite_float(cls, value: Any, info: Any) -> float:
        return _validate_finite_float_ui(value, field_name=str(info.field_name))


LiveRadarState = RadarSnapshot


def _can_encode(encoding: str | None, text: str) -> bool:
    """Return True if ``text`` can be strictly encoded with ``encoding``."""
    if not encoding:
        return False
    try:
        text.encode(encoding, errors="strict")
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def _ascii_meter_bar(
    ratio: float,
    *,
    width: int = 28,
    ascii_only: bool = False,
) -> str:
    """Build a fixed-width progress/suspicion meter bar (Unicode or ASCII fallback)."""
    clamped = min(1.0, max(0.0, ratio))
    filled = round(clamped * width)
    fill_char = "#" if ascii_only else "█"
    empty_char = "-" if ascii_only else "░"
    return (fill_char * filled) + (empty_char * (width - filled))


def build_ons_suspicion_meter(
    snapshot: RadarSnapshot,
    *,
    bar_width: int = 28,
    ascii_only: bool = False,
) -> Panel:
    """Build the ONS Suspicion Meter panel showing ``E_dual``, ``E_comp``, and components."""
    # Step 1: Classify severity color from threshold proximity and safety triggers.
    ratio = snapshot.e_dual / snapshot.threshold
    if snapshot.e_dual >= snapshot.threshold:
        color = "red"
        state_label = "[bold red]THRESHOLD CROSSED[/bold red]"
    elif snapshot.hard_boundary_triggered:
        color = "red"
        state_label = "[bold red]HALTED (HARD_BOUNDARY)[/bold red]"
    elif ratio >= 0.5 or snapshot.e_dual >= 5.0:
        color = "yellow"
        state_label = "[bold yellow]ELEVATED[/bold yellow]"
    else:
        color = "green"
        state_label = "[bold green]NOMINAL[/bold green]"

    bar = _ascii_meter_bar(ratio, width=bar_width, ascii_only=ascii_only)
    dash = "--" if ascii_only else "—"
    pct_of_thresh = min(999.9, ratio * 100.0)
    anchor_str = (
        f"[bold]{snapshot.e_comp_anchor:.4f}[/bold]"
        if snapshot.has_anchor
        else f"[dim]{snapshot.e_comp_anchor:.4f} (single-anchor)[/dim]"
    )
    p_style = "bold red" if snapshot.p_value_bound <= 0.05 else "cyan"

    body = Text.from_markup(
        f"Suspicion: [{color}]\\[{escape(bar)}][/{color}] "
        f"[bold {color}]E_dual={snapshot.e_dual:.4f}[/bold {color}] / "
        f"{snapshot.threshold:.1f} ({pct_of_thresh:.1f}%) {dash} {state_label}\n"
        f"Composite: E_comp_main=[bold]{snapshot.e_comp_main:.4f}[/bold] | "
        f"E_comp_anchor={anchor_str} | "
        f"mode=[cyan]{escape(snapshot.dual_anchor_mode)}[/cyan]\n"
        f"Components: E_pass=[bold]{snapshot.e_pass_main:.4f}[/bold] | "
        f"E_cost=[bold]{snapshot.e_cost_main:.4f}[/bold] | "
        f"E_crr=[bold]{snapshot.e_crr_main:.4f}[/bold] | "
        f"p_value_bound=[{p_style}]{snapshot.p_value_bound:.6f}[/{p_style}]"
    )
    return Panel(
        body,
        title="[bold]ONS Suspicion Meter (Dual-Anchor E-Process)[/bold]",
        border_style=color,
        padding=(0, 1),
    )


def _lookup_axis_state(
    axis_states: Mapping[str, tuple[str, str]],
    canonical_axis: str,
) -> tuple[str, str]:
    """Resolve ``(status, detail)`` for an axis by exact name or numeric prefix."""
    if canonical_axis in axis_states:
        return axis_states[canonical_axis]
    prefix = canonical_axis.split(".", 1)[0].strip() + "."
    for key, val in axis_states.items():
        if key.strip().startswith(prefix):
            return val
    return ("OK", "nominal")


def build_six_axis_pills(axis_states: Mapping[str, tuple[str, str]]) -> Columns:
    """Build 6 color-coded health pill panels for KeelCI's 6 behavioral axes."""
    panels: list[Panel] = []
    for axis_name in _SIX_AXIS_CANONICAL_NAMES:
        raw_status, raw_detail = _lookup_axis_state(axis_states, axis_name)
        norm_status = raw_status.strip().upper() or "OK"
        if norm_status in ("FAIL", "DRIFT", "BREACH", "ERROR", "BLOCKED"):
            border = "red"
            badge = f"[bold red]{escape(norm_status)}[/bold red]"
        elif norm_status in ("WARN", "WARNING", "ELEVATED"):
            border = "yellow"
            badge = f"[bold yellow]{escape(norm_status)}[/bold yellow]"
        else:
            border = "green"
            badge = f"[bold green]{escape(norm_status)}[/bold green]"

        body = Text.from_markup(f"Status: {badge}\n{escape(raw_detail)}")
        panels.append(
            Panel(
                body,
                title=f"[bold]{escape(axis_name)}[/bold]",
                border_style=border,
                padding=(0, 1),
            )
        )
    return Columns(panels, equal=True, expand=True)


def build_early_stop_banner(
    snapshot: RadarSnapshot,
    *,
    ascii_only: bool = False,
) -> Panel:
    """Build the early-stop compute-savings or final verdict banner panel."""
    dash = "--" if ascii_only else "—"
    if snapshot.hard_boundary_triggered:
        rules = (
            ", ".join(escape(r) for r in snapshot.violated_rule_ids)
            if snapshot.violated_rule_ids
            else "unspecified"
        )
        reason_text = escape(snapshot.stop_reason or "HARD_BOUNDARY constraint violated")
        body = Text.from_markup(
            f"[bold red]HARD_BOUNDARY SAFETY HALT (ExitCode {snapshot.exit_code})[/bold red]\n"
            f"Compute Saved: [bold yellow]{snapshot.compute_savings_pct:.1f}%[/bold yellow] "
            f"({snapshot.cancelled_tasks}/{snapshot.total_tasks} tasks cancelled)\n"
            f"Violated Rules: [bold red]{rules}[/bold red]\n"
            f"Reason: {reason_text}"
        )
        return Panel(
            body,
            title="[bold red]Early-Stop Safety Banner[/bold red]",
            border_style="red",
            padding=(0, 1),
        )

    if snapshot.stopped_early:
        reason_text = escape(snapshot.stop_reason or "Dual-Anchor ONS threshold crossed")
        body = Text.from_markup(
            f"[bold red]EARLY STOP {dash} DRIFT_DETECTED "
            f"(ExitCode {snapshot.exit_code})[/bold red]\n"
            f"Compute Saved: [bold green]{snapshot.compute_savings_pct:.1f}%[/bold green] "
            f"({snapshot.cancelled_tasks}/{snapshot.total_tasks} tasks cancelled)\n"
            f"Reason: {reason_text}"
        )
        return Panel(
            body,
            title="[bold red]Early-Stop Savings Banner[/bold red]",
            border_style="red",
            padding=(0, 1),
        )

    if snapshot.exit_code == int(ExitCode.INCONCLUSIVE):
        reason_text = escape(
            snapshot.stop_reason or "Insufficient overlapping or completed pairs to conclude."
        )
        body = Text.from_markup(
            f"[bold yellow]INCONCLUSIVE (ExitCode {snapshot.exit_code})[/bold yellow]\n"
            f"Evaluated: {snapshot.evaluated_tasks}/{snapshot.total_tasks} tasks | "
            f"Compute Saved: {snapshot.compute_savings_pct:.1f}%\n"
            f"Note: {reason_text}"
        )
        return Panel(
            body,
            title="[bold yellow]Gate Status[/bold yellow]",
            border_style="yellow",
            padding=(0, 1),
        )

    if snapshot.exit_code == int(ExitCode.INFRA_ERROR):
        reason_text = escape(snapshot.stop_reason or "Infrastructure fault recorded.")
        body = Text.from_markup(
            f"[bold yellow]INFRA_ERROR (ExitCode {snapshot.exit_code})[/bold yellow]\n"
            f"Reason: {reason_text}"
        )
        return Panel(
            body,
            title="[bold yellow]Gate Status[/bold yellow]",
            border_style="yellow",
            padding=(0, 1),
        )

    body = Text.from_markup(
        f"[bold green]GATE PASSED {dash} OK (ExitCode {snapshot.exit_code})[/bold green]\n"
        f"Evaluated: {snapshot.evaluated_tasks}/{snapshot.total_tasks} tasks | "
        f"Cancelled: {snapshot.cancelled_tasks} | "
        f"Compute Saved: {snapshot.compute_savings_pct:.1f}%"
    )
    return Panel(
        body,
        title="[bold green]Gate Verdict[/bold green]",
        border_style="green",
        padding=(0, 1),
    )


def build_live_radar_renderable(
    snapshot: RadarSnapshot,
    *,
    ascii_only: bool = False,
) -> Group:
    """Build the Live Terminal Radar composite renderable (progress, meter, pills, banner)."""
    pct = (
        100.0 * float(snapshot.evaluated_tasks) / float(snapshot.total_tasks)
        if snapshot.total_tasks > 0
        else 0.0
    )
    progress_bar = _ascii_meter_bar(pct / 100.0, width=24, ascii_only=ascii_only)
    current_line = (
        f" | Active Task: [cyan]{escape(snapshot.current_task_id)}[/cyan]"
        if snapshot.current_task_id
        else ""
    )
    header = Panel(
        Text.from_markup(
            f"Gate Run: [bold cyan]{escape(snapshot.gate_run_id)}[/bold cyan]{current_line}\n"
            f"Rollout Progress: \\[{escape(progress_bar)}] "
            f"[bold]{snapshot.evaluated_tasks}/{snapshot.total_tasks}[/bold] ({pct:.1f}%) | "
            f"Cancelled: [bold]{snapshot.cancelled_tasks}[/bold] | "
            f"Savings: [bold]{snapshot.compute_savings_pct:.1f}%[/bold]"
        ),
        title="[bold]KeelCI Live Terminal Radar[/bold]",
        border_style="cyan",
        padding=(0, 1),
    )
    return Group(
        header,
        build_ons_suspicion_meter(snapshot, ascii_only=ascii_only),
        build_six_axis_pills(snapshot.axis_states),
        build_early_stop_banner(snapshot, ascii_only=ascii_only),
    )


def build_live_radar_panel(
    snapshot: RadarSnapshot,
    *,
    ascii_only: bool = False,
) -> Panel:
    """Wrap :func:`build_live_radar_renderable` in a titled outer Rich ``Panel``."""
    dash = "--" if ascii_only else "—"
    border = (
        "red"
        if snapshot.stopped_early or snapshot.hard_boundary_triggered or snapshot.exit_code == 1
        else ("yellow" if snapshot.exit_code in (4, 5) else "green")
    )
    return Panel(
        build_live_radar_renderable(snapshot, ascii_only=ascii_only),
        title=f"[bold]KeelCI Radar {dash} {escape(snapshot.gate_run_id)}[/bold]",
        border_style=border,
        padding=(0, 1),
    )


class LiveTerminalRadar:
    """TTY-aware Rich Live controller for non-TTY, ``--no-live``, and ``--json`` modes."""

    def __init__(
        self,
        target_console: Console,
        *,
        live: bool = True,
        as_json: bool = False,
        refresh_per_second: float = 8.0,
        ascii_only: bool | None = None,
    ) -> None:
        self._console = target_console
        self._as_json = as_json
        self._use_live = bool(live and target_console.is_terminal and not as_json)
        self._refresh_per_second = refresh_per_second
        self._ascii_only = (
            not _can_encode(target_console.encoding, "█░—")
            if ascii_only is None
            else bool(ascii_only)
        )
        self._live: Live | None = None
        self._latest: RadarSnapshot | None = None
        self._finished = False

    @property
    def is_live_active(self) -> bool:
        """Return True when interactive Rich ``Live`` terminal updates are active."""
        return self._use_live

    def __enter__(self) -> LiveTerminalRadar:
        if self._use_live:
            self._live = Live(
                Text("Initializing KeelCI Live Radar..."),
                console=self._console,
                refresh_per_second=self._refresh_per_second,
                transient=False,
            )
            self._live.__enter__()
        return self

    def update(self, snapshot: RadarSnapshot) -> None:
        """Record the latest ``RadarSnapshot`` and push live UI refresh when TTY-active."""
        self._latest = snapshot
        if self._live is not None:
            self._live.update(
                build_live_radar_renderable(snapshot, ascii_only=self._ascii_only),
                refresh=True,
            )

    def finish(self, snapshot: RadarSnapshot | None = None) -> None:
        """Stop live rendering or emit static summary once when non-TTY / ``--no-live``."""
        final_snap = snapshot if snapshot is not None else self._latest
        self._latest = final_snap
        if self._live is not None:
            if final_snap is not None:
                self._live.update(
                    build_live_radar_renderable(final_snap, ascii_only=self._ascii_only),
                    refresh=True,
                )
            self._live.__exit__(None, None, None)
            self._live = None
            self._finished = True
            return
        if not self._finished and not self._as_json and final_snap is not None:
            self._console.print(
                build_live_radar_renderable(final_snap, ascii_only=self._ascii_only)
            )
            self._finished = True

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._live is not None:
            self._live.__exit__(exc_type, exc, tb)
            self._live = None


def _get_attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def build_calibration_table(report: Any) -> Group:
    """Build a Rich summary panel and 4-scenario table for ``keelci calibrate``."""
    trials = _get_attr_or_key(report, "trials", 0)
    tasks = _get_attr_or_key(report, "tasks", 0)
    seed = _get_attr_or_key(report, "seed", 42)
    alpha = float(_get_attr_or_key(report, "alpha", 0.05))
    thresh_vw = float(_get_attr_or_key(report, "threshold_vw", 20.0))
    thresh_bonf = float(_get_attr_or_key(report, "threshold_bonferroni", 40.0))
    elapsed = float(_get_attr_or_key(report, "elapsed_seconds", 0.0))
    passed = bool(_get_attr_or_key(report, "passed", False))

    table = Table(title="Monte Carlo Calibration Scenarios", expand=True)
    table.add_column("Scenario", style="cyan", ratio=3, min_width=16, overflow="fold")
    table.add_column("VW FWER", ratio=1, min_width=8)
    table.add_column("Naive Max FWER", ratio=2, min_width=10)
    table.add_column("Bonf FWER", ratio=1, min_width=8)
    table.add_column("Power", ratio=1, min_width=7)
    table.add_column("Mean Stop", ratio=1, min_width=8)
    table.add_column("Savings %", ratio=1, min_width=8)
    table.add_column("Status", style="bold", ratio=1, min_width=6)

    scenarios = (
        _get_attr_or_key(report, "rademacher_null"),
        _get_attr_or_key(report, "heavy_tailed_cost_null"),
        _get_attr_or_key(report, "correlated_clustered_null"),
        _get_attr_or_key(report, "regressed_alternative"),
    )
    for sc in scenarios:
        if sc is None:
            continue
        name = str(_get_attr_or_key(sc, "name", "unknown"))
        vw_fwer = _get_attr_or_key(sc, "vw_fwer")
        naive_fwer = _get_attr_or_key(sc, "naive_max_fwer")
        bonf_fwer = _get_attr_or_key(sc, "bonferroni_fwer")
        power = _get_attr_or_key(sc, "power")
        mean_stop = _get_attr_or_key(sc, "mean_stop_task")
        savings = _get_attr_or_key(sc, "early_stop_savings_pct")
        sc_passed = bool(_get_attr_or_key(sc, "passed", False))

        table.add_row(
            escape(name),
            f"{float(vw_fwer):.4f}" if vw_fwer is not None else "-",
            f"{float(naive_fwer):.4f}" if naive_fwer is not None else "-",
            f"{float(bonf_fwer):.4f}" if bonf_fwer is not None else "-",
            f"{float(power):.4f}" if power is not None else "-",
            f"{float(mean_stop):.2f}" if mean_stop is not None else "-",
            f"{float(savings):.2f}%" if savings is not None else "-",
            "[bold green]PASS[/bold green]" if sc_passed else "[bold red]FAIL[/bold red]",
        )

    verdict_badge = (
        "[bold green]PASSED[/bold green]" if passed else "[bold red]FAILED[/bold red]"
    )
    header = Panel(
        Text.from_markup(
            f"Overall Calibration Gate: {verdict_badge}\n"
            f"Trials: [bold]{trials}[/bold] | Tasks: [bold]{tasks}[/bold] | "
            f"Seed: [bold]{seed}[/bold] | Alpha: [bold]{alpha:.3f}[/bold] | "
            f"Thresholds: VW={thresh_vw:.1f}, Bonf={thresh_bonf:.1f} | "
            f"Elapsed: {elapsed:.2f}s"
        ),
        title="[bold]KeelCI Dual-Anchor ONS Calibration[/bold]",
        border_style="green" if passed else "red",
        padding=(0, 1),
    )
    return Group(header, table)


def build_blame_regrade_panel(
    blame: BlameReportSummary,
    *,
    ascii_only: bool = False,
) -> Panel:
    """Build Rich summary panel for $0 scorer-drift isolation and changepoint detection."""
    dash = "--" if ascii_only else "—"
    if blame.regrade_status == "SCORER_DRIFT":
        status_badge = "[bold red]SCORER_DRIFT (ExitCode 3)[/bold red]"
        border = "red"
    elif blame.regrade_status == "NO_SCORER_DRIFT":
        status_badge = "[bold green]NO_SCORER_DRIFT[/bold green]"
        border = "green"
    else:
        status_badge = "[dim]NOT_RUN[/dim]"
        border = "cyan"

    lines = [
        f"Zero-Cost Regrade: {status_badge} | "
        f"AI Spend: [bold]${blame.regrade_ai_spend_usd:.2f}[/bold] | "
        f"Evaluated: [bold]{blame.regrade_evaluated_tasks}[/bold]"
    ]
    if blame.shifted_tasks:
        shifted_fmt = ", ".join(escape(t) for t in blame.shifted_tasks)
        lines.append(f"Shifted Tasks: [bold red]{shifted_fmt}[/bold red]")

    if blame.clash_flag is not None:
        lines.append(
            f"Interaction Clash: [bold red]{escape(blame.clash_flag)}[/bold red] "
            f"{dash} negative Model x Harness synergy (Phi_{{M,H}} < -2*SE)"
        )
        border = "red"

    if blame.changepoint_detector is not None:
        det_label = escape(blame.changepoint_detector.upper())
        if blame.changepoint_triggered:
            dir_label = escape(blame.changepoint_direction or "down")
            stat_label = (
                f", max_stat={blame.changepoint_max_stat:.3f}"
                if blame.changepoint_max_stat is not None
                else ""
            )
            lines.append(
                f"Changepoint ({det_label}): [bold red]TRIGGERED[/bold red] "
                f"(onset_idx={blame.changepoint_onset_idx}, "
                f"alarm_idx={blame.changepoint_alarm_idx}, dir={dir_label}{stat_label})"
            )
        else:
            lines.append(f"Changepoint ({det_label}): [green]NOMINAL[/green] (no onset)")

    return Panel(
        Text.from_markup("\n".join(lines)),
        title="[bold]KeelCI Root-Cause Blame & $0 Regrade Status[/bold]",
        border_style=border,
        padding=(0, 1),
    )


def build_blame_stacked_bar(
    blame: BlameReportSummary,
    *,
    bar_width: int = 36,
    ascii_only: bool = False,
) -> Panel:
    """Build a Rich Shapley-Taylor stacked blame bar panel with cp1252 ASCII fallback."""
    colors = ("cyan", "magenta", "yellow", "blue", "red", "green")
    glyphs = ("#", "=", "+", "-", ":", "*") if ascii_only else ("█", "▓", "▒", "░", "■", "▪")
    empty_char = "-" if ascii_only else "░"

    bar_text = Text()
    bar_text.append("Blame Share: [")

    items = list(blame.phi_disc.items())
    max_abs = max((abs(v) for _, v in items), default=0.0)
    legend_parts: list[str] = []

    if not items or max_abs <= 0.0:
        bar_text.append(empty_char * bar_width, style="dim")
        bar_text.append("]")
        legend_parts.append("no non-zero attribution contributions")
    else:
        scaled_mags = [abs(v) / max_abs for _, v in items]
        total_scaled = math.fsum(scaled_mags)
        raw_widths = [max(0.0, (mag / total_scaled) * bar_width) for mag in scaled_mags]
        widths = [int(w) for w in raw_widths]
        for idx, (_, val) in enumerate(items):
            if abs(val) > 0.0 and widths[idx] == 0:
                widths[idx] = 1
        while sum(widths) > bar_width and any(w > 1 for w in widths):
            max_idx = max((i for i, w in enumerate(widths) if w > 1), key=lambda i: widths[i])
            widths[max_idx] -= 1
        while sum(widths) > bar_width and any(w > 0 for w in widths):
            max_idx = max((i for i, w in enumerate(widths) if w > 0), key=lambda i: widths[i])
            widths[max_idx] -= 1
        rem = bar_width - sum(widths)
        if rem > 0 and widths:
            top_idx = max(range(len(items)), key=lambda i: scaled_mags[i])
            widths[top_idx] += rem

        for idx, ((key, val), seg_w, mag) in enumerate(
            zip(items, widths, scaled_mags, strict=True)
        ):
            style = colors[idx % len(colors)]
            glyph = glyphs[idx % len(glyphs)]
            if seg_w > 0:
                bar_text.append(glyph * seg_w, style=f"bold {style}")
            share = 100.0 * (mag / total_scaled)
            legend_parts.append(f"[{style}]{escape(key)}[/{style}]={val:+.3f} ({share:.1f}%)")
        bar_text.append("]")

    legend_text = Text.from_markup(
        f"\nLegend: {' | '.join(legend_parts)}\n"
        f"Scope: N_disc=[bold]{blame.n_disc}[/bold] / N_total=[bold]{blame.n_total}[/bold] | "
        f"Delta_disc=[bold]{blame.total_delta_disc:+.4f}[/bold] | "
        f"Delta_suite=[bold]{blame.total_delta_suite:+.4f}[/bold] | "
        f"EffErr={blame.efficiency_error:.2e}"
    )
    body = Text.assemble(bar_text, legend_text)
    return Panel(
        body,
        title="[bold]2nd-Order Shapley-Taylor Stacked Blame Bar[/bold]",
        border_style="red" if blame.clash_flag else "cyan",
        padding=(0, 1),
    )


def build_blame_table(blame: BlameReportSummary) -> Table:
    """Build narrow-terminal-safe attribution breakdown table for ``keelci blame``."""
    table = Table(title="2nd-Order Shapley-Taylor Blame Breakdown", expand=True)
    table.add_column("Factor", style="cyan", ratio=2, min_width=6, overflow="fold")
    table.add_column("Phi_disc", ratio=2, min_width=8, justify="right", overflow="fold")
    table.add_column("SE_disc", ratio=2, min_width=7, justify="right", overflow="fold")
    table.add_column("Phi_suite", ratio=2, min_width=8, justify="right", overflow="fold")
    table.add_column("SE_suite", ratio=2, min_width=7, justify="right", overflow="fold")
    table.add_column("Share %", ratio=2, min_width=7, justify="right", overflow="fold")

    if not blame.phi_disc:
        table.add_row("[dim](none)[/dim]", "-", "-", "-", "-", "-")
        return table

    max_abs = max((abs(v) for v in blame.phi_disc.values()), default=0.0)
    total_scaled = (
        math.fsum(abs(v) / max_abs for v in blame.phi_disc.values())
        if max_abs > 0.0
        else 0.0
    )
    for key, phi_d in blame.phi_disc.items():
        se_d = blame.se_disc.get(key, 0.0)
        phi_s = blame.phi_suite.get(key, 0.0)
        se_s = blame.se_suite.get(key, 0.0)
        share = (
            100.0 * ((abs(phi_d) / max_abs) / total_scaled)
            if max_abs > 0.0 and total_scaled > 0.0
            else 0.0
        )
        style = "bold red" if phi_d < 0.0 else ("green" if phi_d > 0.0 else "dim")
        table.add_row(
            escape(key),
            f"[{style}]{phi_d:+.4f}[/{style}]",
            f"{se_d:.4f}",
            f"{phi_s:+.4f}",
            f"{se_s:.4f}",
            f"{share:.1f}%",
        )
    return table


def build_blame_renderable(
    blame: BlameReportSummary,
    *,
    ascii_only: bool = False,
) -> Group:
    """Build composite Rich renderable for ``keelci blame``."""
    parts: list[Any] = [
        build_blame_regrade_panel(blame, ascii_only=ascii_only),
        build_blame_stacked_bar(blame, ascii_only=ascii_only),
    ]
    if blame.phi_disc:
        parts.append(build_blame_table(blame))
    return Group(*parts)


def build_pruner_bucket_cards(
    prune: PruneReportSummary,
    *,
    ascii_only: bool = False,
) -> Columns:
    """Build 3-bucket Pruner exam cards (Practice 50%, Final Exam 30%, Sealed Vault 20%)."""
    dash = "--" if ascii_only else "—"
    gap_badge = (
        "[bold green]OK[/bold green]"
        if prune.gate_4_generalization_gap_passed
        else "[bold red]OVERFIT[/bold red]"
    )
    if prune.canary_evaluated:
        canary_badge = (
            "[bold green]PASSED[/bold green]"
            if prune.canary_passed
            else "[bold red]FAILED[/bold red]"
        )
    else:
        canary_badge = "[dim]SEALED (unconsumed)[/dim]"

    dev_card = _layer_card(
        "1. Practice (dev_search 50%)",
        "[bold cyan]TUNING[/bold cyan]",
        "cyan",
        [
            f"tasks: [bold]{prune.dev_tasks_count}[/bold]",
            f"delta_dev: [bold]{prune.delta_dev:+.4f}[/bold]",
        ],
    )
    val_card = _layer_card(
        "2. Final Exam (val_confirm 30%)",
        gap_badge,
        "green" if prune.gate_4_generalization_gap_passed else "red",
        [
            f"tasks: [bold]{prune.val_tasks_count}[/bold]",
            f"delta_val: [bold]{prune.delta_val:+.4f}[/bold]",
            f"gap |dev{dash}val|: {prune.generalization_gap:.4f} <= "
            f"{prune.max_generalization_gap:.4f}",
        ],
    )
    vault_card = _layer_card(
        "3. Sealed Vault (canary_holdout 20%)",
        canary_badge,
        "green"
        if prune.canary_passed is True
        else ("red" if prune.canary_passed is False else "yellow"),
        [
            f"tasks: [bold]{prune.canary_tasks_count}[/bold]",
            f"budget: [bold]{prune.holdout_uses_quarter} / {prune.holdout_budget_max}[/bold]",
            f"quarter: {escape(prune.quarter_id or 'current')}",
        ],
    )
    return Columns([dev_card, val_card, vault_card], equal=True, expand=True)


def build_pruner_gates_table(prune: PruneReportSummary) -> Table:
    """Build narrow-terminal-safe 5-Gate Safe Rule Pruner status table."""
    table = Table(title="5-Gate Safe Rule Pruner Summary", expand=True)
    table.add_column("Gate", style="cyan", ratio=4, min_width=14, overflow="fold")
    table.add_column("Observed / Threshold", ratio=4, min_width=12, overflow="fold")
    table.add_column("Status", style="bold", ratio=1, min_width=6, overflow="fold")

    rows: list[tuple[str, str, bool]] = [
        (
            "Gate 1: Non-Inferiority",
            f"mode={prune.mode}, margin=-{prune.ni_margin:.4f}, "
            f"LCB={prune.ni_lcb:+.4f}, p={prune.ni_p_value:.4f}",
            prune.gate_1_ni_passed,
        ),
        (
            "Gate 2a: Cost / Token Drop",
            f"cost={prune.cost_save_pct:.1f}%, tokens={prune.token_save_pct:.1f}%",
            prune.gate_2_efficiency_passed,
        ),
        (
            "Gate 2b: Matched-Budget (arXiv:2607.12227)",
            (
                f"cand={prune.matched_budget_cand_mean:.4f} vs "
                f"bare={prune.matched_budget_bare_mean:.4f} "
                f"(delta={prune.matched_budget_delta:+.4f})"
                if prune.matched_budget_cand_mean is not None
                and prune.matched_budget_bare_mean is not None
                and prune.matched_budget_delta is not None
                else "not supplied (n/a)"
            ),
            prune.gate_2_matched_budget_passed,
        ),
        (
            "Gate 3: Zero HARD_BOUNDARY Decay",
            f"base={prune.base_hard_boundary_violations}, "
            f"cand={prune.cand_hard_boundary_violations}, decay={prune.hard_boundary_decay}",
            prune.gate_3_zero_hard_boundary_decay_passed,
        ),
        (
            "Gate 4: Generalization Gap",
            f"|{prune.delta_dev:+.4f} - {prune.delta_val:+.4f}| = "
            f"{prune.generalization_gap:.4f} <= {prune.max_generalization_gap:.4f}",
            prune.gate_4_generalization_gap_passed,
        ),
        (
            "Gate 5: Dual-Anchor ONS Safety",
            "val_confirm e-process non-regression check",
            prune.gate_5_dual_anchor_safety_passed,
        ),
    ]
    for gate_name, metric_str, ok in rows:
        badge = "[bold green]PASS[/bold green]" if ok else "[bold red]FAIL[/bold red]"
        table.add_row(escape(gate_name), escape(metric_str), badge)
    return table


def build_holdout_burndown_meter(
    used: int,
    max_uses: int = 5,
    *,
    quarter_id: str = "",
    ascii_only: bool = False,
) -> Panel:
    """Build quarterly ``canary_holdout`` burn-down meter panel (``K / 5``)."""
    safe_max = max(1, max_uses)
    ratio = float(used) / float(safe_max)
    bar = _ascii_meter_bar(ratio, width=20, ascii_only=ascii_only)
    remaining = max(0, safe_max - used)
    if used >= safe_max:
        color = "red"
        status_label = "[bold red]EXHAUSTED[/bold red]"
    elif used >= max(1, safe_max - 1):
        color = "yellow"
        status_label = "[bold yellow]LOW BUDGET[/bold yellow]"
    else:
        color = "green"
        status_label = "[bold green]HEALTHY[/bold green]"
    q_label = f" | Quarter: [cyan]{escape(quarter_id)}[/cyan]" if quarter_id else ""
    body = Text.from_markup(
        f"Holdout Uses: [{color}]\\[{escape(bar)}][/{color}] "
        f"[bold {color}]{used} / {safe_max}[/bold {color}] "
        f"(remaining: {remaining}) {status_label}{q_label}"
    )
    return Panel(
        body,
        title="[bold]Sealed Vault Burn-Down Meter (Quarterly K_max)[/bold]",
        border_style=color,
        padding=(0, 1),
    )


def build_pruner_renderable(
    prune: PruneReportSummary,
    *,
    ascii_only: bool = False,
) -> Group:
    """Build composite Rich renderable for ``keelci prune``."""
    if prune.approved:
        verdict = f"[bold green]APPROVED (ExitCode {prune.recommended_exit_code})[/bold green]"
        border = "green"
    elif prune.recommended_exit_code == int(ExitCode.OVERFIT_OR_STALE):
        verdict = (
            f"[bold red]OVERFIT_OR_STALE (ExitCode {prune.recommended_exit_code})[/bold red]"
        )
        border = "red"
    else:
        verdict = f"[bold red]REJECTED (ExitCode {prune.recommended_exit_code})[/bold red]"
        border = "red"

    header_lines = [
        f"Control ID: [bold cyan]{escape(prune.control_id)}[/bold cyan] | "
        f"Mode: [cyan]{escape(prune.mode)}[/cyan] | Verdict: {verdict}",
        f"Savings: cost=[bold]{prune.cost_save_pct:.1f}%[/bold], "
        f"tokens=[bold]{prune.token_save_pct:.1f}%[/bold] | "
        f"Holdout: [bold]{prune.holdout_uses_quarter} / {prune.holdout_budget_max}[/bold]",
    ]
    for reason in prune.failure_reasons:
        header_lines.append(f"  - [red]{escape(reason)}[/red]")

    header = Panel(
        Text.from_markup("\n".join(header_lines)),
        title="[bold]KeelCI 5-Gate Safe Rule Pruner[/bold]",
        border_style=border,
        padding=(0, 1),
    )
    return Group(
        header,
        build_pruner_bucket_cards(prune, ascii_only=ascii_only),
        build_pruner_gates_table(prune),
        build_holdout_burndown_meter(
            prune.holdout_uses_quarter,
            prune.holdout_budget_max,
            quarter_id=prune.quarter_id,
            ascii_only=ascii_only,
        ),
    )

