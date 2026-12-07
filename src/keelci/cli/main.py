"""KeelCI Typer CLI (``version``, ``lock``, ``diff``, ``baseline``, ``gate``, ``report``)."""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
import webbrowser
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
import yaml
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from keelci import __version__
from keelci.cli.html_report import render_html_dashboard
from keelci.cli.reporters import (
    BlameReportSummary,
    GateReportPayload,
    PruneReportSummary,
    axis_states_from_deltas,
    blame_summary_from_results,
    build_gate_report_payload,
    build_harbor_metric_payload,
    compute_six_axis_deltas,
    prune_summary_from_result,
    render_harbor_metric_py,
    render_pr_comment_card,
    render_sarif_json,
    verdict_for_exit_code,
)
from keelci.cli.suite_dashboard import (
    SuiteDashboardEntry,
    SuiteManifest,
    SuiteManifestError,
    SuiteManifestScenario,
    TaskExecutionDiff,
    _fmt_signed_usd,
    build_dashboard_entry,
    derive_plain_cause,
    derive_run_state,
    extract_baseline_result_stats,
    load_suite_manifest,
    load_task_diffs_from_store,
    render_suite_html_dashboard,
)
from keelci.cli.ui import (
    GateConfigError,
    LiveTerminalRadar,
    RadarSnapshot,
    _can_encode,
    build_blame_renderable,
    build_calibration_table,
    build_diff_probe_table,
    build_exit2_panel,
    build_exit3_panel,
    build_exit5_panel,
    build_exit6_panel,
    build_five_layer_summary,
    build_live_radar_renderable,
    build_lock_probe_table,
    build_pruner_renderable,
    build_tool_contract_table,
)
from keelci.core.atif import (
    DEFAULT_DB_PATH,
    ATIFTrajectory,
    ATIFValidationError,
    DuckDBTrajectoryStore,
    StoredRun,
    load_atif_trajectory,
    load_reward_file,
    load_trial_result,
)
from keelci.core.baseline_store import (
    DEFAULT_LOCAL_STORE_DIR,
    BaselineIntegrityError,
    BaselineIOError,
    BaselineStoreProtocol,
    GitHubReleaseBackend,
    LocalDirBackend,
    OCIGHCRBackend,
)
from keelci.manifest.constraints import (
    ConstraintConfigError,
    ConstraintsConfig,
    load_constraints,
)
from keelci.manifest.lockfile import (
    LockDiff,
    LockIntegrityError,
    build_lock_from_harbor,
    diff_locks,
    load_lock,
    save_lock,
)
from keelci.manifest.probe_runner import (
    FixtureProbeRunner,
    ToolProbeReport,
    execute_tool_probes_sync,
    seal_lock_with_probes_sync,
)
from keelci.manifest.schema import HarnessControl
from keelci.protocols import CANONICAL_AXIS_ORDER, AxisCode, ExitCode, KeelCIError
from keelci.pruner import (
    DEFAULT_HOLDOUT_AUDIT_PATH,
    GeneralizationGapError,
    HoldoutAuditLedger,
    HoldoutBudgetError,
    PartitionConfigError,
    PrunerConfigError,
    PruneTaskObservation,
    SuiteLockIntegrityError,
    evaluate_prune_candidate,
    load_prune_observations_from_job_dir,
    load_suite_lock,
)
from keelci.stats.attribution import (
    AttributionError,
    ShapleyTaylorResult,
    compute_shapley_taylor,
    compute_shapley_taylor_from_schedule,
)
from keelci.stats.changepoint import (
    ChangepointError,
    ChangepointResult,
    detect_cusum,
    detect_ewma,
)
from keelci.stats.eprocess import DualAnchorMode, PairedONSEProcess
from keelci.stats.fingerprint import TrialFingerprint, compute_trial_fingerprint
from keelci.stats.noninferiority import NonInferiorityError, PreflightFloorError

app = typer.Typer(
    name="keelci",
    help="Drift detection, anytime-valid early stopping, and causal attribution for Harbor.",
    no_args_is_help=True,
)
console = Console()
err_console = Console(stderr=True)


@app.command()
def version() -> None:
    """Print the KeelCI version."""
    console.print(f"keelci {escape(__version__)}")


@app.command()
def lock(
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output path for harness.lock.yaml")
    ] = Path("harness.lock.yaml"),
    task_toml: Annotated[
        Path | None, typer.Option("--task-toml", help="Path to Harbor task.toml (v1.4)")
    ] = None,
    job_config: Annotated[
        Path | None, typer.Option("--job-config", help="Path to Harbor job.yaml or job.json")
    ] = None,
    prompts: Annotated[
        Path | None, typer.Option("--prompts", help="Prompt file or directory to hash")
    ] = None,
    tools_json: Annotated[
        Path | None,
        typer.Option("--tools-json", help="MCP/tool definitions JSON (tools/list output)"),
    ] = None,
    verifier: Annotated[
        Path | None, typer.Option("--verifier", help="Verifier/tests file or directory to hash")
    ] = None,
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="Override model slug (provider/model_id)")
    ] = None,
    harness: Annotated[
        str | None, typer.Option("--harness", help="Override agent harness name")
    ] = None,
    git_commit: Annotated[
        str | None, typer.Option("--git-commit", help="Harness git commit SHA")
    ] = None,
    tool_probes: Annotated[
        Path | None,
        typer.Option("--tool-probes", help="Path to tool_probes.yaml canary probe configuration"),
    ] = None,
    probe_fixtures: Annotated[
        Path | None,
        typer.Option(
            "--probe-fixtures",
            help="Path to offline JSON/YAML fixture responses for tool probes",
        ),
    ] = None,
    constraints: Annotated[
        Path | None,
        typer.Option("--constraints", help="Path to constraints.yaml behavioral constraint rules"),
    ] = None,
) -> None:
    """Generate and cryptographically seal a 5-layer ``harness.lock.yaml`` from Harbor artifacts."""
    probe_reports: list[ToolProbeReport] = []
    try:
        runner = (
            FixtureProbeRunner.from_file(probe_fixtures) if probe_fixtures is not None else None
        )
        sealed = build_lock_from_harbor(
            task_toml_path=task_toml,
            job_config_path=job_config,
            prompts_path=prompts,
            tools_json_path=tools_json,
            verifier_path=verifier,
            model_name=model,
            harness_name=harness,
            harness_git_commit=git_commit,
            tool_probes_path=tool_probes,
            probe_runner=None,
            constraints_path=constraints,
        )
        if runner is not None:
            sealed, probe_reports = seal_lock_with_probes_sync(sealed, runner)
        elif tool_probes is not None or any(t.probes for t in sealed.tools):
            _, probe_reports = execute_tool_probes_sync(
                sealed.tools, FixtureProbeRunner(), validate_all_only=True
            )
        save_lock(sealed, output)
    except (OSError, KeelCIError, ValueError, yaml.YAMLError) as exc:
        err_console.print(build_exit2_panel(exc, context="lock", prefix="Error:"))
        raise typer.Exit(code=int(ExitCode.USAGE_CONFIG)) from exc

    console.print(
        f"[bold green]Sealed[/bold green] {escape(str(output))} "
        f"([cyan]{escape(sealed.lock_sha256[:23])}...[/cyan], tools={len(sealed.tools)})"
    )
    if probe_reports:
        console.print(build_lock_probe_table(sealed.tools, probe_reports))


@app.command()
def diff(
    baseline: Annotated[Path, typer.Argument(help="Baseline harness.lock.yaml")],
    candidate: Annotated[Path, typer.Argument(help="Candidate harness.lock.yaml")],
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON diff")
    ] = False,
    no_verify: Annotated[
        bool, typer.Option("--no-verify", help="Skip SHA-256 tamper verification on load")
    ] = False,
    strict_probes: Annotated[
        bool,
        typer.Option(
            "--strict-probes/--no-strict-probes",
            help="Treat removed golden probes as blocking CONTRACT_MISMATCH (3)",
        ),
    ] = True,
) -> None:
    """Diff two ``harness.lock.yaml`` files across all 5 drift axes and 3-way tool contracts."""
    try:
        base_lock = load_lock(baseline, verify=not no_verify)
        cand_lock = load_lock(candidate, verify=not no_verify)
        result = diff_locks(base_lock, cand_lock, strict_probes=strict_probes)
    except (OSError, KeelCIError, ValueError, yaml.YAMLError) as exc:
        err_console.print(build_exit2_panel(exc, context="diff", prefix="Lockfile error:"))
        raise typer.Exit(code=int(ExitCode.USAGE_CONFIG)) from exc

    if as_json:
        typer.echo(json.dumps(result.model_dump(mode="json"), indent=2))
    else:
        console.print(build_five_layer_summary(base_lock, cand_lock, result))
        if result.tool_contract_diffs:
            console.print(build_tool_contract_table(result.tool_contract_diffs))
        if base_lock.tools or cand_lock.tools:
            console.print(build_diff_probe_table(base_lock, cand_lock, result))
        if result.recommended_exit_code == int(ExitCode.CONTRACT_MISMATCH):
            console.print(build_exit3_panel(result, base_lock, cand_lock))

    raise typer.Exit(code=result.recommended_exit_code)


baseline_app = typer.Typer(
    name="baseline",
    help="Push or pull immutable baseline snapshots.",
    no_args_is_help=True,
)
app.add_typer(baseline_app, name="baseline")


def _build_baseline_backend(
    backend: str,
    *,
    store_dir: Path,
    repo: str | None,
    registry: str,
    token: str | None,
) -> BaselineStoreProtocol:
    normalized = backend.strip().lower()
    if normalized == "local":
        return LocalDirBackend(store_dir)
    if normalized == "github":
        if not repo:
            raise BaselineIntegrityError("--repo (<owner>/<repo>) is required for github backend")
        return GitHubReleaseBackend(repo, token=token)
    if normalized == "oci":
        if not repo:
            raise BaselineIntegrityError("--repo (<owner>/<repo>) is required for oci backend")
        return OCIGHCRBackend(repo, registry=registry, token=token)
    raise BaselineIntegrityError(
        f"Unsupported baseline backend {backend!r}; expected 'local', 'github', or 'oci'"
    )


def _parse_cli_artifacts(raw_items: list[str] | None) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for item in raw_items or []:
        if "=" not in item:
            raise BaselineIntegrityError(
                f"Invalid --artifact value {item!r}; expected <name>=<path>"
            )
        name, path_str = item.split("=", 1)
        if not name or not path_str:
            raise BaselineIntegrityError(
                f"Invalid --artifact value {item!r}; expected non-empty <name>=<path>"
            )
        if name in parsed:
            raise BaselineIntegrityError(f"Duplicate --artifact name {name!r}")
        parsed[name] = Path(path_str)
    return parsed


@baseline_app.command("push")
def baseline_push(
    lock_file: Annotated[Path, typer.Argument(help="Path to sealed harness.lock.yaml")],
    tag: Annotated[str, typer.Option("--tag", "-t", help="Immutable baseline tag")],
    backend: Annotated[
        str, typer.Option("--backend", "-b", help="Backend: local, github, or oci")
    ] = "local",
    store_dir: Annotated[
        Path, typer.Option("--store-dir", help="Local baseline store root directory")
    ] = DEFAULT_LOCAL_STORE_DIR,
    repo: Annotated[
        str | None, typer.Option("--repo", help="Repository (<owner>/<repo>) for github/oci")
    ] = None,
    registry: Annotated[
        str, typer.Option("--registry", help="OCI registry host for oci backend")
    ] = "ghcr.io",
    token: Annotated[
        str | None, typer.Option("--token", help="Auth token for github/oci backend")
    ] = None,
    artifact: Annotated[
        list[str] | None,
        typer.Option("--artifact", help="Extra artifact mapping as name=path (repeatable)"),
    ] = None,
    anchor_tag: Annotated[
        str | None, typer.Option("--anchor-tag", help="Optional quarterly anchor tag")
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Allow replacing an existing baseline tag")
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON snapshot summary")
    ] = False,
) -> None:
    """Push a verified ``harness.lock.yaml`` and optional artifacts to an immutable store."""
    try:
        store = _build_baseline_backend(
            backend,
            store_dir=store_dir,
            repo=repo,
            registry=registry,
            token=token,
        )
        artifact_map = _parse_cli_artifacts(artifact)
        snapshot = store.push(
            lock_file,
            tag,
            artifacts=artifact_map or None,
            anchor_tag=anchor_tag,
            overwrite=overwrite,
        )
    except BaselineIntegrityError as exc:
        err_console.print(
            build_exit2_panel(exc, context="baseline", prefix="Baseline integrity error:")
        )
        raise typer.Exit(code=int(ExitCode.USAGE_CONFIG)) from exc
    except BaselineIOError as exc:
        err_console.print(
            build_exit5_panel(exc, context="baseline", prefix="Baseline I/O error:")
        )
        raise typer.Exit(code=int(ExitCode.INFRA_ERROR)) from exc
    except (OSError, KeelCIError, ValueError, yaml.YAMLError) as exc:
        err_console.print(
            build_exit2_panel(exc, context="baseline", prefix="Baseline error:")
        )
        raise typer.Exit(code=int(ExitCode.USAGE_CONFIG)) from exc

    if as_json:
        typer.echo(json.dumps(snapshot.model_dump(mode="json"), indent=2))
    else:
        console.print(
            f"[bold green]Pushed[/bold green] {escape(snapshot.tag)} "
            f"([cyan]{escape(snapshot.lock_sha256[:23])}...[/cyan], "
            f"backend={escape(snapshot.backend)})"
        )


@baseline_app.command("pull")
def baseline_pull(
    reference: Annotated[
        str, typer.Argument(help="Baseline tag or sha256:<digest> reference")
    ],
    dest_dir: Annotated[
        Path, typer.Argument(help="Destination directory for verified baseline files")
    ],
    backend: Annotated[
        str, typer.Option("--backend", "-b", help="Backend: local, github, or oci")
    ] = "local",
    store_dir: Annotated[
        Path, typer.Option("--store-dir", help="Local baseline store root directory")
    ] = DEFAULT_LOCAL_STORE_DIR,
    repo: Annotated[
        str | None, typer.Option("--repo", help="Repository (<owner>/<repo>) for github/oci")
    ] = None,
    registry: Annotated[
        str, typer.Option("--registry", help="OCI registry host for oci backend")
    ] = "ghcr.io",
    token: Annotated[
        str | None, typer.Option("--token", help="Auth token for github/oci backend")
    ] = None,
    expected_sha256: Annotated[
        str | None, typer.Option("--expected-sha256", help="Expected lock_sha256 digest")
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON snapshot summary")
    ] = False,
) -> None:
    """Pull and cryptographically verify an immutable baseline into ``dest_dir``."""
    try:
        store = _build_baseline_backend(
            backend,
            store_dir=store_dir,
            repo=repo,
            registry=registry,
            token=token,
        )
        snapshot = store.pull(
            reference,
            dest_dir,
            expected_lock_sha256=expected_sha256,
        )
    except BaselineIntegrityError as exc:
        err_console.print(
            build_exit2_panel(exc, context="baseline", prefix="Baseline integrity error:")
        )
        raise typer.Exit(code=int(ExitCode.USAGE_CONFIG)) from exc
    except BaselineIOError as exc:
        err_console.print(
            build_exit5_panel(exc, context="baseline", prefix="Baseline I/O error:")
        )
        raise typer.Exit(code=int(ExitCode.INFRA_ERROR)) from exc
    except (OSError, KeelCIError, ValueError, yaml.YAMLError) as exc:
        err_console.print(
            build_exit2_panel(exc, context="baseline", prefix="Baseline error:")
        )
        raise typer.Exit(code=int(ExitCode.USAGE_CONFIG)) from exc

    if as_json:
        typer.echo(json.dumps(snapshot.model_dump(mode="json"), indent=2))
    else:
        console.print(
            f"[bold green]Pulled[/bold green] {escape(snapshot.tag)} -> {escape(str(dest_dir))} "
            f"([cyan]{escape(snapshot.lock_sha256[:23])}...[/cyan], "
            f"artifacts={len(snapshot.artifacts)})"
        )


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


def _reject_non_finite_json(token: str) -> Any:
    """Reject non-standard JSON constants (NaN, Infinity, -Infinity)."""
    raise ValueError(f"Non-finite JSON constant is not permitted: {token!r}")


def _resolve_db_path(db_path: Path, store_dir: Path | None) -> Path:
    """Resolve DuckDB path from ``--db-path`` and optional ``--store-dir``."""
    if store_dir is not None and db_path == DEFAULT_DB_PATH:
        if store_dir.suffix.lower() == ".duckdb":
            return store_dir
        return store_dir / "keelci.duckdb"
    return db_path


def _safe_gate_sidecar_name(gate_run_id: str) -> str:
    """Convert an arbitrary ``gate_run_id`` into a safe cross-platform filename."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", gate_run_id.strip())
    return cleaned or "gate-run"


def _sidecar_path(db_path: Path, gate_run_id: str) -> Path:
    return db_path.parent / ".gate_runs" / f"{_safe_gate_sidecar_name(gate_run_id)}.json"


def _is_infra_exception(exc_type: str | None, exc_msg: str | None = None) -> bool:
    """Return True when a trial/job exception represents GPU, Docker, or host failure."""
    t_str = (exc_type or "").strip()
    m_str = (exc_msg or "").strip().lower()
    if t_str in _INFRA_EXCEPTION_TYPES:
        return True
    lowered = t_str.lower()
    if any(
        marker in lowered
        for marker in (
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
    return any(marker in m_str for marker in _INFRA_MESSAGE_MARKERS)


def _extract_exc_info(obj: Mapping[str, Any]) -> tuple[str | None, str | None]:
    exc_info = obj.get("exception_info")
    if not isinstance(exc_info, Mapping):
        return None, None
    raw_type = exc_info.get("exception_type")
    raw_msg = exc_info.get("exception_message")
    exc_type = str(raw_type).strip() if isinstance(raw_type, str) and raw_type.strip() else None
    exc_msg = str(raw_msg).strip() if isinstance(raw_msg, str) and raw_msg.strip() else None
    return exc_type, exc_msg


def _scan_job_dir_infra_error(job_dir: Path) -> str | None:
    """Pre-scan raw Harbor job/trial result JSON files for infrastructure exceptions."""
    for meta_name in ("job_result.json", "result.json"):
        meta_path = job_dir / meta_name
        if meta_path.is_file():
            try:
                raw = json.loads(
                    meta_path.read_text(encoding="utf-8"),
                    parse_constant=_reject_non_finite_json,
                )
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
                raw = None
            if isinstance(raw, Mapping):
                exc_type, exc_msg = _extract_exc_info(raw)
                if _is_infra_exception(exc_type, exc_msg):
                    return f"Job infrastructure failure ({exc_type or 'InfraError'})" + (
                        f": {exc_msg}" if exc_msg else ""
                    )

    for entry in sorted(job_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or entry.name.startswith(".") or entry.name == "__pycache__":
            continue
        res_path = entry / "result.json"
        if not res_path.is_file():
            continue
        try:
            raw = json.loads(
                res_path.read_text(encoding="utf-8"),
                parse_constant=_reject_non_finite_json,
            )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            continue
        if isinstance(raw, Mapping):
            exc_type, exc_msg = _extract_exc_info(raw)
            if _is_infra_exception(exc_type, exc_msg):
                return (
                    f"Infrastructure failure on trial {entry.name!r}: "
                    f"{exc_type or 'InfraError'}"
                    + (f" ({exc_msg})" if exc_msg else "")
                )
    return None


def _scan_db_run_infra_error(store: DuckDBTrajectoryStore, run_id: str) -> str | None:
    """Inspect persisted DuckDB run metadata and trials for infrastructure exceptions."""
    run_rec = store.get_run(run_id)
    if run_rec is not None and isinstance(run_rec.metadata_json, Mapping):
        for meta_key in ("job_result.json", "result.json"):
            meta_obj = run_rec.metadata_json.get(meta_key)
            if isinstance(meta_obj, Mapping):
                exc_type, exc_msg = _extract_exc_info(meta_obj)
                if _is_infra_exception(exc_type, exc_msg):
                    return f"Job infrastructure failure ({exc_type or 'InfraError'})" + (
                        f": {exc_msg}" if exc_msg else ""
                    )

    for tr in store.list_trials(run_id):
        raw_exc_type: str | None = None
        raw_exc_msg: str | None = None
        if isinstance(tr.raw_result_json, Mapping):
            raw_exc_type, raw_exc_msg = _extract_exc_info(tr.raw_result_json)
        eff_exc_type = tr.exception_type or raw_exc_type
        if _is_infra_exception(eff_exc_type, raw_exc_msg):
            return (
                f"Infrastructure failure on trial {tr.trial_id!r}: "
                f"{eff_exc_type or 'InfraError'}"
                + (f" ({raw_exc_msg})" if raw_exc_msg else "")
            )
    return None


def _is_finite_auxiliary_count_cli(value: Any) -> bool:
    """Return True if ``value`` is a finite non-bool count metric strictly above ``1.0``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        num = float(value)
    except OverflowError:
        return False
    return math.isfinite(num) and num > 1.0


def _parse_iso_timestamp_cli(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp string into an aware UTC datetime."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _compute_wall_clock_cost_usd_cli(
    raw: Mapping[str, Any],
    gpu_hourly_rate_usd: float,
) -> float | None:
    """Estimate local GPU rental USD cost from Harbor wall-clock execution timestamps."""
    if not math.isfinite(gpu_hourly_rate_usd) or gpu_hourly_rate_usd <= 0.0:
        return None
    agent_exec = raw.get("agent_execution")
    start_dt: datetime | None = None
    end_dt: datetime | None = None
    if isinstance(agent_exec, Mapping):
        start_dt = _parse_iso_timestamp_cli(agent_exec.get("started_at"))
        end_dt = _parse_iso_timestamp_cli(agent_exec.get("finished_at"))
    # On AgentTimeoutError, preserve agent_execution.started_at so Docker setup time is excluded.
    if start_dt is not None and end_dt is None:
        verifier_timing = raw.get("verifier")
        if isinstance(verifier_timing, Mapping):
            ver_start = _parse_iso_timestamp_cli(verifier_timing.get("started_at"))
            if ver_start is not None and ver_start > start_dt:
                end_dt = ver_start
        if end_dt is None:
            end_dt = _parse_iso_timestamp_cli(raw.get("finished_at"))
    if start_dt is None or end_dt is None:
        start_dt = _parse_iso_timestamp_cli(raw.get("started_at"))
        end_dt = _parse_iso_timestamp_cli(raw.get("finished_at"))
    if start_dt is None or end_dt is None:
        return None
    elapsed_sec = (end_dt - start_dt).total_seconds()
    if not math.isfinite(elapsed_sec) or elapsed_sec <= 0.0:
        return None
    return round((elapsed_sec / 3600.0) * gpu_hourly_rate_usd, 6)


def _needs_wall_clock_cost_override_cli(raw_cost: Any) -> bool:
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


def _normalize_harbor_result_payload(
    raw: Mapping[str, Any],
    *,
    gpu_hourly_rate_usd: float | None = None,
) -> tuple[dict[str, Any], bool]:
    """Strip known Harbor 0.26.0 extra fields in a shallow copy without mutating disk."""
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
            and _needs_wall_clock_cost_override_cli(agent_copy.get("cost_usd"))
        ):
            wall_cost = _compute_wall_clock_cost_usd_cli(raw, gpu_hourly_rate_usd)
            if wall_cost is not None:
                agent_copy["cost_usd"] = wall_cost
                changed = True
        normalized["agent_result"] = agent_copy
    elif gpu_hourly_rate_usd is not None and gpu_hourly_rate_usd > 0.0:
        wall_cost = _compute_wall_clock_cost_usd_cli(raw, gpu_hourly_rate_usd)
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
                if (
                    rkey not in _HARBOR_026_PRIMARY_REWARD_KEYS
                    and _is_finite_auxiliary_count_cli(rval)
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


_HARBOR_026_COMPAT_ATIF_VERSIONS: frozenset[str] = frozenset(
    {"ATIF-v1.6", "ATIF-v1.7"}
)


def _normalize_harbor_trajectory_payload(
    raw_payload: Mapping[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Upgrade Harbor 0.26.0 compatible ATIF-v1.6/v1.7 payloads to ATIF-v1.8."""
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
                norm_item, item_changed = _normalize_harbor_trajectory_payload(item)
                new_subagents.append(norm_item)
                sub_changed = sub_changed or item_changed
            else:
                new_subagents.append(item)
        if sub_changed:
            normalized["subagent_trajectories"] = new_subagents
            changed = True

    return normalized, changed


def _try_normalize_trajectory_file_cli(
    traj_path: Path | None,
) -> tuple[dict[str, Any] | None, bool]:
    """Read ``trajectory.json`` and normalize compatible ATIF-v1.6/v1.7 versions."""
    if traj_path is None or not traj_path.is_file():
        return None, False
    try:
        raw_obj = json.loads(
            traj_path.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite_json,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None, False
    if not isinstance(raw_obj, Mapping):
        return None, False
    normalized, changed = _normalize_harbor_trajectory_payload(raw_obj)
    return (normalized, True) if changed else (None, False)


def _load_atif_trajectory_cli_compat(traj_path: Path) -> ATIFTrajectory:
    """Load an ATIF trajectory with Harbor 0.26.0 ATIF-v1.6/v1.7 compatibility."""
    normalized, changed = _try_normalize_trajectory_file_cli(traj_path)
    if not changed or normalized is None:
        return load_atif_trajectory(traj_path)
    try:
        return ATIFTrajectory.model_validate(normalized)
    except ValidationError as exc:
        raise ATIFValidationError(
            f"Invalid ATIF-v1.8 trajectory in {traj_path}: {exc}"
        ) from exc


def _resolve_trial_trajectory_path(trial_dir: Path) -> Path | None:
    agent_dir = trial_dir / "agent"
    if agent_dir.is_dir():
        cand = agent_dir / "trajectory.json"
        return cand if cand.is_file() else None
    flat = trial_dir / "trajectory.json"
    return flat if flat.is_file() else None


def _stage_trial_dir(
    trial_dir: Path,
    staged_dir: Path,
    normalized_result: Mapping[str, Any] | None,
    normalized_trajectory: Mapping[str, Any] | None = None,
) -> None:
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
        reward_file = verifier_dir / "reward.json"
        if reward_file.is_file():
            shutil.copy2(reward_file, staged_verifier / "reward.json")
    elif (trial_dir / "reward.json").is_file():
        shutil.copy2(trial_dir / "reward.json", staged_dir / "reward.json")


def _read_result_for_compat(
    result_path: Path,
    *,
    gpu_hourly_rate_usd: float | None = None,
) -> tuple[dict[str, Any] | None, bool, str | None, str, str]:
    """Return ``(normalized_payload, changed, exc_type, task_id_hint, trial_id_hint)``."""
    fallback_id = result_path.parent.name
    if not result_path.is_file():
        return None, False, None, fallback_id, fallback_id
    try:
        raw_obj = json.loads(
            result_path.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite_json,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None, False, None, fallback_id, fallback_id
    if not isinstance(raw_obj, Mapping):
        return None, False, None, fallback_id, fallback_id
    exc_type, _ = _extract_exc_info(raw_obj)
    task_hint = fallback_id
    raw_task_name = raw_obj.get("task_name")
    if isinstance(raw_task_name, str) and raw_task_name.strip():
        task_hint = raw_task_name.strip()
    else:
        raw_task_id = raw_obj.get("task_id")
        if isinstance(raw_task_id, str) and raw_task_id.strip():
            task_hint = raw_task_id.strip()
        elif isinstance(raw_task_id, Mapping):
            for sub_key in ("name", "task_name", "id", "path"):
                sub_val = raw_task_id.get(sub_key)
                if isinstance(sub_val, str) and sub_val.strip():
                    task_hint = sub_val.strip()
                    break

    trial_id_hint = fallback_id
    for key in ("id", "trial_name"):
        val = raw_obj.get(key)
        if isinstance(val, str) and val.strip():
            trial_id_hint = val.strip()
            break

    normalized, changed = _normalize_harbor_result_payload(
        raw_obj,
        gpu_hourly_rate_usd=gpu_hourly_rate_usd,
    )
    if changed:
        return (normalized, True, exc_type, task_hint, trial_id_hint)
    return (None, False, exc_type, task_hint, trial_id_hint)


def _ingest_job_dir_cli_compat(
    store: DuckDBTrajectoryStore,
    job_dir: Path,
    *,
    run_id: str,
    anchor_tag: str | None = None,
    gpu_hourly_rate_usd: float | None = None,
) -> tuple[int, dict[str, Path], int]:
    """Ingest a Harbor job directory non-mutatingly with Harbor 0.26.0 compat.

    Returns ``(ingested_count, traj_path_by_trial_or_task, incomplete_count)``.
    """
    trial_dirs = [
        entry
        for entry in sorted(job_dir.iterdir(), key=lambda p: p.name)
        if entry.is_dir() and not entry.name.startswith(".") and entry.name != "__pycache__"
    ]
    if not trial_dirs:
        raise ATIFValidationError(f"No trial subdirectories found in {job_dir}")

    traj_by_key: dict[str, Path] = {}
    trial_id_traj_entries: list[tuple[str, Path]] = []
    normalized_by_name: dict[str, dict[str, Any] | None] = {}
    normalized_traj_by_name: dict[str, dict[str, Any] | None] = {}
    any_changed = False
    incomplete_dirs: list[tuple[Path, str, dict[str, Any] | None]] = []
    complete_dirs: list[Path] = []

    for tdir in trial_dirs:
        res_path = tdir / "result.json"
        traj_path = _resolve_trial_trajectory_path(tdir)
        norm_payload, changed, _exc_type, task_hint, trial_id_hint = _read_result_for_compat(
            res_path,
            gpu_hourly_rate_usd=gpu_hourly_rate_usd,
        )
        norm_traj, traj_changed = _try_normalize_trajectory_file_cli(traj_path)
        normalized_by_name[tdir.name] = norm_payload
        normalized_traj_by_name[tdir.name] = norm_traj
        any_changed = any_changed or changed or traj_changed
        if not res_path.is_file() or traj_path is None:
            incomplete_dirs.append((tdir, task_hint, norm_payload))
        else:
            complete_dirs.append(tdir)
            traj_by_key.setdefault(tdir.name, traj_path)
            traj_by_key.setdefault(f"task:{task_hint}", traj_path)
            trial_id_traj_entries.append((trial_id_hint, traj_path))

    for trial_id_hint, traj_path in trial_id_traj_entries:
        traj_by_key[trial_id_hint] = traj_path

    if not incomplete_dirs:
        if not any_changed:
            count = store.ingest_job_dir(
                job_dir,
                run_id=run_id,
                lock_sha256="",
                anchor_tag=anchor_tag,
            )
            return count, traj_by_key, 0

        with tempfile.TemporaryDirectory() as tmp_dir:
            staged_job_dir = Path(tmp_dir) / job_dir.name
            staged_job_dir.mkdir(parents=True, exist_ok=True)
            for meta_name in ("job_result.json", "result.json", "job.json", "config.json"):
                meta_src = job_dir / meta_name
                if meta_src.is_file():
                    shutil.copy2(meta_src, staged_job_dir / meta_name)
            for tdir in trial_dirs:
                _stage_trial_dir(
                    tdir,
                    staged_job_dir / tdir.name,
                    normalized_by_name.get(tdir.name),
                    normalized_traj_by_name.get(tdir.name),
                )
            count = store.ingest_job_dir(
                staged_job_dir,
                run_id=run_id,
                lock_sha256="",
                anchor_tag=anchor_tag,
            )
            store.connection.execute(
                "UPDATE runs SET job_dir = ? WHERE run_id = ? AND job_dir = ?",
                [str(job_dir), run_id, str(staged_job_dir)],
            )
            return count, traj_by_key, 0

    # Mixed/partial job directory: ingest valid complete trials and validate/skip incomplete ones.
    ingested_count = 0
    skipped_incomplete = 0
    for tdir, task_hint, norm_payload in incomplete_dirs:
        norm_traj = normalized_traj_by_name.get(tdir.name)
        if norm_payload is not None or norm_traj is not None:
            with tempfile.TemporaryDirectory() as tmp_dir:
                staged_dir = Path(tmp_dir) / tdir.name
                _stage_trial_dir(tdir, staged_dir, norm_payload, norm_traj)
                res = store.ingest_trial_dir(
                    run_id,
                    task_hint,
                    staged_dir,
                    allow_incomplete=True,
                    anchor_tag=anchor_tag,
                )
        else:
            res = store.ingest_trial_dir(
                run_id,
                task_hint,
                tdir,
                allow_incomplete=True,
                anchor_tag=anchor_tag,
            )
        if res is None:
            skipped_incomplete += 1
        else:
            ingested_count += 1

    for tdir in complete_dirs:
        norm_payload = normalized_by_name.get(tdir.name)
        norm_traj = normalized_traj_by_name.get(tdir.name)
        _, _, _, task_hint, _ = _read_result_for_compat(tdir / "result.json")
        if norm_payload is not None or norm_traj is not None:
            with tempfile.TemporaryDirectory() as tmp_dir:
                staged_dir = Path(tmp_dir) / tdir.name
                _stage_trial_dir(tdir, staged_dir, norm_payload, norm_traj)
                stored = store.ingest_trial_dir(
                    run_id,
                    task_hint,
                    staged_dir,
                    allow_incomplete=False,
                    anchor_tag=anchor_tag,
                )
        else:
            stored = store.ingest_trial_dir(
                run_id,
                task_hint,
                tdir,
                allow_incomplete=False,
                anchor_tag=anchor_tag,
            )
        if stored is not None:
            ingested_count += 1
            traj_path = _resolve_trial_trajectory_path(tdir)
            if traj_path is not None:
                traj_by_key[stored.trial_id] = traj_path

    if ingested_count > 0:
        store.connection.execute(
            "UPDATE runs SET job_dir = ? WHERE run_id = ?",
            [str(job_dir), run_id],
        )
    return ingested_count, traj_by_key, skipped_incomplete


def _compute_run_fingerprints_with_trajectories(
    store: DuckDBTrajectoryStore,
    run_id: str,
    *,
    traj_by_key: Mapping[str, Path],
    constraints: ConstraintsConfig | None,
    prompt_tokens_includes_cached: bool,
) -> list[TrialFingerprint]:
    """Compute and persist 6-axis ``TrialFingerprint``s, passing ``ATIFTrajectory`` when on disk."""
    trials = store.list_trials(run_id)
    run_record = store.get_run(run_id)
    job_dir = Path(run_record.job_dir) if run_record is not None and run_record.job_dir else None
    disk_traj_by_trial_id: dict[str, Path] | None = None

    fps: list[TrialFingerprint] = []
    for trial in trials:
        steps = store.get_trial_steps(trial.trial_id)
        tool_calls = store.get_trial_tool_calls(trial.trial_id)
        traj_path = traj_by_key.get(trial.trial_id)
        if traj_path is None and job_dir is not None and job_dir.is_dir():
            for cand_dir in (job_dir / trial.trial_id, job_dir / trial.task_id):
                if cand_dir.is_dir():
                    resolved = _resolve_trial_trajectory_path(cand_dir)
                    if resolved is not None:
                        traj_path = resolved
                        break
            if traj_path is None:
                if disk_traj_by_trial_id is None:
                    disk_traj_by_trial_id = {}
                    for entry in sorted(job_dir.iterdir(), key=lambda p: p.name):
                        if (
                            not entry.is_dir()
                            or entry.name.startswith(".")
                            or entry.name == "__pycache__"
                        ):
                            continue
                        resolved = _resolve_trial_trajectory_path(entry)
                        if resolved is not None:
                            _, _, _, _, hint_tid = _read_result_for_compat(entry / "result.json")
                            disk_traj_by_trial_id.setdefault(entry.name, resolved)
                            disk_traj_by_trial_id.setdefault(f"{run_id}:{entry.name}", resolved)
                            disk_traj_by_trial_id[hint_tid] = resolved
                traj_path = disk_traj_by_trial_id.get(trial.trial_id)
        if traj_path is None:
            traj_path = traj_by_key.get(f"task:{trial.task_id}")
        trajectory: ATIFTrajectory | None = None
        if traj_path is not None and traj_path.is_file():
            trajectory = _load_atif_trajectory_cli_compat(traj_path)

        fp = compute_trial_fingerprint(
            trial,
            steps,
            tool_calls,
            constraints=constraints,
            prompt_tokens_includes_cached=prompt_tokens_includes_cached,
            trajectory=trajectory,
        )
        store.save_fingerprint(fp.to_db_record())
        fps.append(fp)
    return fps


def _aggregate_task_fps(
    task_id: str,
    replicates: Sequence[TrialFingerprint],
) -> TrialFingerprint:
    """Aggregate one or more replicate fingerprints into one task-level observation."""
    if len(replicates) == 1:
        return replicates[0]
    rewards = [fp.reward for fp in replicates if fp.reward is not None]
    costs = [fp.cost_usd for fp in replicates if fp.cost_usd is not None]
    first = replicates[0]
    return TrialFingerprint(
        trial_id=first.trial_id,
        run_id=first.run_id,
        task_id=task_id,
        reward=(sum(rewards) / len(rewards)) if rewards else None,
        cost_usd=(sum(costs) / len(costs)) if costs else None,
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
        hard_boundary_violations=max(fp.hard_boundary_violations for fp in replicates),
        crr=sum(fp.crr for fp in replicates) / len(replicates),
        violated_rule_ids=sorted({r for fp in replicates for r in fp.violated_rule_ids}),
    )


def _group_fps_by_task(fps: Sequence[TrialFingerprint]) -> dict[str, TrialFingerprint]:
    grouped: dict[str, list[TrialFingerprint]] = {}
    for fp in fps:
        grouped.setdefault(fp.task_id, []).append(fp)
    return {
        tid: _aggregate_task_fps(tid, items)
        for tid, items in sorted(grouped.items())
    }


def _load_lock_diff_json(diff_path: Path) -> LockDiff:
    raw_text = diff_path.read_text(encoding="utf-8")
    raw_obj = json.loads(raw_text, parse_constant=_reject_non_finite_json)
    if not isinstance(raw_obj, Mapping):
        raise GateConfigError(f"LockDiff file {diff_path} must contain a JSON object")
    return LockDiff.model_validate(raw_obj)


def _write_report_artifacts(
    payload: GateReportPayload,
    *,
    pr_card: Path | None,
    sarif: Path | None,
    harbor_metric: Path | None,
    html: Path | None = None,
    traces: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Write requested PR Card, OASIS SARIF 2.1.0, Harbor metric, and HTML dashboard."""
    try:
        if pr_card is not None:
            pr_card.parent.mkdir(parents=True, exist_ok=True)
            pr_card.write_text(render_pr_comment_card(payload), encoding="utf-8")
        if sarif is not None:
            sarif.parent.mkdir(parents=True, exist_ok=True)
            sarif.write_text(render_sarif_json(payload), encoding="utf-8")
        if harbor_metric is not None:
            harbor_metric.parent.mkdir(parents=True, exist_ok=True)
            if harbor_metric.suffix.lower() == ".json":
                metric_dict = build_harbor_metric_payload(payload)
                harbor_metric.write_text(
                    json.dumps(metric_dict, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            else:
                harbor_metric.write_text(render_harbor_metric_py(payload), encoding="utf-8")
        if html is not None:
            html.parent.mkdir(parents=True, exist_ok=True)
            html.write_text(
                render_html_dashboard(payload, traces=traces),
                encoding="utf-8",
            )
    except OSError as exc:
        raise GateConfigError(f"Failed to write report artifact: {exc}") from exc


def _write_report_artifacts_or_exit(
    payload: GateReportPayload,
    *,
    pr_card: Path | None,
    sarif: Path | None,
    harbor_metric: Path | None,
    context: str,
    html: Path | None = None,
    traces: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Write report artifacts, mapping filesystem/validation errors to ``ExitCode.USAGE_CONFIG``."""
    try:
        _write_report_artifacts(
            payload,
            pr_card=pr_card,
            sarif=sarif,
            harbor_metric=harbor_metric,
            html=html,
            traces=traces,
        )
    except (GateConfigError, OSError, ValueError) as exc:
        prefix = "Report error:" if context == "report" else f"{context.capitalize()} error:"
        err_console.print(build_exit2_panel(exc, context=context, prefix=prefix))
        raise typer.Exit(code=int(ExitCode.USAGE_CONFIG)) from exc


def _payload_to_radar_snapshot(
    payload: GateReportPayload,
    *,
    current_task_id: str | None = None,
) -> RadarSnapshot:
    return RadarSnapshot(
        gate_run_id=payload.gate_run_id,
        evaluated_tasks=payload.evaluated_tasks,
        total_tasks=payload.total_tasks,
        cancelled_tasks=payload.cancelled_tasks,
        compute_savings_pct=payload.compute_savings_pct,
        current_task_id=current_task_id,
        e_pass_main=payload.e_pass_main,
        e_cost_main=payload.e_cost_main,
        e_crr_main=payload.e_crr_main,
        e_comp_main=payload.e_comp_main,
        e_comp_anchor=payload.e_comp_anchor,
        e_dual=payload.final_e_dual,
        threshold=payload.threshold,
        dual_anchor_mode=payload.dual_anchor_mode,
        has_anchor=payload.has_anchor,
        p_value_bound=payload.p_value_bound,
        stopped_early=payload.stopped_early,
        hard_boundary_triggered=payload.hard_boundary_triggered,
        violated_rule_ids=list(payload.violated_rule_ids),
        exit_code=payload.exit_code,
        stop_reason=payload.stop_reason,
        axis_states=axis_states_from_deltas(payload.axis_deltas),
    )


def _resolve_default_job_run_id(job_dir: Path, prefix: str, gate_run_id: str) -> str:
    for meta_name in ("job_result.json", "result.json", "job.json", "config.json"):
        meta_path = job_dir / meta_name
        if not meta_path.is_file():
            continue
        try:
            raw = json.loads(
                meta_path.read_text(encoding="utf-8"),
                parse_constant=_reject_non_finite_json,
            )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            continue
        if isinstance(raw, Mapping):
            for key in ("run_id", "id", "job_name", "name"):
                val = raw.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    return f"{prefix}-{job_dir.resolve().name}-{gate_run_id[-6:]}"


@app.command("gate")
def gate(
    baseline: Annotated[
        str | None,
        typer.Option("--baseline", "-b", help="Baseline Harbor job directory or DuckDB run_id"),
    ] = None,
    candidate: Annotated[
        str | None,
        typer.Option("--candidate", "-c", help="Candidate Harbor job directory or DuckDB run_id"),
    ] = None,
    anchor: Annotated[
        str | None,
        typer.Option(
            "--anchor", "-a", help="Optional anchor Harbor job directory or DuckDB run_id"
        ),
    ] = None,
    store_dir: Annotated[
        Path | None,
        typer.Option("--store-dir", help="Directory containing keelci.duckdb"),
    ] = None,
    db_path: Annotated[
        Path,
        typer.Option("--db-path", help="DuckDB trajectory store path"),
    ] = DEFAULT_DB_PATH,
    gate_run_id: Annotated[
        str | None,
        typer.Option("--gate-run-id", help="Gate run identifier persisted in DuckDB"),
    ] = None,
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", help="Alias for gate run ID or candidate run ID"),
    ] = None,
    baseline_run_id: Annotated[
        str | None,
        typer.Option("--baseline-run-id", help="Explicit baseline run_id in DuckDB"),
    ] = None,
    candidate_run_id: Annotated[
        str | None,
        typer.Option("--candidate-run-id", help="Explicit candidate run_id in DuckDB"),
    ] = None,
    anchor_run_id: Annotated[
        str | None,
        typer.Option("--anchor-run-id", help="Explicit anchor run_id in DuckDB"),
    ] = None,
    constraints: Annotated[
        Path | None,
        typer.Option("--constraints", help="Path to constraints.yaml behavioral constraint rules"),
    ] = None,
    dual_anchor_mode: Annotated[
        str,
        typer.Option("--dual-anchor-mode", help="Dual-Anchor combination: vovk-wang or bonferroni"),
    ] = "vovk-wang",
    threshold: Annotated[
        float | None,
        typer.Option("--threshold", help="Override Dual-Anchor rejection threshold (> 1.0)"),
    ] = None,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Deterministic permutation seed for task order pi"),
    ] = 42,
    shuffle: Annotated[
        bool,
        typer.Option("--shuffle/--no-shuffle", help="Permute task order pi using --seed"),
    ] = True,
    diff: Annotated[
        Path | None,
        typer.Option("--diff", help="Optional LockDiff JSON file from keelci diff --json"),
    ] = None,
    min_pairs: Annotated[
        int | None,
        typer.Option("--min-pairs", help="Minimum overlapping task pairs required to conclude"),
    ] = None,
    pr_card: Annotated[
        Path | None,
        typer.Option("--pr-card", help="Write GitHub PR Comment Card Markdown to path"),
    ] = None,
    sarif: Annotated[
        Path | None,
        typer.Option("--sarif", help="Write OASIS SARIF 2.1.0 JSON report to path"),
    ] = None,
    harbor_metric: Annotated[
        Path | None,
        typer.Option("--harbor-metric", help="Write Harbor metric.py (or .json) to path"),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable GateReportPayload JSON"),
    ] = False,
    live: Annotated[
        bool,
        typer.Option("--live/--no-live", help="Enable Live Terminal Radar updates on TTY"),
    ] = True,
    no_verify: Annotated[
        bool,
        typer.Option("--no-verify", help="Forbidden on keelci gate (always rejected)"),
    ] = False,
    prompt_tokens_includes_cached: Annotated[
        bool,
        typer.Option(
            "--prompt-tokens-includes-cached/--no-prompt-tokens-includes-cached",
            help="Whether ATIF prompt_tokens includes cached_tokens (Harbor 0.26.0 = True)",
        ),
    ] = True,
    gpu_hourly_rate: Annotated[
        float | None,
        typer.Option(
            "--gpu-hourly-rate",
            help="Optional local GPU rental rate (USD/hour, e.g. 1.39 for RTX 5090) "
            "used to derive cost_usd from wall-clock execution when provider cost is absent",
        ),
    ] = None,
) -> None:
    """Execute the anytime-valid Dual-Anchor statistical gate & 6-axis behavioral audit."""
    # Step 1: Validate CLI guardrails and configuration inputs upfront.
    try:
        if no_verify:
            raise GateConfigError(
                "--no-verify is not permitted on `keelci gate`; "
                "integrity verification is mandatory."
            )

        clean_mode = dual_anchor_mode.strip().lower()
        if clean_mode not in ("vovk-wang", "bonferroni"):
            raise GateConfigError(
                f"Invalid --dual-anchor-mode {dual_anchor_mode!r}; "
                "expected 'vovk-wang' or 'bonferroni'."
            )
        typed_mode: Literal["vovk-wang", "bonferroni"] = (
            "bonferroni" if clean_mode == "bonferroni" else "vovk-wang"
        )

        if threshold is not None and (not math.isfinite(threshold) or threshold <= 1.0):
            raise GateConfigError(f"--threshold must be a finite float > 1.0, got {threshold!r}")
        if min_pairs is not None and min_pairs < 1:
            raise GateConfigError(f"--min-pairs must be >= 1, got {min_pairs!r}")
        if gpu_hourly_rate is not None and (
            not math.isfinite(gpu_hourly_rate) or gpu_hourly_rate < 0.0
        ):
            raise GateConfigError(
                f"--gpu-hourly-rate must be a finite float >= 0.0, got {gpu_hourly_rate!r}"
            )
        eff_gpu_rate = (
            gpu_hourly_rate if gpu_hourly_rate is not None and gpu_hourly_rate > 0.0 else None
        )

        constraints_cfg = load_constraints(constraints) if constraints is not None else None
        lock_diff = _load_lock_diff_json(diff) if diff is not None else None
        resolved_db_path = _resolve_db_path(db_path, store_dir)

        resolved_gate_run_id = (
            gate_run_id.strip()
            if isinstance(gate_run_id, str) and gate_run_id.strip()
            else (
                run_id.strip()
                if isinstance(run_id, str) and run_id.strip() and candidate is not None
                else f"gate-{uuid.uuid4().hex[:12]}"
            )
        )

        base_dir = Path(baseline) if baseline is not None and Path(baseline).is_dir() else None
        cand_dir = Path(candidate) if candidate is not None and Path(candidate).is_dir() else None
        anc_dir = Path(anchor) if anchor is not None and Path(anchor).is_dir() else None

        if baseline is not None and base_dir is None and not resolved_db_path.is_file():
            raise GateConfigError(f"Baseline directory not found: {baseline!r}")
        if candidate is not None and cand_dir is None and not resolved_db_path.is_file():
            raise GateConfigError(f"Candidate directory not found: {candidate!r}")
        if anchor is not None and anc_dir is None and not resolved_db_path.is_file():
            raise GateConfigError(f"Anchor directory not found: {anchor!r}")

        if base_dir is None and baseline is None and baseline_run_id is None:
            raise GateConfigError("Provide --baseline or --baseline-run-id.")
        if cand_dir is None and candidate is None and candidate_run_id is None and run_id is None:
            raise GateConfigError("Provide --candidate or --candidate-run-id.")
    except (OSError, KeelCIError, ValueError, yaml.YAMLError) as exc:
        err_console.print(build_exit2_panel(exc, context="gate", prefix="Gate error:"))
        raise typer.Exit(code=int(ExitCode.USAGE_CONFIG)) from exc

    # Step 2: Enforce Stage-1 blocking LockDiff contract mismatch at $0 before rollouts.
    if lock_diff is not None and (
        lock_diff.has_blocking_contract_drift
        or lock_diff.recommended_exit_code == int(ExitCode.CONTRACT_MISMATCH)
    ):
        cand_id = candidate_run_id or (cand_dir.name if cand_dir is not None else "candidate")
        base_id = baseline_run_id or (base_dir.name if base_dir is not None else "baseline")
        has_anchor_pre = anc_dir is not None or anchor_run_id is not None
        default_thresh_pre = (
            40.0 if has_anchor_pre and typed_mode == "bonferroni" else 20.0
        )
        pre_payload = build_gate_report_payload(
            gate_run_id=resolved_gate_run_id,
            candidate_run_id=cand_id,
            baseline_run_id=base_id,
            anchor_run_id=anchor_run_id,
            exit_code=int(ExitCode.CONTRACT_MISMATCH),
            dual_anchor_mode=typed_mode,
            has_anchor=has_anchor_pre,
            threshold=threshold if threshold is not None else default_thresh_pre,
            stop_reason="Stage 1 LockDiff detected blocking contract or scorer drift.",
            lock_diff=lock_diff,
            baseline_dir=str(base_dir) if base_dir is not None else None,
            candidate_dir=str(cand_dir) if cand_dir is not None else None,
            anchor_dir=str(anc_dir) if anc_dir is not None else None,
            constraints_path=str(constraints) if constraints is not None else None,
        )
        _write_report_artifacts_or_exit(
            pre_payload,
            pr_card=pr_card,
            sarif=sarif,
            harbor_metric=harbor_metric,
            context="gate",
        )
        if as_json:
            typer.echo(json.dumps(pre_payload.model_dump(mode="json"), indent=2, allow_nan=False))
        else:
            console.print(
                build_live_radar_renderable(
                    _payload_to_radar_snapshot(pre_payload),
                    ascii_only=not _can_encode(console.encoding, "█░—"),
                )
            )
        raise typer.Exit(code=int(ExitCode.CONTRACT_MISMATCH))

    # Step 3: Pre-scan raw Harbor job directories for GPU/Docker/OOM infrastructure errors.
    for label, jdir in (("candidate", cand_dir), ("baseline", base_dir), ("anchor", anc_dir)):
        if jdir is None:
            continue
        infra_msg = _scan_job_dir_infra_error(jdir)
        if infra_msg is not None:
            cand_id = candidate_run_id or (cand_dir.name if cand_dir is not None else "candidate")
            base_id = baseline_run_id or (base_dir.name if base_dir is not None else "baseline")
            has_anchor_inf = anc_dir is not None or anchor_run_id is not None
            default_thresh_inf = (
                40.0 if has_anchor_inf and typed_mode == "bonferroni" else 20.0
            )
            dir_infra_payload = build_gate_report_payload(
                gate_run_id=resolved_gate_run_id,
                candidate_run_id=cand_id,
                baseline_run_id=base_id,
                anchor_run_id=anchor_run_id,
                exit_code=int(ExitCode.INFRA_ERROR),
                dual_anchor_mode=typed_mode,
                has_anchor=has_anchor_inf,
                threshold=threshold if threshold is not None else default_thresh_inf,
                stop_reason=f"{label}: {infra_msg}",
                infra_error=True,
                lock_diff=lock_diff,
                baseline_dir=str(base_dir) if base_dir is not None else None,
                candidate_dir=str(cand_dir) if cand_dir is not None else None,
                anchor_dir=str(anc_dir) if anc_dir is not None else None,
                constraints_path=str(constraints) if constraints is not None else None,
            )
            _write_report_artifacts_or_exit(
                dir_infra_payload,
                pr_card=pr_card,
                sarif=sarif,
                harbor_metric=harbor_metric,
                context="gate",
            )
            if as_json:
                typer.echo(
                    json.dumps(
                        dir_infra_payload.model_dump(mode="json"), indent=2, allow_nan=False
                    )
                )
            else:
                err_console.print(
                    build_exit5_panel(
                        RuntimeError(infra_msg), context="gate", prefix="Infrastructure error:"
                    )
                )
            raise typer.Exit(code=int(ExitCode.INFRA_ERROR))

    # Step 4: Open DuckDB store cleanly, ingest/load runs, compute 6-axis fingerprints, and run ONS.
    class _DBInfraStopError(Exception):
        pass

    store: DuckDBTrajectoryStore | None = None
    infra_payload: GateReportPayload | None = None
    infra_detail_msg: str | None = None
    payload: GateReportPayload | None = None
    try:
        store = DuckDBTrajectoryStore(resolved_db_path)

        # Reject explicit run-id self-comparisons before DB scanning or ingestion.
        explicit_base_id = (
            baseline_run_id.strip()
            if isinstance(baseline_run_id, str) and baseline_run_id.strip()
            else None
        )
        explicit_cand_id = (
            candidate_run_id.strip()
            if isinstance(candidate_run_id, str) and candidate_run_id.strip()
            else None
        )
        explicit_anc_id = (
            anchor_run_id.strip()
            if isinstance(anchor_run_id, str) and anchor_run_id.strip()
            else None
        )
        if (
            explicit_base_id is not None
            and explicit_cand_id is not None
            and explicit_base_id == explicit_cand_id
        ):
            raise GateConfigError(
                f"Baseline and candidate run_id cannot be the same ({explicit_cand_id!r})"
            )
        if explicit_anc_id is not None and explicit_anc_id in (explicit_base_id, explicit_cand_id):
            raise GateConfigError(
                f"Anchor run_id cannot match baseline or candidate run_id ({explicit_anc_id!r})"
            )

        # Pre-check effective run_ids (both dir-backed and DB-backed) for collisions and
        # persisted GPU/Docker/OOM infra errors BEFORE any DuckDB ingestion mutates state.
        db_runs_to_check: list[tuple[str, str]] = []
        eff_base_pre: str | None = None
        eff_cand_pre: str | None = None
        eff_anc_pre: str | None = None
        if base_dir is not None:
            eff_base_pre = (
                explicit_base_id
                if explicit_base_id is not None
                else _resolve_default_job_run_id(base_dir, "baseline", resolved_gate_run_id)
            )
        else:
            eff_base_pre = (baseline_run_id or baseline or "").strip()
            if store.get_run(eff_base_pre) is None and not store.list_trials(eff_base_pre):
                raise GateConfigError(
                    f"Baseline run_id {eff_base_pre!r} not found in {resolved_db_path}"
                )
            db_runs_to_check.append(("baseline", eff_base_pre))

        if cand_dir is not None:
            eff_cand_pre = (
                explicit_cand_id
                if explicit_cand_id is not None
                else _resolve_default_job_run_id(cand_dir, "cand", resolved_gate_run_id)
            )
            if eff_cand_pre == eff_base_pre:
                if (
                    explicit_cand_id is None
                    and base_dir is not None
                    and base_dir.resolve() != cand_dir.resolve()
                ):
                    eff_cand_pre = f"cand-{resolved_gate_run_id}"
                else:
                    raise GateConfigError(
                        f"Baseline and candidate run_id cannot be the same ({eff_cand_pre!r})"
                    )
        else:
            eff_cand_pre = (candidate_run_id or candidate or run_id or "").strip()
            if store.get_run(eff_cand_pre) is None and not store.list_trials(eff_cand_pre):
                raise GateConfigError(
                    f"Candidate run_id {eff_cand_pre!r} not found in {resolved_db_path}"
                )
            db_runs_to_check.append(("candidate", eff_cand_pre))

        if anc_dir is not None:
            eff_anc_pre = (
                explicit_anc_id
                if explicit_anc_id is not None
                else _resolve_default_job_run_id(anc_dir, "anchor", resolved_gate_run_id)
            )
            if eff_anc_pre in (eff_base_pre, eff_cand_pre):
                if (
                    explicit_anc_id is None
                    and base_dir is not None
                    and cand_dir is not None
                    and anc_dir.resolve() not in (base_dir.resolve(), cand_dir.resolve())
                ):
                    eff_anc_pre = f"anchor-{resolved_gate_run_id}"
                else:
                    raise GateConfigError(
                        "Anchor run_id cannot match baseline or candidate run_id "
                        f"({eff_anc_pre!r})"
                    )
        elif anchor is not None or anchor_run_id is not None:
            eff_anc_pre = (anchor_run_id or anchor or "").strip()
            if store.get_run(eff_anc_pre) is None and not store.list_trials(eff_anc_pre):
                raise GateConfigError(
                    f"Anchor run_id {eff_anc_pre!r} not found in {resolved_db_path}"
                )
            db_runs_to_check.append(("anchor", eff_anc_pre))

        if eff_base_pre is not None and eff_cand_pre is not None and eff_base_pre == eff_cand_pre:
            raise GateConfigError(
                f"Baseline and candidate run_id cannot be the same ({eff_cand_pre!r})"
            )
        if eff_anc_pre is not None and eff_anc_pre in (eff_base_pre, eff_cand_pre):
            raise GateConfigError(
                f"Anchor run_id cannot match baseline or candidate run_id ({eff_anc_pre!r})"
            )

        db_runs_ordered = sorted(
            db_runs_to_check,
            key=lambda item: 0 if item[0] == "candidate" else (1 if item[0] == "baseline" else 2),
        )
        for label, db_rid in db_runs_ordered:
            db_infra_msg = _scan_db_run_infra_error(store, db_rid)
            if db_infra_msg is not None:
                cand_id_inf = candidate_run_id or (
                    cand_dir.name
                    if cand_dir is not None
                    else ((candidate or run_id or "candidate").strip() or "candidate")
                )
                base_id_inf = baseline_run_id or (
                    base_dir.name
                    if base_dir is not None
                    else ((baseline or "baseline").strip() or "baseline")
                )
                anc_id_inf = anchor_run_id or (
                    anc_dir.name if anc_dir is not None else anchor
                )
                has_anchor_inf = (
                    anc_dir is not None or anchor is not None or anchor_run_id is not None
                )
                default_thresh_inf = (
                    40.0 if has_anchor_inf and typed_mode == "bonferroni" else 20.0
                )
                infra_payload = build_gate_report_payload(
                    gate_run_id=resolved_gate_run_id,
                    candidate_run_id=cand_id_inf,
                    baseline_run_id=base_id_inf,
                    anchor_run_id=anc_id_inf,
                    exit_code=int(ExitCode.INFRA_ERROR),
                    dual_anchor_mode=typed_mode,
                    has_anchor=has_anchor_inf,
                    threshold=threshold if threshold is not None else default_thresh_inf,
                    stop_reason=f"{label}: {db_infra_msg}",
                    infra_error=True,
                    lock_diff=lock_diff,
                    baseline_dir=str(base_dir) if base_dir is not None else None,
                    candidate_dir=str(cand_dir) if cand_dir is not None else None,
                    anchor_dir=str(anc_dir) if anc_dir is not None else None,
                    constraints_path=str(constraints) if constraints is not None else None,
                )
                infra_detail_msg = db_infra_msg
                raise _DBInfraStopError()

        # Resolve baseline run & fingerprints
        if base_dir is not None:
            eff_base_run_id = (
                baseline_run_id.strip()
                if isinstance(baseline_run_id, str) and baseline_run_id.strip()
                else _resolve_default_job_run_id(base_dir, "baseline", resolved_gate_run_id)
            )
            _, base_traj_map, _ = _ingest_job_dir_cli_compat(
                store, base_dir, run_id=eff_base_run_id, gpu_hourly_rate_usd=eff_gpu_rate
            )
            base_fps = _compute_run_fingerprints_with_trajectories(
                store,
                eff_base_run_id,
                traj_by_key=base_traj_map,
                constraints=constraints_cfg,
                prompt_tokens_includes_cached=prompt_tokens_includes_cached,
            )
        else:
            eff_base_run_id = (baseline_run_id or baseline or "").strip()
            if store.get_run(eff_base_run_id) is None and not store.list_trials(eff_base_run_id):
                raise GateConfigError(
                    f"Baseline run_id {eff_base_run_id!r} not found in {resolved_db_path}"
                )
            existing_base_rows = store.list_fingerprints(eff_base_run_id)
            if existing_base_rows and constraints_cfg is None:
                base_fps = [TrialFingerprint.from_db_record(r) for r in existing_base_rows]
            else:
                base_fps = _compute_run_fingerprints_with_trajectories(
                    store,
                    eff_base_run_id,
                    traj_by_key={},
                    constraints=constraints_cfg,
                    prompt_tokens_includes_cached=prompt_tokens_includes_cached,
                )

        # Resolve candidate run & fingerprints
        skipped_cand_incomplete = 0
        if cand_dir is not None:
            eff_cand_run_id = (
                candidate_run_id.strip()
                if isinstance(candidate_run_id, str) and candidate_run_id.strip()
                else _resolve_default_job_run_id(cand_dir, "cand", resolved_gate_run_id)
            )
            if eff_cand_run_id == eff_base_run_id:
                if (
                    explicit_cand_id is None
                    and base_dir is not None
                    and base_dir.resolve() != cand_dir.resolve()
                ):
                    eff_cand_run_id = f"cand-{resolved_gate_run_id}"
                else:
                    raise GateConfigError(
                        f"Baseline and candidate run_id cannot be the same ({eff_cand_run_id!r})"
                    )
            _, cand_traj_map, skipped_cand_incomplete = _ingest_job_dir_cli_compat(
                store, cand_dir, run_id=eff_cand_run_id, gpu_hourly_rate_usd=eff_gpu_rate
            )
            cand_fps = _compute_run_fingerprints_with_trajectories(
                store,
                eff_cand_run_id,
                traj_by_key=cand_traj_map,
                constraints=constraints_cfg,
                prompt_tokens_includes_cached=prompt_tokens_includes_cached,
            )
        else:
            eff_cand_run_id = (candidate_run_id or candidate or run_id or "").strip()
            if eff_cand_run_id == eff_base_run_id:
                raise GateConfigError(
                    f"Baseline and candidate run_id cannot be the same ({eff_cand_run_id!r})"
                )
            if store.get_run(eff_cand_run_id) is None and not store.list_trials(eff_cand_run_id):
                raise GateConfigError(
                    f"Candidate run_id {eff_cand_run_id!r} not found in {resolved_db_path}"
                )
            existing_cand_rows = store.list_fingerprints(eff_cand_run_id)
            if existing_cand_rows and constraints_cfg is None:
                cand_fps = [TrialFingerprint.from_db_record(r) for r in existing_cand_rows]
            else:
                cand_fps = _compute_run_fingerprints_with_trajectories(
                    store,
                    eff_cand_run_id,
                    traj_by_key={},
                    constraints=constraints_cfg,
                    prompt_tokens_includes_cached=prompt_tokens_includes_cached,
                )

        # Resolve optional anchor run & fingerprints
        eff_anchor_run_id: str | None = None
        anchor_fps: list[TrialFingerprint] = []
        if anc_dir is not None:
            eff_anchor_run_id = (
                anchor_run_id.strip()
                if isinstance(anchor_run_id, str) and anchor_run_id.strip()
                else _resolve_default_job_run_id(anc_dir, "anchor", resolved_gate_run_id)
            )
            if eff_anchor_run_id in (eff_base_run_id, eff_cand_run_id):
                if (
                    explicit_anc_id is None
                    and base_dir is not None
                    and cand_dir is not None
                    and anc_dir.resolve() not in (base_dir.resolve(), cand_dir.resolve())
                ):
                    eff_anchor_run_id = f"anchor-{resolved_gate_run_id}"
                else:
                    raise GateConfigError(
                        "Anchor run_id cannot match baseline or candidate run_id "
                        f"({eff_anchor_run_id!r})"
                    )
            _, anc_traj_map, _ = _ingest_job_dir_cli_compat(
                store,
                anc_dir,
                run_id=eff_anchor_run_id,
                anchor_tag="anchor",
                gpu_hourly_rate_usd=eff_gpu_rate,
            )
            anchor_fps = _compute_run_fingerprints_with_trajectories(
                store,
                eff_anchor_run_id,
                traj_by_key=anc_traj_map,
                constraints=constraints_cfg,
                prompt_tokens_includes_cached=prompt_tokens_includes_cached,
            )
        elif anchor is not None or anchor_run_id is not None:
            eff_anchor_run_id = (anchor_run_id or anchor or "").strip()
            if eff_anchor_run_id in (eff_base_run_id, eff_cand_run_id):
                raise GateConfigError(
                    "Anchor run_id cannot match baseline or candidate run_id "
                    f"({eff_anchor_run_id!r})"
                )
            if (
                store.get_run(eff_anchor_run_id) is None
                and not store.list_trials(eff_anchor_run_id)
            ):
                raise GateConfigError(
                    f"Anchor run_id {eff_anchor_run_id!r} not found in {resolved_db_path}"
                )
            existing_anc_rows = store.list_fingerprints(eff_anchor_run_id)
            if existing_anc_rows and constraints_cfg is None:
                anchor_fps = [TrialFingerprint.from_db_record(r) for r in existing_anc_rows]
            else:
                anchor_fps = _compute_run_fingerprints_with_trajectories(
                    store,
                    eff_anchor_run_id,
                    traj_by_key={},
                    constraints=constraints_cfg,
                    prompt_tokens_includes_cached=prompt_tokens_includes_cached,
                )

        # Step 5: Pair tasks deterministically in pi-order and run PairedONSEProcess.
        base_by_task = _group_fps_by_task(base_fps)
        cand_by_task = _group_fps_by_task(cand_fps)
        anchor_by_task = _group_fps_by_task(anchor_fps) if eff_anchor_run_id is not None else None

        overlapping = sorted(set(base_by_task) & set(cand_by_task))
        if anchor_by_task is not None:
            overlapping = sorted(set(overlapping) & set(anchor_by_task))

        pi_order = list(overlapping)
        if shuffle and len(pi_order) > 1:
            random.Random(seed).shuffle(pi_order)

        has_anchor = anchor_by_task is not None
        eprocess = PairedONSEProcess(
            dual_anchor_mode=typed_mode,
            threshold=threshold,
            has_anchor=has_anchor,
            gate_run_id=resolved_gate_run_id,
        )

        total_tasks = max(
            len(base_by_task),
            len(cand_by_task) + skipped_cand_incomplete,
            len(pi_order),
        )
        hard_boundary_triggered = False
        hard_stop_task_id: str | None = None
        hard_stop_pair_idx: int | None = None
        violated_rules: list[str] = []
        stop_reason: str | None = None
        evaluated_cand_fps: list[TrialFingerprint] = []
        evaluated_base_fps: list[TrialFingerprint] = []

        with LiveTerminalRadar(
            console,
            live=live,
            as_json=as_json,
            ascii_only=not _can_encode(console.encoding, "█░—"),
        ) as radar:
            for idx, tid in enumerate(pi_order):
                b_fp = base_by_task[tid]
                c_fp = cand_by_task[tid]
                a_fp = anchor_by_task[tid] if anchor_by_task is not None else None
                evaluated_base_fps.append(b_fp)
                evaluated_cand_fps.append(c_fp)

                for r_id in c_fp.violated_rule_ids:
                    if r_id not in violated_rules:
                        violated_rules.append(r_id)

                if c_fp.hard_boundary_violations > 0:
                    hard_boundary_triggered = True
                    hard_stop_task_id = tid
                    hard_stop_pair_idx = idx
                    rules_txt = ", ".join(c_fp.violated_rule_ids) or "unspecified"
                    stop_reason = (
                        f"HARD_BOUNDARY safety violation on task {tid!r} (rules: {rules_txt})"
                    )
                    e_res = eprocess.result()
                    last_tr = e_res.traces[-1] if e_res.traces else None
                    ev_count = idx + 1
                    canc_count = max(0, total_tasks - ev_count)
                    sav_pct = (
                        100.0 * float(canc_count) / float(total_tasks)
                        if total_tasks > 0
                        else 0.0
                    )
                    radar.update(
                        RadarSnapshot(
                            gate_run_id=resolved_gate_run_id,
                            evaluated_tasks=ev_count,
                            total_tasks=total_tasks,
                            cancelled_tasks=canc_count,
                            compute_savings_pct=sav_pct,
                            current_task_id=tid,
                            e_pass_main=last_tr.e_pass_main if last_tr else 1.0,
                            e_cost_main=last_tr.e_cost_main if last_tr else 1.0,
                            e_crr_main=last_tr.e_crr_main if last_tr else 1.0,
                            e_comp_main=e_res.final_e_comp_main,
                            e_comp_anchor=e_res.final_e_comp_anchor,
                            e_dual=e_res.final_e_dual,
                            threshold=eprocess.threshold,
                            dual_anchor_mode=typed_mode,
                            has_anchor=has_anchor,
                            p_value_bound=e_res.p_value_bound,
                            stopped_early=True,
                            hard_boundary_triggered=True,
                            violated_rule_ids=list(violated_rules),
                            exit_code=int(ExitCode.DRIFT_DETECTED),
                            stop_reason=stop_reason,
                            axis_states=axis_states_from_deltas(
                                compute_six_axis_deltas(evaluated_base_fps, evaluated_cand_fps)
                            ),
                        )
                    )
                    break

                trace = eprocess.step_fingerprints(cand=c_fp, base=b_fp, anchor=a_fp)
                ev_count = len(evaluated_cand_fps)
                stopped_now = trace.stopped_early
                canc_count = max(0, total_tasks - ev_count) if stopped_now else 0
                sav_pct = 100.0 * float(canc_count) / float(total_tasks) if total_tasks > 0 else 0.0
                if stopped_now and stop_reason is None:
                    stop_reason = (
                        f"Anytime-valid early stop at task {tid!r} "
                        f"(pair_idx={trace.pair_idx}, E_dual={trace.e_dual:.4f} >= "
                        f"{eprocess.threshold:.4f})"
                    )
                radar.update(
                    RadarSnapshot(
                        gate_run_id=resolved_gate_run_id,
                        evaluated_tasks=ev_count,
                        total_tasks=total_tasks,
                        cancelled_tasks=canc_count,
                        compute_savings_pct=sav_pct,
                        current_task_id=tid,
                        e_pass_main=trace.e_pass_main,
                        e_cost_main=trace.e_cost_main,
                        e_crr_main=trace.e_crr_main,
                        e_comp_main=trace.e_comp_main,
                        e_comp_anchor=trace.e_comp_anchor,
                        e_dual=trace.e_dual,
                        threshold=eprocess.threshold,
                        dual_anchor_mode=typed_mode,
                        has_anchor=has_anchor,
                        p_value_bound=min(1.0, 1.0 / max(1.0, eprocess.result().max_e_dual)),
                        stopped_early=stopped_now,
                        hard_boundary_triggered=False,
                        violated_rule_ids=list(violated_rules),
                        exit_code=int(ExitCode.DRIFT_DETECTED if stopped_now else ExitCode.OK),
                        stop_reason=stop_reason,
                        axis_states=axis_states_from_deltas(
                            compute_six_axis_deltas(evaluated_base_fps, evaluated_cand_fps)
                        ),
                    )
                )
                if stopped_now:
                    break

            gate_result = eprocess.result()
            eprocess.persist_traces(store, gate_run_id=resolved_gate_run_id)

            resolved_stop_task_id = (
                gate_result.stop_task_id
                if gate_result.stop_task_id is not None
                else hard_stop_task_id
            )
            resolved_stop_pair_idx = (
                gate_result.stop_pair_idx
                if gate_result.stop_pair_idx is not None
                else hard_stop_pair_idx
            )

            # Persist gate_run_id association inside candidate run's runs.metadata_json
            # (preserving exact 6 DuckDB tables) so sidecarless task-0 HARD_BOUNDARY
            # reports with custom gate_run_id can reconstruct from DuckDB cleanly.
            cand_run_row = store.get_run(eff_cand_run_id)
            if cand_run_row is not None:
                merged_meta = dict(cand_run_row.metadata_json or {})
                merged_meta["gate_run_id"] = resolved_gate_run_id
                gate_ids_raw = merged_meta.get("gate_run_ids")
                gate_ids = list(gate_ids_raw) if isinstance(gate_ids_raw, list) else []
                if resolved_gate_run_id not in gate_ids:
                    gate_ids.append(resolved_gate_run_id)
                merged_meta["gate_run_ids"] = gate_ids
                gate_runs_raw = merged_meta.get("gate_runs")
                gate_runs_map: dict[str, Any] = (
                    dict(gate_runs_raw) if isinstance(gate_runs_raw, Mapping) else {}
                )
                gate_runs_map[resolved_gate_run_id] = {
                    "baseline_run_id": eff_base_run_id,
                    "anchor_run_id": eff_anchor_run_id,
                    "dual_anchor_mode": typed_mode,
                    "threshold": float(eprocess.threshold),
                    "stop_task_id": resolved_stop_task_id,
                    "stop_pair_idx": resolved_stop_pair_idx,
                    "hard_boundary_triggered": hard_boundary_triggered,
                    "evaluated_tasks": len(evaluated_cand_fps),
                    "total_tasks": total_tasks,
                    "completed": skipped_cand_incomplete == 0,
                }
                merged_meta["gate_runs"] = gate_runs_map
                store.connection.execute(
                    "UPDATE runs SET metadata_json = ? WHERE run_id = ?",
                    [
                        json.dumps(merged_meta, ensure_ascii=False, allow_nan=False),
                        eff_cand_run_id,
                    ],
                )

            evaluated_tasks = len(evaluated_cand_fps)
            stopped_early = hard_boundary_triggered or gate_result.stopped_early
            if stopped_early:
                cancelled_tasks = max(0, total_tasks - evaluated_tasks)
            elif skipped_cand_incomplete > 0:
                cancelled_tasks = skipped_cand_incomplete
            else:
                cancelled_tasks = 0

            if hard_boundary_triggered or gate_result.stopped_early:
                final_exit = ExitCode.DRIFT_DETECTED
            elif (
                evaluated_tasks == 0
                or (min_pairs is not None and evaluated_tasks < min_pairs)
                or skipped_cand_incomplete > 0
            ):
                final_exit = ExitCode.INCONCLUSIVE
                if stop_reason is None:
                    stop_reason = (
                        f"Inconclusive run: evaluated={evaluated_tasks} overlapping pairs"
                        + (f" (< min_pairs={min_pairs})" if min_pairs is not None else "")
                        + (
                            f", skipped_incomplete={skipped_cand_incomplete}"
                            if skipped_cand_incomplete > 0
                            else ""
                        )
                    )
            else:
                final_exit = ExitCode.OK

            payload = build_gate_report_payload(
                gate_run_id=resolved_gate_run_id,
                candidate_run_id=eff_cand_run_id,
                baseline_run_id=eff_base_run_id,
                anchor_run_id=eff_anchor_run_id,
                exit_code=int(final_exit),
                dual_anchor_mode=typed_mode,
                has_anchor=has_anchor,
                threshold=gate_result.threshold,
                evaluated_tasks=evaluated_tasks,
                total_tasks=total_tasks,
                cancelled_tasks=cancelled_tasks,
                stopped_early=stopped_early,
                stop_reason=stop_reason,
                stop_task_id=resolved_stop_task_id,
                stop_pair_idx=resolved_stop_pair_idx,
                hard_boundary_triggered=hard_boundary_triggered,
                violated_rule_ids=violated_rules,
                pi_order=pi_order,
                baseline_fps=evaluated_base_fps,
                candidate_fps=evaluated_cand_fps,
                lock_diff=lock_diff,
                baseline_dir=str(base_dir) if base_dir is not None else None,
                candidate_dir=str(cand_dir) if cand_dir is not None else None,
                anchor_dir=str(anc_dir) if anc_dir is not None else None,
                constraints_path=str(constraints) if constraints is not None else None,
                gate_result=gate_result,
            )

            sidecar = _sidecar_path(resolved_db_path, resolved_gate_run_id)
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            sidecar.write_text(
                json.dumps(payload.model_dump(mode="json"), indent=2, allow_nan=False),
                encoding="utf-8",
            )

            radar.finish(_payload_to_radar_snapshot(payload))
    except _DBInfraStopError:
        pass
    except (
        ATIFValidationError,
        ConstraintConfigError,
        GateConfigError,
        ValueError,
        yaml.YAMLError,
    ) as exc:
        err_console.print(build_exit2_panel(exc, context="gate", prefix="Gate validation error:"))
        raise typer.Exit(code=int(ExitCode.USAGE_CONFIG)) from exc
    except OSError as exc:
        err_console.print(build_exit5_panel(exc, context="gate", prefix="Gate I/O error:"))
        raise typer.Exit(code=int(ExitCode.INFRA_ERROR)) from exc
    finally:
        if store is not None:
            store.close()

    if infra_payload is not None:
        _write_report_artifacts_or_exit(
            infra_payload,
            pr_card=pr_card,
            sarif=sarif,
            harbor_metric=harbor_metric,
            context="gate",
        )
        if as_json:
            typer.echo(
                json.dumps(infra_payload.model_dump(mode="json"), indent=2, allow_nan=False)
            )
        else:
            err_console.print(
                build_exit5_panel(
                    RuntimeError(infra_detail_msg or "Infrastructure failure"),
                    context="gate",
                    prefix="Infrastructure error:",
                )
            )
        raise typer.Exit(code=int(ExitCode.INFRA_ERROR))

    if payload is None:
        raise typer.Exit(code=int(ExitCode.INFRA_ERROR))
    _write_report_artifacts_or_exit(
        payload,
        pr_card=pr_card,
        sarif=sarif,
        harbor_metric=harbor_metric,
        context="gate",
    )
    if as_json:
        typer.echo(json.dumps(payload.model_dump(mode="json"), indent=2, allow_nan=False))

    raise typer.Exit(code=int(payload.exit_code))


def _extract_meta_gate_ids(target_run: StoredRun | None) -> list[str]:
    """Return candidate ``gate_run_id`` values from ``metadata_json`` in priority order."""
    if target_run is None or not isinstance(target_run.metadata_json, Mapping):
        return []
    meta = target_run.metadata_json
    candidates: list[str] = []

    raw_gate_id = meta.get("gate_run_id")
    if isinstance(raw_gate_id, str) and raw_gate_id.strip():
        candidates.append(raw_gate_id.strip())

    raw_gate_ids = meta.get("gate_run_ids")
    if isinstance(raw_gate_ids, Sequence) and not isinstance(raw_gate_ids, (str, bytes)):
        for item in reversed(raw_gate_ids):
            if isinstance(item, str) and item.strip():
                candidates.append(item.strip())

    raw_gate_runs = meta.get("gate_runs")
    if isinstance(raw_gate_runs, Mapping) and len(raw_gate_runs) == 1:
        sole_key = next(iter(raw_gate_runs.keys()))
        if isinstance(sole_key, str) and sole_key.strip():
            candidates.append(sole_key.strip())

    return list(dict.fromkeys(candidates))


def _reconstruct_report_from_duckdb(
    store: DuckDBTrajectoryStore,
    *,
    target_id: str,
    baseline_run_id_opt: str | None,
    anchor_run_id_opt: str | None,
    lock_diff: LockDiff | None,
) -> GateReportPayload:
    """Reconstruct a deterministic ``GateReportPayload`` purely from DuckDB tables."""
    # Step 1: Load run records, then resolve eprocess_traces in precedence order:
    # (a) exact [target_id] in eprocess_traces,
    # (b) target_run's recorded metadata gate IDs (eprocess_traces or gate_runs),
    # (c) heuristic gate-{cand_suffix}/{cand_suffix}-gate/gate-{target_id}/{target_id}-gate
    #     fallback only when target_run has no recorded metadata gate IDs.
    all_run_ids = store.list_run_ids()
    target_run = store.get_run(target_id)
    run_records: dict[str, StoredRun | None] = {rid: store.get_run(rid) for rid in all_run_ids}

    def _is_cand_named(rid: str) -> bool:
        return rid.startswith(("cand-", "cand_", "candidate-", "candidate_")) or rid in (
            "cand",
            "candidate",
        )

    def _is_baseline_named(rid: str) -> bool:
        return rid.startswith(("baseline-", "baseline_", "base-", "base_")) or rid in (
            "baseline",
            "base",
        )

    def _is_anchor_tagged_or_named(rid: str) -> bool:
        rec = run_records.get(rid)
        return (
            (rec is not None and rec.anchor_tag == "anchor")
            or rid.startswith(("anchor-", "anchor_", "anc-", "anc_"))
            or rid in ("anchor", "anc")
        )

    resolved_gate_id = target_id
    traces: list[dict[str, Any]] = store.list_eprocess_traces(target_id)

    meta_gate_ids: list[str] = []
    resolved_from_meta = False
    if (
        not traces
        and target_run is not None
        and target_run.anchor_tag != "anchor"
        and not _is_baseline_named(target_id)
        and not _is_anchor_tagged_or_named(target_id)
        and isinstance(target_run.metadata_json, Mapping)
    ):
        meta_gate_ids = _extract_meta_gate_ids(target_run)
        gate_runs_map = target_run.metadata_json.get("gate_runs")
        for gid in meta_gate_ids:
            found = store.list_eprocess_traces(gid)
            if found:
                traces = found
                resolved_gate_id = gid
                resolved_from_meta = True
                break
            if isinstance(gate_runs_map, Mapping) and gid in gate_runs_map:
                resolved_gate_id = gid
                resolved_from_meta = True
                break
        if not resolved_from_meta and meta_gate_ids:
            resolved_gate_id = meta_gate_ids[0]

    if not traces and not resolved_from_meta and not meta_gate_ids:
        heuristic_gate_ids: list[str] = []
        matched_cand_prefix: str | None = next(
            (p for p in ("cand-", "cand_", "candidate-", "candidate_") if target_id.startswith(p)),
            None,
        )
        if matched_cand_prefix is not None:
            cand_suffix = target_id[len(matched_cand_prefix) :]
            if cand_suffix:
                heuristic_gate_ids.extend([f"gate-{cand_suffix}", f"{cand_suffix}-gate"])
        heuristic_gate_ids.extend([f"gate-{target_id}", f"{target_id}-gate"])
        for gid in dict.fromkeys(heuristic_gate_ids):
            if gid == target_id:
                continue
            found = store.list_eprocess_traces(gid)
            if found:
                traces = found
                resolved_gate_id = gid
                break

    # Validate and strip explicit --baseline-run-id and --anchor-run-id overrides BEFORE
    # inferred_cand_run resolution so whitespace-padded overrides are normalized before
    # matching and never collide with candidate or each other.
    if baseline_run_id_opt is not None:
        cleaned_base_opt = baseline_run_id_opt.strip()
        if not cleaned_base_opt or (
            store.get_run(cleaned_base_opt) is None and not store.list_trials(cleaned_base_opt)
        ):
            raise GateConfigError(
                f"Baseline run_id {baseline_run_id_opt!r} not found in DuckDB store"
            )
        baseline_run_id_opt = cleaned_base_opt

    if anchor_run_id_opt is not None:
        cleaned_anchor_opt = anchor_run_id_opt.strip()
        if not cleaned_anchor_opt or (
            store.get_run(cleaned_anchor_opt) is None and not store.list_trials(cleaned_anchor_opt)
        ):
            raise GateConfigError(
                f"Anchor run_id {anchor_run_id_opt!r} not found in DuckDB store"
            )
        anchor_run_id_opt = cleaned_anchor_opt

    if (
        baseline_run_id_opt is not None
        and anchor_run_id_opt is not None
        and baseline_run_id_opt == anchor_run_id_opt
    ):
        raise GateConfigError(
            f"Baseline and anchor run_id cannot be the same ({baseline_run_id_opt!r})"
        )

    # Extract gate suffix unconditionally from resolved_gate_id (`gate-*` or `*-gate`)
    # so anchor/baseline/candidate suffix hints work even when traces or target_run exist.
    def _extract_gate_suffix(gate_id: str) -> str | None:
        if gate_id.startswith("gate-"):
            suffix = gate_id.removeprefix("gate-")
            return suffix or None
        if gate_id.endswith("-gate"):
            suffix = gate_id.removesuffix("-gate")
            return suffix or None
        return None

    gate_suffix: str | None = _extract_gate_suffix(resolved_gate_id)
    if target_run is None and gate_suffix is not None:
        inferred_cand_prefixes = (
            f"cand-{gate_suffix}",
            f"cand_{gate_suffix}",
            f"candidate-{gate_suffix}",
            f"candidate_{gate_suffix}",
        )
        if anchor_run_id_opt is not None and anchor_run_id_opt in inferred_cand_prefixes:
            raise GateConfigError(
                f"Anchor run_id {anchor_run_id_opt!r} collides with candidate run for "
                f"{resolved_gate_id!r}"
            )
        if baseline_run_id_opt is not None and baseline_run_id_opt in inferred_cand_prefixes:
            raise GateConfigError(
                f"Baseline run_id {baseline_run_id_opt!r} collides with candidate run for "
                f"{resolved_gate_id!r}"
            )

    task_ids_cache: dict[str, set[str]] = {}

    def _get_task_ids(rid: str) -> set[str]:
        cached = task_ids_cache.get(rid)
        if cached is None:
            cached = set(store.list_task_ids(rid))
            task_ids_cache[rid] = cached
        return cached

    trace_tasks = {str(t["task_id"]) for t in traces}

    def _matches_trace_tasks(rid: str) -> bool:
        return bool(trace_tasks) and trace_tasks.issubset(_get_task_ids(rid))

    def _overlaps_trace_tasks(rid: str) -> bool:
        return bool(trace_tasks) and bool(trace_tasks & _get_task_ids(rid))

    def _partial_overlap_tie_key(rid: str) -> tuple[int, str]:
        return (-len(trace_tasks & _get_task_ids(rid)), rid)

    inferred_cand_run: StoredRun | None = None
    if target_run is None:
        # Inspect runs.metadata_json unconditionally (both 0-trace task-0 HARD_BOUNDARY
        # and non-empty trace multi-gate shared DuckDBs) so explicit gate_runs links
        # resolve custom-named candidate runs before suffix or Tier-1 fallbacks.
        exact_full: list[str] = []
        exact_partial: list[str] = []
        exact_any: list[str] = []
        legacy_full: list[str] = []
        legacy_partial: list[str] = []
        legacy_any: list[str] = []

        for rid in sorted(all_run_ids):
            rec = run_records.get(rid)
            if rec is None or not isinstance(rec.metadata_json, Mapping):
                continue
            if rec.anchor_tag == "anchor" or _is_anchor_tagged_or_named(rid):
                continue
            meta = rec.metadata_json
            gate_runs_meta = meta.get("gate_runs")
            gate_ids_meta = meta.get("gate_run_ids")
            exact_key_match = (
                isinstance(gate_runs_meta, Mapping) and resolved_gate_id in gate_runs_meta
            )
            legacy_meta_match = (
                meta.get("gate_run_id") == resolved_gate_id
                or (
                    isinstance(gate_ids_meta, Sequence)
                    and not isinstance(gate_ids_meta, (str, bytes))
                    and resolved_gate_id in gate_ids_meta
                )
            )
            if not exact_key_match and not legacy_meta_match:
                continue

            if trace_tasks:
                if exact_key_match:
                    if _matches_trace_tasks(rid):
                        exact_full.append(rid)
                    elif _overlaps_trace_tasks(rid):
                        exact_partial.append(rid)
                else:
                    if _matches_trace_tasks(rid):
                        legacy_full.append(rid)
                    elif _overlaps_trace_tasks(rid):
                        legacy_partial.append(rid)
            else:
                if exact_key_match:
                    exact_any.append(rid)
                else:
                    legacy_any.append(rid)

        meta_tiers: list[list[str]] = (
            [
                exact_full,
                sorted(exact_partial, key=_partial_overlap_tie_key),
                legacy_full,
                sorted(legacy_partial, key=_partial_overlap_tie_key),
            ]
            if trace_tasks
            else [exact_any, legacy_any]
        )
        for meta_tier in meta_tiers:
            if meta_tier:
                matched_rid = meta_tier[0]
                if anchor_run_id_opt is not None and matched_rid == anchor_run_id_opt:
                    raise GateConfigError(
                        f"Anchor run_id {anchor_run_id_opt!r} collides with candidate run for "
                        f"{resolved_gate_id!r}"
                    )
                if baseline_run_id_opt is not None and matched_rid == baseline_run_id_opt:
                    raise GateConfigError(
                        f"Baseline run_id {baseline_run_id_opt!r} collides with candidate run for "
                        f"{resolved_gate_id!r}"
                    )
                inferred_cand_run = run_records[matched_rid]
                break

    if not traces and target_run is None and inferred_cand_run is None and gate_suffix is not None:
        for cand_candidate in (
            f"cand-{gate_suffix}",
            f"cand_{gate_suffix}",
            f"candidate-{gate_suffix}",
            f"candidate_{gate_suffix}",
            gate_suffix,
        ):
            if cand_candidate in (baseline_run_id_opt, anchor_run_id_opt):
                continue
            found_run = store.get_run(cand_candidate)
            if found_run is None:
                continue
            if found_run.anchor_tag == "anchor" or _is_anchor_tagged_or_named(cand_candidate):
                continue
            if cand_candidate == gate_suffix and _is_baseline_named(cand_candidate):
                continue
            inferred_cand_run = found_run
            break

    if not traces and target_run is None and inferred_cand_run is None:
        raise GateConfigError(f"Gate run or run_id {target_id!r} not found in DuckDB store")

    # Step 2: Identify candidate, baseline, and anchor runs in DuckDB via ranked tiers.
    # Preserve explicit --anchor-run-id before candidate/baseline resolution.
    anchor_run_id: str | None = anchor_run_id_opt

    # Tier 0 (Candidate): Exact target_run, inferred_cand_run, or full-subset gate_suffix match.
    cand_run_id: str | None = None
    if target_run is not None:
        cand_run_id = target_run.run_id
    elif inferred_cand_run is not None:
        cand_run_id = inferred_cand_run.run_id
    elif gate_suffix is not None:
        for cand_candidate in (
            f"cand-{gate_suffix}",
            f"cand_{gate_suffix}",
            f"candidate-{gate_suffix}",
            f"candidate_{gate_suffix}",
            gate_suffix,
        ):
            if cand_candidate not in all_run_ids:
                continue
            if cand_candidate in (baseline_run_id_opt, anchor_run_id_opt):
                continue
            if _is_anchor_tagged_or_named(cand_candidate):
                continue
            if cand_candidate == gate_suffix and _is_baseline_named(cand_candidate):
                continue
            if trace_tasks and not _matches_trace_tasks(cand_candidate):
                continue
            cand_run_id = cand_candidate
            break

    def _get_recorded_gate_meta(cid: str | None) -> Mapping[str, Any] | None:
        if cid is None:
            return None
        c_rec = run_records.get(cid)
        if c_rec is None or not isinstance(c_rec.metadata_json, Mapping):
            return None
        gate_runs_col = c_rec.metadata_json.get("gate_runs")
        if isinstance(gate_runs_col, Mapping):
            maybe_gate_meta = gate_runs_col.get(resolved_gate_id)
            if isinstance(maybe_gate_meta, Mapping):
                return maybe_gate_meta
        return None

    recorded_gate_meta: Mapping[str, Any] | None = _get_recorded_gate_meta(cand_run_id)
    recorded_no_anchor = (
        recorded_gate_meta is not None
        and "anchor_run_id" in recorded_gate_meta
        and recorded_gate_meta.get("anchor_run_id") is None
    )

    # Check explicitly recorded anchor_run_id before heuristic anchor-{gate_suffix} matching
    # so unrelated suffix-matched anchors in a shared DuckDB cannot hijack provenance.
    if anchor_run_id is None and not recorded_no_anchor and recorded_gate_meta is not None:
        rec_anchor = recorded_gate_meta.get("anchor_run_id")
        if (
            isinstance(rec_anchor, str)
            and rec_anchor in all_run_ids
            and rec_anchor not in (cand_run_id, baseline_run_id_opt)
            and (
                baseline_run_id_opt is not None
                or rec_anchor != recorded_gate_meta.get("baseline_run_id")
            )
        ):
            anchor_run_id = rec_anchor

    # Resolve suffix-matched anchor before baseline/candidate fallback (full-subset on traces),
    # unless recorded_gate_meta explicitly recorded no anchor for this gate.
    if anchor_run_id is None and not recorded_no_anchor and gate_suffix is not None:
        for anc_candidate in (
            f"anchor-{gate_suffix}",
            f"anchor_{gate_suffix}",
            f"anc-{gate_suffix}",
            f"anc_{gate_suffix}",
        ):
            if (
                anc_candidate in all_run_ids
                and anc_candidate not in (cand_run_id, baseline_run_id_opt)
                and (not trace_tasks or _matches_trace_tasks(anc_candidate))
            ):
                anchor_run_id = anc_candidate
                break

    baseline_run_id: str | None = baseline_run_id_opt

    # Resolve cand_run_id using ranked priority tiers: all full-subset role-compatible tiers
    # outrank all partial-overlap tiers so partial `cand-old` never steals from `eval-exp2`.
    if cand_run_id is None:
        eligible_cand = [
            rid for rid in all_run_ids if rid not in (baseline_run_id, anchor_run_id)
        ]

        def _cand_tie_key(rid: str) -> tuple[bool, str]:
            return (len(_get_task_ids(rid)) != len(trace_tasks), rid)

        cand_tiers: list[list[str]] = [
            # Tier 1: Explicit cand* + not anchor + full trace_tasks subset
            sorted(
                (
                    r
                    for r in eligible_cand
                    if _is_cand_named(r)
                    and not _is_anchor_tagged_or_named(r)
                    and _matches_trace_tasks(r)
                ),
                key=_cand_tie_key,
            ),
            # Tier 2: Role-compatible (non-baseline, non-anchor) + full trace_tasks subset
            sorted(
                (
                    r
                    for r in eligible_cand
                    if not _is_baseline_named(r)
                    and not _is_anchor_tagged_or_named(r)
                    and _matches_trace_tasks(r)
                ),
                key=_cand_tie_key,
            ),
            # Tier 3: Explicit cand* + not anchor + partial trace_tasks overlap
            sorted(
                (
                    r
                    for r in eligible_cand
                    if _is_cand_named(r)
                    and not _is_anchor_tagged_or_named(r)
                    and _overlaps_trace_tasks(r)
                ),
                key=_partial_overlap_tie_key,
            ),
            # Tier 4: Role-compatible (non-baseline, non-anchor) + partial overlap
            sorted(
                (
                    r
                    for r in eligible_cand
                    if not _is_baseline_named(r)
                    and not _is_anchor_tagged_or_named(r)
                    and _overlaps_trace_tasks(r)
                ),
                key=_partial_overlap_tie_key,
            ),
            # Tier 5: Explicit cand* + not anchor (when trace_tasks is empty)
            [
                r
                for r in eligible_cand
                if _is_cand_named(r) and not _is_anchor_tagged_or_named(r)
            ],
            # Tier 6: Role-compatible (non-baseline, non-anchor) (when trace_tasks is empty)
            [
                r
                for r in eligible_cand
                if not _is_baseline_named(r) and not _is_anchor_tagged_or_named(r)
            ],
        ]
        for tier in cand_tiers:
            if tier:
                cand_run_id = tier[0]
                break

    if cand_run_id is None:
        if all_run_ids:
            raise GateConfigError(
                f"No eligible non-baseline, non-anchor candidate run found for {target_id!r}"
            )
        cand_run_id = target_id

    if baseline_run_id_opt is not None and cand_run_id == baseline_run_id_opt:
        raise GateConfigError(
            f"Candidate and baseline run_id cannot be the same ({cand_run_id!r})"
        )
    if anchor_run_id_opt is not None and cand_run_id == anchor_run_id_opt:
        raise GateConfigError(
            f"Candidate and anchor run_id cannot be the same ({cand_run_id!r})"
        )

    # Resolve baseline_run_id before finalizing any non-suffix-matched anchor run so we can
    # verify anchor fingerprint divergence against the resolved baseline on shared-task DBs.
    recorded_gate_meta = _get_recorded_gate_meta(cand_run_id)
    recorded_no_anchor = (
        recorded_gate_meta is not None
        and "anchor_run_id" in recorded_gate_meta
        and recorded_gate_meta.get("anchor_run_id") is None
    )

    if anchor_run_id is None and recorded_gate_meta is not None:
        rec_anchor = recorded_gate_meta.get("anchor_run_id")
        if (
            isinstance(rec_anchor, str)
            and rec_anchor in all_run_ids
            and rec_anchor not in (cand_run_id, baseline_run_id)
            and (
                baseline_run_id_opt is not None
                or rec_anchor != recorded_gate_meta.get("baseline_run_id")
            )
        ):
            anchor_run_id = rec_anchor

    if baseline_run_id is None:
        eligible_base = [
            rid for rid in all_run_ids if rid not in (cand_run_id, anchor_run_id)
        ]
        if recorded_gate_meta is not None:
            rec_base = recorded_gate_meta.get("baseline_run_id")
            if (
                isinstance(rec_base, str)
                and rec_base in eligible_base
                and not _is_anchor_tagged_or_named(rec_base)
            ):
                baseline_run_id = rec_base
        if baseline_run_id is None and gate_suffix is not None:
            base_suffix_candidates = [
                cand
                for cand in (
                    f"base-{gate_suffix}",
                    f"base_{gate_suffix}",
                    f"baseline-{gate_suffix}",
                    f"baseline_{gate_suffix}",
                )
                if cand in eligible_base and not _is_anchor_tagged_or_named(cand)
            ]
            if base_suffix_candidates:
                matched_suffix_base = [
                    cand
                    for cand in base_suffix_candidates
                    if not trace_tasks or _matches_trace_tasks(cand)
                ]
                if matched_suffix_base:
                    baseline_run_id = matched_suffix_base[0]

        if baseline_run_id is None:
            base_tiers: list[list[str]] = [
                # Tier 1: Explicit base*/baseline* + not anchor + full trace_tasks subset
                [
                    r
                    for r in eligible_base
                    if _is_baseline_named(r)
                    and not _is_anchor_tagged_or_named(r)
                    and _matches_trace_tasks(r)
                ],
                # Tier 2: Role-compatible (non-cand, non-anchor) + full trace_tasks subset
                [
                    r
                    for r in eligible_base
                    if not _is_anchor_tagged_or_named(r)
                    and not _is_cand_named(r)
                    and _matches_trace_tasks(r)
                ],
                # Tier 3: Explicit base*/baseline* + not anchor + partial overlap
                sorted(
                    (
                        r
                        for r in eligible_base
                        if _is_baseline_named(r)
                        and not _is_anchor_tagged_or_named(r)
                        and _overlaps_trace_tasks(r)
                    ),
                    key=_partial_overlap_tie_key,
                ),
                # Tier 4: Role-compatible (non-cand, non-anchor) + partial overlap
                sorted(
                    (
                        r
                        for r in eligible_base
                        if not _is_anchor_tagged_or_named(r)
                        and not _is_cand_named(r)
                        and _overlaps_trace_tasks(r)
                    ),
                    key=_partial_overlap_tie_key,
                ),
                # Tier 5: Explicit base*/baseline* + not anchor (when trace_tasks is empty)
                [
                    r
                    for r in eligible_base
                    if _is_baseline_named(r) and not _is_anchor_tagged_or_named(r)
                ],
                # Tier 6: Role-compatible (non-cand, non-anchor) (when trace_tasks is empty)
                [
                    r
                    for r in eligible_base
                    if not _is_anchor_tagged_or_named(r) and not _is_cand_named(r)
                ],
            ]
            for tier in base_tiers:
                if tier:
                    baseline_run_id = tier[0]
                    break

    # Finalize non-explicit, non-suffix-matched anchor_run_id while guarding against shared-task
    # leakage into single-anchor gates (zero trace anchor divergence yet differing fingerprints).
    if anchor_run_id is None and not recorded_no_anchor:
        anchor_candidates = [
            rid
            for rid in all_run_ids
            if rid not in (cand_run_id, baseline_run_id)
            and _is_anchor_tagged_or_named(rid)
        ]
        if anchor_candidates:
            def _anchor_rank(rid: str) -> tuple[int, int, int, str]:
                if _matches_trace_tasks(rid):
                    subset_rank = 0
                elif _overlaps_trace_tasks(rid):
                    subset_rank = 1
                else:
                    subset_rank = 2
                overlap_penalty = -len(trace_tasks & _get_task_ids(rid))
                rec = run_records.get(rid)
                tag_rank = 0 if (rec is not None and rec.anchor_tag == "anchor") else 1
                return (subset_rank, overlap_penalty, tag_rank, rid)

            traces_zero_anchor_div = bool(traces) and all(
                t["e_pass_anchor"] == t["e_pass_main"]
                and t["e_cost_anchor"] == t["e_cost_main"]
                and t["e_crr_anchor"] == t["e_crr_main"]
                and t["e_comp_anchor"] == t["e_comp_main"]
                for t in traces
            )

            def _fp_task_summary(run_id: str) -> dict[str, tuple[float | None, float, float]]:
                summary: dict[str, tuple[float | None, float, float]] = {}
                fps = [
                    TrialFingerprint.from_db_record(r)
                    for r in store.list_fingerprints(run_id)
                ]
                if fps:
                    by_task: dict[str, list[TrialFingerprint]] = {}
                    for fp in fps:
                        if not trace_tasks or fp.task_id in trace_tasks:
                            by_task.setdefault(fp.task_id, []).append(fp)
                    for tid, task_fps in by_task.items():
                        rewards = [f.reward for f in task_fps if f.reward is not None]
                        mean_reward = (sum(rewards) / len(rewards)) if rewards else None
                        mean_cost = sum(float(f.cost_usd or 0.0) for f in task_fps) / len(task_fps)
                        mean_crr = sum(f.crr for f in task_fps) / len(task_fps)
                        summary[tid] = (mean_reward, mean_cost, mean_crr)
                    return summary
                trials = store.list_trials(run_id)
                by_task_trials: dict[str, list[Any]] = {}
                for tr_row in trials:
                    if not trace_tasks or tr_row.task_id in trace_tasks:
                        by_task_trials.setdefault(tr_row.task_id, []).append(tr_row)
                for tid, task_trials in by_task_trials.items():
                    trial_rewards: list[float] = [
                        float(t.reward) for t in task_trials if t.reward is not None
                    ]
                    mean_reward = (
                        (sum(trial_rewards) / len(trial_rewards)) if trial_rewards else None
                    )
                    costs = [float(t.cost_usd or 0.0) for t in task_trials]
                    mean_cost = sum(costs) / len(costs)
                    summary[tid] = (mean_reward, mean_cost, 1.0)
                return summary

            def _anchor_differs_from_baseline(anc_id: str, base_id: str) -> bool:
                anc_summary = _fp_task_summary(anc_id)
                base_summary = _fp_task_summary(base_id)
                common_tasks = set(anc_summary) & set(base_summary)
                if trace_tasks:
                    common_tasks &= trace_tasks
                for tid in common_tasks:
                    anc_r, anc_c, anc_crr = anc_summary[tid]
                    base_r, base_c, base_crr = base_summary[tid]
                    if (anc_r is None) != (base_r is None):
                        return True
                    if (
                        anc_r is not None
                        and base_r is not None
                        and not math.isclose(anc_r, base_r, rel_tol=0.0, abs_tol=1e-12)
                    ):
                        return True
                    if not math.isclose(anc_c, base_c, rel_tol=0.0, abs_tol=1e-12):
                        return True
                    if not math.isclose(anc_crr, base_crr, rel_tol=0.0, abs_tol=1e-12):
                        return True
                return False

            for anc_candidate in sorted(anchor_candidates, key=_anchor_rank):
                if trace_tasks and not _overlaps_trace_tasks(anc_candidate):
                    break
                if (
                    traces_zero_anchor_div
                    and baseline_run_id is not None
                    and _anchor_differs_from_baseline(anc_candidate, baseline_run_id)
                ):
                    continue
                anchor_run_id = anc_candidate
                break

    cand_fps = [TrialFingerprint.from_db_record(r) for r in store.list_fingerprints(cand_run_id)]
    base_fps = (
        [TrialFingerprint.from_db_record(r) for r in store.list_fingerprints(baseline_run_id)]
        if baseline_run_id is not None
        else []
    )

    has_anchor = anchor_run_id is not None or any(
        (
            t["e_pass_anchor"] != t["e_pass_main"]
            or t["e_cost_anchor"] != t["e_cost_main"]
            or t["e_crr_anchor"] != t["e_crr_main"]
            or t["e_comp_anchor"] != t["e_comp_main"]
        )
        for t in traces
    )

    dual_anchor_mode: DualAnchorMode = "vovk-wang"
    rec_mode = (
        recorded_gate_meta.get("dual_anchor_mode")
        if recorded_gate_meta is not None
        else None
    )
    if rec_mode == "bonferroni":
        dual_anchor_mode = "bonferroni"
    elif rec_mode == "vovk-wang":
        dual_anchor_mode = "vovk-wang"
    elif has_anchor and traces:
        sample = traces[-1]
        vw_val = 0.5 * (float(sample["e_comp_main"]) + float(sample["e_comp_anchor"]))
        bonf_val = max(float(sample["e_comp_main"]), float(sample["e_comp_anchor"]))
        if abs(float(sample["e_dual"]) - bonf_val) < abs(float(sample["e_dual"]) - vw_val):
            dual_anchor_mode = "bonferroni"

    rec_thresh = recorded_gate_meta.get("threshold") if recorded_gate_meta is not None else None
    if (
        isinstance(rec_thresh, (int, float))
        and not isinstance(rec_thresh, bool)
        and math.isfinite(float(rec_thresh))
        and float(rec_thresh) > 1.0
    ):
        threshold = float(rec_thresh)
    else:
        threshold = 40.0 if (has_anchor and dual_anchor_mode == "bonferroni") else 20.0
    stopped_early_trace = any(bool(t["stopped_early"]) for t in traces)
    hard_violations = sum(fp.hard_boundary_violations for fp in cand_fps)
    hard_triggered = hard_violations > 0
    violated_rules = sorted({r for fp in cand_fps for r in fp.violated_rule_ids})
    db_infra_msg = _scan_db_run_infra_error(store, cand_run_id)
    infra_err = (db_infra_msg is not None) and not (stopped_early_trace or hard_triggered)

    stop_task_id: str | None = None
    stop_pair_idx: int | None = None
    stop_reason: str | None = None
    for tr in traces:
        if bool(tr["stopped_early"]):
            stop_task_id = str(tr["task_id"])
            stop_pair_idx = int(tr["pair_idx"])
            stop_reason = (
                f"Anytime-valid early stop at task {stop_task_id!r} "
                f"(pair_idx={stop_pair_idx}, E_dual={float(tr['e_dual']):.4f} >= {threshold:.4f})"
            )
            break
    if hard_triggered and stop_reason is None:
        if stop_task_id is None and recorded_gate_meta is not None:
            rec_stop_tid = recorded_gate_meta.get("stop_task_id")
            if isinstance(rec_stop_tid, str) and rec_stop_tid.strip():
                stop_task_id = rec_stop_tid.strip()
        if stop_task_id is None:
            for fp in cand_fps:
                if fp.hard_boundary_violations > 0:
                    stop_task_id = fp.task_id
                    break
        if stop_pair_idx is None:
            rec_stop_idx = (
                recorded_gate_meta.get("stop_pair_idx")
                if recorded_gate_meta is not None
                else None
            )
            if isinstance(rec_stop_idx, int) and not isinstance(rec_stop_idx, bool):
                stop_pair_idx = rec_stop_idx
            else:
                stop_pair_idx = len(traces)
        rules_str = ", ".join(violated_rules) if violated_rules else "unspecified"
        stop_reason = f"HARD_BOUNDARY safety violation (rules: {rules_str})"
    if infra_err and stop_reason is None:
        stop_reason = db_infra_msg

    trace_task_ids = [str(t["task_id"]) for t in traces]
    trace_task_set = set(trace_task_ids)

    rec_evaluated: int | None = None
    rec_total: int | None = None
    if recorded_gate_meta is not None:
        raw_ev = recorded_gate_meta.get("evaluated_tasks")
        if isinstance(raw_ev, int) and not isinstance(raw_ev, bool) and raw_ev >= 0:
            rec_evaluated = raw_ev
        raw_tot = recorded_gate_meta.get("total_tasks")
        if isinstance(raw_tot, int) and not isinstance(raw_tot, bool) and raw_tot >= 0:
            rec_total = raw_tot

    if rec_evaluated is not None:
        evaluated_tasks = rec_evaluated
    elif traces:
        evaluated_tasks = len(traces)
        if (
            hard_triggered
            and not stopped_early_trace
            and stop_task_id is not None
            and stop_task_id not in trace_task_set
        ):
            evaluated_tasks += 1
    else:
        evaluated_tasks = len({fp.task_id for fp in cand_fps})

    if rec_total is not None:
        total_tasks = max(rec_total, evaluated_tasks)
    else:
        total_tasks = max(
            len({fp.task_id for fp in base_fps}),
            len({fp.task_id for fp in cand_fps}),
            evaluated_tasks,
        )
    stopped_early = stopped_early_trace or hard_triggered
    cancelled_tasks = max(0, total_tasks - evaluated_tasks) if stopped_early else 0

    reconstructed_pi_order = list(trace_task_ids)
    if (
        hard_triggered
        and not stopped_early_trace
        and stop_task_id is not None
        and stop_task_id not in trace_task_set
    ):
        reconstructed_pi_order.append(stop_task_id)

    rec_completed: bool | None = None
    if recorded_gate_meta is not None and isinstance(recorded_gate_meta.get("completed"), bool):
        rec_completed = recorded_gate_meta["completed"]

    interrupted_run = (
        not infra_err
        and not stopped_early
        and (
            rec_completed is False
            or (
                rec_completed is None
                and total_tasks > 0
                and evaluated_tasks < total_tasks
            )
        )
    )

    if infra_err:
        exit_code = int(ExitCode.INFRA_ERROR)
    elif stopped_early:
        exit_code = int(ExitCode.DRIFT_DETECTED)
    elif evaluated_tasks == 0 or interrupted_run:
        exit_code = int(ExitCode.INCONCLUSIVE)
        if interrupted_run and stop_reason is None:
            stop_reason = (
                f"Interrupted run: {evaluated_tasks}/{total_tasks} tasks finished "
                "before evaluation completed"
            )
    else:
        exit_code = int(ExitCode.OK)

    # Pair baseline and candidate fingerprints on the exact evaluated task subset so
    # early-stopped runs never compare N_evaluated candidate tasks against all N_total
    # baseline tasks.
    evaluated_task_subset = set(reconstructed_pi_order)
    paired_cand_fps = (
        [fp for fp in cand_fps if fp.task_id in evaluated_task_subset]
        if evaluated_task_subset and any(fp.task_id in evaluated_task_subset for fp in cand_fps)
        else cand_fps
    )
    paired_cand_tids = {fp.task_id for fp in paired_cand_fps}
    paired_base_fps = (
        [fp for fp in base_fps if fp.task_id in paired_cand_tids]
        if paired_cand_tids and any(fp.task_id in paired_cand_tids for fp in base_fps)
        else base_fps
    )

    return build_gate_report_payload(
        gate_run_id=resolved_gate_id,
        candidate_run_id=cand_run_id,
        baseline_run_id=baseline_run_id,
        anchor_run_id=anchor_run_id,
        exit_code=exit_code,
        dual_anchor_mode=dual_anchor_mode,
        has_anchor=has_anchor,
        threshold=threshold,
        evaluated_tasks=evaluated_tasks,
        total_tasks=total_tasks,
        cancelled_tasks=cancelled_tasks,
        stopped_early=stopped_early,
        stop_reason=stop_reason,
        stop_task_id=stop_task_id,
        stop_pair_idx=stop_pair_idx,
        hard_boundary_triggered=hard_triggered,
        hard_boundary_violations=hard_violations,
        violated_rule_ids=violated_rules,
        infra_error=infra_err,
        pi_order=reconstructed_pi_order,
        baseline_fps=paired_base_fps,
        candidate_fps=paired_cand_fps,
        lock_diff=lock_diff,
        traces=traces,
    )


@app.command("report")
def report(
    gate_run_id: Annotated[
        str | None,
        typer.Option("--gate-run-id", help="Persisted gate_run_id to report"),
    ] = None,
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", help="Gate run ID or candidate run ID alias"),
    ] = None,
    baseline_run_id: Annotated[
        str | None,
        typer.Option("--baseline-run-id", help="Optional baseline run_id override"),
    ] = None,
    anchor_run_id: Annotated[
        str | None,
        typer.Option("--anchor-run-id", help="Optional anchor run_id override"),
    ] = None,
    store_dir: Annotated[
        Path | None,
        typer.Option("--store-dir", help="Directory containing keelci.duckdb"),
    ] = None,
    db_path: Annotated[
        Path,
        typer.Option("--db-path", help="DuckDB trajectory store path"),
    ] = DEFAULT_DB_PATH,
    diff: Annotated[
        Path | None,
        typer.Option("--diff", help="Optional LockDiff JSON file"),
    ] = None,
    pr_card: Annotated[
        Path | None,
        typer.Option("--pr-card", help="Write GitHub PR Comment Card Markdown to path"),
    ] = None,
    sarif: Annotated[
        Path | None,
        typer.Option("--sarif", help="Write OASIS SARIF 2.1.0 JSON report to path"),
    ] = None,
    harbor_metric: Annotated[
        Path | None,
        typer.Option("--harbor-metric", help="Write Harbor metric.py (or .json) to path"),
    ] = None,
    html: Annotated[
        Path | None,
        typer.Option("--html", help="Write self-contained static HTML5/SVG dashboard to path"),
    ] = None,
    blame_json: Annotated[
        Path | None,
        typer.Option("--blame-json", help="Optional BlameReportSummary JSON file to attach"),
    ] = None,
    prune_json: Annotated[
        Path | None,
        typer.Option("--prune-json", help="Optional PruneReportSummary JSON file to attach"),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit deterministic GateReportPayload JSON"),
    ] = False,
) -> None:
    """Render deterministic PR Card, SARIF 2.1.0, Harbor metric, HTML dashboard, or JSON."""
    store: DuckDBTrajectoryStore | None = None
    traces: list[dict[str, Any]] = []
    try:
        target_id = (gate_run_id or run_id or "").strip()
        if not target_id:
            raise GateConfigError("Provide --gate-run-id or --run-id.")

        resolved_db_path = _resolve_db_path(db_path, store_dir)
        if not resolved_db_path.is_file():
            raise GateConfigError(f"DuckDB store not found at {resolved_db_path}")

        blame_override = (
            BlameReportSummary.model_validate_json(blame_json.read_text(encoding="utf-8"))
            if blame_json is not None
            else None
        )
        prune_override = (
            PruneReportSummary.model_validate_json(prune_json.read_text(encoding="utf-8"))
            if prune_json is not None
            else None
        )

        lock_diff = _load_lock_diff_json(diff) if diff is not None else None
        sidecar = _sidecar_path(resolved_db_path, target_id)
        if not sidecar.is_file() and baseline_run_id is None and anchor_run_id is None:
            store = DuckDBTrajectoryStore(resolved_db_path)
            target_run = store.get_run(target_id)
            if (
                target_run is not None
                and target_run.anchor_tag != "anchor"
                and not (
                    target_id.startswith(("baseline-", "baseline_", "base-", "base_"))
                    or target_id in ("baseline", "base")
                )
                and not (
                    target_id.startswith(("anchor-", "anchor_", "anc-", "anc_"))
                    or target_id in ("anchor", "anc")
                )
            ):
                gate_runs_col = (
                    target_run.metadata_json.get("gate_runs")
                    if isinstance(target_run.metadata_json, Mapping)
                    else None
                )
                for meta_gid in _extract_meta_gate_ids(target_run):
                    cand_sidecar = _sidecar_path(resolved_db_path, meta_gid)
                    if cand_sidecar.is_file():
                        sidecar = cand_sidecar
                        break
                    if isinstance(gate_runs_col, Mapping) and meta_gid in gate_runs_col:
                        break

        if sidecar.is_file():
            payload = GateReportPayload.model_validate_json(sidecar.read_text(encoding="utf-8"))
            if lock_diff is not None:
                if store is None:
                    store = DuckDBTrajectoryStore(resolved_db_path)
                base_fps = (
                    [
                        TrialFingerprint.from_db_record(r)
                        for r in store.list_fingerprints(payload.baseline_run_id)
                    ]
                    if payload.baseline_run_id
                    else []
                )
                cand_fps = [
                    TrialFingerprint.from_db_record(r)
                    for r in store.list_fingerprints(payload.candidate_run_id)
                ]
                sidecar_pi_order = (
                    payload.pi_order[: payload.evaluated_tasks]
                    if (
                        payload.evaluated_tasks > 0
                        and len(payload.pi_order) > payload.evaluated_tasks
                    )
                    else payload.pi_order
                )
                sidecar_pi_set = set(sidecar_pi_order)
                paired_cand_fps = (
                    [fp for fp in cand_fps if fp.task_id in sidecar_pi_set]
                    if sidecar_pi_set and any(fp.task_id in sidecar_pi_set for fp in cand_fps)
                    else cand_fps
                )
                paired_cand_tids = {fp.task_id for fp in paired_cand_fps}
                paired_base_fps = (
                    [fp for fp in base_fps if fp.task_id in paired_cand_tids]
                    if paired_cand_tids and any(fp.task_id in paired_cand_tids for fp in base_fps)
                    else base_fps
                )
                payload = build_gate_report_payload(
                    gate_run_id=payload.gate_run_id,
                    candidate_run_id=payload.candidate_run_id,
                    baseline_run_id=payload.baseline_run_id,
                    anchor_run_id=payload.anchor_run_id,
                    exit_code=payload.exit_code,
                    dual_anchor_mode=payload.dual_anchor_mode,
                    has_anchor=payload.has_anchor,
                    threshold=payload.threshold,
                    evaluated_tasks=payload.evaluated_tasks,
                    total_tasks=payload.total_tasks,
                    cancelled_tasks=payload.cancelled_tasks,
                    compute_savings_pct=payload.compute_savings_pct,
                    stopped_early=payload.stopped_early,
                    stop_reason=payload.stop_reason,
                    stop_task_id=payload.stop_task_id,
                    stop_pair_idx=payload.stop_pair_idx,
                    hard_boundary_triggered=payload.hard_boundary_triggered,
                    hard_boundary_violations=payload.hard_boundary_violations,
                    violated_rule_ids=payload.violated_rule_ids,
                    infra_error=payload.infra_error,
                    e_pass_main=payload.e_pass_main,
                    e_cost_main=payload.e_cost_main,
                    e_crr_main=payload.e_crr_main,
                    e_comp_main=payload.e_comp_main,
                    e_pass_anchor=payload.e_pass_anchor,
                    e_cost_anchor=payload.e_cost_anchor,
                    e_crr_anchor=payload.e_crr_anchor,
                    e_comp_anchor=payload.e_comp_anchor,
                    final_e_dual=payload.final_e_dual,
                    max_e_dual=payload.max_e_dual,
                    p_value_bound=payload.p_value_bound,
                    pi_order=payload.pi_order,
                    baseline_fps=paired_base_fps,
                    candidate_fps=paired_cand_fps,
                    lock_diff=lock_diff,
                    baseline_dir=payload.baseline_dir,
                    candidate_dir=payload.candidate_dir,
                    anchor_dir=payload.anchor_dir,
                    constraints_path=payload.constraints_path,
                    blame=blame_override or payload.blame,
                    prune=prune_override or payload.prune,
                )
            elif blame_override is not None or prune_override is not None:
                payload = payload.model_copy(
                    update={
                        "blame": blame_override or payload.blame,
                        "prune": prune_override or payload.prune,
                    }
                )
        else:
            if store is None:
                store = DuckDBTrajectoryStore(resolved_db_path)
            payload = _reconstruct_report_from_duckdb(
                store,
                target_id=target_id,
                baseline_run_id_opt=baseline_run_id,
                anchor_run_id_opt=anchor_run_id,
                lock_diff=lock_diff,
            )
            if blame_override is not None or prune_override is not None:
                payload = payload.model_copy(
                    update={
                        "blame": blame_override or payload.blame,
                        "prune": prune_override or payload.prune,
                    }
                )

        if html is not None:
            if store is None:
                store = DuckDBTrajectoryStore(resolved_db_path)
            traces = store.list_eprocess_traces(payload.gate_run_id)
    except (OSError, KeelCIError, ValueError, yaml.YAMLError) as exc:
        err_console.print(build_exit2_panel(exc, context="report", prefix="Report error:"))
        raise typer.Exit(code=int(ExitCode.USAGE_CONFIG)) from exc
    finally:
        if store is not None:
            store.close()

    _write_report_artifacts_or_exit(
        payload,
        pr_card=pr_card,
        sarif=sarif,
        harbor_metric=harbor_metric,
        html=html,
        traces=traces,
        context="report",
    )
    if as_json:
        typer.echo(json.dumps(payload.model_dump(mode="json"), indent=2, allow_nan=False))
    else:
        console.print(
            build_live_radar_renderable(
                _payload_to_radar_snapshot(payload),
                ascii_only=not _can_encode(console.encoding, "█░—"),
            )
        )


def _reject_non_finite_dashboard_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {token!r}")


def _load_traces_and_diffs_from_duckdb(
    db_path: Path,
    payload: GateReportPayload,
) -> tuple[list[dict[str, Any]] | None, list[TaskExecutionDiff]]:
    """Load persisted e-process traces and per-task execution diffs from ``db_path``."""
    if not db_path.is_file():
        return None, []
    store: DuckDBTrajectoryStore | None = None
    try:
        store = DuckDBTrajectoryStore(db_path)
        traces = store.list_eprocess_traces(payload.gate_run_id)
        diffs = load_task_diffs_from_store(store, payload)
        return (traces if traces else None), diffs
    except Exception:
        return None, []
    finally:
        if store is not None:
            store.close()


_DiscoveredRun = tuple[
    str,
    GateReportPayload,
    list[dict[str, Any]] | None,
    list[TaskExecutionDiff],
]


def _discover_duckdb_gate_runs(
    db_path: Path,
    *,
    seen_gate_ids: set[str],
) -> list[_DiscoveredRun]:
    """Discover and reconstruct all gate runs stored inside a single DuckDB file."""
    discovered: list[_DiscoveredRun] = []
    store: DuckDBTrajectoryStore | None = None
    try:
        store = DuckDBTrajectoryStore(db_path)
        gate_ids = store.list_gate_run_ids()
        for gid in gate_ids:
            if gid in seen_gate_ids:
                continue
            sidecar = _sidecar_path(db_path, gid)
            payload: GateReportPayload | None = None
            if sidecar.is_file():
                try:
                    raw_text = sidecar.read_text(encoding="utf-8")
                    json.loads(raw_text, parse_constant=_reject_non_finite_dashboard_json)
                    payload = GateReportPayload.model_validate_json(raw_text)
                except (OSError, ValueError, ValidationError):
                    payload = None
            if payload is None:
                try:
                    payload = _reconstruct_report_from_duckdb(
                        store,
                        target_id=gid,
                        baseline_run_id_opt=None,
                        anchor_run_id_opt=None,
                        lock_diff=None,
                    )
                except (KeelCIError, ValueError, ValidationError):
                    continue
            traces = store.list_eprocess_traces(payload.gate_run_id)
            try:
                diffs = load_task_diffs_from_store(store, payload)
            except Exception:
                diffs = []
            seen_gate_ids.add(gid)
            seen_gate_ids.add(payload.gate_run_id)
            discovered.append((gid, payload, traces if traces else None, diffs))
    finally:
        if store is not None:
            store.close()
    return discovered


def _discover_dashboard_runs(
    *,
    db_path: Path | None,
    reports_dir: Path | None,
) -> list[_DiscoveredRun]:
    """Discover gate runs from ``--dir`` (JSON + DuckDB) and/or ``--db-path``."""
    discovered: list[_DiscoveredRun] = []
    seen_gate_ids: set[str] = set()

    if reports_dir is not None:
        if not reports_dir.is_dir():
            raise GateConfigError(f"Reports directory not found: {reports_dir}")

        covered_dbs: set[Path] = set()
        for report_file in sorted(reports_dir.glob("*_report.json")):
            stem = report_file.name[: -len("_report.json")]
            if not stem:
                continue
            raw_text = report_file.read_text(encoding="utf-8")
            json.loads(raw_text, parse_constant=_reject_non_finite_dashboard_json)
            payload = GateReportPayload.model_validate_json(raw_text)
            sibling_db = reports_dir / f"{stem}.duckdb"
            traces, diffs = _load_traces_and_diffs_from_duckdb(sibling_db, payload)
            if sibling_db.is_file():
                covered_dbs.add(sibling_db.resolve())
            seen_gate_ids.add(payload.gate_run_id)
            discovered.append((stem, payload, traces, diffs))

        for db_file in sorted(reports_dir.glob("*.duckdb")):
            resolved_db = db_file.resolve()
            if resolved_db in covered_dbs:
                continue
            try:
                db_runs = _discover_duckdb_gate_runs(db_file, seen_gate_ids=seen_gate_ids)
            except Exception:
                continue
            for gid, payload, traces, diffs in db_runs:
                run_name = db_file.stem if len(db_runs) == 1 else gid
                discovered.append((run_name, payload, traces, diffs))

    if db_path is not None:
        if not db_path.is_file():
            raise GateConfigError(f"DuckDB store not found at {db_path}")
        try:
            discovered.extend(_discover_duckdb_gate_runs(db_path, seen_gate_ids=seen_gate_ids))
        except KeelCIError:
            raise
        except Exception as exc:
            raise GateConfigError(f"Failed to read DuckDB store {db_path}: {exc}") from exc

    return discovered


def _build_dashboard_entries(
    discovered: Sequence[_DiscoveredRun],
    *,
    suite_manifest: SuiteManifest | None,
) -> list[SuiteDashboardEntry]:
    """Convert discovered runs into ordered ``SuiteDashboardEntry`` objects."""
    if suite_manifest is None:
        return [
            build_dashboard_entry(payload, name=run_name, traces=traces, task_diffs=diffs)
            for run_name, payload, traces, diffs in discovered
        ]

    scenario_by_name: dict[str, SuiteManifestScenario] = {
        sc.name: sc for sc in suite_manifest.scenarios
    }
    matched_by_scenario: dict[str, SuiteDashboardEntry] = {}
    extras: list[SuiteDashboardEntry] = []

    for run_name, payload, traces, diffs in discovered:
        scenario = scenario_by_name.get(run_name) or scenario_by_name.get(payload.gate_run_id)
        if scenario is not None and scenario.name not in matched_by_scenario:
            matched_by_scenario[scenario.name] = build_dashboard_entry(
                payload,
                name=scenario.name,
                traces=traces,
                task_diffs=diffs,
                scenario=scenario,
            )
        else:
            extras.append(
                build_dashboard_entry(payload, name=run_name, traces=traces, task_diffs=diffs)
            )

    ordered = [
        matched_by_scenario[sc.name]
        for sc in suite_manifest.scenarios
        if sc.name in matched_by_scenario
    ]
    ordered.extend(extras)
    return ordered


def _is_wsl_environment() -> bool:
    """Return True when running inside Windows Subsystem for Linux (WSL)."""
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    return "microsoft" in platform.release().lower()


def _should_auto_open_browser(open_browser: bool | None, *, as_json: bool) -> bool:
    """Decide whether ``keelci dashboard`` should launch the local browser."""
    if open_browser is not None:
        return open_browser
    if as_json:
        return False
    if os.environ.get("CI"):
        return False
    return bool(sys.stdout.isatty())


def _build_dashboard_terminal_table(
    entries: Sequence[SuiteDashboardEntry],
    *,
    title: str,
) -> Table:
    """Build a concise Rich terminal summary table for ``keelci dashboard``."""
    table = Table(title=escape(title), show_lines=False, header_style="bold cyan")
    table.add_column("Pull Request", style="bold", overflow="fold")
    table.add_column("Verdict", no_wrap=True)
    table.add_column("Accuracy", justify="right", no_wrap=True)
    table.add_column("Cost/Task", justify="right", no_wrap=True)
    table.add_column("Tasks Run", justify="right", no_wrap=True)
    table.add_column("Saved", justify="right", no_wrap=True)

    for entry in entries:
        payload = entry.payload
        state = derive_run_state(payload)
        cause_short, _ = derive_plain_cause(
            payload, d_rew=entry.delta_reward, d_cost=entry.delta_cost_usd
        )
        if state == "passed":
            verdict_txt = f"[green]{escape(cause_short)}[/green]"
        elif state == "error":
            verdict_txt = f"[yellow]{escape(cause_short)}[/yellow]"
        else:
            verdict_txt = f"[red]{escape(cause_short)}[/red]"

        if entry.delta_reward is None:
            acc_txt = "[dim]n/a[/dim]"
        elif entry.delta_reward > 0.005:
            acc_txt = f"[green]{entry.delta_reward * 100:+.1f}%[/green]"
        elif entry.delta_reward < -0.005:
            acc_txt = f"[red]{entry.delta_reward * 100:+.1f}%[/red]"
        else:
            acc_txt = f"{entry.delta_reward * 100:+.1f}%"

        if entry.delta_cost_usd is None:
            cost_txt = "[dim]n/a[/dim]"
        elif entry.delta_cost_usd < -0.0005:
            cost_txt = f"[green]{_fmt_signed_usd(entry.delta_cost_usd)}[/green]"
        elif entry.delta_cost_usd > 0.0005:
            cost_txt = f"[red]{_fmt_signed_usd(entry.delta_cost_usd)}[/red]"
        else:
            cost_txt = _fmt_signed_usd(entry.delta_cost_usd)

        tasks_txt = f"{payload.evaluated_tasks}/{payload.total_tasks}"
        saved_txt = (
            f"[green]{payload.compute_savings_pct:.1f}%[/green]"
            if payload.compute_savings_pct > 0.0
            else "0.0%"
        )
        table.add_row(
            escape(entry.label),
            verdict_txt,
            acc_txt,
            cost_txt,
            tasks_txt,
            saved_txt,
        )

    return table


def _open_in_browser(html_path: Path) -> bool:
    """Open ``html_path`` in the user's default browser (WSL2, Windows, macOS, Linux)."""
    resolved = html_path.resolve()
    try:
        if _is_wsl_environment():
            wslview = shutil.which("wslview")
            if wslview:
                subprocess.Popen(
                    [wslview, str(resolved)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return True
            wslpath = shutil.which("wslpath")
            if wslpath:
                conv = subprocess.run(
                    [wslpath, "-w", str(resolved)],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=5,
                )
                win_path = conv.stdout.strip()
                if conv.returncode == 0 and win_path:
                    rundll = shutil.which("rundll32.exe")
                    if rundll:
                        subprocess.Popen(
                            [rundll, "url.dll,FileProtocolHandler", win_path],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                        return True
                    explorer = shutil.which("explorer.exe")
                    if explorer:
                        subprocess.Popen(
                            [explorer, win_path],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                        return True
            return False
        return bool(webbrowser.open(resolved.as_uri()))
    except (OSError, subprocess.SubprocessError, ValueError):
        return False


@app.command("dashboard")
def dashboard(
    db_path: Annotated[
        Path | None,
        typer.Option(
            "--db-path",
            help="DuckDB trajectory store containing one or more gate runs",
        ),
    ] = None,
    reports_dir: Annotated[
        Path | None,
        typer.Option(
            "--dir",
            help="Directory containing *_report.json and/or *.duckdb gate artifacts",
        ),
    ] = None,
    html: Annotated[
        Path | None,
        typer.Option(
            "--html",
            help=(
                "Write unified multi-PR interactive offline HTML5/SVG dashboard to path "
                "(auto-defaults inside --dir or beside --db-path when omitted)"
            ),
        ),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option(
            "--manifest",
            help="Optional YAML suite manifest for benchmark Recall/FPR classification",
        ),
    ] = None,
    baseline_result: Annotated[
        Path | None,
        typer.Option(
            "--baseline-result",
            help="Optional Harbor baseline result.json for baseline reward KPI",
        ),
    ] = None,
    title: Annotated[
        str | None,
        typer.Option("--title", help="Custom title for the unified HTML dashboard"),
    ] = None,
    open_browser: Annotated[
        bool | None,
        typer.Option(
            "--open/--no-open",
            help=(
                "Open generated HTML dashboard in your default browser "
                "(auto-opens in interactive terminals unless --no-open or --json)"
            ),
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON summary of discovered runs"),
    ] = False,
) -> None:
    """Build and optionally open a unified multi-PR interactive offline HTML dashboard."""
    try:
        resolved_db = db_path
        if resolved_db is None and reports_dir is None:
            if DEFAULT_DB_PATH.is_file():
                resolved_db = DEFAULT_DB_PATH
            else:
                raise GateConfigError(
                    "Provide --db-path or --dir to discover gate runs for the dashboard."
                )

        suite_manifest = load_suite_manifest(manifest) if manifest is not None else None
        discovered = _discover_dashboard_runs(db_path=resolved_db, reports_dir=reports_dir)
        entries = _build_dashboard_entries(discovered, suite_manifest=suite_manifest)
        baseline_mean, baseline_trials = extract_baseline_result_stats(baseline_result)

        resolved_title = (
            title.strip()
            if isinstance(title, str) and title.strip()
            else (
                suite_manifest.title
                if suite_manifest is not None
                else "KeelCI Multi-PR Evaluation Dashboard"
            )
        )

        resolved_html = html
        if resolved_html is None and (not as_json or open_browser is True):
            if reports_dir is not None:
                resolved_html = reports_dir / "keelci_dashboard.html"
            elif resolved_db is not None:
                resolved_html = resolved_db.parent / f"{resolved_db.stem}_dashboard.html"

        if resolved_html is not None:
            html_doc = render_suite_html_dashboard(
                entries,
                title=resolved_title,
                baseline_mean_reward=baseline_mean,
                baseline_trials=baseline_trials,
            )
            resolved_html.parent.mkdir(parents=True, exist_ok=True)
            resolved_html.write_text(html_doc, encoding="utf-8")
    except (OSError, KeelCIError, SuiteManifestError, ValueError, ValidationError) as exc:
        err_console.print(build_exit2_panel(exc, context="dashboard", prefix="Dashboard error:"))
        raise typer.Exit(code=int(ExitCode.USAGE_CONFIG)) from exc

    opened = False
    if resolved_html is not None and _should_auto_open_browser(open_browser, as_json=as_json):
        opened = _open_in_browser(resolved_html)

    effective_manifest_mode = any(
        e.classification is not None or e.expected is not None for e in entries
    )
    summary_payload: dict[str, Any] = {
        "title": resolved_title,
        "mode": "manifest" if effective_manifest_mode else "ci",
        "runs_count": len(entries),
        "baseline_mean_reward": baseline_mean,
        "baseline_trials": baseline_trials,
        "html_path": str(resolved_html) if resolved_html is not None else None,
        "opened_in_browser": opened,
        "runs": [
            {
                "name": entry.name,
                "label": entry.label,
                "gate_run_id": entry.payload.gate_run_id,
                "exit_code": entry.payload.exit_code,
                "state": derive_run_state(entry.payload),
                "classification": entry.classification,
                "evaluated_tasks": entry.payload.evaluated_tasks,
                "total_tasks": entry.payload.total_tasks,
                "cancelled_tasks": entry.payload.cancelled_tasks,
                "compute_savings_pct": entry.payload.compute_savings_pct,
                "final_e_dual": entry.payload.final_e_dual,
                "max_e_dual": entry.payload.max_e_dual,
                "p_value_bound": entry.payload.p_value_bound,
                "delta_reward": entry.delta_reward,
                "delta_cost_usd": entry.delta_cost_usd,
                "estimated_usd_saved": entry.estimated_usd_saved,
            }
            for entry in entries
        ],
    }

    if as_json:
        typer.echo(json.dumps(summary_payload, indent=2, allow_nan=False))
    else:
        if entries:
            console.print(_build_dashboard_terminal_table(entries, title=resolved_title))
        n_passed = sum(1 for e in entries if derive_run_state(e.payload) == "passed")
        n_blocked = sum(
            1 for e in entries if derive_run_state(e.payload) in ("blocked", "hard_boundary")
        )
        n_err = sum(1 for e in entries if derive_run_state(e.payload) == "error")
        out_note = f" -> {resolved_html}" if resolved_html is not None else ""
        browser_note = " (opened in browser)" if opened else ""
        console.print(
            f"[bold]KeelCI Dashboard:[/bold] {len(entries)} runs "
            f"(passed={n_passed}, blocked={n_blocked}, errors={n_err})"
            f"{escape(out_note)}{browser_note}"
        )


def _load_calibration_module() -> Any:
    """Import ``benchmarks.monte_carlo_calibration`` from anywhere via file-path fallback."""
    try:
        return importlib.import_module("benchmarks.monte_carlo_calibration")
    except ModuleNotFoundError:
        script_path = (
            Path(__file__).resolve().parents[3]
            / "benchmarks"
            / "monte_carlo_calibration.py"
        )
        if not script_path.is_file():
            raise GateConfigError(
                f"Calibration module not found at {script_path}"
            ) from None
        mod_name = "benchmarks.monte_carlo_calibration"
        spec = importlib.util.spec_from_file_location(mod_name, script_path)
        if spec is None or spec.loader is None:
            raise GateConfigError(f"Failed to load calibration spec from {script_path}") from None
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        return module


@app.command("calibrate")
def calibrate(
    trials: Annotated[
        int,
        typer.Option("--trials", help="Monte Carlo trials per scenario (default 10000)"),
    ] = 10000,
    tasks: Annotated[
        int,
        typer.Option("--tasks", help="Paired tasks per trial (default 50)"),
    ] = 50,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Deterministic PRNG seed (default 42)"),
    ] = 42,
    alpha: Annotated[
        float,
        typer.Option("--alpha", help="Target family-wise Type-I error rate in (0, 1)"),
    ] = 0.05,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable CalibrationReport JSON"),
    ] = False,
) -> None:
    """Run the 10,000-trial Dual-Anchor ONS Monte Carlo calibration suite."""
    try:
        if isinstance(trials, bool) or trials < 1:
            raise GateConfigError(f"--trials must be an integer >= 1, got {trials!r}")
        if isinstance(tasks, bool) or tasks < 1:
            raise GateConfigError(f"--tasks must be an integer >= 1, got {tasks!r}")
        if not math.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
            raise GateConfigError(f"--alpha must be finite in (0.0, 1.0), got {alpha!r}")
        mc_mod = _load_calibration_module()
        cal_report = mc_mod.run_calibration(
            trials=trials,
            tasks=tasks,
            seed=seed,
            alpha=alpha,
        )
    except (GateConfigError, ValueError, OSError) as exc:
        err_console.print(build_exit2_panel(exc, context="calibrate", prefix="Calibration error:"))
        raise typer.Exit(code=int(ExitCode.USAGE_CONFIG)) from exc

    if as_json:
        typer.echo(json.dumps(cal_report.to_dict(), indent=2, allow_nan=False))
    else:
        console.print(build_calibration_table(cal_report))

    if not cal_report.passed:
        raise typer.Exit(code=int(ExitCode.DRIFT_DETECTED))


# ---------------------------------------------------------------------------
# Sprint 3 Helpers & Commands: keelci blame & keelci prune
# ---------------------------------------------------------------------------

_AXIS_ALIAS_MAP: dict[str, AxisCode] = {
    "M": "M",
    "MODEL": "M",
    "H": "H",
    "HARNESS": "H",
    "E": "E",
    "ENV": "E",
    "ENVIRONMENT": "E",
    "TOOL": "E",
    "TOOLS": "E",
    "TOOL_ENV": "E",
    "S": "S",
    "SCORER": "S",
    "VERIFIER": "S",
}


class _BlameHarborInfraError(KeelCIError):
    """CLI-local Exit 5 wrapper when lazy Harbor execution reports infra/dependency failure."""


def _load_harbor_module(module_name: str) -> Any:
    """Dynamically import a ``keelci.harbor`` submodule without static AST imports."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise _BlameHarborInfraError(
            f"Optional Harbor module '{module_name}' could not be loaded: {exc}"
        ) from exc


def _is_harbor_infra_or_dep_error(exc: BaseException) -> bool:
    """Return True if ``exc`` represents a Harbor dependency or infrastructure error."""
    return isinstance(exc, _BlameHarborInfraError) or type(exc).__name__ in {
        "HarborDependencyError",
        "HarborInfraError",
    }


def _validate_finite_float_cli(value: Any, *, field_name: str) -> float:
    """Validate finite non-bool numeric value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GateConfigError(
            f"Field '{field_name}' must be numeric, got {type(value).__name__}"
        )
    try:
        num = float(value)
    except OverflowError as exc:
        raise GateConfigError(
            f"Field '{field_name}' overflows IEEE-754 finite range: {value!r}"
        ) from exc
    if not math.isfinite(num):
        raise GateConfigError(f"Field '{field_name}' must be finite, got {value!r}")
    return 0.0 if num == 0.0 else num


def _validate_unit_float_cli(value: Any, *, field_name: str) -> float:
    """Validate finite non-bool reward scalar in ``[0.0, 1.0]``."""
    num = _validate_finite_float_cli(value, field_name=field_name)
    if not (0.0 <= num <= 1.0):
        raise GateConfigError(
            f"Reward field '{field_name}' must lie in [0.0, 1.0], got {num!r}"
        )
    return num


def _parse_axes_spec(
    raw_axes: str | Sequence[str] | None,
    *,
    lock_diff: LockDiff | None = None,
    include_scorer: bool = True,
) -> list[AxisCode]:
    """Normalize explicit ``--axes`` or ``LockDiff.changed_axes`` into canonical ``AxisCode``s."""
    tokens: list[str] = []
    if raw_axes is not None:
        if isinstance(raw_axes, str):
            tokens = [part.strip().upper() for part in raw_axes.split(",") if part.strip()]
        else:
            tokens = [str(part).strip().upper() for part in raw_axes if str(part).strip()]
    elif lock_diff is not None:
        tokens = [str(ax).strip().upper() for ax in lock_diff.changed_axes]

    if not tokens:
        return []

    seen: set[AxisCode] = set()
    for tok in tokens:
        mapped = _AXIS_ALIAS_MAP.get(tok)
        if mapped is None:
            raise GateConfigError(
                f"Unsupported axis specifier {tok!r}; "
                "expected M, H, E, S (or MODEL/HARNESS/TOOL_ENV/SCORER)"
            )
        if mapped == "S" and not include_scorer:
            continue
        seen.add(mapped)
    return [ax for ax in CANONICAL_AXIS_ORDER if ax in seen]


def _load_job_task_rewards_core(job_dir: Path) -> dict[str, float]:
    """Load mean per-task rewards from a Harbor job directory using pure ``keelci.core.atif``."""
    if not job_dir.is_dir():
        raise GateConfigError(f"Job directory does not exist: {job_dir}")
    infra_msg = _scan_job_dir_infra_error(job_dir)
    if infra_msg is not None:
        raise _BlameHarborInfraError(infra_msg)

    trial_dirs = [
        p
        for p in sorted(job_dir.iterdir(), key=lambda x: x.name)
        if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
    ]
    if not trial_dirs:
        raise GateConfigError(f"No trial subdirectories found in {job_dir}")

    grouped: dict[str, list[float]] = {}
    for trial_dir in trial_dirs:
        res_path = trial_dir / "result.json"
        if not res_path.is_file():
            continue
        norm_payload, _, exc_type, _, _ = _read_result_for_compat(res_path)
        if _is_infra_exception(exc_type):
            raise _BlameHarborInfraError(
                f"Infrastructure error on trial {trial_dir.name!r}: {exc_type}"
            )
        if norm_payload is not None:
            with tempfile.TemporaryDirectory() as tmp_dir:
                staged = Path(tmp_dir) / trial_dir.name
                _stage_trial_dir(trial_dir, staged, norm_payload)
                trial_model, _ = load_trial_result(staged / "result.json")
        else:
            trial_model, _ = load_trial_result(res_path)

        task_id = trial_model.resolved_task_id()
        reward_path = trial_dir / "verifier" / "reward.json"
        if not reward_path.is_file():
            reward_path = trial_dir / "reward.json"

        reward_val: float
        if reward_path.is_file():
            reward_val = load_reward_file(reward_path).reward
        elif trial_model.verifier_result is not None and trial_model.verifier_result.rewards:
            rmap = trial_model.verifier_result.rewards
            raw_r = rmap.get("reward", rmap.get("score"))
            if raw_r is None and len(rmap) == 1:
                raw_r = next(iter(rmap.values()))
            if raw_r is None:
                raise GateConfigError(f"Ambiguous verifier_result.rewards in {res_path}")
            reward_val = _validate_unit_float_cli(raw_r, field_name="verifier_result.reward")
        elif trial_model.passed is not None:
            reward_val = 1.0 if trial_model.passed else 0.0
        else:
            raise GateConfigError(
                f"Trial directory {trial_dir} is missing reward.json and passed outcome"
            )
        grouped.setdefault(task_id, []).append(reward_val)

    if not grouped:
        raise GateConfigError(f"No valid trial result.json files found in {job_dir}")

    return {
        tid: math.fsum(vals) / float(len(vals))
        for tid, vals in sorted(grouped.items())
    }


def _load_duckdb_task_rewards_core(store: DuckDBTrajectoryStore, run_id: str) -> dict[str, float]:
    """Load mean per-task rewards from DuckDB ``trials`` without importing ``keelci.harbor``."""
    infra_msg = _scan_db_run_infra_error(store, run_id)
    if infra_msg is not None:
        raise _BlameHarborInfraError(infra_msg)
    trials = store.list_trials(run_id)
    if not trials:
        raise GateConfigError(f"No trials found in DuckDB store for run_id={run_id!r}")
    grouped: dict[str, list[float]] = {}
    for tr in trials:
        if tr.reward is not None:
            rval = _validate_unit_float_cli(tr.reward, field_name=f"trial[{tr.trial_id}].reward")
        elif tr.passed is not None:
            rval = 1.0 if tr.passed else 0.0
        else:
            raise GateConfigError(
                f"Trial {tr.trial_id!r} in run {run_id!r} has neither reward nor passed outcome"
            )
        grouped.setdefault(tr.task_id, []).append(rval)
    return {
        tid: math.fsum(vals) / float(len(vals))
        for tid, vals in sorted(grouped.items())
    }


def _load_rewards_json_map(path: Path, *, allow_nested_key: str | None = None) -> dict[str, float]:
    """Load a finite ``task_id -> float`` reward mapping from JSON."""
    if not path.is_file():
        raise GateConfigError(f"Rewards JSON file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_non_finite_json)
    if not isinstance(raw, Mapping):
        raise GateConfigError(f"Rewards JSON {path} must be a JSON object")
    target: Mapping[str, Any] = raw
    if allow_nested_key and allow_nested_key in raw and isinstance(raw[allow_nested_key], Mapping):
        target = raw[allow_nested_key]
    out: dict[str, float] = {}
    for k, v in sorted(target.items(), key=lambda kv: str(kv[0])):
        if not isinstance(k, str) or not k.strip():
            raise GateConfigError(f"Invalid task_id key {k!r} in {path}")
        clean_tid = k.strip()
        if clean_tid in out:
            raise GateConfigError(
                f"Duplicate task_id after stripping whitespace in {path}: {clean_tid!r}"
            )
        out[clean_tid] = _validate_unit_float_cli(v, field_name=f"{path.name}[{k!r}]")
    if not out:
        raise GateConfigError(f"Rewards mapping in {path} cannot be empty")
    return out


def _compare_regrade_rewards_core(
    baseline_rewards: Mapping[str, float],
    regraded_rewards: Mapping[str, float],
    *,
    lock_scorer_changed: bool = False,
    tolerance: float = 1e-9,
) -> dict[str, Any]:
    """Compare baseline vs regraded task rewards at $0 AI spend."""
    if not baseline_rewards:
        raise GateConfigError("Baseline rewards mapping cannot be empty")
    if not regraded_rewards:
        raise GateConfigError("Regraded rewards mapping cannot be empty")
    base_keys = set(baseline_rewards.keys())
    reg_keys = set(regraded_rewards.keys())
    missing = sorted(base_keys - reg_keys)
    extra = sorted(reg_keys - base_keys)
    if missing or extra:
        raise GateConfigError(
            f"Regrade task mismatch: missing={missing!r}, extra={extra!r}"
        )

    deltas: dict[str, float] = {}
    shifted: list[str] = []
    for tid in sorted(base_keys):
        b_val = _validate_unit_float_cli(baseline_rewards[tid], field_name=f"base[{tid!r}]")
        r_val = _validate_unit_float_cli(regraded_rewards[tid], field_name=f"regrade[{tid!r}]")
        delta = r_val - b_val
        deltas[tid] = 0.0 if delta == 0.0 else delta
        if abs(delta) > tolerance:
            shifted.append(tid)

    drift = bool(shifted)
    status = "SCORER_DRIFT" if drift else "NO_SCORER_DRIFT"
    return {
        "status": status,
        "recommended_exit_code": int(ExitCode.CONTRACT_MISMATCH if drift else ExitCode.OK),
        "shifted_tasks": shifted,
        "reward_deltas": deltas,
        "baseline_rewards": dict(baseline_rewards),
        "regraded_rewards": dict(regraded_rewards),
        "missing_in_regrade": [],
        "extra_in_regrade": [],
        "evaluated_tasks": len(base_keys),
        "lock_scorer_changed": lock_scorer_changed,
        "tolerance": tolerance,
        "ai_spend_usd": 0.0,
    }


def _load_offline_regrade_json(
    regrade_json: Path,
    *,
    baseline_rewards: Mapping[str, float] | None,
    lock_scorer_changed: bool,
    tolerance: float,
) -> dict[str, Any]:
    """Parse offline ``--regrade-json`` supporting all 3 canonical JSON shapes."""
    if not regrade_json.is_file():
        raise GateConfigError(f"Regrade JSON file not found: {regrade_json}")
    raw = json.loads(
        regrade_json.read_text(encoding="utf-8"),
        parse_constant=_reject_non_finite_json,
    )
    if not isinstance(raw, Mapping):
        raise GateConfigError(f"Regrade JSON {regrade_json} must be a JSON object")

    # Shape 3: Serialized RegradeIsolationResult
    if "status" in raw and "regraded_rewards" in raw:
        raw_status = raw["status"]
        if not isinstance(raw_status, str) or raw_status not in (
            "SCORER_DRIFT",
            "NO_SCORER_DRIFT",
        ):
            raise GateConfigError(f"Invalid regrade status {raw_status!r} in {regrade_json}")
        status = raw_status
        ai_spend = _validate_finite_float_cli(
            raw.get("ai_spend_usd", 0.0), field_name="ai_spend_usd"
        )
        if ai_spend != 0.0:
            raise GateConfigError(
                f"$0 regrade isolation requires ai_spend_usd == 0.0, got {ai_spend!r}"
            )
        reg_map = raw["regraded_rewards"]
        if not isinstance(reg_map, Mapping) or not reg_map:
            raise GateConfigError("regraded_rewards must be a non-empty mapping")
        clean_reg_map: dict[str, float] = {}
        for k, v in sorted(reg_map.items(), key=lambda kv: str(kv[0])):
            if not isinstance(k, str) or not k.strip():
                raise GateConfigError(f"Invalid task_id in regraded_rewards: {k!r}")
            clean_tid = k.strip()
            if clean_tid in clean_reg_map:
                raise GateConfigError(
                    "Duplicate task_id after stripping whitespace in "
                    f"regraded_rewards: {clean_tid!r}"
                )
            clean_reg_map[clean_tid] = _validate_unit_float_cli(
                v, field_name=f"regraded_rewards[{k!r}]"
            )

        clean_base_map: dict[str, float] = {}
        if "baseline_rewards" in raw:
            raw_base = raw["baseline_rewards"]
            if not isinstance(raw_base, Mapping):
                raise GateConfigError("baseline_rewards must be a mapping")
            for k, v in sorted(raw_base.items(), key=lambda kv: str(kv[0])):
                if not isinstance(k, str) or not k.strip():
                    raise GateConfigError(f"Invalid task_id in baseline_rewards: {k!r}")
                clean_tid = k.strip()
                if clean_tid in clean_base_map:
                    raise GateConfigError(
                        "Duplicate task_id after stripping whitespace in "
                        f"baseline_rewards: {clean_tid!r}"
                    )
                clean_base_map[clean_tid] = _validate_unit_float_cli(
                    v, field_name=f"baseline_rewards[{k!r}]"
                )

        clean_deltas: dict[str, float] = {}
        if "reward_deltas" in raw:
            raw_deltas = raw["reward_deltas"]
            if not isinstance(raw_deltas, Mapping):
                raise GateConfigError("reward_deltas must be a mapping")
            for k, v in sorted(raw_deltas.items(), key=lambda kv: str(kv[0])):
                if not isinstance(k, str) or not k.strip():
                    raise GateConfigError(f"Invalid task_id in reward_deltas: {k!r}")
                clean_tid = k.strip()
                if clean_tid in clean_deltas:
                    raise GateConfigError(
                        "Duplicate task_id after stripping whitespace in "
                        f"reward_deltas: {clean_tid!r}"
                    )
                dval = _validate_finite_float_cli(v, field_name=f"reward_deltas[{k!r}]")
                if not (-1.0 <= dval <= 1.0):
                    raise GateConfigError(
                        f"reward_deltas[{k!r}] must lie in [-1.0, 1.0], got {dval!r}"
                    )
                clean_deltas[clean_tid] = dval

        shifted: list[str] = []
        if "shifted_tasks" in raw:
            raw_shifted = raw["shifted_tasks"]
            if isinstance(raw_shifted, (str, bytes, bytearray)) or not isinstance(
                raw_shifted, Sequence
            ):
                raise GateConfigError("shifted_tasks must be a sequence of task ID strings")
            seen_shifted: set[str] = set()
            for item in raw_shifted:
                if not isinstance(item, str) or not item.strip():
                    raise GateConfigError(
                        f"Invalid task_id in shifted_tasks: {item!r}"
                    )
                clean_item = item.strip()
                if clean_item in seen_shifted:
                    raise GateConfigError(
                        "Duplicate task_id after stripping whitespace in "
                        f"shifted_tasks: {clean_item!r}"
                    )
                seen_shifted.add(clean_item)
                shifted.append(clean_item)

        if status == "SCORER_DRIFT" and not shifted and clean_deltas:
            shifted = [k for k, v in clean_deltas.items() if abs(v) > tolerance]

        if "evaluated_tasks" in raw:
            raw_eval = raw["evaluated_tasks"]
            if (
                isinstance(raw_eval, bool)
                or not isinstance(raw_eval, int)
                or raw_eval < 0
            ):
                raise GateConfigError(
                    f"evaluated_tasks must be a non-bool integer >= 0, got {raw_eval!r}"
                )
            evaluated_tasks = int(raw_eval)
        else:
            evaluated_tasks = len(clean_reg_map)

        if "lock_scorer_changed" in raw:
            raw_lsc = raw["lock_scorer_changed"]
            if not isinstance(raw_lsc, bool):
                raise GateConfigError(
                    f"lock_scorer_changed must be a boolean, got {raw_lsc!r}"
                )
            resolved_lock_scorer = raw_lsc
        else:
            resolved_lock_scorer = lock_scorer_changed

        return {
            "status": status,
            "recommended_exit_code": int(
                ExitCode.CONTRACT_MISMATCH if status == "SCORER_DRIFT" else ExitCode.OK
            ),
            "shifted_tasks": shifted,
            "reward_deltas": clean_deltas,
            "baseline_rewards": clean_base_map,
            "regraded_rewards": clean_reg_map,
            "evaluated_tasks": evaluated_tasks,
            "lock_scorer_changed": resolved_lock_scorer,
            "tolerance": tolerance,
            "ai_spend_usd": 0.0,
        }

    # Shape 2: {"baseline_rewards": {...}, "regraded_rewards": {...}}
    if "baseline_rewards" in raw and "regraded_rewards" in raw:
        b_raw = raw["baseline_rewards"]
        r_raw = raw["regraded_rewards"]
        if not isinstance(b_raw, Mapping) or not isinstance(r_raw, Mapping):
            raise GateConfigError("baseline_rewards and regraded_rewards must be mappings")
        clean_b: dict[str, float] = {}
        for k, v in sorted(b_raw.items(), key=lambda kv: str(kv[0])):
            if not isinstance(k, str) or not k.strip():
                raise GateConfigError(f"Invalid task_id in baseline_rewards: {k!r}")
            clean_tid = k.strip()
            if clean_tid in clean_b:
                raise GateConfigError(
                    "Duplicate task_id after stripping whitespace in "
                    f"baseline_rewards: {clean_tid!r}"
                )
            clean_b[clean_tid] = _validate_unit_float_cli(
                v, field_name=f"baseline_rewards[{k!r}]"
            )
        clean_r: dict[str, float] = {}
        for k, v in sorted(r_raw.items(), key=lambda kv: str(kv[0])):
            if not isinstance(k, str) or not k.strip():
                raise GateConfigError(f"Invalid task_id in regraded_rewards: {k!r}")
            clean_tid = k.strip()
            if clean_tid in clean_r:
                raise GateConfigError(
                    "Duplicate task_id after stripping whitespace in "
                    f"regraded_rewards: {clean_tid!r}"
                )
            clean_r[clean_tid] = _validate_unit_float_cli(
                v, field_name=f"regraded_rewards[{k!r}]"
            )
        return _compare_regrade_rewards_core(
            clean_b,
            clean_r,
            lock_scorer_changed=lock_scorer_changed,
            tolerance=tolerance,
        )

    # Shape 1: Flat {task_id: reward}
    target_r: Mapping[str, Any] = raw
    if "rewards" in raw and isinstance(raw["rewards"], Mapping):
        target_r = raw["rewards"]
    clean_reg: dict[str, float] = {}
    for k, v in sorted(target_r.items(), key=lambda kv: str(kv[0])):
        if not isinstance(k, str) or not k.strip():
            raise GateConfigError(f"Invalid task_id in regrade rewards: {k!r}")
        clean_tid = k.strip()
        if clean_tid in clean_reg:
            raise GateConfigError(
                f"Duplicate task_id after stripping whitespace in regrade rewards: {clean_tid!r}"
            )
        clean_reg[clean_tid] = _validate_unit_float_cli(v, field_name=f"regraded[{k!r}]")
    if baseline_rewards is None:
        raise GateConfigError(
            "Flat --regrade-json requires --baseline, --baseline-rewards-json, "
            "or --baseline-run-id to supply baseline rewards"
        )
    return _compare_regrade_rewards_core(
        baseline_rewards,
        clean_reg,
        lock_scorer_changed=lock_scorer_changed,
        tolerance=tolerance,
    )


def _load_cells_from_json(
    cells_json: Path,
    *,
    explicit_axes: Sequence[AxisCode] | None,
    explicit_total_tasks: int | None,
) -> tuple[dict[str, dict[str, float]], list[AxisCode] | None, int | None]:
    """Load counterfactual cell outcomes from JSON (raw map or CounterfactualScheduleResult)."""
    if not cells_json.is_file():
        raise GateConfigError(f"Cells JSON file not found: {cells_json}")
    raw = json.loads(
        cells_json.read_text(encoding="utf-8"),
        parse_constant=_reject_non_finite_json,
    )
    if not isinstance(raw, Mapping):
        raise GateConfigError(f"Cells JSON {cells_json} must be a JSON object")

    json_axes: list[AxisCode] | None = None
    json_total: int | None = None
    outcomes_obj: Mapping[str, Any] = raw
    if "outcomes_by_task" in raw and isinstance(raw["outcomes_by_task"], Mapping):
        outcomes_obj = raw["outcomes_by_task"]
        raw_axes_val = raw.get("axes")
        if isinstance(raw_axes_val, Sequence) and not isinstance(raw_axes_val, str):
            json_axes = _parse_axes_spec([str(a) for a in raw_axes_val])
        raw_n_total = raw.get("n_total")
        raw_total_tasks = raw.get("total_tasks")
        if "n_total" in raw and raw_n_total is not None:
            if isinstance(raw_n_total, bool) or not isinstance(raw_n_total, int):
                raise GateConfigError(
                    f"Field 'n_total' in {cells_json} must be a non-bool integer, "
                    f"got {raw_n_total!r}"
                )
            json_total = int(raw_n_total)
        elif "total_tasks" in raw and raw_total_tasks is not None:
            if isinstance(raw_total_tasks, bool) or not isinstance(raw_total_tasks, int):
                raise GateConfigError(
                    f"Field 'total_tasks' in {cells_json} must be a non-bool integer, "
                    f"got {raw_total_tasks!r}"
                )
            json_total = int(raw_total_tasks)

    outcomes: dict[str, dict[str, float]] = {}
    for task_id, cell_map in outcomes_obj.items():
        if not isinstance(task_id, str) or not task_id.strip():
            raise GateConfigError(f"Invalid task_id key {task_id!r} in {cells_json}")
        clean_tid = task_id.strip()
        if clean_tid in outcomes:
            raise GateConfigError(
                f"Duplicate task_id after stripping whitespace in {cells_json}: {clean_tid!r}"
            )
        if not isinstance(cell_map, Mapping):
            raise GateConfigError(
                f"Expected cell->reward mapping for task {task_id!r} in {cells_json}"
            )
        clean_cells: dict[str, float] = {}
        for cell_key, rval in cell_map.items():
            if not isinstance(cell_key, str) or not cell_key.strip():
                raise GateConfigError(
                    f"Invalid cell key {cell_key!r} for task {clean_tid!r} in {cells_json}"
                )
            clean_cell = cell_key.strip()
            if clean_cell in clean_cells:
                raise GateConfigError(
                    f"Duplicate cell key after stripping whitespace for task {clean_tid!r} "
                    f"in {cells_json}: {clean_cell!r}"
                )
            clean_cells[clean_cell] = _validate_finite_float_cli(
                rval, field_name=f"{clean_tid}[{cell_key!r}]"
            )
        outcomes[clean_tid] = clean_cells

    resolved_axes = list(explicit_axes) if explicit_axes else json_axes
    resolved_total = explicit_total_tasks if explicit_total_tasks is not None else json_total
    return outcomes, resolved_axes, resolved_total


def _load_cells_from_dir(
    cell_dir: Path,
    *,
    explicit_axes: Sequence[AxisCode] | None,
) -> tuple[dict[str, dict[str, float]], list[AxisCode]]:
    """Load counterfactual cell job subdirectories ``<cell_dir>/<cell_bitstring>/``."""
    if not cell_dir.is_dir():
        raise GateConfigError(f"Cell directory does not exist: {cell_dir}")
    sub_dirs = [
        p
        for p in sorted(cell_dir.iterdir(), key=lambda x: x.name)
        if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
    ]
    if not sub_dirs:
        raise GateConfigError(f"No cell subdirectories found in {cell_dir}")

    bit_len: int | None = None
    outcomes_by_task: dict[str, dict[str, float]] = {}
    for sub in sub_dirs:
        cell_id = sub.name.strip()
        if not cell_id or any(ch not in ("0", "1") for ch in cell_id):
            raise GateConfigError(
                f"Counterfactual cell subdirectory {sub.name!r} "
                "must be a binary bitstring (e.g. '00', '01')"
            )
        if bit_len is None:
            bit_len = len(cell_id)
        elif len(cell_id) != bit_len:
            raise GateConfigError(
                f"Inconsistent cell bitstring lengths in {cell_dir}: {len(cell_id)} vs {bit_len}"
            )
        cell_rewards = _load_job_task_rewards_core(sub)
        for task_id, reward in cell_rewards.items():
            outcomes_by_task.setdefault(task_id, {})[cell_id] = reward

    assert bit_len is not None
    if explicit_axes:
        if len(explicit_axes) != bit_len:
            raise GateConfigError(
                f"--axes count ({len(explicit_axes)}) does not match "
                f"cell bitstring width ({bit_len})"
            )
        resolved_axes = list(explicit_axes)
    else:
        if bit_len > len(CANONICAL_AXIS_ORDER):
            raise GateConfigError(f"Cell bitstring width {bit_len} exceeds 4 axes")
        resolved_axes = list(CANONICAL_AXIS_ORDER[:bit_len])

    return outcomes_by_task, resolved_axes


@app.command("blame")
def blame(
    baseline: Annotated[
        Path | None,
        typer.Option(
            "--baseline", "-b", "--baseline-dir", help="Baseline Harbor job directory"
        ),
    ] = None,
    candidate: Annotated[
        Path | None,
        typer.Option(
            "--candidate", "-c", "--candidate-dir", help="Candidate Harbor job directory"
        ),
    ] = None,
    base_lock: Annotated[
        Path | None,
        typer.Option("--base-lock", help="Baseline harness.lock.yaml"),
    ] = None,
    cand_lock: Annotated[
        Path | None,
        typer.Option("--cand-lock", help="Candidate harness.lock.yaml"),
    ] = None,
    diff: Annotated[
        Path | None,
        typer.Option("--diff", help="Precomputed LockDiff JSON file"),
    ] = None,
    regrade_only: Annotated[
        bool,
        typer.Option("--regrade-only", help="Run $0 scorer-drift isolation only"),
    ] = False,
    verifier_override: Annotated[
        Path | None,
        typer.Option("--verifier-override", help="Verifier/tests override path for live regrade"),
    ] = None,
    regrade_json: Annotated[
        Path | None,
        typer.Option(
            "--regrade-json",
            "--regraded-json",
            help="Offline regrade rewards or RegradeIsolationResult JSON",
        ),
    ] = None,
    baseline_rewards_json: Annotated[
        Path | None,
        typer.Option("--baseline-rewards-json", help="Offline baseline task rewards JSON"),
    ] = None,
    cells_json: Annotated[
        Path | None,
        typer.Option(
            "--cells-json",
            "--outcomes-json",
            help="Offline counterfactual cell outcomes JSON",
        ),
    ] = None,
    cell_dir: Annotated[
        Path | None,
        typer.Option("--cell-dir", help="Directory containing <cell_bitstring>/ job subdirs"),
    ] = None,
    axes: Annotated[
        str | None,
        typer.Option("--axes", help="Comma-separated axes to attribute (e.g. M,H,E,S)"),
    ] = None,
    total_tasks: Annotated[
        int | None,
        typer.Option("--total-tasks", help="Total suite task count for Phi_suite scaling"),
    ] = None,
    tolerance: Annotated[
        float,
        typer.Option(
            "--tolerance", "--discordant-tol", help="Reward delta tolerance (default 1e-9)"
        ),
    ] = 1e-9,
    include_scorer: Annotated[
        bool,
        typer.Option(
            "--include-scorer/--no-include-scorer",
            help="Include Scorer (S) axis when mapping LockDiff",
        ),
    ] = True,
    changepoint_json: Annotated[
        Path | None,
        typer.Option(
            "--changepoint-json",
            "--series-json",
            help="JSON containing sequential series {'values': [...], 'mean0': ..., 'std0': ...}",
        ),
    ] = None,
    detector: Annotated[
        str,
        typer.Option(
            "--detector",
            "--changepoint-method",
            help="Changepoint detector: cusum, ewma, or both",
        ),
    ] = "both",
    mean0: Annotated[
        float | None,
        typer.Option("--mean0", help="Optional baseline mean0 override for changepoint"),
    ] = None,
    std0: Annotated[
        float | None,
        typer.Option("--std0", help="Optional baseline std0 override for changepoint"),
    ] = None,
    db_path: Annotated[
        Path,
        typer.Option("--db-path", help="DuckDB trajectory store path"),
    ] = DEFAULT_DB_PATH,
    store_dir: Annotated[
        Path | None,
        typer.Option("--store-dir", help="Directory containing keelci.duckdb"),
    ] = None,
    gate_run_id: Annotated[
        str | None,
        typer.Option("--gate-run-id", help="Optional gate_run_id for report/HTML context"),
    ] = None,
    baseline_run_id: Annotated[
        str | None,
        typer.Option("--baseline-run-id", help="Baseline run_id in DuckDB"),
    ] = None,
    candidate_run_id: Annotated[
        str | None,
        typer.Option("--candidate-run-id", help="Candidate run_id in DuckDB"),
    ] = None,
    constraints: Annotated[
        Path | None,
        typer.Option("--constraints", help="Optional constraints.yaml path"),
    ] = None,
    pr_card: Annotated[
        Path | None,
        typer.Option("--pr-card", help="Write GitHub PR Comment Card Markdown to path"),
    ] = None,
    html: Annotated[
        Path | None,
        typer.Option("--html", help="Write static HTML5/SVG dashboard to path"),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit deterministic Blame JSON output"),
    ] = False,
) -> None:
    """Run $0 scorer-drift isolation, 2nd-order Shapley-Taylor blame, and CUSUM/EWMA onset."""
    store: DuckDBTrajectoryStore | None = None
    regrade_info: dict[str, Any] | None = None
    attr_res: ShapleyTaylorResult | None = None
    cp_res: ChangepointResult | None = None
    cp_cusum: ChangepointResult | None = None
    cp_ewma: ChangepointResult | None = None
    resolved_detector: Literal["cusum", "ewma", "both"] | None = None
    lock_diff_obj: LockDiff | None = None
    traces: list[dict[str, Any]] = []

    try:
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise GateConfigError(f"--tolerance must be finite >= 0, got {tolerance!r}")
        if total_tasks is not None and (isinstance(total_tasks, bool) or total_tasks < 0):
            raise GateConfigError(f"--total-tasks must be >= 0, got {total_tasks!r}")
        norm_det = detector.strip().lower()
        if norm_det not in ("cusum", "ewma", "both"):
            raise GateConfigError(
                f"--detector must be 'cusum', 'ewma', or 'both', got {detector!r}"
            )
        if constraints is not None:
            load_constraints(constraints)

        if diff is not None:
            lock_diff_obj = _load_lock_diff_json(diff)
        elif base_lock is not None or cand_lock is not None:
            if base_lock is None or cand_lock is None:
                raise GateConfigError("Provide both --base-lock and --cand-lock together.")
            lock_diff_obj = diff_locks(load_lock(base_lock), load_lock(cand_lock))

        explicit_axes = _parse_axes_spec(axes) if axes is not None else None
        inferred_axes = _parse_axes_spec(
            axes, lock_diff=lock_diff_obj, include_scorer=include_scorer
        )

        resolved_db_path = _resolve_db_path(db_path, store_dir)
        if resolved_db_path.is_file() and (baseline_run_id is not None or gate_run_id is not None):
            store = DuckDBTrajectoryStore(resolved_db_path)

        # Helper to resolve baseline rewards lazily without touching Harbor
        def _resolve_baseline_rewards() -> dict[str, float] | None:
            if baseline_rewards_json is not None:
                return _load_rewards_json_map(baseline_rewards_json, allow_nested_key="rewards")
            if baseline is not None:
                return _load_job_task_rewards_core(baseline)
            if store is not None and baseline_run_id is not None:
                return _load_duckdb_task_rewards_core(store, baseline_run_id)
            return None

        # Step 1: $0 Scorer-Drift Isolation (offline JSON or lazy live Harbor regrade)
        if regrade_json is not None:
            base_rewards_opt = _resolve_baseline_rewards()
            regrade_info = _load_offline_regrade_json(
                regrade_json,
                baseline_rewards=base_rewards_opt,
                lock_scorer_changed=bool(
                    lock_diff_obj.scorer_drift_detected if lock_diff_obj is not None else False
                ),
                tolerance=tolerance,
            )
        elif regrade_only or verifier_override is not None:
            regrade_mod = _load_harbor_module("keelci.harbor.regrade_bridge")
            base_rewards_opt = (
                _load_rewards_json_map(baseline_rewards_json, allow_nested_key="rewards")
                if baseline_rewards_json is not None
                else None
            )
            live_res = regrade_mod.isolate_scorer_drift(
                baseline,
                verifier_override=verifier_override,
                lock_diff=lock_diff_obj,
                baseline_rewards=base_rewards_opt,
                store=store,
                baseline_run_id=baseline_run_id,
                tolerance=tolerance,
            )
            regrade_info = live_res.model_dump(mode="json")

        # Short-circuit on SCORER_DRIFT -> ExitCode 3 (CONTRACT_MISMATCH)
        if regrade_info is not None and regrade_info["status"] == "SCORER_DRIFT":
            blame_summary = blame_summary_from_results(regrade=regrade_info)
            exit_code = int(ExitCode.CONTRACT_MISMATCH)
            resolved_gid = gate_run_id or f"blame-{uuid.uuid4().hex[:8]}"
            if store is not None and gate_run_id is not None:
                traces = store.list_eprocess_traces(gate_run_id)
            payload = build_gate_report_payload(
                gate_run_id=resolved_gid,
                candidate_run_id=candidate_run_id or "candidate",
                baseline_run_id=baseline_run_id,
                exit_code=exit_code,
                lock_diff=lock_diff_obj,
                baseline_dir=str(baseline) if baseline is not None else None,
                candidate_dir=str(candidate) if candidate is not None else None,
                constraints_path=str(constraints) if constraints is not None else None,
                traces=traces,
                blame=blame_summary,
            )
            _write_report_artifacts_or_exit(
                payload,
                pr_card=pr_card,
                sarif=None,
                harbor_metric=None,
                html=html,
                traces=traces,
                context="blame",
            )
            if as_json:
                out_obj = blame_summary.model_dump(mode="json")
                out_obj.update(
                    {
                        "exit_code": exit_code,
                        "verdict": verdict_for_exit_code(exit_code),
                        "status": blame_summary.regrade_status,
                        "ai_spend_usd": blame_summary.regrade_ai_spend_usd,
                        "blame": blame_summary.model_dump(mode="json"),
                    }
                )
                typer.echo(json.dumps(out_obj, indent=2, allow_nan=False))
            else:
                console.print(
                    build_blame_renderable(
                        blame_summary,
                        ascii_only=not _can_encode(console.encoding, "█░—"),
                    )
                )
            raise typer.Exit(code=exit_code)

        # Step 2: 2nd-Order Shapley-Taylor Attribution (unless --regrade-only)
        if not regrade_only:
            if cells_json is not None:
                outcomes, json_axes, json_total = _load_cells_from_json(
                    cells_json,
                    explicit_axes=explicit_axes,
                    explicit_total_tasks=total_tasks,
                )
                attr_axes = json_axes if json_axes else (inferred_axes or None)
                attr_res = compute_shapley_taylor(
                    outcomes,
                    axes=attr_axes,
                    total_tasks=json_total,
                    discordant_tol=tolerance,
                )
            elif cell_dir is not None:
                outcomes, dir_axes = _load_cells_from_dir(
                    cell_dir,
                    explicit_axes=explicit_axes or (inferred_axes if inferred_axes else None),
                )
                attr_res = compute_shapley_taylor(
                    outcomes,
                    axes=dir_axes,
                    total_tasks=total_tasks,
                    discordant_tol=tolerance,
                )
            elif baseline is not None and candidate is not None and inferred_axes:
                sched_mod = _load_harbor_module("keelci.harbor.scheduler")
                base_rewards = _load_job_task_rewards_core(baseline)
                cand_rewards = _load_job_task_rewards_core(candidate)
                common_tasks = sorted(set(base_rewards.keys()) & set(cand_rewards.keys()))
                if not common_tasks:
                    raise GateConfigError(
                        "No overlapping task IDs between baseline and candidate directories"
                    )
                sched = sched_mod.CounterfactualScheduler()
                cell_runner = sched_mod.HarborCellRunner()
                sched_res = sched.schedule_and_run(
                    task_ids=common_tasks,
                    cell_runner=cell_runner,
                    axes=inferred_axes,
                    baseline_outcomes=base_rewards,
                    candidate_outcomes=cand_rewards,
                    baseline_ref=baseline,
                    candidate_ref=candidate,
                    discordant_tol=tolerance,
                    include_scorer=include_scorer,
                )
                attr_res = compute_shapley_taylor_from_schedule(
                    sched_res, discordant_tol=tolerance
                )

        # Step 3: CUSUM / EWMA Changepoint Detection
        if changepoint_json is not None:
            if not changepoint_json.is_file():
                raise GateConfigError(f"Changepoint JSON file not found: {changepoint_json}")
            cp_raw = json.loads(
                changepoint_json.read_text(encoding="utf-8"),
                parse_constant=_reject_non_finite_json,
            )
            if isinstance(cp_raw, list):
                cp_values = [
                    _validate_finite_float_cli(v, field_name=f"values[{i}]")
                    for i, v in enumerate(cp_raw)
                ]
                cp_mean0 = mean0
                cp_std0 = std0
            elif isinstance(cp_raw, Mapping):
                raw_vals = cp_raw.get("values")
                if not isinstance(raw_vals, list):
                    raise GateConfigError(
                        f"Changepoint JSON {changepoint_json} must include a 'values' list"
                    )
                cp_values = [
                    _validate_finite_float_cli(v, field_name=f"values[{i}]")
                    for i, v in enumerate(raw_vals)
                ]
                cp_mean0 = (
                    mean0
                    if mean0 is not None
                    else (
                        _validate_finite_float_cli(cp_raw["mean0"], field_name="mean0")
                        if "mean0" in cp_raw
                        else None
                    )
                )
                cp_std0 = (
                    std0
                    if std0 is not None
                    else (
                        _validate_finite_float_cli(cp_raw["std0"], field_name="std0")
                        if "std0" in cp_raw
                        else None
                    )
                )
            else:
                raise GateConfigError(
                    f"Changepoint JSON {changepoint_json} must be an object or list"
                )

            if cp_mean0 is None or cp_std0 is None:
                raise ChangepointError(
                    "Changepoint detection requires finite 'mean0' and 'std0' (> 0)"
                )
            resolved_detector = norm_det  # type: ignore[assignment]
            if norm_det in ("cusum", "both"):
                cp_cusum = detect_cusum(cp_values, cp_mean0, cp_std0)
            if norm_det in ("ewma", "both"):
                cp_ewma = detect_ewma(cp_values, cp_mean0, cp_std0)

            if norm_det == "cusum":
                cp_res = cp_cusum
            elif norm_det == "ewma":
                cp_res = cp_ewma
            else:
                assert cp_cusum is not None and cp_ewma is not None
                if cp_cusum.triggered and cp_ewma.triggered:
                    assert cp_cusum.onset_idx is not None and cp_ewma.onset_idx is not None
                    cp_res = (
                        cp_cusum
                        if cp_cusum.onset_idx <= cp_ewma.onset_idx
                        else cp_ewma
                    )
                elif cp_cusum.triggered:
                    cp_res = cp_cusum
                elif cp_ewma.triggered:
                    cp_res = cp_ewma
                else:
                    cp_res = cp_cusum if cp_cusum.max_stat >= cp_ewma.max_stat else cp_ewma

        if regrade_info is None and attr_res is None and cp_res is None:
            raise GateConfigError(
                "Provide at least one of --regrade-json, --regrade-only, --cells-json, "
                "--cell-dir, or --changepoint-json."
            )

        if store is not None and gate_run_id is not None:
            traces = store.list_eprocess_traces(gate_run_id)
    except typer.Exit:
        raise
    except (
        ATIFValidationError,
        AttributionError,
        ChangepointError,
        ConstraintConfigError,
        GateConfigError,
        LockIntegrityError,
        OSError,
        ValueError,
        yaml.YAMLError,
        KeelCIError,
    ) as exc:
        if _is_harbor_infra_or_dep_error(exc):
            err_console.print(build_exit5_panel(exc, context="blame", prefix="Harbor error:"))
            raise typer.Exit(code=int(ExitCode.INFRA_ERROR)) from exc
        err_console.print(build_exit2_panel(exc, context="blame", prefix="Blame error:"))
        raise typer.Exit(code=int(ExitCode.USAGE_CONFIG)) from exc
    finally:
        if store is not None:
            store.close()

    blame_summary = blame_summary_from_results(
        attribution=attr_res,
        regrade=regrade_info,
        changepoint=cp_res,
        changepoint_detector=resolved_detector,
    )
    exit_code = int(ExitCode.OK)
    resolved_gid = gate_run_id or f"blame-{uuid.uuid4().hex[:8]}"
    payload = build_gate_report_payload(
        gate_run_id=resolved_gid,
        candidate_run_id=candidate_run_id or "candidate",
        baseline_run_id=baseline_run_id,
        exit_code=exit_code,
        lock_diff=lock_diff_obj,
        baseline_dir=str(baseline) if baseline is not None else None,
        candidate_dir=str(candidate) if candidate is not None else None,
        constraints_path=str(constraints) if constraints is not None else None,
        traces=traces,
        blame=blame_summary,
    )
    _write_report_artifacts_or_exit(
        payload,
        pr_card=pr_card,
        sarif=None,
        harbor_metric=None,
        html=html,
        traces=traces,
        context="blame",
    )

    if as_json:
        out_obj = blame_summary.model_dump(mode="json")
        out_obj.update(
            {
                "exit_code": exit_code,
                "verdict": verdict_for_exit_code(exit_code),
                "status": blame_summary.regrade_status,
                "ai_spend_usd": blame_summary.regrade_ai_spend_usd,
                "triggered": blame_summary.changepoint_triggered,
                "alarm_idx": blame_summary.changepoint_alarm_idx,
                "onset_idx": blame_summary.changepoint_onset_idx,
                "direction": blame_summary.changepoint_direction,
                "max_stat": blame_summary.changepoint_max_stat,
                "blame": blame_summary.model_dump(mode="json"),
            }
        )
        if cp_cusum is not None:
            out_obj["cusum"] = cp_cusum.model_dump(mode="json")
        if cp_ewma is not None:
            out_obj["ewma"] = cp_ewma.model_dump(mode="json")
        typer.echo(json.dumps(out_obj, indent=2, allow_nan=False))
    else:
        console.print(
            build_blame_renderable(
                blame_summary,
                ascii_only=not _can_encode(console.encoding, "█░—"),
            )
        )
    raise typer.Exit(code=exit_code)


def _load_prune_observations_input(
    source: Path,
    *,
    constraints: ConstraintsConfig | None = None,
) -> dict[str, PruneTaskObservation]:
    """Load per-task pruning observations from a Harbor job directory or JSON file."""
    if source.is_dir():
        infra_msg = _scan_job_dir_infra_error(source)
        if infra_msg is not None:
            raise PrunerConfigError(f"Infrastructure failure in {source}: {infra_msg}")
        mem_store = DuckDBTrajectoryStore(":memory:")
        try:
            count, traj_map, _ = _ingest_job_dir_cli_compat(
                mem_store, source, run_id="prune-mem"
            )
            if count == 0:
                raise PrunerConfigError(f"No valid trial result.json files found in {source}")
            fps = _compute_run_fingerprints_with_trajectories(
                mem_store,
                "prune-mem",
                traj_by_key=traj_map,
                constraints=constraints,
                prompt_tokens_includes_cached=False,
            )
            trials = mem_store.list_trials("prune-mem")
            fp_by_trial = {fp.trial_id: fp for fp in fps}
            grouped: dict[str, list[tuple[int, float, float, int, int, float]]] = {}
            for tr in trials:
                if tr.reward is not None:
                    rval = _validate_unit_float_cli(
                        tr.reward, field_name=f"{tr.trial_id}.reward"
                    )
                elif tr.passed is not None:
                    rval = 1.0 if tr.passed else 0.0
                else:
                    raise PrunerConfigError(
                        f"Trial {tr.trial_id!r} in {source} is missing reward and passed outcome"
                    )
                fp = fp_by_trial.get(tr.trial_id)
                hard_v = fp.hard_boundary_violations if fp is not None else 0
                crr_v = fp.crr if fp is not None else 1.0
                grouped.setdefault(tr.task_id, []).append(
                    (
                        tr.replicate_idx,
                        rval,
                        float(tr.cost_usd or 0.0),
                        int(tr.total_tokens or 0),
                        hard_v,
                        crr_v,
                    )
                )
            return {
                tid: PruneTaskObservation(
                    task_id=tid,
                    rewards=[row[1] for row in sorted(rows, key=lambda x: x[0])],
                    cost_usd=math.fsum(row[2] for row in rows),
                    total_tokens=sum(row[3] for row in rows),
                    hard_boundary_violations=sum(row[4] for row in rows),
                    crr=math.fsum(row[5] for row in rows) / float(len(rows)),
                )
                for tid, rows in sorted(grouped.items())
            }
        finally:
            mem_store.close()

    if source.is_file():
        raw = json.loads(
            source.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite_json,
        )
        if not isinstance(raw, Mapping) or not raw:
            raise PrunerConfigError(f"Prune observations JSON {source} must be a non-empty object")
        out: dict[str, PruneTaskObservation] = {}
        for tid, val in sorted(raw.items(), key=lambda kv: str(kv[0])):
            if not isinstance(tid, str) or not tid.strip():
                raise PrunerConfigError(f"Invalid task_id key {tid!r} in {source}")
            task_id = tid.strip()
            if task_id in out:
                raise PrunerConfigError(
                    f"Duplicate task_id after stripping whitespace in {source}: {task_id!r}"
                )
            if isinstance(val, Mapping):
                payload_dict = dict(val)
                if "task_id" in payload_dict:
                    raw_inner_tid = payload_dict["task_id"]
                    if not isinstance(raw_inner_tid, str) or not raw_inner_tid.strip():
                        raise PrunerConfigError(
                            f"Invalid task_id {raw_inner_tid!r} for {task_id!r} in {source}"
                        )
                    inner_tid = raw_inner_tid.strip()
                    if inner_tid != task_id:
                        raise PrunerConfigError(
                            f"Mismatched task_id {inner_tid!r} != {task_id!r} in {source}"
                        )
                    payload_dict["task_id"] = inner_tid
                else:
                    payload_dict["task_id"] = task_id
                try:
                    out[task_id] = PruneTaskObservation.model_validate(payload_dict)
                except (ValidationError, ValueError, TypeError) as exc:
                    raise PrunerConfigError(
                        f"Invalid prune observation for task {task_id!r} in {source}: {exc}"
                    ) from exc
            elif isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)):
                if not val:
                    raise PrunerConfigError(
                        f"Reward sequence for task {task_id!r} in {source} cannot be empty"
                    )
                out[task_id] = PruneTaskObservation(
                    task_id=task_id,
                    rewards=[
                        _validate_unit_float_cli(x, field_name=f"{task_id}[{i}]")
                        for i, x in enumerate(val)
                    ],
                )
            else:
                out[task_id] = PruneTaskObservation(
                    task_id=task_id,
                    rewards=[_validate_unit_float_cli(val, field_name=task_id)],
                )
        return out

    raise PrunerConfigError(f"Prune observations path does not exist: {source}")


def _load_duckdb_prune_observations(
    store: DuckDBTrajectoryStore,
    run_id: str,
    *,
    constraints: ConstraintsConfig | None = None,
) -> dict[str, PruneTaskObservation]:
    """Load prune observations from DuckDB, rejecting NULLs and enforcing constraints."""
    trials = store.list_trials(run_id)
    if not trials:
        raise PrunerConfigError(f"No trials found in DuckDB store for run_id={run_id!r}")
    for tr in trials:
        if tr.reward is None and tr.passed is None:
            raise PrunerConfigError(
                f"Trial {tr.trial_id!r} in run {run_id!r} has NULL reward and NULL passed"
            )
    if constraints is not None or not store.list_fingerprints(run_id):
        _compute_run_fingerprints_with_trajectories(
            store,
            run_id,
            traj_by_key={},
            constraints=constraints,
            prompt_tokens_includes_cached=False,
        )
    return load_prune_observations_from_job_dir(Path("."), store=store, run_id=run_id)


def _load_matched_budget_bare_rewards(path: Path) -> dict[str, list[float] | float]:
    """Load bare control-stripped matched-budget rewards from job dir or JSON."""
    if path.is_dir():
        obs = _load_prune_observations_input(path)
        return {tid: item.rewards for tid, item in obs.items()}
    if path.is_file():
        raw = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite_json,
        )
        if not isinstance(raw, Mapping) or not raw:
            raise PrunerConfigError(
                f"Matched-budget bare rewards JSON {path} must be a non-empty object"
            )
        target: Mapping[str, Any] = (
            raw["rewards"]
            if "rewards" in raw and isinstance(raw["rewards"], Mapping)
            else raw
        )
        out: dict[str, list[float] | float] = {}
        for tid, val in sorted(target.items(), key=lambda kv: str(kv[0])):
            if not isinstance(tid, str) or not tid.strip():
                raise PrunerConfigError(f"Invalid task_id key {tid!r} in {path}")
            task_id = tid.strip()
            if task_id in out:
                raise PrunerConfigError(
                    f"Duplicate task_id after stripping whitespace in {path}: {task_id!r}"
                )
            if isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)):
                if not val:
                    raise PrunerConfigError(
                        f"Reward sequence for task {task_id!r} in {path} cannot be empty"
                    )
                out[task_id] = [
                    _validate_unit_float_cli(x, field_name=f"{task_id}[{i}]")
                    for i, x in enumerate(val)
                ]
            else:
                out[task_id] = _validate_unit_float_cli(val, field_name=task_id)
        if not out:
            raise PrunerConfigError(f"Matched-budget bare rewards JSON {path} cannot be empty")
        return out
    raise PrunerConfigError(f"Matched-budget path does not exist: {path}")


def _slice_bucket_observations(
    observations: Mapping[str, PruneTaskObservation],
    allowed_ids: Sequence[str],
    *,
    bucket_name: str,
) -> dict[str, PruneTaskObservation]:
    """Extract observations belonging to ``allowed_ids`` from a unified run."""
    allowed_set = set(allowed_ids)
    sliced = {tid: obs for tid, obs in observations.items() if tid in allowed_set}
    if not sliced:
        raise PrunerConfigError(
            f"Unified job/run contains zero tasks matching SuiteLock.{bucket_name}"
        )
    return sliced


@app.command("prune")
def prune(
    control_id: Annotated[
        str,
        typer.Option("--control-id", help="ID of the compensating harness control to prune"),
    ],
    suite_lock: Annotated[
        Path,
        typer.Option("--suite-lock", help="Path to sealed 50/30/20 suite.lock.yaml"),
    ],
    lock_file: Annotated[
        Path | None,
        typer.Option("--lock-file", help="Optional harness.lock.yaml containing control contract"),
    ] = None,
    base_lock: Annotated[
        Path | None,
        typer.Option("--base-lock", help="Optional baseline harness.lock.yaml"),
    ] = None,
    cand_lock: Annotated[
        Path | None,
        typer.Option("--cand-lock", help="Optional candidate harness.lock.yaml"),
    ] = None,
    audit_ledger: Annotated[
        Path,
        typer.Option(
            "--audit-ledger",
            "--ledger",
            help="Path to hash-chained holdout_audit.jsonl",
        ),
    ] = DEFAULT_HOLDOUT_AUDIT_PATH,
    mode: Annotated[
        str,
        typer.Option("--mode", help="Non-inferiority mode: auto, mode-a, or mode-b"),
    ] = "auto",
    baseline_dir: Annotated[
        Path | None,
        typer.Option(
            "--baseline-dir",
            "--baseline",
            "-b",
            help="Unified baseline job dir or JSON (auto-sliced via suite.lock.yaml)",
        ),
    ] = None,
    candidate_dir: Annotated[
        Path | None,
        typer.Option(
            "--candidate-dir",
            "--candidate",
            "-c",
            help="Unified candidate job dir or JSON (auto-sliced via suite.lock.yaml)",
        ),
    ] = None,
    anchor_dir: Annotated[
        Path | None,
        typer.Option("--anchor-dir", "--anchor", "-a", help="Optional anchor job dir or JSON"),
    ] = None,
    dev_base: Annotated[
        Path | None,
        typer.Option("--dev-base", help="dev_search baseline job dir or JSON"),
    ] = None,
    dev_cand: Annotated[
        Path | None,
        typer.Option("--dev-cand", help="dev_search candidate job dir or JSON"),
    ] = None,
    val_base: Annotated[
        Path | None,
        typer.Option("--val-base", help="val_confirm baseline job dir or JSON"),
    ] = None,
    val_cand: Annotated[
        Path | None,
        typer.Option("--val-cand", help="val_confirm candidate job dir or JSON"),
    ] = None,
    canary_base: Annotated[
        Path | None,
        typer.Option("--canary-base", help="canary_holdout baseline job dir or JSON"),
    ] = None,
    canary_cand: Annotated[
        Path | None,
        typer.Option("--canary-cand", help="canary_holdout candidate job dir or JSON"),
    ] = None,
    bare_budget_dir: Annotated[
        Path | None,
        typer.Option(
            "--bare-budget-dir",
            "--bare-dir",
            "--matched-budget-json",
            help="Bare control-stripped matched-budget baseline (arXiv:2607.12227)",
        ),
    ] = None,
    constraints: Annotated[
        Path | None,
        typer.Option("--constraints", help="Path to constraints.yaml for Gate 3 & Gate 5"),
    ] = None,
    db_path: Annotated[
        Path,
        typer.Option("--db-path", help="DuckDB trajectory store path"),
    ] = DEFAULT_DB_PATH,
    store_dir: Annotated[
        Path | None,
        typer.Option("--store-dir", help="Directory containing keelci.duckdb"),
    ] = None,
    baseline_run_id: Annotated[
        str | None,
        typer.Option("--baseline-run-id", help="Baseline run_id in DuckDB"),
    ] = None,
    candidate_run_id: Annotated[
        str | None,
        typer.Option("--candidate-run-id", help="Candidate run_id in DuckDB"),
    ] = None,
    anchor_run_id: Annotated[
        str | None,
        typer.Option("--anchor-run-id", help="Optional anchor run_id in DuckDB"),
    ] = None,
    use_canary: Annotated[
        bool,
        typer.Option(
            "--use-canary",
            "--use-canary-holdout",
            help="Consume 1 quarterly canary_holdout audit slot",
        ),
    ] = False,
    ni_margin: Annotated[
        float | None,
        typer.Option("--ni-margin", help="Non-inferiority margin in [0, 1] probability units"),
    ] = None,
    ni_margin_pp: Annotated[
        float | None,
        typer.Option("--ni-margin-pp", help="Non-inferiority margin in percentage points"),
    ] = None,
    min_cost_save_pct: Annotated[
        float | None,
        typer.Option("--min-cost-save-pct", help="Minimum USD cost savings % (default 5.0)"),
    ] = None,
    min_token_save_pct: Annotated[
        float,
        typer.Option("--min-token-save-pct", help="Minimum token savings % (default 10.0)"),
    ] = 10.0,
    max_gap: Annotated[
        float,
        typer.Option(
            "--max-generalization-gap",
            "--max-gap",
            help="Maximum allowed |delta_dev - delta_val| before Exit 6 (default 0.05)",
        ),
    ] = 0.05,
    alpha: Annotated[
        float,
        typer.Option("--alpha", help="Significance level for NI test (default 0.05)"),
    ] = 0.05,
    num_controls: Annotated[
        int,
        typer.Option("--num-controls", help="Number of controls tested for Bonferroni M"),
    ] = 1,
    dual_anchor_mode: Annotated[
        str,
        typer.Option("--dual-anchor-mode", help="Gate 5 ONS mode: vovk-wang or bonferroni"),
    ] = "vovk-wang",
    small_n_method: Annotated[
        str,
        typer.Option(
            "--small-n-method",
            help="Mode-B small-N method: student-t, bootstrap-t, or conservative",
        ),
    ] = "student-t",
    bootstrap_reps: Annotated[
        int,
        typer.Option("--bootstrap-reps", help="Bootstrap replicates for bootstrap-t"),
    ] = 2000,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Deterministic PRNG seed"),
    ] = 42,
    candidate_sha256: Annotated[
        str | None,
        typer.Option("--candidate-sha256", help="Optional candidate sha256:<hex> digest"),
    ] = None,
    pr_card: Annotated[
        Path | None,
        typer.Option("--pr-card", help="Write GitHub PR Comment Card Markdown to path"),
    ] = None,
    html: Annotated[
        Path | None,
        typer.Option("--html", help="Write static HTML5/SVG dashboard to path"),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit deterministic PruneResult JSON"),
    ] = False,
) -> None:
    """Evaluate a compensating control pruning candidate across all 5 KeelCI gates."""
    try:
        if not control_id.strip():
            raise PrunerConfigError("--control-id must be non-empty")
        if ni_margin is not None and ni_margin_pp is not None:
            raise PrunerConfigError("Pass either --ni-margin or --ni-margin-pp, not both")
        resolved_ni_margin = (
            _validate_finite_float_cli(ni_margin_pp, field_name="ni_margin_pp") / 100.0
            if ni_margin_pp is not None
            else ni_margin
        )
        typed_dual_mode = dual_anchor_mode.strip().lower()
        if typed_dual_mode not in ("vovk-wang", "bonferroni"):
            raise PrunerConfigError(
                f"--dual-anchor-mode must be 'vovk-wang' or 'bonferroni', got {dual_anchor_mode!r}"
            )
        typed_small_n = small_n_method.strip().lower()
        if typed_small_n not in ("student-t", "bootstrap-t", "conservative"):
            raise PrunerConfigError(
                f"--small-n-method must be 'student-t', 'bootstrap-t', or 'conservative', "
                f"got {small_n_method!r}"
            )

        loaded_suite = load_suite_lock(suite_lock, verify=True)
        ledger = HoldoutAuditLedger(audit_ledger)
        constraints_cfg = load_constraints(constraints) if constraints is not None else None

        # Resolve optional HarnessControl contract from --lock-file or --base-lock
        control_arg: HarnessControl | str = control_id.strip()
        if lock_file is not None:
            h_lock = load_lock(lock_file)
            matched = [c for c in h_lock.harness.controls if c.id == control_arg]
            if not matched:
                raise PrunerConfigError(
                    f"Control {control_arg!r} not found in lockfile {lock_file}"
                )
            control_arg = matched[0]
        elif base_lock is not None:
            h_lock = load_lock(base_lock)
            matched = [c for c in h_lock.harness.controls if c.id == control_arg]
            if matched:
                control_arg = matched[0]

        resolved_cand_sha = candidate_sha256
        if resolved_cand_sha is None and cand_lock is not None:
            resolved_cand_sha = load_lock(cand_lock).lock_sha256

        # Load unified baseline / candidate / anchor observations if supplied
        base_unified: dict[str, PruneTaskObservation] | None = None
        cand_unified: dict[str, PruneTaskObservation] | None = None
        anc_unified: dict[str, PruneTaskObservation] | None = None

        if baseline_dir is not None or candidate_dir is not None:
            if baseline_dir is None or candidate_dir is None:
                raise PrunerConfigError(
                    "Provide both --baseline-dir and --candidate-dir together"
                )
            base_unified = _load_prune_observations_input(
                baseline_dir, constraints=constraints_cfg
            )
            cand_unified = _load_prune_observations_input(
                candidate_dir, constraints=constraints_cfg
            )
            if anchor_dir is not None:
                anc_unified = _load_prune_observations_input(
                    anchor_dir, constraints=constraints_cfg
                )
        elif baseline_run_id is not None or candidate_run_id is not None:
            if baseline_run_id is None or candidate_run_id is None:
                raise PrunerConfigError(
                    "Provide both --baseline-run-id and --candidate-run-id together"
                )
            resolved_db_path = _resolve_db_path(db_path, store_dir)
            if not resolved_db_path.is_file():
                raise PrunerConfigError(f"DuckDB store not found at {resolved_db_path}")
            with DuckDBTrajectoryStore(resolved_db_path) as store:
                base_unified = _load_duckdb_prune_observations(
                    store, baseline_run_id, constraints=constraints_cfg
                )
                cand_unified = _load_duckdb_prune_observations(
                    store, candidate_run_id, constraints=constraints_cfg
                )
                if anchor_run_id is not None:
                    anc_unified = _load_duckdb_prune_observations(
                        store, anchor_run_id, constraints=constraints_cfg
                    )

        # Resolve dev_search and val_confirm buckets
        if dev_base is not None or dev_cand is not None:
            if dev_base is None or dev_cand is None:
                raise PrunerConfigError("Provide both --dev-base and --dev-cand together")
            dev_b_obs = _load_prune_observations_input(dev_base, constraints=constraints_cfg)
            dev_c_obs = _load_prune_observations_input(dev_cand, constraints=constraints_cfg)
        elif base_unified is not None and cand_unified is not None:
            dev_b_obs = _slice_bucket_observations(
                base_unified, loaded_suite.dev_search, bucket_name="dev_search"
            )
            dev_c_obs = _slice_bucket_observations(
                cand_unified, loaded_suite.dev_search, bucket_name="dev_search"
            )
        else:
            raise PrunerConfigError(
                "Provide --baseline-dir/--candidate-dir, --dev-base/--dev-cand + "
                "--val-base/--val-cand, or DuckDB --baseline-run-id/--candidate-run-id"
            )

        if val_base is not None or val_cand is not None:
            if val_base is None or val_cand is None:
                raise PrunerConfigError("Provide both --val-base and --val-cand together")
            val_b_obs = _load_prune_observations_input(val_base, constraints=constraints_cfg)
            val_c_obs = _load_prune_observations_input(val_cand, constraints=constraints_cfg)
        elif base_unified is not None and cand_unified is not None:
            val_b_obs = _slice_bucket_observations(
                base_unified, loaded_suite.val_confirm, bucket_name="val_confirm"
            )
            val_c_obs = _slice_bucket_observations(
                cand_unified, loaded_suite.val_confirm, bucket_name="val_confirm"
            )
        else:
            raise PrunerConfigError(
                "Provide --val-base and --val-cand alongside --dev-base/--dev-cand"
            )

        val_anc_obs: dict[str, PruneTaskObservation] | None = None
        if anc_unified is not None:
            val_anc_obs = _slice_bucket_observations(
                anc_unified, loaded_suite.val_confirm, bucket_name="val_confirm"
            )
        elif anchor_dir is not None:
            val_anc_obs = _load_prune_observations_input(anchor_dir, constraints=constraints_cfg)

        can_b_obs: dict[str, PruneTaskObservation] | None = None
        can_c_obs: dict[str, PruneTaskObservation] | None = None
        if canary_base is not None or canary_cand is not None:
            if canary_base is None or canary_cand is None:
                raise PrunerConfigError(
                    "Provide both --canary-base and --canary-cand together"
                )
            can_b_obs = _load_prune_observations_input(canary_base, constraints=constraints_cfg)
            can_c_obs = _load_prune_observations_input(canary_cand, constraints=constraints_cfg)
        elif use_canary and base_unified is not None and cand_unified is not None:
            can_set = set(loaded_suite.canary_holdout)
            if any(tid in can_set for tid in base_unified) and any(
                tid in can_set for tid in cand_unified
            ):
                can_b_obs = _slice_bucket_observations(
                    base_unified, loaded_suite.canary_holdout, bucket_name="canary_holdout"
                )
                can_c_obs = _slice_bucket_observations(
                    cand_unified, loaded_suite.canary_holdout, bucket_name="canary_holdout"
                )

        bare_rewards = (
            _load_matched_budget_bare_rewards(bare_budget_dir)
            if bare_budget_dir is not None
            else None
        )

        prune_result = evaluate_prune_candidate(
            control=control_arg,
            mode=mode,
            suite_lock=loaded_suite,
            dev_baseline=dev_b_obs,
            dev_candidate=dev_c_obs,
            val_baseline=val_b_obs,
            val_candidate=val_c_obs,
            val_anchor=val_anc_obs,
            canary_baseline=can_b_obs,
            canary_candidate=can_c_obs,
            holdout_ledger=ledger,
            candidate_sha256=resolved_cand_sha,
            use_canary=use_canary,
            matched_budget_bare_rewards=bare_rewards,
            alpha=alpha,
            num_controls=num_controls,
            ni_margin=resolved_ni_margin,
            min_cost_save_pct=min_cost_save_pct,
            min_token_save_pct=min_token_save_pct,
            max_generalization_gap=max_gap,
            dual_anchor_mode=typed_dual_mode,  # type: ignore[arg-type]
            small_n_method=typed_small_n,  # type: ignore[arg-type]
            bootstrap_reps=bootstrap_reps,
            seed=seed,
            raise_on_overfit=False,
        )
    except typer.Exit:
        raise
    except (SuiteLockIntegrityError, HoldoutBudgetError, GeneralizationGapError) as exc:
        err_console.print(
            build_exit6_panel(exc, context="prune", prefix="Overfit/integrity error:")
        )
        raise typer.Exit(code=int(ExitCode.OVERFIT_OR_STALE)) from exc
    except (
        PreflightFloorError,
        NonInferiorityError,
        PartitionConfigError,
        PrunerConfigError,
        ATIFValidationError,
        ConstraintConfigError,
        GateConfigError,
        LockIntegrityError,
        OSError,
        ValueError,
        yaml.YAMLError,
        KeelCIError,
    ) as exc:
        err_console.print(build_exit2_panel(exc, context="prune", prefix="Prune error:"))
        raise typer.Exit(code=int(ExitCode.USAGE_CONFIG)) from exc

    prune_summary = prune_summary_from_result(prune_result, suite_lock=loaded_suite)
    exit_code = int(prune_result.recommended_exit_code)
    ons_res = prune_result.dual_anchor_result
    eval_n = len(val_b_obs)
    payload = build_gate_report_payload(
        gate_run_id=f"prune-{prune_result.control_id}",
        candidate_run_id=candidate_run_id or "candidate",
        baseline_run_id=baseline_run_id,
        anchor_run_id=anchor_run_id,
        exit_code=exit_code,
        dual_anchor_mode=ons_res.dual_anchor_mode,
        has_anchor=ons_res.has_anchor,
        threshold=ons_res.threshold,
        evaluated_tasks=eval_n,
        total_tasks=eval_n,
        cancelled_tasks=0,
        compute_savings_pct=0.0,
        stopped_early=ons_res.stopped_early,
        stop_reason=(
            "; ".join(prune_result.failure_reasons) if prune_result.failure_reasons else None
        ),
        gate_result=ons_res,
        baseline_dir=str(baseline_dir) if baseline_dir is not None else None,
        candidate_dir=str(candidate_dir) if candidate_dir is not None else None,
        anchor_dir=str(anchor_dir) if anchor_dir is not None else None,
        constraints_path=str(constraints) if constraints is not None else None,
        prune=prune_summary,
    )
    traces = [t.model_dump(mode="json") for t in ons_res.traces]
    _write_report_artifacts_or_exit(
        payload,
        pr_card=pr_card,
        sarif=None,
        harbor_metric=None,
        html=html,
        traces=traces,
        context="prune",
    )

    if as_json:
        out_obj = prune_result.model_dump(mode="json")
        out_obj.update(
            {
                "exit_code": exit_code,
                "verdict": verdict_for_exit_code(exit_code),
                "prune": prune_summary.model_dump(mode="json"),
            }
        )
        typer.echo(json.dumps(out_obj, indent=2, allow_nan=False))
    else:
        console.print(
            build_pruner_renderable(
                prune_summary,
                ascii_only=not _can_encode(console.encoding, "█░—"),
            )
        )
        if exit_code == int(ExitCode.OVERFIT_OR_STALE):
            err_console.print(
                build_exit6_panel(
                    GeneralizationGapError(
                        "; ".join(prune_result.failure_reasons)
                        or "Generalization gap exceeded threshold"
                    ),
                    context="prune",
                    prefix="Overfit/integrity error:",
                )
            )

    raise typer.Exit(code=exit_code)


if __name__ == "__main__":
    app()


