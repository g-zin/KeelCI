"""Regression tests asserting KeelCI branding, entrypoints, paths, and error invariants."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path

from typer.testing import CliRunner

import keelci
from keelci.cli.main import app
from keelci.cli.reporters import (
    KEELCI_INFO_URI,
    GateReportPayload,
    build_findings,
    build_harbor_metric_payload,
    build_sarif_report,
)
from keelci.cli.ui import GateConfigError
from keelci.core.atif import DEFAULT_DB_PATH, ATIFValidationError
from keelci.core.baseline_store import (
    DEFAULT_LOCAL_STORE_DIR,
    BaselineIntegrityError,
    BaselineIOError,
)
from keelci.harbor.plugin import HarborDependencyError, HarborInfraError, KeelCIPlugin
from keelci.harbor.regrade_bridge import RegradeInputError
from keelci.harbor.scheduler import SchedulerConfigError
from keelci.manifest.canonical import CanonicalizationError
from keelci.manifest.constraints import ConstraintConfigError
from keelci.manifest.lockfile import LockIntegrityError
from keelci.manifest.probe_runner import (
    ProbeConfigError,
    ProbeExecutionError,
    ProbeInvariantError,
)
from keelci.manifest.tool_contract import UnsafeProbeError
from keelci.protocols import ExitCode, KeelCIError
from keelci.pruner import (
    DEFAULT_HOLDOUT_AUDIT_PATH as PRUNER_DEFAULT_HOLDOUT_AUDIT_PATH,
)
from keelci.pruner import (
    GeneralizationGapError,
    HoldoutBudgetError,
    PartitionConfigError,
    PrunerConfigError,
    SuiteLockIntegrityError,
)
from keelci.pruner.partition import DEFAULT_HOLDOUT_AUDIT_PATH
from keelci.stats.attribution import AttributionError
from keelci.stats.changepoint import ChangepointError
from keelci.stats.noninferiority import NonInferiorityError, PreflightFloorError


def test_keelci_cli_version_branding() -> None:
    """``keelci version`` reports ``keelci <version>`` and CLI app name is ``keelci``."""
    assert app.info.name == "keelci"
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["version"],
        env={"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "160", "PYTHONUTF8": "1"},
    )
    assert result.exit_code == 0
    stdout = result.stdout.strip()
    assert stdout.startswith("keelci ")
    assert keelci.__version__ in stdout


def test_sarif_driver_metadata_and_rule_ids() -> None:
    """SARIF driver uses KeelCI branding, canonical info URI, and ``KEELCI-*`` rule IDs."""
    findings = build_findings(
        exit_code=int(ExitCode.DRIFT_DETECTED),
        threshold=20.0,
        final_e_dual=25.0,
        max_e_dual=25.0,
        p_value_bound=0.04,
        compute_savings_pct=50.0,
        stop_task_id="task-01",
        stop_reason="HARD_BOUNDARY rule violated",
        hard_boundary_triggered=True,
        violated_rule_ids=["HB-001"],
        infra_error=False,
        candidate_fps=[],
        lock_diff={"scorer_drift_detected": True},
        constraints_path="constraints.yaml",
    )
    payload = GateReportPayload(
        gate_run_id="gate-branding-001",
        candidate_run_id="cand-001",
        baseline_run_id="base-001",
        exit_code=int(ExitCode.DRIFT_DETECTED),
        verdict="DRIFT_DETECTED",
        findings=findings,
    )
    sarif = build_sarif_report(payload)
    driver = sarif["runs"][0]["tool"]["driver"]

    assert driver["name"] == "KeelCI"
    assert KEELCI_INFO_URI == "https://github.com/g-zin/KeelCI"
    assert driver["informationUri"] == "https://github.com/g-zin/KeelCI"
    assert len(driver["rules"]) >= 1
    assert all(str(rule["id"]).startswith("KEELCI-") for rule in driver["rules"])

    results = sarif["runs"][0]["results"]
    assert len(results) >= 1
    assert all(str(res["ruleId"]).startswith("KEELCI-") for res in results)

    metric_payload = build_harbor_metric_payload(payload)
    assert metric_payload["tool"] == "keelci"


def test_harbor_plugin_entrypoint_registered() -> None:
    """``harbor.plugins`` entrypoint exposes ``keelci -> keelci.harbor.plugin:KeelCIPlugin``."""
    eps = importlib.metadata.entry_points(group="harbor.plugins")
    keelci_eps = [ep for ep in eps if ep.name == "keelci"]
    assert len(keelci_eps) == 1
    assert keelci_eps[0].value == "keelci.harbor.plugin:KeelCIPlugin"
    assert keelci_eps[0].load() is KeelCIPlugin

    script_eps = importlib.metadata.entry_points(group="console_scripts")
    assert any(ep.name == "keelci" and ep.value == "keelci.cli.main:app" for ep in script_eps)


def test_keelci_error_is_base_exception_across_packages() -> None:
    """``keelci.protocols.KeelCIError`` is importable and roots all domain error types."""
    assert issubclass(KeelCIError, Exception)
    domain_errors: tuple[type[Exception], ...] = (
        GateConfigError,
        ATIFValidationError,
        BaselineIntegrityError,
        BaselineIOError,
        HarborDependencyError,
        HarborInfraError,
        RegradeInputError,
        SchedulerConfigError,
        CanonicalizationError,
        ConstraintConfigError,
        LockIntegrityError,
        ProbeConfigError,
        ProbeExecutionError,
        ProbeInvariantError,
        UnsafeProbeError,
        PrunerConfigError,
        GeneralizationGapError,
        PartitionConfigError,
        SuiteLockIntegrityError,
        HoldoutBudgetError,
        AttributionError,
        ChangepointError,
        NonInferiorityError,
        PreflightFloorError,
    )
    for err_cls in domain_errors:
        assert issubclass(err_cls, KeelCIError)


def test_default_state_paths_use_dot_keelci() -> None:
    """All default local state paths live under ``.keelci/``."""
    assert Path(".keelci") / "keelci.duckdb" == DEFAULT_DB_PATH
    assert Path(".keelci") / "baselines" == DEFAULT_LOCAL_STORE_DIR
    assert Path(".keelci") / "holdout_audit.jsonl" == DEFAULT_HOLDOUT_AUDIT_PATH
    assert PRUNER_DEFAULT_HOLDOUT_AUDIT_PATH == DEFAULT_HOLDOUT_AUDIT_PATH


def test_no_stray_driftlock_branding_in_source() -> None:
    """Source tree under ``src/keelci`` contains zero ``driftlock`` branding remnants."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "keelci"
    py_files = sorted(src_root.rglob("*.py"))
    assert py_files
    offenders: list[str] = []
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        if "driftlock" in text.lower():
            offenders.append(str(path.relative_to(src_root)))
    assert offenders == []
