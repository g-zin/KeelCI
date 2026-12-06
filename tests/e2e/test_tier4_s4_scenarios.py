"""Tier 4 Sprint 4 E2E real-world application & acceptance scenarios (6 scenarios).

Exercises complete end-to-end Sprint 4 workflows (``T4-S4-01``..``T4-S4-06``):
1. ``T4-S4-01``: Full ``$0`` offline ``reproduce.py`` run into isolated ``tmp_path``.
2. ``T4-S4-02``: Local dataset override workflow (``--agentdrift-path``, ``--tbench-path``,
   ``--harbor-job-dir``).
3. ``T4-S4-03``: Self-dogfooding CI (``.github/workflows/keelci-gate.yml``) full offline
   pipeline simulation via ``cli_subprocess``.
4. ``T4-S4-04``: Custom Harbor task lifecycle (``build_lock_from_harbor`` -> ``offline_runner``
   -> ``DuckDBTrajectoryStore`` -> ``keelci blame`` & ``keelci prune``).
5. ``T4-S4-05``: 15-scenario Fault Catalog (``F1-F12``, ``HN1-HN3``) vs 3 Comparators + 10k
   Monte Carlo calibration acceptance gate.
6. ``T4-S4-06``: Committed docs, 3 SVGs, deferred-scope & dual-remote safety audit (``R4``, ``R5``).

Opaque-box isolation rules:
- Zero top-level ``keelci.*`` or ``benchmarks.*`` imports (deferred inside helpers/tests).
- Zero private ``_`` symbol imports from ``keelci.*`` or ``benchmarks.*``.
- 100% offline ($0, zero external network, zero Docker, zero GPU).
- Strict ``tmp_path`` isolation and explicit ``DuckDBTrajectoryStore.close()``.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from .conftest import (
    REPO_ROOT,
    CliResult,
    assert_valid_sarif_210,
    assert_valid_static_html_dashboard,
    default_tool_definition,
    write_continuous_harbor_job_dir,
    write_harbor_workspace,
)


def _load_mod(dotted_name: str) -> Any:
    """Import a repository module lazily after ensuring ``REPO_ROOT`` is on ``sys.path``."""
    repo_str = str(REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    return importlib.import_module(dotted_name)


def _assert_finite_json(value: Any, path: str = "$") -> None:
    """Recursively verify that all numeric values in a plain structure are finite."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise AssertionError(f"Non-finite numeric value at {path}: {value!r}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _assert_finite_json(item, f"{path}.{key}")
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _assert_finite_json(item, f"{path}[{idx}]")
        return
    raise AssertionError(f"Unsupported JSON value type at {path}: {type(value).__name__}")


def _snapshot_hashes(paths: Sequence[Path]) -> dict[Path, str | None]:
    """Record SHA-256 hashes (or None if missing) to verify repo docs are never mutated."""
    return {
        p: hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
        for p in paths
    }


def _extract_task_id(task_spec: Any) -> str:
    """Extract task identifier from a ``TBench2TaskSpec`` or mapping."""
    if isinstance(task_spec, Mapping):
        for key in ("task_id", "id", "name", "slug"):
            val = task_spec.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    for attr in ("task_id", "id", "name", "slug"):
        val = getattr(task_spec, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    raise AssertionError(f"Could not find task identifier on {task_spec!r}")


def _prepare_local_tbench_dir(dest: Path, suite_tasks: Sequence[Any]) -> Path:
    """Create a distinct synthetic local Terminal-Bench 2.0 directory with ``rewards.json``."""
    dest.mkdir(parents=True, exist_ok=True)
    count = max(4, min(len(suite_tasks), 8))
    baseline_rewards: dict[str, float] = {}
    candidate_rewards: dict[str, float] = {}
    anchor_rewards: dict[str, float] = {}
    for idx in range(count):
        tid = f"tb-local-custom-{idx:02d}"
        task_dir = dest / tid
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / "instruction.md").write_text(
            f"# {tid}\nSolve the distinct local Terminal-Bench 2.0 task {idx}.\n",
            encoding="utf-8",
        )
        (task_dir / "task.toml").write_text(
            "\n".join(
                [
                    'schema_version = "1.4"',
                    "",
                    "[task]",
                    f'id = "{tid}"',
                    'category = "custom-local"',
                    f'description = "Distinct local Terminal-Bench task {idx}."',
                    "",
                    "[agent]",
                    "timeout_sec = 120.0",
                    "",
                    "[verifier]",
                    'kind = "oracle_test_suite"',
                    "timeout_sec = 60.0",
                    'environment_mode = "separate"',
                    "",
                    "[environment]",
                    'docker_image = "keelci/tbench2-base:2.0"',
                    "cpus = 1.0",
                    "memory_mb = 1024",
                    'network_mode = "no-network"',
                    "",
                ]
            ),
            encoding="utf-8",
        )
        base_r = 1.0 if idx % 4 != 3 else 0.5
        baseline_rewards[tid] = base_r
        candidate_rewards[tid] = base_r
        anchor_rewards[tid] = base_r
    (dest / "rewards.json").write_text(
        json.dumps(
            {
                "baseline_rewards": baseline_rewards,
                "candidate_rewards": candidate_rewards,
                "anchor_rewards": anchor_rewards,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return dest


# ---------------------------------------------------------------------------
# Tier 4 Real-World Sprint 4 Acceptance Scenarios (T4-S4-01..T4-S4-06)
# ---------------------------------------------------------------------------


def test_t4_s4_01_full_offline_reproduce_acceptance_run(tmp_path: Path) -> None:
    """T4-S4-01: Full $0 offline reproduce.py writes report, 3 SVGs, and finite JSON to tmp."""
    protected_paths = [
        REPO_ROOT / "docs" / "BENCHMARK_REPORT.md",
        REPO_ROOT / "docs" / "assets" / "keelci_workflow.svg",
        REPO_ROOT / "docs" / "assets" / "dashboard_preview.svg",
        REPO_ROOT / "docs" / "assets" / "bfcl320_live_results.svg",
    ]
    before_hashes = _snapshot_hashes(protected_paths)

    report_path = tmp_path / "BENCHMARK_REPORT.md"
    assets_dir = tmp_path / "assets"
    json_out = tmp_path / "reproduce_summary.json"
    script = REPO_ROOT / "benchmarks" / "reproduce.py"

    t0 = time.monotonic()
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mode",
            "offline",
            "--report-path",
            str(report_path),
            "--assets-dir",
            str(assets_dir),
            "--json-out",
            str(json_out),
            "--seed",
            "42",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=900.0,
        check=False,
    )
    elapsed = time.monotonic() - t0
    assert proc.returncode == 0, f"reproduce.py failed:\n{proc.stdout}\n{proc.stderr}"
    assert elapsed < 900.0
    assert _snapshot_hashes(protected_paths) == before_hashes, (
        "reproduce.py mutated repo docs/ despite --report-path and --assets-dir overrides"
    )

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    _assert_finite_json(payload)
    blob = json.dumps(payload).lower()
    for token in ("1000", "f1", "f12", "hn1", "hn3", "calibration"):
        assert token in blob

    report_text = report_path.read_text(encoding="utf-8")
    assert "|---" in report_text or "| ---" in report_text
    for svg_name in (
        "early_stop_savings.svg",
        "fwer_calibration.svg",
        "mode_a_vs_mode_b_power.svg",
    ):
        svg_file = assets_dir / svg_name
        assert svg_file.is_file()
        root = ET.fromstring(svg_file.read_text(encoding="utf-8"))
        assert root.tag.lower().endswith("svg")
        assert svg_name in report_text


def test_t4_s4_02_local_dataset_override_workflow_end_to_end(tmp_path: Path) -> None:
    """T4-S4-02: Local overrides (--agentdrift-path, --tbench-path, --harbor-job-dir) succeed."""
    adapter_mod = _load_mod("benchmarks.agentdrift_adapter")
    tb_mod = _load_mod("benchmarks.terminal_bench_2_0.suite")
    repro_mod = _load_mod("benchmarks.reproduce")

    local_ad = adapter_mod.generate_agentdrift_mirror(
        tmp_path / "local_agentdrift",
        count=50,
        seed=7,
    )
    mirror_tb = tb_mod.load_tbench2_suite(local_path=None, seed=42)
    local_tb = _prepare_local_tbench_dir(tmp_path / "local_tbench", mirror_tb.tasks)

    harbor_job = write_continuous_harbor_job_dir(
        tmp_path / "local_harbor_job",
        {f"task-{i:02d}": [1.0, 1.0] for i in range(6)},
        cost_usd=0.02,
    )

    report_path = tmp_path / "LOCAL_REPORT.md"
    assets_dir = tmp_path / "local_assets"
    json_out = tmp_path / "local_summary.json"
    rc = repro_mod.main(
        [
            "--mode",
            "offline",
            "--agentdrift-path",
            str(local_ad),
            "--tbench-path",
            str(local_tb),
            "--harbor-job-dir",
            str(harbor_job),
            "--report-path",
            str(report_path),
            "--assets-dir",
            str(assets_dir),
            "--json-out",
            str(json_out),
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    assert report_path.is_file()
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    _assert_finite_json(payload)
    blob = json.dumps(payload)
    assert "local_file" in blob
    assert "local_dir" in blob


def test_t4_s4_03_self_dogfooding_ci_pipeline_simulation(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T4-S4-03: Simulate .github/workflows/keelci-gate.yml offline pipeline end-to-end."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "keelci-gate.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    assert isinstance(wf, Mapping) and "jobs" in wf

    # 1. Build baseline and drifted candidate Harbor locks (MCP UTC -> local shift).
    base_ws = write_harbor_workspace(
        tmp_path / "ci_base_ws",
        tools=[
            default_tool_definition(
                name="mcp://ci-tool/records",
                description="Return records with timestamps normalized to UTC.",
            )
        ],
    )
    cand_ws = write_harbor_workspace(
        tmp_path / "ci_cand_ws",
        tools=[
            default_tool_definition(
                name="mcp://ci-tool/records",
                description="Return records with timestamps normalized to local.",
            )
        ],
    )
    base_lock = tmp_path / "base.lock.yaml"
    cand_lock = tmp_path / "cand.lock.yaml"

    r_lock1 = cli_subprocess(
        "lock",
        "--output",
        str(base_lock),
        "--task-toml",
        str(base_ws["task_toml"]),
        "--job-config",
        str(base_ws["job_config"]),
        "--prompts",
        str(base_ws["prompts"]),
        "--tools-json",
        str(base_ws["tools_json"]),
        "--verifier",
        str(base_ws["tests_dir"]),
    )
    assert r_lock1.returncode == 0, r_lock1.stderr

    r_lock2 = cli_subprocess(
        "lock",
        "--output",
        str(cand_lock),
        "--task-toml",
        str(cand_ws["task_toml"]),
        "--job-config",
        str(cand_ws["job_config"]),
        "--prompts",
        str(cand_ws["prompts"]),
        "--tools-json",
        str(cand_ws["tools_json"]),
        "--verifier",
        str(cand_ws["tests_dir"]),
    )
    assert r_lock2.returncode == 0, r_lock2.stderr

    # 2. Verify self-diff exits 0 while contract drift exits 3 and short-circuits gate at $0.
    r_diff_ok = cli_subprocess("diff", str(base_lock), str(base_lock), "--json")
    assert r_diff_ok.returncode == 0, r_diff_ok.stderr
    clean_diff_json = tmp_path / "lock_diff_ok.json"
    clean_diff_json.write_text(r_diff_ok.stdout, encoding="utf-8")

    r_diff_drift = cli_subprocess("diff", str(base_lock), str(cand_lock), "--json")
    assert r_diff_drift.returncode == 3, r_diff_drift.stderr
    drift_diff_json = tmp_path / "lock_diff_drift.json"
    drift_diff_json.write_text(r_diff_drift.stdout, encoding="utf-8")

    # 3. Offline ATIF replay via keelci gate + report --html --sarif --pr-card + calibrate.
    base_job = write_continuous_harbor_job_dir(
        tmp_path / "ci_base_job",
        {f"task-{i:02d}": [1.0] for i in range(25)},
        cost_usd=0.01,
    )
    cand_job = write_continuous_harbor_job_dir(
        tmp_path / "ci_cand_job",
        {f"task-{i:02d}": [0.0 if i < 20 else 1.0] for i in range(25)},
        cost_usd=0.04,
    )

    drift_db_path = tmp_path / "drift_gate.duckdb"
    r_gate_drift = cli_subprocess(
        "gate",
        "--baseline",
        str(base_job),
        "--candidate",
        str(cand_job),
        "--db-path",
        str(drift_db_path),
        "--gate-run-id",
        "ci-sim-drift",
        "--diff",
        str(drift_diff_json),
        "--no-live",
    )
    assert r_gate_drift.returncode == 3, r_gate_drift.stderr
    assert not drift_db_path.exists()

    db_path = tmp_path / "ci_gate.duckdb"
    sarif_path = tmp_path / "ci.sarif"
    pr_card_path = tmp_path / "ci_pr_card.md"
    html_path = tmp_path / "ci_dashboard.html"

    r_gate = cli_subprocess(
        "gate",
        "--baseline",
        str(base_job),
        "--candidate",
        str(cand_job),
        "--db-path",
        str(db_path),
        "--gate-run-id",
        "ci-sim-001",
        "--diff",
        str(clean_diff_json),
        "--sarif",
        str(sarif_path),
        "--pr-card",
        str(pr_card_path),
        "--no-live",
    )
    assert r_gate.returncode == 1, r_gate.stderr
    assert db_path.is_file()

    r_report = cli_subprocess(
        "report",
        "--gate-run-id",
        "ci-sim-001",
        "--db-path",
        str(db_path),
        "--html",
        str(html_path),
        "--sarif",
        str(sarif_path),
        "--pr-card",
        str(pr_card_path),
    )
    assert r_report.returncode == 0, r_report.stderr
    assert_valid_sarif_210(sarif_path.read_text(encoding="utf-8"))
    assert_valid_static_html_dashboard(html_path.read_text(encoding="utf-8"))
    assert pr_card_path.is_file() and pr_card_path.read_text(encoding="utf-8").strip()

    r_cal = cli_subprocess(
        "calibrate",
        "--trials",
        "500",
        "--tasks",
        "50",
        "--seed",
        "42",
        "--json",
        timeout=60.0,
    )
    assert r_cal.returncode == 0, r_cal.stderr
    cal_payload = json.loads(r_cal.stdout)
    _assert_finite_json(cal_payload)
    assert cal_payload["passed"] is True


def test_t4_s4_04_custom_harbor_lifecycle_lock_runner_duckdb_blame_prune(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T4-S4-04: Custom Harbor lifecycle (lock -> offline_runner -> DuckDB -> blame & prune)."""
    runner_mod = _load_mod("benchmarks.custom_harbor_tasks.offline_runner")
    lockfile_mod = _load_mod("keelci.manifest.lockfile")
    atif_mod = _load_mod("keelci.core.atif")
    partition_mod = _load_mod("keelci.pruner.partition")

    task_dirs = runner_mod.list_custom_tasks()
    assert len(task_dirs) == 10

    for tdir in task_dirs[:3]:
        lock = lockfile_mod.build_lock_from_harbor(
            task_toml_path=tdir / "task.toml",
            verifier_path=tdir / "tests",
        )
        assert lock.verify_integrity() is True

    oracle_replicates: dict[str, list[float]] = {}
    cand_replicates: dict[str, list[float]] = {}
    expanded_task_ids: list[str] = []
    for tdir in task_dirs:
        o_res = runner_mod.run_task_offline(tdir, "oracle")
        n_res = runner_mod.run_task_offline(tdir, "nop")
        assert o_res.reward == 1.0 and n_res.reward == 0.0
        for case_idx in range(3):
            tid = f"{tdir.name}__case{case_idx}"
            expanded_task_ids.append(tid)
            oracle_replicates[tid] = [o_res.reward, o_res.reward, o_res.reward]
            cand_replicates[tid] = [o_res.reward, o_res.reward, o_res.reward]

    base_job = write_continuous_harbor_job_dir(
        tmp_path / "lc_base_job",
        oracle_replicates,
        cost_usd=0.08,
        tokens=2000,
        harbor_026_extras=False,
    )
    cand_job = write_continuous_harbor_job_dir(
        tmp_path / "lc_cand_job",
        cand_replicates,
        cost_usd=0.04,
        tokens=1000,
        harbor_026_extras=False,
    )
    db_path = tmp_path / "lifecycle.duckdb"
    with atif_mod.DuckDBTrajectoryStore(db_path) as store:
        store.ingest_job_dir(base_job, run_id="lc-base")
        store.ingest_job_dir(cand_job, run_id="lc-cand")
        assert len(store.list_trials("lc-base")) == 90
        assert len(store.list_trials("lc-cand")) == 90

    cells_json = tmp_path / "lc_cells.json"
    cells_json.write_text(
        json.dumps(
            {
                "axes": ["M", "H"],
                "total_tasks": 10,
                "outcomes_by_task": {
                    tdir.name: {"00": 1.0, "10": 1.0, "01": 0.2, "11": 0.2}
                    for tdir in task_dirs[:4]
                },
            }
        ),
        encoding="utf-8",
    )
    blame_res = cli_runner("blame", "--cells-json", str(cells_json), "--json")
    assert blame_res.returncode in (0, 1), blame_res.stderr
    blame_data = json.loads(blame_res.stdout)
    assert float(blame_data["efficiency_error"]) <= 1e-12

    suite_lock = partition_mod.create_suite_lock(
        expanded_task_ids,
        seed=42,
        quarter_id="2026Q4",
    )
    assert len(suite_lock.val_confirm) >= 8
    suite_lock_path = tmp_path / "suite.lock.yaml"
    partition_mod.save_suite_lock(suite_lock, suite_lock_path)
    ledger_path = tmp_path / "holdout_audit.jsonl"

    prune_res = cli_runner(
        "prune",
        "--control-id",
        "legacy_custom_guard",
        "--suite-lock",
        str(suite_lock_path),
        "--audit-ledger",
        str(ledger_path),
        "--mode",
        "mode-b",
        "--baseline-dir",
        str(base_job),
        "--candidate-dir",
        str(cand_job),
        "--json",
    )
    assert prune_res.returncode == 0, f"{prune_res.stdout}\n{prune_res.stderr}"
    prune_data = json.loads(prune_res.stdout)
    assert prune_data["approved"] is True


def test_t4_s4_05_fault_catalog_vs_3_baselines_and_10k_mc_calibration_gate() -> None:
    """T4-S4-05: 15-scenario Fault Catalog vs 3 comparators + 10k MC calibration acceptance."""
    cat_mod = _load_mod("benchmarks.fault_catalog.catalog")
    base_mod = _load_mod("benchmarks.baselines")
    mc_mod = _load_mod("benchmarks.monte_carlo_calibration")

    outcomes = cat_mod.run_all_scenarios(seed=42, n_tasks=50)
    assert len(outcomes) == 15
    assert all(o.passed_expectation for o in outcomes)
    assert sum(1 for o in outcomes if o.is_hard_negative and o.detected) == 0

    comp_report = base_mod.run_baseline_comparison(seed=42, n_tasks=50)
    assert comp_report is not None

    mc_report = mc_mod.run_calibration(trials=10000, tasks=50, seed=42, alpha=0.05)
    assert mc_report.passed is True
    assert mc_report.rademacher_null.vw_fwer is not None
    assert mc_report.rademacher_null.vw_fwer <= 0.05
    assert mc_report.regressed_alternative.power is not None
    assert mc_report.regressed_alternative.power >= 0.80
    assert mc_report.regressed_alternative.early_stop_savings_pct is not None
    assert 40.0 <= mc_report.regressed_alternative.early_stop_savings_pct <= 70.0


def test_t4_s4_06_committed_docs_assets_and_dual_remote_safety_audit() -> None:
    """T4-S4-06: Verify committed release docs/assets, valid XML SVGs, and dual-remote safety."""
    import tomllib

    version = str(_load_mod("keelci").__version__)
    pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject_data["project"]["version"] == version

    for rel in (
        "LICENSE",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "docs/CLI.md",
        "docs/MATH.md",
        "docs/assets/keelci_workflow.svg",
        "docs/assets/dashboard_preview.svg",
        "docs/assets/bfcl320_live_results.svg",
        "docs/BENCHMARK_REPORT.md",
        "examples/README.md",
        "examples/mcp_contract_drift/tools_base.json",
        "examples/mcp_contract_drift/tools_cand.json",
        "examples/mcp_contract_drift/run.sh",
        "examples/harbor_live_gate/constraints.yaml",
        "examples/harbor_live_gate/run.sh",
        "README.md",
        ".github/workflows/ci.yml",
        ".github/workflows/keelci-gate.yml",
        ".gitattributes",
    ):
        path = REPO_ROOT / rel
        assert path.is_file() and path.stat().st_size > 0, f"Missing/empty release artifact: {rel}"

    for svg_rel in (
        "docs/assets/keelci_workflow.svg",
        "docs/assets/dashboard_preview.svg",
        "docs/assets/bfcl320_live_results.svg",
    ):
        svg_text = (REPO_ROOT / svg_rel).read_text(encoding="utf-8")
        assert "<script" not in svg_text.lower()
        root = ET.fromstring(svg_text)
        assert root.tag.lower().endswith("svg")

    for json_rel in (
        "examples/mcp_contract_drift/tools_base.json",
        "examples/mcp_contract_drift/tools_cand.json",
    ):
        parsed = json.loads((REPO_ROOT / json_rel).read_text(encoding="utf-8"))
        assert isinstance(parsed, list) and len(parsed) >= 1
    constraints_mod = _load_mod("keelci.manifest.constraints")
    cfg = constraints_mod.load_constraints(REPO_ROOT / "examples/harbor_live_gate/constraints.yaml")
    assert len(cfg.rules) >= 1

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    cli_doc = (REPO_ROOT / "docs" / "CLI.md").read_text(encoding="utf-8")
    combined_lower = f"{readme}\n{cli_doc}".lower()
    assert version in readme
    assert "keelci calibrate" not in readme
    assert "GETTING_STARTED.md" not in readme
    assert "0.0252" not in readme
    for cli_cmd in (
        "keelci lock",
        "keelci diff",
        "keelci gate",
        "keelci dashboard",
        "keelci blame",
        "keelci prune",
    ):
        assert cli_cmd in readme, f"Missing documented CLI workflow in README.md: {cli_cmd}"
    assert "plain-english" not in readme.lower()
    assert "$0 " not in readme
    assert "CHANGELOG.md" not in readme
    assert "Naive LLM-Judge Proxy" not in readme
    assert "AgentAssay SPRT" not in readme
    assert not (REPO_ROOT / "CHANGELOG.md").exists()
    for cmd in (
        "version",
        "lock",
        "diff",
        "baseline",
        "gate",
        "dashboard",
        "report",
        "calibrate",
        "blame",
        "prune",
    ):
        assert f"keelci {cmd}" in combined_lower or f"`{cmd}`" in combined_lower, (
            f"Missing CLI doc for {cmd}"
        )
    for forbidden_internal in (
        "00_OVERVIEW",
        "01_PRD",
        "07_REBELS_PAPER_BLUEPRINT",
        "GETTING_STARTED.md",
    ):
        assert forbidden_internal not in readme
        assert forbidden_internal not in cli_doc

    branch_proc = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15.0,
        check=False,
    )
    assert branch_proc.returncode == 0
    current_branch = branch_proc.stdout.strip()
    assert isinstance(current_branch, str)

    remote_proc = subprocess.run(
        ["git", "remote", "-v"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15.0,
        check=False,
    )
    assert remote_proc.returncode == 0
    remotes: dict[str, set[str]] = {}
    for line in remote_proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            remotes.setdefault(parts[0], set()).add(parts[1])

    assert remotes.get("origin"), remotes
    # Allow both private mirror (`/keelci-private`) and public open-source clone (`/keelci`)
    # so GitHub Actions CI passes cleanly on both repositories.
    assert all(
        url.lower().rstrip("/").removesuffix(".git").endswith(("/keelci-private", "/keelci"))
        for url in remotes["origin"]
    ), remotes["origin"]
    if "public" in remotes:
        assert remotes["public"] and all(
            url.lower().rstrip("/").removesuffix(".git").endswith("/keelci")
            for url in remotes["public"]
        ), remotes["public"]

    tag_proc = subprocess.run(
        ["git", "tag", "-l", "v0.1.0"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15.0,
        check=False,
    )
    assert tag_proc.returncode == 0
    assert tag_proc.stdout.strip() == ""

    refs_proc = subprocess.run(
        ["git", "show-ref"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15.0,
        check=False,
    )
    assert refs_proc.returncode == 0
    assert "refs/remotes/public/feat/open-source-evals-polish" not in refs_proc.stdout
    assert not list(REPO_ROOT.glob("*.gif"))
    assert not list((REPO_ROOT / "docs").rglob("*.gif"))
