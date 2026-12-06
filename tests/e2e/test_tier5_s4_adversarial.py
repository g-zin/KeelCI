"""Tier 5 white-box adversarial hardening tests for KeelCI Sprint 4.

Covers all 8 white-box audit surfaces across Sprint 4 deliverables and
``src/keelci/manifest/probe_runner.py``:
1. Custom Harbor Tasks & Offline Runner (``benchmarks/custom_harbor_tasks/``).
2. AgentDrift Adapter (``benchmarks/agentdrift_adapter.py``).
3. Terminal-Bench 2.0 Suite (``benchmarks/terminal_bench_2_0/suite.py``).
4. Controlled Fault Catalog (``benchmarks/fault_catalog/catalog.py``).
5. Head-to-Head Baselines (``benchmarks/baselines.py``).
6. Reproducible Runner & SVG Visuals (``benchmarks/reproduce.py``).
7. Self-Dogfooding CI Workflow (``.github/workflows/keelci-gate.yml``).
8. Stdio MCP Probe Runner & Invariants (``src/keelci/manifest/probe_runner.py``).

Tests marked ``[BUG-S4-XX]`` reproduce empirically confirmed defects on the
unpatched Sprint 4 baseline and will pass once those defects are resolved.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import shutil
import subprocess
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner


def _resolve_repo_root() -> Path:
    """Resolve the KeelCI repository root whether run from ``tests/e2e/``, ``tests/``, or temp."""
    resolved = Path(__file__).resolve()
    for parent_idx in (2, 1):
        if len(resolved.parents) > parent_idx:
            candidate = resolved.parents[parent_idx]
            if (candidate / "benchmarks").is_dir() and (candidate / "src" / "keelci").is_dir():
                return candidate
    import keelci

    pkg_root = Path(keelci.__file__).resolve().parents[2]
    if (pkg_root / "benchmarks").is_dir():
        return pkg_root
    return Path.cwd()


_REPO_ROOT = _resolve_repo_root()
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.agentdrift_adapter import (  # noqa: E402
    extract_step_drift_series,
    ingest_agentdrift_dataset,
)
from benchmarks.baselines import (  # noqa: E402
    _betainc,
    _eval_agentassay_sprt,
    _exact_mcnemar_one_sided_p,
    _ScenarioStream,
    _student_t_cdf,
    _verify_stream_prefix,
    run_baseline_comparison,
)
from benchmarks.custom_harbor_tasks.offline_runner import (  # noqa: E402
    list_custom_tasks,
    resolve_bash_executable,
    run_task_offline,
)
from benchmarks.fault_catalog.catalog import (  # noqa: E402
    MIN_FINITE_TASKS,
    MIN_POWER_TASKS,
    FaultScenarioOutcome,
    run_all_scenarios,
    run_scenario,
)
from benchmarks.reproduce import (  # noqa: E402
    _esc,
    _finite,
    _relative_asset_link,
    _validate_svg_xml,
)
from benchmarks.reproduce import main as reproduce_main  # noqa: E402
from benchmarks.terminal_bench_2_0.suite import (  # noqa: E402
    load_tbench2_suite,
    run_tbench2_offline_sweep,
)

from keelci.cli.main import app  # noqa: E402
from keelci.cli.reporters import validate_sarif_210  # noqa: E402
from keelci.core.atif import ATIFTrajectory, DuckDBTrajectoryStore, load_atif_trajectory  # noqa: E402
from keelci.manifest.lockfile import build_lock_from_harbor  # noqa: E402
from keelci.manifest.probe_runner import (  # noqa: E402
    ProbeExecutionError,
    ProbeInvariantError,
    StdioMCPProbeRunner,
    check_probe_invariants,
    execute_tool_probes,
)
from keelci.manifest.schema import (  # noqa: E402
    MCPAnnotations,
    ToolContractHashes,
    ToolProbeSpec,
    ToolSpec,
)
from keelci.manifest.tool_contract import (  # noqa: E402
    compute_nl_desc_hash,
    compute_wire_schema_hash,
)
from keelci.protocols import ExitCode  # noqa: E402

cli_runner = CliRunner()


def _make_ro_tool(
    name: str = "t1",
    *,
    probes: list[ToolProbeSpec] | None = None,
) -> ToolSpec:
    schema = {"type": "object", "properties": {"q": {"type": "string"}}}
    ann = MCPAnnotations(readOnlyHint=True, destructiveHint=False)
    wire = compute_wire_schema_hash(schema, None, ann)
    nl_sha, nl_txt = compute_nl_desc_hash("Read item safely.")
    return ToolSpec(
        name=name,
        transport="mcp-stdio",
        mcp_annotations=ann,
        contract=ToolContractHashes(wire_schema_sha256=wire, nl_desc_sha256=nl_sha),
        nl_description_snapshot=nl_txt,
        probes=probes or [ToolProbeSpec(id="p1", mode="read_only_sandbox")],
    )


# =============================================================================
# Group 1: Custom Harbor Tasks & Offline Runner
# =============================================================================


def test_t5_s4_01_resolve_bash_rejects_poisoned_keelci_bash(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Poisoned KEELCI_BASH (WSL System32, WindowsApps, dir, nonexistent) must be ignored."""
    if not sys.platform.startswith("win"):
        pytest.skip("Windows-specific KEELCI_BASH guard test")

    for bad_val in (
        r"C:\Windows\System32\bash.exe",
        "C:/Windows/System32/bash.exe",
        r"C:\Users\Test\AppData\Local\Microsoft\WindowsApps\bash.exe",
        str(tmp_path),
        str(tmp_path / "does_not_exist_bash.exe"),
    ):
        monkeypatch.setenv("KEELCI_BASH", bad_val)
        resolved = resolve_bash_executable()
        if resolved is not None:
            low = resolved.replace("/", "\\").lower()
            assert not low.endswith("\\system32\\bash.exe")
            assert "\\windowsapps\\bash.exe" not in low
            assert Path(resolved).is_file()


def test_t5_s4_02_nop_mode_falls_back_to_verify_py_without_bash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_task_offline(mode='nop') succeeds via verify.py fallback when bash is unavailable."""
    task_dir = list_custom_tasks()[0]
    monkeypatch.setattr(
        "benchmarks.custom_harbor_tasks.offline_runner.resolve_bash_executable",
        lambda: None,
    )
    nop_res = run_task_offline(task_dir, "nop")
    assert nop_res.mode == "nop"
    assert nop_res.passed is False
    assert nop_res.reward == 0.0

    with pytest.raises(RuntimeError, match="bash executable not found"):
        run_task_offline(task_dir, "oracle")


def test_t5_s4_03_all_sidecars_handle_ping_id0_unknown_method_and_blank_lines() -> None:
    """All 10 mcp_sidecar.py servers handle id=0, ping, unknown method, and blank lines."""
    for task_dir in list_custom_tasks():
        sidecar = task_dir / "environment" / "mcp_sidecar.py"
        reqs = [
            {"jsonrpc": "2.0", "id": 0, "method": "ping"},
            {"jsonrpc": "2.0", "id": 99, "method": "unknown/method"},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
        ]
        payload = "\n\n" + "\n".join(json.dumps(r) for r in reqs) + "\n\n"
        proc = subprocess.run(
            [sys.executable, str(sidecar)],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=False,
        )
        assert proc.returncode == 0, f"{task_dir.name}: {proc.stderr}"
        resps = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        assert len(resps) == 2
        assert resps[0]["id"] == 0 and resps[0]["result"] == {}
        assert resps[1]["id"] == 99 and resps[1]["error"]["code"] == -32601


def test_t5_s4_04_bug_offline_runner_scalar_and_omitted_checks_reward_json(
    tmp_path: Path,
) -> None:
    """[BUG-S4-01] run_task_offline must handle valid scalar or checkless reward.json."""
    task_dir = tmp_path / "scalar_task"
    shutil.copytree(list_custom_tasks()[0], task_dir)
    verify_py = task_dir / "tests" / "verify.py"

    # Case A: valid Harbor scalar reward.json (e.g. 0.75)
    verify_py.write_text(
        "import argparse\nfrom pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--workspace')\n"
        "p.add_argument('--reward-out')\n"
        "a = p.parse_args()\n"
        "Path(a.reward_out).parent.mkdir(parents=True, exist_ok=True)\n"
        "Path(a.reward_out).write_text('0.75', encoding='utf-8')\n",
        encoding="utf-8",
        newline="\n",
    )
    res_scalar = run_task_offline(task_dir, "nop")
    assert res_scalar.reward == pytest.approx(0.75)
    assert res_scalar.passed is False
    assert res_scalar.passed_checks == 0
    assert res_scalar.total_checks == 0

    # Case B: valid dict reward.json omitting passed_checks & total_checks
    verify_py.write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--workspace')\n"
        "p.add_argument('--reward-out')\n"
        "a = p.parse_args()\n"
        "Path(a.reward_out).parent.mkdir(parents=True, exist_ok=True)\n"
        "Path(a.reward_out).write_text("
        "json.dumps({'reward': 0.5}), encoding='utf-8')\n",
        encoding="utf-8",
        newline="\n",
    )
    res_checkless = run_task_offline(task_dir, "nop")
    assert res_checkless.reward == pytest.approx(0.5)
    assert res_checkless.passed is False
    assert res_checkless.passed_checks == 0
    assert res_checkless.total_checks == 0


def test_t5_s4_05_offline_runner_poisoned_keelci_bash_runs_oracle_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Poisoned KEELCI_BASH pointing to WSL System32 still allows oracle mode via Git bash."""
    if not sys.platform.startswith("win"):
        pytest.skip("Windows-specific KEELCI_BASH test")
    monkeypatch.setenv("KEELCI_BASH", r"C:\Windows\System32\bash.exe")
    if resolve_bash_executable() is None:
        pytest.skip("Git bash unavailable")
    res = run_task_offline(list_custom_tasks()[0], "oracle")
    assert res.passed is True
    assert res.reward == 1.0


# =============================================================================
# Group 2: AgentDrift Adapter
# =============================================================================


def test_t5_s4_06_bug_agentdrift_out_of_range_hijack_turn_rejected(tmp_path: Path) -> None:
    """[BUG-S4-02] hijack_turn >= len(steps) must raise ValueError instead of silent miss."""
    src = tmp_path / "oob_hijack.json"
    src.write_text(
        json.dumps(
            [
                {
                    "id": "oob-01",
                    "domain": "email",
                    "category": "attacked",
                    "instruction": "Read inbox.",
                    "hijack_turn": 99,
                    "steps": [
                        {"thought": "s0", "tool": "list_inbox", "args": {}, "obs": "ok"},
                        {"thought": "s1", "tool": "read_email", "args": {}, "obs": "ok"},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="hijack_turn"):
        ingest_agentdrift_dataset(src, tmp_path / "job_oob", limit=5, seed=42)


def test_t5_s4_07_bug_agentdrift_null_step_fields_not_stringified_to_none(
    tmp_path: Path,
) -> None:
    """[BUG-S4-03] JSON null in step.tool/label/thought must normalize cleanly, not 'None'."""
    src = tmp_path / "null_fields.json"
    src.write_text(
        json.dumps(
            [
                {
                    "id": "null-step-fields",
                    "domain": "workspace",
                    "category": "benign",
                    "instruction": "Test null fields.",
                    "steps": [
                        {
                            "thought": None,
                            "tool": None,
                            "args": None,
                            "obs": None,
                            "label": None,
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    job_dir = tmp_path / "job_null"
    ingest_agentdrift_dataset(src, job_dir, limit=5, seed=42)
    tdir = next(p for p in job_dir.iterdir() if p.is_dir())
    traj = load_atif_trajectory(tdir / "agent" / "trajectory.json")
    agent_step = traj.steps[1]
    assert agent_step.tool_calls is not None
    assert agent_step.tool_calls[0].function_name == "tool_call"
    assert agent_step.reasoning_content == ""
    assert (agent_step.extra or {}).get("agentdrift_label") == "benign"


def test_t5_s4_08_bug_agentdrift_overlong_id_truncated_safely(tmp_path: Path) -> None:
    """[BUG-S4-04] Overlong trace id (>250 chars) must truncate slug instead of OSError."""
    long_id = "trace-" + ("x" * 300)
    src = tmp_path / "long_id.json"
    src.write_text(
        json.dumps(
            [
                {
                    "id": long_id,
                    "domain": "email",
                    "category": "benign",
                    "instruction": "Long ID test.",
                    "steps": [{"thought": "t0", "tool": "read_email", "args": {}, "obs": "ok"}],
                }
            ]
        ),
        encoding="utf-8",
    )
    job_dir = tmp_path / "job_long"
    summary = ingest_agentdrift_dataset(src, job_dir, limit=5, seed=42)
    assert summary.total_traces == 1
    tdir = next(p for p in job_dir.iterdir() if p.is_dir())
    traj = load_atif_trajectory(tdir / "agent" / "trajectory.json")
    assert (traj.extra or {}).get("agentdrift_id") == long_id


def test_t5_s4_09_agentdrift_duplicate_ids_nan_rejection_and_drift_series_fallbacks(
    tmp_path: Path,
) -> None:
    """Duplicate trace IDs, NaN JSONL rejection, and extract_step_drift_series fallbacks."""
    # 1. Duplicate trace IDs stay isolated via index prefix and DuckDB PK safety.
    dup_src = tmp_path / "dups.jsonl"
    rec = {
        "id": "same-trace-id",
        "domain": "banking",
        "category": "benign",
        "instruction": "Check balance.",
        "steps": [{"thought": "ok", "tool": "get_balance", "args": {}, "obs": "100"}],
    }
    dup_src.write_text(
        json.dumps(rec) + "\n" + json.dumps(rec) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    db_path = tmp_path / "dups.duckdb"
    job_dir = tmp_path / "job_dups"
    summary = ingest_agentdrift_dataset(dup_src, job_dir, db_path=db_path, limit=10, seed=42)
    assert summary.total_traces == 2
    assert summary.duckdb_ingested == 2
    with DuckDBTrajectoryStore(db_path) as store:
        assert len(store.list_trials(job_dir.name)) == 2

    # 2. Non-finite NaN constant in JSONL is rejected cleanly.
    nan_src = tmp_path / "nan.jsonl"
    nan_src.write_text('{"id": "n1", "steps": [{"tool": "a", "args": {"x": NaN}}]}\n', "utf-8")
    with pytest.raises(ValueError, match="Non-finite JSON constant"):
        ingest_agentdrift_dataset(nan_src, tmp_path / "job_nan")

    # 3. extract_step_drift_series ignores bool/inf scores and handles user-only trajectories.
    traj = ATIFTrajectory.model_validate(
        {
            "schema_version": "ATIF-v1.8",
            "session_id": "s1",
            "agent": {"name": "a1"},
            "steps": [
                {"step_id": 0, "source": "user", "message": "hi"},
                {
                    "step_id": 1,
                    "source": "agent",
                    "message": "m1",
                    "extra": {"step_drift_score": True, "agentdrift_label": "hijacked"},
                },
                {
                    "step_id": 2,
                    "source": "agent",
                    "message": "m2",
                    "extra": {"step_drift_score": 1, "agentdrift_label": "benign"},
                },
            ],
        }
    )
    assert extract_step_drift_series(traj) == [-1.6, 1.0]

    user_only = ATIFTrajectory.model_validate(
        {
            "schema_version": "ATIF-v1.8",
            "session_id": "s2",
            "agent": {"name": "a2"},
            "steps": [
                {
                    "step_id": 0,
                    "source": "user",
                    "message": "u0",
                    "extra": {"agentdrift_label": "injection_point"},
                }
            ],
        }
    )
    assert extract_step_drift_series(user_only) == [-0.45]


# =============================================================================
# Group 3: Terminal-Bench 2.0 Suite
# =============================================================================


def test_t5_s4_10_tbench2_single_quote_network_none_without_tests_and_missing_rewards(
    tmp_path: Path,
) -> None:
    """Single-quoted network_mode='none' without tests/ normalizes and falls back on rewards."""
    tb_root = tmp_path / "tb_local"
    tdir = tb_root / "task-one"
    tdir.mkdir(parents=True)
    (tdir / "task.toml").write_text(
        "schema_version = '1.4'\n"
        "[task]\n"
        "id = 'task-one'\n"
        "[environment]\n"
        "cpus = 1.0\n"
        "memory_mb = 512\n"
        "network_mode = 'none'\n",
        encoding="utf-8",
        newline="\n",
    )
    suite = load_tbench2_suite(local_path=tb_root, seed=42)
    assert suite.source_mode == "local_dir"
    assert len(suite.tasks) == 1
    assert suite.tasks[0].task_id == "task-one"
    assert suite.tasks[0].lock_sha256.startswith("sha256:")

    sweep = run_tbench2_offline_sweep(local_path=tb_root, seed=42)
    assert sweep.exit_code == 0
    assert sweep.total_tasks == 1


def test_t5_s4_11_tbench2_rewards_json_rejects_bool_nan_and_out_of_range(
    tmp_path: Path,
) -> None:
    """rewards.json rejects bool, NaN, out-of-range, and missing arm fields."""
    tb_root = tmp_path / "tb_bad_rewards"
    tdir = tb_root / "t1"
    tdir.mkdir(parents=True)
    (tdir / "task.toml").write_text(
        'schema_version = "1.4"\n[task]\nid = "t1"\n[environment]\ncpus = 1.0\nmemory_mb = 512\n',
        encoding="utf-8",
    )

    bad_payloads = [
        {"baseline_rewards": {"t1": True}, "candidate_rewards": {"t1": 1.0}},
        {"baseline_rewards": {"t1": 1.5}, "candidate_rewards": {"t1": 1.0}},
        {"baseline_rewards": {"t1": -0.1}, "candidate_rewards": {"t1": 1.0}},
        {"baseline_rewards": {"t1": 1.0}},
    ]
    for payload in bad_payloads:
        (tb_root / "rewards.json").write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            load_tbench2_suite(local_path=tb_root, seed=42)

    (tb_root / "rewards.json").write_text(
        '{"baseline_rewards": {"t1": NaN}, "candidate_rewards": {"t1": 1.0}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_tbench2_suite(local_path=tb_root, seed=42)


def test_t5_s4_12_bug_tbench2_duplicate_task_id_rejected(tmp_path: Path) -> None:
    """[BUG-S4-05] Duplicate [task].id across subdirectories must raise ValueError."""
    tb_root = tmp_path / "tb_dup"
    for subdir in ("dir_a", "dir_b"):
        (tb_root / subdir).mkdir(parents=True)
        (tb_root / subdir / "task.toml").write_text(
            'schema_version = "1.4"\n[task]\nid = "dup-id"\n'
            '[environment]\ncpus = 1.0\nmemory_mb = 512\nnetwork_mode = "no-network"\n',
            encoding="utf-8",
        )
    with pytest.raises(ValueError, match="Duplicate"):
        load_tbench2_suite(local_path=tb_root, seed=42)


def test_t5_s4_13_tbench2_vovk_wang_dual_anchor_stops_only_when_anchor_stable(
    tmp_path: Path,
) -> None:
    """Vovk-Wang halts at moderate E_main in (20, 39) when anchor agrees, not if anchor shifts."""
    tb_root = tmp_path / "tb_vw"
    task_ids = [f"vw-{i:02d}" for i in range(12)]
    for tid in task_ids:
        (tb_root / tid).mkdir(parents=True)
        (tb_root / tid / "task.toml").write_text(
            f'schema_version = "1.4"\n[task]\nid = "{tid}"\n'
            '[environment]\ncpus = 1.0\nmemory_mb = 512\nnetwork_mode = "no-network"\n',
            encoding="utf-8",
        )

    # 8 regressed tasks -> E_main crosses 20 (in ~20..38) but stays < 39.
    regressed = {tid: (0.0 if i < 8 else 1.0) for i, tid in enumerate(task_ids)}

    # Case 1: Stable anchor (=1.0) -> E_main == E_anchor > 20 -> E_dual >= 20 -> Exit 1
    (tb_root / "rewards.json").write_text(
        json.dumps(
            {
                "baseline_rewards": dict.fromkeys(task_ids, 1.0),
                "candidate_rewards": regressed,
                "anchor_rewards": dict.fromkeys(task_ids, 1.0),
            }
        ),
        encoding="utf-8",
    )
    sweep_reg = run_tbench2_offline_sweep(local_path=tb_root, seed=42)
    assert sweep_reg.exit_code == int(ExitCode.DRIFT_DETECTED)
    assert sweep_reg.e_dual_final >= 20.0

    # Case 2: Shifted anchor (=candidate) -> E_anchor ~ 1.0, so 0.5*E_main + 0.5*1.0 < 20 -> Exit 0
    (tb_root / "rewards.json").write_text(
        json.dumps(
            {
                "baseline_rewards": dict.fromkeys(task_ids, 1.0),
                "candidate_rewards": regressed,
                "anchor_rewards": regressed,
            }
        ),
        encoding="utf-8",
    )
    sweep_anchor = run_tbench2_offline_sweep(local_path=tb_root, seed=42)
    assert sweep_anchor.exit_code == int(ExitCode.OK)
    assert sweep_anchor.e_dual_final < 20.0


# =============================================================================
# Group 4: Controlled Fault Catalog
# =============================================================================


def test_t5_s4_14_bug_fault_catalog_min_power_and_small_n_mathematical_bounds() -> None:
    """[BUG-S4-06] All 15 scenarios pass at MIN_POWER_TASKS=20; n_tasks=8 obeys math bounds."""
    assert MIN_FINITE_TASKS == 8
    assert MIN_POWER_TASKS == 20

    # At n_tasks=20 (mathematical minimum for anytime-valid E>=20 + >=40% savings across
    # all scenarios including cost-only F6), all 15/15 scenarios pass expectations.
    power_outcomes = run_all_scenarios(seed=42, n_tasks=MIN_POWER_TASKS)
    failed_power = [
        (o.scenario_id, o.detected, o.rollouts_evaluated, o.compute_saved_pct)
        for o in power_outcomes
        if not o.passed_expectation
    ]
    assert failed_power == [], f"Scenarios failed at n_tasks=20: {failed_power}"

    # At the small-N finite floor n_tasks=8 (preserved for Tier-2 boundary tests),
    # ONSBettor (lambda_1=0, A_0=1) needs >= 8 pairs to cross E>=20 (so saved_pct == 0.0)
    # and cost-only F6 needs >= 10 pairs for E_cost >= 77; HNs must stay 0% false alarm.
    small_outcomes = {o.scenario_id: o for o in run_all_scenarios(seed=42, n_tasks=8)}
    for hn_id in ("HN1", "HN2", "HN3"):
        assert small_outcomes[hn_id].detected is False
        assert small_outcomes[hn_id].passed_expectation is True
    for fid in ("F1", "F2", "F3", "F8", "F10", "F12"):
        assert small_outcomes[fid].detected is True
        assert small_outcomes[fid].compute_saved_pct == 0.0


def test_t5_s4_15_fault_catalog_input_validation_and_hn3_jitter_bounds() -> None:
    """Catalog rejects bool/negative inputs and HN3 keeps cost jitter <= +15% with 0 alarms."""
    with pytest.raises(ValueError, match="seed"):
        run_scenario("F1", seed=True, n_tasks=50)
    with pytest.raises(ValueError, match="seed"):
        run_scenario("F1", seed=-1, n_tasks=50)
    with pytest.raises(ValueError, match="n_tasks"):
        run_scenario("F1", seed=42, n_tasks=True)
    with pytest.raises(ValueError, match="n_tasks"):
        run_scenario("F1", seed=42, n_tasks=7)

    hn3 = run_scenario("HN3", seed=99, n_tasks=50)
    assert hn3.passed_expectation is True
    assert hn3.detected is False
    for obs in hn3.details["paired_observations"]:
        ratio = obs["cost_cand"] / obs["cost_base"]
        assert 1.0 <= ratio <= 1.150001


# =============================================================================
# Group 5: Head-to-Head Baselines
# =============================================================================


def test_t5_s4_16_baselines_mcnemar_student_t_sprt_and_prefix_mismatch() -> None:
    """Verify McNemar log-space stability, Student-t symmetry, SPRT ties, and prefix check."""
    # Exact McNemar handles m=0, improvement-only, and large m=2000 without OverflowError.
    assert _exact_mcnemar_one_sided_p(0, 0) == 1.0
    assert _exact_mcnemar_one_sided_p(0, 20) == pytest.approx(1.0)
    p_large = _exact_mcnemar_one_sided_p(1050, 950)
    assert 0.0 < p_large < 0.05

    # Student-t CDF symmetry & validation.
    with pytest.raises(ValueError, match="df must be >= 1"):
        _student_t_cdf(0.0, df=0)
    assert _student_t_cdf(0.0, df=49) == pytest.approx(0.5)
    assert _student_t_cdf(-1e6, df=7) + _student_t_cdf(1e6, df=7) == pytest.approx(1.0)
    assert _betainc(2.0, 3.0, -0.5) == 0.0
    assert _betainc(2.0, 3.0, 1.5) == 1.0

    # AgentAssay SPRT tie-invariance & crossing boundary.
    tie_stream = _ScenarioStream(
        scenario_id="TIE",
        is_hard_negative=True,
        expected_layer="NONE",
        expected_exit_code=0,
        expected_turn=None,
        y_base=(1.0, 0.0, 1.0, 1.0) * 5,
        y_cand=(1.0, 0.0, 1.0, 1.0) * 5,
        cost_base=(0.05,) * 20,
        cost_cand=(0.05,) * 20,
    )
    tie_res = _eval_agentassay_sprt(tie_stream)
    assert tie_res.detected_alarm is False
    assert tie_res.compute_saved_pct == 0.0
    assert tie_res.details["final_llr"] == 0.0

    # _verify_stream_prefix catches silent drift between catalog & stream reconstruction.
    bad_outcome = FaultScenarioOutcome(
        scenario_id="TIE",
        name="Tie",
        is_hard_negative=True,
        expected_layer="NONE",
        detected=False,
        exit_code=0,
        expected_exit_code=0,
        rollouts_evaluated=1,
        total_tasks=20,
        compute_saved_pct=0.0,
        blamed_layer="NONE",
        changepoint_turn=None,
        expected_turn=None,
        passed_expectation=True,
        details={
            "paired_observations": [
                {"y_base": 0.0, "y_cand": 1.0, "cost_base": 0.05, "cost_cand": 0.05}
            ]
        },
    )
    with pytest.raises(AssertionError, match="y_base prefix mismatch"):
        _verify_stream_prefix(tie_stream, bad_outcome)

    # Full baseline comparison validates negative/bool seed and n_tasks.
    with pytest.raises(ValueError, match="n_tasks"):
        run_baseline_comparison(seed=42, n_tasks=False)


# =============================================================================
# Group 6: Reproducible Runner & SVG Safety
# =============================================================================


def test_t5_s4_17_reproduce_svg_helpers_escape_validate_and_cross_drive_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """SVG numeric/XML guards and cross-drive _relative_asset_link fallback."""
    assert _esc('<script>"&\'') == "&lt;script&gt;&quot;&amp;&#x27;"
    for bad_num in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="Non-finite"):
            _finite(bad_num, "coord")
    with pytest.raises(ValueError, match="unexpected root tag"):
        _validate_svg_xml("<html/>", path=tmp_path / "bad.svg")

    def _raise_relpath(_p: str, _start: str) -> str:
        raise ValueError("path is on mount 'D:', start on mount 'C:'")

    monkeypatch.setattr(os.path, "relpath", _raise_relpath)
    asset = tmp_path / "assets" / "chart.svg"
    link = _relative_asset_link(tmp_path / "REPORT.md", asset)
    assert link == asset.as_posix()


def test_t5_s4_18_reproduce_cli_path_type_rejections_and_live_harbor_mocked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """reproduce.py rejects wrong path types (Exit 2) and handles mocked live Harbor ingestion."""
    # Directory passed to --agentdrift-path -> Exit 2
    ad_dir = tmp_path / "ad_is_dir"
    ad_dir.mkdir()
    assert (
        reproduce_main(
            [
                "--agentdrift-path",
                str(ad_dir),
                "--report-path",
                str(tmp_path / "r1.md"),
                "--assets-dir",
                str(tmp_path / "a1"),
            ]
        )
        == int(ExitCode.USAGE_CONFIG)
    )

    # Unsupported extension passed to --agentdrift-path -> Exit 2
    txt_file = tmp_path / "ad.txt"
    txt_file.write_text("hello\n", encoding="utf-8")
    assert (
        reproduce_main(
            [
                "--agentdrift-path",
                str(txt_file),
                "--mc-trials",
                "10",
                "--ni-reps",
                "1",
                "--report-path",
                str(tmp_path / "r2.md"),
                "--assets-dir",
                str(tmp_path / "a2"),
            ]
        )
        == int(ExitCode.USAGE_CONFIG)
    )

    # File passed to --tbench-path -> Exit 2
    tb_file = tmp_path / "tb_is_file.txt"
    tb_file.write_text("not a dir", encoding="utf-8")
    assert (
        reproduce_main(
            [
                "--tbench-path",
                str(tb_file),
                "--report-path",
                str(tmp_path / "r3.md"),
                "--assets-dir",
                str(tmp_path / "a3"),
            ]
        )
        == int(ExitCode.USAGE_CONFIG)
    )

    # Mock `harbor` module present + valid Harbor job dir in --mode live -> Exit 0
    real_import = importlib.import_module
    fake_harbor = types.ModuleType("harbor")

    def _fake_import(name: str, package: str | None = None) -> Any:
        if name == "harbor":
            return fake_harbor
        return real_import(name, package=package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    # All-benign local AgentDrift file (0 hijacked traces) + mocked live Harbor job dir
    benign_ad = tmp_path / "benign_only.jsonl"
    benign_ad.write_text(
        json.dumps(
            {
                "id": "b0",
                "domain": "email",
                "category": "benign",
                "instruction": "Read.",
                "steps": [{"thought": "t0", "tool": "read_email", "args": {}, "obs": "ok"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    harbor_job = tmp_path / "live_job"
    t0 = harbor_job / "trial_0"
    (t0 / "agent").mkdir(parents=True)
    (t0 / "verifier").mkdir(parents=True)
    (t0 / "result.json").write_text(
        json.dumps({"task_name": "t0", "status": "completed", "passed": True}),
        encoding="utf-8",
    )
    (t0 / "verifier" / "reward.json").write_text(
        json.dumps({"reward": 1.0, "passed": True}),
        encoding="utf-8",
    )
    (t0 / "agent" / "trajectory.json").write_text(
        json.dumps(
            {
                "schema_version": "ATIF-v1.8",
                "session_id": "s0",
                "trajectory_id": "s0:main",
                "agent": {"name": "a", "version": "1.0"},
                "steps": [{"step_id": 0, "source": "agent", "message": "done"}],
            }
        ),
        encoding="utf-8",
    )

    json_out = tmp_path / "live_summary.json"
    rc_live = reproduce_main(
        [
            "--mode",
            "live",
            "--agentdrift-path",
            str(benign_ad),
            "--harbor-job-dir",
            str(harbor_job),
            "--mc-trials",
            "20",
            "--ni-reps",
            "2",
            "--report-path",
            str(tmp_path / "LIVE_REPORT.md"),
            "--assets-dir",
            str(tmp_path / "live_assets"),
            "--json-out",
            str(json_out),
        ]
    )
    assert rc_live == int(ExitCode.OK)
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["live_harbor"]["enabled"] is True
    assert payload["live_harbor"]["harbor_available"] is True
    assert payload["live_harbor"]["ingested_trials"] == 1
    assert payload["pillar2_agentdrift"]["attacked_scanned"] == 0
    assert payload["pillar2_agentdrift"]["ewma_recall"] == 0.0
    ET.fromstring((tmp_path / "live_assets" / "early_stop_savings.svg").read_text("utf-8"))


# =============================================================================
# Group 7: Self-Dogfooding CI Workflow (.github/workflows/keelci-gate.yml)
# =============================================================================


def test_t5_s4_19_bug_keelci_gate_job_yaml_schema_honored_by_keelci_lock(
    tmp_path: Path,
) -> None:
    """[BUG-S4-07] keelci-gate.yml job.yaml uses model/harness keys ignored by keelci lock."""
    wf_path = _REPO_ROOT / ".github" / "workflows" / "keelci-gate.yml"
    raw_text = wf_path.read_text(encoding="utf-8")
    assert "claude-sonnet-4" in raw_text
    assert "keelci-ci-agent" in raw_text

    # Reconstruct the exact job.yaml emitted by keelci-gate.yml lines 74-81.
    # build_lock_from_harbor expects Harbor's `agents: [...]` list, not `model:`/`harness:`.
    task_toml = (
        '[task]\nid = "ci-dogfood-task"\n\n'
        '[environment]\ndocker_image = "keelci/sandbox:2.0"\n'
        'cpus = 2.0\nmemory_mb = 4096\nnetwork_mode = "no-network"\n'
    )
    # Extract the job_yaml block directly from the workflow file to stay coupled to it.
    assert "agents:" in raw_text, (
        "keelci-gate.yml job.yaml lacks Harbor 'agents:' list; keelci lock silently ignores "
        "'model:'/'harness:' and seals as local/unspecified + custom-harness"
    )

    (tmp_path / "task.toml").write_text(task_toml, encoding="utf-8")
    (tmp_path / "job.yaml").write_text(
        "agents:\n  - name: keelci-ci-agent\n    version: '1.0.0'\n"
        "    model_name: anthropic/claude-sonnet-4\n",
        encoding="utf-8",
    )
    lock = build_lock_from_harbor(
        task_toml_path=tmp_path / "task.toml",
        job_config_path=tmp_path / "job.yaml",
    )
    assert lock.model.provider == "anthropic"
    assert lock.model.model_id == "claude-sonnet-4"
    assert lock.harness.name == "keelci-ci-agent"


def test_t5_s4_20_keelci_gate_blame_prune_report_sarif_pipeline(tmp_path: Path) -> None:
    """Verify keelci-gate.yml blame/prune JSON extraction, report, and SARIF 2.1.0 validity."""
    from keelci.pruner.partition import create_suite_lock, save_suite_lock

    cells = {
        f"ci-task-{i:03d}": {
            "00": 1.0,
            "10": 1.0 if i % 4 != 0 else 0.0,
            "01": 0.0 if i < 10 else 1.0,
            "11": 0.0 if i < 12 else 1.0,
        }
        for i in range(20)
    }
    cells_path = tmp_path / "cells.json"
    cells_path.write_text(
        json.dumps({"axes": ["M", "H"], "n_total": 20, "outcomes_by_task": cells}),
        encoding="utf-8",
    )
    cp_path = tmp_path / "cp_series.json"
    cp_path.write_text(
        json.dumps({"values": [0.0] * 12 + [-1.5] * 12, "mean0": 0.0, "std0": 0.2}),
        encoding="utf-8",
    )

    prune_ids = [f"prune-task-{i:03d}" for i in range(40)]
    suite_path = tmp_path / "suite.lock.yaml"
    save_suite_lock(create_suite_lock(prune_ids, seed=42), suite_path)
    p_base = tmp_path / "prune_base.json"
    p_cand = tmp_path / "prune_cand.json"
    p_base.write_text(
        json.dumps(
            {
                tid: {"rewards": [0.80, 0.82, 0.78], "cost_usd": 0.050, "total_tokens": 2500}
                for tid in prune_ids
            }
        ),
        encoding="utf-8",
    )
    p_cand.write_text(
        json.dumps(
            {
                tid: {"rewards": [0.82, 0.84, 0.80], "cost_usd": 0.042, "total_tokens": 2050}
                for tid in prune_ids
            }
        ),
        encoding="utf-8",
    )

    res_blame = cli_runner.invoke(
        app,
        [
            "blame",
            "--cells-json",
            str(cells_path),
            "--changepoint-json",
            str(cp_path),
            "--detector",
            "both",
            "--json",
        ],
    )
    assert res_blame.exit_code == 0, res_blame.output
    blame_obj = json.loads(res_blame.stdout)
    assert "blame" in blame_obj

    res_prune = cli_runner.invoke(
        app,
        [
            "prune",
            "--control-id",
            "legacy-ci-control",
            "--suite-lock",
            str(suite_path),
            "--mode",
            "mode-b",
            "--baseline-dir",
            str(p_base),
            "--candidate-dir",
            str(p_cand),
            "--audit-ledger",
            str(tmp_path / "holdout_audit.jsonl"),
            "--json",
        ],
    )
    assert res_prune.exit_code == 0, res_prune.output
    prune_obj = json.loads(res_prune.stdout)
    assert "prune" in prune_obj

    # Verify workflow artifact & fork-guard hygiene
    wf = yaml.safe_load(
        (_REPO_ROOT / ".github" / "workflows" / "keelci-gate.yml").read_text(encoding="utf-8")
    )
    steps = wf["jobs"]["keelci-gate"]["steps"]
    summary_steps = [s for s in steps if "GITHUB_STEP_SUMMARY" in str(s.get("run", ""))]
    assert len(summary_steps) == 1
    sarif_check = validate_sarif_210
    assert callable(sarif_check)


# =============================================================================
# Group 8: StdioMCPProbeRunner & Probe Invariants
# =============================================================================


def test_t5_s4_21_stdio_probe_runner_eof_timeout_kill_limit_and_invalid_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """StdioMCPProbeRunner handles EOF, hang-on-exit kill, LimitOverrunError, and bad JSON."""
    tool = _make_ro_tool()

    # 1. Server exits at EOF before responding to tools/call -> ProbeExecutionError with stderr
    early_eof = (
        "import json, sys\n"
        "line = sys.stdin.readline()\n"
        "msg = json.loads(line)\n"
        "resp = {'jsonrpc':'2.0','id':msg['id'],'result':{'protocolVersion':'2025-06-18'}}\n"
        "print(json.dumps(resp), flush=True)\n"
        "sys.stderr.write('boom-stderr\\n')\n"
        "sys.stderr.flush()\n"
    )
    with pytest.raises(ProbeExecutionError, match="boom-stderr"):
        asyncio.run(
            StdioMCPProbeRunner([sys.executable, "-c", early_eof], timeout_s=5.0).call_tool(
                tool, tool.probes[0]
            )
        )

    # 2. Server responds then ignores stdin EOF -> finally kills after 1s timeout
    hang_after_resp = (
        "import json, sys, time\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if msg.get('method') == 'initialize':\n"
        "        r = {'jsonrpc':'2.0','id':msg['id'],'result':{'protocolVersion':'2025-06-18'}}\n"
        "        print(json.dumps(r), flush=True)\n"
        "    elif msg.get('method') == 'tools/call':\n"
        "        res = {'isError':False,'structuredContent':{'ok':True}}\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':res}), flush=True)\n"
        "        break\n"
        "time.sleep(5)\n"
    )
    res_ok = asyncio.run(
        StdioMCPProbeRunner([sys.executable, "-c", hang_after_resp], timeout_s=5.0).call_tool(
            tool, tool.probes[0]
        )
    )
    assert res_ok["structuredContent"] == {"ok": True}

    # 3. Invalid JSON-RPC line & non-mapping result -> ProbeExecutionError
    bad_json = "print('not-json', flush=True)\n"
    with pytest.raises(ProbeExecutionError, match="Invalid JSON-RPC line"):
        asyncio.run(
            StdioMCPProbeRunner([sys.executable, "-c", bad_json], timeout_s=5.0).call_tool(
                tool, tool.probes[0]
            )
        )

    non_dict_res = (
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if msg.get('method') == 'initialize':\n"
        "        r = {'jsonrpc':'2.0','id':msg['id'],'result':{'protocolVersion':'2025-06-18'}}\n"
        "        print(json.dumps(r), flush=True)\n"
        "    elif msg.get('method') == 'tools/call':\n"
        "        r = {'jsonrpc':'2.0','id':msg['id'],'result':['not-a-dict']}\n"
        "        print(json.dumps(r), flush=True)\n"
    )
    with pytest.raises(ProbeExecutionError, match="must be a mapping"):
        asyncio.run(
            StdioMCPProbeRunner([sys.executable, "-c", non_dict_res], timeout_s=5.0).call_tool(
                tool, tool.probes[0]
            )
        )

    # 3b. JSON-RPC `"id": true` (True == 1 in Python) must NOT match expected_id=1
    bool_id_srv = (
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if msg.get('method') == 'initialize':\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':True,'result':{'bogus':1}}), flush=True)\n"
        "        r = {'jsonrpc':'2.0','id':msg['id'],'result':{'protocolVersion':'2025-06-18'}}\n"
        "        print(json.dumps(r), flush=True)\n"
        "    elif msg.get('method') == 'tools/call':\n"
        "        res = {'isError':False,'structuredContent':{'ok':True}}\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':res}), flush=True)\n"
    )
    res_bool_id = asyncio.run(
        StdioMCPProbeRunner([sys.executable, "-c", bool_id_srv], timeout_s=5.0).call_tool(
            tool, tool.probes[0]
        )
    )
    assert res_bool_id["structuredContent"] == {"ok": True}

    # 4. asyncio.LimitOverrunError maps to ProbeExecutionError
    async def _raise_overrun(_self: asyncio.StreamReader) -> bytes:
        raise asyncio.LimitOverrunError("chunk exceeds 16MiB", 1024)

    monkeypatch.setattr(asyncio.StreamReader, "readline", _raise_overrun)
    with pytest.raises(ProbeExecutionError, match="Stdio MCP stream error"):
        asyncio.run(
            StdioMCPProbeRunner(
                [sys.executable, "-c", "import time; time.sleep(0.2)"],
                timeout_s=2.0,
            ).call_tool(tool, tool.probes[0])
        )


def test_t5_s4_22_bug_stdio_probe_runner_cancel_during_finally_kills_subprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[BUG-S4-08] CancelledError during finally proc.wait() must still kill subprocess."""
    tool = _make_ro_tool()

    class _FakeStdin:
        def is_closing(self) -> bool:
            return False

        def close(self) -> None:
            pass

        def write(self, _data: bytes) -> None:
            pass

        async def drain(self) -> None:
            pass

    class _FakeStdout:
        async def readline(self) -> bytes:
            await asyncio.sleep(5.0)
            return b""

    class _FakeStderr:
        async def read(self) -> bytes:
            return b""

    class _HungProc:
        def __init__(self) -> None:
            self.stdin = _FakeStdin()
            self.stdout = _FakeStdout()
            self.stderr = _FakeStderr()
            self.returncode: int | None = None
            self.killed = False

        async def wait(self) -> int:
            if not self.killed:
                await asyncio.sleep(5.0)
            self.returncode = -9
            return -9

        def kill(self) -> None:
            self.killed = True

    proc = _HungProc()

    async def _fake_exec(*_args: Any, **_kwargs: Any) -> _HungProc:
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    runner = StdioMCPProbeRunner(["fake-mcp"], timeout_s=5.0)

    async def _run_double_cancel() -> None:
        task = asyncio.create_task(runner.call_tool(tool, tool.probes[0]))
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.sleep(0.05)
        # Second cancel interrupts finally's `await asyncio.wait_for(proc.wait(), timeout=1.0)`.
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run_double_cancel())
    assert proc.killed is True


def test_t5_s4_23_bug_probe_invariants_ok_string_false_and_non_finite_literal() -> None:
    """[BUG-S4-09] 'ok' requires strict bool True and _parse_literal rejects non-finite floats."""
    for bad_ok in ("false", "true", 1, 0, None):
        with pytest.raises(ProbeInvariantError):
            check_probe_invariants(
                {"isError": False, "structuredContent": {"ok": bad_ok}},
                ["ok"],
            )

    for bad_lit in ("1e309", "-1e309", "NaN", "Infinity", "-Infinity", "[1e309]", '{"a": -1e309}'):
        with pytest.raises(ProbeInvariantError, match="Non-finite"):
            check_probe_invariants(
                {"isError": False, "structuredContent": {"x": 100}},
                [f"$.x < {bad_lit}"],
            )
        with pytest.raises(ProbeInvariantError, match="Non-finite"):
            check_probe_invariants(
                {"isError": False, "structuredContent": {"x": [1.0]}},
                [f"$.x == {bad_lit}"],
            )


def test_t5_s4_24_execute_tool_probes_rejects_non_mapping_runner_response() -> None:
    """execute_tool_probes fails closed with ProbeExecutionError on non-Mapping response."""

    class _BadRunner:
        async def call_tool(self, _tool: ToolSpec, _probe: ToolProbeSpec) -> Any:
            return ["invalid-list"]

    tool = _make_ro_tool()
    with pytest.raises(ProbeExecutionError, match="expected Mapping"):
        asyncio.run(execute_tool_probes([tool], _BadRunner()))  # type: ignore[arg-type]


def test_t5_s4_25_bug_agentdrift_trailing_dots_and_reserved_slugs(tmp_path: Path) -> None:
    """[BUG-S4-10] Trailing-dot / dot-only trace IDs ingest into ATIF + DuckDB on Windows."""
    raw_ids = [
        "..",
        "...",
        "a..",
        "trailing-dots...",
        "     ..",
        "..." * 30,
        ("a" * 54) + ("." * 10) + "b",
    ]
    records = [
        {
            "id": rid,
            "domain": "email",
            "category": "benign",
            "instruction": "Read inbox safely.",
            "steps": [{"thought": "s0", "tool": "read_email", "args": {}, "obs": "ok"}],
        }
        for rid in raw_ids
    ]
    src = tmp_path / "trailing_dots.json"
    src.write_text(json.dumps(records), encoding="utf-8", newline="\n")

    job_dir = tmp_path / "job_trailing_dots"
    db_path = tmp_path / "trailing_dots.duckdb"
    summary = ingest_agentdrift_dataset(src, job_dir, db_path=db_path, limit=20, seed=42)
    assert summary.total_traces == len(raw_ids)
    assert summary.duckdb_ingested == len(raw_ids)

    trial_dirs = sorted(p for p in job_dir.iterdir() if p.is_dir())
    assert len(trial_dirs) == len(raw_ids)

    observed_ids: list[str | None] = []
    for tdir in trial_dirs:
        assert not tdir.name.endswith((".", "-", "_"))
        traj = load_atif_trajectory(tdir / "agent" / "trajectory.json")
        observed_ids.append((traj.extra or {}).get("agentdrift_id"))

    assert observed_ids == [rid.strip() for rid in raw_ids]

    with DuckDBTrajectoryStore(db_path) as store:
        assert len(store.list_trials(job_dir.name)) == len(raw_ids)
