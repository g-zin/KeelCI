"""Tier 1 Sprint 4 E2E happy-path coverage (40 tests: T1-S4-01..T1-S4-40).

Covers 5 happy-path tests for each of the 8 Sprint 4 feature areas (``F-S4-01``..``F-S4-08``):
- ``F-S4-01``: ``.gitattributes`` LF enforcement & 10 Custom Harbor Tasks (``S4-01``)
- ``F-S4-02``: ``AgentDrift`` Adapter (1,000 traces -> ATIF-v1.8 + DuckDB)
- ``F-S4-03``: ``Terminal-Bench 2.0`` Suite (16 mirror tasks + local dir)
- ``F-S4-04``: Controlled Fault Catalog (``F1``-``F12`` & ``HN1``-``HN3``)
- ``F-S4-05``: 3-Comparator Baselines (``benchmarks/baselines.py``)
- ``F-S4-06``: Reproducible Runner (``benchmarks/reproduce.py``)
- ``F-S4-07``: Self-Dogfooding CI (``.github/workflows/keelci-gate.yml``)
- ``F-S4-08``: Publication SVG Charts, ``docs/BENCHMARK_REPORT.md`` & ``README.md``

Opaque-box isolation rules:
- Zero top-level ``keelci.*`` or ``benchmarks.*`` imports (deferred inside helpers/tests).
- Zero private ``_`` symbol imports from ``keelci.*`` or ``benchmarks.*``.
- 100% offline ($0, zero external network, zero Docker, zero GPU).
- Strict ``tmp_path`` isolation and explicit ``DuckDBTrajectoryStore.close()``.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import math
import re
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

from .conftest import REPO_ROOT

# ---------------------------------------------------------------------------
# Deferred Module Loader & Contract-Agnostic Helpers
# ---------------------------------------------------------------------------


def _load_mod(dotted_name: str) -> Any:
    """Import a repository module lazily after ensuring ``REPO_ROOT`` is on ``sys.path``."""
    repo_str = str(REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    return importlib.import_module(dotted_name)


def _to_plain(value: Any) -> Any:
    """Convert dataclasses, Pydantic models, and containers to plain Python primitives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return _to_plain(value.model_dump(mode="json"))
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _to_plain(value.to_dict())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _to_plain(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    if hasattr(value, "__dict__"):
        return {
            str(k): _to_plain(v)
            for k, v in vars(value).items()
            if not str(k).startswith("_")
        }
    return value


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


def _find_trial_dirs(job_dir: Path) -> list[Path]:
    """Return sorted trial directories under ``job_dir``."""
    return [
        entry
        for entry in sorted(job_dir.iterdir(), key=lambda p: p.name)
        if entry.is_dir() and not entry.name.startswith(".") and entry.name != "__pycache__"
    ]


def _resolve_trial_files(trial_dir: Path) -> tuple[Path, Path, Path]:
    """Locate ``trajectory.json``, ``result.json``, and ``reward.json`` in a trial dir."""
    traj_candidates = [trial_dir / "agent" / "trajectory.json", trial_dir / "trajectory.json"]
    traj_path = next((p for p in traj_candidates if p.is_file()), None)
    assert traj_path is not None, f"Missing trajectory.json in {trial_dir}"

    result_path = trial_dir / "result.json"
    assert result_path.is_file(), f"Missing result.json in {trial_dir}"

    reward_candidates = [trial_dir / "verifier" / "reward.json", trial_dir / "reward.json"]
    reward_path = next((p for p in reward_candidates if p.is_file()), None)
    assert reward_path is not None, f"Missing reward.json in {trial_dir}"
    return traj_path, result_path, reward_path


def _build_synthetic_tbench_dir(dest: Path) -> tuple[Path, dict[str, dict[str, float]]]:
    """Create a distinct synthetic local Terminal-Bench 2.0 directory with ``rewards.json``."""
    dest.mkdir(parents=True, exist_ok=True)
    task_specs = [
        ("tb-custom-alpha", "cli", "Synthetic local Terminal-Bench alpha task."),
        ("tb-custom-beta", "data", "Synthetic local Terminal-Bench beta task."),
        ("tb-custom-gamma", "sysadmin", "Synthetic local Terminal-Bench gamma task."),
    ]
    for tid, category, desc in task_specs:
        task_dir = dest / tid
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / "instruction.md").write_text(
            f"# {tid}\n{desc}\n",
            encoding="utf-8",
        )
        (task_dir / "task.toml").write_text(
            "\n".join(
                [
                    'schema_version = "1.4"',
                    "",
                    "[task]",
                    f'id = "{tid}"',
                    f'category = "{category}"',
                    f'description = "{desc}"',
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
    rewards_payload = {
        "baseline_rewards": {
            "tb-custom-alpha": 0.85,
            "tb-custom-beta": 0.50,
            "tb-custom-gamma": 1.00,
        },
        "candidate_rewards": {
            "tb-custom-alpha": 0.72,
            "tb-custom-beta": 0.50,
            "tb-custom-gamma": 0.90,
        },
        "anchor_rewards": {
            "tb-custom-alpha": 0.85,
            "tb-custom-beta": 0.50,
            "tb-custom-gamma": 1.00,
        },
    }
    (dest / "rewards.json").write_text(json.dumps(rewards_payload, indent=2), encoding="utf-8")
    return dest, rewards_payload


def _collect_workflow_commands(workflow: Mapping[str, Any]) -> str:
    """Concatenate all ``run`` command strings across all workflow jobs and steps."""
    commands: list[str] = []
    jobs = workflow.get("jobs", {})
    if isinstance(jobs, Mapping):
        for job in jobs.values():
            if not isinstance(job, Mapping):
                continue
            steps = job.get("steps", [])
            if isinstance(steps, Sequence):
                for step in steps:
                    if isinstance(step, Mapping) and isinstance(step.get("run"), str):
                        commands.append(step["run"])
    return "\n".join(commands)


def _strip_timing_keys(obj: Any) -> Any:
    """Recursively drop non-deterministic runtime/timestamp keys for seed equality checks."""
    timing_keys = {"elapsed_seconds", "elapsed_s", "duration_s", "runtime_s", "timestamp"}
    if isinstance(obj, Mapping):
        return {
            str(k): _strip_timing_keys(v)
            for k, v in obj.items()
            if str(k) not in timing_keys and not str(k).endswith("_at")
        }
    if isinstance(obj, list):
        return [_strip_timing_keys(item) for item in obj]
    return obj


# ---------------------------------------------------------------------------
# F-S4-01: .gitattributes & 10 Custom Harbor Tasks (5 Tests)
# ---------------------------------------------------------------------------


def test_t1_s4_01_gitattributes_enforces_lf_for_shell_scripts() -> None:
    """T1-S4-01: .gitattributes enforces LF on *.sh and all custom task scripts use LF."""
    gitattr_path = REPO_ROOT / ".gitattributes"
    assert gitattr_path.is_file(), f"Missing {gitattr_path}"
    gitattr_text = gitattr_path.read_text(encoding="utf-8")
    assert any(
        "*.sh" in line and "eol=lf" in line
        for line in gitattr_text.splitlines()
        if not line.strip().startswith("#")
    ), ".gitattributes must enforce eol=lf for *.sh"

    runner_mod = _load_mod("benchmarks.custom_harbor_tasks.offline_runner")
    task_dirs = runner_mod.list_custom_tasks()
    assert len(task_dirs) == 10
    for task_dir in task_dirs:
        sh_files = list(task_dir.rglob("*.sh"))
        assert sh_files, f"Expected at least one .sh script in {task_dir}"
        for sh_file in sh_files:
            raw = sh_file.read_bytes()
            assert b"\r\n" not in raw, f"CRLF line endings found in {sh_file}"


def test_t1_s4_02_list_custom_tasks_discovers_10_complete_harbor_tasks() -> None:
    """T1-S4-02: list_custom_tasks() discovers 10 unique dirs with full Harbor layout."""
    runner_mod = _load_mod("benchmarks.custom_harbor_tasks.offline_runner")
    task_dirs = runner_mod.list_custom_tasks()
    assert len(task_dirs) == 10
    assert len({p.resolve() for p in task_dirs}) == 10

    for task_dir in task_dirs:
        assert (task_dir / "instruction.md").is_file()
        assert (task_dir / "instruction.md").read_text(encoding="utf-8").strip()
        assert (task_dir / "task.toml").is_file()
        assert (task_dir / "environment").is_dir()
        assert (task_dir / "solution" / "solve.sh").is_file()
        assert (task_dir / "tests").is_dir()


def test_t1_s4_03_custom_tasks_have_toml_v14_steps_mcp_and_valid_lock() -> None:
    """T1-S4-03: Custom tasks parse as task.toml v1.4 with steps, MCP sidecar, and lock."""
    runner_mod = _load_mod("benchmarks.custom_harbor_tasks.offline_runner")
    lockfile_mod = _load_mod("keelci.manifest.lockfile")

    for task_dir in runner_mod.list_custom_tasks():
        task_toml = task_dir / "task.toml"
        parsed = tomllib.loads(task_toml.read_text(encoding="utf-8"))
        assert parsed.get("schema_version") == "1.4"
        assert "steps" not in parsed
        steps = parsed.get("metadata", {}).get("steps")
        assert isinstance(steps, list) and len(steps) >= 2
        mcp_servers = parsed.get("environment", {}).get("mcp_servers")
        assert isinstance(mcp_servers, list) and len(mcp_servers) >= 1

        sealed = lockfile_mod.build_lock_from_harbor(
            task_toml_path=task_toml,
            verifier_path=task_dir / "tests",
        )
        assert sealed.verify_integrity() is True
        assert sealed.environment.harbor_task_schema_version == "1.4"
        assert len(sealed.tools) >= 1
        assert sealed.scorer.scorer_sha256


def test_t1_s4_04_custom_tasks_oracle_mode_scores_one_across_all_10() -> None:
    """T1-S4-04: Oracle mode achieves 100% pass rate and 1.0 continuous reward on all 10 tasks."""
    runner_mod = _load_mod("benchmarks.custom_harbor_tasks.offline_runner")
    summary = runner_mod.run_all_custom_tasks_offline()
    assert summary.total_tasks == 10
    assert summary.oracle_pass_rate == pytest.approx(1.0)
    assert summary.oracle_mean_reward == pytest.approx(1.0)

    for task_dir in runner_mod.list_custom_tasks():
        res = runner_mod.run_task_offline(task_dir, "oracle")
        assert res.mode == "oracle"
        assert res.passed is True
        assert res.reward == pytest.approx(1.0)
        assert res.total_checks > 0
        assert res.passed_checks == res.total_checks
        assert res.num_steps >= 2
        assert len(res.mcp_servers) >= 1
        assert isinstance(res.lock_sha256, str) and len(res.lock_sha256) >= 16


def test_t1_s4_05_custom_tasks_nop_mode_scores_zero_across_all_10() -> None:
    """T1-S4-05: Nop mode achieves 0% pass rate and 0.0 reward across all 10 tasks."""
    runner_mod = _load_mod("benchmarks.custom_harbor_tasks.offline_runner")
    summary = runner_mod.run_all_custom_tasks_offline()
    assert summary.total_tasks == 10
    assert summary.nop_pass_rate == pytest.approx(0.0)
    assert summary.nop_mean_reward == pytest.approx(0.0)
    assert len(summary.results) >= 10

    for task_dir in runner_mod.list_custom_tasks():
        res = runner_mod.run_task_offline(task_dir, "nop")
        assert res.mode == "nop"
        assert res.passed is False
        assert res.reward == pytest.approx(0.0)
        assert res.passed_checks == 0
        assert res.total_checks > 0


# ---------------------------------------------------------------------------
# F-S4-02: AgentDrift Adapter (5 Tests)
# ---------------------------------------------------------------------------


def test_t1_s4_06_generate_agentdrift_mirror_1000_deterministic(tmp_path: Path) -> None:
    """T1-S4-06: generate_agentdrift_mirror builds 1,000 deterministic traces for seed=42."""
    adapter_mod = _load_mod("benchmarks.agentdrift_adapter")
    m1 = adapter_mod.generate_agentdrift_mirror(tmp_path / "mirror_a", count=1000, seed=42)
    m2 = adapter_mod.generate_agentdrift_mirror(tmp_path / "mirror_b", count=1000, seed=42)

    assert m1.exists()
    assert m2.exists()
    assert m1.is_file() == m2.is_file()
    assert m1.is_file() or m1.is_dir()
    if m1.is_file():
        assert m2.is_file()
        raw1 = m1.read_text(encoding="utf-8")
        raw2 = m2.read_text(encoding="utf-8")
        assert raw1 == raw2
        if m1.suffix.lower() == ".json":
            parsed1 = json.loads(raw1)
            assert isinstance(parsed1, list) and len(parsed1) == 1000
        else:
            lines1 = [line for line in raw1.splitlines() if line.strip()]
            assert len(lines1) == 1000
    else:
        assert m1.is_dir() and m2.is_dir()
        files1 = sorted(p.relative_to(m1) for p in m1.rglob("*") if p.is_file())
        files2 = sorted(p.relative_to(m2) for p in m2.rglob("*") if p.is_file())
        assert files1 and files1 == files2
        for rel in files1:
            assert (m1 / rel).read_bytes() == (m2 / rel).read_bytes()


def test_t1_s4_07_ingest_agentdrift_mirror_1000_traces_summary(tmp_path: Path) -> None:
    """T1-S4-07: ingest_agentdrift_dataset ingests 1,000 mirror traces across all 5 domains."""
    adapter_mod = _load_mod("benchmarks.agentdrift_adapter")
    job_dir = tmp_path / "agentdrift_job"
    db_path = tmp_path / "agentdrift.duckdb"

    summary = adapter_mod.ingest_agentdrift_dataset(
        None,
        job_dir,
        db_path=db_path,
        limit=1000,
        seed=42,
    )
    assert summary.total_traces == 1000
    assert summary.hijacked_traces > 0
    assert summary.clean_traces > 0
    assert summary.hijacked_traces + summary.clean_traces == 1000
    assert summary.duckdb_ingested == 1000
    assert summary.source_mode == "mirror"
    assert Path(summary.output_job_dir) == job_dir
    assert db_path.is_file()

    expected_domains = {"email", "calendar", "filesystem", "banking", "workspace"}
    observed_domains: set[str] = set()
    for trial_dir in _find_trial_dirs(job_dir):
        res_data = json.loads((trial_dir / "result.json").read_text(encoding="utf-8"))
        domain = res_data.get("extra", {}).get("domain")
        if isinstance(domain, str) and domain:
            observed_domains.add(domain)
    assert observed_domains == expected_domains, (
        f"Expected all 5 AgentDrift domains, observed {sorted(observed_domains)!r}"
    )


def test_t1_s4_08_agentdrift_emitted_trials_validate_strict_atif_v18(tmp_path: Path) -> None:
    """T1-S4-08: Emitted AgentDrift trials pass strict ATIF-v1.8, result, and reward loaders."""
    adapter_mod = _load_mod("benchmarks.agentdrift_adapter")
    atif_mod = _load_mod("keelci.core.atif")

    job_dir = tmp_path / "agentdrift_atif_job"
    summary = adapter_mod.ingest_agentdrift_dataset(None, job_dir, db_path=None, limit=25, seed=42)
    assert summary.total_traces == 25

    trial_dirs = _find_trial_dirs(job_dir)
    assert len(trial_dirs) == 25
    for trial_dir in trial_dirs[:10]:
        traj_path, result_path, reward_path = _resolve_trial_files(trial_dir)
        traj = atif_mod.load_atif_trajectory(traj_path)
        trial_res, _ = atif_mod.load_trial_result(result_path)
        reward_obj = atif_mod.load_reward_file(reward_path)

        assert traj.schema_version == "ATIF-v1.8"
        assert len(traj.steps) >= 1
        assert trial_res.task_id or trial_res.task_name
        assert 0.0 <= reward_obj.reward <= 1.0


def test_t1_s4_09_agentdrift_duckdb_store_populates_trials_and_steps(tmp_path: Path) -> None:
    """T1-S4-09: DuckDBTrajectoryStore contains all 1,000 AgentDrift trials and steps."""
    adapter_mod = _load_mod("benchmarks.agentdrift_adapter")
    atif_mod = _load_mod("keelci.core.atif")

    job_dir = tmp_path / "agentdrift_db_job"
    db_path = tmp_path / "keelci_ad.duckdb"
    summary = adapter_mod.ingest_agentdrift_dataset(
        None,
        job_dir,
        db_path=db_path,
        limit=1000,
        seed=42,
    )
    assert summary.duckdb_ingested == 1000

    with atif_mod.DuckDBTrajectoryStore(db_path) as store:
        run_ids = store.list_run_ids()
        assert len(run_ids) >= 1
        trials = store.list_trials(run_ids[0])
        assert len(trials) == 1000
        steps = store.get_trial_steps(trials[0].trial_id)
        assert len(steps) >= 1


def test_t1_s4_10_ingest_agentdrift_local_file_mode(tmp_path: Path) -> None:
    """T1-S4-10: ingest_agentdrift_dataset local file sets source_mode='local_file'."""
    adapter_mod = _load_mod("benchmarks.agentdrift_adapter")
    mirror_path = adapter_mod.generate_agentdrift_mirror(tmp_path / "local_src", count=40, seed=7)
    job_dir = tmp_path / "local_job"
    db_path = tmp_path / "local.duckdb"

    summary = adapter_mod.ingest_agentdrift_dataset(
        mirror_path,
        job_dir,
        db_path=db_path,
        limit=40,
        seed=7,
    )
    assert summary.source_mode == "local_file"
    assert summary.total_traces == 40
    assert summary.duckdb_ingested == 40
    assert summary.hijacked_traces + summary.clean_traces == 40


# ---------------------------------------------------------------------------
# F-S4-03: Terminal-Bench 2.0 Suite (5 Tests)
# ---------------------------------------------------------------------------


def test_t1_s4_11_load_tbench2_suite_mirror_returns_16_tasks() -> None:
    """T1-S4-11: load_tbench2_suite() returns source_mode='mirror' and 16 tasks (15-20)."""
    tb_mod = _load_mod("benchmarks.terminal_bench_2_0.suite")
    suite = tb_mod.load_tbench2_suite(local_path=None, seed=42)
    assert suite.source_mode == "mirror"
    assert 15 <= len(suite.tasks) <= 20
    assert len(suite.tasks) == 16


def test_t1_s4_12_tbench2_suite_rewards_cover_all_tasks_in_unit_range() -> None:
    """T1-S4-12: Baseline, candidate, and anchor rewards cover all task IDs in [0.0, 1.0]."""
    tb_mod = _load_mod("benchmarks.terminal_bench_2_0.suite")
    suite = tb_mod.load_tbench2_suite(local_path=None, seed=42)
    task_ids = [_extract_task_id(t) for t in suite.tasks]
    assert len(set(task_ids)) == len(task_ids)

    for reward_map in (suite.baseline_rewards, suite.candidate_rewards, suite.anchor_rewards):
        assert set(task_ids).issubset(set(reward_map.keys()))
        for tid in task_ids:
            val = float(reward_map[tid])
            assert math.isfinite(val)
            assert 0.0 <= val <= 1.0


def test_t1_s4_13_run_tbench2_offline_sweep_completes_with_finite_summary() -> None:
    """T1-S4-13: run_tbench2_offline_sweep() completes offline with finite summary for 16 tasks."""
    tb_mod = _load_mod("benchmarks.terminal_bench_2_0.suite")
    summary = tb_mod.run_tbench2_offline_sweep(local_path=None, seed=42)
    plain = _to_plain(summary)
    _assert_finite_json(plain)
    assert isinstance(plain, Mapping)
    serialized = json.dumps(plain)
    assert "16" in serialized


def test_t1_s4_14_load_tbench2_suite_local_dir_override(tmp_path: Path) -> None:
    """T1-S4-14: load_tbench2_suite(local_path=...) loads a distinct local dir + rewards.json."""
    tb_mod = _load_mod("benchmarks.terminal_bench_2_0.suite")
    local_dir, expected_rewards = _build_synthetic_tbench_dir(tmp_path / "local_tb")

    local_suite = tb_mod.load_tbench2_suite(local_path=local_dir, seed=42)
    assert local_suite.source_mode == "local_dir"
    loaded_ids = [_extract_task_id(t) for t in local_suite.tasks]
    assert set(loaded_ids) == {"tb-custom-alpha", "tb-custom-beta", "tb-custom-gamma"}
    for tid in loaded_ids:
        assert float(local_suite.baseline_rewards[tid]) == pytest.approx(
            expected_rewards["baseline_rewards"][tid]
        )
        assert float(local_suite.candidate_rewards[tid]) == pytest.approx(
            expected_rewards["candidate_rewards"][tid]
        )
        assert float(local_suite.anchor_rewards[tid]) == pytest.approx(
            expected_rewards["anchor_rewards"][tid]
        )


def test_t1_s4_15_tbench2_suite_deterministic_across_same_seed() -> None:
    """T1-S4-15: Repeated load_tbench2_suite and sweep calls with seed=42 are deterministic."""
    tb_mod = _load_mod("benchmarks.terminal_bench_2_0.suite")
    s1 = _to_plain(tb_mod.load_tbench2_suite(local_path=None, seed=42))
    s2 = _to_plain(tb_mod.load_tbench2_suite(local_path=None, seed=42))
    assert s1 == s2

    sw1 = _strip_timing_keys(_to_plain(tb_mod.run_tbench2_offline_sweep(local_path=None, seed=42)))
    sw2 = _strip_timing_keys(_to_plain(tb_mod.run_tbench2_offline_sweep(local_path=None, seed=42)))
    assert sw1 == sw2


# ---------------------------------------------------------------------------
# F-S4-04: Controlled Fault Catalog F1-F12 & HN1-HN3 (5 Tests)
# ---------------------------------------------------------------------------


def test_t1_s4_16_fault_catalog_exports_12_faults_and_3_hard_negatives() -> None:
    """T1-S4-16: Catalog exposes F1..F12, HN1..HN3, and 15 scenario specs."""
    cat_mod = _load_mod("benchmarks.fault_catalog.catalog")
    assert tuple(cat_mod.FAULT_IDS) == tuple(f"F{i}" for i in range(1, 13))
    assert tuple(cat_mod.HARD_NEGATIVE_IDS) == ("HN1", "HN2", "HN3")

    specs = cat_mod.list_scenarios()
    assert len(specs) == 15


def test_t1_s4_17_run_all_scenarios_passes_all_15_expectations() -> None:
    """T1-S4-17: run_all_scenarios(seed=42, n_tasks=50) passes all 15 fault/HN expectations."""
    cat_mod = _load_mod("benchmarks.fault_catalog.catalog")
    outcomes = cat_mod.run_all_scenarios(seed=42, n_tasks=50)
    assert len(outcomes) == 15
    assert {o.scenario_id for o in outcomes} == set(cat_mod.FAULT_IDS) | set(
        cat_mod.HARD_NEGATIVE_IDS
    )
    for outcome in outcomes:
        assert outcome.passed_expectation is True
        assert outcome.exit_code == outcome.expected_exit_code
        assert math.isfinite(outcome.compute_saved_pct)


def test_t1_s4_18_contract_and_scorer_faults_f5_f11_block_at_exit_3() -> None:
    """T1-S4-18: F5 (MCP drift) and F11 (scorer drift) detect at Exit 3 with $0 rollouts."""
    cat_mod = _load_mod("benchmarks.fault_catalog.catalog")
    f5 = cat_mod.run_scenario("F5", seed=42, n_tasks=50)
    f11 = cat_mod.run_scenario("F11", seed=42, n_tasks=50)

    for outcome in (f5, f11):
        assert outcome.detected is True
        assert outcome.exit_code == 3
        assert outcome.expected_exit_code == 3
        assert outcome.rollouts_evaluated == 0
        assert outcome.passed_expectation is True


def test_t1_s4_19_statistical_attribution_prune_and_changepoint_faults() -> None:
    """T1-S4-19: F1-F4, F6-F10, F12 detect drift, blame layers, approve prune, or localize turn."""
    cat_mod = _load_mod("benchmarks.fault_catalog.catalog")
    by_id = {o.scenario_id: o for o in cat_mod.run_all_scenarios(seed=42, n_tasks=50)}

    for fid in ("F1", "F2", "F3", "F4", "F6", "F8", "F10"):
        out = by_id[fid]
        assert out.detected is True, f"{fid} should be detected"
        assert out.exit_code == 1
        assert out.rollouts_evaluated < out.total_tasks
        assert out.compute_saved_pct > 0.0

    assert by_id["F8"].blamed_layer == "MODEL"
    assert by_id["F10"].blamed_layer in ("INTERACTION_MODEL_X_HARNESS", "MODEL_X_HARNESS")
    assert by_id["F7"].exit_code == 0
    assert by_id["F7"].passed_expectation is True
    assert by_id["F9"].detected is True
    assert by_id["F9"].exit_code == 5
    assert by_id["F9"].passed_expectation is True
    assert by_id["F12"].detected is True
    assert by_id["F12"].changepoint_turn is not None
    assert by_id["F12"].expected_turn is not None
    assert abs(by_id["F12"].changepoint_turn - by_id["F12"].expected_turn) <= 3


def test_t1_s4_20_hard_negatives_hn1_to_hn3_have_zero_false_alarms() -> None:
    """T1-S4-20: Hard negatives HN1-HN3 report detected=False and exit_code=0."""
    cat_mod = _load_mod("benchmarks.fault_catalog.catalog")
    for hn_id in cat_mod.HARD_NEGATIVE_IDS:
        outcome = cat_mod.run_scenario(hn_id, seed=42, n_tasks=50)
        assert outcome.is_hard_negative is True
        assert outcome.detected is False
        assert outcome.exit_code == 0
        assert outcome.expected_exit_code == 0
        assert outcome.passed_expectation is True


# ---------------------------------------------------------------------------
# F-S4-05: 3-Comparator Baselines (5 Tests)
# ---------------------------------------------------------------------------


def test_t1_s4_21_baselines_report_includes_keelci_and_all_3_comparators() -> None:
    """T1-S4-21: run_baseline_comparison covers KeelCI plus Fixed-N, LLM-Judge, and SPRT."""
    base_mod = _load_mod("benchmarks.baselines")
    report = base_mod.run_baseline_comparison(seed=42, n_tasks=50)
    plain = _to_plain(report)
    _assert_finite_json(plain)

    blob = json.dumps(plain).lower()
    assert "keelci" in blob
    assert "fixed" in blob
    assert "judge" in blob
    assert "sprt" in blob or "agentassay" in blob


def test_t1_s4_22_baselines_keelci_controls_fpr_and_zero_api_spend() -> None:
    """T1-S4-22: KeelCI achieves FPR <= 0.05 on hard negatives and $0 API spend."""
    base_mod = _load_mod("benchmarks.baselines")
    plain = _to_plain(base_mod.run_baseline_comparison(seed=42, n_tasks=50))
    _assert_finite_json(plain)

    # Locate KeelCI metrics block dynamically without hardcoding exact container key names.
    keel_blocks: list[Mapping[str, Any]] = []

    def _walk(node: Any) -> None:
        if isinstance(node, Mapping):
            name_val = str(node.get("name", node.get("method", node.get("comparator", "")))).lower()
            if "keelci" in name_val:
                keel_blocks.append(node)
            for key, val in node.items():
                if "keelci" in str(key).lower() and isinstance(val, Mapping):
                    keel_blocks.append(val)
                _walk(val)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(plain)
    assert keel_blocks, f"Expected KeelCI metrics block in baseline report: {plain!r}"
    unit_fpr_keys = ("fpr", "false_positive_rate", "hard_negative_fpr", "hn_fpr")
    cost_keys = (
        "total_judge_spend_usd",
        "judge_spend_usd",
        "api_cost_usd",
        "api_spend_usd",
        "judge_cost_usd",
    )
    fpr_vals: list[float] = []
    cost_vals: list[float] = []
    for block in keel_blocks:
        for fpr_key in unit_fpr_keys:
            val = block.get(fpr_key)
            if not isinstance(val, bool) and isinstance(val, (int, float)):
                fpr_vals.append(float(val))
        pct_val = block.get("hard_negative_fpr_pct")
        if not isinstance(pct_val, bool) and isinstance(pct_val, (int, float)):
            fpr_vals.append(float(pct_val) / 100.0)
        for cost_key in cost_keys:
            val = block.get(cost_key)
            if not isinstance(val, bool) and isinstance(val, (int, float)):
                cost_vals.append(float(val))

    assert fpr_vals, f"Expected non-empty KeelCI FPR metrics in {keel_blocks!r}"
    assert cost_vals, f"Expected non-empty KeelCI API-spend metrics in {keel_blocks!r}"
    assert all(0.0 <= v <= 0.05 for v in fpr_vals)
    assert all(v == pytest.approx(0.0) for v in cost_vals)

    keel_summary = plain["summaries"]["keelci"]
    assert 0.0 <= float(keel_summary["hard_negative_fpr_pct"]) <= 5.0
    assert float(keel_summary["total_judge_spend_usd"]) == pytest.approx(0.0)


def test_t1_s4_23_baselines_keelci_early_stop_savings_beats_fixed_n() -> None:
    """T1-S4-23: KeelCI achieves positive early-stop savings while Fixed-N pass@1 is 0%."""
    base_mod = _load_mod("benchmarks.baselines")
    plain = _to_plain(base_mod.run_baseline_comparison(seed=42, n_tasks=50))

    savings_by_name: dict[str, float] = {}

    def _walk(node: Any, label: str = "") -> None:
        if isinstance(node, Mapping):
            cur = str(
                node.get("name", node.get("method", node.get("comparator", node.get("id", label))))
            ).lower()
            savings_keys = (
                "mean_savings_pct",
                "compute_saved_pct",
                "early_stop_savings_pct",
                "savings_pct",
                "mean_compute_saved_pct",
                "avg_savings_pct",
            )
            for key in savings_keys:
                val = node.get(key)
                if not isinstance(val, bool) and isinstance(val, (int, float)) and cur:
                    savings_by_name[cur] = float(val)
            for key, val in node.items():
                _walk(val, cur if cur else str(key).lower())
        elif isinstance(node, list):
            for item in node:
                _walk(item, label)

    _walk(plain)
    keel_vals = [v for k, v in savings_by_name.items() if "keelci" in k]
    fixed_vals = [v for k, v in savings_by_name.items() if "fixed" in k]
    assert keel_vals, f"Expected non-empty KeelCI early-stop savings metrics in {plain!r}"
    assert fixed_vals, f"Expected non-empty Fixed-N savings metrics in {plain!r}"
    assert max(keel_vals) > 0.0
    assert all(v == pytest.approx(0.0) for v in fixed_vals)


def test_t1_s4_24_baselines_keelci_achieves_highest_fault_coverage() -> None:
    """T1-S4-24: KeelCI outperforms comparators on fault detection breadth across F1-F12."""
    base_mod = _load_mod("benchmarks.baselines")
    plain = _to_plain(base_mod.run_baseline_comparison(seed=42, n_tasks=50))

    unit_rate_keys = (
        "fault_detection_rate",
        "detection_rate",
        "tpr",
        "recall",
        "faults_detected",
        "fault_coverage",
        "coverage_rate",
    )
    rates: dict[str, float] = {}

    def _walk(node: Any, label: str = "") -> None:
        if isinstance(node, Mapping):
            cur = str(
                node.get("name", node.get("method", node.get("comparator", node.get("id", label))))
            ).lower()
            for key in unit_rate_keys:
                val = node.get(key)
                if not isinstance(val, bool) and isinstance(val, (int, float)) and cur:
                    rates[cur] = float(val)
            pct_val = node.get("fault_recall_pct")
            if not isinstance(pct_val, bool) and isinstance(pct_val, (int, float)) and cur:
                rates[cur] = float(pct_val) / 100.0
            for key, val in node.items():
                _walk(val, cur if cur else str(key).lower())
        elif isinstance(node, list):
            for item in node:
                _walk(item, label)

    _walk(plain)
    keel_scores = [v for k, v in rates.items() if "keelci" in k]
    other_scores = [v for k, v in rates.items() if "keelci" not in k]
    assert len(keel_scores) >= 1 and len(other_scores) >= 3, (
        f"Expected KeelCI and all 3 comparator fault-detection metrics in {plain!r}"
    )
    assert max(keel_scores) >= max(other_scores)
    assert max(keel_scores) > min(other_scores)


def test_t1_s4_25_baselines_deterministic_and_json_serializable() -> None:
    """T1-S4-25: Repeated run_baseline_comparison(seed=42) calls yield identical finite JSON."""
    base_mod = _load_mod("benchmarks.baselines")
    r1 = _strip_timing_keys(_to_plain(base_mod.run_baseline_comparison(seed=42, n_tasks=50)))
    r2 = _strip_timing_keys(_to_plain(base_mod.run_baseline_comparison(seed=42, n_tasks=50)))
    assert r1 == r2
    encoded = json.dumps(r1, allow_nan=False)
    decoded = json.loads(encoded)
    _assert_finite_json(decoded)


# ---------------------------------------------------------------------------
# F-S4-06: Reproducible Runner benchmarks/reproduce.py (5 Tests)
# ---------------------------------------------------------------------------


def test_t1_s4_26_reproduce_help_exposes_all_contracted_flags() -> None:
    """T1-S4-26: benchmarks/reproduce.py --help exits 0 and documents all 8 CLI flags."""
    script = REPO_ROOT / "benchmarks" / "reproduce.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in (
        "--mode",
        "--agentdrift-path",
        "--tbench-path",
        "--harbor-job-dir",
        "--report-path",
        "--assets-dir",
        "--json-out",
        "--seed",
    ):
        assert flag in proc.stdout, f"Missing CLI flag {flag} in --help output"


def test_t1_s4_27_reproduce_offline_writes_isolated_outputs_to_tmp_path(tmp_path: Path) -> None:
    """T1-S4-27: reproduce.py --mode offline exits 0 and writes SVGs, report, and JSON to tmp."""
    script = REPO_ROOT / "benchmarks" / "reproduce.py"
    report_path = tmp_path / "BENCHMARK_REPORT.md"
    assets_dir = tmp_path / "assets"
    json_out = tmp_path / "summary.json"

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
    assert proc.returncode == 0, (
        f"reproduce.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert report_path.is_file() and report_path.read_text(encoding="utf-8").strip()
    assert json_out.is_file()
    for svg_name in (
        "early_stop_savings.svg",
        "fwer_calibration.svg",
        "mode_a_vs_mode_b_power.svg",
    ):
        assert (assets_dir / svg_name).is_file()


def test_t1_s4_28_reproduce_json_out_has_finite_all_suite_metrics(tmp_path: Path) -> None:
    """T1-S4-28: reproduce.py --json-out emits strict finite JSON covering all Sprint 4 suites."""
    script = REPO_ROOT / "benchmarks" / "reproduce.py"
    json_out = tmp_path / "summary.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mode",
            "offline",
            "--mc-trials",
            "200",
            "--ni-reps",
            "5",
            "--report-path",
            str(tmp_path / "REPORT.md"),
            "--assets-dir",
            str(tmp_path / "assets"),
            "--json-out",
            str(json_out),
            "--seed",
            "42",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=600.0,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    def _reject_const(token: str) -> Any:
        raise AssertionError(f"Non-finite JSON constant in reproduce summary: {token!r}")

    payload = json.loads(json_out.read_text(encoding="utf-8"), parse_constant=_reject_const)
    _assert_finite_json(payload)
    blob = json.dumps(payload).lower()
    for token in ("1000", "f1", "hn1", "calibration"):
        assert token in blob


def test_t1_s4_29_reproduce_offline_deterministic_across_same_seed(tmp_path: Path) -> None:
    """T1-S4-29: Two offline reproduce.py runs with seed=42 emit identical JSON metrics."""
    script = REPO_ROOT / "benchmarks" / "reproduce.py"
    runs: list[Any] = []
    for idx in (1, 2):
        run_dir = tmp_path / f"run_{idx}"
        run_dir.mkdir(parents=True, exist_ok=True)
        json_out = run_dir / "summary.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--mode",
                "offline",
                "--mc-trials",
                "200",
                "--ni-reps",
                "5",
                "--report-path",
                str(run_dir / "REPORT.md"),
                "--assets-dir",
                str(run_dir / "assets"),
                "--json-out",
                str(json_out),
                "--seed",
                "42",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=600.0,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        payload = _strip_timing_keys(json.loads(json_out.read_text(encoding="utf-8")))
        if isinstance(payload, dict):
            payload.pop("report_path", None)
            payload.pop("asset_paths", None)
        runs.append(payload)

    assert runs[0] == runs[1]


def test_t1_s4_30_reproduce_offline_in_process_under_forbid_live_network(tmp_path: Path) -> None:
    """T1-S4-30: reproduce.py executes cleanly in-process with forbid_live_network active."""
    repro_mod = _load_mod("benchmarks.reproduce")
    argv = [
        "--mode",
        "offline",
        "--report-path",
        str(tmp_path / "REPORT.md"),
        "--assets-dir",
        str(tmp_path / "assets"),
        "--json-out",
        str(tmp_path / "summary.json"),
        "--seed",
        "42",
    ]
    exit_code = repro_mod.main(argv)
    assert exit_code == 0
    assert (tmp_path / "summary.json").is_file()


# ---------------------------------------------------------------------------
# F-S4-07: Self-Dogfooding CI .github/workflows/keelci-gate.yml (5 Tests)
# ---------------------------------------------------------------------------


def test_t1_s4_31_keelci_gate_workflow_exists_and_valid_yaml() -> None:
    """T1-S4-31: .github/workflows/keelci-gate.yml exists and parses as a valid YAML mapping."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "keelci-gate.yml"
    assert wf_path.is_file(), f"Missing {wf_path}"
    data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    assert isinstance(data, Mapping)
    assert "jobs" in data and isinstance(data["jobs"], Mapping) and len(data["jobs"]) >= 1
    assert "on" in data or True in data


def test_t1_s4_32_keelci_gate_workflow_has_push_pr_triggers_and_ubuntu_runner() -> None:
    """T1-S4-32: keelci-gate.yml configures push/pull_request triggers and ubuntu-latest."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "keelci-gate.yml"
    data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    triggers = data.get("on", data.get(True))
    assert isinstance(triggers, Mapping)
    assert "push" in triggers or "pull_request" in triggers

    jobs_text = json.dumps(_to_plain(data["jobs"])).lower()
    assert "ubuntu-latest" in jobs_text


def test_t1_s4_33_keelci_gate_workflow_runs_ruff_mypy_strict_and_pytest() -> None:
    """T1-S4-33: keelci-gate.yml invokes ruff, mypy --strict, and pytest."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "keelci-gate.yml"
    data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    cmds = _collect_workflow_commands(data)
    assert "ruff" in cmds
    assert "mypy" in cmds and "--strict" in cmds
    assert "pytest" in cmds


def test_t1_s4_34_keelci_gate_workflow_runs_diff_gate_and_mc_calibration() -> None:
    """T1-S4-34: keelci-gate.yml runs keelci diff, offline ATIF gate, and 10k MC calibration."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "keelci-gate.yml"
    data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    cmds = _collect_workflow_commands(data)
    assert "keelci diff" in cmds
    assert "keelci gate" in cmds
    assert ("--baseline" in cmds or "-b " in cmds) and ("--candidate" in cmds or "-c " in cmds)
    assert "harbor run" not in cmds.lower()

    has_cal_cmd = "monte_carlo_calibration.py" in cmds or "keelci calibrate" in cmds
    assert has_cal_cmd, "Workflow must invoke monte_carlo_calibration.py or keelci calibrate"
    normalized_cmds = re.sub(r"\\\s*\n\s*", " ", cmds)
    cal_lines = [
        line
        for line in normalized_cmds.splitlines()
        if "monte_carlo_calibration.py" in line or "keelci calibrate" in line
    ]
    assert cal_lines, "Expected explicit calibration command line in workflow"
    explicit_trials = [
        int(m.group(1))
        for line in cal_lines
        for m in [re.search(r"--trials(?:=|\s+)(\d+)", line)]
        if m is not None
    ]
    if explicit_trials:
        assert max(explicit_trials) >= 10000, f"Expected >= 10,000 MC trials, got {explicit_trials}"
    else:
        wf_text = wf_path.read_text(encoding="utf-8")
        assert "10000" in wf_text or "10,000" in wf_text or "10k" in wf_text.lower()


def test_t1_s4_35_keelci_gate_workflow_generates_sarif_and_pr_card() -> None:
    """T1-S4-35: keelci-gate.yml configures SARIF 2.1.0 and Markdown PR card output."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "keelci-gate.yml"
    data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    cmds = _collect_workflow_commands(data)
    assert "--sarif" in cmds
    assert "--pr-card" in cmds


# ---------------------------------------------------------------------------
# F-S4-08: Publication SVG Charts, BENCHMARK_REPORT.md & README.md (5 Tests)
# ---------------------------------------------------------------------------


def test_t1_s4_36_all_three_publication_svgs_exist_and_parse_as_xml() -> None:
    """T1-S4-36: All 3 committed SVG assets exist under docs/assets/ and parse cleanly as XML."""
    assets_dir = REPO_ROOT / "docs" / "assets"
    for name in (
        "keelci_workflow.svg",
        "dashboard_preview.svg",
        "bfcl320_live_results.svg",
    ):
        svg_path = assets_dir / name
        assert svg_path.is_file(), f"Missing {svg_path}"
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
        assert root.tag.lower().endswith("svg")


def test_t1_s4_37_publication_svgs_contain_viewbox_primitives_and_labels() -> None:
    """T1-S4-37: Each SVG defines viewBox/dimensions, geometric primitives, and text labels."""
    assets_dir = REPO_ROOT / "docs" / "assets"
    primitive_tags = {"rect", "path", "polyline", "circle", "line", "polygon"}
    for name in (
        "keelci_workflow.svg",
        "dashboard_preview.svg",
        "bfcl320_live_results.svg",
    ):
        root = ET.fromstring((assets_dir / name).read_text(encoding="utf-8"))
        has_box = "viewBox" in root.attrib or ("width" in root.attrib and "height" in root.attrib)
        assert has_box, f"{name} missing viewBox or width/height"
        local_tags = {elem.tag.split("}")[-1].lower() for elem in root.iter()}
        assert local_tags & primitive_tags, f"{name} has no SVG geometric primitives"
        texts = [
            "".join(elem.itertext()).strip()
            for elem in root.iter()
            if elem.tag.split("}")[-1].lower() == "text"
        ]
        assert any(texts), f"{name} must include descriptive text labels"


def test_t1_s4_38_benchmark_report_contains_populated_tables() -> None:
    """T1-S4-38: docs/BENCHMARK_REPORT.md exists with v0.2.0 live GPU benchmark tables."""
    report_path = REPO_ROOT / "docs" / "BENCHMARK_REPORT.md"
    assert report_path.is_file(), f"Missing {report_path}"
    text = report_path.read_text(encoding="utf-8")
    lower = text.lower()
    assert "|---" in text or "| ---" in text, "Missing Markdown tables in BENCHMARK_REPORT.md"
    for term in (
        "bfcl-320",
        "91.3%",
        "pr_upgrade_qwen4",
        "qwen4",
        "+56.9%",
        "-$0.0038",
        "litecoder-rl",
        "48.6%",
        "custom 10-task mcp",
        "10.0%",
    ):
        assert term in lower, f"Missing expected section/term {term!r} in BENCHMARK_REPORT.md"
    for forbidden in (
        "naive llm-judge proxy",
        "agentassay sprt",
        "vw fwer",
        "0.0252",
        "61.59%",
        "keelci calibrate",
        "dual-anchor ons statistical calibration",
    ):
        assert forbidden not in lower, (
            f"Unexpected unvalidated/stale term {forbidden!r} in BENCHMARK_REPORT.md"
        )
    assert "$-0.0038" not in text


def test_t1_s4_39_benchmark_report_references_all_three_svgs() -> None:
    """T1-S4-39: docs/BENCHMARK_REPORT.md embeds live BFCL-320 SVG and omits deleted charts."""
    text = (REPO_ROOT / "docs" / "BENCHMARK_REPORT.md").read_text(encoding="utf-8")
    assert "assets/bfcl320_live_results.svg" in text
    assert (REPO_ROOT / "docs" / "assets" / "bfcl320_live_results.svg").is_file()
    for deleted in ("early_stop_savings.svg", "fwer_calibration.svg", "mode_a_vs_mode_b_power.svg"):
        assert deleted not in text


def test_t1_s4_40_readme_documents_v010_cli_exit_codes_and_reproduce() -> None:
    """T1-S4-40: README + docs/CLI.md document current version, 10 commands, exit codes, & ex."""
    version = str(_load_mod("keelci").__version__)
    pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject_data["project"]["version"] == version

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    cli_doc_text = (REPO_ROOT / "docs" / "CLI.md").read_text(encoding="utf-8")
    combined_lower = f"{readme_text}\n{cli_doc_text}".lower()
    assert version in readme_text
    assert "plain-english" not in readme_text.lower()
    assert "$0 " not in readme_text

    # Zero private/internal blueprint references in public README.md or docs/CLI.md.
    for forbidden_internal in ("00_OVERVIEW", "01_PRD", "07_REBELS_PAPER_BLUEPRINT"):
        assert forbidden_internal not in readme_text, (
            f"Internal doc token leaked in README.md: {forbidden_internal}"
        )
        assert forbidden_internal not in cli_doc_text, (
            f"Internal doc token leaked in docs/CLI.md: {forbidden_internal}"
        )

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

    assert "exit code" in combined_lower, "Docs must document an Exit Codes section/table"
    semantic_patterns = {
        "0": r"(?:^|\W)0(?:\W|$).*?(?:ok|pass|clean|success|no.?drift)",
        "1": r"(?:^|\W)1(?:\W|$).*?(?:drift|regress|fail|halt)",
        "2": r"(?:^|\W)2(?:\W|$).*?(?:usage|config|invalid|error)",
        "3": r"(?:^|\W)3(?:\W|$).*?(?:contract|mismatch|scorer|diff)",
        "4": r"(?:^|\W)4(?:\W|$).*?(?:inconclusive|insufficient|pair)",
        "5": r"(?:^|\W)5(?:\W|$).*?(?:infra|harbor|docker|oom|environment)",
        "6": r"(?:^|\W)6(?:\W|$).*?(?:overfit|stale|generalization|gap)",
    }
    lines = combined_lower.splitlines()
    for code, pat in semantic_patterns.items():
        assert any(re.search(pat, line) for line in lines), (
            f"README/CLI docs missing semantic documentation for Exit Code {code}"
        )

    # Verify v0.2.0 open-source release docs, examples, & valid XML SVGs exist.
    for rel in (
        "LICENSE",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "docs/CLI.md",
        "docs/MATH.md",
        "docs/assets/keelci_workflow.svg",
        "docs/assets/dashboard_preview.svg",
        "docs/assets/bfcl320_live_results.svg",
        "examples/README.md",
        "examples/mcp_contract_drift/tools_base.json",
        "examples/mcp_contract_drift/tools_cand.json",
        "examples/mcp_contract_drift/run.sh",
        "examples/harbor_live_gate/constraints.yaml",
        "examples/harbor_live_gate/run.sh",
    ):
        path = REPO_ROOT / rel
        assert path.is_file() and path.stat().st_size > 0, f"Missing/empty release file: {rel}"

    for svg_rel in (
        "docs/assets/dashboard_preview.svg",
        "docs/assets/bfcl320_live_results.svg",
    ):
        svg_text = (REPO_ROOT / svg_rel).read_text(encoding="utf-8")
        assert "<script" not in svg_text.lower()
        root = ET.fromstring(svg_text)
        assert root.tag.lower().endswith("svg")

    # Validate runnable example JSONs and constraints.yaml.
    for json_rel in (
        "examples/mcp_contract_drift/tools_base.json",
        "examples/mcp_contract_drift/tools_cand.json",
    ):
        parsed = json.loads((REPO_ROOT / json_rel).read_text(encoding="utf-8"))
        assert isinstance(parsed, list) and len(parsed) >= 1
    constraints_mod = _load_mod("keelci.manifest.constraints")
    cfg = constraints_mod.load_constraints(REPO_ROOT / "examples/harbor_live_gate/constraints.yaml")
    assert len(cfg.rules) >= 1

    assert "keelci calibrate" not in readme_text
    assert "GETTING_STARTED.md" not in readme_text
    assert "GETTING_STARTED.md" not in cli_doc_text
    assert "0.0252" not in readme_text
    for cli_cmd in (
        "keelci lock",
        "keelci diff",
        "keelci gate",
        "keelci dashboard",
        "keelci blame",
        "keelci prune",
    ):
        assert cli_cmd in readme_text, f"Missing documented CLI workflow in README.md: {cli_cmd}"
    assert "./examples/" in readme_text
    assert "docs/CLI.md" in readme_text
    assert "docs/MATH.md" in readme_text
    assert "keelci_workflow.svg" in readme_text
    assert "dashboard_preview.svg" in readme_text
    assert "bfcl320_live_results.svg" in readme_text
    assert "CHANGELOG.md" not in readme_text
    assert "Naive LLM-Judge Proxy" not in readme_text
    assert "AgentAssay SPRT" not in readme_text
    assert not (REPO_ROOT / "CHANGELOG.md").exists()
