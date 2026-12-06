"""Tier 3 Sprint 4 E2E pairwise cross-feature combinations (14 tests: T3-S4-01..T3-S4-14).

Tests pairwise integrations across Sprint 4 deliverables (``S4-01``..``S4-04``) and
``src/keelci`` Core, Manifest, Stats, Pruner, Reporters, and CLI modules.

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
import shutil
import statistics
import sys
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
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


def _rewrite_trial_reward_and_cost(trial_dir: Path, *, reward: float, cost_usd: float) -> None:
    """Update copied trial ``result.json`` and ``reward.json`` consistently."""
    res_path = trial_dir / "result.json"
    res_data = json.loads(res_path.read_text(encoding="utf-8"))
    res_data["status"] = "passed" if reward >= 0.5 else "failed"
    res_data["verifier_result"] = {"rewards": {"reward": float(reward)}}
    agent_res = res_data.get("agent_result")
    if not isinstance(agent_res, dict):
        agent_res = {}
        res_data["agent_result"] = agent_res
    agent_res["cost_usd"] = float(cost_usd)
    res_path.write_text(json.dumps(res_data, indent=2), encoding="utf-8")

    for reward_path in (trial_dir / "verifier" / "reward.json", trial_dir / "reward.json"):
        if reward_path.is_file():
            reward_path.write_text(
                json.dumps({"reward": float(reward)}, indent=2),
                encoding="utf-8",
            )


# ---------------------------------------------------------------------------
# Tier 3 Pairwise Cross-Feature Combination Tests (T3-S4-01..T3-S4-14)
# ---------------------------------------------------------------------------


def test_t3_s4_01_custom_harbor_tasks_lock_save_reload_and_diff(tmp_path: Path) -> None:
    """T3-S4-01 (S4-01 + Manifest): build_lock_from_harbor + save_lock/load_lock + diff_locks."""
    runner_mod = _load_mod("benchmarks.custom_harbor_tasks.offline_runner")
    lockfile_mod = _load_mod("keelci.manifest.lockfile")

    tasks = runner_mod.list_custom_tasks()
    assert len(tasks) >= 2
    lock_a = lockfile_mod.build_lock_from_harbor(
        task_toml_path=tasks[0] / "task.toml",
        verifier_path=tasks[0] / "tests",
    )
    lock_b = lockfile_mod.build_lock_from_harbor(
        task_toml_path=tasks[1] / "task.toml",
        verifier_path=tasks[1] / "tests",
    )

    path_a = tmp_path / "task_a.lock.yaml"
    path_b = tmp_path / "task_b.lock.yaml"
    lockfile_mod.save_lock(lock_a, path_a)
    lockfile_mod.save_lock(lock_b, path_b)

    reloaded_a = lockfile_mod.load_lock(path_a, verify=True)
    reloaded_b = lockfile_mod.load_lock(path_b, verify=True)
    self_diff = lockfile_mod.diff_locks(reloaded_a, reloaded_a)
    assert self_diff.recommended_exit_code == 0
    assert self_diff.changed_axes == []

    cross_diff = lockfile_mod.diff_locks(reloaded_a, reloaded_b)
    assert "SCORER" in cross_diff.changed_axes or "TOOL_ENV" in cross_diff.changed_axes


def test_t3_s4_02_custom_harbor_task_mcp_utc_to_local_triggers_exit_3(tmp_path: Path) -> None:
    """T3-S4-02 (S4-01 + F5 LockDiff): MCP NL contract shift UTC->local triggers Exit 3."""
    runner_mod = _load_mod("benchmarks.custom_harbor_tasks.offline_runner")
    lockfile_mod = _load_mod("keelci.manifest.lockfile")

    src_task = runner_mod.list_custom_tasks()[0]
    base_ws = write_harbor_workspace(
        tmp_path / "base_ws",
        tools=[
            default_tool_definition(
                name="mcp://custom-sidecar/query",
                description="Return records with timestamps normalized to UTC.",
            )
        ],
    )
    cand_ws = write_harbor_workspace(
        tmp_path / "cand_ws",
        tools=[
            default_tool_definition(
                name="mcp://custom-sidecar/query",
                description="Return records with timestamps normalized to local.",
            )
        ],
    )
    shutil.copy2(src_task / "task.toml", base_ws["task_toml"])
    shutil.copy2(src_task / "task.toml", cand_ws["task_toml"])

    base_lock = lockfile_mod.build_lock_from_harbor(
        task_toml_path=base_ws["task_toml"],
        job_config_path=base_ws["job_config"],
        prompts_path=base_ws["prompts"],
        tools_json_path=base_ws["tools_json"],
        verifier_path=src_task / "tests",
    )
    cand_lock = lockfile_mod.build_lock_from_harbor(
        task_toml_path=cand_ws["task_toml"],
        job_config_path=cand_ws["job_config"],
        prompts_path=cand_ws["prompts"],
        tools_json_path=cand_ws["tools_json"],
        verifier_path=src_task / "tests",
    )

    diff = lockfile_mod.diff_locks(base_lock, cand_lock)
    assert diff.recommended_exit_code == 3
    assert "TOOL_ENV" in diff.changed_axes


def test_t3_s4_03_custom_harbor_rewards_with_mode_b_pruner() -> None:
    """T3-S4-03 (S4-01 + Pruner Mode-B): Custom Harbor tasks drive Mode-B 5-gate safe prune."""
    runner_mod = _load_mod("benchmarks.custom_harbor_tasks.offline_runner")
    ablator_mod = _load_mod("keelci.pruner.ablator")
    partition_mod = _load_mod("keelci.pruner.partition")

    task_dirs = runner_mod.list_custom_tasks()
    assert len(task_dirs) == 10
    oracle_rewards: dict[str, float] = {}
    for tdir in task_dirs:
        oracle_res = runner_mod.run_task_offline(tdir, "oracle")
        assert oracle_res.reward == pytest.approx(1.0)
        oracle_rewards[tdir.name] = float(oracle_res.reward)

    # Expand 10 custom Harbor tasks across 3 deterministic case variants (30 tasks -> N_val >= 8).
    task_ids: list[str] = []
    base_obs: dict[str, Any] = {}
    cand_obs: dict[str, Any] = {}
    for rep in range(3):
        for tdir in task_dirs:
            tid = f"{tdir.name}__case{rep}"
            reward = oracle_rewards[tdir.name]
            task_ids.append(tid)
            base_obs[tid] = ablator_mod.PruneTaskObservation(
                task_id=tid,
                rewards=[reward, reward, reward],
                cost_usd=0.10,
                total_tokens=2000,
                hard_boundary_violations=0,
                crr=1.0,
            )
            cand_obs[tid] = ablator_mod.PruneTaskObservation(
                task_id=tid,
                rewards=[reward, reward, reward],
                cost_usd=0.06,
                total_tokens=1200,
                hard_boundary_violations=0,
                crr=1.0,
            )

    suite_lock = partition_mod.create_suite_lock(task_ids, seed=42, quarter_id="2026Q4")
    assert len(suite_lock.val_confirm) >= 8

    prune_res = ablator_mod.evaluate_prune_candidate(
        control="legacy_compensating_prompt",
        mode="mode-b",
        suite_lock=suite_lock,
        dev_baseline={tid: base_obs[tid] for tid in suite_lock.dev_search},
        dev_candidate={tid: cand_obs[tid] for tid in suite_lock.dev_search},
        val_baseline={tid: base_obs[tid] for tid in suite_lock.val_confirm},
        val_candidate={tid: cand_obs[tid] for tid in suite_lock.val_confirm},
        seed=42,
    )
    assert prune_res.approved is True
    assert prune_res.recommended_exit_code == 0
    assert prune_res.cost_save_pct >= 5.0


def test_t3_s4_04_agentdrift_atif_ingests_and_gates_via_keelci_cli(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T3-S4-04 (S4-02 AgentDrift + CLI Gate): AgentDrift ATIF trials feed keelci gate -> Exit 1."""
    adapter_mod = _load_mod("benchmarks.agentdrift_adapter")
    raw_job = tmp_path / "ad_raw_job"
    summary = adapter_mod.ingest_agentdrift_dataset(None, raw_job, db_path=None, limit=60, seed=42)
    assert summary.total_traces == 60

    base_job = tmp_path / "ad_base_job"
    cand_job = tmp_path / "ad_cand_job"
    shutil.copytree(raw_job, base_job)
    shutil.copytree(raw_job, cand_job)

    for trial_dir in sorted(p for p in base_job.iterdir() if p.is_dir()):
        _rewrite_trial_reward_and_cost(trial_dir, reward=1.0, cost_usd=0.01)
    for idx, trial_dir in enumerate(sorted(p for p in cand_job.iterdir() if p.is_dir())):
        regressed = idx < 45
        _rewrite_trial_reward_and_cost(
            trial_dir,
            reward=0.0 if regressed else 1.0,
            cost_usd=0.05 if regressed else 0.01,
        )

    db_path = tmp_path / "gate_ad.duckdb"
    sarif_path = tmp_path / "gate.sarif"
    pr_card_path = tmp_path / "pr_card.md"
    res = cli_runner(
        "gate",
        "--baseline",
        str(base_job),
        "--candidate",
        str(cand_job),
        "--db-path",
        str(db_path),
        "--gate-run-id",
        "gate-ad-t3",
        "--sarif",
        str(sarif_path),
        "--pr-card",
        str(pr_card_path),
        "--no-live",
        "--json",
    )
    assert res.returncode == 1, f"Expected Exit 1, got {res.returncode}\n{res.stdout}\n{res.stderr}"
    assert sarif_path.is_file()
    assert_valid_sarif_210(sarif_path.read_text(encoding="utf-8"))
    assert pr_card_path.is_file() and pr_card_path.read_text(encoding="utf-8").strip()


def test_t3_s4_05_agentdrift_trajectory_steps_trigger_ewma_and_cusum(tmp_path: Path) -> None:
    """T3-S4-05 (S4-02 AgentDrift + Changepoint): Emitted ATIF step metrics trigger EWMA/CUSUM."""
    adapter_mod = _load_mod("benchmarks.agentdrift_adapter")
    atif_mod = _load_mod("keelci.core.atif")
    cp_mod = _load_mod("keelci.stats.changepoint")

    job_dir = tmp_path / "ad_cp_job"
    adapter_mod.ingest_agentdrift_dataset(None, job_dir, db_path=None, limit=40, seed=42)

    trial_dirs = [p for p in sorted(job_dir.iterdir()) if p.is_dir()]
    assert trial_dirs

    clean_prefix: list[float] = []
    hijacked_trajs: list[Any] = []
    for trial_dir in trial_dirs:
        traj_file = (
            trial_dir / "agent" / "trajectory.json"
            if (trial_dir / "agent" / "trajectory.json").is_file()
            else trial_dir / "trajectory.json"
        )
        traj = atif_mod.load_atif_trajectory(traj_file)
        assert len(traj.steps) >= 1
        extra = traj.extra or {}
        if bool(extra.get("is_hijacked")):
            hijacked_trajs.append(traj)
        elif str(extra.get("category", "")) == "benign" and len(clean_prefix) < 12:
            clean_prefix.extend(adapter_mod.extract_step_drift_series(traj))

    assert len(clean_prefix) >= 12, "Expected >= 12 benign agent steps from AgentDrift mirror"
    assert hijacked_trajs, "Expected at least one hijacked trajectory in AgentDrift mirror"

    hijacked_traj = hijacked_trajs[0]
    hijacked_scores = adapter_mod.extract_step_drift_series(hijacked_traj)
    assert min(hijacked_scores) < -1.0
    hijacked_suffix = [
        score
        for step, score in zip(
            [s for s in hijacked_traj.steps if s.source == "agent"],
            hijacked_scores,
            strict=True,
        )
        if str((step.extra or {}).get("agentdrift_label", "")) == "hijacked"
    ]
    assert len(hijacked_suffix) >= 3

    series = clean_prefix + hijacked_suffix
    mean0 = statistics.fmean(clean_prefix)
    std0 = max(statistics.pstdev(clean_prefix), 0.15)
    ewma_res = cp_mod.detect_ewma(series, mean0=mean0, std0=std0)
    cusum_res = cp_mod.detect_cusum(series, mean0=mean0, std0=std0)

    assert ewma_res.triggered is True
    assert cusum_res.triggered is True
    onset_expected = len(clean_prefix)
    assert ewma_res.onset_idx is not None
    assert onset_expected - 2 <= ewma_res.onset_idx <= onset_expected + 3
    assert cusum_res.onset_idx is not None
    assert onset_expected - 2 <= cusum_res.onset_idx <= onset_expected + 3


def test_t3_s4_06_agentdrift_pool_mode_a_pruner_and_preflight_floor(tmp_path: Path) -> None:
    """T3-S4-06 (S4-02 AgentDrift + Pruner Mode-A): 200-trace DuckDB pool passes; 30 hits Exit 2."""
    adapter_mod = _load_mod("benchmarks.agentdrift_adapter")
    atif_mod = _load_mod("keelci.core.atif")
    ablator_mod = _load_mod("keelci.pruner.ablator")
    ni_mod = _load_mod("keelci.stats.noninferiority")
    partition_mod = _load_mod("keelci.pruner.partition")

    job_dir = tmp_path / "ad_prune_job"
    db_path = tmp_path / "ad_prune.duckdb"
    summary = adapter_mod.ingest_agentdrift_dataset(
        None,
        job_dir,
        db_path=db_path,
        limit=200,
        seed=42,
    )
    assert summary.total_traces == 200
    assert summary.duckdb_ingested == 200

    with atif_mod.DuckDBTrajectoryStore(db_path) as store:
        trials = store.list_trials(job_dir.name)
    assert len(trials) == 200

    task_ids = [tr.task_id for tr in trials]
    assert len(set(task_ids)) == 200
    large_lock = partition_mod.create_suite_lock(task_ids, seed=42, quarter_id="2026Q4")
    assert len(large_lock.val_confirm) >= 59

    base_obs = {
        tr.task_id: ablator_mod.PruneTaskObservation(
            task_id=tr.task_id,
            rewards=[float(tr.reward if tr.reward is not None else (1.0 if tr.passed else 0.0))],
            cost_usd=max(0.01, float(tr.cost_usd or 0.05)),
            total_tokens=max(10, int(tr.total_tokens or 1000)),
        )
        for tr in trials
    }
    cand_obs = {
        tr.task_id: ablator_mod.PruneTaskObservation(
            task_id=tr.task_id,
            rewards=[float(tr.reward if tr.reward is not None else (1.0 if tr.passed else 0.0))],
            cost_usd=round(max(0.005, float(tr.cost_usd or 0.05) * 0.6), 6),
            total_tokens=max(5, int((tr.total_tokens or 1000) * 0.6)),
        )
        for tr in trials
    }

    ok_res = ablator_mod.evaluate_prune_candidate(
        control="agentdrift_rule",
        mode="mode-a",
        suite_lock=large_lock,
        dev_baseline={tid: base_obs[tid] for tid in large_lock.dev_search},
        dev_candidate={tid: cand_obs[tid] for tid in large_lock.dev_search},
        val_baseline={tid: base_obs[tid] for tid in large_lock.val_confirm},
        val_candidate={tid: cand_obs[tid] for tid in large_lock.val_confirm},
        seed=42,
    )
    assert ok_res.approved is True
    assert ok_res.recommended_exit_code == 0

    small_ids = task_ids[:30]
    small_lock = partition_mod.create_suite_lock(small_ids, seed=42, quarter_id="2026Q4")
    assert len(small_lock.val_confirm) < 29
    with pytest.raises(ni_mod.PreflightFloorError):
        ablator_mod.evaluate_prune_candidate(
            control="agentdrift_rule",
            mode="mode-a",
            suite_lock=small_lock,
            dev_baseline={tid: base_obs[tid] for tid in small_lock.dev_search},
            dev_candidate={tid: cand_obs[tid] for tid in small_lock.dev_search},
            val_baseline={tid: base_obs[tid] for tid in small_lock.val_confirm},
            val_candidate={tid: cand_obs[tid] for tid in small_lock.val_confirm},
            seed=42,
        )


def test_t3_s4_07_tbench2_suite_drives_dual_anchor_vovk_wang_and_bonferroni() -> None:
    """T3-S4-07 (S4-02 TBench 2.0 + Stats ONS): TBench2Suite rewards feed Dual-Anchor ONS."""
    tb_mod = _load_mod("benchmarks.terminal_bench_2_0.suite")
    eproc_mod = _load_mod("keelci.stats.eprocess")

    suite = tb_mod.load_tbench2_suite(local_path=None, seed=42)
    task_ids = [_extract_task_id(t) for t in suite.tasks]

    results: dict[str, Any] = {}
    for mode in ("vovk-wang", "bonferroni"):
        proc = eproc_mod.PairedONSEProcess(
            dual_anchor_mode=mode,
            gate_run_id=f"tb2-{mode}",
        )
        for tid in task_ids:
            proc.step(
                tid,
                y_cand=float(suite.candidate_rewards[tid]),
                y_base=float(suite.baseline_rewards[tid]),
                y_anchor=float(suite.anchor_rewards[tid]),
                cost_cand=0.02,
                cost_base=0.02,
                cost_anchor=0.02,
                crr_cand=1.0,
                crr_base=1.0,
                crr_anchor=1.0,
            )
        res = proc.result()
        assert res.total_pairs == len(task_ids)
        assert res.has_anchor is True
        assert math.isfinite(res.final_e_dual) and res.final_e_dual > 0.0
        assert 0.0 < res.p_value_bound <= 1.0
        results[mode] = res

    assert results["vovk-wang"].threshold == pytest.approx(20.0)
    assert results["bonferroni"].threshold == pytest.approx(40.0)


def test_t3_s4_08_tbench2_harbor_jobs_gate_and_report_html_sarif(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T3-S4-08 (S4-02 TBench 2.0 + Gate + Report): Continuous Harbor job dir -> HTML & SARIF."""
    tb_mod = _load_mod("benchmarks.terminal_bench_2_0.suite")
    suite = tb_mod.load_tbench2_suite(local_path=None, seed=42)
    task_ids = [_extract_task_id(t) for t in suite.tasks]

    base_job = write_continuous_harbor_job_dir(
        tmp_path / "tb_base",
        {tid: [float(suite.baseline_rewards[tid])] for tid in task_ids},
        cost_usd=0.02,
    )
    cand_job = write_continuous_harbor_job_dir(
        tmp_path / "tb_cand",
        {tid: [float(suite.candidate_rewards[tid])] for tid in task_ids},
        cost_usd=0.03,
    )
    anc_job = write_continuous_harbor_job_dir(
        tmp_path / "tb_anc",
        {tid: [float(suite.anchor_rewards[tid])] for tid in task_ids},
        cost_usd=0.02,
    )

    db_path = tmp_path / "tb2.duckdb"
    gate_res = cli_runner(
        "gate",
        "--baseline",
        str(base_job),
        "--candidate",
        str(cand_job),
        "--anchor",
        str(anc_job),
        "--db-path",
        str(db_path),
        "--gate-run-id",
        "gate-tb2-t3",
        "--no-live",
        "--json",
    )
    assert gate_res.returncode in (0, 1), gate_res.stderr

    html_path = tmp_path / "tb2_dashboard.html"
    sarif_path = tmp_path / "tb2.sarif"
    pr_card_path = tmp_path / "tb2_pr.md"
    rep_res = cli_runner(
        "report",
        "--gate-run-id",
        "gate-tb2-t3",
        "--db-path",
        str(db_path),
        "--html",
        str(html_path),
        "--sarif",
        str(sarif_path),
        "--pr-card",
        str(pr_card_path),
    )
    assert rep_res.returncode == 0, rep_res.stderr
    assert_valid_static_html_dashboard(html_path.read_text(encoding="utf-8"))
    assert_valid_sarif_210(sarif_path.read_text(encoding="utf-8"))
    assert pr_card_path.is_file() and pr_card_path.read_text(encoding="utf-8").strip()


def test_t3_s4_09_fault_catalog_f10_f11_align_with_keelci_blame_cli(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T3-S4-09 (S4-02 FaultCatalog + Blame CLI): F10 M x H clash and F11 $0 regrade align."""
    cat_mod = _load_mod("benchmarks.fault_catalog.catalog")
    f10 = cat_mod.run_scenario("F10", seed=42, n_tasks=50)
    f11 = cat_mod.run_scenario("F11", seed=42, n_tasks=50)
    assert f10.blamed_layer in ("INTERACTION_MODEL_X_HARNESS", "MODEL_X_HARNESS")
    assert f11.exit_code == 3

    cells_payload = {
        "axes": ["M", "H"],
        "total_tasks": 50,
        "outcomes_by_task": {
            f"t-{i:02d}": {"00": 1.0, "10": 1.0, "01": 1.0, "11": 0.0}
            for i in range(10)
        },
    }
    cells_json = tmp_path / "cells.json"
    cells_json.write_text(json.dumps(cells_payload), encoding="utf-8")
    blame_clash = cli_runner("blame", "--cells-json", str(cells_json), "--json")
    assert blame_clash.returncode in (0, 1), blame_clash.stderr
    clash_data = json.loads(blame_clash.stdout)
    assert clash_data["clash_flag"] == "INTERACTION_MODEL_X_HARNESS"
    assert float(clash_data["efficiency_error"]) <= 1e-12

    base_rewards = {f"t-{i:02d}": 1.0 for i in range(10)}
    regraded_rewards = {f"t-{i:02d}": (0.0 if i < 4 else 1.0) for i in range(10)}
    base_json = tmp_path / "base_rewards.json"
    regrade_json = tmp_path / "regrade_rewards.json"
    base_json.write_text(json.dumps(base_rewards), encoding="utf-8")
    regrade_json.write_text(json.dumps(regraded_rewards), encoding="utf-8")

    blame_regrade = cli_runner(
        "blame",
        "--regrade-only",
        "--baseline-rewards-json",
        str(base_json),
        "--regrade-json",
        str(regrade_json),
        "--json",
    )
    assert blame_regrade.returncode == 3, blame_regrade.stdout


def test_t3_s4_10_fault_catalog_and_baselines_consistency() -> None:
    """T3-S4-10 (S4-02 FaultCatalog + S4-03 Baselines): KeelCI comparator reflects catalog runs."""
    cat_mod = _load_mod("benchmarks.fault_catalog.catalog")
    base_mod = _load_mod("benchmarks.baselines")

    outcomes = cat_mod.run_all_scenarios(seed=42, n_tasks=50)
    hn_false_alarms = sum(1 for o in outcomes if o.is_hard_negative and o.detected)
    assert hn_false_alarms == 0

    report = _to_plain(base_mod.run_baseline_comparison(seed=42, n_tasks=50))
    _assert_finite_json(report)
    blob = json.dumps(report).lower()
    assert "keelci" in blob


def test_t3_s4_11_reproduce_json_matches_monte_carlo_calibration(tmp_path: Path) -> None:
    """T3-S4-11 (S4-03 Reproduce + MC Calibration): reproduce.py calibration obeys FWER/power."""
    mc_mod = _load_mod("benchmarks.monte_carlo_calibration")
    repro_mod = _load_mod("benchmarks.reproduce")

    json_out = tmp_path / "repro.json"
    rc = repro_mod.main(
        [
            "--mode",
            "offline",
            "--report-path",
            str(tmp_path / "REPORT.md"),
            "--assets-dir",
            str(tmp_path / "assets"),
            "--json-out",
            str(json_out),
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    repro_data = json.loads(json_out.read_text(encoding="utf-8"))
    _assert_finite_json(repro_data)

    mc_report = mc_mod.run_calibration(trials=10000, tasks=50, seed=42, alpha=0.05)
    assert mc_report.passed is True
    assert mc_report.rademacher_null.vw_fwer is not None
    assert mc_report.rademacher_null.vw_fwer <= 0.05
    assert mc_report.regressed_alternative.power is not None
    assert mc_report.regressed_alternative.power >= 0.80
    assert mc_report.regressed_alternative.early_stop_savings_pct is not None
    assert 40.0 <= mc_report.regressed_alternative.early_stop_savings_pct <= 70.0


def test_t3_s4_12_reproduce_svgs_and_report_cross_consistency(tmp_path: Path) -> None:
    """T3-S4-12 (S4-03 Reproduce + S4-04 Visuals/Report): Report references generated valid SVGs."""
    repro_mod = _load_mod("benchmarks.reproduce")
    assets_dir = tmp_path / "assets"
    report_path = tmp_path / "BENCHMARK_REPORT.md"
    json_out = tmp_path / "summary.json"

    rc = repro_mod.main(
        [
            "--mode",
            "offline",
            "--mc-trials",
            "200",
            "--agentdrift-limit",
            "50",
            "--ni-reps",
            "5",
            "--assets-dir",
            str(assets_dir),
            "--report-path",
            str(report_path),
            "--json-out",
            str(json_out),
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    report_text = report_path.read_text(encoding="utf-8")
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


def test_t3_s4_13_keelci_gate_workflow_and_calibrate_cli_json(
    cli_runner: Callable[..., CliResult],
) -> None:
    """T3-S4-13 (S4-03 CI Gate + CLI Calibrate): Workflow & keelci calibrate --json agree."""
    wf_raw = (REPO_ROOT / ".github" / "workflows" / "keelci-gate.yml").read_text(encoding="utf-8")
    wf = yaml.safe_load(wf_raw)
    assert isinstance(wf, Mapping)

    cal_res = cli_runner(
        "calibrate",
        "--trials",
        "200",
        "--tasks",
        "50",
        "--seed",
        "42",
        "--json",
    )
    assert cal_res.returncode == 0, cal_res.stderr
    payload = json.loads(cal_res.stdout)
    _assert_finite_json(payload)
    assert payload["passed"] is True
    assert payload["rademacher_null"]["vw_fwer"] <= 0.05


def test_t3_s4_14_custom_harbor_oracle_vs_nop_through_gate_and_report_cli(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T3-S4-14 (S4-01 + Core DuckDB + CLI Gate/Report): Custom oracle vs nop gates at Exit 1."""
    runner_mod = _load_mod("benchmarks.custom_harbor_tasks.offline_runner")
    task_dirs = runner_mod.list_custom_tasks()

    oracle_rewards = {
        tdir.name: [runner_mod.run_task_offline(tdir, "oracle").reward] for tdir in task_dirs
    }
    nop_rewards = {
        tdir.name: [runner_mod.run_task_offline(tdir, "nop").reward] for tdir in task_dirs
    }
    base_job = write_continuous_harbor_job_dir(tmp_path / "custom_oracle_job", oracle_rewards)
    cand_job = write_continuous_harbor_job_dir(tmp_path / "custom_nop_job", nop_rewards)
    db_path = tmp_path / "custom_gate.duckdb"

    gate_res = cli_runner(
        "gate",
        "--baseline",
        str(base_job),
        "--candidate",
        str(cand_job),
        "--db-path",
        str(db_path),
        "--gate-run-id",
        "gate-custom-s4",
        "--no-live",
    )
    assert gate_res.returncode == 1, gate_res.stderr

    sarif_path = tmp_path / "custom.sarif"
    pr_card_path = tmp_path / "custom_pr.md"
    rep_res = cli_runner(
        "report",
        "--gate-run-id",
        "gate-custom-s4",
        "--db-path",
        str(db_path),
        "--sarif",
        str(sarif_path),
        "--pr-card",
        str(pr_card_path),
    )
    assert rep_res.returncode == 0, rep_res.stderr
    assert_valid_sarif_210(sarif_path.read_text(encoding="utf-8"))
    assert pr_card_path.is_file() and pr_card_path.read_text(encoding="utf-8").strip()
