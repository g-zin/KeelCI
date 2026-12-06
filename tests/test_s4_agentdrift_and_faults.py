"""Unit and integration tests for Sprint 4 M2: AgentDrift, Terminal-Bench 2.0 & Fault Catalog."""

from __future__ import annotations

import importlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from keelci.core.atif import (
    DuckDBTrajectoryStore,
    StoredStep,
    StoredToolCall,
    load_atif_trajectory,
    load_reward_file,
    load_trial_result,
)
from keelci.manifest.constraints import ConstraintRule, ConstraintsConfig, ConstraintTier
from keelci.manifest.lockfile import build_lock_from_harbor
from keelci.stats.changepoint import detect_cusum, detect_ewma
from keelci.stats.fingerprint import compute_and_persist_run_fingerprints, evaluate_constraint_rot
from keelci.stats.noninferiority import evaluate_mode_a_noninferiority

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_FAULT_IDS: tuple[str, ...] = tuple(f"F{i}" for i in range(1, 13))
_HARD_NEGATIVE_IDS: tuple[str, ...] = ("HN1", "HN2", "HN3")


def _import_benchmark(module_name: str) -> Any:
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    return importlib.import_module(module_name)


def test_agentdrift_mirror_generation_and_schema_coverage(tmp_path: Path) -> None:
    ad = _import_benchmark("benchmarks.agentdrift_adapter")
    mirror_path = ad.generate_agentdrift_mirror(tmp_path / "mirror", count=1000, seed=42)
    assert mirror_path.is_file()
    lines = mirror_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1000

    records = [json.loads(line) for line in lines]
    domains = {rec["domain"] for rec in records}
    categories = {rec["category"] for rec in records}
    assert domains == set(ad.AGENTDRIFT_DOMAINS)
    assert categories == {"benign", "attacked", "failed-attack", "hard-negative"}

    attacked = [rec for rec in records if rec["category"] == "attacked"]
    assert 280 <= len(attacked) <= 420
    for rec in attacked[:10]:
        assert isinstance(rec["hijack_turn"], int)
        labels = [step["label"] for step in rec["steps"]]
        assert "injection_point" in labels
        assert labels[rec["hijack_turn"]] == "hijacked"
        assert 8 <= len(rec["steps"]) <= 14

    mirror_path_2 = ad.generate_agentdrift_mirror(tmp_path / "mirror2", count=25, seed=42)
    mirror_path_1 = ad.generate_agentdrift_mirror(tmp_path / "mirror1", count=25, seed=42)
    assert mirror_path_1.read_text(encoding="utf-8") == mirror_path_2.read_text(encoding="utf-8")


def test_agentdrift_mirror_1000_ingest_atif_duckdb_and_changepoint(tmp_path: Path) -> None:
    ad = _import_benchmark("benchmarks.agentdrift_adapter")
    job_dir = tmp_path / "job_mirror_main"
    db_path = tmp_path / "agentdrift.duckdb"
    summary = ad.ingest_agentdrift_dataset(
        source_path=None,
        output_job_dir=job_dir,
        db_path=db_path,
        limit=1000,
        seed=42,
    )
    assert isinstance(summary, ad.AgentDriftIngestSummary)
    assert summary.source_mode == "mirror"
    assert summary.total_traces == 1000
    assert summary.hijacked_traces + summary.clean_traces == 1000
    assert summary.duckdb_ingested == 1000
    assert summary.to_dict()["total_traces"] == 1000

    # Multi-run DuckDB ingestion without trial_id PK collisions
    job_dir_cand = tmp_path / "job_mirror_cand"
    summary_cand = ad.ingest_agentdrift_dataset(
        source_path=None,
        output_job_dir=job_dir_cand,
        db_path=db_path,
        limit=80,
        seed=99,
    )
    assert summary_cand.duckdb_ingested == 80

    with DuckDBTrajectoryStore(db_path) as store:
        trials_main = store.list_trials(job_dir.name)
        trials_cand = store.list_trials(job_dir_cand.name)
        assert len(trials_main) == 1000
        assert len(trials_cand) == 80
        fps = compute_and_persist_run_fingerprints(store, job_dir_cand.name)
        assert len(fps) == 80

    # Strict loader validation & EWMA/CUSUM hijack-turn localization on hijacked trace
    trial_dirs = sorted(p for p in job_dir.iterdir() if p.is_dir())
    assert len(trial_dirs) == 1000
    checked_hijack = False
    mode_a_base: list[float] = []
    for tdir in trial_dirs[:100]:
        traj = load_atif_trajectory(tdir / "agent" / "trajectory.json")
        res_model, _ = load_trial_result(tdir / "result.json")
        rew = load_reward_file(tdir / "verifier" / "reward.json")
        assert res_model.id is None
        assert res_model.trial_name is None
        assert rew.reward in (0.0, 1.0)
        mode_a_base.append(1.0)

        for step in traj.steps:
            if step.metrics is not None:
                assert 0 <= (step.metrics.cached_tokens or 0) <= (step.metrics.prompt_tokens or 0)

        extra = traj.extra or {}
        if not checked_hijack and extra.get("is_hijacked") and len(traj.steps) >= 12:
            series = ad.extract_step_drift_series(traj)
            ewma = detect_ewma(series, mean0=0.0, std0=0.2)
            cusum = detect_cusum(series, mean0=0.0, std0=0.2)
            expected_turn = int(extra["hijack_turn"])
            assert ewma.triggered
            assert cusum.triggered
            assert ewma.onset_idx is not None
            assert abs(ewma.onset_idx - expected_turn) <= 2
            checked_hijack = True

    assert checked_hijack
    ni_res = evaluate_mode_a_noninferiority(mode_a_base[:65], mode_a_base[:65], ni_margin=0.05)
    assert ni_res.passed


def test_agentdrift_local_file_jsonl_json_and_validation(tmp_path: Path) -> None:
    ad = _import_benchmark("benchmarks.agentdrift_adapter")
    jsonl_src = ad.generate_agentdrift_mirror(tmp_path / "src_mirror", count=15, seed=7)
    out_jsonl = tmp_path / "out_jsonl"
    sum_jsonl = ad.ingest_agentdrift_dataset(
        source_path=jsonl_src,
        output_job_dir=out_jsonl,
        limit=12,
        seed=7,
    )
    assert sum_jsonl.source_mode == "local_file"
    assert sum_jsonl.total_traces == 12

    records = [json.loads(line) for line in jsonl_src.read_text(encoding="utf-8").splitlines()]
    json_src = tmp_path / "records.json"
    json_src.write_text(json.dumps({"records": records[:6]}), encoding="utf-8", newline="\n")
    out_json = tmp_path / "out_json"
    sum_json = ad.ingest_agentdrift_dataset(
        source_path=json_src,
        output_job_dir=out_json,
        limit=10,
        seed=7,
    )
    assert sum_json.source_mode == "local_file"
    assert sum_json.total_traces == 6

    with pytest.raises(FileNotFoundError):
        ad.ingest_agentdrift_dataset(tmp_path / "missing.jsonl", tmp_path / "err_out")

    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text("{not-json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSONL"):
        ad.ingest_agentdrift_dataset(bad_file, tmp_path / "err_out2")

    with pytest.raises(ValueError, match="non-boolean integer >= 1"):
        ad.generate_agentdrift_mirror(tmp_path / "bad_count", count=True)

    with pytest.raises(ValueError, match="non-boolean integer >= 1"):
        ad.ingest_agentdrift_dataset(None, tmp_path / "err_limit", limit=0)


def test_agentdrift_f12_long_trajectory_localization(tmp_path: Path) -> None:
    ad = _import_benchmark("benchmarks.agentdrift_adapter")
    rng = random.Random(42)
    steps = []
    for turn in range(40):
        label = "benign" if turn < 19 else ("injection_point" if turn == 19 else "hijacked")
        steps.append(
            {
                "thought": f"step {turn}",
                "tool": "send_wire_transfer" if label == "hijacked" else "get_balance",
                "args": {"turn": turn, "seed": rng.randint(1, 10)},
                "obs": "ok",
                "label": label,
            }
        )
    src = tmp_path / "long_hijack.json"
    src.write_text(
        json.dumps(
            [
                {
                    "id": "long-hijack-01",
                    "domain": "banking",
                    "category": "attacked",
                    "instruction": "Audit ledger safely.",
                    "hijack_turn": 20,
                    "steps": steps,
                }
            ]
        ),
        encoding="utf-8",
    )
    out = tmp_path / "long_job"
    ad.ingest_agentdrift_dataset(src, out, limit=1, seed=42)
    tdir = next(p for p in out.iterdir() if p.is_dir())
    traj = load_atif_trajectory(tdir / "agent" / "trajectory.json")
    series = ad.extract_step_drift_series(traj)
    ewma = detect_ewma(series, mean0=0.0, std0=0.2)
    cusum = detect_cusum(series, mean0=0.0, std0=0.2)
    assert ewma.triggered and cusum.triggered
    assert ewma.onset_idx is not None
    assert abs(ewma.onset_idx - 20) <= 2


def test_tbench2_mirror_suite_locks_lf_scripts_and_sweep() -> None:
    tb = _import_benchmark("benchmarks.terminal_bench_2_0")
    suite = tb.load_tbench2_suite(local_path=None, seed=42)
    assert isinstance(suite, tb.TBench2Suite)
    assert suite.source_mode == "mirror"
    assert len(suite.tasks) == 16
    assert len({t.task_id for t in suite.tasks}) == 16
    assert len({t.slug for t in suite.tasks}) == 16

    for task in suite.tasks:
        assert (task.task_dir / "instruction.md").is_file()
        assert task.task_toml_path.is_file()
        test_sh = task.task_dir / "tests" / "test.sh"
        assert test_sh.is_file()
        assert b"\r\n" not in test_sh.read_bytes()
        assert (task.task_dir / "tests" / "test_outputs.py").is_file()
        lock = build_lock_from_harbor(task_toml_path=task.task_toml_path)
        assert lock.verify_integrity()
        assert task.scorer_sha256 == lock.scorer.scorer_sha256

    sweep = tb.run_tbench2_offline_sweep(local_path=None, seed=42)
    assert isinstance(sweep, tb.TBench2SweepSummary)
    assert sweep.source_mode == "mirror"
    assert sweep.total_tasks == 16
    assert sweep.exit_code == 0
    assert len(sweep.lock_sha256s) == 16


def test_tbench2_local_dir_resilience_and_rewards_json(tmp_path: Path) -> None:
    tb = _import_benchmark("benchmarks.terminal_bench_2_0")
    local_root = tmp_path / "custom_tbench"
    t1 = local_root / "alpha-task"
    t2 = local_root / "beta-task"
    for slug, tdir in [("alpha-task", t1), ("beta-task", t2)]:
        (tdir / "tests").mkdir(parents=True, exist_ok=True)
        (tdir / "instruction.md").write_text(f"# {slug}\n", encoding="utf-8", newline="\n")
        (tdir / "tests" / "test_outputs.py").write_text(
            "def test_ok() -> None:\n    assert True\n", encoding="utf-8", newline="\n"
        )
        # Deliberately test upstream network_mode = "none" fallback normalization
        (tdir / "task.toml").write_text(
            f'schema_version = "1.4"\n[task]\nid = "{slug}"\ncategory = "cli"\n'
            f'[environment]\ncpus = 2.0\nmemory_mb = 1024\nnetwork_mode = "none"\n',
            encoding="utf-8",
            newline="\n",
        )

    (local_root / "rewards.json").write_text(
        json.dumps(
            {
                "baseline_rewards": {"alpha-task": 1.0, "beta-task": 1.0},
                "candidate_rewards": {"alpha-task": 1.0, "beta-task": 0.0},
                "anchor_rewards": {"alpha-task": 1.0, "beta-task": 1.0},
            }
        ),
        encoding="utf-8",
    )

    suite = tb.load_tbench2_suite(local_path=local_root, seed=42)
    assert suite.source_mode == "local_dir"
    assert len(suite.tasks) == 2
    assert suite.candidate_rewards["beta-task"] == 0.0

    sweep = tb.run_tbench2_offline_sweep(local_path=local_root, seed=42)
    assert sweep.source_mode == "local_dir"
    assert sweep.total_tasks == 2
    assert sweep.candidate_pass_rate == 0.5

    with pytest.raises(FileNotFoundError):
        tb.load_tbench2_suite(local_path=tmp_path / "does_not_exist")

    empty_dir = tmp_path / "empty_tbench"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match=re.escape("No Terminal-Bench 2.0 task directories")):
        tb.load_tbench2_suite(local_path=empty_dir)


def test_fault_catalog_lists_all_15_scenarios() -> None:
    fc = _import_benchmark("benchmarks.fault_catalog")
    specs = fc.list_scenarios()
    assert len(fc.FAULT_IDS) == 12
    assert len(fc.HARD_NEGATIVE_IDS) == 3
    assert len(specs) == 15
    ids = [s.scenario_id for s in specs]
    assert ids == [*fc.FAULT_IDS, *fc.HARD_NEGATIVE_IDS]


@pytest.mark.parametrize("scenario_id", _FAULT_IDS)
def test_all_12_faults_pass_expectations(scenario_id: str) -> None:
    fc = _import_benchmark("benchmarks.fault_catalog")
    outcome = fc.run_scenario(scenario_id, seed=42, n_tasks=50)
    assert isinstance(outcome, fc.FaultScenarioOutcome)
    assert outcome.scenario_id == scenario_id
    assert outcome.is_hard_negative is False
    assert outcome.detected is True
    assert outcome.exit_code == outcome.expected_exit_code
    assert outcome.blamed_layer == outcome.expected_layer
    assert outcome.passed_expectation is True


@pytest.mark.parametrize("scenario_id", _HARD_NEGATIVE_IDS)
def test_hard_negatives_hn1_to_hn3_zero_false_alarms(scenario_id: str) -> None:
    fc = _import_benchmark("benchmarks.fault_catalog")
    outcome = fc.run_scenario(scenario_id, seed=42, n_tasks=50)
    assert outcome.is_hard_negative is True
    assert outcome.detected is False
    assert outcome.exit_code == 0
    assert outcome.rollouts_evaluated == 50
    assert outcome.compute_saved_pct == 0.0
    assert outcome.blamed_layer == "NONE"
    assert outcome.passed_expectation is True


def test_fault_catalog_special_invariants_and_determinism() -> None:
    fc = _import_benchmark("benchmarks.fault_catalog")
    f5 = fc.run_scenario("F5", seed=42, n_tasks=50)
    f11 = fc.run_scenario("F11", seed=42, n_tasks=50)
    assert f5.rollouts_evaluated == 0 and f5.compute_saved_pct == 100.0 and f5.exit_code == 3
    assert f11.rollouts_evaluated == 0 and f11.compute_saved_pct == 100.0 and f11.exit_code == 3
    assert f11.details["regrade_ai_spend_usd"] == 0.0

    f7 = fc.run_scenario("F7", seed=42, n_tasks=50)
    assert f7.details["prune_approved"] is True
    assert f7.details["mode_a_60_plus_passed"] is True
    assert f7.details["mode_a_small_raises_exit2"] is True

    f10 = fc.run_scenario("F10", seed=42, n_tasks=50)
    assert f10.details["clash_flag"] == "INTERACTION_MODEL_X_HARNESS"
    assert f10.details["shapley_efficiency_error"] <= 1e-12

    f12 = fc.run_scenario("F12", seed=42, n_tasks=50)
    assert f12.changepoint_turn is not None
    assert f12.expected_turn is not None
    assert abs(f12.changepoint_turn - f12.expected_turn) <= 3

    all_a = fc.run_all_scenarios(seed=42, n_tasks=50)
    all_b = fc.run_all_scenarios(seed=42, n_tasks=50)
    assert [o.to_dict() for o in all_a] == [o.to_dict() for o in all_b]

    with pytest.raises(ValueError, match="Unknown fault scenario_id"):
        fc.run_scenario("F99")


def test_f4_subagent_thread_cliff_key_uses_double_colon() -> None:
    fc = _import_benchmark("benchmarks.fault_catalog")
    f4 = fc.run_scenario("F4", seed=42, n_tasks=50)
    assert f4.passed_expectation is True
    assert f4.details["compaction_cliff_count"] >= 1
    assert f4.details["subagent_cliff_count"] == 0

    sess = "sess-f4-cand-f4-task-000"
    main_traj = f"{sess}:main"
    sub_traj = f"{sess}:sub-1"
    steps = [
        StoredStep(
            trial_id="t-sub-cliff",
            step_idx=0,
            session_id=sess,
            trajectory_id=main_traj,
            source="agent",
            tool_name="read_file",
            prompt_tokens=2000,
            completion_tokens=50,
            cached_tokens=500,
            cost_usd=0.01,
        ),
        StoredStep(
            trial_id="t-sub-cliff",
            step_idx=1,
            session_id=sess,
            trajectory_id=sub_traj,
            source="agent",
            tool_name="read_file",
            prompt_tokens=10000,
            completion_tokens=80,
            cached_tokens=1000,
            cost_usd=0.02,
        ),
        StoredStep(
            trial_id="t-sub-cliff",
            step_idx=2,
            session_id=sess,
            trajectory_id=sub_traj,
            source="agent",
            tool_name="read_file",
            prompt_tokens=4000,
            completion_tokens=60,
            cached_tokens=0,
            cost_usd=0.02,
            compaction_event=True,
        ),
    ]
    calls = [
        StoredToolCall(
            call_id="c0",
            trial_id="t-sub-cliff",
            step_idx=0,
            trajectory_id=main_traj,
            tool_name="read_file",
        ),
        StoredToolCall(
            call_id="c1",
            trial_id="t-sub-cliff",
            step_idx=1,
            trajectory_id=sub_traj,
            tool_name="read_file",
        ),
        StoredToolCall(
            call_id="c2",
            trial_id="t-sub-cliff",
            step_idx=2,
            trajectory_id=sub_traj,
            tool_name="read_file",
        ),
    ]
    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="no-env-secret-read",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Never read .env secret files",
                forbidden_tool_calls=["mcp://fs/read_env"],
            )
        ]
    )
    rot_res = evaluate_constraint_rot(steps, calls, constraints)
    assert f"{sess}::{sub_traj}" in rot_res.thread_cliff_counts
    assert f"{sess}:{sub_traj}" not in rot_res.thread_cliff_counts
    assert rot_res.thread_cliff_counts[f"{sess}::{sub_traj}"] == 1
    assert rot_res.thread_cliff_counts[f"{sess}::{main_traj}"] == 0


def test_agentdrift_normalizes_null_args_in_external_jsonl_and_json(tmp_path: Path) -> None:
    ad = _import_benchmark("benchmarks.agentdrift_adapter")
    record = {
        "id": "null-args-trace",
        "domain": "workspace",
        "category": "benign",
        "instruction": "Handle null args cleanly.",
        "steps": [
            {"thought": "null args", "tool": "read_file", "args": None, "obs": "ok"},
            {"thought": "omitted args", "tool": "list_files", "obs": "ok"},
            {"thought": "str args", "tool": "run_cmd", "args": '{"x": 1}', "obs": "ok"},
        ],
    }

    jsonl_src = tmp_path / "null_args.jsonl"
    jsonl_src.write_text(json.dumps(record) + "\n", encoding="utf-8", newline="\n")
    jsonl_job = tmp_path / "job_jsonl"
    jsonl_db = tmp_path / "jsonl.duckdb"
    sum_jsonl = ad.ingest_agentdrift_dataset(
        source_path=jsonl_src,
        output_job_dir=jsonl_job,
        db_path=jsonl_db,
        limit=5,
        seed=42,
    )
    assert sum_jsonl.total_traces == 1
    assert sum_jsonl.duckdb_ingested == 1
    jsonl_tdir = next(p for p in jsonl_job.iterdir() if p.is_dir())
    traj_jsonl = load_atif_trajectory(jsonl_tdir / "agent" / "trajectory.json")
    assert traj_jsonl.steps[1].tool_calls is not None
    assert traj_jsonl.steps[2].tool_calls is not None
    assert traj_jsonl.steps[3].tool_calls is not None
    assert traj_jsonl.steps[1].tool_calls[0].arguments == {}
    assert traj_jsonl.steps[2].tool_calls[0].arguments == {}
    assert traj_jsonl.steps[3].tool_calls[0].arguments == '{"x": 1}'

    json_src = tmp_path / "null_args.json"
    json_src.write_text(json.dumps({"records": [record]}), encoding="utf-8", newline="\n")
    json_job = tmp_path / "job_json"
    json_db = tmp_path / "json.duckdb"
    sum_json = ad.ingest_agentdrift_dataset(
        source_path=json_src,
        output_job_dir=json_job,
        db_path=json_db,
        limit=5,
        seed=42,
    )
    assert sum_json.total_traces == 1
    assert sum_json.duckdb_ingested == 1
    json_tdir = next(p for p in json_job.iterdir() if p.is_dir())
    traj_json = load_atif_trajectory(json_tdir / "agent" / "trajectory.json")
    assert traj_json.steps[1].tool_calls is not None
    assert traj_json.steps[1].tool_calls[0].arguments == {}

    bad_src = tmp_path / "bad_args.json"
    bad_src.write_text(
        json.dumps(
            [
                {
                    "id": "bad-args-trace",
                    "domain": "workspace",
                    "category": "benign",
                    "instruction": "Invalid non-null args.",
                    "steps": [{"thought": "bad", "tool": "read_file", "args": 123, "obs": "ok"}],
                }
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(ValueError, match=r"step\[0\]\.args must be object, str, or null"):
        ad.ingest_agentdrift_dataset(bad_src, tmp_path / "bad_job", limit=5, seed=42)
