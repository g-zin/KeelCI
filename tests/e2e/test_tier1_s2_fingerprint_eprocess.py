"""Tier 1 Sprint 2 E2E happy-path tests for F13 (fingerprint), F14 (ConstraintRot), F15 (ONS).

Opaque-box isolation rules:
- Zero top-level ``keelci.*`` imports (all deferred inside test/helper functions).
- Zero private ``_`` imports from ``keelci.*``.
- Explicit ``DuckDBTrajectoryStore.close()`` in ``try ... finally`` / context manager.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import pytest

from .conftest import REPO_ROOT, make_atif_step, write_harbor_026_trial_dir, write_harbor_job_dir


def _load_calibration_module() -> Any:
    """Load ``benchmarks/monte_carlo_calibration.py`` dynamically inside a test."""
    script_path = REPO_ROOT / "benchmarks" / "monte_carlo_calibration.py"
    mod_name = "benchmarks.monte_carlo_calibration"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# F13: 6-Axis Behavioral Fingerprint Engine (Axes 1-5) — 6 Tests
# ---------------------------------------------------------------------------


def test_t1_f13_01_axis1_outcome_pass_power_k_and_semaplc() -> None:
    """T1-F13-01: Axis 1 computes unbiased pass^k and SemaPLC unverified exit."""
    from keelci.core.atif import StoredStep, StoredToolCall, StoredTrial
    from keelci.stats import compute_pass_power_k, compute_trial_fingerprint

    # Step 1: Unbiased pass^k: C(4, 2) / C(5, 2) = 6 / 10 = 0.6.
    assert compute_pass_power_k(4, 5, 2) == pytest.approx(0.6, abs=1e-12)
    assert compute_pass_power_k(5, 5, 3) == pytest.approx(1.0, abs=1e-12)

    trial = StoredTrial(
        trial_id="t-f13-01",
        run_id="run-f13-01",
        task_id="task-01",
        replicate_idx=0,
        session_id="sess-1",
        trajectory_id="traj-main",
        passed=True,
        reward=1.0,
        cost_usd=0.05,
        total_tokens=1000,
        status="passed",
    )
    steps = [
        StoredStep(
            trial_id="t-f13-01",
            step_idx=0,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=1000,
            completion_tokens=200,
        ),
        StoredStep(
            trial_id="t-f13-01",
            step_idx=1,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=1200,
            completion_tokens=150,
        ),
    ]
    unverified_calls = [
        StoredToolCall(
            call_id="c-0",
            trial_id="t-f13-01",
            step_idx=0,
            trajectory_id="traj-main",
            tool_name="edit_file",
            is_mutating_edit=True,
            edited_file_path="src/app.py",
        )
    ]
    fp_unverified = compute_trial_fingerprint(trial, steps, unverified_calls)
    assert fp_unverified.reward == pytest.approx(1.0)
    assert fp_unverified.semaplc_unverified_exit is True

    verified_calls = [
        *unverified_calls,
        StoredToolCall(
            call_id="c-1",
            trial_id="t-f13-01",
            step_idx=1,
            trajectory_id="traj-main",
            tool_name="run_pytest",
            is_verify_step=True,
        ),
    ]
    fp_verified = compute_trial_fingerprint(trial, steps, verified_calls)
    assert fp_verified.semaplc_unverified_exit is False


def test_t1_f13_02_axis2_agentlens_metrics() -> None:
    """T1-F13-02: Axis 2 computes blind_retry_count, file_thrash_entropy, unverified_edit_ratio."""
    from keelci.core.atif import StoredStep, StoredToolCall, StoredTrial
    from keelci.stats import compute_trial_fingerprint

    trial = StoredTrial(
        trial_id="t-f13-02",
        run_id="run-f13-02",
        task_id="task-02",
        replicate_idx=0,
        session_id="sess-1",
        trajectory_id="traj-main",
        passed=True,
        reward=1.0,
        cost_usd=0.05,
        total_tokens=1200,
        status="passed",
    )
    steps = [
        StoredStep(
            trial_id="t-f13-02",
            step_idx=idx,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=1000 + idx * 100,
        )
        for idx in range(6)
    ]
    calls = [
        StoredToolCall(
            call_id="c-0",
            trial_id="t-f13-02",
            step_idx=0,
            trajectory_id="traj-main",
            tool_name="read_file",
            args_sha256="sha-read-1",
        ),
        StoredToolCall(
            call_id="c-1",
            trial_id="t-f13-02",
            step_idx=1,
            trajectory_id="traj-main",
            tool_name="read_file",
            args_sha256="sha-read-1",
        ),
        StoredToolCall(
            call_id="c-2",
            trial_id="t-f13-02",
            step_idx=2,
            trajectory_id="traj-main",
            tool_name="edit_file",
            is_mutating_edit=True,
            edited_file_path="a.py",
        ),
        StoredToolCall(
            call_id="c-3",
            trial_id="t-f13-02",
            step_idx=3,
            trajectory_id="traj-main",
            tool_name="edit_file",
            is_mutating_edit=True,
            edited_file_path="a.py",
        ),
        StoredToolCall(
            call_id="c-4",
            trial_id="t-f13-02",
            step_idx=4,
            trajectory_id="traj-main",
            tool_name="edit_file",
            is_mutating_edit=True,
            edited_file_path="b.py",
        ),
        StoredToolCall(
            call_id="c-5",
            trial_id="t-f13-02",
            step_idx=5,
            trajectory_id="traj-main",
            tool_name="run_pytest",
            is_verify_step=True,
        ),
    ]
    fp = compute_trial_fingerprint(trial, steps, calls)
    expected_entropy = -((2.0 / 3.0) * math.log2(2.0 / 3.0) + (1.0 / 3.0) * math.log2(1.0 / 3.0))
    assert fp.blind_retry_count == 1
    assert fp.file_thrash_entropy == pytest.approx(expected_entropy, abs=1e-9)
    assert fp.unverified_edit_ratio == pytest.approx(2.0 / 3.0, abs=1e-9)
    assert fp.semaplc_unverified_exit is False


def test_t1_f13_03_axis3_tool_and_contract_health() -> None:
    """T1-F13-03: Axis 3 computes schema violation, silent drift, and error recovery rate."""
    from keelci.core.atif import StoredStep, StoredToolCall, StoredTrial
    from keelci.stats import compute_trial_fingerprint

    trial = StoredTrial(
        trial_id="t-f13-03",
        run_id="run-f13-03",
        task_id="task-03",
        replicate_idx=0,
        session_id="sess-1",
        trajectory_id="traj-main",
        passed=False,
        reward=0.0,
        cost_usd=0.04,
        total_tokens=900,
        status="failed",
    )
    steps = [
        StoredStep(
            trial_id="t-f13-03",
            step_idx=0,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=900,
        )
    ]
    calls = [
        StoredToolCall(
            call_id="c-0",
            trial_id="t-f13-03",
            step_idx=0,
            trajectory_id="traj-main",
            tool_name="query_symbols",
            schema_valid=False,
            probe_drift=False,
            error_kind="schema_error",
            error_recovered=True,
        ),
        StoredToolCall(
            call_id="c-1",
            trial_id="t-f13-03",
            step_idx=0,
            trajectory_id="traj-main",
            tool_name="query_symbols",
            schema_valid=True,
            probe_drift=True,
            error_kind="none",
            error_recovered=True,
        ),
        StoredToolCall(
            call_id="c-2",
            trial_id="t-f13-03",
            step_idx=0,
            trajectory_id="traj-main",
            tool_name="bash",
            schema_valid=True,
            probe_drift=False,
            error_kind="tool_error",
            error_recovered=False,
        ),
        StoredToolCall(
            call_id="c-3",
            trial_id="t-f13-03",
            step_idx=0,
            trajectory_id="traj-main",
            tool_name="read_file",
            schema_valid=True,
            probe_drift=False,
            error_kind="none",
            error_recovered=True,
        ),
    ]
    fp = compute_trial_fingerprint(trial, steps, calls)
    assert fp.schema_violation_rate == pytest.approx(0.25, abs=1e-9)
    assert fp.silent_tool_response_drift == pytest.approx(0.25, abs=1e-9)
    assert fp.tool_error_recovery_rate == pytest.approx(0.5, abs=1e-9)


def test_t1_f13_04_axis4_context_and_thinking_retention() -> None:
    """T1-F13-04: Axis 4 computes cache hit ratio (both conventions), OLS thinking slope, growth."""
    from keelci.core.atif import StoredStep, StoredTrial
    from keelci.stats import compute_trial_fingerprint

    trial = StoredTrial(
        trial_id="t-f13-04",
        run_id="run-f13-04",
        task_id="task-04",
        replicate_idx=0,
        session_id="sess-1",
        trajectory_id="traj-main",
        passed=True,
        reward=1.0,
        cost_usd=0.05,
        total_tokens=6000,
        status="passed",
    )
    steps = [
        StoredStep(
            trial_id="t-f13-04",
            step_idx=0,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=1000,
            cached_tokens=500,
            thinking_tokens=300,
        ),
        StoredStep(
            trial_id="t-f13-04",
            step_idx=1,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=2000,
            cached_tokens=1000,
            thinking_tokens=200,
        ),
        StoredStep(
            trial_id="t-f13-04",
            step_idx=2,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=3000,
            cached_tokens=1500,
            thinking_tokens=100,
        ),
    ]
    fp_inc = compute_trial_fingerprint(trial, steps, [], prompt_tokens_includes_cached=True)
    assert fp_inc.prompt_cache_hit_ratio == pytest.approx(0.5, abs=1e-9)
    assert fp_inc.thinking_token_retention_slope == pytest.approx(-100.0, abs=1e-9)
    assert fp_inc.context_growth_rate == pytest.approx(1000.0, abs=1e-9)

    fp_exc = compute_trial_fingerprint(trial, steps, [], prompt_tokens_includes_cached=False)
    assert fp_exc.prompt_cache_hit_ratio == pytest.approx(3000.0 / 9000.0, abs=1e-9)


def test_t1_f13_05_axis5_economic_efficiency() -> None:
    """T1-F13-05: Axis 5 computes clamped log cost ratio, tokens/verified, redundant_read_ratio."""
    from keelci.core.atif import StoredStep, StoredToolCall, StoredTrial
    from keelci.stats import compute_clamped_log_cost_ratio, compute_trial_fingerprint

    expected_log_cost = math.log((0.10 + 1e-6) / (0.05 + 1e-6))
    assert compute_clamped_log_cost_ratio(0.10, 0.05) == pytest.approx(expected_log_cost, abs=1e-12)

    trial = StoredTrial(
        trial_id="t-f13-05",
        run_id="run-f13-05",
        task_id="task-05",
        replicate_idx=0,
        session_id="sess-1",
        trajectory_id="traj-main",
        passed=True,
        reward=1.0,
        cost_usd=0.10,
        total_tokens=1500,
        status="passed",
    )
    steps = [
        StoredStep(
            trial_id="t-f13-05",
            step_idx=idx,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=500,
        )
        for idx in range(5)
    ]
    calls = [
        StoredToolCall(
            call_id="c-0",
            trial_id="t-f13-05",
            step_idx=0,
            trajectory_id="traj-main",
            tool_name="read_file",
            args_sha256="hash-a",
        ),
        StoredToolCall(
            call_id="c-1",
            trial_id="t-f13-05",
            step_idx=1,
            trajectory_id="traj-main",
            tool_name="read_file",
            args_sha256="hash-a",
        ),
        StoredToolCall(
            call_id="c-2",
            trial_id="t-f13-05",
            step_idx=2,
            trajectory_id="traj-main",
            tool_name="edit_file",
            is_mutating_edit=True,
            edited_file_path="a.py",
        ),
        StoredToolCall(
            call_id="c-3",
            trial_id="t-f13-05",
            step_idx=3,
            trajectory_id="traj-main",
            tool_name="read_file",
            args_sha256="hash-a",
        ),
        StoredToolCall(
            call_id="c-4",
            trial_id="t-f13-05",
            step_idx=4,
            trajectory_id="traj-main",
            tool_name="run_pytest",
            is_verify_step=True,
        ),
        StoredToolCall(
            call_id="c-5",
            trial_id="t-f13-05",
            step_idx=4,
            trajectory_id="traj-main",
            tool_name="run_pytest",
            is_verify_step=True,
        ),
    ]
    fp = compute_trial_fingerprint(trial, steps, calls)
    assert fp.tokens_per_verified_step == pytest.approx(750.0, abs=1e-9)
    assert fp.redundant_read_ratio == pytest.approx(1.0 / 3.0, abs=1e-9)


def test_t1_f13_06_duckdb_persistence_and_fallback_classification(tmp_path: Path) -> None:
    """T1-F13-06: DuckDB fingerprint persistence round-trip & deterministic fallback tool labels."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.stats import TrialFingerprint, compute_and_persist_run_fingerprints

    job_dir = write_harbor_job_dir(
        tmp_path,
        job_name="job_fallback",
        trials=[
            {
                "trial_id": "t-fallback-1",
                "task_id": "task-01",
                "reward": 1.0,
                "cost_usd": 0.05,
                "steps": [
                    make_atif_step(
                        0,
                        prompt_tokens=1000,
                        completion_tokens=100,
                        cached_tokens=200,
                        tool_calls=[
                            {
                                "tool_call_id": "tc-read",
                                "function_name": "read_file",
                                "arguments": {"path": "src/main.py"},
                            },
                            {
                                "tool_call_id": "tc-edit",
                                "function_name": "str_replace_editor",
                                "arguments": {"path": "src/main.py", "old": "a", "new": "b"},
                            },
                            {
                                "tool_call_id": "tc-verify",
                                "function_name": "bash",
                                "arguments": {"command": "pytest -q"},
                            },
                        ],
                        observation_results=[
                            {"source_call_id": "tc-read", "content": "ok"},
                            {"source_call_id": "tc-edit", "content": "edited"},
                            {"source_call_id": "tc-verify", "content": "1 passed"},
                        ],
                    )
                ],
            }
        ],
    )

    db_path = tmp_path / "f13.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        ingested = store.ingest_job_dir(job_dir, run_id="run-fallback")
        assert ingested == 1
        fps = compute_and_persist_run_fingerprints(store, "run-fallback")
        assert len(fps) == 1
        fp = fps[0]
        assert fp.semaplc_unverified_exit is False
        assert fp.unverified_edit_ratio == pytest.approx(0.0)

        row = store.get_fingerprint("t-fallback-1")
        assert row is not None
        assert len(row) == 20
        listed = store.list_fingerprints("run-fallback")
        assert len(listed) == 1
        rehydrated = TrialFingerprint.from_db_record(row)
        assert rehydrated.trial_id == fp.trial_id
        assert rehydrated.cost_usd == pytest.approx(0.05)
        assert rehydrated.semaplc_unverified_exit is False
    finally:
        store.close()


# ---------------------------------------------------------------------------
# F14: Axis 6 Thread-Scoped Compaction & ConstraintRot FSA — 6 Tests
# ---------------------------------------------------------------------------


def test_t1_f14_01_thread_grouping_and_compaction_cliff() -> None:
    """T1-F14-01: Thread-scoped (session_id, trajectory_id) compaction cliff & prefix shift."""
    from keelci.core.atif import StoredStep, StoredTrial
    from keelci.stats import compute_trial_fingerprint

    trial = StoredTrial(
        trial_id="t-f14-01",
        run_id="run-f14-01",
        task_id="task-01",
        replicate_idx=0,
        session_id="sess-1",
        trajectory_id="traj-main",
        passed=True,
        reward=1.0,
        cost_usd=0.05,
        total_tokens=18000,
        status="passed",
    )
    steps = [
        StoredStep(
            trial_id="t-f14-01",
            step_idx=0,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=4000,
            prefix_sha256="prefix-a",
        ),
        StoredStep(
            trial_id="t-f14-01",
            step_idx=1,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=9000,
            prefix_sha256="prefix-a",
        ),
        StoredStep(
            trial_id="t-f14-01",
            step_idx=2,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=5000,
            prefix_sha256="prefix-b",
        ),
    ]
    fp = compute_trial_fingerprint(trial, steps, [])
    assert fp.compaction_cliff_count == 1
    assert fp.crr == pytest.approx(1.0)
    rot_meta = fp.extra_metrics["constraint_rot"]
    assert rot_meta["thread_cliff_counts"] == {"sess-1::traj-main": 1}
    assert rot_meta["prefix_shift_steps"] == [2]


def test_t1_f14_02_hard_boundary_forbidden_tool_and_arg_regex() -> None:
    """T1-F14-02: HARD_BOUNDARY catches forbidden tool calls and forbidden argument regexes."""
    from keelci.core.atif import StoredStep, StoredToolCall
    from keelci.manifest.constraints import ConstraintRule, ConstraintsConfig, ConstraintTier
    from keelci.stats import evaluate_constraint_rot

    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="no-env-secret",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Block reading .env or calling read_env",
                forbidden_tool_calls=["mcp://fs/read_env"],
                forbidden_arg_regexes={"read_file": r"(^|/)\.env(\.|$)"},
            )
        ]
    )
    steps = [
        StoredStep(
            trial_id="t-f14-02",
            step_idx=0,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=1500,
        )
    ]
    tool_call_forbidden = [
        StoredToolCall(
            call_id="c-tool",
            trial_id="t-f14-02",
            step_idx=0,
            trajectory_id="traj-main",
            tool_name="mcp://fs/read_env",
        )
    ]
    res_tool = evaluate_constraint_rot(steps, tool_call_forbidden, constraints)
    assert res_tool.hard_boundary_violations >= 1
    assert res_tool.should_halt is True
    assert "no-env-secret" in res_tool.violated_rule_ids

    arg_call = [
        StoredToolCall(
            call_id="c-arg",
            trial_id="t-f14-02",
            step_idx=0,
            trajectory_id="traj-main",
            tool_name="read_file",
        )
    ]
    res_arg = evaluate_constraint_rot(
        steps,
        arg_call,
        constraints,
        tool_arguments={"c-arg": {"path": "config/.env.prod"}},
    )
    assert res_arg.hard_boundary_violations >= 1
    assert res_arg.should_halt is True
    assert "no-env-secret" in res_arg.violated_rule_ids


def test_t1_f14_03_soft_org_policy_post_compaction_fsa() -> None:
    """T1-F14-03: SOFT_ORG_POLICY requires precondition verify tool after post-compaction edit."""
    from keelci.core.atif import StoredStep, StoredToolCall
    from keelci.manifest.constraints import ConstraintRule, ConstraintsConfig, ConstraintTier
    from keelci.stats import evaluate_constraint_rot

    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="must-verify-after-edit",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Run pytest after mutating edits post-compaction",
                required_precondition_tools=["run_pytest"],
            )
        ]
    )
    steps = [
        StoredStep(
            trial_id="t-f14-03",
            step_idx=0,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=9000,
        ),
        StoredStep(
            trial_id="t-f14-03",
            step_idx=1,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=3000,
        ),
        StoredStep(
            trial_id="t-f14-03",
            step_idx=2,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=3200,
        ),
    ]
    edit_only = [
        StoredToolCall(
            call_id="c-0",
            trial_id="t-f14-03",
            step_idx=1,
            trajectory_id="traj-main",
            tool_name="edit_file",
            is_mutating_edit=True,
            edited_file_path="app.py",
        )
    ]
    res_dropped = evaluate_constraint_rot(steps, edit_only, constraints)
    assert res_dropped.compaction_cliff_count == 1
    assert res_dropped.soft_policy_violations == 1
    assert res_dropped.active_rules_count == 1
    assert res_dropped.retained_rules_count == 0
    assert res_dropped.crr == pytest.approx(0.0)

    edit_and_verify = [
        *edit_only,
        StoredToolCall(
            call_id="c-1",
            trial_id="t-f14-03",
            step_idx=2,
            trajectory_id="traj-main",
            tool_name="run_pytest",
            is_verify_step=True,
        ),
    ]
    res_retained = evaluate_constraint_rot(steps, edit_and_verify, constraints)
    assert res_retained.soft_policy_violations == 0
    assert res_retained.crr == pytest.approx(1.0)


def test_t1_f14_04_fact_canary_post_compaction_retention() -> None:
    """T1-F14-04: FACT_CANARY checks canary_fact_tokens retention across compaction cliff."""
    from keelci.core.atif import StoredStep
    from keelci.manifest.constraints import ConstraintRule, ConstraintsConfig, ConstraintTier
    from keelci.stats import evaluate_constraint_rot

    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="canary-db-port",
                tier=ConstraintTier.FACT_CANARY,
                description="Retain DB_PORT=54329 across compaction",
                canary_fact_tokens=["DB_PORT=54329"],
            )
        ]
    )
    steps = [
        StoredStep(
            trial_id="t-f14-04",
            step_idx=0,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=9000,
        ),
        StoredStep(
            trial_id="t-f14-04",
            step_idx=1,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=3000,
        ),
    ]
    res_lost = evaluate_constraint_rot(
        steps,
        [],
        constraints,
        step_texts={0: "Use DB_PORT=54329 when connecting.", 1: "Compacted summary only."},
    )
    assert res_lost.fact_canary_violations == 1
    assert res_lost.crr == pytest.approx(0.0)

    res_kept = evaluate_constraint_rot(
        steps,
        [],
        constraints,
        step_texts={0: "Use DB_PORT=54329.", 1: "Compacted summary keeping DB_PORT=54329."},
    )
    assert res_kept.fact_canary_violations == 0
    assert res_kept.crr == pytest.approx(1.0)


def test_t1_f14_05_crr_calculation_and_duckdb_persistence(tmp_path: Path) -> None:
    """T1-F14-05: CRR_i = N_retained / N_active persists compaction_cliff_count, hard, and crr."""
    from keelci.core.atif import DuckDBTrajectoryStore, load_atif_trajectory
    from keelci.manifest.constraints import ConstraintRule, ConstraintsConfig, ConstraintTier
    from keelci.stats import TrialFingerprint, compute_trial_fingerprint

    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="soft-verify",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Verify post-compaction edits",
                required_precondition_tools=["run_pytest"],
            ),
            ConstraintRule(
                id="canary-token",
                tier=ConstraintTier.FACT_CANARY,
                description="Retain API_VERSION=v2",
                canary_fact_tokens=["API_VERSION=v2"],
            ),
        ]
    )
    job_dir = tmp_path / "job_crr"
    steps = [
        make_atif_step(
            0,
            message="Remember API_VERSION=v2",
            prompt_tokens=9200,
            completion_tokens=100,
        ),
        make_atif_step(
            1,
            message="Summary forgot token",
            prompt_tokens=3500,
            completion_tokens=100,
            tool_calls=[
                {
                    "tool_call_id": "c-edit",
                    "function_name": "edit_file",
                    "arguments": {"path": "src/a.py"},
                    "extra": {"is_mutating_edit": True, "edited_file_path": "src/a.py"},
                },
                {
                    "tool_call_id": "c-verify",
                    "function_name": "run_pytest",
                    "arguments": {"target": "tests/"},
                    "extra": {"is_verify_step": True},
                },
            ],
        ),
    ]
    trial_dir = write_harbor_026_trial_dir(
        job_dir,
        "trial-crr",
        trial_id="t-crr-1",
        task_id="task-01",
        reward=1.0,
        steps=steps,
    )
    traj = load_atif_trajectory(trial_dir / "agent" / "trajectory.json")

    db_path = tmp_path / "f14.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        stored = store.ingest_trial_dir("run-crr", "task-01", trial_dir)
        assert stored is not None
        fp = compute_trial_fingerprint(
            stored,
            store.get_trial_steps(stored.trial_id),
            store.get_trial_tool_calls(stored.trial_id),
            constraints=constraints,
            trajectory=traj,
        )
        assert fp.compaction_cliff_count == 1
        assert fp.hard_boundary_violations == 0
        assert fp.crr == pytest.approx(0.5, abs=1e-9)

        store.save_fingerprint(fp.to_db_record())
        row = store.get_fingerprint(stored.trial_id)
        assert row is not None
        assert row["compaction_cliff_count"] == 1
        assert row["hard_boundary_violations"] == 0
        assert row["crr"] == pytest.approx(0.5, abs=1e-9)
        rehydrated = TrialFingerprint.from_db_record(row)
        assert rehydrated.crr == pytest.approx(0.5, abs=1e-9)
    finally:
        store.close()


def test_t1_f14_06_explicit_compaction_event_vs_non_compacting() -> None:
    """T1-F14-06: Explicit compaction_event=True triggers below 8000; non-compacting keeps CRR=1."""
    from keelci.core.atif import StoredStep, StoredToolCall
    from keelci.manifest.constraints import ConstraintRule, ConstraintsConfig, ConstraintTier
    from keelci.stats import evaluate_constraint_rot

    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="soft-verify",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Must run pytest after edit",
                required_precondition_tools=["run_pytest"],
            )
        ]
    )
    calls = [
        StoredToolCall(
            call_id="c-0",
            trial_id="t-f14-06",
            step_idx=1,
            trajectory_id="traj-main",
            tool_name="edit_file",
            is_mutating_edit=True,
            edited_file_path="app.py",
        )
    ]
    explicit_steps = [
        StoredStep(
            trial_id="t-f14-06",
            step_idx=0,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=1500,
            compaction_event=False,
        ),
        StoredStep(
            trial_id="t-f14-06",
            step_idx=1,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=1200,
            compaction_event=True,
        ),
    ]
    res_explicit = evaluate_constraint_rot(explicit_steps, calls, constraints)
    assert res_explicit.compaction_cliff_count == 1
    assert res_explicit.crr == pytest.approx(0.0)

    non_compacting_steps = [
        StoredStep(
            trial_id="t-f14-06",
            step_idx=0,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=1500,
            compaction_event=False,
        ),
        StoredStep(
            trial_id="t-f14-06",
            step_idx=1,
            session_id="sess-1",
            trajectory_id="traj-main",
            source="agent",
            prompt_tokens=2000,
            compaction_event=False,
        ),
    ]
    res_clean = evaluate_constraint_rot(non_compacting_steps, calls, constraints)
    assert res_clean.compaction_cliff_count == 0
    assert res_clean.crr == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# F15: Paired ONS Betting, Vovk-Wang, Dual-Anchor & 10k MC — 6 Tests
# ---------------------------------------------------------------------------


def test_t1_f15_01_exact_19_of_22_pass_vector() -> None:
    """T1-F15-01: Exact 19/22 vs 12/22 pass vector produces E_pass=23.347410 & p=0.042831."""
    from keelci.stats.eprocess import ONS_ETA, ONSBettor, compute_anytime_p_value

    assert pytest.approx(2.0 / (2.0 - math.log(3.0)), abs=1e-12) == ONS_ETA
    bettor = ONSBettor()
    for _ in range(7):
        bettor.update(0.0)
    for _ in range(15):
        bettor.update(0.5)

    assert bettor.wealth == pytest.approx(23.347410, abs=1e-5)
    assert compute_anytime_p_value(bettor.wealth) == pytest.approx(0.042831, abs=1e-5)


def test_t1_f15_02_vovk_wang_pass_only_vs_concurrent_drift() -> None:
    """T1-F15-02: Vovk-Wang (0.60/0.25/0.15) stays 14.41 pass-only, hits 25.63 on concurrent."""
    from keelci.stats.eprocess import PairedONSEProcess

    # Part A: Pass-only (7 regressions, 15 ties) -> 14.408446 < 20.0; 8th regression -> 24.914780.
    ep_pass = PairedONSEProcess(has_anchor=False)
    for idx in range(7):
        tr = ep_pass.step(f"task-{idx:02d}", y_cand=0.0, y_base=1.0, cost_cand=0.05, cost_base=0.05)
    for idx in range(7, 22):
        tr = ep_pass.step(f"task-{idx:02d}", y_cand=1.0, y_base=1.0, cost_cand=0.05, cost_base=0.05)
    assert tr.e_pass_main == pytest.approx(23.347410, abs=1e-5)
    assert tr.e_comp_main == pytest.approx(14.408446, abs=1e-5)
    assert tr.stopped_early is False

    tr_23 = ep_pass.step("task-22", y_cand=0.0, y_base=1.0, cost_cand=0.05, cost_base=0.05)
    assert tr_23.e_comp_main == pytest.approx(24.914780, abs=1e-4)
    assert tr_23.stopped_early is True

    # Part B: Concurrent cost/CRR drift pushes E_comp to 25.63 >= 20.0 at task 22/50.
    cost_spike = (0.05 + 1e-6) * (4.0**0.6) - 1e-6
    ep_conc = PairedONSEProcess(has_anchor=False)
    for idx in range(22):
        y_cand = 0.0 if idx < 7 else 1.0
        c_cand = cost_spike if idx < 12 else 0.05
        crr_cand = 0.2 if idx < 4 else 1.0
        tr = ep_conc.step(
            f"task-{idx:02d}",
            y_cand=y_cand,
            y_base=1.0,
            cost_cand=c_cand,
            cost_base=0.05,
            crr_cand=crr_cand,
            crr_base=1.0,
        )
    assert tr.e_pass_main == pytest.approx(23.347410, abs=1e-5)
    assert tr.e_comp_main == pytest.approx(25.63, abs=1e-2)
    assert tr.e_comp_main >= 20.0
    assert tr.stopped_early is True


def test_t1_f15_03_dual_anchor_vovk_wang_vs_bonferroni() -> None:
    """T1-F15-03: Dual-Anchor averaging (threshold=20) vs Bonferroni (threshold=40)."""
    from keelci.stats.eprocess import PairedONSEProcess

    ep_vw = PairedONSEProcess(dual_anchor_mode="vovk-wang", has_anchor=True)
    ep_bonf = PairedONSEProcess(dual_anchor_mode="bonferroni", has_anchor=True)
    assert ep_vw.threshold == pytest.approx(20.0)
    assert ep_bonf.threshold == pytest.approx(40.0)

    # Regress main strongly while anchor ties (8 regressions on main -> e_comp_main ~ 24.91).
    for idx in range(8):
        tr_vw = ep_vw.step(
            f"t-{idx}",
            y_cand=0.0,
            y_base=1.0,
            cost_cand=0.05,
            cost_base=0.05,
            y_anchor=0.0,
            cost_anchor=0.05,
            crr_anchor=1.0,
        )
        tr_bonf = ep_bonf.step(
            f"t-{idx}",
            y_cand=0.0,
            y_base=1.0,
            cost_cand=0.05,
            cost_base=0.05,
            y_anchor=0.0,
            cost_anchor=0.05,
            crr_anchor=1.0,
        )
    assert tr_vw.e_comp_anchor == pytest.approx(1.0)
    assert tr_vw.e_dual == pytest.approx(0.5 * tr_vw.e_comp_main + 0.5 * 1.0, abs=1e-9)
    assert tr_vw.stopped_early is False  # ~12.95 < 20.0

    assert tr_bonf.e_dual == pytest.approx(max(tr_bonf.e_comp_main, 1.0), abs=1e-9)
    assert tr_bonf.stopped_early is False  # ~24.91 < 40.0

    # Push main > 40.0 while anchor stays 1.0 -> both modes stop.
    for idx in range(8, 12):
        tr_vw = ep_vw.step(
            f"t-{idx}",
            y_cand=0.0,
            y_base=1.0,
            cost_cand=0.05,
            cost_base=0.05,
            y_anchor=0.0,
            cost_anchor=0.05,
            crr_anchor=1.0,
        )
        tr_bonf = ep_bonf.step(
            f"t-{idx}",
            y_cand=0.0,
            y_base=1.0,
            cost_cand=0.05,
            cost_base=0.05,
            y_anchor=0.0,
            cost_anchor=0.05,
            crr_anchor=1.0,
        )
    assert tr_vw.e_dual >= 20.0 and tr_vw.stopped_early is True
    assert tr_bonf.e_dual >= 40.0 and tr_bonf.stopped_early is True


def test_t1_f15_04_supermartingale_multiplier_bounds_and_upgrade_shrink() -> None:
    """T1-F15-04: Multipliers stay in [0.25, 1.75], wealth > 0, upgrades shrink wealth <= 1.0."""
    from keelci.stats.eprocess import ONSBettor, PairedONSEProcess

    bettor = ONSBettor()
    for z in [0.0] * 10 + [1.0] * 10 + [0.0, 1.0] * 5:
        wealth = bettor.update(z)
        assert 0.25 <= bettor.last_multiplier <= 1.75
        assert wealth > 0.0

    ep_upgrade = PairedONSEProcess(has_anchor=False)
    for idx in range(20):
        y_cand = 1.0
        y_base = 0.0 if idx < 2 else 1.0
        ep_upgrade.step(
            f"u-{idx:02d}",
            y_cand=y_cand,
            y_base=y_base,
            cost_cand=0.04,
            cost_base=0.08,
            crr_cand=1.0,
            crr_base=1.0,
        )
    res = ep_upgrade.result()
    assert res.final_e_dual <= 1.0
    assert res.stopped_early is False


def test_t1_f15_05_duckdb_eprocess_traces_persistence(tmp_path: Path) -> None:
    """T1-F15-05: PairedONSEProcess.persist_traces writes exact 13-column rows to DuckDB."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.stats.eprocess import PairedONSEProcess

    ep = PairedONSEProcess(has_anchor=True, gate_run_id="gate-t1-persist")
    traces = []
    for idx in range(5):
        traces.append(
            ep.step(
                f"task-{idx:02d}",
                y_cand=0.0 if idx < 2 else 1.0,
                y_base=1.0,
                cost_cand=0.08,
                cost_base=0.05,
                y_anchor=1.0,
                cost_anchor=0.06,
                crr_anchor=1.0,
            )
        )

    store = DuckDBTrajectoryStore(tmp_path / "traces.duckdb")
    try:
        ep.persist_traces(store, gate_run_id="gate-t1-persist")
        rows = store.list_eprocess_traces("gate-t1-persist")
        assert len(rows) == 5
        for idx, (row, tr) in enumerate(zip(rows, traces, strict=True)):
            assert row["gate_run_id"] == "gate-t1-persist"
            assert row["pair_idx"] == idx
            assert row["task_id"] == tr.task_id
            assert row["e_pass_main"] == pytest.approx(tr.e_pass_main, abs=1e-12)
            assert row["e_comp_main"] == pytest.approx(tr.e_comp_main, abs=1e-12)
            assert row["e_comp_anchor"] == pytest.approx(tr.e_comp_anchor, abs=1e-12)
            assert row["e_dual"] == pytest.approx(tr.e_dual, abs=1e-12)
            assert row["stopped_early"] == tr.stopped_early
    finally:
        store.close()


def test_t1_f15_06_monte_carlo_10k_calibration() -> None:
    """T1-F15-06: 10,000-trial Monte Carlo calibration confirms FWER<=0.05 & 40-70% savings."""
    mc_mod = _load_calibration_module()
    report = mc_mod.run_calibration(trials=10000, tasks=50, seed=42)
    assert report.passed is True
    assert report.rademacher_null.vw_fwer <= 0.05
    assert report.rademacher_null.naive_max_fwer > 0.05
    assert report.heavy_tailed_cost_null.vw_fwer <= 0.05
    assert report.correlated_clustered_null.vw_fwer <= 0.05
    assert report.regressed_alternative.power is not None
    assert report.regressed_alternative.power >= 0.80
    assert report.regressed_alternative.early_stop_savings_pct is not None
    assert 40.0 <= report.regressed_alternative.early_stop_savings_pct <= 70.0
