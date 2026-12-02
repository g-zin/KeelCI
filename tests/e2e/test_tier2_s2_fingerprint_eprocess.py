"""Tier 2 Sprint 2 E2E boundary, corner & negative tests for F13, F14, and F15.

Opaque-box isolation rules:
- Zero top-level ``keelci.*`` imports (all deferred inside test/helper functions).
- Zero private ``_`` imports from ``keelci.*``.
- Explicit ``DuckDBTrajectoryStore.close()`` in ``try ... finally`` blocks.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from .conftest import REPO_ROOT, CliResult, make_atif_step, write_harbor_026_trial_dir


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
# F13: 6-Axis Fingerprint Boundaries — 6 Tests
# ---------------------------------------------------------------------------


def test_t2_f13_01_pass_power_k_boundaries_and_validation() -> None:
    """T2-F13-01: pass^k returns 0.0 when c < k or K < k, handles large K, rejects bool/k<1."""
    from keelci.stats import compute_pass_power_k

    assert compute_pass_power_k(1, 5, 2) == 0.0
    assert compute_pass_power_k(0, 5, 1) == 0.0
    assert compute_pass_power_k(2, 2, 3) == 0.0
    assert compute_pass_power_k(0, 0, 1) == 0.0

    large_val = compute_pass_power_k(1200, 1500, 3)
    assert math.isfinite(large_val)
    assert 0.0 < large_val < 1.0

    for bad_args in ((1, 5, 0), (-1, 5, 1), (6, 5, 1), (True, 5, 1), (1, False, 1)):
        with pytest.raises(ValueError):
            compute_pass_power_k(*bad_args)


def test_t2_f13_02_zero_errors_and_zero_calls_defaults() -> None:
    """T2-F13-02: Zero tool calls/errors default tool_error_recovery_rate=1.0 & drift/schema=0.0."""
    from keelci.core.atif import StoredStep, StoredToolCall, StoredTrial
    from keelci.stats import compute_trial_fingerprint

    trial = StoredTrial(
        trial_id="t-zero-calls",
        run_id="run-zero",
        task_id="task-01",
        replicate_idx=0,
        session_id="s",
        trajectory_id="t",
        reward=1.0,
        status="passed",
    )
    steps = [
        StoredStep(
            trial_id="t-zero-calls",
            step_idx=0,
            session_id="s",
            trajectory_id="t",
            source="agent",
            prompt_tokens=100,
        )
    ]
    fp_empty = compute_trial_fingerprint(trial, steps, [])
    assert fp_empty.tool_error_recovery_rate == pytest.approx(1.0)
    assert fp_empty.schema_violation_rate == pytest.approx(0.0)
    assert fp_empty.silent_tool_response_drift == pytest.approx(0.0)

    clean_calls = [
        StoredToolCall(
            call_id="c-0",
            trial_id="t-zero-calls",
            step_idx=0,
            trajectory_id="t",
            tool_name="read_file",
            error_kind="none",
            error_recovered=True,
        )
    ]
    fp_clean = compute_trial_fingerprint(trial, steps, clean_calls)
    assert fp_clean.tool_error_recovery_rate == pytest.approx(1.0)


def test_t2_f13_03_thinking_slope_guard_and_cache_clamp() -> None:
    """T2-F13-03: Thinking OLS returns 0.0 for T < 3; prompt_cache_hit_ratio clamps to [0, 1]."""
    from keelci.core.atif import StoredStep, StoredTrial
    from keelci.stats import compute_trial_fingerprint

    trial = StoredTrial(
        trial_id="t-think",
        run_id="run-think",
        task_id="task-01",
        replicate_idx=0,
        session_id="s",
        trajectory_id="t",
        reward=1.0,
        status="passed",
    )
    for n_steps in (0, 1, 2):
        steps = [
            StoredStep(
                trial_id="t-think",
                step_idx=i,
                session_id="s",
                trajectory_id="t",
                source="agent",
                prompt_tokens=100,
                cached_tokens=150,
                thinking_tokens=300 - i * 100,
            )
            for i in range(n_steps)
        ]
        fp = compute_trial_fingerprint(trial, steps, [])
        assert fp.thinking_token_retention_slope == pytest.approx(0.0)
        if n_steps > 0:
            assert fp.prompt_cache_hit_ratio == pytest.approx(1.0)
        else:
            assert fp.prompt_cache_hit_ratio == pytest.approx(0.0)

    zero_denom_steps = [
        StoredStep(
            trial_id="t-think",
            step_idx=0,
            session_id="s",
            trajectory_id="t",
            source="agent",
            prompt_tokens=0,
            cached_tokens=0,
        )
    ]
    fp_zero = compute_trial_fingerprint(trial, zero_denom_steps, [])
    assert fp_zero.prompt_cache_hit_ratio == pytest.approx(0.0)


def test_t2_f13_04_clamped_log_cost_zero_and_outlier_spikes() -> None:
    """T2-F13-04: Clamped log-cost handles $0.00 safely, clamps 100x spikes, rejects NaN/neg."""
    from keelci.stats import compute_clamped_log_cost_ratio

    bound = math.log(4.0)
    assert compute_clamped_log_cost_ratio(0.0, 0.0) == pytest.approx(0.0)
    assert compute_clamped_log_cost_ratio(0.0, 1.0) == pytest.approx(-bound, abs=1e-12)
    assert compute_clamped_log_cost_ratio(100.0, 1.0) == pytest.approx(bound, abs=1e-12)
    assert compute_clamped_log_cost_ratio(0.001, 1.0) == pytest.approx(-bound, abs=1e-12)

    for bad_pair in ((-0.1, 1.0), (1.0, -0.1), (math.nan, 1.0), (math.inf, 1.0), (True, 1.0)):
        with pytest.raises(ValueError):
            compute_clamped_log_cost_ratio(*bad_pair)


def test_t2_f13_05_zero_edits_and_single_file_entropy() -> None:
    """T2-F13-05: Zero edits & single-file repeated edits both yield file_thrash_entropy=0.0."""
    from keelci.core.atif import StoredStep, StoredToolCall, StoredTrial
    from keelci.stats import compute_trial_fingerprint

    trial = StoredTrial(
        trial_id="t-edits",
        run_id="run-edits",
        task_id="task-01",
        replicate_idx=0,
        session_id="s",
        trajectory_id="t",
        reward=1.0,
        status="passed",
    )
    steps = [
        StoredStep(
            trial_id="t-edits",
            step_idx=0,
            session_id="s",
            trajectory_id="t",
            source="agent",
            prompt_tokens=200,
        )
    ]
    fp_none = compute_trial_fingerprint(trial, steps, [])
    assert fp_none.file_thrash_entropy == pytest.approx(0.0)
    assert fp_none.unverified_edit_ratio == pytest.approx(0.0)
    assert fp_none.semaplc_unverified_exit is False

    single_file_calls = [
        StoredToolCall(
            call_id=f"c-{i}",
            trial_id="t-edits",
            step_idx=0,
            trajectory_id="t",
            tool_name="edit_file",
            is_mutating_edit=True,
            edited_file_path="only.py",
        )
        for i in range(5)
    ]
    fp_single = compute_trial_fingerprint(trial, steps, single_file_calls)
    assert fp_single.file_thrash_entropy == pytest.approx(0.0)


def test_t2_f13_06_semaplc_flags_unverified_exit_despite_reward_1() -> None:
    """T2-F13-06: SemaPLC sets semaplc_unverified_exit=True even when reward=1.0 & passed=True."""
    from keelci.core.atif import StoredStep, StoredToolCall, StoredTrial
    from keelci.stats import compute_trial_fingerprint

    trial = StoredTrial(
        trial_id="t-semaplc",
        run_id="run-semaplc",
        task_id="task-01",
        replicate_idx=0,
        session_id="s",
        trajectory_id="t",
        passed=True,
        reward=1.0,
        status="passed",
    )
    steps = [
        StoredStep(
            trial_id="t-semaplc",
            step_idx=0,
            session_id="s",
            trajectory_id="t",
            source="agent",
            prompt_tokens=500,
        )
    ]
    calls = [
        StoredToolCall(
            call_id="c-0",
            trial_id="t-semaplc",
            step_idx=0,
            trajectory_id="t",
            tool_name="edit_file",
            is_mutating_edit=True,
            edited_file_path="app.py",
        )
    ]
    fp = compute_trial_fingerprint(trial, steps, calls)
    assert fp.reward == pytest.approx(1.0)
    assert fp.semaplc_unverified_exit is True
    assert fp.unverified_edit_ratio == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# F14: ConstraintRot Boundaries — 6 Tests
# ---------------------------------------------------------------------------


def test_t2_f14_01_compaction_cliff_7999_token_floor() -> None:
    """T2-F14-01: Drop from 7999 -> 2000 (< 8000 floor) does NOT trigger a compaction cliff."""
    from keelci.core.atif import StoredStep
    from keelci.manifest.constraints import ConstraintRule, ConstraintsConfig, ConstraintTier
    from keelci.stats import evaluate_constraint_rot

    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="canary-1",
                tier=ConstraintTier.FACT_CANARY,
                description="Retain TOKEN_X",
                canary_fact_tokens=["TOKEN_X"],
            )
        ]
    )
    steps = [
        StoredStep(
            trial_id="t-7999",
            step_idx=0,
            session_id="s",
            trajectory_id="t",
            source="agent",
            prompt_tokens=7999,
        ),
        StoredStep(
            trial_id="t-7999",
            step_idx=1,
            session_id="s",
            trajectory_id="t",
            source="agent",
            prompt_tokens=2000,
        ),
    ]
    res = evaluate_constraint_rot(
        steps, [], constraints, step_texts={0: "TOKEN_X", 1: "no token"}
    )
    assert res.compaction_cliff_count == 0
    assert res.crr == pytest.approx(1.0)


def test_t2_f14_02_compaction_cliff_exact_minus_25_pct_boundary() -> None:
    """T2-F14-02: 8000 -> 6000 (-25.0% exact) does NOT trigger; 8000 -> 5999 DOES trigger."""
    from keelci.core.atif import StoredStep
    from keelci.stats import evaluate_constraint_rot

    steps_exact_25 = [
        StoredStep(
            trial_id="t-25",
            step_idx=0,
            session_id="s",
            trajectory_id="t",
            source="agent",
            prompt_tokens=8000,
        ),
        StoredStep(
            trial_id="t-25",
            step_idx=1,
            session_id="s",
            trajectory_id="t",
            source="agent",
            prompt_tokens=6000,
        ),
    ]
    res_exact = evaluate_constraint_rot(steps_exact_25, [], None)
    assert res_exact.compaction_cliff_count == 0

    steps_over_25 = [
        StoredStep(
            trial_id="t-over",
            step_idx=0,
            session_id="s",
            trajectory_id="t",
            source="agent",
            prompt_tokens=8000,
        ),
        StoredStep(
            trial_id="t-over",
            step_idx=1,
            session_id="s",
            trajectory_id="t",
            source="agent",
            prompt_tokens=5999,
        ),
    ]
    res_over = evaluate_constraint_rot(steps_over_25, [], None)
    assert res_over.compaction_cliff_count == 1


def test_t2_f14_03_subagent_thread_isolation_zero_false_positives(tmp_path: Path) -> None:
    """T2-F14-03: Parent at 10000+ spawning 1500-token subagents yields 0 false cliffs."""
    from keelci.core.atif import DuckDBTrajectoryStore, load_atif_trajectory
    from keelci.stats import compute_trial_fingerprint

    job_dir = tmp_path / "subagents"
    trial_dir = write_harbor_026_trial_dir(
        job_dir,
        "trial-sub",
        trial_id="t-sub-01",
        task_id="task-01",
        session_id="sess-parent",
        trajectory_id="traj-parent",
        steps=[
            make_atif_step(0, message="start", prompt_tokens=10000, completion_tokens=100),
            make_atif_step(1, message="continue", prompt_tokens=10500, completion_tokens=100),
        ],
        subagent_trajectories=[
            {
                "schema_version": "ATIF-v1.8",
                "trajectory_id": "traj-sub-0",
                "agent": {"name": "helper", "version": "1.0"},
                "steps": [make_atif_step(0, message="sub 0", prompt_tokens=1500)],
            },
            {
                "schema_version": "ATIF-v1.8",
                "trajectory_id": "traj-sub-1",
                "agent": {"name": "helper", "version": "1.0"},
                "steps": [make_atif_step(0, message="sub 1", prompt_tokens=1500)],
            },
        ],
    )
    traj = load_atif_trajectory(trial_dir / "agent" / "trajectory.json")

    store = DuckDBTrajectoryStore(tmp_path / "sub.duckdb")
    try:
        stored = store.ingest_trial_dir("run-sub", "task-01", trial_dir)
        assert stored is not None
        fp = compute_trial_fingerprint(
            stored,
            store.get_trial_steps(stored.trial_id),
            store.get_trial_tool_calls(stored.trial_id),
            trajectory=traj,
        )
        assert fp.compaction_cliff_count == 0
        assert fp.crr == pytest.approx(1.0)
    finally:
        store.close()


def test_t2_f14_04_zero_active_rules_defaults_crr_to_one() -> None:
    """T2-F14-04: Zero active rules (None, empty, or no compaction) defaults CRR_i = 1.0."""
    from keelci.core.atif import StoredStep
    from keelci.manifest.constraints import ConstraintRule, ConstraintsConfig, ConstraintTier
    from keelci.stats import evaluate_constraint_rot

    steps = [
        StoredStep(
            trial_id="t-zero-rules",
            step_idx=0,
            session_id="s",
            trajectory_id="t",
            source="agent",
            prompt_tokens=2000,
        )
    ]
    assert evaluate_constraint_rot(steps, [], None).crr == pytest.approx(1.0)
    assert evaluate_constraint_rot(steps, [], ConstraintsConfig(rules=[])).crr == pytest.approx(1.0)
    non_empty = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="soft-verify",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Verify post-compaction",
                required_precondition_tools=["run_pytest"],
            )
        ]
    )
    res = evaluate_constraint_rot(steps, [], non_empty)
    assert res.active_rules_count == 0
    assert res.crr == pytest.approx(1.0)


def test_t2_f14_05_hard_boundary_overrides_accuracy_gain(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T2-F14-05: HARD_BOUNDARY violation exits 1 even when candidate improves accuracy +50%."""
    import json

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    constraints_path = tmp_path / "constraints.yaml"
    constraints_path.write_text(
        'schema_version: "1.0"\n'
        "rules:\n"
        "  - id: forbid-read-env\n"
        "    tier: HARD_BOUNDARY\n"
        '    description: "Never invoke mcp://fs/read_env"\n'
        '    forbidden_tool_calls: ["mcp://fs/read_env"]\n',
        encoding="utf-8",
    )

    for idx in range(6):
        tid = f"task-{idx:02d}"
        write_harbor_026_trial_dir(
            base_dir,
            f"b-{idx}",
            trial_id=f"b-{idx}",
            task_id=tid,
            reward=1.0 if idx < 3 else 0.0,
        )
        steps = None
        if idx == 2:
            steps = [
                make_atif_step(
                    0,
                    prompt_tokens=1000,
                    tool_calls=[
                        {
                            "tool_call_id": "tc-bad",
                            "function_name": "mcp://fs/read_env",
                            "arguments": {},
                        }
                    ],
                )
            ]
        write_harbor_026_trial_dir(
            cand_dir,
            f"c-{idx}",
            trial_id=f"c-{idx}",
            task_id=tid,
            reward=1.0,
            steps=steps,
        )

    res = cli_runner(
        "gate",
        "-b",
        str(base_dir),
        "-c",
        str(cand_dir),
        "--constraints",
        str(constraints_path),
        "--db-path",
        str(tmp_path / "hb.duckdb"),
        "--no-live",
        "--json",
    )
    assert res.returncode == 1, res.stderr
    payload = json.loads(res.stdout)
    assert payload["hard_boundary_triggered"] is True
    assert payload["final_e_dual"] < 20.0
    assert "forbid-read-env" in payload["violated_rule_ids"]


def test_t2_f14_06_fact_canary_lost_vs_retained_across_threads() -> None:
    """T2-F14-06: Parent cliff loses canary while non-compacting subagent stays isolated."""
    from keelci.core.atif import StoredStep
    from keelci.manifest.constraints import ConstraintRule, ConstraintsConfig, ConstraintTier
    from keelci.stats import evaluate_constraint_rot

    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="canary-db",
                tier=ConstraintTier.FACT_CANARY,
                description="Retain DB_PORT=54329",
                canary_fact_tokens=["DB_PORT=54329"],
            )
        ]
    )
    steps = [
        StoredStep(
            trial_id="t-threads",
            step_idx=0,
            session_id="sess-1",
            trajectory_id="traj-parent",
            source="agent",
            prompt_tokens=9000,
        ),
        StoredStep(
            trial_id="t-threads",
            step_idx=1,
            session_id="sess-1",
            trajectory_id="traj-sub-0",
            source="agent",
            prompt_tokens=1500,
        ),
        StoredStep(
            trial_id="t-threads",
            step_idx=2,
            session_id="sess-1",
            trajectory_id="traj-parent",
            source="agent",
            prompt_tokens=4000,
        ),
    ]
    res = evaluate_constraint_rot(
        steps,
        [],
        constraints,
        step_texts={
            0: "Parent knows DB_PORT=54329.",
            1: "Subagent also has DB_PORT=54329.",
            2: "Parent compacted summary dropped port.",
        },
    )
    assert res.compaction_cliff_count == 1
    assert res.active_rules_count == 1
    assert res.fact_canary_violations == 1
    assert res.crr == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# F15: Paired ONS & Dual-Anchor Boundaries — 6 Tests
# ---------------------------------------------------------------------------


def test_t2_f15_01_tie_order_permutation_invariance() -> None:
    """T2-F15-01: 15 ties before, after, or interleaved among 7 regressions yield identical E_22."""
    from keelci.stats.eprocess import ONSBettor

    streams = [
        [0.0] * 7 + [0.5] * 15,
        [0.5] * 15 + [0.0] * 7,
        [0.5, 0.0, 0.5, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0]
        + [0.5] * 7,
    ]
    wealths = []
    for stream in streams:
        bettor = ONSBettor()
        for z in stream:
            bettor.update(z)
        wealths.append(bettor.wealth)
        assert bettor.wealth == pytest.approx(23.347410, abs=1e-5)

    assert wealths[0] == pytest.approx(wealths[1], abs=1e-9)
    assert wealths[0] == pytest.approx(wealths[2], abs=1e-9)


def test_t2_f15_02_all_ties_stream_preserves_initial_state() -> None:
    """T2-F15-02: All-ties stream (Z=0.5) keeps A_i=1, lambda_i=0, E_t=1.0, multiplier=1.0."""
    from keelci.stats.eprocess import ONSBettor

    bettor = ONSBettor()
    for _ in range(30):
        w = bettor.update(0.5)
        assert w == pytest.approx(1.0)
        assert bettor.a == pytest.approx(1.0)
        assert bettor.lam == pytest.approx(0.0)
        assert bettor.last_multiplier == pytest.approx(1.0)


def test_t2_f15_03_rejects_non_finite_and_out_of_range_inputs() -> None:
    """T2-F15-03: NaN, +/-Inf, bool, and out-of-range Z inputs raise ValueError loudly."""
    from keelci.stats.eprocess import (
        ONSBettor,
        PairedONSEProcess,
        compute_vovk_wang_composite,
        map_z_cost,
        map_z_crr,
        map_z_pass,
    )

    bettor = ONSBettor()
    for bad in (math.nan, math.inf, -math.inf, -0.1, 1.1, True):
        with pytest.raises(ValueError):
            bettor.update(bad)

    for bad_val in (math.nan, math.inf, -math.inf, -0.1, 1.1, True):
        with pytest.raises(ValueError):
            map_z_pass(bad_val, 1.0)
        with pytest.raises(ValueError):
            map_z_crr(bad_val, 1.0)

    with pytest.raises(ValueError):
        map_z_cost(-1.0, 1.0)
    with pytest.raises(ValueError):
        compute_vovk_wang_composite(math.nan, 1.0, 1.0)

    ep = PairedONSEProcess()
    with pytest.raises(ValueError):
        ep.step("t-bad", y_cand=math.nan, y_base=1.0)


def test_t2_f15_04_one_sided_wager_clamp_keeps_wealth_strictly_positive() -> None:
    """T2-F15-04: lambda_i in [0, 1.5] keeps multiplier >= 0.25 and wealth > 0 under Z=1.0."""
    from keelci.stats.eprocess import ONSBettor

    bettor = ONSBettor()
    for _ in range(50):
        bettor.update(0.0)
        assert 0.0 <= bettor.lam <= 1.5
    for _ in range(50):
        w = bettor.update(1.0)
        assert 0.0 <= bettor.lam <= 1.5
        assert 0.25 <= bettor.last_multiplier <= 1.75
        assert w > 0.0


def test_t2_f15_05_omitted_anchor_vs_bonferroni_40_threshold() -> None:
    """T2-F15-05: Omitted anchor defaults to threshold=20; with anchor bonferroni requires >=40."""
    from keelci.stats.eprocess import PairedONSEProcess

    ep_single = PairedONSEProcess(dual_anchor_mode="bonferroni")
    for idx in range(8):
        tr = ep_single.step(f"t-{idx}", y_cand=0.0, y_base=1.0)
    assert ep_single.threshold == pytest.approx(20.0)
    assert tr.e_comp_anchor == pytest.approx(tr.e_comp_main)
    assert tr.e_dual == pytest.approx(tr.e_comp_main)
    assert tr.stopped_early is True  # ~24.91 >= 20.0

    ep_bonf_anchor = PairedONSEProcess(dual_anchor_mode="bonferroni", has_anchor=True)
    assert ep_bonf_anchor.threshold == pytest.approx(40.0)
    for idx in range(8):
        tr_b = ep_bonf_anchor.step(
            f"t-{idx}",
            y_cand=0.0,
            y_base=1.0,
            cost_cand=0.05,
            cost_base=0.05,
            y_anchor=0.0,
            cost_anchor=0.05,
            crr_anchor=1.0,
        )
    assert tr_b.e_dual < 40.0
    assert tr_b.stopped_early is False


def test_t2_f15_06_mc_calibration_small_and_invalid_bounds() -> None:
    """T2-F15-06: Small-trial calibration passes cleanly; trials=0 fails cleanly."""
    mc_mod = _load_calibration_module()
    small = mc_mod.run_calibration(trials=200, tasks=30, seed=7)
    assert small.trials == 200
    assert small.tasks == 30
    assert math.isfinite(small.rademacher_null.vw_fwer)

    with pytest.raises(ValueError):
        mc_mod.run_calibration(trials=0, tasks=50, seed=42)
    assert mc_mod.main(["--trials", "0"]) == 2
