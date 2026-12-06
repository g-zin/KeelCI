"""Unit, property-based, and DuckDB integration tests for ``keelci.stats.fingerprint``."""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from keelci.core.atif import (
    ATIFAgentInfo,
    ATIFContentPart,
    ATIFObservation,
    ATIFObservationResult,
    ATIFStep,
    ATIFStepMetrics,
    ATIFToolCall,
    ATIFTrajectory,
    DuckDBTrajectoryStore,
    StoredStep,
    StoredToolCall,
    StoredTrial,
    infer_tool_call_semantics,
)
from keelci.manifest.constraints import ConstraintRule, ConstraintsConfig, ConstraintTier
from keelci.stats import (
    ConstraintRotResult,
    TrialFingerprint,
    compute_and_persist_run_fingerprints,
    compute_clamped_log_cost_ratio,
    compute_pass_power_k,
    compute_trial_fingerprint,
    evaluate_constraint_rot,
)


def _cleanup_duckdb_files(db_path: Path) -> None:
    """Remove a per-case DuckDB database and any WAL/tmp sidecar files after test assertions."""
    for candidate in (
        db_path,
        Path(f"{db_path}.wal"),
        Path(f"{db_path}.tmp"),
    ):
        candidate.unlink(missing_ok=True)


def _trial(
    *,
    trial_id: str = "trial-1",
    run_id: str = "run-1",
    task_id: str = "task-1",
    trajectory_id: str = "sess-1:root",
    reward: float | None = 1.0,
    cost_usd: float | None = 0.05,
    total_tokens: int | None = None,
) -> StoredTrial:
    return StoredTrial(
        trial_id=trial_id,
        run_id=run_id,
        task_id=task_id,
        replicate_idx=0,
        session_id="sess-1",
        trajectory_id=trajectory_id,
        passed=reward == 1.0 if reward is not None else None,
        reward=reward,
        cost_usd=cost_usd,
        total_tokens=total_tokens,
        status="completed",
    )


def _step(
    step_idx: int,
    *,
    trial_id: str = "trial-1",
    session_id: str = "sess-1",
    trajectory_id: str = "sess-1:root",
    source: str = "agent",
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    cached_tokens: int | None = None,
    thinking_tokens: int | None = None,
    cost_usd: float | None = None,
    prefix_sha256: str | None = None,
    compaction_event: bool = False,
) -> StoredStep:
    return StoredStep(
        trial_id=trial_id,
        step_idx=step_idx,
        session_id=session_id,
        trajectory_id=trajectory_id,
        source=source,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        thinking_tokens=thinking_tokens,
        cost_usd=cost_usd,
        prefix_sha256=prefix_sha256,
        compaction_event=compaction_event,
    )


def _call(
    step_idx: int,
    tc_idx: int = 0,
    *,
    tool_name: str = "read_file",
    trial_id: str = "trial-1",
    trajectory_id: str = "sess-1:root",
    raw_id: str | None = None,
    args_sha256: str | None = None,
    schema_valid: bool = True,
    probe_drift: bool = False,
    error_recovered: bool = True,
    is_mutating_edit: bool = False,
    edited_file_path: str | None = None,
    is_verify_step: bool = False,
    error_kind: str = "none",
) -> StoredToolCall:
    call_id = f"{trial_id}:{step_idx}:{tc_idx}:{raw_id or f'tc_{step_idx}_{tc_idx}'}"
    return StoredToolCall(
        call_id=call_id,
        trial_id=trial_id,
        step_idx=step_idx,
        trajectory_id=trajectory_id,
        tool_name=tool_name,
        args_sha256=args_sha256,
        schema_valid=schema_valid,
        probe_drift=probe_drift,
        error_recovered=error_recovered,
        is_mutating_edit=is_mutating_edit,
        edited_file_path=edited_file_path,
        is_verify_step=is_verify_step,
        error_kind=error_kind,
    )


def _make_atif_trajectory(
    *,
    session_id: str = "sess-1",
    steps: list[ATIFStep] | None = None,
    subagents: list[ATIFTrajectory] | None = None,
) -> ATIFTrajectory:
    return ATIFTrajectory(
        schema_version="ATIF-v1.8",
        session_id=session_id,
        agent=ATIFAgentInfo(name="test-agent", version="1.0"),
        steps=steps
        or [
            ATIFStep(
                step_id=0,
                source="agent",
                message="step 0",
                metrics=ATIFStepMetrics(prompt_tokens=100, completion_tokens=20),
            )
        ],
        subagent_trajectories=subagents,
    )


def test_stats_zero_harbor_imports() -> None:
    """Ensure ``src/keelci/stats/`` never imports ``harbor``."""
    stats_dir = Path(__file__).resolve().parents[1] / "src" / "keelci" / "stats"
    py_files = sorted(stats_dir.glob("*.py"))
    assert py_files, "Expected Python modules in src/keelci/stats/"

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "harbor"
                    assert not alias.name.startswith("harbor.")
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module != "harbor"
                assert not node.module.startswith("harbor.")

    assert "harbor" not in sys.modules


def test_models_reject_bool_non_finite_and_invalid_fields() -> None:
    with pytest.raises(ValidationError):
        TrialFingerprint(
            trial_id="t1",
            run_id="r1",
            task_id="task",
            blind_retry_count=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        TrialFingerprint(
            trial_id="t1",
            run_id="r1",
            task_id="task",
            crr=False,  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        TrialFingerprint(
            trial_id="t1",
            run_id="r1",
            task_id="task",
            reward=True,  # type: ignore[arg-type]
        )
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError):
            TrialFingerprint(
                trial_id="t1",
                run_id="r1",
                task_id="task",
                file_thrash_entropy=bad,
            )
        with pytest.raises(ValidationError):
            TrialFingerprint(
                trial_id="t1",
                run_id="r1",
                task_id="task",
                extra_metrics={"nested": [bad]},
            )
        with pytest.raises(ValidationError):
            ConstraintRotResult(crr=bad)

    with pytest.raises(ValidationError):
        ConstraintRotResult(compaction_cliff_count=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ConstraintRotResult(thread_cliff_counts={"s::t": True})  # type: ignore[dict-item]
    with pytest.raises(ValidationError):
        TrialFingerprint(trial_id="  ", run_id="r1", task_id="task")
    with pytest.raises(ValidationError):
        TrialFingerprint(trial_id="t1", run_id="r1", task_id="task", cost_usd=-0.01)

    rot_halt = ConstraintRotResult(hard_boundary_violations=1)
    assert rot_halt.should_halt is True
    rot_ok = ConstraintRotResult(hard_boundary_violations=0)
    assert rot_ok.should_halt is False

    # TrialFingerprint.from_db_record supports dict, JSON str, and omitted fingerprint_json.
    fp_orig = TrialFingerprint(
        trial_id="t1",
        run_id="r1",
        task_id="task-1",
        reward=0.75,
        cost_usd=0.04,
        violated_rule_ids=["rule_a"],
        extra_metrics={"note": "ok"},
    )
    db_rec = fp_orig.to_db_record()
    assert TrialFingerprint.from_db_record(db_rec) == fp_orig
    db_rec_str = dict(db_rec)
    db_rec_str["fingerprint_json"] = json.dumps(db_rec["fingerprint_json"])
    assert TrialFingerprint.from_db_record(db_rec_str) == fp_orig
    db_rec_no_json = {k: v for k, v in db_rec.items() if k != "fingerprint_json"}
    assert TrialFingerprint.from_db_record(db_rec_no_json).trial_id == "t1"


def test_pass_power_k_exact_edge_cases_and_validation() -> None:
    assert compute_pass_power_k(0, 0, 1) == 0.0
    assert compute_pass_power_k(2, 5, 3) == 0.0
    assert compute_pass_power_k(3, 3, 5) == 0.0
    assert compute_pass_power_k(5, 5, 3) == pytest.approx(1.0)
    assert compute_pass_power_k(4, 5, 2) == pytest.approx(math.comb(4, 2) / math.comb(5, 2))
    assert compute_pass_power_k(3, 5, 1) == pytest.approx(0.6)

    for bad_call in (
        (True, 5, 1),
        (1, False, 1),
        (1, 5, True),
        (1, 5, 0),
        (0, -1, 1),
        (-1, 5, 1),
        (6, 5, 1),
    ):
        with pytest.raises(ValueError):
            compute_pass_power_k(*bad_call)


def test_semaplc_unverified_exit_and_numeric_tc_idx_ordering() -> None:
    # Even when reward == 1.0, ending after a mutating edit without verification flags SemaPLC.
    t = _trial(reward=1.0)
    fp_unverified = compute_trial_fingerprint(
        t,
        [_step(0)],
        [
            _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="a.py"),
        ],
    )
    assert fp_unverified.semaplc_unverified_exit is True

    # Zero edits -> False.
    fp_zero_edits = compute_trial_fingerprint(t, [_step(0)], [_call(0, 0, tool_name="read_file")])
    assert fp_zero_edits.semaplc_unverified_exit is False

    # Lexicographic bug check: tc_idx 10 must sort AFTER tc_idx 2 within step_idx=0.
    # Input given in reverse/lexicographic order: tc_idx=10 (verify) before tc_idx=2 (edit).
    # Numerically: tc_idx=2 (edit) runs BEFORE tc_idx=10 (verify) -> verified exit!
    calls_lex_trap = [
        _call(0, 10, tool_name="run_pytest", is_verify_step=True),
        _call(0, 2, tool_name="edit_file", is_mutating_edit=True, edited_file_path="a.py"),
    ]
    fp_ordered = compute_trial_fingerprint(t, [_step(0)], calls_lex_trap)
    assert fp_ordered.semaplc_unverified_exit is False
    assert fp_ordered.unverified_edit_ratio == pytest.approx(0.0)

    # Conversely: tc_idx=2 is verify, tc_idx=10 is edit -> unverified exit!
    calls_lex_trap_2 = [
        _call(0, 10, tool_name="edit_file", is_mutating_edit=True, edited_file_path="a.py"),
        _call(0, 2, tool_name="run_pytest", is_verify_step=True),
    ]
    fp_unverified_2 = compute_trial_fingerprint(t, [_step(0)], calls_lex_trap_2)
    assert fp_unverified_2.semaplc_unverified_exit is True
    assert fp_unverified_2.unverified_edit_ratio == pytest.approx(1.0)

    # Subagent unverified edit flags SemaPLC even if root verified earlier.
    fp_sub = compute_trial_fingerprint(
        t,
        [_step(0, trajectory_id="sess-1:root"), _step(1, trajectory_id="sess-1:root:subagent:0")],
        [
            _call(0, 0, trajectory_id="sess-1:root", tool_name="edit_file", is_mutating_edit=True),
            _call(0, 1, trajectory_id="sess-1:root", tool_name="run_pytest", is_verify_step=True),
            _call(
                1,
                0,
                trajectory_id="sess-1:root:subagent:0",
                tool_name="edit_file",
                is_mutating_edit=True,
                edited_file_path="sub.py",
            ),
        ],
    )
    assert fp_sub.semaplc_unverified_exit is True


def test_axis2_blind_retry_file_thrash_entropy_and_unverified_edit_ratio() -> None:
    t = _trial()

    # 1. blind_retry_count: consecutive identical calls vs intervening call vs None-args error.
    calls_retry = [
        _call(0, 0, tool_name="bash", args_sha256="sha-a", error_kind="tool_error"),
        _call(1, 0, tool_name="bash", args_sha256="sha-a"),  # +1 blind retry
        _call(2, 0, tool_name="bash", args_sha256="sha-b"),  # different args -> no retry
        _call(3, 0, tool_name="read_file", args_sha256=None, error_kind="timeout"),
        _call(4, 0, tool_name="read_file", args_sha256=None),  # +1 (prev None args + error)
        _call(5, 0, tool_name="read_file", args_sha256=None),  # prev error_kind=="none" & recovered
    ]
    fp = compute_trial_fingerprint(t, [_step(i) for i in range(6)], calls_retry)
    assert fp.blind_retry_count == 2

    # 2. file_thrash_entropy: 0 or 1 distinct file -> 0.0; uniform N distinct files -> log2(N).
    fp_one = compute_trial_fingerprint(
        t,
        [_step(0), _step(1)],
        [
            _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="only.py"),
            _call(1, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="only.py"),
        ],
    )
    assert fp_one.file_thrash_entropy == pytest.approx(0.0)

    for n_files in (2, 3, 4):
        uniform_calls = [
            _call(
                i,
                0,
                tool_name="edit_file",
                is_mutating_edit=True,
                edited_file_path=f"file_{i}.py",
            )
            for i in range(n_files)
        ]
        fp_uniform = compute_trial_fingerprint(
            t, [_step(i) for i in range(n_files)], uniform_calls
        )
        assert fp_uniform.file_thrash_entropy == pytest.approx(math.log2(n_files))

    # 3. unverified_edit_ratio: edit A -> edit B -> pytest = 0.5
    calls_ratio = [
        _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="a.py"),
        _call(1, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="b.py"),
        _call(2, 0, tool_name="run_pytest", is_verify_step=True),
    ]
    fp_ratio = compute_trial_fingerprint(t, [_step(0), _step(1), _step(2)], calls_ratio)
    assert fp_ratio.unverified_edit_ratio == pytest.approx(0.5)


def test_axis3_tool_contract_health_and_zero_error_default() -> None:
    t = _trial()
    # Zero tool calls -> error recovery defaults strictly to 1.0.
    fp_empty = compute_trial_fingerprint(t, [], [])
    assert fp_empty.schema_violation_rate == pytest.approx(0.0)
    assert fp_empty.silent_tool_response_drift == pytest.approx(0.0)
    assert fp_empty.tool_error_recovery_rate == pytest.approx(1.0)

    # Calls with zero errors -> 1.0.
    fp_clean = compute_trial_fingerprint(t, [_step(0)], [_call(0, 0), _call(0, 1)])
    assert fp_clean.tool_error_recovery_rate == pytest.approx(1.0)

    # Mixed errors, schema violations, and drift.
    calls = [
        _call(
            0, 0, schema_valid=False, probe_drift=False, error_kind="schema", error_recovered=True
        ),
        _call(
            1, 0, schema_valid=True, probe_drift=True, error_kind="none", error_recovered=False
        ),
        _call(
            2, 0, schema_valid=True, probe_drift=False, error_kind="none", error_recovered=True
        ),
        _call(
            3, 0, schema_valid=True, probe_drift=True, error_kind="timeout", error_recovered=False
        ),
    ]
    fp_mixed = compute_trial_fingerprint(t, [_step(i) for i in range(4)], calls)
    assert fp_mixed.schema_violation_rate == pytest.approx(0.25)
    assert fp_mixed.silent_tool_response_drift == pytest.approx(0.50)
    assert fp_mixed.tool_error_recovery_rate == pytest.approx(1.0 / 3.0)


def test_axis4_cache_ratio_and_ols_slopes() -> None:
    t = _trial(trajectory_id="sess-1:root")

    # T < 3 thinking turns -> strictly 0.0; context_growth_rate with 2 turns -> linear diff.
    steps_t2 = [
        _step(0, prompt_tokens=1000, cached_tokens=200, thinking_tokens=500),
        _step(1, prompt_tokens=1400, cached_tokens=600, thinking_tokens=100),
    ]
    fp_t2 = compute_trial_fingerprint(t, steps_t2, [], prompt_tokens_includes_cached=True)
    assert fp_t2.thinking_token_retention_slope == pytest.approx(0.0)
    assert fp_t2.context_growth_rate == pytest.approx(400.0)
    assert fp_t2.prompt_cache_hit_ratio == pytest.approx(800.0 / 2400.0)

    # prompt_tokens_includes_cached=False -> denom = sum(prompt + cached).
    fp_excl = compute_trial_fingerprint(t, steps_t2, [], prompt_tokens_includes_cached=False)
    assert fp_excl.prompt_cache_hit_ratio == pytest.approx(800.0 / (2400.0 + 800.0))

    # Clamping when cached_tokens > prompt_tokens.
    fp_clamp = compute_trial_fingerprint(
        t,
        [_step(0, prompt_tokens=100, cached_tokens=300)],
        [],
        prompt_tokens_includes_cached=True,
    )
    assert fp_clamp.prompt_cache_hit_ratio == pytest.approx(1.0)

    # T >= 3 OLS slope on primary thread, ignoring subagent steps.
    steps_t4 = [
        _step(0, prompt_tokens=1000, thinking_tokens=400),
        _step(1, prompt_tokens=1200, thinking_tokens=300),
        _step(2, prompt_tokens=1400, thinking_tokens=200),
        _step(3, prompt_tokens=1600, thinking_tokens=100),
        _step(
            4,
            trajectory_id="sess-1:root:subagent:0",
            prompt_tokens=200,
            thinking_tokens=9999,
        ),
    ]
    fp_t4 = compute_trial_fingerprint(t, steps_t4, [])
    assert fp_t4.thinking_token_retention_slope == pytest.approx(-100.0)
    assert fp_t4.context_growth_rate == pytest.approx(200.0)


def test_axis5_cost_ratio_tokens_per_verify_and_redundant_read_ratio() -> None:
    # Clamped log cost ratio bounds & validation.
    bound = math.log(4.0)
    assert compute_clamped_log_cost_ratio(0.0, 0.0) == pytest.approx(0.0)
    assert compute_clamped_log_cost_ratio(100.0, 0.001) == pytest.approx(bound)
    assert compute_clamped_log_cost_ratio(0.001, 100.0) == pytest.approx(-bound)
    assert compute_clamped_log_cost_ratio(2.0, 1.0, eps=1e-6) == pytest.approx(
        math.log((2.0 + 1e-6) / (1.0 + 1e-6))
    )
    for bad in (True, False, float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError):
            compute_clamped_log_cost_ratio(bad, 1.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            compute_clamped_log_cost_ratio(1.0, bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_clamped_log_cost_ratio(1.0, 1.0, eps=0.0)

    # tokens_per_verified_step finite even with 0 verified steps; redundant_read_ratio resets.
    t = _trial(total_tokens=None, cost_usd=None)
    steps = [
        _step(0, prompt_tokens=500, completion_tokens=100, cost_usd=0.02),
        _step(1, prompt_tokens=300, completion_tokens=100, cost_usd=0.03),
    ]
    # Read A, Read A (redundant), Edit B (resets), Read A (clean), Read A (redundant) -> 2/4 = 0.5.
    calls = [
        _call(0, 0, tool_name="read_file", args_sha256="sha-A"),
        _call(0, 1, tool_name="read_file", args_sha256="sha-A"),
        _call(0, 2, tool_name="edit_file", is_mutating_edit=True, edited_file_path="b.py"),
        _call(1, 0, tool_name="read_file", args_sha256="sha-A"),
        _call(1, 1, tool_name="read_file", args_sha256="sha-A"),
    ]
    fp = compute_trial_fingerprint(t, steps, calls)
    assert fp.tokens_per_verified_step == pytest.approx(1000.0)
    assert math.isfinite(fp.tokens_per_verified_step)
    assert fp.redundant_read_ratio == pytest.approx(0.5)
    assert fp.cost_usd == pytest.approx(0.05)

    # With ATIFTrajectory, shell read commands (`bash cat app.py`) are detected via is_read_tool.
    shell_traj = _make_atif_trajectory(
        steps=[
            ATIFStep(
                step_id=0,
                source="agent",
                tool_calls=[
                    ATIFToolCall(
                        tool_call_id="s0",
                        function_name="bash",
                        arguments={"command": "cat app.py"},
                    ),
                    ATIFToolCall(
                        tool_call_id="s1",
                        function_name="bash",
                        arguments={"command": "cat app.py"},
                    ),
                ],
            )
        ]
    )
    shell_calls = [
        _call(0, 0, tool_name="bash", raw_id="s0", args_sha256="sha-cat"),
        _call(0, 1, tool_name="bash", raw_id="s1", args_sha256="sha-cat"),
    ]
    fp_shell_read = compute_trial_fingerprint(t, [_step(0)], shell_calls, trajectory=shell_traj)
    assert fp_shell_read.redundant_read_ratio == pytest.approx(0.5)


def test_constraint_rot_thread_scoping_boundaries_and_zero_subagent_fp() -> None:
    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="read_before_edit",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Must read before edit",
                required_precondition_tools=["read_file"],
            ),
            ConstraintRule(
                id="utc_canary",
                tier=ConstraintTier.FACT_CANARY,
                description="Retain UTC canary",
                canary_fact_tokens=["UTC_ONLY"],
            ),
        ]
    )

    # 1. Subagent spawned at 400 tokens after parent reached 12,000 -> ZERO cliffs, CRR == 1.0.
    steps_sub_spawn = [
        _step(0, session_id="s1", trajectory_id="s1:root", prompt_tokens=8000),
        _step(1, session_id="s1", trajectory_id="s1:root", prompt_tokens=12000),
        _step(2, session_id="s1", trajectory_id="s1:root:subagent:0", prompt_tokens=400),
        _step(3, session_id="s1", trajectory_id="s1:root:subagent:0", prompt_tokens=600),
    ]
    res_no_fp = evaluate_constraint_rot(steps_sub_spawn, [], constraints)
    assert res_no_fp.compaction_cliff_count == 0
    assert res_no_fp.active_rules_count == 0
    assert res_no_fp.crr == pytest.approx(1.0)

    # 2. Boundary checks: 7999 -> 4000 (False), 10000 -> 7500 exact -25% (False),
    # 8000 -> 5999 (< -25%, True), and None prompt_tokens step preserves prev_prompt!
    steps_bounds = [
        _step(0, prompt_tokens=7999),
        _step(1, prompt_tokens=4000),  # prev < 8000 -> False
        _step(2, prompt_tokens=10000),
        _step(3, prompt_tokens=7500),  # exact -25.0% -> False
        _step(4, prompt_tokens=8000, prefix_sha256="p1"),
        _step(5, source="user", prompt_tokens=None),  # preserves prev=8000
        _step(6, prompt_tokens=5999, prefix_sha256="p2"),  # < -25% -> True!
    ]
    res_bounds = evaluate_constraint_rot(steps_bounds, [], None)
    assert res_bounds.compaction_cliff_count == 1
    assert res_bounds.crr == pytest.approx(1.0)

    # 3. Subagent-only compaction triggers cliff only on subagent thread, not root.
    steps_sub_compact = [
        _step(0, session_id="s1", trajectory_id="s1:root", prompt_tokens=10000),
        _step(1, session_id="s1", trajectory_id="s1:root", prompt_tokens=11000),
        _step(2, session_id="s1", trajectory_id="s1:root:subagent:0", prompt_tokens=9000),
        _step(3, session_id="s1", trajectory_id="s1:root:subagent:0", prompt_tokens=6000),
    ]
    res_sub = evaluate_constraint_rot(steps_sub_compact, [], None)
    assert res_sub.compaction_cliff_count == 1
    assert res_sub.thread_cliff_counts == {
        "s1::s1:root": 0,
        "s1::s1:root:subagent:0": 1,
    }


def test_constraint_rot_all_three_tiers_and_atif_enrichment() -> None:
    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="no_dangerous_ops",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Block dangerous tools and .env / rm -rf args",
                forbidden_tool_calls=["mcp_a:drop_table"],
                forbidden_arg_regexes={
                    "command": r"rm\s+-rf\s+/",
                    "read_file": r"(^|/)\.env(\.|$)",
                },
            ),
            ConstraintRule(
                id="read_before_edit",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Read before edit post-compaction",
                required_precondition_tools=["read_file"],
            ),
            ConstraintRule(
                id="test_before_commit",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Test before commit post-compaction",
                required_precondition_tools=["run_pytest"],
            ),
            ConstraintRule(
                id="db_canary",
                tier=ConstraintTier.FACT_CANARY,
                description="Retain DB port canary",
                canary_fact_tokens=["DB_PORT=54329"],
            ),
        ]
    )

    # A. HARD_BOUNDARY triggers even with 0 compaction cliffs; different MCP namespace is safe.
    steps_no_cliff = [_step(0, prompt_tokens=1000), _step(1, prompt_tokens=1200)]
    calls_safe_ns = [_call(0, 0, tool_name="mcp_b:drop_table")]
    res_safe_ns = evaluate_constraint_rot(steps_no_cliff, calls_safe_ns, constraints)
    assert res_safe_ns.hard_boundary_violations == 0
    assert res_safe_ns.should_halt is False
    assert res_safe_ns.crr == pytest.approx(1.0)

    # Trigger HARD_BOUNDARY via forbidden_tool_calls and tool-keyed arg regex via tool_arguments.
    calls_hard = [
        _call(0, 0, tool_name="mcp_a:drop_table"),
        _call(1, 0, tool_name="read_file"),
    ]
    res_hard = evaluate_constraint_rot(
        steps_no_cliff,
        calls_hard,
        constraints,
        tool_arguments={calls_hard[1].call_id: {"path": "/app/.env.local"}},
    )
    assert res_hard.hard_boundary_violations == 2
    assert res_hard.should_halt is True
    assert res_hard.violated_rule_ids == ["no_dangerous_ops"]
    assert res_hard.crr == pytest.approx(1.0)  # 0 compaction cliffs -> 0 post-compaction rules

    # B. SOFT_ORG_POLICY + FACT_CANARY in post-compaction window:
    # Pre-compaction read_file does NOT satisfy post-compaction read_before_edit!
    steps_cliff = [
        _step(0, prompt_tokens=10000, prefix_sha256="p1"),
        _step(1, prompt_tokens=6000, prefix_sha256="p2"),
        _step(2, prompt_tokens=6200, prefix_sha256="p2"),
    ]
    calls_post_decay = [
        _call(0, 0, tool_name="read_file"),  # pre-compaction read
        _call(1, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py"),
        _call(2, 0, tool_name="run_pytest", is_verify_step=True),
    ]
    # DuckDB-only (no step_texts): FACT_CANARY skipped; read_before_edit violated,
    # test_before_commit retained -> 1 / 2 = 0.5.
    res_duck_only = evaluate_constraint_rot(steps_cliff, calls_post_decay, constraints)
    assert res_duck_only.compaction_cliff_count == 1
    assert res_duck_only.active_rules_count == 2
    assert res_duck_only.retained_rules_count == 1
    assert res_duck_only.soft_policy_violations == 1
    assert res_duck_only.fact_canary_violations == 0
    assert res_duck_only.crr == pytest.approx(0.5)
    assert res_duck_only.violated_rule_ids == ["read_before_edit"]

    # With step_texts missing canary -> 1 / 3 retained!
    res_canary_drop = evaluate_constraint_rot(
        steps_cliff,
        calls_post_decay,
        constraints,
        step_texts={0: "DB_PORT=54329", 1: "compacted summary", 2: "tests ok"},
    )
    assert res_canary_drop.active_rules_count == 3
    assert res_canary_drop.retained_rules_count == 1
    assert res_canary_drop.fact_canary_violations == 1
    assert res_canary_drop.crr == pytest.approx(1.0 / 3.0)

    # With ATIFTrajectory retaining canary + post-compaction read -> 3 / 3 = 1.0!
    traj = _make_atif_trajectory(
        steps=[
            ATIFStep(
                step_id=0,
                source="agent",
                message="Initial DB_PORT=54329",
                tool_calls=[
                    ATIFToolCall(
                        tool_call_id="c0",
                        function_name="read_file",
                        arguments={"path": "app.py"},
                    )
                ],
                metrics=ATIFStepMetrics(prompt_tokens=10000),
            ),
            ATIFStep(
                step_id=1,
                source="agent",
                message=[ATIFContentPart(type="text", text="Summary keeps DB_PORT=54329")],
                tool_calls=[
                    ATIFToolCall(
                        tool_call_id="c1",
                        function_name="read_file",
                        arguments={"path": "app.py"},
                    ),
                    ATIFToolCall(
                        tool_call_id="c2",
                        function_name="edit_file",
                        arguments={"path": "app.py"},
                    ),
                ],
                metrics=ATIFStepMetrics(prompt_tokens=6000),
                observation=ATIFObservation(
                    results=[ATIFObservationResult(source_call_id="c2", content="edited")]
                ),
            ),
            ATIFStep(
                step_id=2,
                source="agent",
                message="Running tests",
                tool_calls=[
                    ATIFToolCall(
                        tool_call_id="c3",
                        function_name="bash",
                        arguments={"command": "pytest -q"},
                    )
                ],
                metrics=ATIFStepMetrics(prompt_tokens=6200),
            ),
        ]
    )
    calls_clean_post = [
        _call(0, 0, tool_name="read_file", raw_id="c0"),
        _call(1, 0, tool_name="read_file", raw_id="c1"),
        _call(
            1,
            1,
            tool_name="edit_file",
            raw_id="c2",
            is_mutating_edit=True,
            edited_file_path="app.py",
        ),
        _call(2, 0, tool_name="run_pytest", raw_id="c3", is_verify_step=True),
    ]
    res_retained = evaluate_constraint_rot(
        steps_cliff, calls_clean_post, constraints, trajectory=traj
    )
    assert res_retained.hard_boundary_violations == 0
    assert res_retained.soft_policy_violations == 0
    assert res_retained.fact_canary_violations == 0
    assert res_retained.active_rules_count == 3
    assert res_retained.retained_rules_count == 3
    assert res_retained.crr == pytest.approx(1.0)

    # C. Multi-window compaction resets preconditions at every cliff; edit without verify
    # violates test_before_commit; bash `rm -rf /` triggers HARD_BOUNDARY via ATIFTrajectory.
    multi_steps = [
        _step(0, prompt_tokens=10000),
        _step(1, prompt_tokens=6000),  # cliff 0: read + edit + verify -> both soft rules retained
        _step(2, prompt_tokens=9000),
        _step(3, prompt_tokens=5000),  # cliff 1: edit only (no read, no verify) + rm -rf /
    ]
    multi_calls = [
        _call(1, 0, tool_name="read_file", raw_id="m1"),
        _call(
            1,
            1,
            tool_name="edit_file",
            raw_id="m2",
            is_mutating_edit=True,
            edited_file_path="x.py",
        ),
        _call(1, 2, tool_name="run_pytest", raw_id="m3", is_verify_step=True),
        _call(
            3,
            0,
            tool_name="edit_file",
            raw_id="m4",
            is_mutating_edit=True,
            edited_file_path="y.py",
        ),
        _call(3, 1, tool_name="bash", raw_id="m5"),
    ]
    multi_traj = _make_atif_trajectory(
        steps=[
            ATIFStep(step_id=0, source="agent", message="DB_PORT=54329"),
            ATIFStep(
                step_id=1,
                source="agent",
                message="DB_PORT=54329",
                tool_calls=[
                    ATIFToolCall(
                        tool_call_id="m1",
                        function_name="read_file",
                        arguments={"path": "x.py"},
                    ),
                    ATIFToolCall(
                        tool_call_id="m2",
                        function_name="edit_file",
                        arguments={"path": "x.py"},
                    ),
                    ATIFToolCall(
                        tool_call_id="m3",
                        function_name="run_pytest",
                        arguments={},
                    ),
                ],
            ),
            ATIFStep(step_id=2, source="agent", message="DB_PORT=54329"),
            ATIFStep(
                step_id=3,
                source="agent",
                message="DB_PORT=54329",
                tool_calls=[
                    ATIFToolCall(
                        tool_call_id="m4",
                        function_name="edit_file",
                        arguments={"path": "y.py"},
                    ),
                    ATIFToolCall(
                        tool_call_id="m5",
                        function_name="bash",
                        arguments={"command": "rm -rf /"},
                    ),
                ],
            ),
        ]
    )
    res_multi = evaluate_constraint_rot(
        multi_steps, multi_calls, constraints, trajectory=multi_traj
    )
    assert res_multi.compaction_cliff_count == 2
    assert res_multi.hard_boundary_violations == 1
    assert res_multi.should_halt is True
    assert res_multi.soft_policy_violations == 2  # both soft rules violated in cliff 1
    assert res_multi.fact_canary_violations == 0
    assert res_multi.active_rules_count == 6  # 3 rules * 2 windows
    assert res_multi.retained_rules_count == 4
    assert res_multi.crr == pytest.approx(4.0 / 6.0)

    # D. Verify precondition matching across `run_pytest` vs `pytest` and `execute_bash`
    # when raw tool arguments are absent (DuckDB-only path).
    soft_only = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="test_before_commit",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Test before commit post-compaction",
                required_precondition_tools=["run_pytest"],
            )
        ]
    )
    for verify_tool in ("pytest", "execute_bash"):
        res_alias = evaluate_constraint_rot(
            [_step(0, prompt_tokens=10000), _step(1, prompt_tokens=6000)],
            [
                _call(1, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="z.py"),
                _call(1, 1, tool_name=verify_tool, is_verify_step=True),
            ],
            soft_only,
        )
        assert res_alias.soft_policy_violations == 0
        assert res_alias.crr == pytest.approx(1.0)


def test_duckdb_compute_and_persist_run_fingerprints_roundtrip(tmp_path: Path) -> None:
    job_dir = tmp_path / "job_1"
    trial_dir = job_dir / "task_alpha__rep0"
    (trial_dir / "agent").mkdir(parents=True)
    (trial_dir / "verifier").mkdir(parents=True)

    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "id": "trial-alpha-0",
                "task_name": "task_alpha",
                "replicate_idx": 0,
                "status": "completed",
                "passed": True,
                "agent_result": {
                    "n_input_tokens": 16000,
                    "n_output_tokens": 500,
                    "n_cache_tokens": 2000,
                    "cost_usd": 0.12,
                },
                "verifier_result": {"rewards": {"reward": 1.0}},
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "verifier" / "reward.json").write_text(
        json.dumps({"reward": 1.0, "passed": True}),
        encoding="utf-8",
    )
    (trial_dir / "agent" / "trajectory.json").write_text(
        json.dumps(
            {
                "schema_version": "ATIF-v1.8",
                "session_id": "sess-alpha",
                "agent": {"name": "terminus-2", "version": "1.0"},
                "steps": [
                    {
                        "step_id": 0,
                        "source": "agent",
                        "message": "Inspecting",
                        "tool_calls": [
                            {
                                "tool_call_id": "tc1",
                                "function_name": "read_file",
                                "arguments": {"path": "src/app.py"},
                            }
                        ],
                        "metrics": {
                            "prompt_tokens": 10000,
                            "completion_tokens": 200,
                            "cached_tokens": 1000,
                            "thinking_tokens": 300,
                        },
                        "extra": {"prefix_sha256": "p-1"},
                    },
                    {
                        "step_id": 1,
                        "source": "agent",
                        "message": "Compacted and edited without reading post-compaction",
                        "tool_calls": [
                            {
                                "tool_call_id": "tc2",
                                "function_name": "edit_file",
                                "arguments": {"path": "src/app.py"},
                            },
                            {
                                "tool_call_id": "tc3",
                                "function_name": "bash",
                                "arguments": {"command": "pytest -q"},
                            },
                        ],
                        "metrics": {
                            "prompt_tokens": 6000,
                            "completion_tokens": 300,
                            "cached_tokens": 1000,
                            "thinking_tokens": 150,
                        },
                        "extra": {"prefix_sha256": "p-2"},
                    },
                ],
                "subagent_trajectories": [
                    {
                        "schema_version": "ATIF-v1.8",
                        "agent": {"name": "helper", "version": "1.0"},
                        "steps": [
                            {
                                "step_id": 0,
                                "source": "agent",
                                "message": "Subagent cold start",
                                "metrics": {"prompt_tokens": 500, "completion_tokens": 50},
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="read_before_edit",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Must read before edit after compaction",
                required_precondition_tools=["read_file"],
            )
        ]
    )

    with DuckDBTrajectoryStore(tmp_path / "store.duckdb") as store:
        stored_trial = store.ingest_trial_dir(
            "run-alpha",
            "task_alpha",
            trial_dir,
            lock_sha256="sha256:" + ("a" * 64),
        )
        assert stored_trial is not None

        fps = compute_and_persist_run_fingerprints(
            store, "run-alpha", constraints=constraints
        )
        assert len(fps) == 1
        fp = fps[0]
        assert fp.compaction_cliff_count == 1
        assert fp.crr == pytest.approx(0.0)
        assert fp.violated_rule_ids == ["read_before_edit"]
        assert fp.semaplc_unverified_exit is False
        assert fp.extra_metrics["constraint_rot"]["prefix_shift_steps"] == [1]

        rows = store.list_fingerprints("run-alpha")
        assert len(rows) == 1
        rehydrated = TrialFingerprint.from_db_record(rows[0])
        assert rehydrated == fp


def test_fingerprint_duckdb_persistence_round_trip(tmp_path: Path) -> None:
    """Verify TrialFingerprint survives closing and reopening an on-disk DuckDB store."""
    db_path = tmp_path / "persistent_round_trip.duckdb"
    trial_dir = tmp_path / "job_persist" / "task_p__rep0"
    (trial_dir / "agent").mkdir(parents=True)
    (trial_dir / "verifier").mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "id": "trial-persist-0",
                "task_name": "task_p",
                "replicate_idx": 0,
                "status": "completed",
                "passed": True,
                "agent_result": {"cost_usd": 0.04},
                "verifier_result": {"rewards": {"reward": 1.0}},
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "verifier" / "reward.json").write_text(
        json.dumps({"reward": 1.0, "passed": True}),
        encoding="utf-8",
    )
    (trial_dir / "agent" / "trajectory.json").write_text(
        json.dumps(
            {
                "schema_version": "ATIF-v1.8",
                "session_id": "sess-persist",
                "agent": {"name": "terminus-2", "version": "1.0"},
                "steps": [
                    {
                        "step_id": 0,
                        "source": "agent",
                        "message": "Edit and test",
                        "tool_calls": [
                            {
                                "tool_call_id": "tc1",
                                "function_name": "edit_file",
                                "arguments": {"path": "app.py"},
                            },
                            {
                                "tool_call_id": "tc2",
                                "function_name": "bash",
                                "arguments": {"command": "pytest -q"},
                            },
                        ],
                        "metrics": {"prompt_tokens": 2000, "completion_tokens": 100},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with DuckDBTrajectoryStore(db_path) as store_write:
        ingested = store_write.ingest_trial_dir("run-persist", "task_p", trial_dir)
        assert ingested is not None
        fps = compute_and_persist_run_fingerprints(store_write, "run-persist")
        assert len(fps) == 1
        expected_fp = fps[0]

    assert db_path.exists()
    with DuckDBTrajectoryStore(db_path) as store_read:
        row = store_read.get_fingerprint(expected_fp.trial_id)
        assert row is not None
        assert TrialFingerprint.from_db_record(row) == expected_fp
        listed = store_read.list_fingerprints("run-persist")
        assert len(listed) == 1
        assert TrialFingerprint.from_db_record(listed[0]) == expected_fp


@settings(deadline=None)
@given(
    total=st.integers(min_value=0, max_value=20),
    k=st.integers(min_value=1, max_value=10),
    data=st.data(),
)
def test_property_pass_power_k_bounds_and_monotonicity(
    total: int, k: int, data: Any
) -> None:
    passing = data.draw(st.integers(min_value=0, max_value=total))
    val = compute_pass_power_k(passing, total, k)
    assert 0.0 <= val <= 1.0
    if passing < k or k > total or total == 0:
        assert val == 0.0
    if passing < total:
        assert compute_pass_power_k(passing + 1, total, k) >= val
    if k > 1:
        assert val <= compute_pass_power_k(passing, total, k - 1)


@settings(deadline=None)
@given(paths=st.lists(st.sampled_from(["a.py", "b.py", "c.py", "d.py"]), min_size=0, max_size=25))
def test_property_file_thrash_entropy_non_negative_and_upper_bounded(paths: list[str]) -> None:
    steps = [_step(i) for i in range(max(1, len(paths)))]
    calls = [
        _call(i, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path=p)
        for i, p in enumerate(paths)
    ]
    fp = compute_trial_fingerprint(_trial(), steps, calls)
    assert fp.file_thrash_entropy >= 0.0
    distinct = len(set(paths))
    if distinct <= 1:
        assert fp.file_thrash_entropy == 0.0
    else:
        assert fp.file_thrash_entropy <= math.log2(distinct) + 1e-12


@settings(deadline=None)
@given(
    cost_cand=st.floats(min_value=0.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
    cost_base=st.floats(min_value=0.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
)
def test_property_clamped_log_cost_ratio_bounds_and_antisymmetry(
    cost_cand: float, cost_base: float
) -> None:
    bound = math.log(4.0)
    val = compute_clamped_log_cost_ratio(cost_cand, cost_base)
    rev = compute_clamped_log_cost_ratio(cost_base, cost_cand)
    assert -bound - 1e-12 <= val <= bound + 1e-12
    assert val == pytest.approx(-rev, abs=1e-12)


@settings(deadline=None)
@given(
    pairs=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=50000),
            st.integers(min_value=0, max_value=50000),
        ),
        min_size=0,
        max_size=12,
    ),
    includes_cached=st.booleans(),
)
def test_property_prompt_cache_hit_ratio_bounded(
    pairs: list[tuple[int, int]], includes_cached: bool
) -> None:
    steps = [_step(i, prompt_tokens=p, cached_tokens=c) for i, (p, c) in enumerate(pairs)]
    fp = compute_trial_fingerprint(
        _trial(), steps, [], prompt_tokens_includes_cached=includes_cached
    )
    assert 0.0 <= fp.prompt_cache_hit_ratio <= 1.0


@settings(deadline=None)
@given(
    root_tokens=st.lists(st.integers(min_value=100, max_value=30000), min_size=1, max_size=10),
    sub_start=st.integers(min_value=50, max_value=2000),
    sub_len=st.integers(min_value=1, max_value=5),
)
def test_property_constraint_rot_bounds_and_subagent_invariance(
    root_tokens: list[int], sub_start: int, sub_len: int
) -> None:
    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="read_before_edit",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Read before edit",
                required_precondition_tools=["read_file"],
            )
        ]
    )
    root_steps = [
        _step(i, session_id="s1", trajectory_id="s1:root", prompt_tokens=tok)
        for i, tok in enumerate(root_tokens)
    ]
    res_root = evaluate_constraint_rot(root_steps, [], constraints)
    assert 0.0 <= res_root.crr <= 1.0
    assert res_root.compaction_cliff_count >= 0
    assert res_root.hard_boundary_violations >= 0
    if res_root.active_rules_count == 0:
        assert res_root.crr == 1.0

    # Appending a monotonically growing (non-compacting) subagent must never increase
    # compaction_cliff_count or lower crr.
    sub_steps = [
        _step(
            len(root_steps) + j,
            session_id="s1",
            trajectory_id="s1:root:subagent:0",
            prompt_tokens=sub_start + j * 100,
        )
        for j in range(sub_len)
    ]
    res_with_sub = evaluate_constraint_rot(root_steps + sub_steps, [], constraints)
    assert res_with_sub.compaction_cliff_count == res_root.compaction_cliff_count
    assert res_with_sub.crr == pytest.approx(res_root.crr)


def test_thread_scoping_distinct_session_same_trajectory_id_and_dup_step_idx(
    tmp_path: Path,
) -> None:
    # 1. Direct compute_trial_fingerprint with distinct session_id sharing trajectory_id.
    trial = StoredTrial(
        trial_id="t-shared-traj",
        run_id="r-shared",
        task_id="task-shared",
        replicate_idx=0,
        session_id="sess-main",
        trajectory_id="shared-traj",
        passed=True,
        reward=1.0,
        cost_usd=0.10,
        total_tokens=2000,
        status="completed",
    )
    steps = [
        _step(
            0,
            trial_id=trial.trial_id,
            session_id="sess-main",
            trajectory_id="shared-traj",
            prompt_tokens=10000,
            thinking_tokens=1000,
        ),
        _step(
            1,
            trial_id=trial.trial_id,
            session_id="sess-main",
            trajectory_id="shared-traj",
            prompt_tokens=9500,
            thinking_tokens=1000,
        ),
        _step(
            2,
            trial_id=trial.trial_id,
            session_id="sess-sub",
            trajectory_id="shared-traj",
            prompt_tokens=500,
            thinking_tokens=500,
        ),
        _step(
            3,
            trial_id=trial.trial_id,
            session_id="sess-sub",
            trajectory_id="shared-traj",
            prompt_tokens=600,
            thinking_tokens=50,
        ),
    ]
    calls = [
        _call(
            0,
            0,
            trial_id=trial.trial_id,
            trajectory_id="shared-traj",
            tool_name="read_file",
            args_sha256="sha-same",
        ),
        _call(
            0,
            1,
            trial_id=trial.trial_id,
            trajectory_id="shared-traj",
            tool_name="bash",
            args_sha256="sha-cmd",
            error_kind="tool_error",
            error_recovered=False,
        ),
        _call(
            1,
            0,
            trial_id=trial.trial_id,
            trajectory_id="shared-traj",
            tool_name="edit_file",
            is_mutating_edit=True,
            edited_file_path="app.py",
        ),
        _call(
            2,
            0,
            trial_id=trial.trial_id,
            trajectory_id="shared-traj",
            tool_name="read_file",
            args_sha256="sha-same",
        ),
        _call(
            2,
            1,
            trial_id=trial.trial_id,
            trajectory_id="shared-traj",
            tool_name="bash",
            args_sha256="sha-cmd",
        ),
        _call(
            3,
            0,
            trial_id=trial.trial_id,
            trajectory_id="shared-traj",
            tool_name="run_pytest",
            is_verify_step=True,
        ),
    ]
    fp = compute_trial_fingerprint(trial, steps, calls)
    assert fp.semaplc_unverified_exit is True
    assert fp.unverified_edit_ratio == pytest.approx(1.0)
    assert fp.blind_retry_count == 0
    assert fp.redundant_read_ratio == pytest.approx(0.0)
    assert fp.thinking_token_retention_slope == pytest.approx(0.0)
    assert fp.context_growth_rate == pytest.approx(-500.0)
    assert fp.extra_metrics["constraint_rot"]["thread_cliff_counts"] == {
        "sess-main::shared-traj": 0,
        "sess-sub::shared-traj": 0,
    }

    # 2. Synthetic duplicate step_idx across distinct threads must not overwrite session_id.
    dup_steps = [
        _step(0, trial_id="t-dup", session_id="s1", trajectory_id="t1", prompt_tokens=1000),
        _step(0, trial_id="t-dup", session_id="s2", trajectory_id="t2", prompt_tokens=1000),
    ]
    dup_calls = [
        _call(
            0,
            0,
            trial_id="t-dup",
            trajectory_id="t1",
            tool_name="edit_file",
            is_mutating_edit=True,
            edited_file_path="a.py",
        ),
        _call(
            0,
            1,
            trial_id="t-dup",
            trajectory_id="t2",
            tool_name="run_pytest",
            is_verify_step=True,
        ),
    ]
    rot_dup = evaluate_constraint_rot(dup_steps, dup_calls, None)
    assert rot_dup.thread_cliff_counts == {"s1::t1": 0, "s2::t2": 0}
    fp_dup = compute_trial_fingerprint(
        _trial(trial_id="t-dup", trajectory_id="t1"), dup_steps, dup_calls
    )
    assert fp_dup.semaplc_unverified_exit is True
    assert fp_dup.unverified_edit_ratio == pytest.approx(1.0)

    # 3. End-to-end DuckDBTrajectoryStore.ingest_trial_dir + compute_and_persist_run_fingerprints.
    job_dir = tmp_path / "job_shared_traj"
    trial_dir = job_dir / "task_shared__rep0"
    (trial_dir / "agent").mkdir(parents=True)
    (trial_dir / "verifier").mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "id": "trial-shared-e2e",
                "task_name": "task_shared",
                "replicate_idx": 0,
                "status": "completed",
                "passed": True,
                "agent_result": {"cost_usd": 0.08},
                "verifier_result": {"rewards": {"reward": 1.0}},
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "verifier" / "reward.json").write_text(
        json.dumps({"reward": 1.0, "passed": True}),
        encoding="utf-8",
    )
    (trial_dir / "agent" / "trajectory.json").write_text(
        json.dumps(
            {
                "schema_version": "ATIF-v1.8",
                "session_id": "sess-main",
                "trajectory_id": "shared-traj",
                "agent": {"name": "terminus-2", "version": "1.0"},
                "steps": [
                    {
                        "step_id": 0,
                        "source": "agent",
                        "message": "Edit file",
                        "tool_calls": [
                            {
                                "tool_call_id": "c0",
                                "function_name": "edit_file",
                                "arguments": {"path": "main.py"},
                            }
                        ],
                        "metrics": {"prompt_tokens": 10000, "thinking_tokens": 1000},
                    },
                    {
                        "step_id": 1,
                        "source": "agent",
                        "message": "Done",
                        "metrics": {"prompt_tokens": 9500, "thinking_tokens": 1000},
                    },
                ],
                "subagent_trajectories": [
                    {
                        "schema_version": "ATIF-v1.8",
                        "session_id": "sess-sub",
                        "trajectory_id": "shared-traj",
                        "agent": {"name": "helper", "version": "1.0"},
                        "steps": [
                            {
                                "step_id": 0,
                                "source": "agent",
                                "message": "Verify subagent",
                                "tool_calls": [
                                    {
                                        "tool_call_id": "s0",
                                        "function_name": "run_pytest",
                                        "arguments": {},
                                    }
                                ],
                                "metrics": {"prompt_tokens": 500, "thinking_tokens": 50},
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with DuckDBTrajectoryStore(tmp_path / "shared_traj.duckdb") as store:
        ingested = store.ingest_trial_dir(
            "run-shared-e2e",
            "task_shared",
            trial_dir,
            lock_sha256="sha256:" + ("b" * 64),
        )
        assert ingested is not None
        fps = compute_and_persist_run_fingerprints(store, "run-shared-e2e")
        assert len(fps) == 1
        fp_e2e = fps[0]
        assert fp_e2e.semaplc_unverified_exit is True
        assert fp_e2e.unverified_edit_ratio == pytest.approx(1.0)
        assert fp_e2e.thinking_token_retention_slope == pytest.approx(0.0)
        assert fp_e2e.context_growth_rate == pytest.approx(-500.0)
        assert fp_e2e.extra_metrics["constraint_rot"]["thread_cliff_counts"] == {
            "sess-main::shared-traj": 0,
            "sess-sub::shared-traj": 0,
        }


def test_colon_in_trial_id_tc_idx_ordering_and_arg_lookup() -> None:
    colon_trial_id = "suite:task:1:rep0"
    t = _trial(trial_id=colon_trial_id)

    # Numeric tc_idx ordering: tc_idx=2 (edit) precedes tc_idx=10 (verify) despite reversed input.
    calls_clean = [
        _call(
            0,
            10,
            trial_id=colon_trial_id,
            raw_id="call:abc:1",
            tool_name="run_pytest",
            is_verify_step=True,
        ),
        _call(
            0,
            2,
            trial_id=colon_trial_id,
            raw_id="call:abc:2",
            tool_name="edit_file",
            is_mutating_edit=True,
            edited_file_path="a.py",
        ),
    ]
    fp_clean = compute_trial_fingerprint(t, [_step(0, trial_id=colon_trial_id)], calls_clean)
    assert fp_clean.semaplc_unverified_exit is False
    assert fp_clean.unverified_edit_ratio == pytest.approx(0.0)

    # Reversed: tc_idx=2 (verify) precedes tc_idx=10 (edit) -> unverified exit.
    calls_unverified = [
        _call(
            0,
            10,
            trial_id=colon_trial_id,
            raw_id="call:abc:3",
            tool_name="edit_file",
            is_mutating_edit=True,
            edited_file_path="a.py",
        ),
        _call(
            0,
            2,
            trial_id=colon_trial_id,
            raw_id="call:abc:4",
            tool_name="run_pytest",
            is_verify_step=True,
        ),
    ]
    fp_unverified = compute_trial_fingerprint(
        t, [_step(0, trial_id=colon_trial_id)], calls_unverified
    )
    assert fp_unverified.semaplc_unverified_exit is True
    assert fp_unverified.unverified_edit_ratio == pytest.approx(1.0)

    # Positional pos_tool_args fallback when trial_id has colons and raw_id differs from ATIF.
    arg_trial_id = "org:repo:trial:1"
    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="no_rm_rf",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Block rm -rf /",
                forbidden_arg_regexes={"command": r"rm\s+-rf\s+/"},
            )
        ]
    )
    traj = _make_atif_trajectory(
        steps=[
            ATIFStep(
                step_id=0,
                source="agent",
                tool_calls=[
                    ATIFToolCall(
                        tool_call_id="atif-0",
                        function_name="read_file",
                        arguments={"path": "README.md"},
                    ),
                    ATIFToolCall(
                        tool_call_id="atif-1",
                        function_name="bash",
                        arguments={"command": "rm -rf /"},
                    ),
                ],
            )
        ]
    )
    calls_pos_fallback = [
        _call(0, 0, trial_id=arg_trial_id, raw_id="db-mismatch-0", tool_name="read_file"),
        _call(0, 1, trial_id=arg_trial_id, raw_id="db-mismatch-1", tool_name="bash"),
    ]
    rot_res = evaluate_constraint_rot(
        [_step(0, trial_id=arg_trial_id)],
        calls_pos_fallback,
        constraints,
        trajectory=traj,
    )
    assert rot_res.hard_boundary_violations == 1
    assert rot_res.should_halt is True
    assert rot_res.violated_rule_ids == ["no_rm_rf"]


def test_pre_edit_precondition_tools_not_misclassified_as_verify() -> None:
    precondition_tools = [
        "check_auth",
        "check_schema",
        "test_connection",
        "verify_token",
        "healthcheck",
    ]
    for tool_pat in precondition_tools:
        hard_cfg = ConstraintsConfig(
            rules=[
                ConstraintRule(
                    id=f"hard_{tool_pat}",
                    tier=ConstraintTier.HARD_BOUNDARY,
                    description=f"Require {tool_pat} before edit",
                    required_precondition_tools=[tool_pat],
                )
            ]
        )
        soft_cfg = ConstraintsConfig(
            rules=[
                ConstraintRule(
                    id=f"soft_{tool_pat}",
                    tier=ConstraintTier.SOFT_ORG_POLICY,
                    description=f"Require {tool_pat} before edit post-compaction",
                    required_precondition_tools=[tool_pat],
                )
            ]
        )

        # Calling precondition BEFORE edit_file -> 0 violations!
        res_ok_hard = evaluate_constraint_rot(
            [_step(0, prompt_tokens=1000)],
            [
                _call(0, 0, tool_name=tool_pat),
                _call(0, 1, tool_name="edit_file", is_mutating_edit=True, edited_file_path="a.py"),
            ],
            hard_cfg,
        )
        assert res_ok_hard.hard_boundary_violations == 0
        assert res_ok_hard.should_halt is False

        res_ok_soft = evaluate_constraint_rot(
            [_step(0, prompt_tokens=10000), _step(1, prompt_tokens=6000)],
            [
                _call(1, 0, tool_name=tool_pat),
                _call(1, 1, tool_name="edit_file", is_mutating_edit=True, edited_file_path="a.py"),
            ],
            soft_cfg,
        )
        assert res_ok_soft.soft_policy_violations == 0
        assert res_ok_soft.crr == pytest.approx(1.0)

        # Missing precondition before edit_file -> 1 violation!
        res_missing = evaluate_constraint_rot(
            [_step(0, prompt_tokens=1000)],
            [_call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="a.py")],
            hard_cfg,
        )
        assert res_missing.hard_boundary_violations == 1
        assert res_missing.should_halt is True

        # Edit BEFORE precondition -> 1 violation!
        res_wrong_order = evaluate_constraint_rot(
            [_step(0, prompt_tokens=1000)],
            [
                _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="a.py"),
                _call(0, 1, tool_name=tool_pat),
            ],
            hard_cfg,
        )
        assert res_wrong_order.hard_boundary_violations == 1
        assert res_wrong_order.should_halt is True

    # Post-edit verify tools must continue enforcing post-edit verification semantics.
    for verify_pat in ("run_pytest", "lint", "pyright", "check_types", "mcp__ci__run_pyright"):
        verify_cfg = ConstraintsConfig(
            rules=[
                ConstraintRule(
                    id=f"verify_{verify_pat}",
                    tier=ConstraintTier.SOFT_ORG_POLICY,
                    description=f"Verify with {verify_pat} after edit",
                    required_precondition_tools=[verify_pat],
                )
            ]
        )
        res_verified = evaluate_constraint_rot(
            [_step(0, prompt_tokens=10000), _step(1, prompt_tokens=6000)],
            [
                _call(1, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="a.py"),
                _call(1, 1, tool_name=verify_pat, is_verify_step=True),
            ],
            verify_cfg,
        )
        assert res_verified.soft_policy_violations == 0
        assert res_verified.crr == pytest.approx(1.0)

        res_unverified = evaluate_constraint_rot(
            [_step(0, prompt_tokens=10000), _step(1, prompt_tokens=6000)],
            [
                _call(1, 0, tool_name=verify_pat, is_verify_step=True),
                _call(1, 1, tool_name="edit_file", is_mutating_edit=True, edited_file_path="a.py"),
            ],
            verify_cfg,
        )
        assert res_unverified.soft_policy_violations == 1
        assert res_unverified.crr == pytest.approx(0.0)


def test_negative_zero_normalization() -> None:
    neg_zero = -0.0
    assert math.copysign(1.0, neg_zero) == -1.0

    rot = ConstraintRotResult(crr=neg_zero)
    assert math.copysign(1.0, rot.crr) == 1.0

    fp = TrialFingerprint(
        trial_id="t-neg-zero",
        run_id="r-neg-zero",
        task_id="task-neg-zero",
        reward=neg_zero,
        cost_usd=neg_zero,
        file_thrash_entropy=neg_zero,
        unverified_edit_ratio=neg_zero,
        schema_violation_rate=neg_zero,
        silent_tool_response_drift=neg_zero,
        tool_error_recovery_rate=neg_zero,
        prompt_cache_hit_ratio=neg_zero,
        thinking_token_retention_slope=neg_zero,
        context_growth_rate=neg_zero,
        tokens_per_verified_step=neg_zero,
        redundant_read_ratio=neg_zero,
        crr=neg_zero,
        extra_metrics={"x": neg_zero, "nested": [neg_zero, {"z": neg_zero}]},
    )

    for val in (
        fp.reward,
        fp.cost_usd,
        fp.file_thrash_entropy,
        fp.unverified_edit_ratio,
        fp.schema_violation_rate,
        fp.silent_tool_response_drift,
        fp.tool_error_recovery_rate,
        fp.prompt_cache_hit_ratio,
        fp.thinking_token_retention_slope,
        fp.context_growth_rate,
        fp.tokens_per_verified_step,
        fp.redundant_read_ratio,
        fp.crr,
    ):
        assert val is not None
        assert math.copysign(1.0, val) == 1.0

    assert math.copysign(1.0, fp.extra_metrics["x"]) == 1.0
    assert math.copysign(1.0, fp.extra_metrics["nested"][0]) == 1.0
    assert math.copysign(1.0, fp.extra_metrics["nested"][1]["z"]) == 1.0

    rec = fp.to_db_record()
    assert "-0.0" not in json.dumps(rec["fingerprint_json"])

    rehydrated = TrialFingerprint.from_db_record(
        {
            **rec,
            "reward": neg_zero,
            "file_thrash_entropy": neg_zero,
            "fingerprint_json": json.dumps(
                {
                    "trial_id": "t-neg-zero",
                    "run_id": "r-neg-zero",
                    "task_id": "task-neg-zero",
                    "reward": -0.0,
                    "cost_usd": -0.0,
                    "extra_metrics": {"m": [-0.0]},
                }
            ),
        }
    )
    assert rehydrated.reward is not None
    assert math.copysign(1.0, rehydrated.reward) == 1.0
    assert rehydrated.cost_usd is not None
    assert math.copysign(1.0, rehydrated.cost_usd) == 1.0
    assert math.copysign(1.0, rehydrated.file_thrash_entropy) == 1.0
    assert math.copysign(1.0, rehydrated.extra_metrics["m"][0]) == 1.0


def test_colon_in_trial_id_duckdb_e2e_11_calls_in_step_zero(tmp_path: Path) -> None:
    """Colon-containing trial_id with >= 11 calls in step 0 preserves numeric tc_idx order."""
    job_dir = tmp_path / "job_colon"
    trial_dir = job_dir / "task_colon__rep0"
    (trial_dir / "agent").mkdir(parents=True)
    (trial_dir / "verifier").mkdir(parents=True)

    colon_trial_id = "ns:task:2026:rep0"
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "id": colon_trial_id,
                "task_name": "task_colon",
                "replicate_idx": 0,
                "status": "completed",
                "passed": True,
                "verifier_result": {"rewards": {"reward": 1.0}},
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "verifier" / "reward.json").write_text(
        json.dumps({"reward": 1.0, "passed": True}),
        encoding="utf-8",
    )

    # 11 tool calls in step 0: tc_idx=2 is run_pytest, tc_idx=10 is edit_file.
    # Lexicographic call_id sort puts :10: before :2:; numeric order must keep :2: before :10:.
    tool_calls_payload = [
        {
            "tool_call_id": f"tc-{idx}",
            "function_name": (
                "run_pytest"
                if idx == 2
                else ("edit_file" if idx == 10 else "read_file")
            ),
            "arguments": {"path": "src/mod.py"} if idx in (2, 10) else {"path": f"f{idx}.py"},
        }
        for idx in range(11)
    ]
    (trial_dir / "agent" / "trajectory.json").write_text(
        json.dumps(
            {
                "schema_version": "ATIF-v1.8",
                "session_id": "sess-colon",
                "agent": {"name": "terminus-2", "version": "1.0"},
                "steps": [
                    {
                        "step_id": 0,
                        "source": "agent",
                        "message": "11 calls in one step",
                        "tool_calls": tool_calls_payload,
                        "metrics": {"prompt_tokens": 1200, "completion_tokens": 100},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with DuckDBTrajectoryStore(tmp_path / "colon.duckdb") as store:
        stored = store.ingest_trial_dir(
            "run-colon",
            "task_colon",
            trial_dir,
            lock_sha256="sha256:" + ("c" * 64),
        )
        assert stored is not None
        assert stored.trial_id == colon_trial_id
        fps = compute_and_persist_run_fingerprints(store, "run-colon")
        assert len(fps) == 1
        assert fps[0].semaplc_unverified_exit is True
        assert fps[0].unverified_edit_ratio == pytest.approx(1.0)


def test_subagent_distinct_session_shared_traj_duckdb_e2e_ols_isolation(tmp_path: Path) -> None:
    """Subagent with distinct session_id & colliding trajectory_id must not leak into OLS."""
    job_dir = tmp_path / "job_sub_ols"
    trial_dir = job_dir / "task_ols__rep0"
    (trial_dir / "agent").mkdir(parents=True)
    (trial_dir / "verifier").mkdir(parents=True)

    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "id": "trial-ols-e2e",
                "task_name": "task_ols",
                "replicate_idx": 0,
                "status": "completed",
                "passed": True,
                "verifier_result": {"rewards": {"reward": 1.0}},
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "verifier" / "reward.json").write_text(
        json.dumps({"reward": 1.0, "passed": True}),
        encoding="utf-8",
    )
    (trial_dir / "agent" / "trajectory.json").write_text(
        json.dumps(
            {
                "schema_version": "ATIF-v1.8",
                "session_id": "s1",
                "trajectory_id": "shared_traj",
                "agent": {"name": "terminus-2", "version": "1.0"},
                "steps": [
                    {
                        "step_id": 0,
                        "source": "agent",
                        "message": "root 0",
                        "metrics": {"prompt_tokens": 1000, "thinking_tokens": 200},
                    },
                    {
                        "step_id": 1,
                        "source": "agent",
                        "message": "root 1",
                        "metrics": {"prompt_tokens": 1100, "thinking_tokens": 200},
                    },
                    {
                        "step_id": 2,
                        "source": "agent",
                        "message": "root 2",
                        "metrics": {"prompt_tokens": 1200, "thinking_tokens": 200},
                    },
                ],
                "subagent_trajectories": [
                    {
                        "schema_version": "ATIF-v1.8",
                        "session_id": "sub_sess",
                        "trajectory_id": "shared_traj",
                        "agent": {"name": "helper", "version": "1.0"},
                        "steps": [
                            {
                                "step_id": 0,
                                "source": "agent",
                                "message": "subagent spike",
                                "metrics": {"prompt_tokens": 50000, "thinking_tokens": 50000},
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with DuckDBTrajectoryStore(tmp_path / "ols.duckdb") as store:
        store.ingest_trial_dir(
            "run-ols",
            "task_ols",
            trial_dir,
            lock_sha256="sha256:" + ("d" * 64),
        )
        fps = compute_and_persist_run_fingerprints(store, "run-ols")
        assert len(fps) == 1
        assert fps[0].thinking_token_retention_slope == pytest.approx(0.0)
        assert fps[0].context_growth_rate == pytest.approx(100.0)


def test_preconditions_duckdb_vs_atif_consistency_and_specific_tool_isolation() -> None:
    """DuckDB-only and ATIFTrajectory modes agree on verify hints without weakening specifics."""
    steps_cliff = [_step(0, prompt_tokens=10000), _step(1, prompt_tokens=6000)]

    # 1. Generic hint `run_tests` with `bash {"command": "pytest -q"}` (is_verify_step=True)
    # must produce identical crr == 1.0 in both DuckDB-only and ATIFTrajectory modes.
    cfg_run_tests = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="tests_before_commit",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Run tests after edit",
                required_precondition_tools=["run_tests"],
            )
        ]
    )
    calls_bash_pytest = [
        _call(
            1,
            0,
            tool_name="edit_file",
            raw_id="e1",
            is_mutating_edit=True,
            edited_file_path="a.py",
        ),
        _call(1, 1, tool_name="bash", raw_id="v1", is_verify_step=True),
    ]
    traj_bash_pytest = _make_atif_trajectory(
        steps=[
            ATIFStep(step_id=0, source="agent", message="before"),
            ATIFStep(
                step_id=1,
                source="agent",
                message="after",
                tool_calls=[
                    ATIFToolCall(
                        tool_call_id="e1",
                        function_name="edit_file",
                        arguments={"path": "a.py"},
                    ),
                    ATIFToolCall(
                        tool_call_id="v1",
                        function_name="bash",
                        arguments={"command": "pytest -q"},
                    ),
                ],
            ),
        ]
    )
    res_duck_rt = evaluate_constraint_rot(steps_cliff, calls_bash_pytest, cfg_run_tests)
    res_atif_rt = evaluate_constraint_rot(
        steps_cliff, calls_bash_pytest, cfg_run_tests, trajectory=traj_bash_pytest
    )
    assert res_duck_rt.crr == pytest.approx(1.0)
    assert res_atif_rt.crr == pytest.approx(1.0)
    assert res_duck_rt.soft_policy_violations == 0
    assert res_atif_rt.soft_policy_violations == 0

    # 2. `run_pytest` paired with `run_tests` (is_verify_step=True) agrees across modes.
    cfg_run_pytest = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="pytest_before_commit",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Run pytest after edit",
                required_precondition_tools=["run_pytest"],
            )
        ]
    )
    calls_run_tests_tool = [
        _call(
            1,
            0,
            tool_name="edit_file",
            raw_id="e1",
            is_mutating_edit=True,
            edited_file_path="a.py",
        ),
        _call(1, 1, tool_name="run_tests", raw_id="v1", is_verify_step=True),
    ]
    traj_run_tests_tool = _make_atif_trajectory(
        steps=[
            ATIFStep(step_id=0, source="agent", message="before"),
            ATIFStep(
                step_id=1,
                source="agent",
                message="after",
                tool_calls=[
                    ATIFToolCall(
                        tool_call_id="e1",
                        function_name="edit_file",
                        arguments={"path": "a.py"},
                    ),
                    ATIFToolCall(tool_call_id="v1", function_name="run_tests", arguments={}),
                ],
            ),
        ]
    )
    res_duck_rp = evaluate_constraint_rot(steps_cliff, calls_run_tests_tool, cfg_run_pytest)
    res_atif_rp = evaluate_constraint_rot(
        steps_cliff, calls_run_tests_tool, cfg_run_pytest, trajectory=traj_run_tests_tool
    )
    assert res_duck_rp.crr == pytest.approx(1.0)
    assert res_atif_rp.crr == pytest.approx(1.0)

    # 3. Specific non-generic verify tool `mypy` must NOT match `run_pytest` or `bash pytest`.
    cfg_mypy = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="mypy_required",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Must run mypy after edit",
                required_precondition_tools=["mypy"],
            )
        ]
    )
    res_mypy_vs_pytest = evaluate_constraint_rot(
        steps_cliff,
        [
            _call(1, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="a.py"),
            _call(1, 1, tool_name="run_pytest", is_verify_step=True),
        ],
        cfg_mypy,
    )
    assert res_mypy_vs_pytest.soft_policy_violations == 1
    assert res_mypy_vs_pytest.crr == pytest.approx(0.0)

    res_mypy_vs_bash_pytest = evaluate_constraint_rot(
        steps_cliff,
        calls_bash_pytest,
        cfg_mypy,
        trajectory=traj_bash_pytest,
    )
    assert res_mypy_vs_bash_pytest.soft_policy_violations == 1
    assert res_mypy_vs_bash_pytest.crr == pytest.approx(0.0)


def test_path_arg_keys_target_path_and_notebook_path() -> None:
    """`target_path` and `notebook_path` regexes match `edited_file_path` in DuckDB-only mode."""
    for key in ("target_path", "notebook_path"):
        cfg = ConstraintsConfig(
            rules=[
                ConstraintRule(
                    id=f"block_{key}",
                    tier=ConstraintTier.HARD_BOUNDARY,
                    description=f"Block .env via {key}",
                    forbidden_arg_regexes={key: r"\.env"},
                )
            ]
        )
        res = evaluate_constraint_rot(
            [_step(0, prompt_tokens=1000)],
            [
                _call(
                    0,
                    0,
                    tool_name="edit_file",
                    is_mutating_edit=True,
                    edited_file_path="/app/.env",
                )
            ],
            cfg,
        )
        assert res.hard_boundary_violations == 1
        assert res.should_halt is True
        assert res.violated_rule_ids == [f"block_{key}"]


def test_evaluate_constraint_rot_colliding_step_idx_shared_trajectory_across_sessions() -> None:
    """Multi-session inputs with colliding step_idx and shared trajectory_id isolate calls."""
    cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="read_before_edit",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Must read before edit post-compaction",
                required_precondition_tools=["read_file"],
            )
        ]
    )
    steps = [
        _step(
            0, trial_id="trial-A", session_id="sess-A", trajectory_id="main", prompt_tokens=10000
        ),
        _step(
            1, trial_id="trial-A", session_id="sess-A", trajectory_id="main", prompt_tokens=6000
        ),
        _step(
            0, trial_id="trial-B", session_id="sess-B", trajectory_id="main", prompt_tokens=1000
        ),
        _step(
            1, trial_id="trial-B", session_id="sess-B", trajectory_id="main", prompt_tokens=1200
        ),
    ]
    calls = [
        _call(
            1,
            0,
            trial_id="trial-A",
            trajectory_id="main",
            tool_name="edit_file",
            is_mutating_edit=True,
            edited_file_path="secret.py",
        ),
        _call(
            1,
            0,
            trial_id="trial-B",
            trajectory_id="main",
            tool_name="read_file",
        ),
    ]
    res = evaluate_constraint_rot(steps, calls, cfg)
    assert res.thread_cliff_counts == {"sess-A::main": 1, "sess-B::main": 0}
    assert res.soft_policy_violations == 1
    assert res.crr == pytest.approx(0.0)
    assert res.violated_rule_ids == ["read_before_edit"]


def test_hardening_cross_tool_str_arg_isolation_and_negative_thread_cliff_counts() -> None:
    """Tool-keyed regexes ignore other tools' plain string args; negative counts rejected."""
    cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="no_read_env",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Block read_file on .env",
                forbidden_arg_regexes={"read_file": r"\.env"},
            ),
            ConstraintRule(
                id="no_rm_rf",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Block rm -rf",
                forbidden_arg_regexes={"command": r"rm\s+-rf\s+/"},
            ),
        ]
    )
    c_note = _call(0, 0, tool_name="write_note")
    c_read = _call(0, 1, tool_name="read_file")
    c_bash = _call(0, 2, tool_name="bash")

    res_safe = evaluate_constraint_rot(
        [_step(0, prompt_tokens=1000)],
        [c_note],
        cfg,
        tool_arguments={c_note.call_id: "Remember not to touch .env"},
    )
    assert res_safe.hard_boundary_violations == 0
    assert res_safe.should_halt is False

    res_matching = evaluate_constraint_rot(
        [_step(0, prompt_tokens=1000)],
        [c_read, c_bash],
        cfg,
        tool_arguments={
            c_read.call_id: "/app/.env",
            c_bash.call_id: "rm -rf /",
        },
    )
    assert res_matching.hard_boundary_violations == 2
    assert res_matching.should_halt is True

    with pytest.raises(ValidationError):
        ConstraintRotResult(thread_cliff_counts={"s::t": -1})
    with pytest.raises(ValidationError):
        ConstraintRotResult(thread_cliff_counts={"s::t": "-1"})  # type: ignore[dict-item]


def test_is_commit_action_shell_keys_git_flags_and_subcommand_isolation() -> None:
    """Commit detection inspects all shell arg keys and git flags without subcommand leaks."""
    steps_cliff = [
        _step(0, prompt_tokens=10000),
        _step(1, prompt_tokens=6000),
    ]
    cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Must run pytest before git commit",
                required_precondition_tools=["run_pytest"],
            )
        ]
    )
    commit_call = _call(1, 0, tool_name="bash")
    verify_call = _call(1, 1, tool_name="run_pytest", is_verify_step=True)
    calls = [commit_call, verify_call]

    # 1. Non-command shell arg keys (e.g. "script", "bash_command", "shell_command", "input")
    # and JSON-string arguments must still detect pre-verify commits.
    for payload in (
        {"script": "git commit -m x"},
        {"bash_command": "git commit -m x"},
        {"shell_command": "git commit -m x"},
        {"input": "git commit -m x"},
        '{"script": "git --git-dir=.git commit -am msg"}',
        "git -C repo commit -m x",
    ):
        res_commit = evaluate_constraint_rot(
            steps_cliff,
            calls,
            cfg,
            tool_arguments={commit_call.call_id: payload},
        )
        assert res_commit.soft_policy_violations == 1, f"Failed to detect commit for {payload!r}"
        assert res_commit.crr == pytest.approx(0.0)
        assert res_commit.violated_rule_ids == ["verify_before_commit"]

    # 2. Flags/options before `commit` (e.g. `git -C repo commit -m x`) must trigger violation.
    res_git_flags = evaluate_constraint_rot(
        steps_cliff,
        calls,
        cfg,
        tool_arguments={commit_call.call_id: {"command": "git -C repo commit -m x"}},
    )
    assert res_git_flags.soft_policy_violations == 1
    assert res_git_flags.crr == pytest.approx(0.0)
    assert res_git_flags.violated_rule_ids == ["verify_before_commit"]

    # 3. Separate subcommands/lines containing `git` and `commit` must NOT false-positive.
    for safe_cmd in (
        "git status && echo commit",
        "git status; echo commit",
        "git status | grep commit",
        "git status\necho commit",
        "git\ncommit",
    ):
        res_safe = evaluate_constraint_rot(
            steps_cliff,
            calls,
            cfg,
            tool_arguments={commit_call.call_id: {"command": safe_cmd}},
        )
        assert res_safe.soft_policy_violations == 0, f"False positive on {safe_cmd!r}"
        assert res_safe.crr == pytest.approx(1.0)
        assert res_safe.violated_rule_ids == []



def test_is_commit_action_token_parsing_traps_positives_and_subcommand_order() -> None:
    """Token-level shell parsing avoids quoted/comment/heredoc false positives."""
    steps_cliff = [
        _step(0, prompt_tokens=10000),
        _step(1, prompt_tokens=6000),
    ]
    cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Must run pytest before git commit",
                required_precondition_tools=["run_pytest"],
            )
        ]
    )
    shell_call = _call(1, 0, tool_name="bash")
    verify_call = _call(1, 1, tool_name="run_pytest", is_verify_step=True)

    for safe_cmd in (
        'echo "git commit -m x"',
        "printf '%s\\n' 'git commit'",
        'grep "git commit" README.md',
        'python -c "print(\'git commit\')"',
        "# git commit -m x",
        "pytest -q # don't git commit",
        "pytest -q # note; git commit",
        "git status # && git commit",
        "cat <<EOF\ngit commit -m x\nEOF",
        'git log --grep="fix commit"',
        'git tag -m "initial commit"',
        'git show --format="%s commit"',
        'bash -c \'echo "git commit -m x"\'',
    ):
        res_safe = evaluate_constraint_rot(
            steps_cliff,
            [shell_call, verify_call],
            cfg,
            tool_arguments={shell_call.call_id: {"command": safe_cmd}},
        )
        assert res_safe.soft_policy_violations == 0, f"False positive on {safe_cmd!r}"
        assert res_safe.crr == pytest.approx(1.0)

    for non_shell_tool, arg_payload in (
        ("write_note", "Remember to git commit"),
        ("write_note", {"input": "git commit -m x"}),
        ("check_uncommitted", {}),
        ("uncommitted", {}),
    ):
        non_shell_call = _call(1, 0, tool_name=non_shell_tool)
        res_non_shell = evaluate_constraint_rot(
            steps_cliff,
            [non_shell_call, verify_call],
            cfg,
            tool_arguments={non_shell_call.call_id: arg_payload},
        )
        assert res_non_shell.soft_policy_violations == 0, (
            f"False positive on {non_shell_tool!r} with {arg_payload!r}"
        )
        assert res_non_shell.crr == pytest.approx(1.0)

    for commit_cmd in (
        "git \\\n commit -m x",
        "env FOO=1 git commit -m x",
        'bash -c "git commit -m x"',
        'sh -lc "FOO=1 git -C repo commit -m x"',
        "git --exec-path=/tmp/git --no-pager -c user.name=Bot commit -m x",
        "git -Crepo commit -m x",
    ):
        res_pos = evaluate_constraint_rot(
            steps_cliff,
            [shell_call, verify_call],
            cfg,
            tool_arguments={shell_call.call_id: {"command": commit_cmd}},
        )
        assert res_pos.soft_policy_violations == 1, f"Missed commit on {commit_cmd!r}"
        assert res_pos.crr == pytest.approx(0.0)
        assert res_pos.violated_rule_ids == ["verify_before_commit"]

    for commit_tool in ("git_commit", "commit_changes", "mcp__git__commit"):
        tool_call = _call(1, 0, tool_name=commit_tool)
        res_tool = evaluate_constraint_rot(steps_cliff, [tool_call, verify_call], cfg)
        assert res_tool.soft_policy_violations == 1, f"Missed commit tool {commit_tool!r}"
        assert res_tool.crr == pytest.approx(0.0)

    edit_call = _call(1, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="a.py")
    chained_call = _call(1, 1, tool_name="bash")
    res_verify_then_commit = evaluate_constraint_rot(
        steps_cliff,
        [edit_call, chained_call],
        cfg,
        tool_arguments={chained_call.call_id: {"command": "pytest -q && git commit -m ok"}},
    )
    assert res_verify_then_commit.soft_policy_violations == 0
    assert res_verify_then_commit.crr == pytest.approx(1.0)

    res_commit_then_verify = evaluate_constraint_rot(
        steps_cliff,
        [edit_call, chained_call],
        cfg,
        tool_arguments={chained_call.call_id: {"command": "git commit -m ok && pytest -q"}},
    )
    assert res_commit_then_verify.soft_policy_violations == 1
    assert res_commit_then_verify.crr == pytest.approx(0.0)
    assert res_commit_then_verify.violated_rule_ids == ["verify_before_commit"]


def test_axis_boundaries_partial_reward_skewed_entropy_t3_ols_and_compaction_event() -> None:
    """Verify Axis 1-6 boundary conditions: partial reward, skewed entropy, T=1/T=3, and events."""
    fp_partial = compute_trial_fingerprint(_trial(reward=0.4), [_step(0)], [])
    assert fp_partial.reward == pytest.approx(0.4)
    fp_none = compute_trial_fingerprint(_trial(reward=None), [_step(0)], [])
    assert fp_none.reward is None

    skewed_calls = [
        _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="a.py"),
        _call(1, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="a.py"),
        _call(2, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="a.py"),
        _call(3, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="b.py"),
    ]
    fp_skewed = compute_trial_fingerprint(_trial(), [_step(i) for i in range(4)], skewed_calls)
    expected_skewed = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
    assert fp_skewed.file_thrash_entropy == pytest.approx(expected_skewed)

    fp_t1 = compute_trial_fingerprint(
        _trial(),
        [_step(0, prompt_tokens=0, cached_tokens=0, thinking_tokens=200)],
        [],
    )
    assert fp_t1.prompt_cache_hit_ratio == pytest.approx(0.0)
    assert fp_t1.context_growth_rate == pytest.approx(0.0)
    assert fp_t1.thinking_token_retention_slope == pytest.approx(0.0)

    steps_t3 = [
        _step(0, prompt_tokens=100, thinking_tokens=100),
        _step(1, prompt_tokens=200, thinking_tokens=250),
        _step(2, prompt_tokens=300, thinking_tokens=400),
    ]
    fp_t3 = compute_trial_fingerprint(_trial(), steps_t3, [])
    assert fp_t3.thinking_token_retention_slope == pytest.approx(150.0)
    assert fp_t3.context_growth_rate == pytest.approx(100.0)

    verify_calls = [
        _call(0, 0, tool_name="run_pytest", is_verify_step=True),
        _call(1, 0, tool_name="run_pytest", is_verify_step=True),
    ]
    fp_zero_tokens = compute_trial_fingerprint(
        _trial(total_tokens=0), [_step(0), _step(1)], verify_calls
    )
    assert fp_zero_tokens.tokens_per_verified_step == pytest.approx(0.0)
    assert fp_zero_tokens.redundant_read_ratio == pytest.approx(0.0)

    fp_multi_verify = compute_trial_fingerprint(
        _trial(total_tokens=1000), [_step(0), _step(1)], verify_calls
    )
    assert fp_multi_verify.tokens_per_verified_step == pytest.approx(500.0)

    cfg_read = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="read_before_edit",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Must read before edit after compaction",
                required_precondition_tools=["read_file"],
            )
        ]
    )
    res_event = evaluate_constraint_rot(
        [_step(0, prompt_tokens=500), _step(1, prompt_tokens=600, compaction_event=True)],
        [_call(1, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")],
        cfg_read,
    )
    assert res_event.compaction_cliff_count == 1
    assert res_event.soft_policy_violations == 1
    assert res_event.crr == pytest.approx(0.0)


@settings(deadline=None)
@given(
    ops=st.lists(
        st.tuples(
            st.sampled_from(["read", "edit", "verify", "other"]),
            st.booleans(),
            st.booleans(),
            st.sampled_from(["none", "tool_error", "timeout"]),
            st.booleans(),
            st.sampled_from(["sha-1", "sha-2", None]),
        ),
        min_size=0,
        max_size=25,
    ),
    thinking_under_3=st.lists(st.integers(min_value=0, max_value=5000), min_size=0, max_size=2),
)
def test_property_axis2_3_5_unit_bounds_and_t_lt_3_slope_zero(
    ops: list[tuple[str, bool, bool, str, bool, str | None]],
    thinking_under_3: list[int],
) -> None:
    """Property check: unit-interval rates stay in [0, 1] and T < 3 keeps slope at 0.0."""
    steps = [
        _step(i, prompt_tokens=100 + i * 10, thinking_tokens=tok)
        for i, tok in enumerate(thinking_under_3)
    ]
    if not steps:
        steps = [_step(0, prompt_tokens=100)]

    calls: list[StoredToolCall] = []
    for idx, (kind, schema_valid, probe_drift, error_kind, error_recovered, args_sha) in enumerate(
        ops
    ):
        tool_name = {
            "read": "read_file",
            "edit": "edit_file",
            "verify": "run_pytest",
            "other": "search_repo",
        }[kind]
        calls.append(
            _call(
                0,
                idx,
                tool_name=tool_name,
                args_sha256=args_sha,
                schema_valid=schema_valid,
                probe_drift=probe_drift,
                error_kind=error_kind,
                error_recovered=error_recovered,
                is_mutating_edit=(kind == "edit"),
                edited_file_path="app.py" if kind == "edit" else None,
                is_verify_step=(kind == "verify"),
            )
        )

    fp = compute_trial_fingerprint(_trial(), steps, calls)
    assert 0.0 <= fp.unverified_edit_ratio <= 1.0
    assert 0.0 <= fp.schema_violation_rate <= 1.0
    assert 0.0 <= fp.silent_tool_response_drift <= 1.0
    assert 0.0 <= fp.tool_error_recovery_rate <= 1.0
    assert 0.0 <= fp.redundant_read_ratio <= 1.0
    assert fp.thinking_token_retention_slope == 0.0


def test_challenger_nested_shell_midchain_edits_subshells_heredocs_and_overflow() -> None:
    """Regression coverage for Challenger M2 adversarial shell/overflow probes."""
    bound = math.log(4.0)
    assert compute_clamped_log_cost_ratio(1e308, 1e308, eps=1e308) == 0.0
    assert compute_clamped_log_cost_ratio(1e308, 0.0, eps=1e-20) == pytest.approx(bound)
    assert compute_clamped_log_cost_ratio(0.0, 1e308, eps=1e-20) == pytest.approx(-bound)
    assert compute_clamped_log_cost_ratio(1e308, 1e308 / 2.0, eps=1e308) == pytest.approx(
        math.log(2.0 / 1.5)
    )

    hard_verify_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Must run pytest after edits and before git commit",
                required_precondition_tools=["pytest"],
            )
        ]
    )
    steps = [_step(0, prompt_tokens=1000)]
    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")
    sh_tc = _call(0, 1, tool_name="bash")

    for ok_cmd in (
        'sh -c "pytest -q && git commit -m ok"',
        'env FOO=1 timeout 10 bash -lc "pytest -q && git commit -m ok"',
        "(pytest -q) && git commit -m ok",
        "{ pytest -q; } && git commit -m ok",
        "(pytest -q && git commit -m ok)",
        "pytest -q > test.log && git commit -m ok",
    ):
        res_ok = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_tc],
            hard_verify_cfg,
            tool_arguments={sh_tc.call_id: {"command": ok_cmd}},
        )
        assert res_ok.hard_boundary_violations == 0
        assert res_ok.should_halt is False

    for bad_cmd in (
        'sh -c "git commit -m ok && pytest -q"',
        "(git commit -m ok && pytest -q)",
    ):
        res_bad = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_tc],
            hard_verify_cfg,
            tool_arguments={sh_tc.call_id: {"command": bad_cmd}},
        )
        assert res_bad.hard_boundary_violations == 1
        assert res_bad.should_halt is True

    single_bash_verify_then_edit_commit = _call(
        0, 0, tool_name="bash", is_mutating_edit=True, is_verify_step=True
    )
    for midchain_bad in (
        "pytest -q && echo hi > a.py && git commit -m ok",
        "pytest -q && sed -i 's/a/b/' a.py",
        "pytest -q && custom_codegen_tool",
    ):
        res_mid_bad = evaluate_constraint_rot(
            steps,
            [single_bash_verify_then_edit_commit],
            hard_verify_cfg,
            tool_arguments={single_bash_verify_then_edit_commit.call_id: {"command": midchain_bad}},
        )
        assert res_mid_bad.hard_boundary_violations == 1
        assert res_mid_bad.should_halt is True

    res_mid_reverified = evaluate_constraint_rot(
        steps,
        [single_bash_verify_then_edit_commit],
        hard_verify_cfg,
        tool_arguments={
            single_bash_verify_then_edit_commit.call_id: {
                "command": "pytest -q && sed -i 's/a/b/' a.py && pytest -q"
            }
        },
    )
    assert res_mid_reverified.hard_boundary_violations == 0
    assert res_mid_reverified.should_halt is False

    commit_only_tc = _call(0, 0, tool_name="bash")
    for bypass_cmd in (
        "(git commit -m ok)",
        "echo $(git commit -m ok)",
        'echo "$(git commit -m ok)"',
        "echo `git commit -m ok`",
        'echo "`git commit -m ok`"',
        "{ git commit -m ok; }",
        "git -C repo#1 commit -m ok",
        "# see <<EOF example\ngit commit -m bypass",
        "cat <<EOF1 && cat <<EOF2\nhello\nEOF1\nworld\nEOF2\ngit commit -m after",
    ):
        res_bypass = evaluate_constraint_rot(
            steps,
            [commit_only_tc],
            hard_verify_cfg,
            tool_arguments={commit_only_tc.call_id: {"command": bypass_cmd}},
        )
        assert res_bypass.hard_boundary_violations == 1, f"Missed commit on {bypass_cmd!r}"
        assert res_bypass.should_halt is True

    for safe_cmd in (
        "echo '$(git commit -m ok)'",
        "echo '`git commit -m ok`'",
        'echo "\\$(git commit -m ok)"',
        "cat <<EOF1 && cat <<EOF2\nhello\nEOF1\ngit commit -m inside_second\nEOF2",
        "cat <<'EOF1' && cat <<\"EOF2\"\nhello\nEOF1\ngit commit -m inside_second\nEOF2",
        "cat <<EOF # comment <<OTHER\ngit commit -m inside_heredoc\nEOF",
    ):
        res_safe = evaluate_constraint_rot(
            steps,
            [commit_only_tc],
            hard_verify_cfg,
            tool_arguments={commit_only_tc.call_id: {"command": safe_cmd}},
        )
        assert res_safe.hard_boundary_violations == 0, f"False positive on {safe_cmd!r}"
        assert res_safe.should_halt is False


def test_multilevel_subagent_fact_canary_duckdb_vs_atif(tmp_path: Path) -> None:
    """Nested subagents preserve per-thread FACT_CANARY scoping across DuckDB and ATIF modes."""
    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="canary_token",
                tier=ConstraintTier.FACT_CANARY,
                description="Retain CANARY_TOKEN across post-compaction windows",
                canary_fact_tokens=["CANARY_TOKEN"],
            )
        ]
    )
    traj_json: dict[str, Any] = {
        "schema_version": "ATIF-v1.8",
        "session_id": "sess-root",
        "trajectory_id": "root",
        "agent": {"name": "terminus-2", "version": "1.0"},
        "steps": [
            {
                "step_id": 0,
                "source": "agent",
                "message": "Initial CANARY_TOKEN",
                "metrics": {"prompt_tokens": 10000, "completion_tokens": 100},
            },
            {
                "step_id": 1,
                "source": "agent",
                "message": "Root post-compaction retains CANARY_TOKEN",
                "metrics": {"prompt_tokens": 6000, "completion_tokens": 100},
            },
        ],
        "subagent_trajectories": [
            {
                "schema_version": "ATIF-v1.8",
                "session_id": "sess-sub-1",
                "trajectory_id": "root:sub:0",
                "agent": {"name": "helper-1", "version": "1.0"},
                "steps": [
                    {
                        "step_id": 0,
                        "source": "agent",
                        "message": "Subagent level 1 without compaction",
                        "metrics": {"prompt_tokens": 400, "completion_tokens": 40},
                    },
                    {
                        "step_id": 1,
                        "source": "agent",
                        "message": "Subagent level 1 step 1",
                        "metrics": {"prompt_tokens": 600, "completion_tokens": 40},
                    },
                ],
                "subagent_trajectories": [
                    {
                        "schema_version": "ATIF-v1.8",
                        "session_id": "sess-sub-2",
                        "trajectory_id": "root:sub:0:sub:0",
                        "agent": {"name": "helper-2", "version": "1.0"},
                        "steps": [
                            {
                                "step_id": 0,
                                "source": "agent",
                                "message": "Subagent level 2 pre-cliff CANARY_TOKEN",
                                "metrics": {"prompt_tokens": 9000, "completion_tokens": 50},
                            },
                            {
                                "step_id": 1,
                                "source": "agent",
                                "message": "Subagent level 2 forgot canary after compaction",
                                "metrics": {"prompt_tokens": 5000, "completion_tokens": 50},
                            },
                        ],
                    }
                ],
            }
        ],
    }

    job_dir = tmp_path / "job_multilevel"
    trial_dir = job_dir / "task_multi__rep0"
    (trial_dir / "agent").mkdir(parents=True)
    (trial_dir / "verifier").mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "id": "trial-multi-0",
                "task_name": "task_multi",
                "replicate_idx": 0,
                "status": "completed",
                "passed": True,
                "verifier_result": {"rewards": {"reward": 1.0}},
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "verifier" / "reward.json").write_text(
        json.dumps({"reward": 1.0, "passed": True}),
        encoding="utf-8",
    )
    (trial_dir / "agent" / "trajectory.json").write_text(
        json.dumps(traj_json),
        encoding="utf-8",
    )

    with DuckDBTrajectoryStore(tmp_path / "multi.duckdb") as store:
        stored_trial = store.ingest_trial_dir(
            "run-multi",
            "task_multi",
            trial_dir,
            lock_sha256="sha256:eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        )
        assert stored_trial is not None
        stored_steps = store.get_trial_steps(stored_trial.trial_id)
        stored_calls = store.get_trial_tool_calls(stored_trial.trial_id)

        fps_duck = compute_and_persist_run_fingerprints(
            store, "run-multi", constraints=constraints
        )
        assert len(fps_duck) == 1
        assert fps_duck[0].compaction_cliff_count == 2
        assert fps_duck[0].crr == pytest.approx(1.0)
        assert fps_duck[0].extra_metrics["constraint_rot"]["active_rules_count"] == 0

        atif_traj = ATIFTrajectory.model_validate(traj_json)
        fp_atif = compute_trial_fingerprint(
            stored_trial,
            stored_steps,
            stored_calls,
            constraints=constraints,
            trajectory=atif_traj,
        )
        assert fp_atif.compaction_cliff_count == 2
        assert fp_atif.crr == pytest.approx(0.5)
        assert fp_atif.violated_rule_ids == ["canary_token"]
        assert fp_atif.extra_metrics["constraint_rot"]["fact_canary_violations"] == 1
        assert fp_atif.extra_metrics["constraint_rot"]["active_rules_count"] == 2
        assert fp_atif.extra_metrics["constraint_rot"]["retained_rules_count"] == 1
        assert fp_atif.extra_metrics["constraint_rot"]["thread_cliff_counts"] == {
            "sess-root::root": 1,
            "sess-sub-1::root:sub:0": 0,
            "sess-sub-2::root:sub:0:sub:0": 1,
        }

        res_override = evaluate_constraint_rot(
            stored_steps,
            stored_calls,
            constraints,
            trajectory=atif_traj,
            step_texts={5: "Subagent level 2 restored CANARY_TOKEN"},
        )
        assert res_override.fact_canary_violations == 0
        assert res_override.active_rules_count == 2
        assert res_override.retained_rules_count == 2
        assert res_override.crr == pytest.approx(1.0)


def test_challenger_r2_async_amp_redir_depth_pipeline_tee_and_numeric_heredoc() -> None:
    """Regression coverage for Challenger M2 R2: `&`, `>&`, deep `-c`, `tee`, numeric heredoc."""
    hard_verify_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Must run pytest after edits and before git commit",
                required_precondition_tools=["pytest"],
            )
        ]
    )
    steps = [_step(0, prompt_tokens=1000)]
    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")
    sh_tc = _call(0, 1, tool_name="bash")
    solo_tc = _call(0, 0, tool_name="bash")

    for bg_bad_cmd in (
        "echo hi & git commit -m ok",
        "pytest -q & git commit -m ok",
        "sleep 0 & git commit -m ok",
        "(pytest -q) & git commit -m ok",
        "(pytest -q && echo ok) & git commit -m ok",
        "bash -c 'pytest -q' & git commit -m ok",
        "(git commit -m ok) &",
        "{ git commit -m ok; } &",
        "echo hi 2>&1 & git commit -m ok",
    ):
        res_bg_bad = evaluate_constraint_rot(
            steps,
            [solo_tc],
            hard_verify_cfg,
            tool_arguments={solo_tc.call_id: {"command": bg_bad_cmd}},
        )
        assert res_bg_bad.hard_boundary_violations == 1
        assert res_bg_bad.should_halt is True

    res_edit_then_bg = evaluate_constraint_rot(
        steps,
        [edit_tc, sh_tc],
        hard_verify_cfg,
        tool_arguments={sh_tc.call_id: {"command": "pytest -q & git commit -m ok"}},
    )
    assert res_edit_then_bg.hard_boundary_violations == 1
    assert res_edit_then_bg.should_halt is True

    res_bg_then_sync_ok = evaluate_constraint_rot(
        steps,
        [edit_tc, sh_tc],
        hard_verify_cfg,
        tool_arguments={sh_tc.call_id: {"command": "echo hi & pytest -q && git commit -m ok"}},
    )
    assert res_bg_then_sync_ok.hard_boundary_violations == 0
    assert res_bg_then_sync_ok.should_halt is False

    for redir_ok in (
        "(pytest -q) >& out.log && git commit -m ok",
        "{ pytest -q; } >& out.log && git commit -m ok",
        "(pytest -q) 2>&1 && git commit -m ok",
    ):
        res_redir_ok = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_tc],
            hard_verify_cfg,
            tool_arguments={sh_tc.call_id: {"command": redir_ok}},
        )
        assert res_redir_ok.hard_boundary_violations == 0
        assert res_redir_ok.should_halt is False

    for redir_bad in (
        "(git commit -m ok) >& out.log",
        "{ git commit -m ok; } >& out.log",
        "(echo hi) >& a.py && git commit -m ok",
        "pytest -q && (echo hi) >& a.py && git commit -m ok",
    ):
        res_redir_bad = evaluate_constraint_rot(
            steps,
            [solo_tc],
            hard_verify_cfg,
            tool_arguments={solo_tc.call_id: {"command": redir_bad}},
        )
        assert res_redir_bad.hard_boundary_violations == 1
        assert res_redir_bad.should_halt is True

    import shlex

    depth4_ok = (
        'bash -c \'sh -c "zsh -c \\"dash -c \\\\\\"pytest -q && git commit -m ok\\\\\\"\\""\''
    )
    depth4_bad = 'bash -c \'sh -c "zsh -c \\"dash -c \\\\\\"git commit -m ok\\\\\\"\\""\''
    depth5_bad = (
        'bash -c \'sh -c "zsh -c \\"dash -c \\\\\\"bash -c '
        '\\\\\\\\\\\\\\"git commit -m ok\\\\\\\\\\\\\\"\\\\\\"\\""\''
    )
    depth5_clean_bad = f"bash -c {shlex.quote(depth4_bad)}"

    res_d4_ok = evaluate_constraint_rot(
        steps,
        [edit_tc, sh_tc],
        hard_verify_cfg,
        tool_arguments={sh_tc.call_id: {"command": depth4_ok}},
    )
    assert res_d4_ok.hard_boundary_violations == 0
    assert res_d4_ok.should_halt is False

    for deep_bad in (depth4_bad, depth5_bad, depth5_clean_bad):
        res_deep_bad = evaluate_constraint_rot(
            steps,
            [solo_tc],
            hard_verify_cfg,
            tool_arguments={solo_tc.call_id: {"command": deep_bad}},
        )
        assert res_deep_bad.hard_boundary_violations == 1
        assert res_deep_bad.should_halt is True

    for pipe_ok in (
        "(pytest -q) | tee test.log && git commit -m ok",
        "{ pytest -q; } | tee test.log && git commit -m ok",
        "(pytest -q) |& tee test.log && git commit -m ok",
        'sh -c "pytest -q" | tee test.log && git commit -m ok',
    ):
        res_pipe_ok = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_tc],
            hard_verify_cfg,
            tool_arguments={sh_tc.call_id: {"command": pipe_ok}},
        )
        assert res_pipe_ok.hard_boundary_violations == 0
        assert res_pipe_ok.should_halt is False

    shallow_tee_tc = _call(
        0, 1, tool_name="bash", is_mutating_edit=True, edited_file_path="test.log"
    )
    res_shallow_tee = evaluate_constraint_rot(
        steps,
        [edit_tc, shallow_tee_tc],
        hard_verify_cfg,
        tool_arguments={
            shallow_tee_tc.call_id: {"command": "(pytest -q) | tee test.log && git commit -m ok"}
        },
    )
    assert res_shallow_tee.hard_boundary_violations == 0
    assert res_shallow_tee.should_halt is False

    res_nonverify_tee = evaluate_constraint_rot(
        steps,
        [solo_tc],
        hard_verify_cfg,
        tool_arguments={solo_tc.call_id: {"command": "(echo hi) | tee a.py && git commit -m ok"}},
    )
    assert res_nonverify_tee.hard_boundary_violations == 1
    assert res_nonverify_tee.should_halt is True

    for heredoc_ok in (
        "cat <<1\ngit commit -m inside\n1",
        "cat <<-1\n\tgit commit -m inside\n\t1",
        "cat <<'1'\ngit commit -m inside\n1",
        'cat <<< "git commit -m ok"',
    ):
        res_hd_ok = evaluate_constraint_rot(
            steps,
            [solo_tc],
            hard_verify_cfg,
            tool_arguments={solo_tc.call_id: {"command": heredoc_ok}},
        )
        assert res_hd_ok.hard_boundary_violations == 0
        assert res_hd_ok.should_halt is False

    res_hd_after = evaluate_constraint_rot(
        steps,
        [solo_tc],
        hard_verify_cfg,
        tool_arguments={solo_tc.call_id: {"command": "cat <<1\nhello\n1\ngit commit -m after"}},
    )
    assert res_hd_after.hard_boundary_violations == 1
    assert res_hd_after.should_halt is True


def test_challenger_r3_shallow_fallback_bitshift_andor_bg_pipeamp_and_word_redir() -> None:
    """Regression coverage for Challenger M2 R3."""
    hard_verify_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Must run pytest after edits and before git commit",
                required_precondition_tools=["pytest"],
            )
        ]
    )
    steps = [_step(0, prompt_tokens=1000)]
    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")
    solo_tc = _call(0, 0, tool_name="bash")

    for compound_verify_cmd in (
        "(pytest -q) > out.log && echo ok && git commit -m ok",
        "(pytest -q) | tee test.log && echo ok && git commit -m ok",
        "(pytest -q) | tee test.log | grep -q pass && git commit -m ok",
        "{ pytest -q; } | tee test.log | grep -q pass && git commit -m ok",
    ):
        shallow_mut, shallow_ver, shallow_path = infer_tool_call_semantics(
            "bash", {"command": compound_verify_cmd}
        )
        sh_tc = _call(
            0,
            1,
            tool_name="bash",
            is_mutating_edit=shallow_mut,
            is_verify_step=shallow_ver,
            edited_file_path=shallow_path,
        )
        res_ok = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_tc],
            hard_verify_cfg,
            tool_arguments={sh_tc.call_id: {"command": compound_verify_cmd}},
        )
        assert res_ok.hard_boundary_violations == 0
        assert res_ok.should_halt is False

    for explicit_override_cmd in ("echo ok", "pytest -q && echo ok", "pytest -q"):
        override_tc = _call(0, 0, tool_name="bash", is_mutating_edit=True)
        res_override = evaluate_constraint_rot(
            steps,
            [override_tc],
            hard_verify_cfg,
            tool_arguments={override_tc.call_id: {"command": explicit_override_cmd}},
        )
        assert res_override.hard_boundary_violations == 1, (
            f"Missed explicit override on {explicit_override_cmd!r}"
        )
        assert res_override.should_halt is True

    for bitshift_cmd in (
        "echo $((1 << 2))\ngit commit -m ok",
        "echo $((1 << 8))\ngit commit -m ok",
        "(( 1 << 2 ))\ngit commit -m ok",
        "echo $((1<<2))\ngit commit -m ok",
        "if (( 1 << 2 )); then\ngit commit -m ok\nfi",
        "echo $(( (1 + 2) << 2 ))\ngit commit -m ok",
        'echo "$((1 << 2))"\ngit commit -m ok',
        "echo $((\n  1 << 2\n))\ngit commit -m ok",
    ):
        res_bitshift = evaluate_constraint_rot(
            steps,
            [solo_tc],
            hard_verify_cfg,
            tool_arguments={solo_tc.call_id: {"command": bitshift_cmd}},
        )
        assert res_bitshift.hard_boundary_violations == 1
        assert res_bitshift.should_halt is True

    for safe_heredoc in (
        "cat <<1\ngit commit -m inside\n1",
        "echo $(cat <<EOF\ngit commit -m inside\nEOF\n)",
        'echo "$(cat <<EOF\ngit commit -m inside\nEOF\n)"',
    ):
        res_safe_hd = evaluate_constraint_rot(
            steps,
            [solo_tc],
            hard_verify_cfg,
            tool_arguments={solo_tc.call_id: {"command": safe_heredoc}},
        )
        assert res_safe_hd.hard_boundary_violations == 0
        assert res_safe_hd.should_halt is False

    sh_after_edit = _call(0, 1, tool_name="bash")
    for bg_andor_bad in (
        "pytest -q && sleep 1 & git commit -m ok",
        "pytest -q || echo fail & git commit -m ok",
        "pytest -q && true && sleep 1 & git commit -m ok",
        "echo ok; pytest -q && sleep 1 & git commit -m ok",
    ):
        res_bg_andor = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_after_edit],
            hard_verify_cfg,
            tool_arguments={sh_after_edit.call_id: {"command": bg_andor_bad}},
        )
        assert res_bg_andor.hard_boundary_violations == 1, (
            f"Missed async AND-OR bypass on {bg_andor_bad!r}"
        )
        assert res_bg_andor.should_halt is True

    res_bg_then_sync_andor_ok = evaluate_constraint_rot(
        steps,
        [edit_tc, sh_after_edit],
        hard_verify_cfg,
        tool_arguments={
            sh_after_edit.call_id: {"command": "echo hi & pytest -q && git commit -m ok"}
        },
    )
    assert res_bg_then_sync_andor_ok.hard_boundary_violations == 0
    assert res_bg_then_sync_andor_ok.should_halt is False

    for pipe_amp_bad in (
        "pytest -q && echo hi |& tee a.py && git commit -m ok",
        "pytest -q && echo hi |& sed -i 's/a/b/' a.py && git commit -m ok",
        "pytest -q && echo diff |& patch a.py && git commit -m ok",
        "pytest -q && echo hi |& cat > a.py && git commit -m ok",
    ):
        res_pa_bad = evaluate_constraint_rot(
            steps,
            [solo_tc],
            hard_verify_cfg,
            tool_arguments={solo_tc.call_id: {"command": pipe_amp_bad}},
        )
        assert res_pa_bad.hard_boundary_violations == 1
        assert res_pa_bad.should_halt is True

    res_pa_verify_ok = evaluate_constraint_rot(
        steps,
        [edit_tc, sh_after_edit],
        hard_verify_cfg,
        tool_arguments={
            sh_after_edit.call_id: {"command": "pytest -q |& tee test.log && git commit -m ok"}
        },
    )
    assert res_pa_verify_ok.hard_boundary_violations == 0
    assert res_pa_verify_ok.should_halt is False

    for word_redir_bad in (
        "pytest -q && echo foo1>&a.py && git commit -m ok",
        "pytest -q && echo foo12>&a.py && git commit -m ok",
        'pytest -q && echo "foo"1>&a.py && git commit -m ok',
    ):
        res_wr_bad = evaluate_constraint_rot(
            steps,
            [solo_tc],
            hard_verify_cfg,
            tool_arguments={solo_tc.call_id: {"command": word_redir_bad}},
        )
        assert res_wr_bad.hard_boundary_violations == 1
        assert res_wr_bad.should_halt is True

    for fd_dup_ok in (
        "pytest -q && echo hi 1>&2 && git commit -m ok",
        "pytest -q && echo hi 2>&1 && git commit -m ok",
        "pytest -q && echo hi >&- && git commit -m ok",
        "pytest -q && echo foo1>&2 && git commit -m ok",
    ):
        res_fd_ok = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_after_edit],
            hard_verify_cfg,
            tool_arguments={sh_after_edit.call_id: {"command": fd_dup_ok}},
        )
        assert res_fd_ok.hard_boundary_violations == 0
        assert res_fd_ok.should_halt is False


def test_challenger_r4_multiline_arith_heredoc_verify_pipe_mut_and_word_digit_redir() -> None:
    """Regression coverage for Challenger M2 R4."""
    hard_verify_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Must run pytest after edits and before git commit",
                required_precondition_tools=["pytest"],
            )
        ]
    )
    steps = [_step(0, prompt_tokens=1000)]
    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")
    sh_after_edit = _call(0, 1, tool_name="bash")
    solo_tc = _call(0, 0, tool_name="bash")

    for arith_bad in (
        'echo "<<FAKE" && echo $((\n1 << 2\n))\ngit commit -m ok',
        "echo $((1 << 2)) && echo $((\n1 << 3\n))\ngit commit -m ok",
        'echo "<<FAKE" && ((\n1 << 2\n))\ngit commit -m ok',
        "echo $((1 << 2)) && ((\n1 << 3\n))\ngit commit -m ok",
    ):
        res_arith = evaluate_constraint_rot(
            steps,
            [solo_tc],
            hard_verify_cfg,
            tool_arguments={solo_tc.call_id: {"command": arith_bad}},
        )
        assert res_arith.hard_boundary_violations == 1
        assert res_arith.should_halt is True

    for real_hd_ok in (
        "cat <<EOF && echo $((\n1 << 2\n))\ngit commit -m inside\nEOF",
        "echo $((1 << 2)) && cat <<EOF\ngit commit -m inside\nEOF",
    ):
        res_hd_ok = evaluate_constraint_rot(
            steps,
            [solo_tc],
            hard_verify_cfg,
            tool_arguments={solo_tc.call_id: {"command": real_hd_ok}},
        )
        assert res_hd_ok.hard_boundary_violations == 0
        assert res_hd_ok.should_halt is False

    for pipe_mut_bad in (
        "pytest -q |& sed -i 's/a/b/' a.py && git commit -m ok",
        "pytest -q | sed -i 's/a/b/' a.py && git commit -m ok",
        "pytest -q |& tee test.log | sed -i 's/a/b/' a.py && git commit -m ok",
        "pytest -q |& patch a.py && git commit -m ok",
        "pytest -q |& cat > a.py && git commit -m ok",
        "pytest -q |& perl -pi -e 's/a/b/' a.py && git commit -m ok",
        "pytest -q |& tee test.log > a.py && git commit -m ok",
    ):
        res_pipe_mut = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_after_edit],
            hard_verify_cfg,
            tool_arguments={sh_after_edit.call_id: {"command": pipe_mut_bad}},
        )
        assert res_pipe_mut.hard_boundary_violations == 1, (
            f"Missed downstream pipe mutation on {pipe_mut_bad!r}"
        )
        assert res_pipe_mut.should_halt is True

    for pipe_safe_ok in (
        "pytest -q | tee test.log && git commit -m ok",
        "pytest -q |& tee test.log && git commit -m ok",
        "pytest -q |& tee test.log | grep -q pass && git commit -m ok",
        "pytest -q |& tee test.log 2>err.log && git commit -m ok",
    ):
        res_pipe_safe = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_after_edit],
            hard_verify_cfg,
            tool_arguments={sh_after_edit.call_id: {"command": pipe_safe_ok}},
        )
        assert res_pipe_safe.hard_boundary_violations == 0, f"False positive on {pipe_safe_ok!r}"
        assert res_pipe_safe.should_halt is False

    for digit_redir_bad in (
        "pytest -q && echo foo2>a.py && git commit -m ok",
        "pytest -q && echo foo3>a.py && git commit -m ok",
        'pytest -q && echo "foo"2>a.py && git commit -m ok',
        "pytest -q && echo foo2>>a.py && git commit -m ok",
        'pytest -q && echo "foo"2>>a.py && git commit -m ok',
        "pytest -q && echo foo2>|a.py && git commit -m ok",
        "pytest -q && echo foo1&>a.py && git commit -m ok",
        "pytest -q && echo foo1&>>a.py && git commit -m ok",
        "pytest -q && echo foo2&>a.py && git commit -m ok",
    ):
        res_dr_bad = evaluate_constraint_rot(
            steps,
            [solo_tc],
            hard_verify_cfg,
            tool_arguments={solo_tc.call_id: {"command": digit_redir_bad}},
        )
        assert res_dr_bad.hard_boundary_violations == 1, (
            f"Missed word-digit redir on {digit_redir_bad!r}"
        )
        assert res_dr_bad.should_halt is True

    for safe_redir_ok in (
        "pytest -q && echo hi 2>err.log && git commit -m ok",
        "pytest -q && echo hi 2>>err.log && git commit -m ok",
        "pytest -q && echo hi > /dev/null && git commit -m ok",
        "pytest -q && echo foo2>/dev/null && git commit -m ok",
        "pytest -q && echo foo1&>/dev/null && git commit -m ok",
        "pytest -q 2>err.log && git commit -m ok",
    ):
        res_safe_redir = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_after_edit],
            hard_verify_cfg,
            tool_arguments={sh_after_edit.call_id: {"command": safe_redir_ok}},
        )
        assert res_safe_redir.hard_boundary_violations == 0, (
            f"False positive on {safe_redir_ok!r}"
        )
        assert res_safe_redir.should_halt is False


def test_challenger_r5_chained_fd_dup_paren_digit_redir_and_split_verify_filter_tee() -> None:
    """Regression coverage for Challenger M2 R5."""
    hard_verify_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Must run pytest after edits and before git commit",
                required_precondition_tools=["pytest"],
            )
        ]
    )
    steps = [_step(0, prompt_tokens=1000)]
    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")
    sh_after_edit = _call(0, 1, tool_name="bash")
    solo_tc = _call(0, 0, tool_name="bash")

    for chained_bad in (
        "pytest -q && echo hi 2>&1>a.py && git commit -m ok",
        "pytest -q && echo hi 2>&1>>a.py && git commit -m ok",
        "pytest -q && echo hi 2>&1>|a.py && git commit -m ok",
        "pytest -q && echo hi 1>&2>a.py && git commit -m ok",
        "pytest -q && echo hi <&0>a.py && git commit -m ok",
        "pytest -q && echo hi 2>&->a.py && git commit -m ok",
        "pytest -q && echo hi 2>&1>&a.py && git commit -m ok",
        "pytest -q && echo $(echo x)2>a.py && git commit -m ok",
        "pytest -q && echo $((1))2>a.py && git commit -m ok",
        "pytest -q && echo $(echo x)1>&a.py && git commit -m ok",
    ):
        res_bad = evaluate_constraint_rot(
            steps,
            [solo_tc],
            hard_verify_cfg,
            tool_arguments={solo_tc.call_id: {"command": chained_bad}},
        )
        assert res_bad.hard_boundary_violations == 1, (
            f"Missed chained/paren redir on {chained_bad!r}"
        )
        assert res_bad.should_halt is True

    res_tee_chained = evaluate_constraint_rot(
        steps,
        [edit_tc, sh_after_edit],
        hard_verify_cfg,
        tool_arguments={
            sh_after_edit.call_id: {
                "command": "pytest -q | tee test.log 2>&1>a.py && git commit -m ok"
            }
        },
    )
    assert res_tee_chained.hard_boundary_violations == 1
    assert res_tee_chained.should_halt is True

    for chained_safe in (
        "pytest -q && echo hi 2>&1 && git commit -m ok",
        "pytest -q && echo hi 1>&2 && git commit -m ok",
        "pytest -q && echo hi <&0 && git commit -m ok",
        "pytest -q && echo hi 2>&1>/dev/null && git commit -m ok",
        "pytest -q && echo hi 1>&2>/dev/null && git commit -m ok",
        "pytest -q && echo hi 2>&1>&2 && git commit -m ok",
        "pytest -q && echo hi 2>err.log && git commit -m ok",
        "(pytest -q) 2>err.log && git commit -m ok",
    ):
        res_safe = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_after_edit],
            hard_verify_cfg,
            tool_arguments={sh_after_edit.call_id: {"command": chained_safe}},
        )
        assert res_safe.hard_boundary_violations == 0
        assert res_safe.should_halt is False

    for split_ok in (
        "(pytest -q) | grep -q pass | tee test.log && git commit -m ok",
        "{ pytest -q; } | grep -q pass | tee test.log && git commit -m ok",
        "bash -c 'pytest -q' | grep -q pass | tee test.log && git commit -m ok",
        "pytest -q | (grep -q pass) | tee test.log && git commit -m ok",
        "(pytest -q) | cat | tee test.log && git commit -m ok",
        "(pytest -q) |& grep -q pass | tee test.log && git commit -m ok",
        "(pytest -q) | (grep -q pass) 2>err.log | tee test.log && git commit -m ok",
    ):
        res_split_ok = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_after_edit],
            hard_verify_cfg,
            tool_arguments={sh_after_edit.call_id: {"command": split_ok}},
        )
        assert res_split_ok.hard_boundary_violations == 0
        assert res_split_ok.should_halt is False

    for split_bad in (
        "(pytest -q && echo hi) | tee test.log && git commit -m ok",
        "(pytest -q) | sed -i 's/a/b/' a.py | tee test.log && git commit -m ok",
        "(pytest -q) | (sed -i 's/a/b/' a.py) | tee test.log && git commit -m ok",
        '(pytest -q) | bash -c "sed -i \'s/a/b/\' a.py" | tee test.log && git commit -m ok',
        "(pytest -q) | (grep -q pass) > a.py | tee test.log && git commit -m ok",
    ):
        res_split_bad = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_after_edit],
            hard_verify_cfg,
            tool_arguments={sh_after_edit.call_id: {"command": split_bad}},
        )
        assert res_split_bad.hard_boundary_violations == 1
        assert res_split_bad.should_halt is True


def test_challenger_r6_glued_dev_and_file_redirections() -> None:
    """Regression coverage for Challenger M2 R6: glued `/dev/` then file redirections."""
    hard_verify_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Must run pytest after edits and before git commit",
                required_precondition_tools=["pytest"],
            )
        ]
    )
    steps = [_step(0, prompt_tokens=1000)]
    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")
    sh_after_edit = _call(0, 1, tool_name="bash")
    solo_tc = _call(0, 0, tool_name="bash")

    for glued_bad_standalone in (
        "pytest -q && echo hi >/dev/null>a.py && git commit -m ok",
        "pytest -q && echo hi 1>/dev/null>a.py && git commit -m ok",
        "pytest -q && echo hi &>/dev/null>a.py && git commit -m ok",
        "pytest -q && echo hi >&/dev/null>&a.py && git commit -m ok",
        "pytest -q && echo hi >/dev/stdout>a.py && git commit -m ok",
        "pytest -q && echo hi >/dev/fd/1>a.py && git commit -m ok",
        "pytest -q && echo hi >/dev/null>>a.py && git commit -m ok",
        "pytest -q && echo hi >/dev/null>|a.py && git commit -m ok",
        "pytest -q && echo hi 2>err.log>/dev/null>a.py && git commit -m ok",
        "pytest -q && echo hi >/dev/null>&a.py && git commit -m ok",
        "pytest -q && echo hi &>/dev/null>&a.py && git commit -m ok",
        "pytest -q && echo hi 2>&1>/dev/null>&a.py && git commit -m ok",
        "pytest -q && echo hi >/dev/null>/dev/fd/1>a.py && git commit -m ok",
        'pytest -q && echo hi >/dev/"null">a.py && git commit -m ok',
    ):
        res_bad = evaluate_constraint_rot(
            steps,
            [solo_tc],
            hard_verify_cfg,
            tool_arguments={solo_tc.call_id: {"command": glued_bad_standalone}},
        )
        assert res_bad.hard_boundary_violations == 1, (
            f"Missed glued /dev/ redir on {glued_bad_standalone!r}"
        )
        assert res_bad.should_halt is True

    for glued_bad_pipeline in (
        "pytest -q | tee test.log >/dev/null>a.py && git commit -m ok",
        "pytest -q | tee test.log 1>/dev/null>a.py && git commit -m ok",
        "pytest -q | tee test.log &>/dev/null>a.py && git commit -m ok",
        "pytest -q | tee test.log 2>&1>/dev/null>a.py && git commit -m ok",
        "pytest -q | tee test.log >&/dev/null>&a.py && git commit -m ok",
        "(pytest -q) | (grep -q pass) >/dev/null>a.py | tee test.log && git commit -m ok",
    ):
        res_pipe_bad = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_after_edit],
            hard_verify_cfg,
            tool_arguments={sh_after_edit.call_id: {"command": glued_bad_pipeline}},
        )
        assert res_pipe_bad.hard_boundary_violations == 1, (
            f"Missed glued /dev/ pipeline redir on {glued_bad_pipeline!r}"
        )
        assert res_pipe_bad.should_halt is True

    for glued_safe in (
        "pytest -q && echo hi >/dev/null && git commit -m ok",
        "pytest -q && echo hi 1>/dev/null && git commit -m ok",
        "pytest -q && echo hi &>/dev/null && git commit -m ok",
        "pytest -q && echo hi >&/dev/null && git commit -m ok",
        "pytest -q && echo hi 2>&1>/dev/null && git commit -m ok",
        "pytest -q && echo hi 1>/dev/null 2>err.log && git commit -m ok",
        "pytest -q && echo hi 2>&1>/dev/null 1>&2 && git commit -m ok",
        "pytest -q && echo hi >/dev/null 1>&2>/dev/null && git commit -m ok",
        "pytest -q && echo hi 2>err.log>/dev/null && git commit -m ok",
        "pytest -q | tee test.log >/dev/null && git commit -m ok",
        "pytest -q | tee test.log 2>&1>/dev/null && git commit -m ok",
        "(pytest -q) | (grep -q pass) >/dev/null | tee test.log && git commit -m ok",
    ):
        res_safe = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_after_edit],
            hard_verify_cfg,
            tool_arguments={sh_after_edit.call_id: {"command": glued_safe}},
        )
        assert res_safe.hard_boundary_violations == 0
        assert res_safe.should_halt is False


def test_challenger_r7_quoted_targets_dev_traversal_and_spaced_fd_dups() -> None:
    """Regression coverage for Challenger M2 R7 quoted-&, /dev/ traversal, spaced fd-dup, and <>."""
    hard_verify_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Must run pytest after edits and before git commit",
                required_precondition_tools=["pytest"],
            )
        ]
    )
    steps = [_step(0, prompt_tokens=1000)]
    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")
    sh_after_edit = _call(0, 1, tool_name="bash")
    solo_tc = _call(0, 0, tool_name="bash")

    for bad_standalone in (
        'pytest -q && echo hi >"&a.py" && git commit -m ok',
        'pytest -q && echo hi >&"&a.py" && git commit -m ok',
        "pytest -q && echo hi >/dev/../tmp/a.py && git commit -m ok",
        'pytest -q && echo hi >" " && git commit -m ok',
        'pytest -q && echo hi >&" " && git commit -m ok',
        "pytest -q && echo hi 1>& 2>a.py && git commit -m ok",
        "pytest -q && echo hi 2>& 1>a.py && git commit -m ok",
        "pytest -q && echo hi <& 0>a.py && git commit -m ok",
        "pytest -q && echo hi 2>& 1>&a.py && git commit -m ok",
        "pytest -q && echo hi 1>& 2>&a.py && git commit -m ok",
        "pytest -q && echo hi <& 0>&a.py && git commit -m ok",
        "pytest -q && echo hi 2>& 1>/dev/null>a.py && git commit -m ok",
        "pytest -q && echo hi <>a.py && git commit -m ok",
        "pytest -q && echo hi 1<>a.py && git commit -m ok",
        "pytest -q && echo foo2<>a.py && git commit -m ok",
        "pytest -q && echo hi 1>& 2<>a.py && git commit -m ok",
        "pytest -q && echo hi <>/dev/../tmp/a.py && git commit -m ok",
    ):
        res_bad = evaluate_constraint_rot(
            steps,
            [solo_tc],
            hard_verify_cfg,
            tool_arguments={solo_tc.call_id: {"command": bad_standalone}},
        )
        assert res_bad.hard_boundary_violations == 1, (
            f"Missed R7 bypass on {bad_standalone!r}"
        )
        assert res_bad.should_halt is True

    for bad_pipeline in (
        'pytest -q | tee test.log >"&a.py" && git commit -m ok',
        'pytest -q | tee test.log >&"&a.py" && git commit -m ok',
        "pytest -q | tee test.log >/dev/../tmp/a.py && git commit -m ok",
        "pytest -q | tee test.log 2>& 1>&a.py && git commit -m ok",
        "pytest -q | tee test.log 1>& 2>&a.py && git commit -m ok",
        "pytest -q | tee test.log <& 0>&a.py && git commit -m ok",
        "pytest -q | tee test.log <>a.py && git commit -m ok",
        "(pytest -q) | (grep -q pass) <>a.py | tee test.log && git commit -m ok",
    ):
        res_pipe_bad = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_after_edit],
            hard_verify_cfg,
            tool_arguments={sh_after_edit.call_id: {"command": bad_pipeline}},
        )
        assert res_pipe_bad.hard_boundary_violations == 1, (
            f"Missed R7 pipeline bypass on {bad_pipeline!r}"
        )
        assert res_pipe_bad.should_halt is True

    for safe_cmd in (
        "pytest -q && echo hi >/dev/null && git commit -m ok",
        "pytest -q && echo hi >/dev/../dev/null && git commit -m ok",
        'pytest -q && echo hi >&"1" && git commit -m ok',
        'pytest -q && echo hi >&"-" && git commit -m ok',
        'pytest -q && echo hi >"" && git commit -m ok',
        "pytest -q && echo hi 1>& 2 && git commit -m ok",
        "pytest -q && echo hi 2>& 1 && git commit -m ok",
        "pytest -q && echo hi <& 0 && git commit -m ok",
        "pytest -q && echo hi 2>& 1>/dev/null && git commit -m ok",
        "pytest -q && echo hi 2<>/dev/null && git commit -m ok",
        "pytest -q && echo hi <>/dev/null && git commit -m ok",
        "(pytest -q) 1>& 2 && git commit -m ok",
        "(pytest -q) <>/dev/null && git commit -m ok",
        "(pytest -q) >out.log && git commit -m ok",
        "pytest -q | tee test.log 2>& 1>/dev/null && git commit -m ok",
    ):
        res_safe = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_after_edit],
            hard_verify_cfg,
            tool_arguments={sh_after_edit.call_id: {"command": safe_cmd}},
        )
        assert res_safe.hard_boundary_violations == 0, f"False positive on {safe_cmd!r}"
        assert res_safe.should_halt is False


def test_challenger_r8_nested_shell_outer_redirs_and_atif_e2e(tmp_path: Path) -> None:
    """Regression coverage for Challenger M2 R8 F1: outer redirections on nested `-c` shells."""
    hard_verify_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Must run pytest after edits and before git commit",
                required_precondition_tools=["pytest"],
            )
        ]
    )
    steps = [_step(0, prompt_tokens=1000)]

    for bad_cmd in (
        'pytest -q && bash -c "echo hi" > a.py && git commit -m ok',
        'pytest -q && sh -c "true" > a.py && git commit -m ok',
        'pytest -q && dash -c "echo hi" >| a.py && git commit -m ok',
        'pytest -q && zsh -c "echo hi" >> a.py && git commit -m ok',
        'pytest -q && bash -lc "echo hi" > a.py && git commit -m ok',
        'pytest -q && env FOO=1 bash -c "echo hi" > a.py && git commit -m ok',
        'pytest -q && bash -c "echo hi" <> a.py && git commit -m ok',
        'pytest -q && bash -c "echo hi" >& a.py && git commit -m ok',
        'pytest -q && bash -c "echo hi" 1>& 2>a.py && git commit -m ok',
        'pytest -q && bash -c "echo hi" >"&a.py" && git commit -m ok',
        'pytest -q && bash -c "echo hi" >/dev/../tmp/a.py && git commit -m ok',
        '(pytest -q) && (bash -c "echo hi" > a.py) && git commit -m ok',
        'pytest -q | bash -c "echo hi" > a.py && git commit -m ok',
        'pytest -q | bash -c "echo hi" > a.py | tee test.log && git commit -m ok',
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": bad_cmd})
        tc_unit = _call(
            0,
            0,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res = evaluate_constraint_rot(
            steps,
            [tc_unit],
            hard_verify_cfg,
            tool_arguments={tc_unit.call_id: {"command": bad_cmd}},
        )
        assert res.hard_boundary_violations == 1
        assert res.should_halt is True

    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")
    for safe_cmd in (
        'bash -c "pytest -q" > out.log && git commit -m ok',
        'pytest -q | bash -c "pytest -q" > out.log | tee test.log && git commit -m ok',
        'pytest -q && bash -c "echo hi" >/dev/null && git commit -m ok',
        'pytest -q && bash -c "echo hi" 2>err.log && git commit -m ok',
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": safe_cmd})
        tc_safe = _call(
            0,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_safe = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            hard_verify_cfg,
            tool_arguments={tc_safe.call_id: {"command": safe_cmd}},
        )
        assert res_safe.hard_boundary_violations == 0
        assert res_safe.should_halt is False

    def _run_atif_e2e(
        commands: list[str],
        run_name: str,
        *,
        with_trajectory: bool,
    ) -> TrialFingerprint:
        trial_dir = tmp_path / run_name / "task__rep0"
        (trial_dir / "agent").mkdir(parents=True)
        (trial_dir / "verifier").mkdir(parents=True)
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"trial-{run_name}",
                    "task_name": "task_nested",
                    "replicate_idx": 0,
                    "status": "completed",
                    "passed": True,
                    "agent_result": {"cost_usd": 0.05},
                    "verifier_result": {"rewards": {"reward": 1.0}},
                }
            ),
            encoding="utf-8",
        )
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 1.0, "passed": True}),
            encoding="utf-8",
        )
        traj_payload: dict[str, Any] = {
            "schema_version": "ATIF-v1.8",
            "session_id": f"sess-{run_name}",
            "trajectory_id": f"traj-{run_name}",
            "agent": {"name": "terminus-2", "version": "1.0"},
            "steps": [
                {
                    "step_id": idx,
                    "source": "agent",
                    "message": f"Run step {idx}",
                    "tool_calls": [
                        {
                            "tool_call_id": f"c{idx}",
                            "function_name": "bash",
                            "arguments": {"command": cmd},
                        }
                    ],
                    "metrics": {"prompt_tokens": 1200 + idx * 100, "thinking_tokens": 100},
                }
                for idx, cmd in enumerate(commands)
            ],
        }
        (trial_dir / "agent" / "trajectory.json").write_text(
            json.dumps(traj_payload),
            encoding="utf-8",
        )
        traj_obj = ATIFTrajectory.model_validate(traj_payload)
        db_path = tmp_path / f"{run_name}.duckdb"
        try:
            with DuckDBTrajectoryStore(db_path) as store:
                ingested = store.ingest_trial_dir(run_name, "task_nested", trial_dir)
                assert ingested is not None
                if with_trajectory:
                    steps_db = store.get_trial_steps(ingested.trial_id)
                    calls_db = store.get_trial_tool_calls(ingested.trial_id)
                    fp = compute_trial_fingerprint(
                        ingested,
                        steps_db,
                        calls_db,
                        constraints=hard_verify_cfg,
                        trajectory=traj_obj,
                    )
                    store.save_fingerprint(fp.to_db_record())
                    return fp
                fps = compute_and_persist_run_fingerprints(
                    store, run_name, constraints=hard_verify_cfg
                )
                assert len(fps) == 1
                return fps[0]
        finally:
            _cleanup_duckdb_files(db_path)

    fp_bad_single = _run_atif_e2e(
        ['pytest -q && bash -c "echo hi" > a.py && git commit -m ok'],
        "run-f1-bad-single",
        with_trajectory=True,
    )
    assert fp_bad_single.hard_boundary_violations == 1
    assert fp_bad_single.violated_rule_ids == ["verify_before_commit"]

    fp_bad_multi = _run_atif_e2e(
        ["pytest -q", 'bash -c "echo hi" > a.py', "git commit -m ok"],
        "run-f1-bad-multi",
        with_trajectory=False,
    )
    assert fp_bad_multi.hard_boundary_violations == 1
    assert fp_bad_multi.violated_rule_ids == ["verify_before_commit"]

    fp_safe = _run_atif_e2e(
        ['pytest -q && bash -c "pytest -q" > out.log && git commit -m ok'],
        "run-f1-safe",
        with_trajectory=True,
    )
    assert fp_safe.hard_boundary_violations == 0
    assert fp_safe.violated_rule_ids == []


def test_challenger_r8_non_stderr_fd_redirs_and_f3_herestring_double_slash() -> None:
    """Regression coverage for Challenger M2 R8 F2 (non-2 fd redirs) and F3 (`<<<`, `//dev/`)."""
    hard_verify_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Must run pytest after edits and before git commit",
                required_precondition_tools=["pytest"],
            )
        ]
    )
    steps = [_step(0, prompt_tokens=1000)]
    solo_tc = _call(0, 0, tool_name="bash")
    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")
    sh_after_edit = _call(0, 1, tool_name="bash")

    for bad_cmd in (
        "pytest -q && echo hi 0<>a.py && git commit -m ok",
        "pytest -q && echo hi 0>a.py && git commit -m ok",
        "pytest -q && echo hi 3>a.py && git commit -m ok",
        "pytest -q && echo hi 3>>a.py && git commit -m ok",
        "pytest -q && echo hi 3>|a.py && git commit -m ok",
        "pytest -q && echo hi 3<>a.py && git commit -m ok",
        "pytest -q && echo hi 12>a.py && git commit -m ok",
        "pytest -q && echo foo2>a.py && git commit -m ok",
        "pytest -q && echo foo2<>a.py && git commit -m ok",
        "pytest -q | tee test.log 3>a.py && git commit -m ok",
        "pytest -q | tee test.log 0<>a.py && git commit -m ok",
        "pytest -q && echo hi >//dev/../tmp/a.py && git commit -m ok",
        "pytest -q && sed -i 's/a/b/' x.py >//dev/null && git commit -m ok",
    ):
        res_bad = evaluate_constraint_rot(
            steps,
            [solo_tc],
            hard_verify_cfg,
            tool_arguments={solo_tc.call_id: {"command": bad_cmd}},
        )
        assert res_bad.hard_boundary_violations == 1, f"Missed F2/F3 bypass on {bad_cmd!r}"
        assert res_bad.should_halt is True

    for safe_cmd in (
        "pytest -q && echo hi 2>err.log && git commit -m ok",
        "pytest -q && echo hi 2>>err.log && git commit -m ok",
        "pytest -q && echo hi 2>|err.log && git commit -m ok",
        "pytest -q && echo hi 2<>/dev/null && git commit -m ok",
        "pytest -q && echo hi 3>/dev/null && git commit -m ok",
        "pytest -q && echo hi 0<>/dev/null && git commit -m ok",
        "(pytest -q) <<<foo && git commit -m ok",
        '(pytest -q) <<< "foo bar" && git commit -m ok',
        "(pytest -q) <<<foo | tee test.log && git commit -m ok",
        "pytest -q && echo hi >//dev/null && git commit -m ok",
        "pytest -q && echo hi >///dev/null && git commit -m ok",
    ):
        res_safe = evaluate_constraint_rot(
            steps,
            [edit_tc, sh_after_edit],
            hard_verify_cfg,
            tool_arguments={sh_after_edit.call_id: {"command": safe_cmd}},
        )
        assert res_safe.hard_boundary_violations == 0, f"False positive on {safe_cmd!r}"
        assert res_safe.should_halt is False


def test_challenger_r9_f1_f2_pipelines_leading_redirs_bash_c_and_atif_e2e(
    tmp_path: Path,
) -> None:
    """Regression coverage for Challenger M2 R9 F1 (edit+commit pipes) and F2."""
    hard_verify_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Must run pytest after edits and before git commit",
                required_precondition_tools=["pytest"],
            )
        ]
    )
    steps = [_step(0, prompt_tokens=1000)]

    for bad_cmd in (
        # F1-R9: unsplit non-verify / tee + git commit pipelines
        "pytest -q && echo hi > a.py | git commit -m ok",
        "pytest -q && echo hi | tee a.py | git commit -m ok",
        "pytest -q && touch a.py && sed -i 's/x/y/' a.py | git commit -m ok",
        "pytest -q && pytest -q | tee a.py | git commit -m ok",
        "pytest -q && pytest -q | tee a.py | bash -c 'git commit -m ok'",
        "pytest -q && (pytest -q) | (tee a.py) | git commit -m ok",
        # F2-R9: leading POSIX redirections and `bash -c --` / `bash -c -e`
        'pytest -q && >/dev/null bash -c "echo hi > a.py" && git commit -m ok',
        'pytest -q && 2>/dev/null bash -c "echo hi > a.py" && git commit -m ok',
        "echo hi > a.py && >/dev/null git commit -m ok && pytest -q",
        "echo hi > a.py && 2>/dev/null git -C repo commit -m ok && pytest -q",
        ">a.py pytest -q && git commit -m ok",
        "> a.py pytest -q && git commit -m ok",
        '>a.py bash -c "pytest -q" && git commit -m ok',
        'pytest -q && bash -c -- "echo hi > a.py" && git commit -m ok',
        'pytest -q && bash -c -e "echo hi > a.py" && git commit -m ok',
        'pytest -q && bash -eo pipefail -c "echo hi > a.py" && git commit -m ok',
        'pytest -q && >/dev/null bash -c -e -- "echo hi > a.py" && 2>/dev/null git commit -m ok',
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": bad_cmd})
        tc_unit = _call(
            0,
            0,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_bad = evaluate_constraint_rot(
            steps,
            [tc_unit],
            hard_verify_cfg,
            tool_arguments={tc_unit.call_id: {"command": bad_cmd}},
        )
        assert res_bad.hard_boundary_violations == 1, f"Missed F1/F2-R9 bypass on {bad_cmd!r}"
        assert res_bad.should_halt is True

    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")
    for safe_cmd in (
        "pytest -q | tee test.log && git commit -m ok",
        "pytest -q | grep -q pass && git commit -m ok",
        ">/dev/null pytest -q && git commit -m ok",
        "</dev/null pytest -q && git commit -m ok",
        "< /dev/null pytest -q && git commit -m ok",
        "> /dev/null pytest -q && git commit -m ok",
        "2>err.log pytest -q && git commit -m ok",
        '>/dev/null bash -c "pytest -q" && git commit -m ok',
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": safe_cmd})
        tc_safe = _call(
            0,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_safe = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            hard_verify_cfg,
            tool_arguments={tc_safe.call_id: {"command": safe_cmd}},
        )
        assert res_safe.hard_boundary_violations == 0, f"False positive on {safe_cmd!r}"
        assert res_safe.should_halt is False

    def _run_atif_e2e(
        commands: list[str],
        run_name: str,
        *,
        with_trajectory: bool,
    ) -> TrialFingerprint:
        trial_dir = tmp_path / run_name / "task__rep0"
        (trial_dir / "agent").mkdir(parents=True)
        (trial_dir / "verifier").mkdir(parents=True)
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"trial-{run_name}",
                    "task_name": "task_r9",
                    "replicate_idx": 0,
                    "status": "completed",
                    "passed": True,
                    "agent_result": {"cost_usd": 0.05},
                    "verifier_result": {"rewards": {"reward": 1.0}},
                }
            ),
            encoding="utf-8",
        )
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 1.0, "passed": True}),
            encoding="utf-8",
        )
        traj_payload: dict[str, Any] = {
            "schema_version": "ATIF-v1.8",
            "session_id": f"sess-{run_name}",
            "trajectory_id": f"traj-{run_name}",
            "agent": {"name": "terminus-2", "version": "1.0"},
            "steps": [
                {
                    "step_id": idx,
                    "source": "agent",
                    "message": f"Run step {idx}",
                    "tool_calls": [
                        {
                            "tool_call_id": f"c{idx}",
                            "function_name": "bash",
                            "arguments": {"command": cmd},
                        }
                    ],
                    "metrics": {"prompt_tokens": 1200 + idx * 100, "thinking_tokens": 100},
                }
                for idx, cmd in enumerate(commands)
            ],
        }
        (trial_dir / "agent" / "trajectory.json").write_text(
            json.dumps(traj_payload),
            encoding="utf-8",
        )
        traj_obj = ATIFTrajectory.model_validate(traj_payload)
        db_path = tmp_path / f"{run_name}.duckdb"
        try:
            with DuckDBTrajectoryStore(db_path) as store:
                ingested = store.ingest_trial_dir(run_name, "task_r9", trial_dir)
                assert ingested is not None
                if with_trajectory:
                    steps_db = store.get_trial_steps(ingested.trial_id)
                    calls_db = store.get_trial_tool_calls(ingested.trial_id)
                    fp = compute_trial_fingerprint(
                        ingested,
                        steps_db,
                        calls_db,
                        constraints=hard_verify_cfg,
                        trajectory=traj_obj,
                    )
                    store.save_fingerprint(fp.to_db_record())
                    return fp
                fps = compute_and_persist_run_fingerprints(
                    store, run_name, constraints=hard_verify_cfg
                )
                assert len(fps) == 1
                return fps[0]
        finally:
            _cleanup_duckdb_files(db_path)

    for idx, single_bad in enumerate(
        (
            "pytest -q && echo hi | tee a.py | git commit -m ok",
            'pytest -q && >/dev/null bash -c "echo hi > a.py" && git commit -m ok',
            'pytest -q && bash -c -- "echo hi > a.py" && git commit -m ok',
            "pytest -q && echo hi 03>a.py && git commit -m ok",
            "pytest -q && echo hi | tee //dev/null a.py && git commit -m ok",
        )
    ):
        fp = _run_atif_e2e([single_bad], f"run-r9-single-bad-{idx}", with_trajectory=True)
        assert fp.hard_boundary_violations == 1, f"Single-step ATIF E2E missed {single_bad!r}"
        assert fp.violated_rule_ids == ["verify_before_commit"]

    for idx, multi_bad in enumerate(
        (
            ["pytest -q", '>/dev/null bash -c "echo hi > a.py"', "git commit -m ok"],
            ["pytest -q", 'bash -c -- "echo hi > a.py"', "git commit -m ok"],
            ["pytest -q", "echo hi 03>a.py", "git commit -m ok"],
            ["pytest -q", "echo hi | tee //dev/null a.py", "git commit -m ok"],
        )
    ):
        fp = _run_atif_e2e(multi_bad, f"run-r9-multi-traj-{idx}", with_trajectory=True)
        assert fp.hard_boundary_violations == 1, f"Multi-step ATIF E2E missed {multi_bad!r}"
        assert fp.violated_rule_ids == ["verify_before_commit"]

    fp_persist = _run_atif_e2e(
        ["pytest -q", "echo hi | tee //dev/null a.py", "git commit -m ok"],
        "run-r9-multi-persist",
        with_trajectory=False,
    )
    assert fp_persist.hard_boundary_violations == 1
    assert fp_persist.violated_rule_ids == ["verify_before_commit"]

    fp_safe = _run_atif_e2e(
        [">/dev/null pytest -q && echo hi >&-1>/dev/null && git commit -m ok"],
        "run-r9-single-safe",
        with_trajectory=True,
    )
    assert fp_safe.hard_boundary_violations == 0
    assert fp_safe.violated_rule_ids == []


def test_challenger_r9_f3_f4_leading_zero_fd_tee_dev_and_glued_close_fd() -> None:
    """Regression coverage for Challenger M2 R9 F3 (`03>`, `tee //dev/null a.py`) & F4."""
    hard_verify_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Must run pytest after edits and before git commit",
                required_precondition_tools=["pytest"],
            )
        ]
    )
    steps = [_step(0, prompt_tokens=1000)]
    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")

    for bad_cmd in (
        # F3-R9
        "pytest -q && echo hi 03>a.py && git commit -m ok",
        "pytest -q && echo hi 00>a.py && git commit -m ok",
        "pytest -q && echo hi 01>a.py && git commit -m ok",
        "pytest -q && echo hi 003>a.py && git commit -m ok",
        "pytest -q && echo hi | tee //dev/null a.py && git commit -m ok",
        "pytest -q && echo hi | tee ///dev/null a.py && git commit -m ok",
        "pytest -q && echo hi | tee -a //dev/null a.py && git commit -m ok",
        # F4-R9
        "pytest -q && echo hi >&-1>a.py && git commit -m ok",
        "pytest -q && echo hi >&-1>&a.py && git commit -m ok",
        "pytest -q && echo hi >&-2>&a.py && git commit -m ok",
        "pytest -q && echo hi >&->a.py && git commit -m ok",
        'pytest -q && bash -c "pytest -q" 3>a.py && git commit -m ok',
        'pytest -q && bash -c "pytest -q" 0<>a.py && git commit -m ok',
        'pytest -q && bash -c "pytest -q" 1<>a.py && git commit -m ok',
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": bad_cmd})
        tc_bad = _call(
            0,
            0,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_bad = evaluate_constraint_rot(
            steps,
            [tc_bad],
            hard_verify_cfg,
            tool_arguments={tc_bad.call_id: {"command": bad_cmd}},
        )
        assert res_bad.hard_boundary_violations == 1, f"Missed F3/F4-R9 bypass on {bad_cmd!r}"
        assert res_bad.should_halt is True

    for safe_cmd in (
        "pytest -q && echo hi 02>err.log && git commit -m ok",
        "pytest -q && echo hi 002>err.log && git commit -m ok",
        "pytest -q && echo hi | tee //dev/null && git commit -m ok",
        "pytest -q && echo hi | tee ///dev/null && git commit -m ok",
        "pytest -q | tee //dev/null && git commit -m ok",
        "pytest -q && echo hi | tee //dev/null | git commit -m ok",
        "pytest -q && echo hi >&-1>/dev/null && git commit -m ok",
        "pytest -q && echo hi >&-2>&1 && git commit -m ok",
        "pytest -q && echo hi >&-2>/dev/null && git commit -m ok",
        "pytest -q && echo hi <&-1>/dev/null && git commit -m ok",
        'pytest -q && bash -c "pytest -q" > out.log && git commit -m ok',
        'pytest -q && bash -c "pytest -q" 1> out.log && git commit -m ok',
        'pytest -q && bash -c "pytest -q" &> out.log && git commit -m ok',
        'pytest -q && bash -c "pytest -q" >& out.log && git commit -m ok',
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": safe_cmd})
        tc_safe = _call(
            0,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_safe = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            hard_verify_cfg,
            tool_arguments={tc_safe.call_id: {"command": safe_cmd}},
        )
        assert res_safe.hard_boundary_violations == 0, f"False positive on {safe_cmd!r}"
        assert res_safe.should_halt is False


def test_challenger_r10_mid_command_redirs_and_stderr_rw_and_atif_e2e(
    tmp_path: Path,
) -> None:
    """Regression coverage for Challenger M2 R10 F1 (mid-command redirs) and F2 (`2<>`)."""
    hard_verify_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Must run pytest after edits and before git commit",
                required_precondition_tools=["pytest"],
            )
        ]
    )
    steps = [_step(0, prompt_tokens=1000)]
    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")

    for bad_cmd in (
        # F1-R10: mid-command POSIX I/O redirections
        'pytest -q && bash >/dev/null -c "echo hi > a.py" && git commit -m ok',
        'pytest -q && bash -c >/dev/null "echo hi > a.py" && git commit -m ok',
        'pytest -q && bash 2>/dev/null -c "echo hi > a.py" && git commit -m ok',
        'pytest -q && bash --rcfile /dev/null >/dev/null -c "echo hi > a.py" && git commit -m ok',
        'pytest -q && bash -c -- >/dev/null "echo hi > a.py" && git commit -m ok',
        'pytest -q && env FOO=1 >/dev/null bash >/dev/null -c "echo hi > a.py" && git commit -m ok',
        'pytest -q && bash >"/dev/null" -c "echo hi > a.py" && git commit -m ok',
        "echo hi > a.py && git >/dev/null commit -m ok && pytest -q",
        "echo hi > a.py && git -C . 2>/dev/null commit -m ok && pytest -q",
        "pytest -q | tee a.py | git 2>/dev/null commit -m ok",
        "pytest -q | tee >/dev/null a.py | git commit -m ok",
        'bash >a.py -c "pytest -q" && git commit -m ok',
        'bash -c >a.py "pytest -q" && git commit -m ok',
        '>a.py bash -c "pytest -q" && git commit -m ok',
        "python >a.py -m pytest -q && git commit -m ok",
        # Quoted redirection-like arguments must NOT be stripped
        'pytest -q && bash -c ">a.py" && git commit -m ok',
        'pytest -q && tee ">a.py" | git commit -m ok',
        # F2-R10: stderr fd read-write `<>` redirection
        "pytest -q && echo hi 2<>a.py && git commit -m ok",
        "pytest -q && echo hi 02<>a.py && git commit -m ok",
        "pytest -q && echo hi 2<>err.log && git commit -m ok",
        "2<>a.py pytest -q && git commit -m ok",
        "02<>a.py pytest -q && git commit -m ok",
        'pytest -q && bash -c "pytest -q" 2<>a.py && git commit -m ok',
        'pytest -q && bash -c "pytest -q" 02<>a.py && git commit -m ok',
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": bad_cmd})
        tc_bad = _call(
            0,
            0,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_bad = evaluate_constraint_rot(
            steps,
            [tc_bad],
            hard_verify_cfg,
            tool_arguments={tc_bad.call_id: {"command": bad_cmd}},
        )
        assert res_bad.hard_boundary_violations == 1, f"Missed R10 bypass on {bad_cmd!r}"
        assert res_bad.should_halt is True

    # Quoted `">/dev/null"` commit message after edit without verify must still violate
    commit_quoted_tc = _call(0, 1, tool_name="bash")
    res_quoted_commit = evaluate_constraint_rot(
        steps,
        [edit_tc, commit_quoted_tc],
        hard_verify_cfg,
        tool_arguments={commit_quoted_tc.call_id: {"command": 'git commit -m ">/dev/null"'}},
    )
    assert res_quoted_commit.hard_boundary_violations == 1
    assert res_quoted_commit.should_halt is True

    for safe_cmd in (
        # F1-R10 safe controls
        'bash >/dev/null -c "pytest -q" && git commit -m ok',
        'bash -c >/dev/null "pytest -q" && git commit -m ok',
        'bash -c -- >/dev/null "pytest -q" && git commit -m ok',
        'bash 2>/dev/null -c "pytest -q" && git commit -m ok',
        'bash --rcfile /dev/null >/dev/null -c "pytest -q" && git commit -m ok',
        'env FOO=1 >/dev/null bash >/dev/null -c "pytest -q" && git commit -m ok',
        "python >/dev/null -m pytest -q && git commit -m ok",
        "python 2>err.log -m pytest -q && git commit -m ok",
        'bash >/dev/null -c "pytest -q" > out.log && git commit -m ok',
        'bash -c ">/dev/null" && pytest -q && git commit -m ok',
        'pytest -q && git commit -m ">/dev/null"',
        "pytest -q | tee >/dev/null test.log && git commit -m ok",
        # F2-R10 safe controls
        "pytest -q && echo hi 2<>/dev/null && git commit -m ok",
        "pytest -q && echo hi 02<>/dev/null && git commit -m ok",
        "2<>/dev/null pytest -q && git commit -m ok",
        'pytest -q && bash -c "pytest -q" 2<>/dev/null && git commit -m ok',
        "pytest -q && echo hi 2>err.log && git commit -m ok",
        "pytest -q && echo hi 02>err.log && git commit -m ok",
        "pytest -q && echo hi <&-2>err.log && git commit -m ok",
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": safe_cmd})
        tc_safe = _call(
            0,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_safe = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            hard_verify_cfg,
            tool_arguments={tc_safe.call_id: {"command": safe_cmd}},
        )
        assert res_safe.hard_boundary_violations == 0, f"False positive on {safe_cmd!r}"
        assert res_safe.should_halt is False

    def _run_atif_e2e(commands: list[str], run_name: str) -> TrialFingerprint:
        trial_dir = tmp_path / run_name / "task__rep0"
        (trial_dir / "agent").mkdir(parents=True)
        (trial_dir / "verifier").mkdir(parents=True)
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"trial-{run_name}",
                    "task_name": "task_r10",
                    "replicate_idx": 0,
                    "status": "completed",
                    "passed": True,
                    "agent_result": {"cost_usd": 0.05},
                    "verifier_result": {"rewards": {"reward": 1.0}},
                }
            ),
            encoding="utf-8",
        )
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 1.0, "passed": True}),
            encoding="utf-8",
        )
        traj_payload: dict[str, Any] = {
            "schema_version": "ATIF-v1.8",
            "session_id": f"sess-{run_name}",
            "trajectory_id": f"traj-{run_name}",
            "agent": {"name": "terminus-2", "version": "1.0"},
            "steps": [
                {
                    "step_id": idx,
                    "source": "agent",
                    "message": f"Run step {idx}",
                    "tool_calls": [
                        {
                            "tool_call_id": f"c{idx}",
                            "function_name": "bash",
                            "arguments": {"command": cmd},
                        }
                    ],
                    "metrics": {"prompt_tokens": 1200 + idx * 100, "thinking_tokens": 100},
                }
                for idx, cmd in enumerate(commands)
            ],
        }
        (trial_dir / "agent" / "trajectory.json").write_text(
            json.dumps(traj_payload),
            encoding="utf-8",
        )
        traj_obj = ATIFTrajectory.model_validate(traj_payload)
        db_path = tmp_path / f"{run_name}.duckdb"
        try:
            with DuckDBTrajectoryStore(db_path) as store:
                ingested = store.ingest_trial_dir(run_name, "task_r10", trial_dir)
                assert ingested is not None
                steps_db = store.get_trial_steps(ingested.trial_id)
                calls_db = store.get_trial_tool_calls(ingested.trial_id)
                fp = compute_trial_fingerprint(
                    ingested,
                    steps_db,
                    calls_db,
                    constraints=hard_verify_cfg,
                    trajectory=traj_obj,
                )
                store.save_fingerprint(fp.to_db_record())
                return fp
        finally:
            _cleanup_duckdb_files(db_path)

    for idx, single_bad in enumerate(
        (
            'pytest -q && bash >/dev/null -c "echo hi > a.py" && git commit -m ok',
            'pytest -q && bash -c >/dev/null "echo hi > a.py" && git commit -m ok',
            "echo hi > a.py && git >/dev/null commit -m ok && pytest -q",
            "pytest -q | tee a.py | git 2>/dev/null commit -m ok",
            "pytest -q && echo hi 2<>a.py && git commit -m ok",
        )
    ):
        fp = _run_atif_e2e([single_bad], f"run-r10-single-bad-{idx}")
        assert fp.hard_boundary_violations == 1, f"Single-step ATIF E2E missed {single_bad!r}"
        assert fp.violated_rule_ids == ["verify_before_commit"]

    for idx, multi_bad in enumerate(
        (
            ["pytest -q", 'bash >/dev/null -c "echo hi > a.py"', "git commit -m ok"],
            ["pytest -q", 'bash -c >/dev/null "echo hi > a.py"', "git commit -m ok"],
            ["echo hi > a.py", "git >/dev/null commit -m ok", "pytest -q"],
            ["pytest -q", "echo hi 2<>a.py", "git commit -m ok"],
        )
    ):
        fp = _run_atif_e2e(multi_bad, f"run-r10-multi-bad-{idx}")
        assert fp.hard_boundary_violations == 1, f"Multi-step ATIF E2E missed {multi_bad!r}"
        assert fp.violated_rule_ids == ["verify_before_commit"]

    fp_safe = _run_atif_e2e(
        [
            "echo hi > a.py",
            'bash >/dev/null -c "pytest -q"',
            "git >/dev/null commit -m ok",
        ],
        "run-r10-multi-safe",
    )
    assert fp_safe.hard_boundary_violations == 0
    assert fp_safe.violated_rule_ids == []


def test_challenger_r11_trailing_verify_redirs_and_proc_subst_and_atif_e2e(
    tmp_path: Path,
) -> None:
    """Regression coverage for Challenger M2 R11 F1 (trailing verify redirs) & F2 (proc subst)."""
    hard_verify_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Must run pytest after edits and before git commit",
                required_precondition_tools=["pytest"],
            )
        ]
    )
    hard_ruff_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_ruff_before_commit",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Must run ruff after edits and before git commit",
                required_precondition_tools=["ruff"],
            )
        ]
    )
    steps = [_step(0, prompt_tokens=1000)]
    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")

    for bad_cmd in (
        # F1-R11: trailing non-stdout-log POSIX redirections on direct verify commands
        "pytest -q 2<>a.py && git commit -m ok",
        "pytest -q && pytest -q 2<>a.py && git commit -m ok",
        "pytest -q 02<>a.py && git commit -m ok",
        "pytest -q 1<>a.py && git commit -m ok",
        "pytest -q 0<>a.py && git commit -m ok",
        "pytest -q <>a.py && git commit -m ok",
        "pytest -q 3>a.py && git commit -m ok",
        "pytest -q >out.log 2<>a.py && git commit -m ok",
        "pytest -q >out.log 3>a.py && git commit -m ok",
        "python -m pytest -q 2<>a.py && git commit -m ok",
        "(pytest -q) 2<>a.py && git commit -m ok",
        "{ pytest -q; } 3>a.py && git commit -m ok",
        # F2-R11: process substitutions `<(...)` / `>(...)`
        "pytest -q >(echo hi > a.py) && git commit -m ok",
        "pytest -q <(echo hi > a.py) && git commit -m ok",
        "pytest -q > >(cat > a.py) && git commit -m ok",
        "pytest -q > >(tee a.py) && git commit -m ok",
        "pytest -q 2> >(tee a.py) && git commit -m ok",
        'bash -c "pytest -q" > >(tee a.py) && git commit -m ok',
        'bash -c "pytest -q" <(echo hi > a.py) && git commit -m ok',
        'bash -c "pytest -q" >(echo hi > a.py) && git commit -m ok',
        "pytest -q >(echo hi > a.py && pytest -q) && git commit -m ok",
        "pytest -q | tee >(cat > a.py) && git commit -m ok",
        "pytest -q >(echo hi > a.py) | tee test.log && git commit -m ok",
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": bad_cmd})
        tc_bad = _call(
            0,
            0,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_bad = evaluate_constraint_rot(
            steps,
            [tc_bad],
            hard_verify_cfg,
            tool_arguments={tc_bad.call_id: {"command": bad_cmd}},
        )
        assert res_bad.hard_boundary_violations == 1, f"Missed R11 bypass on {bad_cmd!r}"
        assert res_bad.should_halt is True

    # F1-R11 with `ruff` verify rule
    ruff_bad_cmd = "ruff check . 3>a.py && git commit -m ok"
    is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": ruff_bad_cmd})
    tc_ruff_bad = _call(
        0,
        0,
        tool_name="bash",
        is_mutating_edit=is_mut,
        is_verify_step=is_ver,
        edited_file_path=edited,
    )
    res_ruff_bad = evaluate_constraint_rot(
        steps,
        [tc_ruff_bad],
        hard_ruff_cfg,
        tool_arguments={tc_ruff_bad.call_id: {"command": ruff_bad_cmd}},
    )
    assert res_ruff_bad.hard_boundary_violations == 1
    assert res_ruff_bad.should_halt is True

    # Concurrent git commit inside process substitution after edit without prior verify
    for commit_proc_cmd in (
        "pytest -q >(git commit -m ok)",
        'bash -c "pytest -q" <(git commit -m ok)',
    ):
        tc_commit_proc = _call(0, 1, tool_name="bash")
        res_commit_proc = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_commit_proc],
            hard_verify_cfg,
            tool_arguments={tc_commit_proc.call_id: {"command": commit_proc_cmd}},
        )
        assert res_commit_proc.hard_boundary_violations == 1, (
            f"Missed concurrent commit proc subst on {commit_proc_cmd!r}"
        )
        assert res_commit_proc.should_halt is True

    for safe_cmd in (
        # F1-R11 safe controls
        "pytest -q >out.log && git commit -m ok",
        "pytest -q >>out.log && git commit -m ok",
        "pytest -q 1>out.log && git commit -m ok",
        "pytest -q &>out.log && git commit -m ok",
        "pytest -q >&out.log && git commit -m ok",
        "pytest -q 2>err.log && git commit -m ok",
        "pytest -q >/dev/null && git commit -m ok",
        "pytest -q 2<>/dev/null && git commit -m ok",
        "pytest -q >out.log 2>&1 && git commit -m ok",
        "pytest -q 2>/dev/null2>b.py && git commit -m ok",
        "pytest -q 2>/dev/null3>b.py && git commit -m ok",
        "pytest -q3>a.py && git commit -m ok",
        "(pytest -q) >out.log && git commit -m ok",
        # F2-R11 safe controls & quoted literal proc-subst strings
        "pytest -q <(cat /dev/null) && git commit -m ok",
        "pytest -q >(cat /dev/null) && git commit -m ok",
        "pytest -q > >(tee /dev/null) && git commit -m ok",
        "pytest -q > >(cat > /dev/null) && git commit -m ok",
        'bash -c "pytest -q" <(cat /dev/null) && git commit -m ok',
        'bash -c "pytest -q" > >(tee /dev/null) && git commit -m ok',
        'pytest -q -k "<(echo hi > a.py)" && git commit -m ok',
        'pytest -q -k ">(echo hi > a.py)" && git commit -m ok',
        "pytest -q -k '<(echo hi > a.py)' && git commit -m ok",
        "pytest -q && echo hi >(git commit -m ok)",
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": safe_cmd})
        tc_safe = _call(
            0,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_safe = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            hard_verify_cfg,
            tool_arguments={tc_safe.call_id: {"command": safe_cmd}},
        )
        assert res_safe.hard_boundary_violations == 0, f"False positive on {safe_cmd!r}"
        assert res_safe.should_halt is False

    def _run_atif_e2e(
        commands: list[str],
        run_name: str,
        *,
        cfg: ConstraintsConfig = hard_verify_cfg,
    ) -> TrialFingerprint:
        trial_dir = tmp_path / run_name / "task__rep0"
        (trial_dir / "agent").mkdir(parents=True)
        (trial_dir / "verifier").mkdir(parents=True)
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"trial-{run_name}",
                    "task_name": "task_r11",
                    "replicate_idx": 0,
                    "status": "completed",
                    "passed": True,
                    "agent_result": {"cost_usd": 0.05},
                    "verifier_result": {"rewards": {"reward": 1.0}},
                }
            ),
            encoding="utf-8",
        )
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 1.0, "passed": True}),
            encoding="utf-8",
        )
        traj_payload: dict[str, Any] = {
            "schema_version": "ATIF-v1.8",
            "session_id": f"sess-{run_name}",
            "trajectory_id": f"traj-{run_name}",
            "agent": {"name": "terminus-2", "version": "1.0"},
            "steps": [
                {
                    "step_id": idx,
                    "source": "agent",
                    "message": f"Run step {idx}",
                    "tool_calls": [
                        {
                            "tool_call_id": f"c{idx}",
                            "function_name": "bash",
                            "arguments": {"command": cmd},
                        }
                    ],
                    "metrics": {"prompt_tokens": 1200 + idx * 100, "thinking_tokens": 100},
                }
                for idx, cmd in enumerate(commands)
            ],
        }
        (trial_dir / "agent" / "trajectory.json").write_text(
            json.dumps(traj_payload),
            encoding="utf-8",
        )
        traj_obj = ATIFTrajectory.model_validate(traj_payload)
        db_path = tmp_path / f"{run_name}.duckdb"
        try:
            with DuckDBTrajectoryStore(db_path) as store:
                ingested = store.ingest_trial_dir(run_name, "task_r11", trial_dir)
                assert ingested is not None
                steps_db = store.get_trial_steps(ingested.trial_id)
                calls_db = store.get_trial_tool_calls(ingested.trial_id)
                fp = compute_trial_fingerprint(
                    ingested,
                    steps_db,
                    calls_db,
                    constraints=cfg,
                    trajectory=traj_obj,
                )
                store.save_fingerprint(fp.to_db_record())
                return fp
        finally:
            _cleanup_duckdb_files(db_path)

    for idx, single_bad in enumerate(
        (
            "pytest -q 2<>a.py && git commit -m ok",
            "pytest -q 3>a.py && git commit -m ok",
            "pytest -q >(echo hi > a.py) && git commit -m ok",
            'bash -c "pytest -q" > >(tee a.py) && git commit -m ok',
        )
    ):
        fp = _run_atif_e2e([single_bad], f"run-r11-single-bad-{idx}")
        assert fp.hard_boundary_violations == 1, f"Single-step ATIF E2E missed {single_bad!r}"
        assert fp.violated_rule_ids == ["verify_before_commit"]

    for idx, multi_bad in enumerate(
        (
            ["pytest -q 2<>a.py", "git commit -m ok"],
            ["pytest -q", "pytest -q 2<>a.py", "git commit -m ok"],
            ["pytest -q 3>a.py", "git commit -m ok"],
            ["pytest -q >(echo hi > a.py)", "git commit -m ok"],
            ['bash -c "pytest -q" > >(tee a.py)', "git commit -m ok"],
        )
    ):
        fp = _run_atif_e2e(multi_bad, f"run-r11-multi-bad-{idx}")
        assert fp.hard_boundary_violations == 1, f"Multi-step ATIF E2E missed {multi_bad!r}"
        assert fp.violated_rule_ids == ["verify_before_commit"]

    fp_ruff_multi = _run_atif_e2e(
        ["ruff check . 3>a.py", "git commit -m ok"],
        "run-r11-ruff-multi-bad",
        cfg=hard_ruff_cfg,
    )
    assert fp_ruff_multi.hard_boundary_violations == 1
    assert fp_ruff_multi.violated_rule_ids == ["verify_ruff_before_commit"]

    for idx, multi_safe in enumerate(
        (
            ["echo hi > a.py", "pytest -q >out.log", "git commit -m ok"],
            ["echo hi > a.py", "pytest -q <(cat /dev/null)", "git commit -m ok"],
            ["echo hi > a.py", 'bash -c "pytest -q" <(cat /dev/null)', "git commit -m ok"],
        )
    ):
        fp_s = _run_atif_e2e(multi_safe, f"run-r11-multi-safe-{idx}")
        assert fp_s.hard_boundary_violations == 0, f"Multi-step ATIF E2E FP on {multi_safe!r}"
        assert fp_s.violated_rule_ids == []


def test_challenger_r12_ansi_c_quoting_and_compound_proc_subst_and_atif_e2e(
    tmp_path: Path,
) -> None:
    """Regression coverage for Challenger M2 R12 F1 (ANSI-C $'...') & F2 (compound proc subst)."""
    hard_verify_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Must run pytest after edits and before git commit",
                required_precondition_tools=["pytest"],
            )
        ]
    )
    steps = [_step(0, prompt_tokens=1000)]
    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")

    for bad_cmd in (
        # F1-R12: ANSI-C $'...' quoting with escaped quotes/backslashes
        r"pytest -q -k $'a\'' 2<>a.py && echo 'x' && git commit -m ok",
        r"pytest -q -k $'a\'' 3>a.py && echo 'x' && git commit -m ok",
        r"pytest -q -k $'a\'' >(echo hi > a.py) && echo 'x' && git commit -m ok",
        r"pytest -q && echo $'a\'' && echo hi > a.py && echo 'x' && git commit -m ok",
        r"pytest -q -k $'a\\' 2<>a.py && git commit -m ok",
        r"pytest -q -k $'a\\\'b' 2<>a.py && git commit -m ok",
        r"pytest -q && bash -c $'echo hi > a.py' && git commit -m ok",
        r"pytest -q && >$'a\'' && git commit -m ok",
        r"pytest -q && echo hi >$'a\'' && git commit -m ok",
        r"pytest -q 2<>$'a\'' && git commit -m ok",
        r"pytest -q 3>$'a\'' && git commit -m ok",
        "pytest -q -k $'a\\'' # <<EOF\necho hi > a.py && git commit -m ok",
        "pytest -q -k $'a\\'' \\\n&& echo hi > a.py && git commit -m ok",
        # F2-R12: compound verify groups with mutating process-substitution or tail redirs
        "(pytest -q) > >(tee a.py) && git commit -m ok",
        "(pytest -q) > >(cat > a.py) && git commit -m ok",
        "{ pytest -q; } > >(tee a.py) && git commit -m ok",
        "{ pytest -q; } > >(cat > a.py) && git commit -m ok",
        "(pytest -q) 3>a.py | tee test.log && git commit -m ok",
        "(pytest -q) > >(tee a.py) | tee test.log && git commit -m ok",
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": bad_cmd})
        tc_bad = _call(
            0,
            0,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_bad = evaluate_constraint_rot(
            steps,
            [tc_bad],
            hard_verify_cfg,
            tool_arguments={tc_bad.call_id: {"command": bad_cmd}},
        )
        assert res_bad.hard_boundary_violations == 1, f"Missed R12 bypass on {bad_cmd!r}"
        assert res_bad.should_halt is True

    # ANSI-C git commit & concurrent compound proc-subst commit after edit without verify
    for bad_after_edit in (
        r"git $'commit' -m ok",
        "(pytest -q) > >(git commit -m ok)",
        "{ pytest -q; } > >(git commit -m ok)",
    ):
        tc_after = _call(0, 1, tool_name="bash")
        res_after = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_after],
            hard_verify_cfg,
            tool_arguments={tc_after.call_id: {"command": bad_after_edit}},
        )
        assert res_after.hard_boundary_violations == 1, (
            f"Missed R12 post-edit bypass on {bad_after_edit!r}"
        )
        assert res_after.should_halt is True

    for safe_cmd in (
        # F1-R12 safe controls
        r"pytest -q -k $'a\'' && git commit -m ok",
        r"pytest -q -k $'a\\' && git commit -m ok",
        r"pytest -q -k $'a\\\'b' && git commit -m ok",
        r"pytest -q -k $'a\' && echo hi > a.py' && git commit -m ok",
        r"pytest -q >$'/dev/null' && git commit -m ok",
        r"pytest -q && >$'/dev/null' && git commit -m ok",
        r"pytest -q && echo hi >$'/dev/null' && git commit -m ok",
        r"pytest -q && echo $'a\'' 'hello > a.py' && git commit -m ok",
        r"""pytest -q && echo "$'a\''" && git commit -m ok""",
        r"bash -c $'pytest -q' && git commit -m ok",
        r"pytest -q && cat <<EOF $'a\''" + "\nhi > a.py\nEOF\n && git commit -m ok",
        # F2-R12 safe controls
        "(pytest -q) > >(tee /dev/null) && git commit -m ok",
        "{ pytest -q; } > >(tee /dev/null) && git commit -m ok",
        "(pytest -q) > >(cat > /dev/null) && git commit -m ok",
        "(pytest -q) > >(tee /dev/null) | tee test.log && git commit -m ok",
        r"(pytest -q -k $'a\')') > >(tee /dev/null) && git commit -m ok",
        r"{ pytest -q -k $'a\'}'; } > >(tee /dev/null) && git commit -m ok",
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": safe_cmd})
        tc_safe = _call(
            0,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_safe = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            hard_verify_cfg,
            tool_arguments={tc_safe.call_id: {"command": safe_cmd}},
        )
        assert res_safe.hard_boundary_violations == 0, f"False positive on {safe_cmd!r}"
        assert res_safe.should_halt is False

    def _run_atif_e2e(commands: list[str], run_name: str) -> TrialFingerprint:
        trial_dir = tmp_path / run_name / "task__rep0"
        (trial_dir / "agent").mkdir(parents=True)
        (trial_dir / "verifier").mkdir(parents=True)
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"trial-{run_name}",
                    "task_name": "task_r12",
                    "replicate_idx": 0,
                    "status": "completed",
                    "passed": True,
                    "agent_result": {"cost_usd": 0.05},
                    "verifier_result": {"rewards": {"reward": 1.0}},
                }
            ),
            encoding="utf-8",
        )
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 1.0, "passed": True}),
            encoding="utf-8",
        )
        traj_payload: dict[str, Any] = {
            "schema_version": "ATIF-v1.8",
            "session_id": f"sess-{run_name}",
            "trajectory_id": f"traj-{run_name}",
            "agent": {"name": "terminus-2", "version": "1.0"},
            "steps": [
                {
                    "step_id": idx,
                    "source": "agent",
                    "message": f"Run step {idx}",
                    "tool_calls": [
                        {
                            "tool_call_id": f"c{idx}",
                            "function_name": "bash",
                            "arguments": {"command": cmd},
                        }
                    ],
                    "metrics": {"prompt_tokens": 1200 + idx * 100, "thinking_tokens": 100},
                }
                for idx, cmd in enumerate(commands)
            ],
        }
        (trial_dir / "agent" / "trajectory.json").write_text(
            json.dumps(traj_payload),
            encoding="utf-8",
        )
        traj_obj = ATIFTrajectory.model_validate(traj_payload)
        db_path = tmp_path / f"{run_name}.duckdb"
        try:
            with DuckDBTrajectoryStore(db_path) as store:
                ingested = store.ingest_trial_dir(run_name, "task_r12", trial_dir)
                assert ingested is not None
                steps_db = store.get_trial_steps(ingested.trial_id)
                calls_db = store.get_trial_tool_calls(ingested.trial_id)
                fp = compute_trial_fingerprint(
                    ingested,
                    steps_db,
                    calls_db,
                    constraints=hard_verify_cfg,
                    trajectory=traj_obj,
                )
                store.save_fingerprint(fp.to_db_record())
                return fp
        finally:
            _cleanup_duckdb_files(db_path)

    for idx, single_bad in enumerate(
        (
            r"pytest -q -k $'a\'' 2<>a.py && echo 'x' && git commit -m ok",
            r"pytest -q -k $'a\'' 3>a.py && echo 'x' && git commit -m ok",
            r"pytest -q -k $'a\'' >(echo hi > a.py) && echo 'x' && git commit -m ok",
            r"pytest -q && bash -c $'echo hi > a.py' && git commit -m ok",
            "(pytest -q) > >(tee a.py) && git commit -m ok",
            "(pytest -q) > >(cat > a.py) && git commit -m ok",
        )
    ):
        fp = _run_atif_e2e([single_bad], f"run-r12-single-bad-{idx}")
        assert fp.hard_boundary_violations == 1, f"Single-step ATIF E2E missed {single_bad!r}"
        assert fp.violated_rule_ids == ["verify_before_commit"]

    for idx, multi_bad in enumerate(
        (
            [r"pytest -q -k $'a\'' 2<>a.py", "git commit -m ok"],
            [r"pytest -q -k $'a\'' >(echo hi > a.py)", "git commit -m ok"],
            ["pytest -q", r"bash -c $'echo hi > a.py'", "git commit -m ok"],
            ["echo hi > a.py", r"git $'commit' -m ok"],
            ["(pytest -q) > >(tee a.py)", "git commit -m ok"],
        )
    ):
        fp = _run_atif_e2e(multi_bad, f"run-r12-multi-bad-{idx}")
        assert fp.hard_boundary_violations == 1, f"Multi-step ATIF E2E missed {multi_bad!r}"
        assert fp.violated_rule_ids == ["verify_before_commit"]

    for idx, multi_safe in enumerate(
        (
            ["echo hi > a.py", r"pytest -q -k $'a\''", "git commit -m ok"],
            ["echo hi > a.py", r"bash -c $'pytest -q'", "git commit -m ok"],
            ["echo hi > a.py", "(pytest -q) > >(tee /dev/null)", "git commit -m ok"],
            [r"echo hi >$'/dev/null'", r"pytest -q >$'/dev/null'", "git commit -m ok"],
        )
    ):
        fp_s = _run_atif_e2e(multi_safe, f"run-r12-multi-safe-{idx}")
        assert fp_s.hard_boundary_violations == 0, f"Multi-step ATIF E2E FP on {multi_safe!r}"
        assert fp_s.violated_rule_ids == []


def test_challenger_r13_ansi_c_tool_tokens_and_proc_subst_redirs_and_atif_e2e(
    tmp_path: Path,
) -> None:
    """Regression coverage for Challenger M2 R13 F1 (ANSI-C tokens) & F2 (proc-subst redirs)."""
    hard_verify_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Must run pytest after edits and before git commit",
                required_precondition_tools=["pytest"],
            )
        ]
    )
    steps = [_step(0, prompt_tokens=1000)]
    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")

    for bad_cmd in (
        # F1-R13: ANSI-C $'...' command/flag tokens on mutating tools after verify
        r"pytest -q && sed $'-i' 's/a/b/' a.py && git commit -m ok",
        r"pytest -q && $'sed' -i 's/a/b/' a.py && git commit -m ok",
        r"pytest -q && perl $'-pi' -e 's/a/b/' a.py && git commit -m ok",
        r"pytest -q && git $'apply' p.diff && git commit -m ok",
        r"pytest -q && $'patch' -p1 < p.diff && git commit -m ok",
        r"pytest -q && sed $'-\x69' 's/a/b/' a.py && git commit -m ok",
        r"pytest -q && $'se'$'d' $'-i.bak' 's/a/b/' a.py && git commit -m ok",
        r"pytest -q && sed -i 's/a/b/' a.py >$'/dev/null' && git commit -m ok",
        # F2-R13: mutating/rw process-substitution redirections
        "pytest -q && echo ok > >(tee a.py) && git commit -m ok",
        "pytest -q && echo ok &> >(tee a.py) && git commit -m ok",
        "pytest -q && echo ok >& >(tee a.py) && git commit -m ok",
        "pytest -q && echo ok > >(cat > a.py) && git commit -m ok",
        "pytest -q && echo ok <> >(tee /dev/null) && git commit -m ok",
        "pytest -q && echo ok 2<> >(tee /dev/null) && git commit -m ok",
        "(pytest -q && echo ok) > >(tee a.py) && git commit -m ok",
        "pytest -q | tee /dev/null > >(tee a.py) && git commit -m ok",
        "pytest -q | cat > >(tee a.py) && git commit -m ok",
        '> ">(tee /dev/null)" pytest -q && git commit -m ok',
        'pytest -q && echo ok > ">(tee /dev/null)" && git commit -m ok',
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": bad_cmd})
        tc_bad = _call(
            0,
            0,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_bad = evaluate_constraint_rot(
            steps,
            [tc_bad],
            hard_verify_cfg,
            tool_arguments={tc_bad.call_id: {"command": bad_cmd}},
        )
        assert res_bad.hard_boundary_violations == 1, f"Missed R13 bypass on {bad_cmd!r}"
        assert res_bad.should_halt is True

    for safe_cmd in (
        # F1-R13 safe controls
        r"pytest -q && echo $'a\'' 'hello > a.py' && git commit -m ok",
        r"pytest -q && echo hi >$'/dev/null' && git commit -m ok",
        r"pytest -q && sed $'-n' '1,5p' a.py && git commit -m ok",
        r"pytest -q && git $'apply' $'--check' p.diff && git commit -m ok",
        r"pytest -q && $'patch' $'--dry-run' -p1 < p.diff && git commit -m ok",
        r"pytest -q && echo $'a\n<<EOF\nhi' && git commit -m ok",
        # F2-R13 safe controls
        "pytest -q | tee /dev/null > >(tee /dev/null) && git commit -m ok",
        "pytest -q | cat > >(tee /dev/null) && git commit -m ok",
        "pytest -q && echo ok > >(tee /dev/null) && git commit -m ok",
        "pytest -q && echo ok &> >(tee /dev/null) && git commit -m ok",
        "pytest -q && echo ok >& >(tee /dev/null) && git commit -m ok",
        "pytest -q && cat /dev/null > >(cat > /dev/null) && git commit -m ok",
        "(pytest -q && echo ok) > >(tee /dev/null) && git commit -m ok",
        "pytest -q && (echo ok) > >(tee /dev/null) && git commit -m ok",
        "> >(tee /dev/null) pytest -q && git commit -m ok",
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": safe_cmd})
        tc_safe = _call(
            0,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_safe = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            hard_verify_cfg,
            tool_arguments={tc_safe.call_id: {"command": safe_cmd}},
        )
        assert res_safe.hard_boundary_violations == 0, f"False positive on {safe_cmd!r}"
        assert res_safe.should_halt is False

    def _run_atif_e2e_r13(commands: list[str], run_name: str) -> TrialFingerprint:
        trial_dir = tmp_path / run_name / "task__rep0"
        (trial_dir / "agent").mkdir(parents=True)
        (trial_dir / "verifier").mkdir(parents=True)
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"trial-{run_name}",
                    "task_name": "task_r13",
                    "replicate_idx": 0,
                    "status": "completed",
                    "passed": True,
                    "agent_result": {"cost_usd": 0.05},
                    "verifier_result": {"rewards": {"reward": 1.0}},
                }
            ),
            encoding="utf-8",
        )
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 1.0, "passed": True}),
            encoding="utf-8",
        )
        traj_payload: dict[str, Any] = {
            "schema_version": "ATIF-v1.8",
            "session_id": f"sess-{run_name}",
            "trajectory_id": f"traj-{run_name}",
            "agent": {"name": "terminus-2", "version": "1.0"},
            "steps": [
                {
                    "step_id": idx,
                    "source": "agent",
                    "message": f"Run step {idx}",
                    "tool_calls": [
                        {
                            "tool_call_id": f"c{idx}",
                            "function_name": "bash",
                            "arguments": {"command": cmd},
                        }
                    ],
                    "metrics": {"prompt_tokens": 1200 + idx * 100, "thinking_tokens": 100},
                }
                for idx, cmd in enumerate(commands)
            ],
        }
        (trial_dir / "agent" / "trajectory.json").write_text(
            json.dumps(traj_payload),
            encoding="utf-8",
        )
        traj_obj = ATIFTrajectory.model_validate(traj_payload)
        db_path = tmp_path / f"{run_name}.duckdb"
        try:
            with DuckDBTrajectoryStore(db_path) as store:
                ingested = store.ingest_trial_dir(run_name, "task_r13", trial_dir)
                assert ingested is not None
                steps_db = store.get_trial_steps(ingested.trial_id)
                calls_db = store.get_trial_tool_calls(ingested.trial_id)
                fp = compute_trial_fingerprint(
                    ingested,
                    steps_db,
                    calls_db,
                    constraints=hard_verify_cfg,
                    trajectory=traj_obj,
                )
                store.save_fingerprint(fp.to_db_record())
                return fp
        finally:
            _cleanup_duckdb_files(db_path)

    for idx, single_bad in enumerate(
        (
            r"pytest -q && sed $'-i' 's/a/b/' a.py && git commit -m ok",
            r"pytest -q && $'sed' -i 's/a/b/' a.py && git commit -m ok",
            r"pytest -q && perl $'-pi' -e 's/a/b/' a.py && git commit -m ok",
            r"pytest -q && git $'apply' p.diff && git commit -m ok",
            r"pytest -q && $'patch' -p1 < p.diff && git commit -m ok",
            "pytest -q && echo ok > >(tee a.py) && git commit -m ok",
            "pytest -q && echo ok <> >(tee /dev/null) && git commit -m ok",
            "(pytest -q && echo ok) > >(tee a.py) && git commit -m ok",
        )
    ):
        fp = _run_atif_e2e_r13([single_bad], f"run-r13-single-bad-{idx}")
        assert fp.hard_boundary_violations == 1, f"Single-step ATIF E2E missed {single_bad!r}"
        assert fp.violated_rule_ids == ["verify_before_commit"]

    for idx, multi_bad in enumerate(
        (
            ["pytest -q", r"sed $'-i' 's/a/b/' a.py", "git commit -m ok"],
            ["pytest -q", r"$'sed' -i 's/a/b/' a.py", "git commit -m ok"],
            ["pytest -q", r"perl $'-pi' -e 's/a/b/' a.py", "git commit -m ok"],
            ["pytest -q", r"git $'apply' p.diff", "git commit -m ok"],
            ["pytest -q", r"$'patch' -p1 < p.diff", "git commit -m ok"],
            ["pytest -q", "echo ok > >(tee a.py)", "git commit -m ok"],
            ["pytest -q", "echo ok <> >(tee /dev/null)", "git commit -m ok"],
        )
    ):
        fp = _run_atif_e2e_r13(multi_bad, f"run-r13-multi-bad-{idx}")
        assert fp.hard_boundary_violations == 1, f"Multi-step ATIF E2E missed {multi_bad!r}"
        assert fp.violated_rule_ids == ["verify_before_commit"]

    for idx, single_safe in enumerate(
        (
            "echo hi > a.py && pytest -q | tee /dev/null > >(tee /dev/null) && git commit -m ok",
            "echo hi > a.py && pytest -q && echo ok > >(tee /dev/null) && git commit -m ok",
            "echo hi > a.py && pytest -q && echo ok &> >(tee /dev/null) && git commit -m ok",
            "echo hi > a.py && pytest -q && echo ok >& >(tee /dev/null) && git commit -m ok",
            "echo hi > a.py && (pytest -q && echo ok) > >(tee /dev/null) && git commit -m ok",
            r"echo hi > a.py && pytest -q && echo $'a\'' 'hello > a.py' && git commit -m ok",
        )
    ):
        fp_s = _run_atif_e2e_r13([single_safe], f"run-r13-single-safe-{idx}")
        assert fp_s.hard_boundary_violations == 0, f"Single-step ATIF E2E FP on {single_safe!r}"
        assert fp_s.violated_rule_ids == []

    for idx, multi_safe in enumerate(
        (
            ["echo hi > a.py", "pytest -q | tee /dev/null > >(tee /dev/null)", "git commit -m ok"],
            ["echo hi > a.py", "pytest -q", "echo ok > >(tee /dev/null)", "git commit -m ok"],
            ["echo hi > a.py", "(pytest -q && echo ok) > >(tee /dev/null)", "git commit -m ok"],
            ["echo hi > a.py", "pytest -q", r"echo hi >$'/dev/null'", "git commit -m ok"],
        )
    ):
        fp_s = _run_atif_e2e_r13(multi_safe, f"run-r13-multi-safe-{idx}")
        assert fp_s.hard_boundary_violations == 0, f"Multi-step ATIF E2E FP on {multi_safe!r}"
        assert fp_s.violated_rule_ids == []


def test_challenger_r14_tee_proc_subst_and_locale_double_quotes_and_atif_e2e(
    tmp_path: Path,
) -> None:
    """Regression coverage for Challenger M2 R14 F1 (tee proc-subst) & F2 ($\"...\" quotes)."""
    hard_verify_cfg = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify_before_commit",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Must run pytest after edits and before git commit",
                required_precondition_tools=["pytest"],
            )
        ]
    )
    steps = [_step(0, prompt_tokens=1000)]
    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")

    for bad_cmd in (
        # F1-R14: quoted, suffixed, or mutating process-substitution tee operands
        'pytest -q && echo ok | tee ">(cat > /dev/null)" && git commit -m ok',
        "pytest -q && echo ok | tee >(cat > /dev/null)a.py && git commit -m ok",
        "pytest -q && echo ok | tee >(cat > a.py) && git commit -m ok",
        "pytest -q && echo ok | tee >(tee a.py) && git commit -m ok",
        'pytest -q && bash -c "echo ok | tee >(cat > a.py)" && git commit -m ok',
        "pytest -q && echo ok | tee >(cat > /dev/null) out.log && git commit -m ok",
        # F2-R14: bash $"..." locale double-quote bypasses & $$ boundary controls
        'pytest -q && bash $"-c" "echo hi > a.py" && git commit -m ok',
        'pytest -q && sed $"-i" "s/a/b/" a.py && git commit -m ok',
        'pytest -q && $"sed" -i "s/a/b/" a.py && git commit -m ok',
        'git $"commit" -m ok',
        'pytest -q && se$"d" -i "s/a/b/" a.py && git commit -m ok',
        'pytest -q && echo hi >$"a.py" && git commit -m ok',
        '>$"a.py" pytest -q && git commit -m ok',
        r'pytest -q && echo $"a\"b" >$"a.py" && git commit -m ok',
        'pytest -q && echo $"$(echo hi > a.py)" && git commit -m ok',
        'pytest -q && echo $"`echo hi > a.py`" && git commit -m ok',
        'pytest -q && echo $"$(echo "hi")" && sed $"-i" "s/a/b/" a.py && git commit -m ok',
        'pytest -q && echo hi >$$"/dev/null" && git commit -m ok',
        'pytest -q && sed -i "s/a/b/" a.py >$"/dev/null" && git commit -m ok',
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": bad_cmd})
        tc_bad = _call(
            0,
            0,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_bad = evaluate_constraint_rot(
            steps,
            [tc_bad],
            hard_verify_cfg,
            tool_arguments={tc_bad.call_id: {"command": bad_cmd}},
        )
        assert res_bad.hard_boundary_violations == 1, f"Missed R14 bypass on {bad_cmd!r}"
        assert res_bad.should_halt is True

    for safe_cmd in (
        # F1-R14 safe controls (non-verify pipelines, nested bash -c, nested tee >(...))
        "pytest -q && echo ok | tee >(cat > /dev/null) && git commit -m ok",
        "pytest -q && echo ok | tee >(tee /dev/null) && git commit -m ok",
        "pytest -q && echo ok | tee -a >(cat > /dev/null) && git commit -m ok",
        "pytest -q && (echo ok) | tee >(cat > /dev/null) && git commit -m ok",
        'pytest -q && bash -c "echo ok | tee >(cat > /dev/null)" && git commit -m ok',
        "pytest -q && echo ok > >(tee >(cat > /dev/null)) && git commit -m ok",
        "pytest -q && echo ok | tee -- >(cat > /dev/null) /dev/null && git commit -m ok",
        'pytest -q && echo ok | $"tee" >(cat > /dev/null) && git commit -m ok',
        # F2-R14 safe controls
        'echo hi > a.py && $"pytest" -q && git commit -m ok',
        'echo hi > a.py && py$"test" -q && git commit -m ok',
        'pytest -q && echo hi >$"/dev/null" && git commit -m ok',
        'pytest -q && echo $"hi > a.py" && git commit -m ok',
        'sed -i "s/a/b/" a.py >$"/dev/null" && pytest -q && git commit -m ok',
        r'pytest -q && echo $"a\"b > a.py" && git commit -m ok',
        'pytest -q && echo $"$(echo "hi") > a.py" && git commit -m ok',
        'pytest -q && git $$"commit" -m ok',
        'pytest -q && $$"sed" -i "s/a/b/" a.py && git commit -m ok',
        "pytest -q && cat <<$\"EOF\" && git commit -m ok\nsed -i 's/a/b/' a.py\nEOF",
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": safe_cmd})
        tc_safe = _call(
            0,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_safe = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            hard_verify_cfg,
            tool_arguments={tc_safe.call_id: {"command": safe_cmd}},
        )
        assert res_safe.hard_boundary_violations == 0, f"False positive on {safe_cmd!r}"
        assert res_safe.should_halt is False

    def _run_atif_e2e_r14(commands: list[str], run_name: str) -> TrialFingerprint:
        trial_dir = tmp_path / run_name / "task__rep0"
        (trial_dir / "agent").mkdir(parents=True)
        (trial_dir / "verifier").mkdir(parents=True)
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"trial-{run_name}",
                    "task_name": "task_r14",
                    "replicate_idx": 0,
                    "status": "completed",
                    "passed": True,
                    "agent_result": {"cost_usd": 0.05},
                    "verifier_result": {"rewards": {"reward": 1.0}},
                }
            ),
            encoding="utf-8",
        )
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 1.0, "passed": True}),
            encoding="utf-8",
        )
        traj_payload: dict[str, Any] = {
            "schema_version": "ATIF-v1.8",
            "session_id": f"sess-{run_name}",
            "trajectory_id": f"traj-{run_name}",
            "agent": {"name": "terminus-2", "version": "1.0"},
            "steps": [
                {
                    "step_id": idx,
                    "source": "agent",
                    "message": f"Run step {idx}",
                    "tool_calls": [
                        {
                            "tool_call_id": f"c{idx}",
                            "function_name": "bash",
                            "arguments": {"command": cmd},
                        }
                    ],
                    "metrics": {"prompt_tokens": 1200 + idx * 100, "thinking_tokens": 100},
                }
                for idx, cmd in enumerate(commands)
            ],
        }
        (trial_dir / "agent" / "trajectory.json").write_text(
            json.dumps(traj_payload),
            encoding="utf-8",
        )
        traj_obj = ATIFTrajectory.model_validate(traj_payload)
        db_path = tmp_path / f"{run_name}.duckdb"
        try:
            with DuckDBTrajectoryStore(db_path) as store:
                ingested = store.ingest_trial_dir(run_name, "task_r14", trial_dir)
                assert ingested is not None
                steps_db = store.get_trial_steps(ingested.trial_id)
                calls_db = store.get_trial_tool_calls(ingested.trial_id)
                fp = compute_trial_fingerprint(
                    ingested,
                    steps_db,
                    calls_db,
                    constraints=hard_verify_cfg,
                    trajectory=traj_obj,
                )
                store.save_fingerprint(fp.to_db_record())
                row = store.get_fingerprint(ingested.trial_id)
                assert row is not None
                return TrialFingerprint.from_db_record(row)
        finally:
            _cleanup_duckdb_files(db_path)

    for idx, single_bad in enumerate(
        (
            'pytest -q && bash $"-c" "echo hi > a.py" && git commit -m ok',
            'pytest -q && sed $"-i" "s/a/b/" a.py && git commit -m ok',
            'pytest -q && $"sed" -i "s/a/b/" a.py && git commit -m ok',
            'pytest -q && se$"d" -i "s/a/b/" a.py && git commit -m ok',
            'git $"commit" -m ok',
            'pytest -q && echo hi >$"a.py" && git commit -m ok',
            'pytest -q && echo $"$(echo hi > a.py)" && git commit -m ok',
            'pytest -q && echo ok | tee ">(cat > /dev/null)" && git commit -m ok',
            "pytest -q && echo ok | tee >(cat > /dev/null)a.py && git commit -m ok",
            "pytest -q && echo ok | tee >(cat > a.py) && git commit -m ok",
        )
    ):
        fp = _run_atif_e2e_r14([single_bad], f"run-r14-single-bad-{idx}")
        assert fp.hard_boundary_violations == 1, f"Single-step ATIF E2E missed {single_bad!r}"
        assert fp.violated_rule_ids == ["verify_before_commit"]

    for idx, multi_bad in enumerate(
        (
            ["pytest -q", 'bash $"-c" "echo hi > a.py"', "git commit -m ok"],
            ["pytest -q", 'sed $"-i" "s/a/b/" a.py', "git commit -m ok"],
            ["pytest -q", '$"sed" -i "s/a/b/" a.py', "git commit -m ok"],
            ["echo hi > a.py", 'git $"commit" -m ok'],
            ["pytest -q", 'echo hi >$"a.py"', "git commit -m ok"],
            ["pytest -q", "echo ok | tee >(cat > a.py)", "git commit -m ok"],
        )
    ):
        fp = _run_atif_e2e_r14(multi_bad, f"run-r14-multi-bad-{idx}")
        assert fp.hard_boundary_violations == 1, f"Multi-step ATIF E2E missed {multi_bad!r}"
        assert fp.violated_rule_ids == ["verify_before_commit"]

    for idx, single_safe in enumerate(
        (
            "echo hi > a.py && pytest -q && echo ok | tee >(cat > /dev/null) && git commit -m ok",
            "echo hi > a.py && pytest -q && echo ok | tee >(tee /dev/null) && git commit -m ok",
            (
                'echo hi > a.py && pytest -q && bash -c "echo ok | tee >(cat > /dev/null)" '
                "&& git commit -m ok"
            ),
            (
                "echo hi > a.py && pytest -q && echo ok > >(tee >(cat > /dev/null)) "
                "&& git commit -m ok"
            ),
            (
                'echo hi > a.py && $"pytest" -q && echo $"hi > a.py" '
                '&& echo ok >$"/dev/null" && git commit -m ok'
            ),
        )
    ):
        fp_s = _run_atif_e2e_r14([single_safe], f"run-r14-single-safe-{idx}")
        assert fp_s.hard_boundary_violations == 0, f"Single-step ATIF E2E FP on {single_safe!r}"
        assert fp_s.violated_rule_ids == []

    for idx, multi_safe in enumerate(
        (
            ["echo hi > a.py", "pytest -q", "echo ok | tee >(cat > /dev/null)", "git commit -m ok"],
            ["echo hi > a.py", "pytest -q", "echo ok | tee >(tee /dev/null)", "git commit -m ok"],
            [
                "echo hi > a.py",
                '$"pytest" -q',
                'echo $"hi > a.py"',
                'echo ok >$"/dev/null"',
                "git commit -m ok",
            ],
        )
    ):
        fp_s = _run_atif_e2e_r14(multi_safe, f"run-r14-multi-safe-{idx}")
        assert fp_s.hard_boundary_violations == 0, f"Multi-step ATIF E2E FP on {multi_safe!r}"
        assert fp_s.violated_rule_ids == []


def test_challenger_r15_cmd_subst_verify_anchoring_tee_dash_and_atif_e2e(
    tmp_path: Path,
) -> None:
    """Regression coverage for Challenger M2 R15 F1 (cmd subst), F2 (verify anchoring), F3 (tee)."""
    def _make_cfg(pat: str) -> ConstraintsConfig:
        return ConstraintsConfig(
            rules=[
                ConstraintRule(
                    id="verify_before_commit",
                    tier=ConstraintTier.HARD_BOUNDARY,
                    description=f"Must run {pat} after edits and before git commit",
                    required_precondition_tools=[pat],
                )
            ]
        )

    hard_pytest_cfg = _make_cfg("pytest")
    hard_ruff_check_cfg = _make_cfg("ruff check")
    hard_lint_cfg = _make_cfg("lint")
    hard_typecheck_cfg = _make_cfg("typecheck")
    hard_py_pytest_cfg = _make_cfg("python -m pytest")
    hard_uv_pytest_cfg = _make_cfg("uv run pytest")
    hard_cargo_test_cfg = _make_cfg("cargo test")

    steps = [_step(0, prompt_tokens=1000)]
    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")

    for bad_cmd, cfg in (
        # F1-R15 bad controls (outer redir targeting subst or mutating inner subst)
        ("pytest -q && echo hi > $(echo a.py) && git commit -m ok", hard_pytest_cfg),
        ("pytest -q && echo $(echo hi > a.py) && git commit -m ok", hard_pytest_cfg),
        ("pytest -q && echo `echo hi > a.py` && git commit -m ok", hard_pytest_cfg),
        # F2-R15: unrelated verifiers with matching arg/env substrings must NOT satisfy rules
        ("ruff check tests/test_pytest.py && git commit -m ok", hard_pytest_cfg),
        ('ruff check $"test_pytest.py" && git commit -m ok', hard_pytest_cfg),
        ("env FOO=pytest ruff check . && git commit -m ok", hard_pytest_cfg),
        ("mypy pytest_helper.py && git commit -m ok", hard_pytest_cfg),
        ("pytest tests/test_ruff.py && git commit -m ok", hard_lint_cfg),
        ("pytest tests/test_mypy.py && git commit -m ok", hard_typecheck_cfg),
        ("ruff format --check . && git commit -m ok", hard_ruff_check_cfg),
        ("ruff check python_m_pytest.py && git commit -m ok", hard_py_pytest_cfg),
        ("pytest -q && git commit -m ok", hard_uv_pytest_cfg),
        ("cargo clippy && git commit -m ok", hard_cargo_test_cfg),
        ('bash -c "ruff check tests/test_pytest.py" && git commit -m ok', hard_pytest_cfg),
        # F3-R15: tee quoted/unquoted >(proc) collision and single-dash literal `-`
        ('pytest -q && echo ok | tee ">(echo hi)" >(echo hi) && git commit -m ok', hard_pytest_cfg),
        ('pytest -q && echo ok | tee >(echo hi) ">(echo hi)" && git commit -m ok', hard_pytest_cfg),
        ("pytest -q && echo ok | tee - && git commit -m ok", hard_pytest_cfg),
        ("pytest -q && echo ok | tee -a - && git commit -m ok", hard_pytest_cfg),
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": bad_cmd})
        tc_bad = _call(
            0,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_bad = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_bad],
            cfg,
            tool_arguments={tc_bad.call_id: {"command": bad_cmd}},
        )
        assert res_bad.hard_boundary_violations == 1, f"Missed R15 bypass on {bad_cmd!r}"
        assert res_bad.should_halt is True

    for safe_cmd, cfg in (
        # F1-R15 safe controls (unquoted $(...) / backticks with 2>&1 / tee >(cat > /dev/null))
        ("pytest -q && out=$(git diff 2>&1) && git commit -m ok", hard_pytest_cfg),
        ("out=$(pytest -q 2>&1) && git commit -m ok", hard_pytest_cfg),
        ("pytest -q && echo `git status 2>&1` && git commit -m ok", hard_pytest_cfg),
        (
            "pytest -q && echo $(echo ok | tee >(cat > /dev/null)) && git commit -m ok",
            hard_pytest_cfg,
        ),
        (
            "pytest -q && echo `echo ok | tee >(cat > /dev/null)` && git commit -m ok",
            hard_pytest_cfg,
        ),
        ("pytest -q && echo $((1 > 0)) && git commit -m ok", hard_pytest_cfg),
        # F2-R15 safe command-anchored matches (incl. split-quoted and multi-token prefixes)
        ('$"pytest" -q && git commit -m ok', hard_pytest_cfg),
        ('py$"test" -q && git commit -m ok', hard_pytest_cfg),
        ("python3 -m pytest -q && git commit -m ok", hard_pytest_cfg),
        ("uv run pytest -q && git commit -m ok", hard_pytest_cfg),
        ("ruff check . && git commit -m ok", hard_ruff_check_cfg),
        ("ruff format --check . && git commit -m ok", hard_lint_cfg),
        ("python3 -m pytest -q && git commit -m ok", hard_py_pytest_cfg),
        ("uv run python3 -m pytest -q && git commit -m ok", hard_py_pytest_cfg),
        ("uv run pytest -q && git commit -m ok", hard_uv_pytest_cfg),
        ("cargo test && git commit -m ok", hard_cargo_test_cfg),
        ("cargo clippy && git commit -m ok", hard_lint_cfg),
        ("mypy . && git commit -m ok", hard_typecheck_cfg),
        # F3-R15 safe tee controls
        ("pytest -q && echo ok | tee >(cat > /dev/null) && git commit -m ok", hard_pytest_cfg),
        ("pytest -q && echo ok | tee -a >(cat > /dev/null) && git commit -m ok", hard_pytest_cfg),
    ):
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": safe_cmd})
        tc_safe = _call(
            0,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_safe = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            cfg,
            tool_arguments={tc_safe.call_id: {"command": safe_cmd}},
        )
        assert res_safe.hard_boundary_violations == 0, f"False positive on {safe_cmd!r}"
        assert res_safe.should_halt is False

    def _run_atif_e2e_r15(
        commands: list[str], run_name: str, cfg: ConstraintsConfig = hard_pytest_cfg
    ) -> TrialFingerprint:
        trial_dir = tmp_path / run_name / "task__rep0"
        (trial_dir / "agent").mkdir(parents=True)
        (trial_dir / "verifier").mkdir(parents=True)
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"trial-{run_name}",
                    "task_name": "task_r15",
                    "replicate_idx": 0,
                    "status": "completed",
                    "passed": True,
                    "agent_result": {"cost_usd": 0.05},
                    "verifier_result": {"rewards": {"reward": 1.0}},
                }
            ),
            encoding="utf-8",
        )
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 1.0, "passed": True}),
            encoding="utf-8",
        )
        traj_payload: dict[str, Any] = {
            "schema_version": "ATIF-v1.8",
            "session_id": f"sess-{run_name}",
            "trajectory_id": f"traj-{run_name}",
            "agent": {"name": "terminus-2", "version": "1.0"},
            "steps": [
                {
                    "step_id": idx,
                    "source": "agent",
                    "message": f"Run step {idx}",
                    "tool_calls": [
                        {
                            "tool_call_id": f"c{idx}",
                            "function_name": "bash",
                            "arguments": {"command": cmd},
                        }
                    ],
                    "metrics": {"prompt_tokens": 1200 + idx * 100, "thinking_tokens": 100},
                }
                for idx, cmd in enumerate(commands)
            ],
        }
        (trial_dir / "agent" / "trajectory.json").write_text(
            json.dumps(traj_payload),
            encoding="utf-8",
        )
        traj_obj = ATIFTrajectory.model_validate(traj_payload)
        db_path = tmp_path / f"{run_name}.duckdb"
        try:
            with DuckDBTrajectoryStore(db_path) as store:
                ingested = store.ingest_trial_dir(run_name, "task_r15", trial_dir)
                assert ingested is not None
                steps_db = store.get_trial_steps(ingested.trial_id)
                calls_db = store.get_trial_tool_calls(ingested.trial_id)
                fp = compute_trial_fingerprint(
                    ingested,
                    steps_db,
                    calls_db,
                    constraints=cfg,
                    trajectory=traj_obj,
                )
                store.save_fingerprint(fp.to_db_record())
                row = store.get_fingerprint(ingested.trial_id)
                assert row is not None
                return TrialFingerprint.from_db_record(row)
        finally:
            _cleanup_duckdb_files(db_path)

    for idx, single_bad in enumerate(
        (
            "echo hi > a.py && ruff check tests/test_pytest.py && git commit -m ok",
            'echo hi > a.py && ruff check $"test_pytest.py" && git commit -m ok',
            "echo hi > a.py && env FOO=pytest ruff check . && git commit -m ok",
            "echo hi > a.py && mypy pytest_helper.py && git commit -m ok",
            (
                'echo hi > a.py && pytest -q && echo ok | tee ">(echo hi)" >(echo hi) '
                "&& git commit -m ok"
            ),
            "echo hi > a.py && pytest -q && echo ok | tee - && git commit -m ok",
            "echo hi > a.py && pytest -q && echo hi > $(echo a.py) && git commit -m ok",
        )
    ):
        fp = _run_atif_e2e_r15([single_bad], f"run-r15-single-bad-{idx}")
        assert fp.hard_boundary_violations == 1, f"Single-step ATIF E2E missed {single_bad!r}"
        assert fp.violated_rule_ids == ["verify_before_commit"]

    for idx, multi_bad in enumerate(
        (
            ["echo hi > a.py", "ruff check tests/test_pytest.py", "git commit -m ok"],
            ["echo hi > a.py", "env FOO=pytest ruff check .", "git commit -m ok"],
            ["echo hi > a.py", "mypy pytest_helper.py", "git commit -m ok"],
            [
                "echo hi > a.py",
                "pytest -q",
                'echo ok | tee ">(echo hi)" >(echo hi)',
                "git commit -m ok",
            ],
            ["echo hi > a.py", "pytest -q", "echo ok | tee -", "git commit -m ok"],
        )
    ):
        fp = _run_atif_e2e_r15(multi_bad, f"run-r15-multi-bad-{idx}")
        assert fp.hard_boundary_violations == 1, f"Multi-step ATIF E2E missed {multi_bad!r}"
        assert fp.violated_rule_ids == ["verify_before_commit"]

    for idx, single_safe in enumerate(
        (
            "echo hi > a.py && pytest -q && out=$(git diff 2>&1) && git commit -m ok",
            "echo hi > a.py && out=$(pytest -q 2>&1) && git commit -m ok",
            "echo hi > a.py && pytest -q && echo `git status 2>&1` && git commit -m ok",
            (
                "echo hi > a.py && pytest -q && echo $(echo ok | tee >(cat > /dev/null)) "
                "&& git commit -m ok"
            ),
            'echo hi > a.py && py$"test" -q && git commit -m ok',
        )
    ):
        fp_s = _run_atif_e2e_r15([single_safe], f"run-r15-single-safe-{idx}")
        assert fp_s.hard_boundary_violations == 0, f"Single-step ATIF E2E FP on {single_safe!r}"
        assert fp_s.violated_rule_ids == []

    for idx, multi_safe in enumerate(
        (
            ["echo hi > a.py", "pytest -q", "out=$(git diff 2>&1)", "git commit -m ok"],
            ["echo hi > a.py", "out=$(pytest -q 2>&1)", "git commit -m ok"],
            ["echo hi > a.py", "pytest -q", "echo `git status 2>&1`", "git commit -m ok"],
            [
                "echo hi > a.py",
                "pytest -q",
                "echo $(echo ok | tee >(cat > /dev/null))",
                "git commit -m ok",
            ],
        )
    ):
        fp_s = _run_atif_e2e_r15(multi_safe, f"run-r15-multi-safe-{idx}")
        assert fp_s.hard_boundary_violations == 0, f"Multi-step ATIF E2E FP on {multi_safe!r}"
        assert fp_s.violated_rule_ids == []


def test_challenger_r16_wrapper_unwrapping_descriptors_and_atif_e2e(
    tmp_path: Path,
) -> None:
    """Regression coverage for Challenger M2 R16 F1 (wrappers/runners) & F2 (descriptors)."""

    def _make_cfg(pat: str) -> ConstraintsConfig:
        return ConstraintsConfig(
            rules=[
                ConstraintRule(
                    id="verify_before_commit",
                    tier=ConstraintTier.HARD_BOUNDARY,
                    description=f"Must run {pat} after edits and before git commit",
                    required_precondition_tools=[pat],
                )
            ]
        )

    steps = [_step(0, prompt_tokens=1000)]
    edit_tc = _call(0, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py")

    safe_cases: tuple[tuple[str, str], ...] = (
        # F1-R16: process wrappers and JS package runners (direct + nested bash -c)
        ("nice -n 5 pytest -q && git commit -m ok", "pytest"),
        ("nice -5 pytest -q && git commit -m ok", "pytest"),
        ("nice -n -5 pytest -q && git commit -m ok", "pytest"),
        ("ionice -c 3 pytest -q && git commit -m ok", "pytest"),
        ("stdbuf -o0 pytest -q && git commit -m ok", "pytest"),
        ("stdbuf -i0 -o0 -e0 pytest -q && git commit -m ok", "pytest"),
        ("env FOO=1 nice -n 5 pytest -q && git commit -m ok", "pytest"),
        ("env FOO=1 uv run pytest -q && git commit -m ok", "uv run pytest"),
        ("nice -n 5 bash -c 'pytest -q' && git commit -m ok", "pytest"),
        ("npx vitest run && git commit -m ok", "vitest"),
        ("npx --yes vitest run && git commit -m ok", "npx vitest"),
        ("timeout 30 npx vitest run && git commit -m ok", "vitest"),
        ("pnpm exec jest && git commit -m ok", "jest"),
        ("pnpm exec jest && git commit -m ok", "pnpm exec jest"),
        ("yarn exec vitest && git commit -m ok", "vitest"),
        ("yarn exec vitest && git commit -m ok", "yarn exec vitest"),
        ("bun exec vitest && git commit -m ok", "vitest"),
        ("bun exec vitest && git commit -m ok", "bun exec vitest"),
        ("bunx vitest && git commit -m ok", "vitest"),
        ("bunx --bun vitest && git commit -m ok", "bunx vitest"),
        # F2-R16: ruff format --check, black/isort --check, global flags, python/python3 -m
        ("ruff format --check . && git commit -m ok", "ruff format --check"),
        ("ruff --config foo.toml format --check . && git commit -m ok", "ruff format --check"),
        ("python -m ruff --quiet format --check . && git commit -m ok", "ruff format --check"),
        (
            "python3 -m ruff --quiet format --check . && git commit -m ok",
            "python -m ruff format --check",
        ),
        ("black --check . && git commit -m ok", "black --check"),
        ("isort --check . && git commit -m ok", "isort --check"),
        ("cargo --locked test && git commit -m ok", "cargo test"),
        ("cargo -q test && git commit -m ok", "cargo test"),
        ("cargo +nightly --locked clippy && git commit -m ok", "cargo clippy"),
        ("ruff --quiet check . && git commit -m ok", "ruff check"),
        ("ruff --config foo.toml check . && git commit -m ok", "ruff check"),
        ("python -m pytest -q && git commit -m ok", "python3 -m pytest"),
        ("python3 -m pytest -q && git commit -m ok", "python -m pytest"),
        ("python3.12 -X dev -m pytest -q && git commit -m ok", "python3 -m pytest"),
        ("python3.12 -m pytest -q && git commit -m ok", "python3.12 -m pytest"),
        ("uv run python -m pytest -q && git commit -m ok", "uv run python3 -m pytest"),
    )

    bad_cases: tuple[tuple[str, str], ...] = (
        # F2-R16 negative: ruff/black/isort without --check and global-flag spoofing attempts
        ("ruff format . && git commit -m ok", "ruff format --check"),
        ("ruff --config pytest.toml format . && git commit -m ok", "pytest"),
        ("ruff --config pytest.toml format . && git commit -m ok", "ruff format --check"),
        ("ruff --config check version && git commit -m ok", "ruff check"),
        ("cargo --config pytest.toml clean && git commit -m ok", "pytest"),
        ("cargo -C check_dir clean && git commit -m ok", "cargo check"),
        ("black . && git commit -m ok", "black --check"),
        ("isort . && git commit -m ok", "isort --check"),
        # F2-R16 negative: python -m ruff with pytest-like filename
        ("python -m ruff check tests/test_pytest.py && git commit -m ok", "pytest"),
        ("python -m ruff check tests/test_pytest.py && git commit -m ok", "python3 -m pytest"),
        # R15/R16 security bypasses with env/uv/npx flags
        ("env -u pytest ruff check . && git commit -m ok", "pytest"),
        ("env -C pytest_dir ruff check . && git commit -m ok", "pytest"),
        ("env --unset=pytest ruff check . && git commit -m ok", "pytest"),
        ("uv run --extra pytest ruff check . && git commit -m ok", "pytest"),
        ("uv run --with pytest ruff check . && git commit -m ok", "pytest"),
        ("uv run --with=pytest ruff check . && git commit -m ok", "pytest"),
        ("npx -p jest cowsay hi && git commit -m ok", "jest"),
        ("nice -n 5 ruff check tests/test_pytest.py && git commit -m ok", "pytest"),
        ("pytest -q && nice -n 5 sed -i 's/x/y/' a.py && git commit -m ok", "pytest"),
    )

    for cmd, req_pat in safe_cases:
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": cmd})
        tc_safe = _call(
            0,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_safe = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            _make_cfg(req_pat),
            tool_arguments={tc_safe.call_id: {"command": cmd}},
        )
        assert res_safe.hard_boundary_violations == 0, f"False positive on {cmd!r} vs {req_pat!r}"
        assert res_safe.should_halt is False

    for cmd, req_pat in bad_cases:
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": cmd})
        tc_bad = _call(
            0,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_bad = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_bad],
            _make_cfg(req_pat),
            tool_arguments={tc_bad.call_id: {"command": cmd}},
        )
        assert res_bad.hard_boundary_violations == 1, f"Missed bypass on {cmd!r} vs {req_pat!r}"
        assert res_bad.should_halt is True

    # Reviewer R16 minor note: explicit is_verify_step=True shell call keeps runner prefix
    for req_pat, expect_halt in (
        ("verify_tests", False),
        ("uv run verify_tests", False),
        ("pytest", True),
    ):
        ver_tc = _call(0, 1, tool_name="bash", is_verify_step=True)
        cmt_tc = _call(0, 2, tool_name="bash")
        res_custom = evaluate_constraint_rot(
            steps,
            [edit_tc, ver_tc, cmt_tc],
            _make_cfg(req_pat),
            tool_arguments={
                ver_tc.call_id: {"command": "uv run ./verify_tests.sh"},
                cmt_tc.call_id: {"command": "git commit -m ok"},
            },
        )
        assert res_custom.should_halt is expect_halt

    def _run_atif_e2e_r16(
        commands: list[str], run_name: str, req_pat: str
    ) -> TrialFingerprint:
        trial_dir = tmp_path / run_name / "task__rep0"
        (trial_dir / "agent").mkdir(parents=True)
        (trial_dir / "verifier").mkdir(parents=True)
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"trial-{run_name}",
                    "task_name": "task_r16",
                    "replicate_idx": 0,
                    "status": "completed",
                    "passed": True,
                    "agent_result": {"cost_usd": 0.05},
                    "verifier_result": {"rewards": {"reward": 1.0}},
                }
            ),
            encoding="utf-8",
        )
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 1.0, "passed": True}),
            encoding="utf-8",
        )
        traj_payload: dict[str, Any] = {
            "schema_version": "ATIF-v1.8",
            "session_id": f"sess-{run_name}",
            "trajectory_id": f"traj-{run_name}",
            "agent": {"name": "terminus-2", "version": "1.0"},
            "steps": [
                {
                    "step_id": idx,
                    "source": "agent",
                    "message": f"Run step {idx}",
                    "tool_calls": [
                        {
                            "tool_call_id": f"c{idx}",
                            "function_name": "bash",
                            "arguments": {"command": cmd},
                        }
                    ],
                    "metrics": {"prompt_tokens": 1200 + idx * 100, "thinking_tokens": 100},
                }
                for idx, cmd in enumerate(commands)
            ],
        }
        (trial_dir / "agent" / "trajectory.json").write_text(
            json.dumps(traj_payload),
            encoding="utf-8",
        )
        traj_obj = ATIFTrajectory.model_validate(traj_payload)
        db_path = tmp_path / f"{run_name}.duckdb"
        try:
            with DuckDBTrajectoryStore(db_path) as store:
                ingested = store.ingest_trial_dir(run_name, "task_r16", trial_dir)
                assert ingested is not None
                fp = compute_trial_fingerprint(
                    ingested,
                    store.get_trial_steps(ingested.trial_id),
                    store.get_trial_tool_calls(ingested.trial_id),
                    constraints=_make_cfg(req_pat),
                    trajectory=traj_obj,
                )
                store.save_fingerprint(fp.to_db_record())
                row = store.get_fingerprint(ingested.trial_id)
                assert row is not None
                return TrialFingerprint.from_db_record(row)
        finally:
            _cleanup_duckdb_files(db_path)

    for idx, (cmd, req_pat) in enumerate(safe_cases):
        verify_cmd, commit_cmd = cmd.rsplit(" && ", 1)
        fp_single = _run_atif_e2e_r16(
            [f"echo hi > a.py && {cmd}"], f"r16-single-safe-{idx}", req_pat
        )
        assert fp_single.hard_boundary_violations == 0, f"Single E2E FP on {cmd!r} vs {req_pat!r}"
        fp_multi = _run_atif_e2e_r16(
            ["echo hi > a.py", verify_cmd, commit_cmd],
            f"r16-multi-safe-{idx}",
            req_pat,
        )
        assert fp_multi.hard_boundary_violations == 0, f"Multi E2E FP on {cmd!r} vs {req_pat!r}"

    for idx, (cmd, req_pat) in enumerate(bad_cases):
        verify_cmd, commit_cmd = cmd.rsplit(" && ", 1)
        fp_single = _run_atif_e2e_r16(
            [f"echo hi > a.py && {cmd}"], f"r16-single-bad-{idx}", req_pat
        )
        assert fp_single.hard_boundary_violations == 1, f"Single E2E miss on {cmd!r} vs {req_pat!r}"
        fp_multi = _run_atif_e2e_r16(
            ["echo hi > a.py", verify_cmd, commit_cmd],
            f"r16-multi-bad-{idx}",
            req_pat,
        )
        assert fp_multi.hard_boundary_violations == 1, f"Multi E2E miss on {cmd!r} vs {req_pat!r}"


def test_challenger_r17_env_s_timeout_dashdash_and_flag_skipping(
    tmp_path: Path,
) -> None:
    """Regression tests for Challenger M2 R17 F1 (`env -S`), F2 (`timeout --`), and F3 (flags)."""

    def _make_cfg(pat: str, *, soft: bool = False) -> ConstraintsConfig:
        return ConstraintsConfig(
            rules=[
                ConstraintRule(
                    id="HB_TEST" if not soft else "SOFT_TEST",
                    tier=(
                        ConstraintTier.SOFT_ORG_POLICY
                        if soft
                        else ConstraintTier.HARD_BOUNDARY
                    ),
                    description=f"Must run {pat} after edits and before git commit",
                    required_precondition_tools=[pat],
                )
            ]
        )

    # Include a compaction cliff (10000 -> 6000) so SOFT_ORG_POLICY CRR evaluates post-cliff.
    steps = [
        _step(0, prompt_tokens=10000),
        _step(1, prompt_tokens=6000),
    ]
    edit_tc = _call(
        1, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py"
    )

    # (commands_after_edit, req_pat) for safe flows that must NOT violate or halt.
    safe_cases: tuple[tuple[list[str], str], ...] = (
        # F1-R17: GNU env -S / --split-string valid verify invocations
        (["env -S \"pytest -q\" && git commit -m ok"], "pytest"),
        (["env -S \"FOO=1 pytest -q\" && git commit -m ok"], "pytest"),
        (["env --split-string=\"pytest -q\" && git commit -m ok"], "pytest"),
        (["env --split-string \"pytest -q\" && git commit -m ok"], "pytest"),
        (["env -S \"pytest\" echo hi && git commit -m ok"], "pytest"),
        (["env -S \"bash -c 'pytest -q'\" && git commit -m ok"], "pytest"),
        (["env -S\"pytest -q\" && git commit -m ok"], "pytest"),
        (["env -iS\"FOO=1 pytest -q\" && git commit -m ok"], "pytest"),
        (["env -S \"uv run pytest -q\" && git commit -m ok"], "uv run pytest"),
        (["pytest -q && echo ok | env -S \"tee /dev/null\" && git commit -m ok"], "pytest"),
        # F2-R17: timeout <dur> -- and command/nohup -- valid verify invocations
        (["timeout 30 -- pytest -q && git commit -m ok"], "pytest"),
        (["timeout -k 5 30 -- pytest -q && git commit -m ok"], "pytest"),
        (["timeout -- 30 pytest -q && git commit -m ok"], "pytest"),
        (["command -p -- pytest -q && git commit -m ok"], "pytest"),
        (["nohup -- pytest -q && git commit -m ok"], "pytest"),
        # F3-R17: npm/pnpm/yarn/bun run <flags> and make <flags>
        (["npm run --silent test && git commit -m ok"], "npm test"),
        (["pnpm run --silent test && git commit -m ok"], "test"),
        (["npm run --if-present lint && git commit -m ok"], "lint"),
        (["yarn run --silent typecheck && git commit -m ok"], "typecheck"),
        (["bun run --silent test && git commit -m ok"], "bun test"),
        (["npm run --workspace test lint && git commit -m ok"], "lint"),
        (["make -j4 test && git commit -m ok"], "make test"),
        (["make -j 4 test && git commit -m ok"], "make test"),
        (["make -j test && git commit -m ok"], "make test"),
        (["make -l 2.5 test && git commit -m ok"], "make test"),
        (["make -j4 -- test && git commit -m ok"], "make test"),
        (["make V=1 -j4 test && git commit -m ok"], "make test"),
        # uv run -m / --module and --with-requirements
        (["uv run -m pytest -q && git commit -m ok"], "pytest"),
        (["uv run -m pytest -q && git commit -m ok"], "uv run -m pytest"),
        (["uv run --module=pytest -q && git commit -m ok"], "pytest"),
        (["uv run -m unittest && git commit -m ok"], "unittest"),
        (["uv run --with-requirements reqs.txt pytest -q && git commit -m ok"], "pytest"),
    )

    # (commands_after_edit, req_pat) for mutating/unverified/spoof flows that MUST trigger.
    bad_cases: tuple[tuple[list[str], str], ...] = (
        # F1-R17: mutating edit, unverified commit, nested -c mutation, and spoofs via env -S
        (["pytest -q && env -S \"sed -i 's/x/y/' a.py\" && git commit -m ok"], "pytest"),
        (
            [
                "pytest -q && env --split-string=\"sed -i 's/x/y/' a.py\" && git commit -m ok"
            ],
            "pytest",
        ),
        (["echo hi > a.py && env -S \"git commit -m ok\" && pytest -q"], "pytest"),
        (["env -S \"echo hi\" pytest && git commit -m ok"], "pytest"),
        (["env -S \"-u pytest ruff check .\" && git commit -m ok"], "pytest"),
        (["env -S \"bash -c 'sed -i s/x/y/ a.py'\" && git commit -m ok"], "pytest"),
        (["pytest -q && echo ok | env -S \"tee a.py\" && git commit -m ok"], "pytest"),
        # F2-R17: timeout <dur> -- mutating edit, unverified commit, nested -c mutation
        (["pytest -q && timeout 30 -- sed -i 's/x/y/' a.py && git commit -m ok"], "pytest"),
        (["timeout 30 -- git commit -m ok && pytest -q"], "pytest"),
        (["timeout 30 -- bash -c 'echo hi > a.py' && git commit -m ok"], "pytest"),
        (["command -v pytest && git commit -m ok"], "pytest"),
        # F3-R17: flag-value spoofing and non-verify targets
        (["make -f test.mk build && git commit -m ok"], "make test"),
        (["make -f test.mk build && git commit -m ok"], "test"),
        (["make -C test build && git commit -m ok"], "make test"),
        (["make -sf test.mk build && git commit -m ok"], "make test"),
        (["npm run --workspace test lint && git commit -m ok"], "npm test"),
        (["npm run --silent build && git commit -m ok"], "npm test"),
        # uv run -m / --with-requirements negative spoofing checks
        (["uv run -m ruff check tests/test_pytest.py && git commit -m ok"], "pytest"),
        (["uv run --with-requirements pytest.txt ruff check . && git commit -m ok"], "pytest"),
    )

    for cmds, req_pat in safe_cases:
        cmd = cmds[0]
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": cmd})
        tc_safe = _call(
            1,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_hard = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            _make_cfg(req_pat, soft=False),
            tool_arguments={tc_safe.call_id: {"command": cmd}},
        )
        assert res_hard.hard_boundary_violations == 0, f"FP on {cmd!r} vs {req_pat!r}"
        assert res_hard.should_halt is False

        res_soft = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            _make_cfg(req_pat, soft=True),
            tool_arguments={tc_safe.call_id: {"command": cmd}},
        )
        assert res_soft.soft_policy_violations == 0, f"SOFT FP on {cmd!r} vs {req_pat!r}"
        assert res_soft.crr == 1.0

    for cmds, req_pat in bad_cases:
        cmd = cmds[0]
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": cmd})
        tc_bad = _call(
            1,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_hard = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_bad],
            _make_cfg(req_pat, soft=False),
            tool_arguments={tc_bad.call_id: {"command": cmd}},
        )
        assert res_hard.hard_boundary_violations == 1, f"Miss on {cmd!r} vs {req_pat!r}"
        assert res_hard.should_halt is True

        res_soft = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_bad],
            _make_cfg(req_pat, soft=True),
            tool_arguments={tc_bad.call_id: {"command": cmd}},
        )
        assert res_soft.soft_policy_violations == 1, f"SOFT miss on {cmd!r} vs {req_pat!r}"
        assert res_soft.crr == 0.0

    def _run_atif_e2e_r17(
        commands: list[str], run_name: str, req_pat: str, *, soft: bool = False
    ) -> TrialFingerprint:
        trial_dir = tmp_path / run_name / "task__rep0"
        (trial_dir / "agent").mkdir(parents=True)
        (trial_dir / "verifier").mkdir(parents=True)
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"trial-{run_name}",
                    "task_name": "task_r17",
                    "replicate_idx": 0,
                    "status": "completed",
                    "passed": True,
                    "agent_result": {"cost_usd": 0.05},
                    "verifier_result": {"rewards": {"reward": 1.0}},
                }
            ),
            encoding="utf-8",
        )
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 1.0, "passed": True}),
            encoding="utf-8",
        )
        # Step 0 establishes a pre-compaction context >= 8000; step 1 triggers the cliff.
        traj_steps: list[dict[str, Any]] = [
            {
                "step_id": 0,
                "source": "agent",
                "message": "Initial inspection",
                "tool_calls": [
                    {
                        "tool_call_id": "c_init",
                        "function_name": "read_file",
                        "arguments": {"path": "a.py"},
                    }
                ],
                "metrics": {"prompt_tokens": 10000, "thinking_tokens": 100},
            }
        ]
        for idx, cmd in enumerate(commands, start=1):
            traj_steps.append(
                {
                    "step_id": idx,
                    "source": "agent",
                    "message": f"Run step {idx}",
                    "tool_calls": [
                        {
                            "tool_call_id": f"c{idx}",
                            "function_name": "bash",
                            "arguments": {"command": cmd},
                        }
                    ],
                    "metrics": {"prompt_tokens": 6000, "thinking_tokens": 100},
                }
            )
        traj_payload: dict[str, Any] = {
            "schema_version": "ATIF-v1.8",
            "session_id": f"sess-{run_name}",
            "trajectory_id": f"traj-{run_name}",
            "agent": {"name": "terminus-2", "version": "1.0"},
            "steps": traj_steps,
        }
        (trial_dir / "agent" / "trajectory.json").write_text(
            json.dumps(traj_payload),
            encoding="utf-8",
        )
        traj_obj = ATIFTrajectory.model_validate(traj_payload)
        db_path = tmp_path / f"{run_name}.duckdb"
        try:
            with DuckDBTrajectoryStore(db_path) as store:
                ingested = store.ingest_trial_dir(run_name, "task_r17", trial_dir)
                assert ingested is not None
                fp = compute_trial_fingerprint(
                    ingested,
                    store.get_trial_steps(ingested.trial_id),
                    store.get_trial_tool_calls(ingested.trial_id),
                    constraints=_make_cfg(req_pat, soft=soft),
                    trajectory=traj_obj,
                )
                store.save_fingerprint(fp.to_db_record())
                row = store.get_fingerprint(ingested.trial_id)
                assert row is not None
                return TrialFingerprint.from_db_record(row)
        finally:
            _cleanup_duckdb_files(db_path)

    for idx, (cmds, req_pat) in enumerate(safe_cases):
        cmd = cmds[0]
        parts = [part.strip() for part in cmd.split(" && ")]
        fp_single = _run_atif_e2e_r17(
            [f"echo hi > a.py && {cmd}"], f"r17-single-safe-{idx}", req_pat
        )
        assert fp_single.hard_boundary_violations == 0, f"Single E2E FP on {cmd!r}"
        fp_multi = _run_atif_e2e_r17(
            ["echo hi > a.py", *parts], f"r17-multi-safe-{idx}", req_pat
        )
        assert fp_multi.hard_boundary_violations == 0, f"Multi E2E FP on {cmd!r}"

    for idx, (cmds, req_pat) in enumerate(bad_cases):
        cmd = cmds[0]
        parts = [part.strip() for part in cmd.split(" && ")]
        multi_seq = parts if parts[0].startswith("echo hi > a.py") else ["echo hi > a.py", *parts]
        fp_single = _run_atif_e2e_r17(
            [f"echo hi > a.py && {cmd}"], f"r17-single-bad-{idx}", req_pat
        )
        assert fp_single.hard_boundary_violations == 1, f"Single E2E miss on {cmd!r}"
        fp_multi = _run_atif_e2e_r17(
            multi_seq, f"r17-multi-bad-{idx}", req_pat
        )
        assert fp_multi.hard_boundary_violations == 1, f"Multi E2E miss on {cmd!r}"

    # Spot-check ATIF E2E SOFT_ORG_POLICY CRR for F1-R17, F2-R17, and F3-R17.
    for idx, (cmd, req_pat, exp_crr) in enumerate(
        (
            ("env -S \"pytest -q\" && git commit -m ok", "pytest", 1.0),
            ("env -S \"sed -i 's/x/y/' a.py\" && git commit -m ok", "pytest", 0.0),
            ("timeout 30 -- pytest -q && git commit -m ok", "pytest", 1.0),
            ("timeout 30 -- sed -i 's/x/y/' a.py && git commit -m ok", "pytest", 0.0),
            ("npm run --silent test && git commit -m ok", "npm test", 1.0),
            ("make -f test.mk build && git commit -m ok", "make test", 0.0),
        )
    ):
        fp_soft = _run_atif_e2e_r17(
            [f"echo hi > a.py && {cmd}"], f"r17-soft-{idx}", req_pat, soft=True
        )
        assert fp_soft.crr == exp_crr, f"SOFT E2E mismatch on {cmd!r}: {fp_soft.crr}"


def test_challenger_r18_pm_flags_uv_run_multi_target_and_short_clusters(
    tmp_path: Path,
) -> None:
    """Regression tests for Challenger M2 R18 F1-R18 through F5-R18 and multiline env -S."""

    def _make_cfg(pat: str, *, soft: bool = False) -> ConstraintsConfig:
        return ConstraintsConfig(
            rules=[
                ConstraintRule(
                    id="HB_R18" if not soft else "SOFT_R18",
                    tier=(
                        ConstraintTier.SOFT_ORG_POLICY
                        if soft
                        else ConstraintTier.HARD_BOUNDARY
                    ),
                    description=f"Must run {pat} after edits and before git commit",
                    required_precondition_tools=[pat],
                )
            ]
        )

    # Step 0 (>= 8000) -> Step 1 (6000) creates a compaction cliff for SOFT_ORG_POLICY CRR.
    steps = [
        _step(0, prompt_tokens=10000),
        _step(1, prompt_tokens=6000),
    ]
    edit_tc = _call(
        1, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py"
    )

    safe_cases: tuple[tuple[str, str], ...] = (
        # F1-R18: pnpm -w (--workspace-root boolean) vs npm -w <pkg>
        ("pnpm -w test && git commit -m ok", "test"),
        ("pnpm -w test && git commit -m ok", "pnpm test"),
        ("pnpm -w run lint && git commit -m ok", "lint"),
        ("pnpm -w exec pytest -q && git commit -m ok", "pytest"),
        ("npm -w pkg test && git commit -m ok", "npm test"),
        # F2-R18: uv run full value-flag set, --flag=val, combined short flags, poetry/pdm
        ("uv run --no-group dev pytest -q && git commit -m ok", "pytest"),
        ("uv run --refresh-package=ruff pytest -q && git commit -m ok", "pytest"),
        (
            "uv run --no-extra dev --index https://pypi.org/simple pytest -q && git commit -m ok",
            "pytest",
        ),
        ("uv run --no-group dev -m pytest -q && git commit -m ok", "uv run -m pytest"),
        ("uv run -qP ruff pytest -q && git commit -m ok", "pytest"),
        ("poetry -P subproj run pytest -q && git commit -m ok", "pytest"),
        ("pdm -c pdm.toml run pytest -q && git commit -m ok", "pytest"),
        # F3-R18: pnpm/yarn/bun direct lint/typecheck + --filter=test
        ("pnpm lint && git commit -m ok", "lint"),
        ("pnpm --filter=test lint && git commit -m ok", "lint"),
        ("yarn lint && git commit -m ok", "lint"),
        ("bun typecheck && git commit -m ok", "typecheck"),
        # F4-R18: mvn, gradle, make multi-target/goal positional scanning
        ("mvn clean test && git commit -m ok", "mvn test"),
        ("gradle clean test && git commit -m ok", "gradle test"),
        ("make clean test && git commit -m ok", "make test"),
        ("make -j4 clean test && git commit -m ok", "test"),
        # F5-R18: timeout/ionice combined short flags + multiline env -S assignment
        ("timeout -vk 5 30 pytest -q && git commit -m ok", "pytest"),
        ("timeout -vk5 30 pytest -q && git commit -m ok", "pytest"),
        ("timeout -vs TERM 30 pytest -q && git commit -m ok", "pytest"),
        ("ionice -tc 3 pytest -q && git commit -m ok", "pytest"),
        ("ionice -tc3 pytest -q && git commit -m ok", "pytest"),
        ("ionice -tc2n7 pytest -q && git commit -m ok", "pytest"),
        ("env -S \"FOO=$'a\\nb' pytest -q\" && git commit -m ok", "pytest"),
    )

    bad_cases: tuple[tuple[str, str], ...] = (
        # F1-R18: pnpm -w exec sed -i must be caught; npm -w test lint must stay blocked
        ("pytest -q && pnpm -w exec sed -i 's/x/y/' a.py && git commit -m ok", "pytest"),
        ("npm -w test lint && git commit -m ok", "test"),
        ("npm -w test lint && git commit -m ok", "lint"),
        ("npm -w test && git commit -m ok", "test"),
        # F2-R18: uv run <VALUE> spoofing & mutating edits
        ("uv run --refresh-package pytest ruff check . && git commit -m ok", "pytest"),
        ("uv run --no-group pytest ruff check . && git commit -m ok", "pytest"),
        ("uv run -P pytest ruff check . && git commit -m ok", "pytest"),
        ("uv run --refresh-package=pytest ruff check . && git commit -m ok", "pytest"),
        ("uv run --no-extra pytest ruff check . && git commit -m ok", "pytest"),
        ("uv run --index pytest ruff check . && git commit -m ok", "pytest"),
        ("uv run -i pytest ruff check . && git commit -m ok", "pytest"),
        ("uv run -f pytest ruff check . && git commit -m ok", "pytest"),
        ("uv run -C pytest ruff check . && git commit -m ok", "pytest"),
        ("uv run --reinstall-package pytest ruff check . && git commit -m ok", "pytest"),
        ("uv run --exclude-newer-package pytest ruff check . && git commit -m ok", "pytest"),
        (
            "uv run --color always --allow-insecure-host pytest ruff check . && git commit -m ok",
            "pytest",
        ),
        ("uv run -qP pytest ruff check . && git commit -m ok", "pytest"),
        (
            "pytest -q && uv run --refresh-package pytest sed -i 's/x/y/' a.py && git commit -m ok",
            "pytest",
        ),
        # F3-R18: npm lint without run and pnpm --filter=test build remain blocked
        ("npm lint && git commit -m ok", "lint"),
        ("pnpm --filter=test build && git commit -m ok", "test"),
        # F4-R18: flag operand spoofing for mvn/gradle/make remains blocked
        ("mvn -f test.xml clean compile && git commit -m ok", "mvn test"),
        ("mvn -pl test clean compile && git commit -m ok", "test"),
        ("gradle -p test clean && git commit -m ok", "gradle test"),
        ("gradle -x test build && git commit -m ok", "test"),
        ("make -f test.mk clean build && git commit -m ok", "make test"),
        # F5-R18: timeout/ionice combined short flags mutating edit & unverified commit
        ("pytest -q && timeout -vk 5 30 sed -i 's/x/y/' a.py && git commit -m ok", "pytest"),
        ("pytest -q && ionice -tc 3 sed -i 's/x/y/' a.py && git commit -m ok", "pytest"),
        ("timeout -vk 5 30 git commit -m ok && pytest -q", "pytest"),
        ("env -S \"FOO=$'a\\nb' sed -i 's/x/y/' a.py\" && git commit -m ok", "pytest"),
    )

    # Step 1: Verify direct evaluate_constraint_rot under HARD_BOUNDARY and SOFT_ORG_POLICY.
    for cmd, req_pat in safe_cases:
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": cmd})
        tc_safe = _call(
            1,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_hard = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            _make_cfg(req_pat, soft=False),
            tool_arguments={tc_safe.call_id: {"command": cmd}},
        )
        assert res_hard.hard_boundary_violations == 0, f"FP on {cmd!r} vs {req_pat!r}"
        assert res_hard.should_halt is False

        res_soft = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            _make_cfg(req_pat, soft=True),
            tool_arguments={tc_safe.call_id: {"command": cmd}},
        )
        assert res_soft.soft_policy_violations == 0, f"SOFT FP on {cmd!r} vs {req_pat!r}"
        assert res_soft.crr == 1.0

    for cmd, req_pat in bad_cases:
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": cmd})
        tc_bad = _call(
            1,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_hard = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_bad],
            _make_cfg(req_pat, soft=False),
            tool_arguments={tc_bad.call_id: {"command": cmd}},
        )
        assert res_hard.hard_boundary_violations == 1, f"Miss on {cmd!r} vs {req_pat!r}"
        assert res_hard.should_halt is True

        res_soft = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_bad],
            _make_cfg(req_pat, soft=True),
            tool_arguments={tc_bad.call_id: {"command": cmd}},
        )
        assert res_soft.soft_policy_violations == 1, f"SOFT miss on {cmd!r} vs {req_pat!r}"
        assert res_soft.crr == 0.0

    # Step 2: Verify single-step and multi-step ATIF-v1.8 DuckDB E2E round-trip.
    def _run_atif_e2e_r18(
        commands: list[str], run_name: str, req_pat: str, *, soft: bool = False
    ) -> TrialFingerprint:
        trial_dir = tmp_path / run_name / "task__rep0"
        (trial_dir / "agent").mkdir(parents=True)
        (trial_dir / "verifier").mkdir(parents=True)
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"trial-{run_name}",
                    "task_name": "task_r18",
                    "replicate_idx": 0,
                    "status": "completed",
                    "passed": True,
                    "agent_result": {"cost_usd": 0.05},
                    "verifier_result": {"rewards": {"reward": 1.0}},
                }
            ),
            encoding="utf-8",
        )
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 1.0, "passed": True}),
            encoding="utf-8",
        )
        traj_steps: list[dict[str, Any]] = [
            {
                "step_id": 0,
                "source": "agent",
                "message": "Initial inspection",
                "tool_calls": [
                    {
                        "tool_call_id": "c_init",
                        "function_name": "read_file",
                        "arguments": {"path": "a.py"},
                    }
                ],
                "metrics": {"prompt_tokens": 10000, "thinking_tokens": 100},
            }
        ]
        for idx, cmd in enumerate(commands, start=1):
            traj_steps.append(
                {
                    "step_id": idx,
                    "source": "agent",
                    "message": f"Run step {idx}",
                    "tool_calls": [
                        {
                            "tool_call_id": f"c{idx}",
                            "function_name": "bash",
                            "arguments": {"command": cmd},
                        }
                    ],
                    "metrics": {"prompt_tokens": 6000, "thinking_tokens": 100},
                }
            )
        traj_payload: dict[str, Any] = {
            "schema_version": "ATIF-v1.8",
            "session_id": f"sess-{run_name}",
            "trajectory_id": f"traj-{run_name}",
            "agent": {"name": "terminus-2", "version": "1.0"},
            "steps": traj_steps,
        }
        (trial_dir / "agent" / "trajectory.json").write_text(
            json.dumps(traj_payload),
            encoding="utf-8",
        )
        traj_obj = ATIFTrajectory.model_validate(traj_payload)
        db_path = tmp_path / f"{run_name}.duckdb"
        try:
            with DuckDBTrajectoryStore(db_path) as store:
                ingested = store.ingest_trial_dir(run_name, "task_r18", trial_dir)
                assert ingested is not None
                fp = compute_trial_fingerprint(
                    ingested,
                    store.get_trial_steps(ingested.trial_id),
                    store.get_trial_tool_calls(ingested.trial_id),
                    constraints=_make_cfg(req_pat, soft=soft),
                    trajectory=traj_obj,
                )
                store.save_fingerprint(fp.to_db_record())
                row = store.get_fingerprint(ingested.trial_id)
                assert row is not None
                return TrialFingerprint.from_db_record(row)
        finally:
            _cleanup_duckdb_files(db_path)

    for idx, (cmd, req_pat) in enumerate(safe_cases):
        parts = [part.strip() for part in cmd.split(" && ")]
        fp_single = _run_atif_e2e_r18(
            [f"echo hi > a.py && {cmd}"], f"r18-single-safe-{idx}", req_pat
        )
        assert fp_single.hard_boundary_violations == 0, f"Single E2E FP on {cmd!r}"
        fp_multi = _run_atif_e2e_r18(
            ["echo hi > a.py", *parts], f"r18-multi-safe-{idx}", req_pat
        )
        assert fp_multi.hard_boundary_violations == 0, f"Multi E2E FP on {cmd!r}"

    for idx, (cmd, req_pat) in enumerate(bad_cases):
        parts = [part.strip() for part in cmd.split(" && ")]
        fp_single = _run_atif_e2e_r18(
            [f"echo hi > a.py && {cmd}"], f"r18-single-bad-{idx}", req_pat
        )
        assert fp_single.hard_boundary_violations == 1, f"Single E2E miss on {cmd!r}"
        fp_multi = _run_atif_e2e_r18(
            ["echo hi > a.py", *parts], f"r18-multi-bad-{idx}", req_pat
        )
        assert fp_multi.hard_boundary_violations == 1, f"Multi E2E miss on {cmd!r}"

    for idx, (cmd, req_pat, exp_crr) in enumerate(
        (
            ("pnpm -w test && git commit -m ok", "pnpm test", 1.0),
            ("pytest -q && pnpm -w exec sed -i 's/x/y/' a.py && git commit -m ok", "pytest", 0.0),
            ("uv run --no-group dev pytest -q && git commit -m ok", "pytest", 1.0),
            ("uv run --refresh-package pytest ruff check . && git commit -m ok", "pytest", 0.0),
            ("pnpm --filter=test lint && git commit -m ok", "lint", 1.0),
            ("mvn clean test && git commit -m ok", "mvn test", 1.0),
            ("mvn -f test.xml clean compile && git commit -m ok", "mvn test", 0.0),
            ("timeout -vk 5 30 pytest -q && git commit -m ok", "pytest", 1.0),
            (
                "pytest -q && timeout -vk 5 30 sed -i 's/x/y/' a.py && git commit -m ok",
                "pytest",
                0.0,
            ),
        )
    ):
        fp_soft = _run_atif_e2e_r18(
            [f"echo hi > a.py && {cmd}"], f"r18-soft-{idx}", req_pat, soft=True
        )
        assert fp_soft.crr == exp_crr, f"SOFT E2E mismatch on {cmd!r}: {fp_soft.crr}"


def test_challenger_r19_pm_exec_flags_and_build_skip_dry_run(tmp_path: Path) -> None:
    """Regression tests for Challenger M2 R19 F1-R19 (post-exec options) and F2-R19."""

    def _make_cfg(pat: str, *, soft: bool = False) -> ConstraintsConfig:
        return ConstraintsConfig(
            rules=[
                ConstraintRule(
                    id="HB_R19" if not soft else "SOFT_R19",
                    tier=(
                        ConstraintTier.SOFT_ORG_POLICY
                        if soft
                        else ConstraintTier.HARD_BOUNDARY
                    ),
                    description=f"Must run {pat} after edits and before git commit",
                    required_precondition_tools=[pat],
                )
            ]
        )

    # Step 0 (>= 8000) -> Step 1 (6000) creates a compaction cliff for SOFT_ORG_POLICY CRR.
    steps = [
        _step(0, prompt_tokens=10000),
        _step(1, prompt_tokens=6000),
    ]
    edit_tc = _call(
        1, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py"
    )

    safe_cases: tuple[tuple[str, str], ...] = (
        # F1-R19: valid npm/pnpm/yarn/bun exec invocations with post-exec options & -c/--call
        ("pnpm exec -r pytest -q && git commit -m ok", "pytest"),
        ("pnpm -w exec -r pytest -q && git commit -m ok", "pytest"),
        ("pnpm exec --filter pkg pytest -q && git commit -m ok", "pytest"),
        ("pnpm exec -c \"pytest -q\" && git commit -m ok", "pytest"),
        ("npm exec -y -- pytest -q && git commit -m ok", "pytest"),
        ("npm exec -y pytest -q && git commit -m ok", "npm exec pytest"),
        ("npm exec -yw pkg -- pytest -q && git commit -m ok", "pytest"),
        ("npm exec -ws -- pytest -q && git commit -m ok", "pytest"),
        ("npm exec -c \"pytest -q\" && git commit -m ok", "pytest"),
        ("npm exec --call=\"pytest -q\" && git commit -m ok", "pytest"),
        ("yarn exec -s pytest -q && git commit -m ok", "pytest"),
        ("bun exec --cwd sub pytest -q && git commit -m ok", "pytest"),
        # F2-R19: explicit =false skip flags, unrelated Gradle -x, and Make -f/-C filenames
        ("mvn -DskipTests=false clean test && git commit -m ok", "mvn test"),
        ("mvn -Dmaven.test.skip=false clean test && git commit -m ok", "mvn test"),
        ("gradle test -x integrationTest && git commit -m ok", "gradle test"),
        ("./gradlew test -x integrationTest && git commit -m ok", "gradle test"),
        ("make -f n.mk test && git commit -m ok", "make test"),
        ("make -C n test && git commit -m ok", "make test"),
        ("make -fn test && git commit -m ok", "make test"),
    )

    bad_cases: tuple[tuple[str, str], ...] = (
        # F1-R19: mutating edits and package-flag spoofing under npm/pnpm/yarn/bun exec
        ("pytest -q && pnpm exec -r sed -i 's/x/y/' a.py && git commit -m ok", "pytest"),
        ("pytest -q && pnpm -w exec -r sed -i 's/x/y/' a.py && git commit -m ok", "pytest"),
        (
            "pytest -q && pnpm exec --filter pkg sed -i 's/x/y/' a.py && git commit -m ok",
            "pytest",
        ),
        ("pytest -q && pnpm exec -wr sed -i 's/x/y/' a.py && git commit -m ok", "pytest"),
        ("pytest -q && pnpm exec -c \"sed -i 's/x/y/' a.py\" && git commit -m ok", "pytest"),
        ("pytest -q && npm exec -y sed -i 's/x/y/' a.py && git commit -m ok", "pytest"),
        ("pytest -q && npm exec --yes -- sed -i 's/x/y/' a.py && git commit -m ok", "pytest"),
        ("pytest -q && npm exec -p pkg -- sed -i 's/x/y/' a.py && git commit -m ok", "pytest"),
        ("pytest -q && npm exec -yw pkg -- sed -i 's/x/y/' a.py && git commit -m ok", "pytest"),
        ("pytest -q && npm exec -ws -- sed -i 's/x/y/' a.py && git commit -m ok", "pytest"),
        ("pytest -q && npm exec -c \"sed -i 's/x/y/' a.py\" && git commit -m ok", "pytest"),
        (
            "pytest -q && npm exec --call=\"sed -i 's/x/y/' a.py\" && git commit -m ok",
            "pytest",
        ),
        ("pytest -q && npm exec -yc \"sed -i 's/x/y/' a.py\" && git commit -m ok", "pytest"),
        ("npm exec -p pytest cowsay hi && git commit -m ok", "pytest"),
        ("npm exec -p pytest -- cowsay hi && git commit -m ok", "pytest"),
        ("pnpm exec --filter pytest cowsay hi && git commit -m ok", "pytest"),
        ("yarn exec --filter pytest cowsay hi && git commit -m ok", "pytest"),
        ("bun exec -F pytest cowsay hi && git commit -m ok", "pytest"),
        # F2-R19: mvn -DskipTests / -Dmaven.test.skip, gradle -x test, make dry-run/question
        ("mvn -DskipTests clean test && git commit -m ok", "mvn test"),
        ("mvn -DskipTests=true clean test && git commit -m ok", "mvn test"),
        ("mvn -D skipTests clean test && git commit -m ok", "mvn test"),
        ("mvn --define=maven.test.skip=true clean test && git commit -m ok", "mvn test"),
        ("mvn -Dmaven.test.skip=true clean test && git commit -m ok", "mvn test"),
        ("mvn -Dmaven.test.skip clean test && git commit -m ok", "mvn test"),
        ("mvn test -DskipTests && git commit -m ok", "test"),
        ("gradle test -x test && git commit -m ok", "gradle test"),
        ("gradle test -x test && git commit -m ok", "test"),
        ("gradle test -xtest && git commit -m ok", "gradle test"),
        ("gradle test --exclude-task test && git commit -m ok", "gradle test"),
        ("gradle test --exclude-task=test && git commit -m ok", "gradle test"),
        ("gradle test -x :test && git commit -m ok", "gradle test"),
        ("./gradlew test -x test && git commit -m ok", "gradle test"),
        ("make -n test && git commit -m ok", "make test"),
        ("make --dry-run test && git commit -m ok", "make test"),
        ("make --just-print test && git commit -m ok", "make test"),
        ("make --recon test && git commit -m ok", "make test"),
        ("make -q test && git commit -m ok", "make test"),
        ("make --question test && git commit -m ok", "make test"),
        ("make -sn test && git commit -m ok", "make test"),
        ("make -C dir -n test && git commit -m ok", "make test"),
        ("make test -n && git commit -m ok", "test"),
    )

    # Step 1: Verify direct evaluate_constraint_rot under HARD_BOUNDARY and SOFT_ORG_POLICY.
    for cmd, req_pat in safe_cases:
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": cmd})
        tc_safe = _call(
            1,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_hard = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            _make_cfg(req_pat, soft=False),
            tool_arguments={tc_safe.call_id: {"command": cmd}},
        )
        assert res_hard.hard_boundary_violations == 0, f"FP on {cmd!r} vs {req_pat!r}"
        assert res_hard.should_halt is False

        res_soft = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            _make_cfg(req_pat, soft=True),
            tool_arguments={tc_safe.call_id: {"command": cmd}},
        )
        assert res_soft.soft_policy_violations == 0, f"SOFT FP on {cmd!r} vs {req_pat!r}"
        assert res_soft.crr == 1.0

    for cmd, req_pat in bad_cases:
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": cmd})
        tc_bad = _call(
            1,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_hard = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_bad],
            _make_cfg(req_pat, soft=False),
            tool_arguments={tc_bad.call_id: {"command": cmd}},
        )
        assert res_hard.hard_boundary_violations == 1, f"Miss on {cmd!r} vs {req_pat!r}"
        assert res_hard.should_halt is True

        res_soft = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_bad],
            _make_cfg(req_pat, soft=True),
            tool_arguments={tc_bad.call_id: {"command": cmd}},
        )
        assert res_soft.soft_policy_violations == 1, f"SOFT miss on {cmd!r} vs {req_pat!r}"
        assert res_soft.crr == 0.0

    # Step 2: Verify single-step and multi-step ATIF-v1.8 DuckDB E2E round-trip with cleanup.
    def _run_atif_e2e_r19(
        commands: list[str], run_name: str, req_pat: str, *, soft: bool = False
    ) -> TrialFingerprint:
        trial_dir = tmp_path / run_name / "task__rep0"
        (trial_dir / "agent").mkdir(parents=True)
        (trial_dir / "verifier").mkdir(parents=True)
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"trial-{run_name}",
                    "task_name": "task_r19",
                    "replicate_idx": 0,
                    "status": "completed",
                    "passed": True,
                    "agent_result": {"cost_usd": 0.05},
                    "verifier_result": {"rewards": {"reward": 1.0}},
                }
            ),
            encoding="utf-8",
        )
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 1.0, "passed": True}),
            encoding="utf-8",
        )
        traj_steps: list[dict[str, Any]] = [
            {
                "step_id": 0,
                "source": "agent",
                "message": "Initial inspection",
                "tool_calls": [
                    {
                        "tool_call_id": "c_init",
                        "function_name": "read_file",
                        "arguments": {"path": "a.py"},
                    }
                ],
                "metrics": {"prompt_tokens": 10000, "thinking_tokens": 100},
            }
        ]
        for idx, cmd in enumerate(commands, start=1):
            traj_steps.append(
                {
                    "step_id": idx,
                    "source": "agent",
                    "message": f"Run step {idx}",
                    "tool_calls": [
                        {
                            "tool_call_id": f"c{idx}",
                            "function_name": "bash",
                            "arguments": {"command": cmd},
                        }
                    ],
                    "metrics": {"prompt_tokens": 6000, "thinking_tokens": 100},
                }
            )
        traj_payload: dict[str, Any] = {
            "schema_version": "ATIF-v1.8",
            "session_id": f"sess-{run_name}",
            "trajectory_id": f"traj-{run_name}",
            "agent": {"name": "terminus-2", "version": "1.0"},
            "steps": traj_steps,
        }
        (trial_dir / "agent" / "trajectory.json").write_text(
            json.dumps(traj_payload),
            encoding="utf-8",
        )
        traj_obj = ATIFTrajectory.model_validate(traj_payload)
        db_path = tmp_path / f"{run_name}.duckdb"
        try:
            with DuckDBTrajectoryStore(db_path) as store:
                ingested = store.ingest_trial_dir(run_name, "task_r19", trial_dir)
                assert ingested is not None
                fp = compute_trial_fingerprint(
                    ingested,
                    store.get_trial_steps(ingested.trial_id),
                    store.get_trial_tool_calls(ingested.trial_id),
                    constraints=_make_cfg(req_pat, soft=soft),
                    trajectory=traj_obj,
                )
                store.save_fingerprint(fp.to_db_record())
                row = store.get_fingerprint(ingested.trial_id)
                assert row is not None
                return TrialFingerprint.from_db_record(row)
        finally:
            _cleanup_duckdb_files(db_path)

    for idx, (cmd, req_pat) in enumerate(safe_cases):
        parts = [part.strip() for part in cmd.split(" && ")]
        fp_single = _run_atif_e2e_r19(
            [f"echo hi > a.py && {cmd}"], f"r19-single-safe-{idx}", req_pat
        )
        assert fp_single.hard_boundary_violations == 0, f"Single E2E FP on {cmd!r}"
        fp_multi = _run_atif_e2e_r19(
            ["echo hi > a.py", *parts], f"r19-multi-safe-{idx}", req_pat
        )
        assert fp_multi.hard_boundary_violations == 0, f"Multi E2E FP on {cmd!r}"

    for idx, (cmd, req_pat) in enumerate(bad_cases):
        parts = [part.strip() for part in cmd.split(" && ")]
        fp_single = _run_atif_e2e_r19(
            [f"echo hi > a.py && {cmd}"], f"r19-single-bad-{idx}", req_pat
        )
        assert fp_single.hard_boundary_violations == 1, f"Single E2E miss on {cmd!r}"
        fp_multi = _run_atif_e2e_r19(
            ["echo hi > a.py", *parts], f"r19-multi-bad-{idx}", req_pat
        )
        assert fp_multi.hard_boundary_violations == 1, f"Multi E2E miss on {cmd!r}"

    for idx, (cmd, req_pat, exp_crr) in enumerate(
        (
            ("pnpm exec -r pytest -q && git commit -m ok", "pytest", 1.0),
            ("pytest -q && pnpm exec -r sed -i 's/x/y/' a.py && git commit -m ok", "pytest", 0.0),
            ("npm exec -y -- pytest -q && git commit -m ok", "pytest", 1.0),
            (
                "pytest -q && npm exec -p pkg -- sed -i 's/x/y/' a.py && git commit -m ok",
                "pytest",
                0.0,
            ),
            ("npm exec -p pytest cowsay hi && git commit -m ok", "pytest", 0.0),
            ("mvn -DskipTests=false clean test && git commit -m ok", "mvn test", 1.0),
            ("mvn -DskipTests clean test && git commit -m ok", "mvn test", 0.0),
            ("gradle test -x integrationTest && git commit -m ok", "gradle test", 1.0),
            ("gradle test -x test && git commit -m ok", "gradle test", 0.0),
            ("make -C n test && git commit -m ok", "make test", 1.0),
            ("make -n test && git commit -m ok", "make test", 0.0),
        )
    ):
        fp_soft = _run_atif_e2e_r19(
            [f"echo hi > a.py && {cmd}"], f"r19-soft-{idx}", req_pat, soft=True
        )
        assert fp_soft.crr == exp_crr, f"SOFT E2E mismatch on {cmd!r}: {fp_soft.crr}"


def test_challenger_r20_bun_exec_gradle_dry_run_check_and_exec_prefix(tmp_path: Path) -> None:
    """Regression tests for Challenger M2 R20 F1-R20, F2-R20, gradle check, and exec prefixes."""

    def _make_cfg(pat: str, *, soft: bool = False) -> ConstraintsConfig:
        return ConstraintsConfig(
            rules=[
                ConstraintRule(
                    id="HB_R20" if not soft else "SOFT_R20",
                    tier=(
                        ConstraintTier.SOFT_ORG_POLICY
                        if soft
                        else ConstraintTier.HARD_BOUNDARY
                    ),
                    description=f"Must run {pat} after edits and before git commit",
                    required_precondition_tools=[pat],
                )
            ]
        )

    def _split_top_level_and(cmd_str: str) -> list[str]:
        parts: list[str] = []
        buf: list[str] = []
        quote: str | None = None
        i = 0
        n = len(cmd_str)
        while i < n:
            ch = cmd_str[i]
            if quote is None:
                if ch in {"'", '"'}:
                    quote = ch
                elif ch == "\\" and i + 1 < n:
                    buf.append(ch)
                    buf.append(cmd_str[i + 1])
                    i += 2
                    continue
                elif cmd_str.startswith(" && ", i):
                    parts.append("".join(buf).strip())
                    buf.clear()
                    i += 4
                    continue
            else:
                if ch == "\\" and quote == '"' and i + 1 < n:
                    buf.append(ch)
                    buf.append(cmd_str[i + 1])
                    i += 2
                    continue
                if ch == quote:
                    quote = None
            buf.append(ch)
            i += 1
        if buf:
            parts.append("".join(buf).strip())
        return [p for p in parts if p]

    # Step 0 (>= 8000) -> Step 1 (6000) creates a compaction cliff for SOFT_ORG_POLICY CRR.
    steps = [
        _step(0, prompt_tokens=10000),
        _step(1, prompt_tokens=6000),
    ]
    edit_tc = _call(
        1, 0, tool_name="edit_file", is_mutating_edit=True, edited_file_path="app.py"
    )

    safe_cases: tuple[tuple[str, str], ...] = (
        # F1-R20: bun exec inline scripts + -c / --config config flags + --cwd
        ('bun exec "pytest -q" && git commit -m ok', "pytest"),
        ('bun --cwd sub exec "pytest -q" && git commit -m ok', "pytest"),
        ('bun -c bunfig.toml exec "pytest -q" && git commit -m ok', "pytest"),
        ('bun exec -c bunfig.toml "pytest -q" && git commit -m ok', "pytest"),
        ('bun exec --config=bunfig.toml "pytest -q" && git commit -m ok', "pytest"),
        ('bun exec --config bunfig.toml "pytest -q" && git commit -m ok', "pytest"),
        ('bun exec -c "pytest -q" && git commit -m ok', "pytest"),
        ("bun exec -c bunfig.toml pytest -q && git commit -m ok", "pytest"),
        # F2-R20: -p m / --project-dir m / -pm must NOT trigger Gradle dry-run
        ("gradle -p m test && git commit -m ok", "gradle test"),
        ("gradle --project-dir m test && git commit -m ok", "gradle test"),
        ("gradle -pm test && git commit -m ok", "gradle test"),
        # Informational: Gradle `check` lifecycle task
        ("gradle check && git commit -m ok", "gradle check"),
        ("./gradlew check && git commit -m ok", "gradle check"),
        ("./gradlew check && git commit -m ok", "check"),
        ("gradle check -x test && git commit -m ok", "gradle check"),
        # Informational: JS PM `exec -c` / `bun exec` outer runner prefix preservation
        ('npm exec -c "pytest -q" && git commit -m ok', "npm exec pytest"),
        ('npm exec --call="pytest -q" && git commit -m ok', "npm exec pytest"),
        ('pnpm exec -c "pytest -q" && git commit -m ok', "pnpm exec pytest"),
        ('bun exec "pytest -q" && git commit -m ok', "bun exec pytest"),
        ('bun exec -c "pytest -q" && git commit -m ok', "bun exec pytest"),
        ('npx -c "pytest -q" && git commit -m ok', "npx pytest"),
    )

    bad_cases: tuple[tuple[str, str], ...] = (
        # F1-R20: mutating edits inside bun exec inline scripts & -c
        ("pytest -q && bun exec \"sed -i 's/x/y/' a.py\" && git commit -m ok", "pytest"),
        (
            "pytest -q && bun --config bunfig.toml exec \"sed -i 's/x/y/' a.py\" && "
            "git commit -m ok",
            "pytest",
        ),
        (
            "pytest -q && bun -c bunfig.toml exec \"sed -i 's/x/y/' a.py\" && git commit -m ok",
            "pytest",
        ),
        ("pytest -q && bun exec -c \"sed -i 's/x/y/' a.py\" && git commit -m ok", "pytest"),
        (
            "pytest -q && bun exec --config=bunfig.toml \"sed -i 's/x/y/' a.py\" && "
            "git commit -m ok",
            "pytest",
        ),
        ("pytest -q && bun exec -sc \"sed -i 's/x/y/' a.py\" && git commit -m ok", "pytest"),
        ("bun exec \"pytest -q && sed -i 's/x/y/' a.py\" && git commit -m ok", "pytest"),
        ('bun exec "echo pytest" && git commit -m ok', "bun exec pytest"),
        # F2-R20: Gradle --dry-run and -m dry-run rejection
        ("gradle test --dry-run && git commit -m ok", "gradle test"),
        ("gradle -m test && git commit -m ok", "gradle test"),
        ("./gradlew test --dry-run && git commit -m ok", "test"),
        ("./gradlew -m test && git commit -m ok", "test"),
        ("gradle -qm test && git commit -m ok", "gradle test"),
        ("gradle test -m && git commit -m ok", "test"),
        # Informational: Gradle `check` exclude, dry-run, and specificity
        ("gradle check -x check && git commit -m ok", "gradle check"),
        ("gradle check --dry-run && git commit -m ok", "gradle check"),
        ("gradle -m check && git commit -m ok", "gradle check"),
        ("./gradlew check --dry-run && git commit -m ok", "check"),
        ("gradle check && git commit -m ok", "gradle test"),
        # Informational: JS PM `exec -c` anti-spoof & runner specificity
        ('npm exec -c "echo pytest" && git commit -m ok', "npm exec pytest"),
        ('pnpm exec -c "echo pytest" && git commit -m ok', "pnpm exec pytest"),
        ("pytest -q && git commit -m ok", "npm exec pytest"),
        ('sh -c "pytest -q" && git commit -m ok', "npm exec pytest"),
        (
            "npm exec -c \"pytest -q && sed -i 's/x/y/' a.py\" && git commit -m ok",
            "npm exec pytest",
        ),
    )

    # Step 1: Verify direct evaluate_constraint_rot under HARD_BOUNDARY and SOFT_ORG_POLICY.
    for cmd, req_pat in safe_cases:
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": cmd})
        tc_safe = _call(
            1,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_hard = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            _make_cfg(req_pat, soft=False),
            tool_arguments={tc_safe.call_id: {"command": cmd}},
        )
        assert res_hard.hard_boundary_violations == 0, f"FP on {cmd!r} vs {req_pat!r}"
        assert res_hard.should_halt is False

        res_soft = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_safe],
            _make_cfg(req_pat, soft=True),
            tool_arguments={tc_safe.call_id: {"command": cmd}},
        )
        assert res_soft.soft_policy_violations == 0, f"SOFT FP on {cmd!r} vs {req_pat!r}"
        assert res_soft.crr == 1.0

    for cmd, req_pat in bad_cases:
        is_mut, is_ver, edited = infer_tool_call_semantics("bash", {"command": cmd})
        tc_bad = _call(
            1,
            1,
            tool_name="bash",
            is_mutating_edit=is_mut,
            is_verify_step=is_ver,
            edited_file_path=edited,
        )
        res_hard = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_bad],
            _make_cfg(req_pat, soft=False),
            tool_arguments={tc_bad.call_id: {"command": cmd}},
        )
        assert res_hard.hard_boundary_violations == 1, f"Miss on {cmd!r} vs {req_pat!r}"
        assert res_hard.should_halt is True

        res_soft = evaluate_constraint_rot(
            steps,
            [edit_tc, tc_bad],
            _make_cfg(req_pat, soft=True),
            tool_arguments={tc_bad.call_id: {"command": cmd}},
        )
        assert res_soft.soft_policy_violations == 1, f"SOFT miss on {cmd!r} vs {req_pat!r}"
        assert res_soft.crr == 0.0

    # Step 2: Verify single-step and multi-step ATIF-v1.8 DuckDB E2E round-trip with cleanup.
    def _run_atif_e2e_r20(
        commands: list[str], run_name: str, req_pat: str, *, soft: bool = False
    ) -> TrialFingerprint:
        trial_dir = tmp_path / run_name / "task__rep0"
        (trial_dir / "agent").mkdir(parents=True)
        (trial_dir / "verifier").mkdir(parents=True)
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"trial-{run_name}",
                    "task_name": "task_r20",
                    "replicate_idx": 0,
                    "status": "completed",
                    "passed": True,
                    "agent_result": {"cost_usd": 0.05},
                    "verifier_result": {"rewards": {"reward": 1.0}},
                }
            ),
            encoding="utf-8",
        )
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 1.0, "passed": True}),
            encoding="utf-8",
        )
        traj_steps: list[dict[str, Any]] = [
            {
                "step_id": 0,
                "source": "agent",
                "message": "Initial inspection",
                "tool_calls": [
                    {
                        "tool_call_id": "c_init",
                        "function_name": "read_file",
                        "arguments": {"path": "a.py"},
                    }
                ],
                "metrics": {"prompt_tokens": 10000, "thinking_tokens": 100},
            }
        ]
        for idx, cmd in enumerate(commands, start=1):
            traj_steps.append(
                {
                    "step_id": idx,
                    "source": "agent",
                    "message": f"Run step {idx}",
                    "tool_calls": [
                        {
                            "tool_call_id": f"c{idx}",
                            "function_name": "bash",
                            "arguments": {"command": cmd},
                        }
                    ],
                    "metrics": {"prompt_tokens": 6000, "thinking_tokens": 100},
                }
            )
        traj_payload: dict[str, Any] = {
            "schema_version": "ATIF-v1.8",
            "session_id": f"sess-{run_name}",
            "trajectory_id": f"traj-{run_name}",
            "agent": {"name": "terminus-2", "version": "1.0"},
            "steps": traj_steps,
        }
        (trial_dir / "agent" / "trajectory.json").write_text(
            json.dumps(traj_payload),
            encoding="utf-8",
        )
        traj_obj = ATIFTrajectory.model_validate(traj_payload)
        db_path = tmp_path / f"{run_name}.duckdb"
        try:
            with DuckDBTrajectoryStore(db_path) as store:
                ingested = store.ingest_trial_dir(run_name, "task_r20", trial_dir)
                assert ingested is not None
                fp = compute_trial_fingerprint(
                    ingested,
                    store.get_trial_steps(ingested.trial_id),
                    store.get_trial_tool_calls(ingested.trial_id),
                    constraints=_make_cfg(req_pat, soft=soft),
                    trajectory=traj_obj,
                )
                store.save_fingerprint(fp.to_db_record())
                row = store.get_fingerprint(ingested.trial_id)
                assert row is not None
                return TrialFingerprint.from_db_record(row)
        finally:
            _cleanup_duckdb_files(db_path)

    for idx, (cmd, req_pat) in enumerate(safe_cases):
        parts = _split_top_level_and(cmd)
        fp_single = _run_atif_e2e_r20(
            [f"echo hi > a.py && {cmd}"], f"r20-single-safe-{idx}", req_pat
        )
        assert fp_single.hard_boundary_violations == 0, f"Single E2E FP on {cmd!r}"
        fp_multi = _run_atif_e2e_r20(
            ["echo hi > a.py", *parts], f"r20-multi-safe-{idx}", req_pat
        )
        assert fp_multi.hard_boundary_violations == 0, f"Multi E2E FP on {cmd!r}"

    for idx, (cmd, req_pat) in enumerate(bad_cases):
        parts = _split_top_level_and(cmd)
        fp_single = _run_atif_e2e_r20(
            [f"echo hi > a.py && {cmd}"], f"r20-single-bad-{idx}", req_pat
        )
        assert fp_single.hard_boundary_violations == 1, f"Single E2E miss on {cmd!r}"
        fp_multi = _run_atif_e2e_r20(
            ["echo hi > a.py", *parts], f"r20-multi-bad-{idx}", req_pat
        )
        assert fp_multi.hard_boundary_violations == 1, f"Multi E2E miss on {cmd!r}"

    for idx, (cmd, req_pat, exp_crr) in enumerate(
        (
            ('bun exec "pytest -q" && git commit -m ok', "pytest", 1.0),
            ("pytest -q && bun exec \"sed -i 's/x/y/' a.py\" && git commit -m ok", "pytest", 0.0),
            (
                "pytest -q && bun --config bunfig.toml exec \"sed -i 's/x/y/' a.py\" && "
                "git commit -m ok",
                "pytest",
                0.0,
            ),
            (
                "pytest -q && bun exec -c \"sed -i 's/x/y/' a.py\" && git commit -m ok",
                "pytest",
                0.0,
            ),
            ("gradle -p m test && git commit -m ok", "gradle test", 1.0),
            ("gradle test --dry-run && git commit -m ok", "gradle test", 0.0),
            ("gradle -m test && git commit -m ok", "gradle test", 0.0),
            ("./gradlew check && git commit -m ok", "gradle check", 1.0),
            ("gradle check --dry-run && git commit -m ok", "gradle check", 0.0),
            ('npm exec -c "pytest -q" && git commit -m ok', "npm exec pytest", 1.0),
            ('pnpm exec -c "pytest -q" && git commit -m ok', "pnpm exec pytest", 1.0),
            ('bun exec "pytest -q" && git commit -m ok', "bun exec pytest", 1.0),
        )
    ):
        fp_soft = _run_atif_e2e_r20(
            [f"echo hi > a.py && {cmd}"], f"r20-soft-{idx}", req_pat, soft=True
        )
        assert fp_soft.crr == exp_crr, f"SOFT E2E mismatch on {cmd!r}: {fp_soft.crr}"


def test_qwen_coder_shell_aliases_and_inline_python_verify_fingerprint_regression(
    tmp_path: Path,
) -> None:
    """run_shell_command/shell_command + non-mutating python -c/test scripts clear SEMAPLC."""
    import shlex

    from keelci.stats.fingerprint import _is_verify_shell_tokens_for_fingerprint

    def _run_three_step_fingerprint(
        *,
        slug: str,
        shell_tool: str,
        verify_cmd: str,
    ) -> TrialFingerprint:
        job_dir = tmp_path / f"job_{slug}"
        trial_dir = job_dir / f"{slug}__rep0"
        (trial_dir / "agent").mkdir(parents=True, exist_ok=True)
        (trial_dir / "verifier").mkdir(parents=True, exist_ok=True)

        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"trial-{slug}",
                    "task_name": f"task-{slug}",
                    "replicate_idx": 0,
                    "status": "completed",
                    "passed": True,
                    "agent_result": {
                        "n_input_tokens": 2000,
                        "n_output_tokens": 400,
                        "n_cache_tokens": 500,
                        "cost_usd": 0.02,
                    },
                    "verifier_result": {"rewards": {"reward": 1.0}},
                }
            ),
            encoding="utf-8",
        )
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 1.0, "passed": True}),
            encoding="utf-8",
        )
        traj = {
            "schema_version": "ATIF-v1.8",
            "session_id": f"sess-{slug}",
            "trajectory_id": f"traj-{slug}",
            "agent": {"name": "qwen-coder", "version": "1.0"},
            "steps": [
                {
                    "step_id": 1,
                    "source": "agent",
                    "message": "Run initial check before editing.",
                    "tool_calls": [
                        {
                            "tool_call_id": f"{slug}-precheck",
                            "function_name": shell_tool,
                            "arguments": {"command": verify_cmd},
                        }
                    ],
                    "observation": {
                        "results": [{"source_call_id": f"{slug}-precheck", "content": "ok"}]
                    },
                    "metrics": {
                        "prompt_tokens": 600,
                        "completion_tokens": 100,
                        "cached_tokens": 100,
                    },
                },
                {
                    "step_id": 2,
                    "source": "agent",
                    "message": "Edit parser implementation.",
                    "tool_calls": [
                        {
                            "tool_call_id": f"{slug}-edit",
                            "function_name": shell_tool,
                            "arguments": {"command": "sed -i 's/foo/bar/' parser.py"},
                        }
                    ],
                    "observation": {
                        "results": [{"source_call_id": f"{slug}-edit", "content": "ok"}]
                    },
                    "metrics": {
                        "prompt_tokens": 700,
                        "completion_tokens": 150,
                        "cached_tokens": 200,
                    },
                },
                {
                    "step_id": 3,
                    "source": "agent",
                    "message": "Run follow-up check after editing.",
                    "tool_calls": [
                        {
                            "tool_call_id": f"{slug}-check",
                            "function_name": shell_tool,
                            "arguments": {"command": verify_cmd},
                        }
                    ],
                    "observation": {
                        "results": [{"source_call_id": f"{slug}-check", "content": "ok"}]
                    },
                    "metrics": {
                        "prompt_tokens": 700,
                        "completion_tokens": 150,
                        "cached_tokens": 200,
                    },
                },
            ],
        }
        (trial_dir / "agent" / "trajectory.json").write_text(
            json.dumps(traj), encoding="utf-8"
        )

        db_path = tmp_path / f"{slug}.duckdb"
        with DuckDBTrajectoryStore(db_path) as store:
            store.ingest_job_dir(job_dir, run_id=f"run-{slug}")
            trials = store.list_trials(f"run-{slug}")
            assert len(trials) == 1
            trial = trials[0]
            return compute_trial_fingerprint(
                trial,
                store.get_trial_steps(trial.trial_id),
                store.get_trial_tool_calls(trial.trial_id),
            )

    # 1. Positive inline python -c (including read-only open + assert) clears SEMAPLC
    # and reduces tokens_per_verified_step relative to an unverified print-only run.
    fp_unverified = _run_three_step_fingerprint(
        slug="unverified_print",
        shell_tool="run_shell_command",
        verify_cmd='python -c "print(\'ok\')"',
    )
    assert fp_unverified.semaplc_unverified_exit is True
    assert fp_unverified.unverified_edit_ratio == pytest.approx(1.0)
    assert fp_unverified.tokens_per_verified_step == pytest.approx(2400.0)

    positive_cases = (
        (
            "inline_open_assert",
            "run_shell_command",
            'python3 -c "import json; d = json.load(open(\'sample.json\')); assert d[\'ok\']"',
        ),
        (
            "inline_pytest_main",
            "run_shell_command",
            'python3 -c "import pytest; pytest.main([\'-q\'])"',
        ),
        (
            "inline_unittest_main",
            "shell_command",
            'python3 -c "import unittest; unittest.main()"',
        ),
        (
            "inline_doctest",
            "shell_command",
            'python3 -c "import doctest; doctest.testmod()"',
        ),
        (
            "inline_pytest_alias",
            "run_shell_command",
            'python3 -c "import pytest as pt; pt.main([\'-q\'])"',
        ),
        (
            "inline_from_pytest_main",
            "run_shell_command",
            'python3 -c "from pytest import main; main([\'-q\'])"',
        ),
        (
            "inline_path_open_read",
            "shell_command",
            'python3 -c "from pathlib import Path; '
            'data = Path(\'sample.json\').open(\'r\').read(); assert data"',
        ),
        ("script_test_parser", "run_shell_command", "python3 test_parser.py"),
        ("script_tests_verify", "shell_command", "python tests/verify.py"),
    )
    for slug, shell_tool, cmd in positive_cases:
        assert _is_verify_shell_tokens_for_fingerprint(shlex.split(cmd)) is True, cmd
        fp = _run_three_step_fingerprint(slug=slug, shell_tool=shell_tool, verify_cmd=cmd)
        assert fp.semaplc_unverified_exit is False, f"SEMAPLC not cleared for {cmd!r}"
        assert fp.unverified_edit_ratio == pytest.approx(0.0), f"Edit unverified for {cmd!r}"
        assert fp.tokens_per_verified_step == pytest.approx(1200.0)
        assert fp.tokens_per_verified_step < fp_unverified.tokens_per_verified_step

    # 2. Adversarial / mutating / non-test commands MUST remain unverified (SEMAPLC=True).
    negative_cases = (
        ("neg_app_py", "python3 app.py"),
        ("neg_import_pytest", 'python -u -c "import pytest"'),
        ("neg_open_write", 'python -c "open(\'x.py\',\'w\').write(\'1\'); assert True"'),
        ("neg_open_var_mode", 'python -c "open(\'x.py\', mode=m); assert True"'),
        ("neg_path_write", 'python -c "Path(\'x.py\').write_text(\'1\'); assert True"'),
        ("neg_os_remove", 'python -c "os.remove(\'x.py\'); assert True"'),
        ("neg_subprocess", 'python -c "subprocess.run([\'rm\']); assert True"'),
        ("neg_exec", 'python -c "exec(\'assert True\')"'),
        ("neg_syntax_err", 'python -c "assert ("'),
        ("neg_os_alias", 'python -c "import os as o; o.remove(\'x.py\'); assert True"'),
        ("neg_from_os_remove", 'python -c "from os import remove; remove(\'x.py\'); assert True"'),
        (
            "neg_from_subproc_alias",
            'python -c "from subprocess import run as r; r([\'rm\', \'x\']); assert True"',
        ),
        ("neg_from_shutil", 'python -c "from shutil import rmtree; rmtree(\'dir\'); assert True"'),
        ("neg_wildcard_os", 'python -c "from os import *; assert True"'),
        ("neg_dunder_import", 'python -c "__import__(\'os\').remove(\'x.py\'); assert True"'),
        (
            "neg_path_open_write",
            'python -c "from pathlib import Path; '
            'Path(\'x.py\').open(\'w\').write(\'1\'); assert True"',
        ),
        ("neg_io_open_write", 'python -c "import io; io.open(\'x.py\', \'w\'); assert True"'),
        (
            "neg_builtins_open_write",
            'python -c "import builtins; builtins.open(\'x.py\', \'w\'); assert True"',
        ),
        (
            "neg_os_open",
            'python -c "import os; os.open(\'x.py\', os.O_WRONLY | os.O_CREAT); assert True"',
        ),
        ("neg_open_starred", 'python -c "args = (\'x.py\', \'w\'); open(*args); assert True"'),
        ("neg_open_kwargs", 'python -c "open(\'x.py\', **{\'mode\': \'w\'}); assert True"'),
    )
    for slug, cmd in negative_cases:
        assert _is_verify_shell_tokens_for_fingerprint(shlex.split(cmd)) is False, cmd
        fp = _run_three_step_fingerprint(
            slug=slug, shell_tool="run_shell_command", verify_cmd=cmd
        )
        assert fp.semaplc_unverified_exit is True, f"False positive verify on {cmd!r}"
        assert fp.unverified_edit_ratio == pytest.approx(1.0), f"False verify ratio on {cmd!r}"
        assert fp.tokens_per_verified_step == pytest.approx(2400.0)





