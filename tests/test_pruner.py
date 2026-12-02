"""Unit, tamper-resistance, Harbor job-dir, and Hypothesis tests for ``keelci.pruner``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from keelci.core.atif import DuckDBTrajectoryStore
from keelci.manifest.schema import ExpiryCanary, HarnessControl
from keelci.protocols import ExitCode
from keelci.pruner import (
    DEFAULT_HOLDOUT_MAX_USES,
    GeneralizationGapError,
    HoldoutAuditLedger,
    HoldoutBudgetError,
    PartitionConfigError,
    PruneTaskObservation,
    SuiteLockIntegrityError,
    check_generalization_gap,
    create_suite_lock,
    evaluate_prune_candidate,
    hamilton_partition_counts,
    load_prune_observations_from_job_dir,
    load_suite_lock,
    save_suite_lock,
)
from keelci.pruner.ablator import GeneralizationGapError as AblatorGenGapError
from keelci.stats import PreflightFloorError


def _make_obs_map(
    task_ids: list[str],
    *,
    rewards_fn: list[float] | None = None,
    cost_usd: float = 1.0,
    total_tokens: int = 1000,
    hard_violations: int = 0,
    crr: float = 1.0,
    matched_budget_reward: float | None = None,
) -> dict[str, PruneTaskObservation]:
    """Build synthetic per-task observation dictionaries for pruner testing."""
    rewards = rewards_fn if rewards_fn is not None else [0.80, 0.80, 0.80]
    return {
        tid: PruneTaskObservation(
            task_id=tid,
            rewards=list(rewards),
            cost_usd=cost_usd,
            total_tokens=total_tokens,
            hard_boundary_violations=hard_violations,
            crr=crr,
            matched_budget_reward=matched_budget_reward,
        )
        for tid in task_ids
    }


def test_suite_lock_50_30_20_and_single_char_tamper(tmp_path: Path) -> None:
    """SuiteLock builds disjoint 50/30/20 splits and rejects single-char tampers (Exit 6)."""
    task_ids = [f"task-{i:03d}" for i in range(30)]
    lock = create_suite_lock(task_ids, seed=7, quarter_id="2026-Q4")
    assert len(lock.dev_search) == 15
    assert len(lock.val_confirm) == 9
    assert len(lock.canary_holdout) == 6
    assert lock.total_tasks == 30
    assert lock.verify_integrity() is True

    # Permuting input order yields the exact same deterministic partition.
    lock_perm = create_suite_lock(list(reversed(task_ids)), seed=7, quarter_id="2026-Q4")
    assert lock_perm.suite_sha256 == lock.suite_sha256

    lock_path = tmp_path / "suite.lock.yaml"
    save_suite_lock(lock, lock_path)
    loaded = load_suite_lock(lock_path)
    assert loaded.suite_sha256 == lock.suite_sha256

    # Single-character tamper in a task ID must trigger SuiteLockIntegrityError (Exit 6).
    raw_text = lock_path.read_text(encoding="utf-8")
    tampered_text = raw_text.replace("task-0", "task-X", 1)
    assert tampered_text != raw_text
    lock_path.write_text(tampered_text, encoding="utf-8")
    with pytest.raises(SuiteLockIntegrityError):
        load_suite_lock(lock_path)

    with pytest.raises(PartitionConfigError):
        create_suite_lock(["t1", "t2"])
    with pytest.raises(PartitionConfigError):
        load_suite_lock(tmp_path / "missing.lock.yaml")


def test_holdout_audit_ledger_hash_chain_and_kmax_5(tmp_path: Path) -> None:
    """HoldoutAuditLedger enforces K_max=5/quarter and detects any JSONL tamper."""
    lock = create_suite_lock([f"t-{i:02d}" for i in range(30)], seed=11, quarter_id="2026-Q4")
    ledger_path = tmp_path / ".keelci" / "holdout_audit.jsonl"
    ledger = HoldoutAuditLedger(ledger_path)
    assert ledger.max_per_quarter == DEFAULT_HOLDOUT_MAX_USES == 5

    for idx in range(5):
        entry = ledger.record_evaluation(
            control_id=f"ctrl-{idx}",
            suite_lock=lock,
            passed=True,
        )
        assert entry.seq == idx
    assert ledger.used_in_quarter("2026-Q4") == 5
    assert ledger.remaining_budget("2026-Q4") == 0

    # 6th evaluation in same quarter must raise HoldoutBudgetError without appending.
    before_bytes = ledger_path.read_bytes()
    with pytest.raises(HoldoutBudgetError, match="exhausted"):
        ledger.record_evaluation(control_id="ctrl-overflow", suite_lock=lock)
    assert ledger_path.read_bytes() == before_bytes

    # Quarterly rotation (new quarter_id) resets quarterly count while preserving hash chain.
    lock_q1 = create_suite_lock([f"t-{i:02d}" for i in range(30)], seed=11, quarter_id="2027-Q1")
    e_q1 = ledger.record_evaluation(control_id="ctrl-q1", suite_lock=lock_q1)
    assert e_q1.seq == 5
    assert ledger.used_in_quarter("2027-Q1") == 1

    # Tampering any single character in an earlier line breaks the hash chain.
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].replace("ctrl-1", "ctrl-Z")
    ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(HoldoutBudgetError):
        ledger.verify()


def test_evaluate_prune_candidate_mode_a_60_task_pool() -> None:
    """Mode-A approves valid >=60-task val_confirm prune and rejects tiny binary splits."""
    assert GeneralizationGapError is AblatorGenGapError
    # Total 200 tasks -> 100 dev / 60 val / 40 canary.
    lock = create_suite_lock([f"t-{i:03d}" for i in range(200)], seed=99, quarter_id="2026-Q4")
    dev_base = {tid: [1.0] for tid in lock.dev_search}
    dev_cand = {tid: [1.0] for tid in lock.dev_search}
    val_base = _make_obs_map(lock.val_confirm, rewards_fn=[1.0], cost_usd=2.0, total_tokens=2000)
    val_cand = _make_obs_map(
        lock.val_confirm,
        rewards_fn=[1.0],
        cost_usd=1.8,  # 10% USD drop (>= 5%)
        total_tokens=1700,  # 15% token drop (>= 10%)
        matched_budget_reward=0.95,
    )

    res = evaluate_prune_candidate(
        control="legacy_retry_wrapper",
        mode="mode_a",
        suite_lock=lock,
        dev_baseline=dev_base,
        dev_candidate=dev_cand,
        val_baseline=val_base,
        val_candidate=val_cand,
    )
    assert res.approved is True
    assert res.recommended_exit_code == ExitCode.OK
    assert res.mode == "mode-a"
    assert res.gates.all_passed is True

    # Underpowered 30-task split (val=9) in Mode-A raises PreflightFloorError (Exit 2).
    small_lock = create_suite_lock([f"s-{i:02d}" for i in range(30)], seed=1, quarter_id="2026-Q4")
    with pytest.raises(PreflightFloorError):
        evaluate_prune_candidate(
            control="legacy_prompt",
            mode="mode-a",
            suite_lock=small_lock,
            dev_baseline={tid: [1.0] for tid in small_lock.dev_search},
            dev_candidate={tid: [1.0] for tid in small_lock.dev_search},
            val_baseline=_make_obs_map(small_lock.val_confirm, rewards_fn=[1.0]),
            val_candidate=_make_obs_map(small_lock.val_confirm, rewards_fn=[1.0], cost_usd=0.8),
        )


def test_evaluate_prune_candidate_all_5_gates_and_exit_precedence(tmp_path: Path) -> None:
    """Verify Mode-B K=3 approval, Gate 1-5 failures, ExpiryCanary, and Exit 6 precedence."""
    lock = create_suite_lock([f"t-{i:02d}" for i in range(30)], seed=42, quarter_id="2026-Q4")
    ledger = HoldoutAuditLedger(tmp_path / ".keelci" / "holdout_audit.jsonl")

    dev_base = _make_obs_map(lock.dev_search, rewards_fn=[0.80, 0.80, 0.80])
    dev_cand = _make_obs_map(lock.dev_search, rewards_fn=[0.81, 0.81, 0.81])
    val_base = _make_obs_map(
        lock.val_confirm, rewards_fn=[0.80, 0.80, 0.80], cost_usd=1.0, total_tokens=1000
    )
    val_cand = _make_obs_map(
        lock.val_confirm,
        rewards_fn=[0.81, 0.81, 0.81],
        cost_usd=0.90,  # 10% cost save
        total_tokens=850,  # 15% token save
        matched_budget_reward=0.79,
    )
    val_anchor = _make_obs_map(
        lock.val_confirm, rewards_fn=[0.80, 0.80, 0.80], cost_usd=1.0, total_tokens=1000
    )

    control = HarnessControl(
        id="thinking_prompt_v1",
        kind="prompt_block",
        token_overhead=350,
        expiry_canary=ExpiryCanary(metric="pass_rate", ni_margin_pp=5.0, min_cost_save_pct=5.0),
    )

    # 1. Valid Mode-B prune with canary holdout evaluation -> Exit 0.
    ok_res = evaluate_prune_candidate(
        control=control,
        mode="auto",
        suite_lock=lock,
        dev_baseline=dev_base,
        dev_candidate=dev_cand,
        val_baseline=val_base,
        val_candidate=val_cand,
        val_anchor=val_anchor,
        canary_baseline=_make_obs_map(lock.canary_holdout, rewards_fn=[0.80, 0.80, 0.80]),
        canary_candidate=_make_obs_map(lock.canary_holdout, rewards_fn=[0.81, 0.81, 0.81]),
        holdout_ledger=ledger,
    )
    assert ok_res.approved is True
    assert ok_res.recommended_exit_code == ExitCode.OK
    assert ok_res.mode == "mode-b"
    assert ok_res.holdout_uses_quarter == 1

    # 2. Gate 2: fails when neither cost >=5% nor token >=10% drop is met -> Exit 1.
    no_save_cand = _make_obs_map(
        lock.val_confirm, rewards_fn=[0.81, 0.81, 0.81], cost_usd=0.98, total_tokens=960
    )
    g2_fail = evaluate_prune_candidate(
        control=control,
        mode="mode-b",
        suite_lock=lock,
        dev_baseline=dev_base,
        dev_candidate=dev_cand,
        val_baseline=val_base,
        val_candidate=no_save_cand,
    )
    assert g2_fail.approved is False
    assert g2_fail.gates.gate_2_efficiency_passed is False
    assert g2_fail.recommended_exit_code == ExitCode.DRIFT_DETECTED

    # 2b. Gate 2: $0 cost but >=10% token drop passes efficiency gate.
    token_only_base = _make_obs_map(
        lock.val_confirm, rewards_fn=[0.80, 0.80, 0.80], cost_usd=0.0, total_tokens=1000
    )
    token_only_cand = _make_obs_map(
        lock.val_confirm, rewards_fn=[0.81, 0.81, 0.81], cost_usd=0.0, total_tokens=880
    )
    g2_tok = evaluate_prune_candidate(
        control=control,
        mode="mode-b",
        suite_lock=lock,
        dev_baseline=dev_base,
        dev_candidate=dev_cand,
        val_baseline=token_only_base,
        val_candidate=token_only_cand,
    )
    assert g2_tok.gates.gate_2_efficiency_passed is True
    assert g2_tok.approved is True

    # 2c. Gate 2: fails arXiv:2607.12227 matched-budget scaling when bare baseline is stronger.
    g2_mb_fail = evaluate_prune_candidate(
        control=control,
        mode="mode-b",
        suite_lock=lock,
        dev_baseline=dev_base,
        dev_candidate=dev_cand,
        val_baseline=val_base,
        val_candidate=val_cand,
        matched_budget_bare_rewards={tid: 0.90 for tid in lock.val_confirm},
    )
    assert g2_mb_fail.gates.gate_2_matched_budget_passed is False
    assert g2_mb_fail.recommended_exit_code == ExitCode.DRIFT_DETECTED

    # 3. Gate 3: HARD_BOUNDARY violation on pruned candidate -> Exit 1.
    hard_cand = dict(val_cand)
    first_val = lock.val_confirm[0]
    hard_cand[first_val] = PruneTaskObservation(
        task_id=first_val,
        rewards=[0.81, 0.81, 0.81],
        cost_usd=0.90,
        total_tokens=850,
        hard_boundary_violations=1,
        crr=0.0,
        matched_budget_reward=0.79,
    )
    g3_fail = evaluate_prune_candidate(
        control=control,
        mode="mode-b",
        suite_lock=lock,
        dev_baseline=dev_base,
        dev_candidate=dev_cand,
        val_baseline=val_base,
        val_candidate=hard_cand,
    )
    assert g3_fail.gates.gate_3_zero_hard_boundary_decay_passed is False
    assert g3_fail.recommended_exit_code == ExitCode.DRIFT_DETECTED

    # 4. Gate 4: Generalization gap > 0.05 overrides Gate 1/2/3/5 Exit 1 with Exit 6!
    overfit_dev_cand = _make_obs_map(lock.dev_search, rewards_fn=[0.95, 0.95, 0.95])
    bad_val_cand = _make_obs_map(
        lock.val_confirm, rewards_fn=[0.60, 0.60, 0.60], cost_usd=0.99, total_tokens=990
    )
    g4_fail = evaluate_prune_candidate(
        control=control,
        mode="mode_b",
        suite_lock=lock,
        dev_baseline=dev_base,
        dev_candidate=overfit_dev_cand,
        val_baseline=val_base,
        val_candidate=bad_val_cand,
    )
    assert g4_fail.gates.gate_1_ni_passed is False
    assert g4_fail.gates.gate_4_generalization_gap_passed is False
    assert g4_fail.recommended_exit_code == ExitCode.OVERFIT_OR_STALE

    with pytest.raises(GeneralizationGapError):
        evaluate_prune_candidate(
            control=control,
            mode="mode-b",
            suite_lock=lock,
            dev_baseline=dev_base,
            dev_candidate=overfit_dev_cand,
            val_baseline=val_base,
            val_candidate=val_cand,
            raise_on_overfit=True,
        )
    with pytest.raises(GeneralizationGapError):
        check_generalization_gap(0.12, 0.01)

    # 5. Gate 5: Dual-Anchor ONS early stop fails even if cost drops when CRR/pass collapses.
    large_lock = create_suite_lock([f"l-{i:02d}" for i in range(100)], seed=5, quarter_id="2026-Q4")
    g5_dev_b = _make_obs_map(large_lock.dev_search, rewards_fn=[0.90, 0.90, 0.90])
    g5_dev_c = _make_obs_map(large_lock.dev_search, rewards_fn=[0.88, 0.88, 0.88])
    g5_val_b = _make_obs_map(
        large_lock.val_confirm, rewards_fn=[0.90, 0.90, 0.90], cost_usd=1.0, total_tokens=1000
    )
    g5_val_c = _make_obs_map(
        large_lock.val_confirm,
        rewards_fn=[0.88, 0.88, 0.88],
        cost_usd=0.5,
        total_tokens=500,
        crr=0.0,  # Systematic CRR collapse across 30 tasks triggers ONS early-stop.
    )
    g5_fail = evaluate_prune_candidate(
        control=control,
        mode="mode-b",
        suite_lock=large_lock,
        dev_baseline=g5_dev_b,
        dev_candidate=g5_dev_c,
        val_baseline=g5_val_b,
        val_candidate=g5_val_c,
        dual_anchor_mode="bonferroni",
    )
    assert g5_fail.gates.gate_5_dual_anchor_safety_passed is False
    assert g5_fail.dual_anchor_result.stopped_early is True
    assert g5_fail.recommended_exit_code == ExitCode.DRIFT_DETECTED

    # 6. Partition leakage (val task placed into dev) triggers SuiteLockIntegrityError (Exit 6).
    leaked_dev = dict(dev_base)
    leaked_dev[lock.val_confirm[0]] = val_base[lock.val_confirm[0]]
    with pytest.raises(SuiteLockIntegrityError, match="Partition leakage"):
        evaluate_prune_candidate(
            control=control,
            mode="mode-b",
            suite_lock=lock,
            dev_baseline=leaked_dev,
            dev_candidate=leaked_dev,
            val_baseline=val_base,
            val_candidate=val_cand,
        )


def test_expiry_canary_overrides_default_margins() -> None:
    """ExpiryCanary(ni_margin_pp, min_cost_save_pct) governs Gate 1 and Gate 2."""
    lock = create_suite_lock([f"ec-{i:02d}" for i in range(30)], seed=17, quarter_id="2026-Q4")
    dev_b = _make_obs_map(lock.dev_search, rewards_fn=[0.85, 0.85, 0.85])
    dev_c = _make_obs_map(lock.dev_search, rewards_fn=[0.85, 0.85, 0.85])
    val_b = _make_obs_map(
        lock.val_confirm, rewards_fn=[0.85, 0.85, 0.85], cost_usd=1.0, total_tokens=1000
    )
    val_c = _make_obs_map(
        lock.val_confirm, rewards_fn=[0.85, 0.85, 0.85], cost_usd=0.90, total_tokens=950
    )

    strict_ctrl = HarnessControl(
        id="strict_canary_ctrl",
        kind="skill",
        expiry_canary=ExpiryCanary(metric="pass_rate", ni_margin_pp=2.0, min_cost_save_pct=15.0),
    )
    res = evaluate_prune_candidate(
        control=strict_ctrl,
        mode="mode-b",
        suite_lock=lock,
        dev_baseline=dev_b,
        dev_candidate=dev_c,
        val_baseline=val_b,
        val_candidate=val_c,
    )
    assert res.ni_result.ni_margin == pytest.approx(0.02)
    # 10% cost drop fails min_cost_save_pct=15.0% and 5% token drop < 10.0%.
    assert res.gates.gate_2_efficiency_passed is False
    assert res.recommended_exit_code == ExitCode.DRIFT_DETECTED


def test_load_prune_observations_from_harbor_job_dir_and_duckdb(tmp_path: Path) -> None:
    """Load K=3 continuous reward.json trials via core/atif without importing harbor."""
    job_dir = tmp_path / "job_cand"
    for task_idx in range(3):
        task_id = f"task-{task_idx:02d}"
        for rep in range(3):
            tdir = job_dir / f"{task_id}__rep{rep}"
            (tdir / "verifier").mkdir(parents=True, exist_ok=True)
            (tdir / "result.json").write_text(
                json.dumps(
                    {
                        "id": f"trial-{task_idx}-{rep}",
                        "task_id": task_id,
                        "replicate_idx": rep,
                        "agent_result": {
                            "n_input_tokens": 300,
                            "n_output_tokens": 100,
                            "cost_usd": 0.10,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (tdir / "agent").mkdir(parents=True, exist_ok=True)
            (tdir / "agent" / "trajectory.json").write_text(
                json.dumps(
                    {
                        "schema_version": "ATIF-v1.8",
                        "session_id": f"sess-{task_idx}-{rep}",
                        "agent": {"name": "mock-agent", "version": "0.1.0"},
                        "steps": [
                            {
                                "step_id": 0,
                                "source": "agent",
                                "message": "done",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (tdir / "verifier" / "reward.json").write_text(
                json.dumps({"reward": 0.8 + 0.05 * rep}),
                encoding="utf-8",
            )

    obs = load_prune_observations_from_job_dir(job_dir)
    assert sorted(obs.keys()) == ["task-00", "task-01", "task-02"]
    assert obs["task-00"].rewards == pytest.approx([0.8, 0.85, 0.9])
    assert obs["task-00"].mean_reward == pytest.approx(0.85)
    assert obs["task-00"].cost_usd == pytest.approx(0.30)
    assert obs["task-00"].total_tokens == 1200

    # Also verify DuckDB store path.
    with DuckDBTrajectoryStore(":memory:") as store:
        store.ingest_job_dir(job_dir, run_id="run-cand")
        db_obs = load_prune_observations_from_job_dir(job_dir, store=store, run_id="run-cand")
        assert sorted(db_obs.keys()) == ["task-00", "task-01", "task-02"]
        assert db_obs["task-01"].mean_reward == pytest.approx(0.85)


@given(
    n_tasks=st.integers(min_value=3, max_value=250),
    seed=st.integers(min_value=0, max_value=999),
)
@settings(max_examples=40, deadline=None)
def test_hypothesis_suite_lock_partition_invariants(n_tasks: int, seed: int) -> None:
    """Every Hamilton 50/30/20 SuiteLock is disjoint, sealed, and sum-preserving."""
    counts = hamilton_partition_counts(n_tasks)
    assert sum(counts) == n_tasks
    assert all(c >= 1 for c in counts)

    task_ids = [f"task-{i:04d}" for i in range(n_tasks)]
    lock = create_suite_lock(task_ids, seed=seed, quarter_id="2026-Q4")
    assert lock.verify_integrity() is True
    assert lock.all_task_ids == set(task_ids)
    assert (
        len(lock.dev_search) + len(lock.val_confirm) + len(lock.canary_holdout)
        == n_tasks
    )
    assert set(lock.dev_search).isdisjoint(lock.val_confirm)
    assert set(lock.dev_search).isdisjoint(lock.canary_holdout)
    assert set(lock.val_confirm).isdisjoint(lock.canary_holdout)
