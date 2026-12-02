"""Tier 1 Sprint 3 E2E happy-path tests for F1.1-F1.5 (Harbor) and F2.1-F2.4 (Stats).

Opaque-box isolation rules:
- Zero top-level ``keelci.*`` imports (all deferred inside test/helper functions).
- Zero private ``_`` imports from ``keelci.*``.
- PEP 604 unions (``X | Y``) and line length <= 100.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import json
import math
import random
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from .conftest import (
    REPO_ROOT,
    FakeCellRunner,
    FakeRegradeRunner,
    lookup_phi,
    write_harbor_026_trial_dir,
    write_two_harness_locks,
)

# ---------------------------------------------------------------------------
# Deferred Runtime Helpers (No top-level keelci.* imports)
# ---------------------------------------------------------------------------


def _call_isolate_scorer_drift(
    *,
    job_dir: Path,
    baseline_rewards: Mapping[str, float] | None = None,
    runner: Any = None,
    verifier_override: Path | None = None,
    tolerance: float | None = None,
) -> Any:
    """Invoke ``isolate_scorer_drift`` matching its landed parameter signature."""
    from keelci.harbor.regrade_bridge import isolate_scorer_drift

    sig = inspect.signature(isolate_scorer_drift)
    kwargs: dict[str, Any] = {}
    for param_name in sig.parameters:
        if param_name in ("job_dir", "baseline_job_dir"):
            kwargs[param_name] = job_dir
        elif param_name in ("baseline_rewards", "baseline_outcomes", "archived_rewards"):
            if baseline_rewards is not None:
                kwargs[param_name] = dict(baseline_rewards)
        elif param_name in ("runner", "regrade_runner"):
            if runner is not None:
                kwargs[param_name] = runner
        elif param_name == "verifier_override":
            kwargs[param_name] = verifier_override
        elif param_name in ("tolerance", "tol", "atol") and tolerance is not None:
            kwargs[param_name] = tolerance
    return isolate_scorer_drift(**kwargs)


def _run_scheduler(
    *,
    changed_axes: Sequence[str],
    lock_diff: Any,
    task_ids: Sequence[str],
    baseline_outcomes: Mapping[str, float],
    candidate_outcomes: Mapping[str, float],
    runner: FakeCellRunner,
    total_tasks: int | None = None,
) -> Any:
    """Invoke ``harbor.scheduler`` entrypoint using its landed signature."""
    from keelci.harbor import scheduler as sched_mod

    for fn_name in (
        "run_counterfactual_schedule",
        "schedule_counterfactual_cells",
        "schedule_counterfactuals",
    ):
        fn = getattr(sched_mod, fn_name, None)
        if callable(fn):
            sig = inspect.signature(fn)
            kwargs: dict[str, Any] = {}
            for pname in sig.parameters:
                if pname == "lock_diff":
                    kwargs[pname] = lock_diff
                elif pname in ("changed_axes", "axes"):
                    kwargs[pname] = list(changed_axes)
                elif pname in ("task_ids", "discordant_tasks", "tasks"):
                    kwargs[pname] = list(task_ids)
                elif pname in ("baseline_outcomes", "baseline_rewards", "baseline"):
                    kwargs[pname] = dict(baseline_outcomes)
                elif pname in ("candidate_outcomes", "candidate_rewards", "candidate"):
                    kwargs[pname] = dict(candidate_outcomes)
                elif pname in ("runner", "cell_runner"):
                    kwargs[pname] = runner
                elif pname in ("total_tasks", "n_total") and total_tasks is not None:
                    kwargs[pname] = total_tasks
            return fn(**kwargs)

    scheduler_cls = getattr(sched_mod, "CounterfactualScheduler", None)
    if scheduler_cls is not None:
        inst = scheduler_cls()
        meth = getattr(inst, "schedule_and_run", None)
        if callable(meth):
            return meth(
                lock_diff=lock_diff,
                task_ids=list(task_ids),
                cell_runner=runner,
                baseline_outcomes=dict(baseline_outcomes),
                candidate_outcomes=dict(candidate_outcomes),
                total_tasks=total_tasks,
            )

    raise AssertionError("No supported scheduler entrypoint found in keelci.harbor.scheduler")


def _extract_cell_matrix(sched_result: Any) -> dict[str, dict[str, float]]:
    """Extract cell_mask -> {task_id -> float} or task_id -> {cell_mask -> float} matrix."""
    for attr in ("cell_outcomes", "outcomes", "matrix", "cell_results"):
        val = getattr(sched_result, attr, None)
        if isinstance(val, Mapping):
            return {str(k): {str(ik): float(iv) for ik, iv in v.items()} for k, v in val.items()}
    for attr in ("cell_outcomes_by_task", "outcomes_by_task", "task_outcomes"):
        val = getattr(sched_result, attr, None)
        if isinstance(val, Mapping):
            by_cell: dict[str, dict[str, float]] = {}
            for tid, mask_map in val.items():
                for mask, score in mask_map.items():
                    by_cell.setdefault(str(mask), {})[str(tid)] = float(score)
            return by_cell
    raise AssertionError(f"Could not find outcome matrix on {sched_result!r}")


def _reference_shapley_taylor_order2(
    cell_means: Mapping[str, float],
    axes: Sequence[str],
) -> dict[frozenset[str], float]:
    """Exact Sundararajan et al. (2020) 2nd-order Shapley-Taylor reference formula."""
    n = len(axes)
    if n == 1:
        return {frozenset([axes[0]]): cell_means["1"] - cell_means["0"]}

    def _mask(subset_idx: set[int]) -> str:
        return "".join("1" if idx in subset_idx else "0" for idx in range(n))

    empty_val = cell_means[_mask(set())]
    out: dict[frozenset[str], float] = {}
    for i in range(n):
        out[frozenset([axes[i]])] = cell_means[_mask({i})] - empty_val

    for i in range(n):
        for j in range(i + 1, n):
            others = [k for k in range(n) if k not in (i, j)]
            total = 0.0
            for bits in range(1 << len(others)):
                t_set = {others[bit] for bit in range(len(others)) if bits & (1 << bit)}
                weight = (2.0 / n) / math.comb(n - 1, len(t_set))
                delta = (
                    cell_means[_mask(t_set | {i, j})]
                    - cell_means[_mask(t_set | {i})]
                    - cell_means[_mask(t_set | {j})]
                    + cell_means[_mask(t_set)]
                )
                total += weight * delta
            out[frozenset([axes[i], axes[j]])] = total
    return out


def _sha256_tree(root: Path) -> dict[str, str]:
    """Snapshot relative path -> sha256 digest of all files under ``root``."""
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _patch_mock_regrade_subprocess(
    monkeypatch: pytest.MonkeyPatch,
    rewards: Mapping[str, float],
    captured_cmds: list[list[str]],
) -> None:
    """Mock ``shutil.which`` & ``subprocess.run`` for ``HarborRegradeRunner`` tests."""
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "/usr/bin/harbor" if "harbor" in name else None,
    )

    def _fake_run(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd_list = [str(part) for part in cmd]
        captured_cmds.append(cmd_list)
        for token in cmd_list:
            cand_path = Path(token)
            if cand_path.is_dir():
                for trial_dir in cand_path.iterdir():
                    if not trial_dir.is_dir():
                        continue
                    res_file = trial_dir / "result.json"
                    if not res_file.is_file():
                        continue
                    res_data = json.loads(res_file.read_text(encoding="utf-8"))
                    tid = str(res_data.get("task_id", ""))
                    if tid in rewards:
                        new_r = float(rewards[tid])
                        res_data["verifier_result"] = {"rewards": {"reward": new_r}}
                        res_data["passed"] = new_r >= 0.5
                        res_file.write_text(json.dumps(res_data), encoding="utf-8")
                        reward_file = trial_dir / "verifier" / "reward.json"
                        if reward_file.is_file():
                            reward_file.write_text(
                                json.dumps({"reward": new_r}), encoding="utf-8"
                            )
        return subprocess.CompletedProcess(
            args=cmd_list,
            returncode=0,
            stdout=json.dumps({"rewards": dict(rewards)}),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)


# ---------------------------------------------------------------------------
# F1.1: $0 Regrade Runner (harbor/regrade_bridge.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f1_1_01_harbor_regrade_runner_satisfies_protocol() -> None:
    """T1-F1.1-01: HarborRegradeRunner implements RegradeRunnerProtocol at runtime."""
    from keelci.harbor.regrade_bridge import HarborRegradeRunner
    from keelci.protocols import RegradeRunnerProtocol

    runner = HarborRegradeRunner()
    assert isinstance(runner, RegradeRunnerProtocol)
    assert callable(runner.regrade_job)


def test_t1_f1_1_02_regrade_bridge_zero_static_harbor_imports() -> None:
    """T1-F1.1-02: regrade_bridge.py contains zero static import harbor statements."""
    bridge_path = REPO_ROOT / "src" / "keelci" / "harbor" / "regrade_bridge.py"
    assert bridge_path.is_file(), f"Missing {bridge_path}"
    tree = ast.parse(bridge_path.read_text(encoding="utf-8"), filename=str(bridge_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "harbor" and not alias.name.startswith("harbor.")
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module != "harbor" and not node.module.startswith("harbor.")

    importlib.import_module("keelci.harbor.regrade_bridge")
    assert "harbor" not in sys.modules


def test_t1_f1_1_03_lazy_mock_regrade_returns_task_rewards_at_zero_spend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T1-F1.1-03: HarborRegradeRunner returns task_id -> reward at $0 AI spend."""
    from keelci.harbor.regrade_bridge import HarborRegradeRunner

    job_dir = tmp_path / "base_job"
    write_harbor_026_trial_dir(job_dir, "t-01", trial_id="tr-01", task_id="task-01", reward=1.0)
    write_harbor_026_trial_dir(job_dir, "t-02", trial_id="tr-02", task_id="task-02", reward=1.0)

    expected = {"task-01": 0.0, "task-02": 1.0}
    captured_cmds: list[list[str]] = []
    _patch_mock_regrade_subprocess(monkeypatch, expected, captured_cmds)

    runner = HarborRegradeRunner()
    rewards = runner.regrade_job(job_dir)
    assert dict(rewards) == pytest.approx(expected)
    assert captured_cmds, "Expected lazy subprocess invocation of harbor job regrade"

    result = _call_isolate_scorer_drift(
        job_dir=job_dir,
        baseline_rewards={"task-01": 1.0, "task-02": 1.0},
        runner=runner,
    )
    assert result.ai_spend_usd == 0.0


def test_t1_f1_1_04_regrade_runner_handles_verifier_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T1-F1.1-04: Both FakeRegradeRunner and HarborRegradeRunner forward verifier_override."""
    from keelci.harbor.regrade_bridge import HarborRegradeRunner

    job_dir = tmp_path / "job_override"
    write_harbor_026_trial_dir(job_dir, "t-01", trial_id="tr-01", task_id="task-01", reward=1.0)
    override_dir = tmp_path / "candidate_verifier"
    override_dir.mkdir()
    (override_dir / "test_outputs.py").write_text("assert False\n", encoding="utf-8")

    fake_runner = FakeRegradeRunner(rewards={"task-01": 0.0})
    assert fake_runner.regrade_job(job_dir, verifier_override=override_dir) == {"task-01": 0.0}
    assert fake_runner.calls == [(job_dir, override_dir)]

    captured_cmds: list[list[str]] = []
    _patch_mock_regrade_subprocess(monkeypatch, {"task-01": 0.0}, captured_cmds)
    real_runner = HarborRegradeRunner()
    rewards = real_runner.regrade_job(job_dir, verifier_override=override_dir)
    assert rewards["task-01"] == pytest.approx(0.0)
    assert any(str(override_dir) in token for cmd in captured_cmds for token in cmd)


def test_t1_f1_1_05_regrade_preserves_harbor_026_trial_files_non_mutatingly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T1-F1.1-05: Regrading never mutates original Harbor 0.26.0 trial files on disk."""
    from keelci.harbor.regrade_bridge import HarborRegradeRunner

    job_dir = tmp_path / "archived_026_job"
    write_harbor_026_trial_dir(
        job_dir,
        "t-01",
        trial_id="tr-01",
        task_id="task-01",
        reward=1.0,
        harbor_026_extras=True,
    )
    write_harbor_026_trial_dir(
        job_dir,
        "t-02",
        trial_id="tr-02",
        task_id="task-02",
        reward=1.0,
        harbor_026_extras=True,
    )
    before_hashes = _sha256_tree(job_dir)

    captured_cmds: list[list[str]] = []
    _patch_mock_regrade_subprocess(monkeypatch, {"task-01": 0.0, "task-02": 1.0}, captured_cmds)
    runner = HarborRegradeRunner()
    res = _call_isolate_scorer_drift(
        job_dir=job_dir,
        baseline_rewards={"task-01": 1.0, "task-02": 1.0},
        runner=runner,
    )

    after_hashes = _sha256_tree(job_dir)
    assert after_hashes == before_hashes
    assert res.ai_spend_usd == 0.0


# ---------------------------------------------------------------------------
# F1.2: Scorer Drift Isolation (harbor/regrade_bridge.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f1_2_01_isolate_scorer_drift_detects_reward_flip_exit3_zero_spend(
    tmp_path: Path,
) -> None:
    """T1-F1.2-01: Reward flip 1.0 -> 0.0 yields SCORER_DRIFT / Exit 3 at $0 AI spend."""
    from keelci.protocols import ExitCode

    job_dir = tmp_path / "job_flip"
    job_dir.mkdir()
    runner = FakeRegradeRunner(rewards={"task-01": 0.0, "task-02": 1.0})

    result = _call_isolate_scorer_drift(
        job_dir=job_dir,
        baseline_rewards={"task-01": 1.0, "task-02": 1.0},
        runner=runner,
    )
    assert result.status == "SCORER_DRIFT"
    assert int(result.recommended_exit_code) == int(ExitCode.CONTRACT_MISMATCH)
    assert result.ai_spend_usd == 0.0


def test_t1_f1_2_02_isolate_scorer_drift_no_drift_exit0_when_rewards_match(
    tmp_path: Path,
) -> None:
    """T1-F1.2-02: Matching baseline and regraded rewards yield NO_SCORER_DRIFT / Exit 0."""
    from keelci.protocols import ExitCode

    job_dir = tmp_path / "job_match"
    job_dir.mkdir()
    baseline = {"task-01": 1.0, "task-02": 0.0, "task-03": 0.75}
    runner = FakeRegradeRunner(rewards=baseline)

    result = _call_isolate_scorer_drift(
        job_dir=job_dir,
        baseline_rewards=baseline,
        runner=runner,
    )
    assert result.status == "NO_SCORER_DRIFT"
    assert int(result.recommended_exit_code) == int(ExitCode.OK)
    assert result.shifted_tasks == []
    assert result.ai_spend_usd == 0.0


def test_t1_f1_2_03_isolate_scorer_drift_populates_shifted_tasks_and_deltas(
    tmp_path: Path,
) -> None:
    """T1-F1.2-03: Shifted tasks and signed reward_deltas (regraded - base) are populated."""
    job_dir = tmp_path / "job_deltas"
    job_dir.mkdir()
    baseline = {"task-01": 1.0, "task-02": 0.5, "task-03": 0.0}
    regraded = {"task-01": 0.0, "task-02": 0.75, "task-03": 0.0}

    result = _call_isolate_scorer_drift(
        job_dir=job_dir,
        baseline_rewards=baseline,
        runner=FakeRegradeRunner(rewards=regraded),
    )
    assert set(result.shifted_tasks) == {"task-01", "task-02"}
    assert result.reward_deltas["task-01"] == pytest.approx(-1.0)
    assert result.reward_deltas["task-02"] == pytest.approx(0.25)
    assert result.reward_deltas.get("task-03", 0.0) == pytest.approx(0.0)


def test_t1_f1_2_04_isolate_scorer_drift_works_with_fake_regrade_runner(
    tmp_path: Path,
) -> None:
    """T1-F1.2-04: isolate_scorer_drift integrates cleanly with FakeRegradeRunner protocol."""
    from keelci.protocols import ExitCode, RegradeRunnerProtocol

    job_dir = tmp_path / "job_proto"
    override_dir = tmp_path / "override"
    job_dir.mkdir()
    override_dir.mkdir()
    runner = FakeRegradeRunner(rewards={"t1": 0.0, "t2": 1.0})
    assert isinstance(runner, RegradeRunnerProtocol)

    result = _call_isolate_scorer_drift(
        job_dir=job_dir,
        baseline_rewards={"t1": 1.0, "t2": 1.0},
        runner=runner,
        verifier_override=override_dir,
    )
    assert runner.calls == [(job_dir, override_dir)]
    assert result.status == "SCORER_DRIFT"
    assert int(result.recommended_exit_code) == int(ExitCode.CONTRACT_MISMATCH)


def test_t1_f1_2_05_isolate_scorer_drift_from_archived_harbor_026_job_dir(
    tmp_path: Path,
) -> None:
    """T1-F1.2-05: isolate_scorer_drift reads archived Harbor 0.26.0 job dirs directly."""
    from keelci.protocols import ExitCode

    job_dir = tmp_path / "harbor_026_archived"
    write_harbor_026_trial_dir(
        job_dir, "tr-1", trial_id="tr-1", task_id="task-01", reward=1.0, harbor_026_extras=True
    )
    write_harbor_026_trial_dir(
        job_dir, "tr-2", trial_id="tr-2", task_id="task-02", reward=0.0, harbor_026_extras=True
    )
    write_harbor_026_trial_dir(
        job_dir, "tr-3", trial_id="tr-3", task_id="task-03", reward=1.0, harbor_026_extras=True
    )

    runner = FakeRegradeRunner(rewards={"task-01": 0.0, "task-02": 0.0, "task-03": 1.0})
    result = _call_isolate_scorer_drift(job_dir=job_dir, runner=runner)
    assert result.status == "SCORER_DRIFT"
    assert int(result.recommended_exit_code) == int(ExitCode.CONTRACT_MISMATCH)
    assert result.shifted_tasks == ["task-01"]
    assert result.reward_deltas["task-01"] == pytest.approx(-1.0)
    assert result.ai_spend_usd == 0.0


# ---------------------------------------------------------------------------
# F1.3: Counterfactual Cell Generation & Reuse (harbor/scheduler.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f1_3_01_lock_diff_axes_map_to_n_delta_for_n2_n3_n4(tmp_path: Path) -> None:
    """T1-F1.3-01: LockDiff.changed_axes maps to N_Delta in {M, H, E, S} for n=2, 3, 4."""
    from keelci.manifest.lockfile import diff_locks, load_lock

    cases = [
        (["MODEL", "HARNESS"], 4),
        (["MODEL", "HARNESS", "TOOL_ENV"], 8),
        (["MODEL", "HARNESS", "TOOL_ENV", "SCORER"], 16),
    ]
    for idx, (axes, expected_total) in enumerate(cases):
        case_dir = tmp_path / f"axes_{idx}"
        base_path, cand_path = write_two_harness_locks(case_dir, changed_axes=axes)
        diff = diff_locks(load_lock(base_path), load_lock(cand_path))
        runner = FakeCellRunner(default_outcome=0.5)
        result = _run_scheduler(
            changed_axes=diff.changed_axes,
            lock_diff=diff,
            task_ids=["task-01", "task-02"],
            baseline_outcomes={"task-01": 1.0, "task-02": 1.0},
            candidate_outcomes={"task-01": 0.0, "task-02": 0.0},
            runner=runner,
            total_tasks=4,
        )
        all_cells = set(result.reused_cells) | set(result.scheduled_cells)
        assert len(all_cells) == expected_total
        assert all(len(str(mask)) == len(axes) for mask in all_cells)


def test_t1_f1_3_02_constructs_2_pow_n_subsets_for_n2_n3_n4(tmp_path: Path) -> None:
    """T1-F1.3-02: Scheduler constructs exact 2^n binary mask cells (4, 8, 16)."""
    from keelci.manifest.lockfile import diff_locks, load_lock

    for idx, (axes, count) in enumerate(
        [
            (["MODEL", "HARNESS"], 4),
            (["MODEL", "HARNESS", "TOOL_ENV"], 8),
            (["MODEL", "HARNESS", "TOOL_ENV", "SCORER"], 16),
        ]
    ):
        sub_dir = tmp_path / f"case_{idx}"
        base_path, cand_path = write_two_harness_locks(sub_dir, changed_axes=axes)
        diff = diff_locks(load_lock(base_path), load_lock(cand_path))
        runner = FakeCellRunner(default_outcome=0.5)
        result = _run_scheduler(
            changed_axes=diff.changed_axes,
            lock_diff=diff,
            task_ids=["task-01"],
            baseline_outcomes={"task-01": 1.0},
            candidate_outcomes={"task-01": 0.0},
            runner=runner,
            total_tasks=2,
        )
        expected_masks = {f"{val:0{len(axes)}b}" for val in range(count)}
        actual_masks = set(result.reused_cells) | set(result.scheduled_cells)
        assert actual_masks == expected_masks


def test_t1_f1_3_03_reuses_baseline_and_candidate_cells_without_rerun(tmp_path: Path) -> None:
    """T1-F1.3-03: Cells 00..0 and 11..1 are reused and never dispatched to CellRunner."""
    from keelci.manifest.lockfile import diff_locks, load_lock

    base_path, cand_path = write_two_harness_locks(tmp_path, changed_axes=["MODEL", "HARNESS"])
    diff = diff_locks(load_lock(base_path), load_lock(cand_path))
    runner = FakeCellRunner(default_outcome=0.5)
    result = _run_scheduler(
        changed_axes=diff.changed_axes,
        lock_diff=diff,
        task_ids=["task-01", "task-02"],
        baseline_outcomes={"task-01": 1.0, "task-02": 1.0},
        candidate_outcomes={"task-01": 0.0, "task-02": 0.0},
        runner=runner,
        total_tasks=5,
    )
    executed_masks = {mask for mask, _tid in runner.call_log}
    assert "00" not in executed_masks
    assert "11" not in executed_masks
    assert executed_masks == {"10", "01"}
    matrix = _extract_cell_matrix(result)
    assert matrix["00"]["task-01"] == pytest.approx(1.0)
    assert matrix["11"]["task-01"] == pytest.approx(0.0)


def test_t1_f1_3_04_tracks_reused_cells_and_scheduled_cells_counts(tmp_path: Path) -> None:
    """T1-F1.3-04: reused_cells has 2 entries (00..0, 11..1) and scheduled_cells has 2^n - 2."""
    from keelci.manifest.lockfile import diff_locks, load_lock

    base_path, cand_path = write_two_harness_locks(
        tmp_path, changed_axes=["MODEL", "HARNESS", "TOOL_ENV"]
    )
    diff = diff_locks(load_lock(base_path), load_lock(cand_path))
    runner = FakeCellRunner(default_outcome=0.4)
    result = _run_scheduler(
        changed_axes=diff.changed_axes,
        lock_diff=diff,
        task_ids=["task-01"],
        baseline_outcomes={"task-01": 1.0},
        candidate_outcomes={"task-01": 0.0},
        runner=runner,
        total_tasks=3,
    )
    assert set(result.reused_cells) == {"000", "111"}
    assert len(result.scheduled_cells) == 6
    assert set(result.scheduled_cells).isdisjoint(set(result.reused_cells))


def test_t1_f1_3_05_scheduler_accepts_real_lock_diff_changed_axes(tmp_path: Path) -> None:
    """T1-F1.3-05: End-to-end sealed HarnessLock diff drives counterfactual cell scheduling."""
    from keelci.manifest.lockfile import diff_locks, load_lock

    base_path, cand_path = write_two_harness_locks(tmp_path, changed_axes=["MODEL", "TOOL_ENV"])
    diff = diff_locks(load_lock(base_path), load_lock(cand_path))
    assert set(diff.changed_axes) == {"MODEL", "TOOL_ENV"}

    runner = FakeCellRunner(
        outcomes={
            ("10", "task-01"): 0.7,
            ("01", "task-01"): 0.8,
        }
    )
    result = _run_scheduler(
        changed_axes=diff.changed_axes,
        lock_diff=diff,
        task_ids=["task-01"],
        baseline_outcomes={"task-01": 1.0},
        candidate_outcomes={"task-01": 0.2},
        runner=runner,
        total_tasks=10,
    )
    assert set(result.reused_cells) == {"00", "11"}
    assert set(result.scheduled_cells) == {"10", "01"}
    assert result.n_disc == 1
    assert result.n_total == 10


# ---------------------------------------------------------------------------
# F1.4: Paired Interleaved Scheduler (harbor/scheduler.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f1_4_01_executes_all_intermediate_cells_across_discordant_tasks(
    tmp_path: Path,
) -> None:
    """T1-F1.4-01: Every discordant task receives an execution for every intermediate cell."""
    from keelci.manifest.lockfile import diff_locks, load_lock

    base_path, cand_path = write_two_harness_locks(tmp_path, changed_axes=["MODEL", "HARNESS"])
    diff = diff_locks(load_lock(base_path), load_lock(cand_path))
    disc_tasks = ["task-01", "task-02", "task-03"]
    runner = FakeCellRunner(default_outcome=0.5)
    _run_scheduler(
        changed_axes=diff.changed_axes,
        lock_diff=diff,
        task_ids=disc_tasks,
        baseline_outcomes={t: 1.0 for t in disc_tasks},
        candidate_outcomes={t: 0.0 for t in disc_tasks},
        runner=runner,
        total_tasks=10,
    )
    assert len(runner.call_log) == len(disc_tasks) * 2
    assert set(runner.call_log) == {
        (mask, tid) for tid in disc_tasks for mask in ("10", "01")
    }


def test_t1_f1_4_02_preserves_paired_task_level_interleaved_order(tmp_path: Path) -> None:
    """T1-F1.4-02: Interleaved round-robin groups intermediate cells per task before next task."""
    from keelci.manifest.lockfile import diff_locks, load_lock

    base_path, cand_path = write_two_harness_locks(tmp_path, changed_axes=["MODEL", "HARNESS"])
    diff = diff_locks(load_lock(base_path), load_lock(cand_path))
    disc_tasks = ["task-01", "task-02", "task-03"]
    runner = FakeCellRunner(default_outcome=0.5)
    _run_scheduler(
        changed_axes=diff.changed_axes,
        lock_diff=diff,
        task_ids=disc_tasks,
        baseline_outcomes={t: 1.0 for t in disc_tasks},
        candidate_outcomes={t: 0.0 for t in disc_tasks},
        runner=runner,
        total_tasks=3,
    )
    # Paired interleaved order runs all scheduled cells for task_i consecutively before task_{i+1}
    # (or runs each task round in contiguous task/cell blocks without repeating a pair).
    task_sequence = [tid for _mask, tid in runner.call_log]
    assert len(runner.call_log) == 6
    assert task_sequence[0] == task_sequence[1]
    assert task_sequence[2] == task_sequence[3]
    assert task_sequence[4] == task_sequence[5]
    assert [task_sequence[0], task_sequence[2], task_sequence[4]] == disc_tasks


def test_t1_f1_4_03_records_accurate_n_disc_and_n_total(tmp_path: Path) -> None:
    """T1-F1.4-03: CounterfactualScheduleResult accurately tracks n_disc and n_total."""
    from keelci.manifest.lockfile import diff_locks, load_lock

    base_path, cand_path = write_two_harness_locks(tmp_path, changed_axes=["MODEL", "HARNESS"])
    diff = diff_locks(load_lock(base_path), load_lock(cand_path))
    all_tasks = [f"task-{i:02d}" for i in range(20)]
    base_out = {t: 1.0 for t in all_tasks}
    cand_out = {t: (0.0 if i < 6 else 1.0) for i, t in enumerate(all_tasks)}
    disc_tasks = [t for t in all_tasks if base_out[t] != cand_out[t]]

    runner = FakeCellRunner(default_outcome=0.5)
    result = _run_scheduler(
        changed_axes=diff.changed_axes,
        lock_diff=diff,
        task_ids=disc_tasks,
        baseline_outcomes=base_out,
        candidate_outcomes=cand_out,
        runner=runner,
        total_tasks=len(all_tasks),
    )
    assert result.n_disc == 6
    assert result.n_total == 20


def test_t1_f1_4_04_populates_full_cell_to_task_outcome_matrix(tmp_path: Path) -> None:
    """T1-F1.4-04: Output matrix contains reused 00/11 and scheduled 10/01 outcomes per task."""
    from keelci.manifest.lockfile import diff_locks, load_lock

    base_path, cand_path = write_two_harness_locks(tmp_path, changed_axes=["MODEL", "HARNESS"])
    diff = diff_locks(load_lock(base_path), load_lock(cand_path))
    runner = FakeCellRunner(
        outcomes={
            ("10", "t1"): 0.8,
            ("01", "t1"): 0.6,
            ("10", "t2"): 0.4,
            ("01", "t2"): 0.9,
        }
    )
    result = _run_scheduler(
        changed_axes=diff.changed_axes,
        lock_diff=diff,
        task_ids=["t1", "t2"],
        baseline_outcomes={"t1": 1.0, "t2": 1.0},
        candidate_outcomes={"t1": 0.0, "t2": 0.2},
        runner=runner,
        total_tasks=2,
    )
    matrix = _extract_cell_matrix(result)
    assert set(matrix.keys()) == {"00", "10", "01", "11"}
    assert matrix["00"] == pytest.approx({"t1": 1.0, "t2": 1.0})
    assert matrix["10"] == pytest.approx({"t1": 0.8, "t2": 0.4})
    assert matrix["01"] == pytest.approx({"t1": 0.6, "t2": 0.9})
    assert matrix["11"] == pytest.approx({"t1": 0.0, "t2": 0.2})


def test_t1_f1_4_05_n3_paired_interleaved_schedules_6_intermediate_cells(
    tmp_path: Path,
) -> None:
    """T1-F1.4-05: For n=3 changed axes, scheduler runs 6 intermediate cells per discordant task."""
    from keelci.manifest.lockfile import diff_locks, load_lock

    base_path, cand_path = write_two_harness_locks(
        tmp_path, changed_axes=["MODEL", "HARNESS", "TOOL_ENV"]
    )
    diff = diff_locks(load_lock(base_path), load_lock(cand_path))
    runner = FakeCellRunner(default_outcome=0.5)
    result = _run_scheduler(
        changed_axes=diff.changed_axes,
        lock_diff=diff,
        task_ids=["t1", "t2"],
        baseline_outcomes={"t1": 1.0, "t2": 1.0},
        candidate_outcomes={"t1": 0.0, "t2": 0.0},
        runner=runner,
        total_tasks=5,
    )
    assert len(result.scheduled_cells) == 6
    assert len(runner.call_log) == 12
    assert "000" not in {m for m, _ in runner.call_log}
    assert "111" not in {m for m, _ in runner.call_log}


# ---------------------------------------------------------------------------
# F1.5: CLI-Safe Protocols & Architectural Boundaries — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f1_5_01_cli_package_has_zero_harbor_imports() -> None:
    """T1-F1.5-01: AST check confirms src/keelci/cli/*.py has zero harbor imports."""
    cli_dir = REPO_ROOT / "src" / "keelci" / "cli"
    py_files = sorted(cli_dir.rglob("*.py"))
    assert py_files, "Expected CLI Python files"
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "harbor"
                    assert not alias.name.startswith("harbor.")
                    assert not alias.name.startswith("keelci.harbor")
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module != "harbor"
                assert not node.module.startswith("harbor.")
                assert not node.module.startswith("keelci.harbor")


def test_t1_f1_5_02_stats_package_has_zero_numpy_scipy_harbor_imports() -> None:
    """T1-F1.5-02: AST check confirms src/keelci/stats/*.py has zero numpy/scipy/harbor."""
    stats_dir = REPO_ROOT / "src" / "keelci" / "stats"
    py_files = sorted(stats_dir.rglob("*.py"))
    assert py_files, "Expected stats Python files"
    forbidden = ("numpy", "scipy", "harbor", "keelci.harbor")
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(
                        alias.name == f or alias.name.startswith(f"{f}.") for f in forbidden
                    ), f"Forbidden import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not any(
                    node.module == f or node.module.startswith(f"{f}.") for f in forbidden
                ), f"Forbidden ImportFrom {node.module} in {py_file}"


def test_t1_f1_5_03_protocols_defines_exit_code_6_and_regrade_runner_protocol() -> None:
    """T1-F1.5-03: protocols.py exposes ExitCode.OVERFIT_OR_STALE == 6 and RegradeRunnerProtocol."""
    from keelci.protocols import ExitCode, RegradeRunnerProtocol

    assert int(ExitCode.OVERFIT_OR_STALE) == 6
    assert ExitCode.OVERFIT_OR_STALE.name == "OVERFIT_OR_STALE"
    assert isinstance(FakeRegradeRunner(), RegradeRunnerProtocol)


def test_t1_f1_5_04_sprint3_shared_models_inherit_strict_model() -> None:
    """T1-F1.5-04: Sprint 3 shared result models subclass StrictModel (extra='forbid')."""
    from keelci.harbor.regrade_bridge import RegradeIsolationResult
    from keelci.harbor.scheduler import CounterfactualScheduleResult
    from keelci.manifest.schema import StrictModel
    from keelci.stats.attribution import ShapleyTaylorResult
    from keelci.stats.changepoint import ChangepointResult

    for model_cls in (
        RegradeIsolationResult,
        CounterfactualScheduleResult,
        ShapleyTaylorResult,
        ChangepointResult,
    ):
        assert issubclass(model_cls, StrictModel)
        assert model_cls.model_config.get("extra") == "forbid"


def test_t1_f1_5_05_importing_cli_loads_no_harbor_transitively() -> None:
    """T1-F1.5-05: Importing keelci.cli.main in a clean subprocess loads no harbor modules."""
    probe = (
        "import sys; import keelci.cli.main; "
        "bad = [m for m in sys.modules if m == 'harbor' or m.startswith('harbor.') "
        "or m.startswith('keelci.harbor')]; "
        "assert not bad, f'Unexpected harbor modules: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: {proc.stderr}"


# ---------------------------------------------------------------------------
# F2.1: 2nd-Order Shapley-Taylor Attribution (stats/attribution.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f2_1_01_exact_02_sdd_vector_decomposition_and_efficiency() -> None:
    """T1-F2.1-01: Exact 02_SDD vector produces -0.091, -0.045, -0.182 and efficiency <= 1e-12."""
    from keelci.stats.attribution import compute_shapley_taylor

    outcomes = {
        "task-01": {"00": 0.864, "10": 0.773, "01": 0.819, "11": 0.546},
    }
    res = compute_shapley_taylor(outcomes, axes=["M", "H"])
    assert lookup_phi(res.phi_disc, {"M"}) == pytest.approx(-0.091, abs=1e-12)
    assert lookup_phi(res.phi_disc, {"H"}) == pytest.approx(-0.045, abs=1e-12)
    assert lookup_phi(res.phi_disc, {"M", "H"}) == pytest.approx(-0.182, abs=1e-12)
    assert res.total_delta_disc == pytest.approx(-0.318, abs=1e-12)
    assert res.efficiency_error <= 1e-12


def test_t1_f2_1_02_n2_exact_shapley_taylor_efficiency() -> None:
    """T1-F2.1-02: Multi-task n=2 decomposition matches formula and sums to total_delta_disc."""
    from keelci.stats.attribution import compute_shapley_taylor

    outcomes = {
        "t1": {"00": 1.0, "10": 0.8, "01": 0.9, "11": 0.4},
        "t2": {"00": 0.9, "10": 0.7, "01": 0.8, "11": 0.5},
        "t3": {"00": 0.8, "10": 0.9, "01": 0.7, "11": 0.3},
    }
    means = {
        mask: sum(outcomes[t][mask] for t in outcomes) / len(outcomes)
        for mask in ("00", "10", "01", "11")
    }
    expected = _reference_shapley_taylor_order2(means, ["M", "H"])
    res = compute_shapley_taylor(outcomes, axes=["M", "H"])
    assert lookup_phi(res.phi_disc, {"M"}) == pytest.approx(expected[frozenset({"M"})], abs=1e-12)
    assert lookup_phi(res.phi_disc, {"H"}) == pytest.approx(expected[frozenset({"H"})], abs=1e-12)
    assert lookup_phi(res.phi_disc, {"M", "H"}) == pytest.approx(
        expected[frozenset({"M", "H"})], abs=1e-12
    )
    assert res.efficiency_error <= 1e-12


def test_t1_f2_1_03_n3_exact_shapley_taylor_against_reference_formula() -> None:
    """T1-F2.1-03: Exact 2nd-order Shapley-Taylor for n=3 axes (M, H, E)."""
    from keelci.stats.attribution import compute_shapley_taylor

    rng = random.Random(303)
    axes = ["M", "H", "E"]
    masks = [f"{i:03b}" for i in range(8)]
    outcomes = {
        f"task-{idx}": {m: round(rng.uniform(0.0, 1.0), 4) for m in masks}
        for idx in range(6)
    }
    means = {m: sum(outcomes[t][m] for t in outcomes) / 6.0 for m in masks}
    expected = _reference_shapley_taylor_order2(means, axes)

    res = compute_shapley_taylor(outcomes, axes=axes)
    for subset, exp_val in expected.items():
        assert lookup_phi(res.phi_disc, set(subset)) == pytest.approx(exp_val, abs=1e-12)
    assert res.efficiency_error <= 1e-12


def test_t1_f2_1_04_n4_exact_shapley_taylor_against_reference_formula() -> None:
    """T1-F2.1-04: Exact 2nd-order Shapley-Taylor for n=4 axes (M, H, E, S)."""
    from keelci.stats.attribution import compute_shapley_taylor

    rng = random.Random(404)
    axes = ["M", "H", "E", "S"]
    masks = [f"{i:04b}" for i in range(16)]
    outcomes = {
        f"task-{idx}": {m: round(rng.uniform(0.0, 1.0), 4) for m in masks}
        for idx in range(5)
    }
    means = {m: sum(outcomes[t][m] for t in outcomes) / 5.0 for m in masks}
    expected = _reference_shapley_taylor_order2(means, axes)

    res = compute_shapley_taylor(outcomes, axes=axes)
    for subset, exp_val in expected.items():
        assert lookup_phi(res.phi_disc, set(subset)) == pytest.approx(exp_val, abs=1e-12)
    assert res.efficiency_error <= 1e-12


def test_t1_f2_1_05_n1_degenerate_single_axis_attribution() -> None:
    """T1-F2.1-05: Degenerate n=1 attribution assigns full delta to single axis."""
    from keelci.stats.attribution import compute_shapley_taylor

    outcomes = {
        "t1": {"0": 1.0, "1": 0.4},
        "t2": {"0": 0.8, "1": 0.6},
    }
    res = compute_shapley_taylor(outcomes, axes=["M"])
    assert lookup_phi(res.phi_disc, {"M"}) == pytest.approx(-0.4, abs=1e-12)
    assert res.total_delta_disc == pytest.approx(-0.4, abs=1e-12)
    assert res.efficiency_error <= 1e-12
    assert res.clash_flag is None


# ---------------------------------------------------------------------------
# F2.2: Discordant/Suite Attribution, SEs & Clash Flag — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f2_2_01_reports_phi_disc_and_suite_scaled_phi_suite() -> None:
    """T1-F2.2-01: phi_suite equals (n_disc / n_total) * phi_disc for every subset."""
    from keelci.stats.attribution import compute_shapley_taylor

    outcomes = {
        f"disc-{i}": {"00": 1.0, "10": 0.8, "01": 0.9, "11": 0.4}
        for i in range(5)
    }
    res = compute_shapley_taylor(outcomes, axes=["M", "H"], total_tasks=25)
    scale = 5.0 / 25.0
    for key, val in res.phi_disc.items():
        assert res.phi_suite[key] == pytest.approx(scale * val, abs=1e-12)
    assert res.total_delta_suite == pytest.approx(scale * res.total_delta_disc, abs=1e-12)


def test_t1_f2_2_02_computes_paired_se_disc_and_se_suite() -> None:
    """T1-F2.2-02: Paired sample SEs are positive for varying tasks and finite for suite."""
    from keelci.stats.attribution import compute_shapley_taylor

    outcomes = {
        "t1": {"00": 1.0, "10": 0.9, "01": 0.8, "11": 0.4},
        "t2": {"00": 1.0, "10": 0.7, "01": 0.9, "11": 0.2},
        "t3": {"00": 0.8, "10": 0.6, "01": 0.7, "11": 0.5},
        "t4": {"00": 0.9, "10": 0.8, "01": 0.8, "11": 0.3},
    }
    res = compute_shapley_taylor(outcomes, axes=["M", "H"], total_tasks=20)
    # Per-task phi_{M} = Y_10 - Y_00 -> [-0.1, -0.3, -0.2, -0.1]
    phi_m_tasks = [-0.1, -0.3, -0.2, -0.1]
    mean_m = sum(phi_m_tasks) / 4.0
    expected_se_m = math.sqrt(sum((x - mean_m) ** 2 for x in phi_m_tasks) / 3.0) / math.sqrt(4.0)
    assert lookup_phi(res.se_disc, {"M"}) == pytest.approx(expected_se_m, abs=1e-12)
    assert lookup_phi(res.se_suite, {"M"}) >= 0.0
    assert math.isfinite(lookup_phi(res.se_suite, {"M", "H"}))


def test_t1_f2_2_03_sets_clash_flag_when_mh_interaction_below_minus_2se() -> None:
    """T1-F2.2-03: clash_flag = 'INTERACTION_MODEL_X_HARNESS' when Phi_{M,H} < -2 * SE."""
    from keelci.stats.attribution import compute_shapley_taylor

    outcomes = {
        f"disc-{i}": {
            "00": 0.9,
            "10": 0.8,
            "01": 0.85,
            "11": 0.45 + (0.02 if i % 2 == 0 else -0.02),
        }
        for i in range(10)
    }
    res = compute_shapley_taylor(outcomes, axes=["M", "H"], total_tasks=50)
    phi_mh = lookup_phi(res.phi_disc, {"M", "H"})
    se_mh = lookup_phi(res.se_disc, {"M", "H"})
    assert phi_mh < -2.0 * se_mh
    assert res.clash_flag == "INTERACTION_MODEL_X_HARNESS"


def test_t1_f2_2_04_clash_flag_is_none_when_interaction_mild_or_positive() -> None:
    """T1-F2.2-04: clash_flag is None when M x H interaction is mild or positive."""
    from keelci.stats.attribution import compute_shapley_taylor

    outcomes_pos = {
        "t1": {"00": 0.5, "10": 0.5, "01": 0.5, "11": 0.7},
        "t2": {"00": 0.5, "10": 0.5, "01": 0.5, "11": 0.6},
    }
    res_pos = compute_shapley_taylor(outcomes_pos, axes=["M", "H"], total_tasks=10)
    assert lookup_phi(res_pos.phi_disc, {"M", "H"}) > 0.0
    assert res_pos.clash_flag is None

    outcomes_mild = {
        "t1": {"00": 1.0, "10": 0.9, "01": 0.9, "11": 0.9},
        "t2": {"00": 1.0, "10": 0.9, "01": 0.9, "11": 0.7},
    }
    # Phi_{M,H} per task: +0.1 and -0.1 -> mean = 0.0 >= -2 * SE
    res_mild = compute_shapley_taylor(outcomes_mild, axes=["M", "H"], total_tasks=10)
    assert res_mild.clash_flag is None


def test_t1_f2_2_05_exposes_accurate_n_disc_and_n_total() -> None:
    """T1-F2.2-05: ShapleyTaylorResult reports n_disc and n_total accurately."""
    from keelci.stats.attribution import compute_shapley_taylor

    outcomes = {
        f"disc-{i}": {"00": 1.0, "10": 0.8, "01": 0.9, "11": 0.5}
        for i in range(7)
    }
    res = compute_shapley_taylor(outcomes, axes=["M", "H"], total_tasks=40)
    assert res.n_disc == 7
    assert res.n_total == 40

    res_default = compute_shapley_taylor(outcomes, axes=["M", "H"])
    assert res_default.n_disc == 7
    assert res_default.n_total == 7


# ---------------------------------------------------------------------------
# F2.3: Two-Sided CUSUM (stats/changepoint.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f2_3_01_cusum_stays_untriggered_on_in_control_series() -> None:
    """T1-F2.3-01: Default CUSUM (k=0.5, h=4.77) does not trigger on N(0,1) in-control noise."""
    from keelci.stats.changepoint import detect_cusum

    rng = random.Random(2301)
    series = [rng.gauss(0.0, 1.0) for _ in range(50)]
    res = detect_cusum(series, mean0=0.0, std0=1.0)
    assert res.triggered is False
    assert res.alarm_idx is None
    assert res.onset_idx is None
    assert res.direction is None
    assert res.max_stat <= 4.77


def test_t1_f2_3_02_cusum_detects_upward_step_shift() -> None:
    """T1-F2.3-02: Two-sided CUSUM detects a sustained upward +2.5 sigma shift."""
    from keelci.stats.changepoint import detect_cusum

    series = [0.0] * 15 + [2.5] * 15
    res = detect_cusum(series, mean0=0.0, std0=1.0)
    assert res.triggered is True
    assert res.direction == "up"
    assert res.alarm_idx is not None and 15 <= res.alarm_idx < 30
    assert res.max_stat > 4.77


def test_t1_f2_3_03_cusum_detects_downward_step_shift() -> None:
    """T1-F2.3-03: Two-sided CUSUM detects a sustained downward -2.5 sigma shift."""
    from keelci.stats.changepoint import detect_cusum

    series = [10.0] * 12 + [5.0] * 12  # mean0=10, std0=2 -> z = -2.5 from index 12
    res = detect_cusum(series, mean0=10.0, std0=2.0)
    assert res.triggered is True
    assert res.direction == "down"
    assert res.alarm_idx is not None and 12 <= res.alarm_idx < 24
    assert res.max_stat > 4.77


def test_t1_f2_3_04_cusum_backtracks_onset_idx_accurately() -> None:
    """T1-F2.3-04: Backtracked onset_idx satisfies 0 <= onset_idx <= alarm_idx at shift start."""
    from keelci.stats.changepoint import detect_cusum

    series = [0.0] * 20 + [2.0] * 10
    res = detect_cusum(series, mean0=0.0, std0=1.0)
    assert res.triggered is True
    assert res.alarm_idx == 23  # S^+_20=1.5, S^+_21=3.0, S^+_22=4.5, S^+_23=6.0 > 4.77
    assert res.onset_idx == 20
    assert 0 <= res.onset_idx <= res.alarm_idx


def test_t1_f2_3_05_cusum_records_full_trajectory_and_max_stat() -> None:
    """T1-F2.3-05: CUSUM records trajectory of len(values) and exact peak max_stat."""
    from keelci.stats.changepoint import detect_cusum

    series = [0.0, 0.0, 2.0, 2.0, 2.0, 2.0]
    res = detect_cusum(series, mean0=0.0, std0=1.0)
    assert len(res.trajectory) == len(series)
    assert res.trajectory[0] == pytest.approx(0.0)
    assert res.trajectory[2] == pytest.approx(1.5)
    assert res.trajectory[5] == pytest.approx(6.0)
    assert res.max_stat == pytest.approx(max(res.trajectory))
    assert res.max_stat == pytest.approx(6.0)


# ---------------------------------------------------------------------------
# F2.4: Two-Sided EWMA (stats/changepoint.py) — 5 Tests
# ---------------------------------------------------------------------------


def test_t1_f2_4_01_ewma_stays_untriggered_on_in_control_series() -> None:
    """T1-F2.4-01: Default EWMA (lam=0.2, l_mult=2.86) stays untriggered on in-control data."""
    from keelci.stats.changepoint import detect_ewma

    rng = random.Random(2401)
    series = [rng.gauss(0.0, 1.0) for _ in range(50)]
    res = detect_ewma(series, mean0=0.0, std0=1.0)
    assert res.triggered is False
    assert res.alarm_idx is None
    assert res.onset_idx is None
    assert res.direction is None


def test_t1_f2_4_02_ewma_detects_upward_step_shift() -> None:
    """T1-F2.4-02: Two-sided EWMA detects an upward step shift."""
    from keelci.stats.changepoint import detect_ewma

    series = [0.0] * 15 + [2.5] * 15
    res = detect_ewma(series, mean0=0.0, std0=1.0)
    assert res.triggered is True
    assert res.direction == "up"
    assert res.alarm_idx is not None and 15 <= res.alarm_idx < 30


def test_t1_f2_4_03_ewma_detects_downward_step_shift() -> None:
    """T1-F2.4-03: Two-sided EWMA detects a downward step shift."""
    from keelci.stats.changepoint import detect_ewma

    series = [5.0] * 15 + [0.0] * 15  # mean0=5.0, std0=2.0 -> z=-2.5 from index 15
    res = detect_ewma(series, mean0=5.0, std0=2.0)
    assert res.triggered is True
    assert res.direction == "down"
    assert res.alarm_idx is not None and 15 <= res.alarm_idx < 30


def test_t1_f2_4_04_ewma_uses_exact_finite_sample_sigma_zt_limits() -> None:
    """T1-F2.4-04: Early-step EWMA uses narrower exact sigma_{Z_t} rather than asymptotic limit."""
    from keelci.stats.changepoint import detect_ewma

    # At t=0 with lam=0.2, sigma_{Z_0} = 0.2, UCL_0 = 2.86 * 0.2 = 0.572.
    # Asymptotic limit would be 2.86 * sqrt(0.2 / 1.8) = 0.9533.
    # For z_0 = 3.0 -> Z_0 = 0.60, which triggers finite-sample UCL (0.60 > 0.572)
    # but would NOT trigger asymptotic UCL (0.60 < 0.9533).
    res_trigger = detect_ewma([3.0], mean0=0.0, std0=1.0, lam=0.2, l_mult=2.86)
    assert res_trigger.triggered is True
    assert res_trigger.alarm_idx == 0

    # For z_0 = 2.5 -> Z_0 = 0.50 <= 0.572, stays in control.
    res_safe = detect_ewma([2.5], mean0=0.0, std0=1.0, lam=0.2, l_mult=2.86)
    assert res_safe.triggered is False


def test_t1_f2_4_05_ewma_localizes_onset_idx_and_records_trajectory() -> None:
    """T1-F2.4-05: EWMA localizes onset_idx near step shift and records full trajectory."""
    from keelci.stats.changepoint import detect_ewma

    series = [0.0] * 20 + [1.5] * 20
    res = detect_ewma(series, mean0=0.0, std0=1.0)
    assert res.triggered is True
    assert res.alarm_idx is not None and res.alarm_idx >= 23
    assert res.onset_idx is not None and 18 <= res.onset_idx < res.alarm_idx
    assert len(res.trajectory) == len(series)
    assert res.max_stat > 0.0
    assert res.max_stat == pytest.approx(max(abs(v) for v in res.trajectory))
