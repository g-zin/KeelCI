"""Tier 2 Sprint 3 E2E boundary, corner & negative tests for F1.1-F1.5 and F2.1-F2.4.

Opaque-box isolation rules:
- Zero top-level ``keelci.*`` imports (all deferred inside test/helper functions).
- Zero private ``_`` imports from ``keelci.*``.
- PEP 604 unions (``X | Y``) and line length <= 100.
"""

from __future__ import annotations

import ast
import importlib
import inspect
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


# ---------------------------------------------------------------------------
# F1.1: $0 Regrade Runner Boundaries & Errors — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f1_1_01_missing_harbor_extra_raises_harbor_dependency_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-F1.1-01: Missing harbor package/CLI raises HarborDependencyError (Exit 5 mapping)."""
    from keelci.harbor import HarborDependencyError
    from keelci.harbor.regrade_bridge import HarborRegradeRunner

    job_dir = tmp_path / "missing_harbor_job"
    write_harbor_026_trial_dir(job_dir, "t-01", trial_id="tr-01", task_id="task-01", reward=1.0)

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    real_import = importlib.import_module

    def _no_harbor_import(name: str, package: str | None = None) -> Any:
        if name == "harbor" or name.startswith("harbor."):
            raise ModuleNotFoundError("No module named 'harbor'")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _no_harbor_import)

    runner = HarborRegradeRunner()
    with pytest.raises(HarborDependencyError):
        runner.regrade_job(job_dir)


def test_t2_f1_1_02_subprocess_failure_or_docker_oom_raises_harbor_infra_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-F1.1-02: Non-zero subprocess / Docker OOM raises HarborInfraError (Exit 5)."""
    from keelci.harbor import HarborInfraError
    from keelci.harbor.regrade_bridge import HarborRegradeRunner

    job_dir = tmp_path / "oom_job"
    write_harbor_026_trial_dir(job_dir, "t-01", trial_id="tr-01", task_id="task-01", reward=1.0)

    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "/usr/bin/harbor" if "harbor" in name else None,
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(
            args=list(cmd),
            returncode=137,
            stdout="",
            stderr="SandboxLikelyOutOfMemoryError: Docker container OOM killed",
        ),
    )

    runner = HarborRegradeRunner()
    with pytest.raises(HarborInfraError):
        runner.regrade_job(job_dir)


def test_t2_f1_1_03_nonexistent_or_invalid_job_dir_raises_error(tmp_path: Path) -> None:
    """T2-F1.1-03: Missing or file-instead-of-dir job_dir raises ValueError/FileNotFoundError."""
    from keelci.harbor.regrade_bridge import HarborRegradeRunner
    from keelci.protocols import KeelCIError

    runner = HarborRegradeRunner()
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises((FileNotFoundError, ValueError, OSError, KeelCIError)):
        runner.regrade_job(missing_dir)

    not_a_dir = tmp_path / "plain_file.txt"
    not_a_dir.write_text("not a directory", encoding="utf-8")
    with pytest.raises((NotADirectoryError, ValueError, OSError, KeelCIError)):
        runner.regrade_job(not_a_dir)


def test_t2_f1_1_04_nan_or_inf_reward_rejected_by_regrade(tmp_path: Path) -> None:
    """T2-F1.1-04: Non-finite NaN or Inf rewards are rejected cleanly."""
    from keelci.protocols import KeelCIError

    for idx, bad_val in enumerate((float("nan"), float("inf"), float("-inf"))):
        job_dir = tmp_path / f"bad_reward_{idx}"
        job_dir.mkdir()
        runner = FakeRegradeRunner(rewards={"task-01": bad_val})
        with pytest.raises((ValueError, KeelCIError)):
            _call_isolate_scorer_drift(
                job_dir=job_dir,
                baseline_rewards={"task-01": 1.0},
                runner=runner,
            )


def test_t2_f1_1_05_regrade_isolation_result_strict_model_forbids_extra_fields() -> None:
    """T2-F1.1-05: RegradeIsolationResult subclasses StrictModel and forbids extra fields."""
    from pydantic import ValidationError

    from keelci.harbor.regrade_bridge import RegradeIsolationResult
    from keelci.protocols import ExitCode

    with pytest.raises(ValidationError):
        RegradeIsolationResult.model_validate(
            {
                "status": "NO_SCORER_DRIFT",
                "recommended_exit_code": ExitCode.OK,
                "shifted_tasks": [],
                "reward_deltas": {},
                "ai_spend_usd": 0.0,
                "unexpected_extra": "boom",
            }
        )


# ---------------------------------------------------------------------------
# F1.2: Scorer Drift Isolation Boundaries & Errors — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f1_2_01_floating_point_tolerance_vs_tiny_1e4_shift(tmp_path: Path) -> None:
    """T2-F1.2-01: Sub-tolerance 1e-13 jitter is NO_SCORER_DRIFT while 1e-4 is SCORER_DRIFT."""
    from keelci.protocols import ExitCode

    job_dir = tmp_path / "tol_job"
    job_dir.mkdir()
    baseline = {"task-01": 0.8}

    res_ok = _call_isolate_scorer_drift(
        job_dir=job_dir,
        baseline_rewards=baseline,
        runner=FakeRegradeRunner(rewards={"task-01": 0.8 + 1e-13}),
    )
    assert res_ok.status == "NO_SCORER_DRIFT"
    assert int(res_ok.recommended_exit_code) == int(ExitCode.OK)

    res_shift = _call_isolate_scorer_drift(
        job_dir=job_dir,
        baseline_rewards=baseline,
        runner=FakeRegradeRunner(rewards={"task-01": 0.8 - 1e-4}),
    )
    assert res_shift.status == "SCORER_DRIFT"
    assert int(res_shift.recommended_exit_code) == int(ExitCode.CONTRACT_MISMATCH)
    assert res_shift.shifted_tasks == ["task-01"]


def test_t2_f1_2_02_single_shifted_task_out_of_50_triggers_scorer_drift(
    tmp_path: Path,
) -> None:
    """T2-F1.2-02: Even 1 shifted task out of 50 triggers SCORER_DRIFT / Exit 3."""
    from keelci.protocols import ExitCode

    job_dir = tmp_path / "job_50"
    job_dir.mkdir()
    baseline = {f"task-{i:02d}": 1.0 for i in range(50)}
    regraded = dict(baseline)
    regraded["task-49"] = 0.0

    result = _call_isolate_scorer_drift(
        job_dir=job_dir,
        baseline_rewards=baseline,
        runner=FakeRegradeRunner(rewards=regraded),
    )
    assert result.status == "SCORER_DRIFT"
    assert int(result.recommended_exit_code) == int(ExitCode.CONTRACT_MISMATCH)
    assert result.shifted_tasks == ["task-49"]


def test_t2_f1_2_03_ai_spend_usd_strictly_zero_on_large_job(tmp_path: Path) -> None:
    """T2-F1.2-03: ai_spend_usd stays strictly 0.0 regardless of task count or drift status."""
    job_dir = tmp_path / "large_job"
    job_dir.mkdir()
    baseline = {f"task-{i:03d}": float(i % 2) for i in range(120)}
    regraded = {k: (1.0 - v if k.endswith("5") else v) for k, v in baseline.items()}

    result = _call_isolate_scorer_drift(
        job_dir=job_dir,
        baseline_rewards=baseline,
        runner=FakeRegradeRunner(rewards=regraded),
    )
    assert result.ai_spend_usd == 0.0
    assert isinstance(result.ai_spend_usd, float)


def test_t2_f1_2_04_runner_infra_error_propagates_without_scorer_drift(
    tmp_path: Path,
) -> None:
    """T2-F1.2-04: HarborInfraError from runner propagates cleanly instead of SCORER_DRIFT."""
    from keelci.harbor import HarborInfraError

    job_dir = tmp_path / "infra_err_job"
    job_dir.mkdir()
    failing_runner = FakeRegradeRunner(
        raise_exc=HarborInfraError("Cannot connect to Docker daemon")
    )
    with pytest.raises(HarborInfraError, match="Docker daemon"):
        _call_isolate_scorer_drift(
            job_dir=job_dir,
            baseline_rewards={"task-01": 1.0},
            runner=failing_runner,
        )


def test_t2_f1_2_05_non_finite_reward_delta_rejected(tmp_path: Path) -> None:
    """T2-F1.2-05: Non-finite baseline reward raises ValueError before producing deltas."""
    from keelci.protocols import KeelCIError

    job_dir = tmp_path / "nan_base"
    job_dir.mkdir()
    with pytest.raises((ValueError, KeelCIError)):
        _call_isolate_scorer_drift(
            job_dir=job_dir,
            baseline_rewards={"task-01": float("nan")},
            runner=FakeRegradeRunner(rewards={"task-01": 1.0}),
        )


# ---------------------------------------------------------------------------
# F1.3: Counterfactual Cell Generation Boundaries — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f1_3_01_empty_changed_axes_raises_value_error(tmp_path: Path) -> None:
    """T2-F1.3-01: Empty changed_axes is rejected with ValueError."""
    from keelci.manifest.lockfile import diff_locks, load_lock

    base_path, _cand_path = write_two_harness_locks(tmp_path, changed_axes=["MODEL"])
    base_lock = load_lock(base_path)
    identical_diff = diff_locks(base_lock, base_lock)
    assert identical_diff.changed_axes == []

    runner = FakeCellRunner(default_outcome=0.5)
    with pytest.raises(ValueError):
        _run_scheduler(
            changed_axes=[],
            lock_diff=identical_diff,
            task_ids=["task-01"],
            baseline_outcomes={"task-01": 1.0},
            candidate_outcomes={"task-01": 1.0},
            runner=runner,
            total_tasks=1,
        )


def test_t2_f1_3_02_unsupported_axis_name_raises_value_error(tmp_path: Path) -> None:
    """T2-F1.3-02: Unsupported/unknown axis identifier is rejected with ValueError."""
    from keelci.manifest.lockfile import LockDiff

    fake_diff = LockDiff(
        baseline_lock_sha256="sha256:" + "a" * 64,
        candidate_lock_sha256="sha256:" + "b" * 64,
        changed_axes=["UNKNOWN_AXIS"],
    )
    runner = FakeCellRunner(default_outcome=0.5)
    with pytest.raises(ValueError):
        _run_scheduler(
            changed_axes=["UNKNOWN_AXIS"],
            lock_diff=fake_diff,
            task_ids=["task-01"],
            baseline_outcomes={"task-01": 1.0},
            candidate_outcomes={"task-01": 0.0},
            runner=runner,
            total_tasks=1,
        )


def test_t2_f1_3_03_n1_boundary_two_cells_zero_intermediate_scheduled(tmp_path: Path) -> None:
    """T2-F1.3-03: For n=1 axis, 2 cells exist ('0', '1') and 0 intermediate cells run."""
    from keelci.manifest.lockfile import diff_locks, load_lock

    base_path, cand_path = write_two_harness_locks(tmp_path, changed_axes=["MODEL"])
    diff = diff_locks(load_lock(base_path), load_lock(cand_path))
    runner = FakeCellRunner(default_outcome=0.5)
    result = _run_scheduler(
        changed_axes=diff.changed_axes,
        lock_diff=diff,
        task_ids=["task-01", "task-02"],
        baseline_outcomes={"task-01": 1.0, "task-02": 0.0},
        candidate_outcomes={"task-01": 0.0, "task-02": 1.0},
        runner=runner,
        total_tasks=2,
    )
    assert set(result.reused_cells) == {"0", "1"}
    assert list(result.scheduled_cells) == []
    assert runner.call_log == []


def test_t2_f1_3_04_n4_full_16_cell_lattice_14_scheduled_2_reused(tmp_path: Path) -> None:
    """T2-F1.3-04: For n=4 axes, 14 intermediate cells run and 0000/1111 are reused."""
    from keelci.manifest.lockfile import diff_locks, load_lock

    base_path, cand_path = write_two_harness_locks(
        tmp_path, changed_axes=["MODEL", "HARNESS", "TOOL_ENV", "SCORER"]
    )
    diff = diff_locks(load_lock(base_path), load_lock(cand_path))
    runner = FakeCellRunner(default_outcome=0.5)
    result = _run_scheduler(
        changed_axes=diff.changed_axes,
        lock_diff=diff,
        task_ids=["task-01"],
        baseline_outcomes={"task-01": 1.0},
        candidate_outcomes={"task-01": 0.0},
        runner=runner,
        total_tasks=4,
    )
    assert set(result.reused_cells) == {"0000", "1111"}
    assert len(result.scheduled_cells) == 14
    assert len(runner.call_log) == 14
    assert "0000" not in {m for m, _ in runner.call_log}
    assert "1111" not in {m for m, _ in runner.call_log}


def test_t2_f1_3_05_zero_discordant_tasks_boundary_n_disc_zero(tmp_path: Path) -> None:
    """T2-F1.3-05: Zero discordant tasks runs zero intermediate cells and records n_disc=0."""
    from keelci.manifest.lockfile import diff_locks, load_lock

    base_path, cand_path = write_two_harness_locks(tmp_path, changed_axes=["MODEL", "HARNESS"])
    diff = diff_locks(load_lock(base_path), load_lock(cand_path))
    runner = FakeCellRunner(default_outcome=0.5)
    result = _run_scheduler(
        changed_axes=diff.changed_axes,
        lock_diff=diff,
        task_ids=[],
        baseline_outcomes={"task-01": 1.0, "task-02": 0.0},
        candidate_outcomes={"task-01": 1.0, "task-02": 0.0},
        runner=runner,
        total_tasks=2,
    )
    assert result.n_disc == 0
    assert result.n_total == 2
    assert runner.call_log == []


# ---------------------------------------------------------------------------
# F1.4: Paired Interleaved Scheduler Boundaries — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f1_4_01_cell_runner_infra_exception_propagates_cleanly(tmp_path: Path) -> None:
    """T2-F1.4-01: Infra exception raised by FakeCellRunner propagates cleanly."""
    from keelci.harbor import HarborInfraError
    from keelci.manifest.lockfile import diff_locks, load_lock

    base_path, cand_path = write_two_harness_locks(tmp_path, changed_axes=["MODEL", "HARNESS"])
    diff = diff_locks(load_lock(base_path), load_lock(cand_path))
    runner = FakeCellRunner(raise_exc=HarborInfraError("CUDA out of memory"))
    with pytest.raises(HarborInfraError, match="CUDA out of memory"):
        _run_scheduler(
            changed_axes=diff.changed_axes,
            lock_diff=diff,
            task_ids=["task-01"],
            baseline_outcomes={"task-01": 1.0},
            candidate_outcomes={"task-01": 0.0},
            runner=runner,
            total_tasks=1,
        )


def test_t2_f1_4_02_single_discordant_task_n_disc_1(tmp_path: Path) -> None:
    """T2-F1.4-02: Single discordant task (N_disc=1) schedules only 2 intermediate cells."""
    from keelci.manifest.lockfile import diff_locks, load_lock

    base_path, cand_path = write_two_harness_locks(tmp_path, changed_axes=["MODEL", "HARNESS"])
    diff = diff_locks(load_lock(base_path), load_lock(cand_path))
    runner = FakeCellRunner(outcomes={("10", "t-only"): 0.6, ("01", "t-only"): 0.7})
    result = _run_scheduler(
        changed_axes=diff.changed_axes,
        lock_diff=diff,
        task_ids=["t-only"],
        baseline_outcomes={"t-only": 1.0},
        candidate_outcomes={"t-only": 0.0},
        runner=runner,
        total_tasks=25,
    )
    assert result.n_disc == 1
    assert result.n_total == 25
    assert len(runner.call_log) == 2


def test_t2_f1_4_03_non_finite_cell_outcome_rejected(tmp_path: Path) -> None:
    """T2-F1.4-03: Non-finite NaN or Inf cell outcome is rejected."""
    from keelci.manifest.lockfile import diff_locks, load_lock
    from keelci.protocols import KeelCIError

    base_path, cand_path = write_two_harness_locks(tmp_path, changed_axes=["MODEL", "HARNESS"])
    diff = diff_locks(load_lock(base_path), load_lock(cand_path))
    for bad_outcome in (float("nan"), float("inf")):
        runner = FakeCellRunner(outcomes={("10", "t1"): bad_outcome, ("01", "t1"): 0.5})
        with pytest.raises((ValueError, KeelCIError)):
            _run_scheduler(
                changed_axes=diff.changed_axes,
                lock_diff=diff,
                task_ids=["t1"],
                baseline_outcomes={"t1": 1.0},
                candidate_outcomes={"t1": 0.0},
                runner=runner,
                total_tasks=1,
            )


def test_t2_f1_4_04_n3_round_robin_task_by_cell_interleaving_verified(tmp_path: Path) -> None:
    """T2-F1.4-04: Across n=3 (6 cells) and 3 tasks, all 6 cells finish per task sequentially."""
    from keelci.manifest.lockfile import diff_locks, load_lock

    base_path, cand_path = write_two_harness_locks(
        tmp_path, changed_axes=["MODEL", "HARNESS", "TOOL_ENV"]
    )
    diff = diff_locks(load_lock(base_path), load_lock(cand_path))
    tasks = ["t-a", "t-b", "t-c"]
    runner = FakeCellRunner(default_outcome=0.5)
    _run_scheduler(
        changed_axes=diff.changed_axes,
        lock_diff=diff,
        task_ids=tasks,
        baseline_outcomes={t: 1.0 for t in tasks},
        candidate_outcomes={t: 0.0 for t in tasks},
        runner=runner,
        total_tasks=10,
    )
    assert len(runner.call_log) == 18
    for idx, expected_task in enumerate(tasks):
        block = runner.call_log[idx * 6 : (idx + 1) * 6]
        assert {tid for _mask, tid in block} == {expected_task}
        assert len({mask for mask, _tid in block}) == 6


def test_t2_f1_4_05_deterministic_reproducibility_across_identical_inputs(
    tmp_path: Path,
) -> None:
    """T2-F1.4-05: Identical scheduler inputs yield bit-identical call_log and cell results."""
    from keelci.manifest.lockfile import diff_locks, load_lock

    base_path, cand_path = write_two_harness_locks(tmp_path, changed_axes=["MODEL", "HARNESS"])
    diff = diff_locks(load_lock(base_path), load_lock(cand_path))
    tasks = ["t1", "t2", "t3", "t4"]
    outcomes = {(mask, tid): 0.3 for tid in tasks for mask in ("10", "01")}

    runner_a = FakeCellRunner(outcomes=outcomes)
    runner_b = FakeCellRunner(outcomes=outcomes)
    kwargs = {
        "changed_axes": diff.changed_axes,
        "lock_diff": diff,
        "task_ids": tasks,
        "baseline_outcomes": {t: 1.0 for t in tasks},
        "candidate_outcomes": {t: 0.0 for t in tasks},
        "total_tasks": 12,
    }
    res_a = _run_scheduler(runner=runner_a, **kwargs)
    res_b = _run_scheduler(runner=runner_b, **kwargs)
    assert runner_a.call_log == runner_b.call_log
    assert res_a.model_dump() == res_b.model_dump()


# ---------------------------------------------------------------------------
# F1.5: Architectural AST & StrictModel Boundaries — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f1_5_01_zero_static_harbor_imports_anywhere_in_src() -> None:
    """T2-F1.5-01: Every .py file in src/keelci/ has zero static import harbor statements."""
    src_root = REPO_ROOT / "src" / "keelci"
    py_files = sorted(src_root.rglob("*.py"))
    assert py_files
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "harbor" and not alias.name.startswith("harbor."), (
                        f"Static harbor import {alias.name} in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module != "harbor" and not node.module.startswith("harbor."), (
                    f"Static harbor ImportFrom {node.module} in {py_file}"
                )


def test_t2_f1_5_02_stats_package_ast_forbids_numpy_scipy_harbor_and_third_party() -> None:
    """T2-F1.5-02: src/keelci/stats/ imports only stdlib, keelci, and pydantic."""
    stats_dir = REPO_ROOT / "src" / "keelci" / "stats"
    allowed_top = sys.stdlib_module_names | {"keelci", "pydantic"}
    for py_file in sorted(stats_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top in allowed_top, f"Forbidden dependency {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                top = node.module.split(".", 1)[0]
                assert top in allowed_top, f"Forbidden dependency {node.module} in {py_file}"


def test_t2_f1_5_03_all_sprint3_models_reject_extra_fields_and_bool_for_float() -> None:
    """T2-F1.5-03: Sprint 3 models reject extra fields and non-finite/bool payloads."""
    from pydantic import ValidationError

    from keelci.harbor.regrade_bridge import RegradeIsolationResult
    from keelci.protocols import ExitCode
    from keelci.stats.attribution import ShapleyTaylorResult
    from keelci.stats.changepoint import ChangepointResult

    with pytest.raises(ValidationError):
        ChangepointResult.model_validate(
            {
                "triggered": False,
                "alarm_idx": None,
                "onset_idx": None,
                "direction": None,
                "max_stat": 0.0,
                "trajectory": [0.0],
                "bogus_extra": 123,
            }
        )

    with pytest.raises(ValidationError):
        ChangepointResult.model_validate(
            {
                "triggered": False,
                "alarm_idx": None,
                "onset_idx": None,
                "direction": None,
                "max_stat": True,
                "trajectory": [0.0],
            }
        )

    with pytest.raises(ValidationError):
        ChangepointResult.model_validate(
            {
                "triggered": True,
                "alarm_idx": True,
                "onset_idx": False,
                "direction": "up",
                "max_stat": 0.0,
                "trajectory": [0.0],
            }
        )

    shapley_base: dict[str, Any] = {
        "axes": ["M", "H"],
        "total_delta_disc": 0.0,
        "total_delta_suite": 0.0,
        "efficiency_error": 0.0,
        "phi_disc": {"M": 0.0, "H": 0.0, "M,H": 0.0},
        "phi_suite": {"M": 0.0, "H": 0.0, "M,H": 0.0},
        "se_disc": {"M": 0.0, "H": 0.0, "M,H": 0.0},
        "se_suite": {"M": 0.0, "H": 0.0, "M,H": 0.0},
        "n_disc": 1,
        "n_total": 1,
        "clash_flag": None,
    }

    with pytest.raises(ValidationError):
        ShapleyTaylorResult.model_validate({**shapley_base, "bogus_extra": True})

    with pytest.raises(ValidationError):
        ShapleyTaylorResult.model_validate({**shapley_base, "total_delta_disc": True})

    with pytest.raises(ValidationError):
        ShapleyTaylorResult.model_validate({**shapley_base, "n_disc": True})

    with pytest.raises(ValidationError):
        RegradeIsolationResult.model_validate(
            {
                "status": "NO_SCORER_DRIFT",
                "recommended_exit_code": ExitCode.OK,
                "shifted_tasks": [],
                "reward_deltas": {},
                "ai_spend_usd": True,
            }
        )


def test_t2_f1_5_04_regrade_runner_protocol_rejects_non_conforming_mock() -> None:
    """T2-F1.5-04: Runtime-checkable RegradeRunnerProtocol rejects objects lacking regrade_job."""
    from keelci.protocols import RegradeRunnerProtocol

    class _BadRunner:
        def run(self) -> dict[str, float]:
            return {}

    assert not isinstance(_BadRunner(), RegradeRunnerProtocol)
    assert isinstance(FakeRegradeRunner(), RegradeRunnerProtocol)


def test_t2_f1_5_05_cli_ast_forbids_all_harbor_and_keelci_harbor_submodules() -> None:
    """T2-F1.5-05: Every file in cli/, core/, manifest/, stats/ forbids keelci.harbor."""
    for pkg in ("cli", "core", "manifest", "stats"):
        pkg_dir = REPO_ROOT / "src" / "keelci" / pkg
        for py_file in sorted(pkg_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("keelci.harbor"), (
                            f"Forbidden keelci.harbor import in {py_file}: {alias.name}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    assert not node.module.startswith("keelci.harbor"), (
                        f"Forbidden keelci.harbor ImportFrom in {py_file}: {node.module}"
                    )


# ---------------------------------------------------------------------------
# F2.1: 2nd-Order Shapley-Taylor Boundaries & Properties — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f2_1_01_multi_seed_randomized_efficiency_n2_n3_n4() -> None:
    """T2-F2.1-01: Multi-seed randomized games satisfy efficiency_error <= 1e-12 for n=2,3,4."""
    from keelci.stats.attribution import compute_shapley_taylor

    for n_axes in (2, 3, 4):
        all_axes = ["M", "H", "E", "S"][:n_axes]
        masks = [f"{i:0{n_axes}b}" for i in range(1 << n_axes)]
        for seed in (11, 29, 47, 83):
            rng = random.Random(seed * 100 + n_axes)
            outcomes = {
                f"t-{tid}": {m: rng.uniform(-1.0, 1.0) for m in masks}
                for tid in range(4)
            }
            res = compute_shapley_taylor(outcomes, axes=all_axes, total_tasks=10)
            assert res.efficiency_error <= 1e-12
            assert sum(res.phi_disc.values()) == pytest.approx(res.total_delta_disc, abs=1e-12)
            assert sum(res.phi_suite.values()) == pytest.approx(res.total_delta_suite, abs=1e-12)


def test_t2_f2_1_02_pure_additive_game_has_zero_pairwise_interactions() -> None:
    """T2-F2.1-02: Purely additive model sets all pairwise Shapley-Taylor interactions to 0."""
    from keelci.stats.attribution import compute_shapley_taylor

    # v(S) = 0.8 + (-0.2 * M) + (-0.1 * H) + (0.05 * E)
    outcomes = {
        "t1": {
            "000": 0.80,
            "100": 0.60,
            "010": 0.70,
            "001": 0.85,
            "110": 0.50,
            "101": 0.65,
            "011": 0.75,
            "111": 0.55,
        }
    }
    res = compute_shapley_taylor(outcomes, axes=["M", "H", "E"])
    assert lookup_phi(res.phi_disc, {"M"}) == pytest.approx(-0.20, abs=1e-12)
    assert lookup_phi(res.phi_disc, {"H"}) == pytest.approx(-0.10, abs=1e-12)
    assert lookup_phi(res.phi_disc, {"E"}) == pytest.approx(0.05, abs=1e-12)
    assert lookup_phi(res.phi_disc, {"M", "H"}) == pytest.approx(0.0, abs=1e-12)
    assert lookup_phi(res.phi_disc, {"M", "E"}) == pytest.approx(0.0, abs=1e-12)
    assert lookup_phi(res.phi_disc, {"H", "E"}) == pytest.approx(0.0, abs=1e-12)


def test_t2_f2_1_03_pure_interaction_game_puts_all_weight_on_pair() -> None:
    """T2-F2.1-03: Pure AND-gate interaction puts 100% of delta on Phi_{M,H}."""
    from keelci.stats.attribution import compute_shapley_taylor

    outcomes = {
        "t1": {"00": 1.0, "10": 1.0, "01": 1.0, "11": 0.4},
    }
    res = compute_shapley_taylor(outcomes, axes=["M", "H"])
    assert lookup_phi(res.phi_disc, {"M"}) == pytest.approx(0.0, abs=1e-12)
    assert lookup_phi(res.phi_disc, {"H"}) == pytest.approx(0.0, abs=1e-12)
    assert lookup_phi(res.phi_disc, {"M", "H"}) == pytest.approx(-0.6, abs=1e-12)


def test_t2_f2_1_04_missing_cell_mask_raises_value_error() -> None:
    """T2-F2.1-04: Incomplete 2^n cell mask dictionary raises ValueError."""
    from keelci.stats.attribution import compute_shapley_taylor

    incomplete = {"t1": {"00": 1.0, "10": 0.8, "11": 0.5}}  # missing "01"
    with pytest.raises((ValueError, KeyError)):
        compute_shapley_taylor(incomplete, axes=["M", "H"])


def test_t2_f2_1_05_non_finite_cell_outcome_raises_value_error() -> None:
    """T2-F2.1-05: Non-finite NaN or Inf cell outcomes raise ValueError."""
    from keelci.stats.attribution import compute_shapley_taylor

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        outcomes = {"t1": {"00": 1.0, "10": bad_val, "01": 0.9, "11": 0.5}}
        with pytest.raises(ValueError):
            compute_shapley_taylor(outcomes, axes=["M", "H"])


# ---------------------------------------------------------------------------
# F2.2: Clash Flag & Scaling Boundaries — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f2_2_01_exact_clash_flag_boundary_minus_2se_vs_minus_201se() -> None:
    """T2-F2.2-01: Strict Phi_{M,H} < -2 * SE boundary: -2.0*SE is None, -2.01*SE triggers."""
    from keelci.stats.attribution import compute_shapley_taylor

    # For N=2 with values (a - b) and (a + b) (b = 0.125 exact binary float),
    # mean = a and sample SE = b = 0.125.
    exact_boundary = {
        "t1": {"00": 0.0, "10": 0.0, "01": 0.0, "11": -0.375},
        "t2": {"00": 0.0, "10": 0.0, "01": 0.0, "11": -0.125},
    }
    res_eq = compute_shapley_taylor(exact_boundary, axes=["M", "H"])
    assert lookup_phi(res_eq.phi_disc, {"M", "H"}) == pytest.approx(-0.25, abs=1e-12)
    assert lookup_phi(res_eq.se_disc, {"M", "H"}) == pytest.approx(0.125, abs=1e-12)
    assert res_eq.clash_flag is None

    below_boundary = {
        "t1": {"00": 0.0, "10": 0.0, "01": 0.0, "11": -0.37625},
        "t2": {"00": 0.0, "10": 0.0, "01": 0.0, "11": -0.12625},
    }
    res_lt = compute_shapley_taylor(below_boundary, axes=["M", "H"])
    assert lookup_phi(res_lt.phi_disc, {"M", "H"}) == pytest.approx(-0.25125, abs=1e-12)
    assert lookup_phi(res_lt.se_disc, {"M", "H"}) == pytest.approx(0.125, abs=1e-12)
    assert res_lt.clash_flag == "INTERACTION_MODEL_X_HARNESS"


def test_t2_f2_2_02_zero_se_deterministic_negative_mh_triggers_clash() -> None:
    """T2-F2.2-02: Zero SE with strictly negative Phi_{M,H} satisfies Phi_{M,H} < 0."""
    from keelci.stats.attribution import compute_shapley_taylor

    outcomes = {
        "t1": {"00": 1.0, "10": 0.9, "01": 0.9, "11": 0.5},
        "t2": {"00": 1.0, "10": 0.9, "01": 0.9, "11": 0.5},
    }
    res = compute_shapley_taylor(outcomes, axes=["M", "H"], total_tasks=10)
    assert lookup_phi(res.se_disc, {"M", "H"}) == pytest.approx(0.0, abs=1e-12)
    assert lookup_phi(res.phi_disc, {"M", "H"}) == pytest.approx(-0.3, abs=1e-12)
    assert res.clash_flag == "INTERACTION_MODEL_X_HARNESS"


def test_t2_f2_2_03_mh_absent_axes_e_s_gives_clash_flag_none() -> None:
    """T2-F2.2-03: When {M, H} is absent (axes ['E', 'S']), clash_flag stays None."""
    from keelci.stats.attribution import compute_shapley_taylor

    outcomes = {
        "t1": {"00": 1.0, "10": 1.0, "01": 1.0, "11": 0.0},
        "t2": {"00": 1.0, "10": 1.0, "01": 1.0, "11": 0.1},
    }
    res = compute_shapley_taylor(outcomes, axes=["E", "S"], total_tasks=10)
    assert lookup_phi(res.phi_disc, {"E", "S"}) < 0.0
    assert res.clash_flag is None


def test_t2_f2_2_04_n_disc_equal_n_total_vs_1_of_100_scaling() -> None:
    """T2-F2.2-04: Verify exact phi_suite scaling at n_disc == n_total vs 1 / 100."""
    from keelci.stats.attribution import compute_shapley_taylor

    outcomes = {"t1": {"00": 1.0, "10": 0.8, "01": 0.9, "11": 0.4}}
    res_full = compute_shapley_taylor(outcomes, axes=["M", "H"], total_tasks=1)
    assert res_full.phi_suite == pytest.approx(res_full.phi_disc)

    res_sparse = compute_shapley_taylor(outcomes, axes=["M", "H"], total_tasks=100)
    for key, val in res_sparse.phi_disc.items():
        assert res_sparse.phi_suite[key] == pytest.approx(0.01 * val, abs=1e-12)


def test_t2_f2_2_05_total_tasks_less_than_n_disc_raises_value_error() -> None:
    """T2-F2.2-05: total_tasks < len(cell_outcomes_by_task) raises ValueError."""
    from keelci.stats.attribution import compute_shapley_taylor

    outcomes = {
        "t1": {"00": 1.0, "10": 0.8, "01": 0.9, "11": 0.5},
        "t2": {"00": 1.0, "10": 0.7, "01": 0.8, "11": 0.4},
    }
    with pytest.raises(ValueError):
        compute_shapley_taylor(outcomes, axes=["M", "H"], total_tasks=1)


# ---------------------------------------------------------------------------
# F2.3: CUSUM Boundaries & Validation — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f2_3_01_std0_non_positive_raises_value_error() -> None:
    """T2-F2.3-01: Non-positive or NaN std0 raises ValueError in detect_cusum."""
    from keelci.stats.changepoint import detect_cusum

    for bad_std0 in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            detect_cusum([0.0, 1.0], mean0=0.0, std0=bad_std0)


def test_t2_f2_3_02_empty_sequence_raises_value_error() -> None:
    """T2-F2.3-02: Empty sequence raises ValueError or returns untriggered result in CUSUM."""
    from keelci.stats.changepoint import detect_cusum

    try:
        res = detect_cusum([], mean0=0.0, std0=1.0)
    except ValueError:
        return
    assert res.triggered is False
    assert res.max_stat == 0.0
    assert res.trajectory == []


def test_t2_f2_3_03_nan_or_inf_input_raises_value_error() -> None:
    """T2-F2.3-03: NaN or Inf values in sequence raise ValueError in detect_cusum."""
    from keelci.stats.changepoint import detect_cusum

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            detect_cusum([0.0, bad_val, 0.5], mean0=0.0, std0=1.0)


def test_t2_f2_3_04_constant_mean0_series_gives_max_stat_zero_untriggered() -> None:
    """T2-F2.3-04: Constant series equal to mean0 yields max_stat == 0.0 and triggered=False."""
    from keelci.stats.changepoint import detect_cusum

    res = detect_cusum([3.5] * 25, mean0=3.5, std0=1.2)
    assert res.triggered is False
    assert res.max_stat == 0.0
    assert res.alarm_idx is None
    assert res.onset_idx is None
    assert all(val == 0.0 for val in res.trajectory)


def test_t2_f2_3_05_cusum_threshold_boundary_and_reset_behavior() -> None:
    """T2-F2.3-05: S_t < 4.77 does not alarm, S_t > 4.77 alarms, and zero-reset works."""
    from keelci.stats.changepoint import detect_cusum

    # z_0 = 5.26 -> S_0^+ = 5.26 - 0.5 = 4.76 < 4.77 -> untriggered
    res_below = detect_cusum([5.26], mean0=0.0, std0=1.0, k=0.5, h=4.77)
    assert res_below.triggered is False
    assert res_below.max_stat == pytest.approx(4.76, abs=1e-12)

    # Early small blip z_0 = 1.0 -> S_0^+ = 0.5, z_1 = -0.1 -> S_1^+ = max(0, 0.5-0.1-0.5) = 0.0,
    # then step at index 2 (z=5.28 -> S_2^+ = 4.78 > 4.77) gives onset_idx == 2.
    res_reset = detect_cusum([1.0, -0.1, 5.28], mean0=0.0, std0=1.0, k=0.5, h=4.77)
    assert res_reset.triggered is True
    assert res_reset.alarm_idx == 2
    assert res_reset.onset_idx == 2


# ---------------------------------------------------------------------------
# F2.4: EWMA Boundaries & Validation — 5 Tests
# ---------------------------------------------------------------------------


def test_t2_f2_4_01_std0_empty_and_non_finite_inputs_raise_value_error() -> None:
    """T2-F2.4-01: Empty sequence (untriggered/ValueError), non-finite, or std0 <= 0."""
    from keelci.stats.changepoint import detect_ewma

    try:
        empty_res = detect_ewma([], mean0=0.0, std0=1.0)
    except ValueError:
        pass
    else:
        assert empty_res.triggered is False
        assert empty_res.max_stat == 0.0
        assert empty_res.trajectory == []

    bad_cases: list[tuple[list[float], float]] = [
        ([0.0, float("nan")], 1.0),
        ([0.0, float("inf")], 1.0),
        ([0.0, 1.0], 0.0),
        ([0.0, 1.0], -0.5),
    ]
    for values, std0 in bad_cases:
        with pytest.raises(ValueError):
            detect_ewma(values, mean0=0.0, std0=std0)


def test_t2_f2_4_02_invalid_lam_and_l_mult_raise_value_error() -> None:
    """T2-F2.4-02: Invalid lam not in (0, 1] or l_mult <= 0 raise ValueError."""
    from keelci.stats.changepoint import detect_ewma

    for lam, l_mult in (
        (0.0, 2.86),
        (-0.1, 2.86),
        (1.01, 2.86),
        (0.2, 0.0),
        (0.2, -1.0),
    ):
        with pytest.raises(ValueError):
            detect_ewma([0.0, 1.0], mean0=0.0, std0=1.0, lam=lam, l_mult=l_mult)


def test_t2_f2_4_03_lam_1_degenerates_to_shewhart_sigma_1() -> None:
    """T2-F2.4-03: lam=1.0 degenerates to Shewhart z_t with sigma_{Z_t} == 1.0."""
    from keelci.stats.changepoint import detect_ewma

    res_in = detect_ewma([2.80, -2.85, 0.0], mean0=0.0, std0=1.0, lam=1.0, l_mult=2.86)
    assert res_in.triggered is False

    res_out = detect_ewma([0.0, -2.90, 0.0], mean0=0.0, std0=1.0, lam=1.0, l_mult=2.86)
    assert res_out.triggered is True
    assert res_out.alarm_idx == 1
    assert res_out.direction == "down"


def test_t2_f2_4_04_early_step_t0_exact_sigma_z0_equals_lam_check() -> None:
    """T2-F2.4-04: Exact sigma_{Z_0} == lam boundary at t=0 separates 2.85 vs 2.87 sigma."""
    from keelci.stats.changepoint import detect_ewma

    # At t=0: Z_0 = lam * z_0, sigma_{Z_0} = lam, so |Z_0| > l_mult * sigma_{Z_0} iff |z_0| > 2.86.
    res_below = detect_ewma([2.85], mean0=0.0, std0=1.0, lam=0.2, l_mult=2.86)
    assert res_below.triggered is False

    res_above = detect_ewma([2.87], mean0=0.0, std0=1.0, lam=0.2, l_mult=2.86)
    assert res_above.triggered is True
    assert res_above.alarm_idx == 0
    assert res_above.onset_idx == 0


def test_t2_f2_4_05_rapid_mean_reversal_after_small_excursion_stays_in_control() -> None:
    """T2-F2.4-05: Brief mild excursion followed by mean reversal stays below 2.86*sigma_{Z_t}."""
    from keelci.stats.changepoint import detect_ewma

    series = [0.0, 0.0, 1.5, 1.5, 0.0, 0.0, 0.0, 0.0]
    res = detect_ewma(series, mean0=0.0, std0=1.0, lam=0.2, l_mult=2.86)
    assert res.triggered is False
    assert res.alarm_idx is None
    assert res.onset_idx is None
