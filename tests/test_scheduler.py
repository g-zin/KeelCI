"""Unit and mocked integration tests for counterfactual cell scheduler."""

from __future__ import annotations

import ast
import asyncio
import json
import math
import sys
import types
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from keelci.harbor import (
    CounterfactualScheduler,
    CounterfactualScheduleResult,
    HarborCellRunner,
    HarborDependencyError,
    HarborInfraError,
    SchedulerConfigError,
    generate_counterfactual_cells,
    map_lock_diff_to_axes,
    schedule_counterfactual_cells,
)
from keelci.manifest.lockfile import LockDiff, ToolContractDiff
from keelci.manifest.tool_contract import ToolDriftSeverity
from keelci.protocols import (
    AxisCode,
    CellRunnerProtocol,
    CellTaskOutcome,
    CounterfactualCell,
)


class _RecordingCellRunner:
    """Mock CellRunnerProtocol recording (task_id, cell_id) execution order."""

    def __init__(
        self,
        outcomes: Mapping[tuple[str, str], CellTaskOutcome | float] | None = None,
        *,
        fail_on: tuple[str, str] | None = None,
        fail_exc: Exception | None = None,
    ) -> None:
        self.outcomes = dict(outcomes or {})
        self.fail_on = fail_on
        self.fail_exc = fail_exc
        self.calls: list[tuple[str, str]] = []
        self._rep_counts: dict[tuple[str, str], int] = {}

    def run_cell_task(
        self,
        task_id: str,
        cell: CounterfactualCell,
        *,
        baseline_ref: Path | str | None = None,
        candidate_ref: Path | str | None = None,
    ) -> CellTaskOutcome | float:
        key = (task_id, cell.cell_id)
        self.calls.append(key)
        if self.fail_on == key and self.fail_exc is not None:
            raise self.fail_exc
        rep = self._rep_counts.get(key, 0)
        self._rep_counts[key] = rep + 1
        val = self.outcomes.get(key, 0.5)
        if callable(val):
            return val(rep)
        return val


def test_cell_runner_protocol_and_ast_guards() -> None:
    """HarborCellRunner satisfies CellRunnerProtocol; scheduler.py uses lazy imports."""
    assert "harbor" not in sys.modules
    runner = HarborCellRunner()
    assert isinstance(runner, CellRunnerProtocol)

    src_root = Path(__file__).resolve().parents[1] / "src" / "keelci"
    scheduler_path = src_root / "harbor" / "scheduler.py"
    tree = ast.parse(scheduler_path.read_text(encoding="utf-8"), filename=str(scheduler_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "harbor"
                assert not alias.name.startswith("harbor.")
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module != "harbor"
            assert not node.module.startswith("harbor.")


def test_map_lock_diff_to_axes_and_validation() -> None:
    """map_lock_diff_to_axes normalizes tokens and flags into canonical M/H/E/S order."""
    diff_all = LockDiff(
        baseline_lock_sha256="a" * 64,
        candidate_lock_sha256="b" * 64,
        changed_axes=["SCORER", "TOOL_ENV", "HARNESS", "MODEL"],
        scorer_drift_detected=True,
    )
    assert map_lock_diff_to_axes(diff_all) == ("M", "H", "E", "S")
    assert map_lock_diff_to_axes(diff_all, include_scorer=False) == ("M", "H", "E")

    diff_flags = LockDiff(
        baseline_lock_sha256="a" * 64,
        candidate_lock_sha256="b" * 64,
        model_changed=True,
        tool_contract_diffs=[
            ToolContractDiff(
                tool_name="bash",
                wire_schema_changed=True,
                severity=ToolDriftSeverity.CRITICAL_WIRE_SCHEMA_DRIFT,
            )
        ],
    )
    assert map_lock_diff_to_axes(diff_flags) == ("M", "E")

    diff_empty = LockDiff(baseline_lock_sha256="a" * 64, candidate_lock_sha256="b" * 64)
    with pytest.raises(SchedulerConfigError):
        map_lock_diff_to_axes(diff_empty)

    diff_bad_token = LockDiff(
        baseline_lock_sha256="a" * 64,
        candidate_lock_sha256="b" * 64,
        changed_axes=["UNKNOWN_AXIS"],
    )
    with pytest.raises(SchedulerConfigError):
        map_lock_diff_to_axes(diff_bad_token)


@pytest.mark.parametrize(
    ("axes", "expected_count", "expected_order"),
    [
        (["M"], 2, ("M",)),
        (["H", "M"], 4, ("M", "H")),
        (["E", "M", "H"], 8, ("M", "H", "E")),
        (["S", "E", "H", "M"], 16, ("M", "H", "E", "S")),
    ],
)
def test_generate_counterfactual_cells_power_set_and_canonical_order(
    axes: list[AxisCode],
    expected_count: int,
    expected_order: tuple[AxisCode, ...],
) -> None:
    """generate_counterfactual_cells emits 2^n cells in canonical M/H/E/S order."""
    cells = generate_counterfactual_cells(axes)
    assert len(cells) == expected_count
    assert cells[0].axes == expected_order
    assert cells[0].is_baseline is True
    assert cells[0].cell_id == "0" * len(expected_order)
    assert cells[-1].is_candidate is True
    assert cells[-1].cell_id == "1" * len(expected_order)
    assert cells[-1].active_axes == expected_order
    assert cells[-1].axis_assignments == dict.fromkeys(expected_order, 1)


def test_generate_counterfactual_cells_rejects_invalid_axes() -> None:
    """Empty, duplicate, >4, or invalid axes raise SchedulerConfigError."""
    with pytest.raises(SchedulerConfigError):
        generate_counterfactual_cells([])
    with pytest.raises(SchedulerConfigError):
        generate_counterfactual_cells(["M", "M"])
    with pytest.raises(SchedulerConfigError):
        generate_counterfactual_cells(["M", "X"])  # type: ignore[list-item]
    with pytest.raises(SchedulerConfigError):
        generate_counterfactual_cells(["M", "H", "E", "S", "M"])


def test_scheduler_reuses_endpoints_filters_discordant_and_interleaves_round_robin() -> None:
    """Scheduler reuses 00/11, filters discordant tasks, and rotates per-task cell order."""
    task_ids = [f"t{i}" for i in range(10)]
    # Only t1, t4, t7 are discordant (N_disc = 3, N_total = 10)
    baseline_outcomes = {tid: 1.0 if tid in {"t1", "t7"} else 0.5 for tid in task_ids}
    candidate_outcomes = {
        tid: (0.0 if tid == "t1" else (1.0 if tid == "t4" else (0.0 if tid == "t7" else 0.5)))
        for tid in task_ids
    }

    runner = _RecordingCellRunner(
        {
            ("t1", "01"): CellTaskOutcome(reward=0.25, cost_usd=0.10),
            ("t1", "10"): CellTaskOutcome(reward=0.75, cost_usd=0.20),
            ("t4", "01"): CellTaskOutcome(reward=0.80, cost_usd=0.15),
            ("t4", "10"): CellTaskOutcome(reward=0.60, cost_usd=0.15),
            ("t7", "01"): CellTaskOutcome(reward=0.10, cost_usd=0.05),
            ("t7", "10"): CellTaskOutcome(reward=0.90, cost_usd=0.05),
        }
    )
    scheduler = CounterfactualScheduler()
    res = scheduler.schedule_and_run(
        axes=["M", "H"],
        task_ids=task_ids,
        cell_runner=runner,
        baseline_outcomes=baseline_outcomes,
        candidate_outcomes=candidate_outcomes,
        discordant_only=True,
        rotate_round_robin=True,
    )

    assert res.axes == ["M", "H"]
    assert res.cells == ["00", "01", "10", "11"]
    assert res.reused_cells == ["00", "11"]
    assert res.scheduled_cells == ["01", "10"]
    assert res.n_disc == 3
    assert res.n_total == 10
    assert res.discordant_task_ids == ["t1", "t4", "t7"]
    assert res.total_executions == 6
    assert res.total_cost_usd == pytest.approx(0.70)

    # Paired interleaved round-robin order:
    # task 0 -> (01, 10), task 1 -> (10, 01), task 2 -> (01, 10)
    assert res.execution_order == [
        ("t1", "01"),
        ("t1", "10"),
        ("t4", "10"),
        ("t4", "01"),
        ("t7", "01"),
        ("t7", "10"),
    ]
    assert runner.calls == res.execution_order
    # Endpoint cells never called on runner
    assert all(cid not in {"00", "11"} for _, cid in runner.calls)
    # Concordant tasks still retain their reused 00/11 outcomes
    assert res.outcomes_by_task["t0"] == {"00": 0.5, "11": 0.5}


def test_scheduler_full_suite_partial_reuse_zero_disc_and_replicates() -> None:
    """Covers discordant_only=False, n_disc==0, n=1 full reuse, and replicate averaging."""
    scheduler = CounterfactualScheduler()

    # Case 1: n_disc == 0 with discordant_only=True -> zero runner calls
    runner_zero = _RecordingCellRunner()
    res_zero = scheduler.schedule_and_run(
        axes=["M", "H"],
        task_ids=["t1", "t2"],
        cell_runner=runner_zero,
        baseline_outcomes={"t1": 1.0, "t2": 0.0},
        candidate_outcomes={"t1": 1.0, "t2": 0.0},
        discordant_only=True,
    )
    assert res_zero.n_disc == 0
    assert res_zero.n_total == 2
    assert res_zero.reused_cells == ["00", "11"]
    assert res_zero.scheduled_cells == []
    assert res_zero.execution_order == []
    assert runner_zero.calls == []

    # Case 2: discordant_only=False runs all tasks; partial reuse schedules "11" too
    runner_full = _RecordingCellRunner()
    res_full = scheduler.schedule_and_run(
        axes=["M", "H"],
        task_ids=["t1", "t2"],
        cell_runner=runner_full,
        baseline_outcomes={"t1": 1.0, "t2": 1.0},
        candidate_outcomes=None,
        discordant_only=False,
        replicates=3,
    )
    assert res_full.reused_cells == ["00"]
    assert res_full.scheduled_cells == ["01", "10", "11"]
    assert res_full.n_disc == 2
    assert res_full.n_total == 2
    assert res_full.total_executions == 2 * 3 * 3
    assert res_full.outcomes_by_task["t1"]["11"] == pytest.approx(0.5)

    # Case 3: n=1 with both endpoints supplied reuses everything
    res_n1 = scheduler.schedule_and_run(
        axes=["M"],
        task_ids=["t1"],
        cell_runner=_RecordingCellRunner(),
        baseline_outcomes={"t1": 1.0},
        candidate_outcomes={"t1": 0.0},
    )
    assert res_n1.reused_cells == ["0", "1"]
    assert res_n1.scheduled_cells == []
    assert res_n1.total_executions == 0


def test_scheduler_maps_infra_and_config_errors_correctly() -> None:
    """Mid-schedule infra exceptions raise HarborInfraError (Exit 5); invalid values Exit 2."""
    scheduler = CounterfactualScheduler()

    # Exception in CellTaskOutcome metadata -> HarborInfraError
    runner_outcome_infra = _RecordingCellRunner(
        {
            ("t1", "01"): CellTaskOutcome(
                reward=0.0,
                exception_type="SandboxLikelyOutOfMemoryError",
                exception_message="OOM killed",
            )
        }
    )
    with pytest.raises(HarborInfraError):
        scheduler.schedule_and_run(
            axes=["M", "H"],
            task_ids=["t1"],
            cell_runner=runner_outcome_infra,
            baseline_outcomes={"t1": 1.0},
            candidate_outcomes={"t1": 0.0},
        )

    # Raised exception from runner -> HarborInfraError
    runner_exc_infra = _RecordingCellRunner(
        fail_on=("t1", "01"),
        fail_exc=TimeoutError("Harbor sandbox timed out"),
    )
    with pytest.raises(HarborInfraError):
        scheduler.schedule_and_run(
            axes=["M", "H"],
            task_ids=["t1"],
            cell_runner=runner_exc_infra,
            baseline_outcomes={"t1": 1.0},
            candidate_outcomes={"t1": 0.0},
        )

    # Invalid NaN / bool returns from runner -> SchedulerConfigError (Exit 2)
    for bad_reward in (float("nan"), float("inf"), True, -0.1, 1.5):
        runner_bad = _RecordingCellRunner({("t1", "01"): bad_reward})  # type: ignore[dict-item]
        with pytest.raises(SchedulerConfigError):
            scheduler.schedule_and_run(
                axes=["M", "H"],
                task_ids=["t1"],
                cell_runner=runner_bad,
                baseline_outcomes={"t1": 1.0},
                candidate_outcomes={"t1": 0.0},
            )

    # Invalid scheduler config args -> SchedulerConfigError
    with pytest.raises(SchedulerConfigError):
        scheduler.schedule_and_run(
            axes=["M"],
            task_ids=[],
            cell_runner=_RecordingCellRunner(),
        )
    with pytest.raises(SchedulerConfigError):
        scheduler.schedule_and_run(
            axes=["M"],
            task_ids=["t1", "t1"],
            cell_runner=_RecordingCellRunner(),
        )
    with pytest.raises(SchedulerConfigError):
        scheduler.schedule_and_run(
            axes=["M"],
            task_ids=["t1"],
            cell_runner=_RecordingCellRunner(),
            replicates=True,  # type: ignore[arg-type]
        )


def test_harbor_cell_runner_lazy_import_trial_dir_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HarborCellRunner lazy-loads harbor.job, parses Harbor 0.26.0 trial dirs, maps Exit 5."""
    cell = generate_counterfactual_cells(["M", "H"])[1]

    # Missing harbor SDK raises HarborDependencyError
    runner_missing = HarborCellRunner(sdk_module_name="harbor.nonexistent_job_mod")
    with pytest.raises(HarborDependencyError):
        runner_missing.run_cell_task("t1", cell)

    # Lazy harbor.job module returning a Harbor 0.26.0 trial dir on disk
    trial_dir = tmp_path / "trial_01"
    (trial_dir / "verifier").mkdir(parents=True, exist_ok=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "id": "tr_1",
                "task_name": "t1",
                "schema_version": "0.26.0",
                "task_checksum": "sha256:123",
                "agent_result": {"cost_usd": 0.04, "model_usage": {"in": 50}},
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "verifier" / "reward.json").write_text(
        json.dumps({"reward": 0.75, "passed": False}),
        encoding="utf-8",
    )

    harbor_pkg = types.ModuleType("harbor")
    job_mod = types.ModuleType("harbor.job")

    async def _fake_run_cell_task(
        task_id: str,
        cell: CounterfactualCell,
        **_kwargs: Any,
    ) -> Path:
        assert task_id == "t1"
        assert cell.cell_id == "01"
        return trial_dir

    job_mod.run_cell_task = _fake_run_cell_task  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "harbor", harbor_pkg)
    monkeypatch.setitem(sys.modules, "harbor.job", job_mod)

    runner_sdk = HarborCellRunner()
    outcome = runner_sdk.run_cell_task("t1", cell)
    assert outcome.reward == pytest.approx(0.75)
    assert outcome.cost_usd == pytest.approx(0.04)
    assert outcome.trial_id == "tr_1"

    # Injected executor returning Harbor infra dict -> HarborInfraError
    runner_infra = HarborCellRunner(
        job_executor=lambda **_kw: {
            "exception_info": {
                "exception_type": "DockerException",
                "exception_message": "Cannot connect to the Docker daemon",
            }
        }
    )
    with pytest.raises(HarborInfraError):
        runner_infra.run_cell_task("t1", cell)

    # Injected executor returning bool reward -> SchedulerConfigError
    runner_bool = HarborCellRunner(job_executor=lambda **_kw: {"reward": True})
    with pytest.raises(SchedulerConfigError):
        runner_bool.run_cell_task("t1", cell)


def test_counterfactual_schedule_result_strict_model() -> None:
    """CounterfactualScheduleResult rejects NaN, bool, and extra fields."""
    with pytest.raises(ValidationError):
        CounterfactualScheduleResult(
            axes=["M"],
            cells=["0", "1"],
            task_ids=["t1"],
            n_disc=0,
            n_total=1,
            outcomes_by_task={"t1": {"0": float("nan")}},
        )
    with pytest.raises(ValidationError):
        CounterfactualScheduleResult(
            axes=["M"],
            cells=["0", "1"],
            task_ids=["t1"],
            n_disc=True,  # type: ignore[arg-type]
            n_total=1,
        )
    with pytest.raises(ValidationError):
        CounterfactualScheduleResult(
            axes=["M"],
            cells=["0", "1"],
            task_ids=["t1"],
            n_disc=0,
            n_total=1,
            total_cost_usd=-0.0,
            extra_bad=1,  # type: ignore[call-arg]
        )

    ok = CounterfactualScheduleResult(
        axes=["M"],
        cells=["0", "1"],
        task_ids=["t1"],
        n_disc=0,
        n_total=1,
        outcomes_by_task={"t1": {"0": -0.0}},
        total_cost_usd=-0.0,
    )
    assert math.copysign(1.0, ok.total_cost_usd) > 0.0
    assert math.copysign(1.0, ok.outcomes_by_task["t1"]["0"]) > 0.0


def test_harbor_cell_runner_verifier_rewards_passed_and_metric_key(tmp_path: Path) -> None:
    """HarborCellRunner supports {'passed': bool, '<metric>': float} in dict and disk outputs."""
    cell = generate_counterfactual_cells(["M", "H"])[1]

    # Dict return with {"passed": True, "acc": 0.8}
    runner_dict = HarborCellRunner(
        job_executor=lambda **_kw: {"verifier_result": {"rewards": {"passed": True, "acc": 0.8}}}
    )
    out_dict = runner_dict.run_cell_task("t1", cell)
    assert out_dict.reward == pytest.approx(0.8)

    # Disk trial_dir result.json fallback with {"passed": True, "acc": 0.8}
    trial_dir = tmp_path / "trial_passed_acc"
    trial_dir.mkdir()
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "id": "tr_acc",
                "task_name": "t1",
                "verifier_result": {"rewards": {"passed": True, "acc": 0.8}},
            }
        ),
        encoding="utf-8",
    )
    runner_disk = HarborCellRunner(job_executor=lambda **_kw: trial_dir)
    out_disk = runner_disk.run_cell_task("t1", cell)
    assert out_disk.reward == pytest.approx(0.8)

    # Non-bool 'passed', bool metric value, and out-of-range/non-finite metric values fail
    for bad_rewards in (
        {"passed": "yes", "acc": 0.8},
        {"passed": True, "acc": True},
        {"passed": True, "acc": 1.5},
        {"passed": True},
    ):
        bad_runner = HarborCellRunner(
            job_executor=lambda _r=bad_rewards, **_kw: {"verifier_result": {"rewards": _r}}
        )
        with pytest.raises(SchedulerConfigError):
            bad_runner.run_cell_task("t1", cell)


def test_harbor_cell_runner_top_level_infra_and_negative_cost(tmp_path: Path) -> None:
    """Top-level exception_type/error raises Exit 5; negative cost_usd raises Exit 2."""
    cell = generate_counterfactual_cells(["M", "H"])[1]

    # Top-level exception_type in dict return -> HarborInfraError (Exit 5)
    runner_dict_oom = HarborCellRunner(
        job_executor=lambda **_kw: {
            "exception_type": "CudaOutOfMemoryError",
            "exception_message": "OOM",
            "reward": 0.0,
        }
    )
    with pytest.raises(HarborInfraError):
        runner_dict_oom.run_cell_task("t1", cell)

    # Top-level error string in dict return -> HarborInfraError (Exit 5)
    runner_dict_err = HarborCellRunner(
        job_executor=lambda **_kw: {"error": "Docker daemon unreachable", "reward": 0.0}
    )
    with pytest.raises(HarborInfraError):
        runner_dict_err.run_cell_task("t1", cell)

    # Top-level CancelledError is NOT infra error
    runner_cancel = HarborCellRunner(
        job_executor=lambda **_kw: {"exception_type": "CancelledError", "reward": 0.0}
    )
    assert runner_cancel.run_cell_task("t1", cell).reward == 0.0

    # Top-level exception_type in disk result.json (before TrialResult.model_validate) -> Exit 5
    oom_dir = tmp_path / "trial_top_oom"
    oom_dir.mkdir()
    (oom_dir / "result.json").write_text(
        json.dumps(
            {
                "id": "tr_oom",
                "task_name": "t1",
                "exception_type": "CudaOutOfMemoryError",
                "exception_message": "OOM",
            }
        ),
        encoding="utf-8",
    )
    runner_disk_oom = HarborCellRunner(job_executor=lambda **_kw: oom_dir)
    with pytest.raises(HarborInfraError):
        runner_disk_oom.run_cell_task("t1", cell)

    # Negative cost_usd on CellTaskOutcome, dict return, and disk result.json -> Exit 2
    runner_neg_outcome = HarborCellRunner(
        job_executor=lambda **_kw: CellTaskOutcome(reward=0.5, cost_usd=-1.0)
    )
    with pytest.raises(SchedulerConfigError):
        runner_neg_outcome.run_cell_task("t1", cell)

    runner_neg_dict = HarborCellRunner(
        job_executor=lambda **_kw: {"reward": 0.5, "cost_usd": -0.01}
    )
    with pytest.raises(SchedulerConfigError):
        runner_neg_dict.run_cell_task("t1", cell)

    neg_cost_dir = tmp_path / "trial_neg_cost"
    (neg_cost_dir / "verifier").mkdir(parents=True)
    (neg_cost_dir / "result.json").write_text(
        json.dumps(
            {
                "id": "tr_neg",
                "task_name": "t1",
                "agent_result": {"cost_usd": -0.5},
            }
        ),
        encoding="utf-8",
    )
    (neg_cost_dir / "verifier" / "reward.json").write_text(
        json.dumps({"reward": 0.5}),
        encoding="utf-8",
    )
    runner_neg_disk = HarborCellRunner(job_executor=lambda **_kw: neg_cost_dir)
    with pytest.raises(SchedulerConfigError):
        runner_neg_disk.run_cell_task("t1", cell)


def test_harbor_cell_runner_async_executor_inside_running_event_loop() -> None:
    """Async job_executor works inside an already-running event loop without warnings."""
    cell = generate_counterfactual_cells(["M", "H"])[1]

    async def _async_ok(**_kwargs: Any) -> CellTaskOutcome:
        await asyncio.sleep(0)
        return CellTaskOutcome(reward=0.9, cost_usd=0.05)

    async def _async_fail(**_kwargs: Any) -> CellTaskOutcome:
        await asyncio.sleep(0)
        raise RuntimeError("async executor failure")

    async def _driver() -> CellTaskOutcome:
        runner_ok = HarborCellRunner(job_executor=_async_ok)
        out = runner_ok.run_cell_task("t1", cell)
        runner_err = HarborCellRunner(job_executor=_async_fail)
        with pytest.raises(HarborInfraError):
            runner_err.run_cell_task("t1", cell)
        return out

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        outcome = asyncio.run(_driver())
    assert outcome.reward == pytest.approx(0.9)
    assert outcome.cost_usd == pytest.approx(0.05)
    assert not [w for w in caught if "was never awaited" in str(w.message)]


def test_schedule_counterfactual_cells_reconciles_axes_changed_axes_and_lock_diff() -> None:
    """Conflicting or invalid axes/changed_axes/lock_diff raise SchedulerConfigError."""
    diff_model = LockDiff(
        baseline_lock_sha256="a" * 64,
        candidate_lock_sha256="b" * 64,
        changed_axes=["MODEL"],
        model_changed=True,
    )
    diff_model_scorer = LockDiff(
        baseline_lock_sha256="a" * 64,
        candidate_lock_sha256="b" * 64,
        changed_axes=["MODEL", "SCORER"],
        model_changed=True,
        scorer_drift_detected=True,
    )

    # 1. lock_diff vs axes conflict
    with pytest.raises(SchedulerConfigError):
        schedule_counterfactual_cells(
            task_ids=["t1"],
            runner=lambda m, t: 0.5,
            lock_diff=diff_model,
            axes=["HARNESS"],
        )

    # 2. lock_diff vs changed_axes conflict
    with pytest.raises(SchedulerConfigError):
        schedule_counterfactual_cells(
            task_ids=["t1"],
            runner=lambda m, t: 0.5,
            lock_diff=diff_model,
            changed_axes=["H"],
        )

    # 3. Invalid or duplicate axes alongside lock_diff must not be skipped
    for bad_axes in (["BOGUS_INVALID"], [""], ["M", "M"]):
        with pytest.raises(SchedulerConfigError):
            schedule_counterfactual_cells(
                task_ids=["t1"],
                runner=lambda m, t: 0.5,
                lock_diff=diff_model,
                axes=bad_axes,
            )

    # 4. include_scorer=False conflicts with axes=["M", "S"]
    with pytest.raises(SchedulerConfigError):
        schedule_counterfactual_cells(
            task_ids=["t1"],
            runner=lambda m, t: 0.5,
            lock_diff=diff_model_scorer,
            axes=["M", "S"],
            include_scorer=False,
        )

    # 5. axes vs changed_axes conflict without lock_diff
    with pytest.raises(SchedulerConfigError):
        schedule_counterfactual_cells(
            task_ids=["t1"],
            runner=lambda m, t: 0.5,
            axes=["M"],
            changed_axes=["H"],
        )
    with pytest.raises(SchedulerConfigError):
        schedule_counterfactual_cells(
            task_ids=["t1"],
            runner=lambda m, t: 0.5,
            axes=["M"],
            changed_axes=["BOGUS_INVALID"],
        )

    # 6. Equivalent full/short axis names in any order reconcile cleanly
    res = schedule_counterfactual_cells(
        task_ids=["t1"],
        runner=lambda m, t: 0.5,
        lock_diff=LockDiff(
            baseline_lock_sha256="a" * 64,
            candidate_lock_sha256="b" * 64,
            changed_axes=["MODEL", "HARNESS"],
            model_changed=True,
            harness_changed=True,
        ),
        axes=["H", "M"],
        changed_axes=["MODEL", "HARNESS"],
    )
    assert res.axes == ["M", "H"]
    assert res.total_executions == 4


def test_schedule_counterfactual_cells_wraps_malformed_lock_diff_mapping() -> None:
    """Malformed Mapping lock_diff raises SchedulerConfigError instead of ValidationError."""
    with pytest.raises(SchedulerConfigError):
        schedule_counterfactual_cells(
            task_ids=["t1"],
            runner=lambda m, t: 0.5,
            lock_diff={"bogus_key": 123},
        )
    with pytest.raises(SchedulerConfigError):
        schedule_counterfactual_cells(
            task_ids=["t1"],
            runner=lambda m, t: 0.5,
            lock_diff="not-a-lock-diff",  # type: ignore[arg-type]
        )


def test_scheduler_rejects_str_bytes_none_sequences() -> None:
    """String, bytes, bytearray, and None sequences raise SchedulerConfigError."""
    runner = _RecordingCellRunner()
    scheduler = CounterfactualScheduler()

    for bad_axes in ("MH", b"MH", bytearray(b"MH")):
        with pytest.raises(SchedulerConfigError):
            generate_counterfactual_cells(bad_axes)  # type: ignore[arg-type]
        with pytest.raises(SchedulerConfigError):
            scheduler.schedule_and_run(
                task_ids=["t1"],
                cell_runner=runner,
                axes=bad_axes,  # type: ignore[arg-type]
            )
        with pytest.raises(SchedulerConfigError):
            schedule_counterfactual_cells(
                task_ids=["t1"],
                runner=runner,
                axes=bad_axes,  # type: ignore[arg-type]
            )
        with pytest.raises(SchedulerConfigError):
            schedule_counterfactual_cells(
                task_ids=["t1"],
                runner=runner,
                changed_axes=bad_axes,  # type: ignore[arg-type]
            )

    for bad_tasks in ("task-01", "", b"t1", bytearray(b"t1"), None):
        with pytest.raises(SchedulerConfigError):
            scheduler.schedule_and_run(
                task_ids=bad_tasks,  # type: ignore[arg-type]
                cell_runner=runner,
                axes=["M", "H"],
            )
        with pytest.raises(SchedulerConfigError):
            schedule_counterfactual_cells(
                task_ids=bad_tasks,  # type: ignore[arg-type]
                runner=runner,
                axes=["M", "H"],
                baseline_outcomes={"t1": 1.0},
                candidate_outcomes={"t1": 0.0},
            )


def test_schedule_counterfactual_cells_empty_task_ids_endpoint_inference() -> None:
    """Empty task_ids infers only from valid Matching endpoint mappings with identical keys."""
    # Mismatched keys -> SchedulerConfigError
    with pytest.raises(SchedulerConfigError):
        schedule_counterfactual_cells(
            task_ids=[],
            runner=lambda m, t: 0.5,
            axes=["M", "H"],
            baseline_outcomes={"t1": 1.0},
            candidate_outcomes={"t2": 0.0},
        )
    with pytest.raises(SchedulerConfigError):
        schedule_counterfactual_cells(
            task_ids=[],
            runner=lambda m, t: 0.5,
            axes=["M", "H"],
            baseline_outcomes={"t1": 1.0},
            candidate_outcomes={"t1": 0.0, "t2": 1.0},
        )

    # Non-Mapping or empty endpoint -> SchedulerConfigError
    with pytest.raises(SchedulerConfigError):
        schedule_counterfactual_cells(
            task_ids=[],
            runner=lambda m, t: 0.5,
            axes=["M", "H"],
            baseline_outcomes=[("t1", 1.0)],  # type: ignore[arg-type]
            candidate_outcomes={"t1": 0.0},
        )
    with pytest.raises(SchedulerConfigError):
        schedule_counterfactual_cells(
            task_ids=[],
            runner=lambda m, t: 0.5,
            axes=["M", "H"],
            baseline_outcomes={"t1": 1.0},
            candidate_outcomes={},
        )

    # Identical keys (including whitespace-stripped) -> succeeds cleanly
    res = schedule_counterfactual_cells(
        task_ids=[],
        runner=lambda m, t: 0.5,
        axes=["M", "H"],
        baseline_outcomes={" t1 ": 1.0, "t2": 1.0},
        candidate_outcomes={"t1": 0.0, "t2": 1.0},
    )
    assert res.task_ids == ["t1", "t2"]
    assert res.discordant_task_ids == ["t1"]
    assert res.n_disc == 1
    assert res.n_total == 2
    assert res.total_executions == 2


def test_scheduler_validates_cell_runner_when_n_disc_zero() -> None:
    """Invalid cell_runner raises SchedulerConfigError even when n_disc == 0."""
    class _BrokenRunnerAttr:
        run_cell_task = 123

    for bad_runner in (object(), "not-a-runner", 42, _BrokenRunnerAttr()):
        with pytest.raises(SchedulerConfigError):
            CounterfactualScheduler().schedule_and_run(
                task_ids=["t1"],
                cell_runner=bad_runner,  # type: ignore[arg-type]
                axes=["M", "H"],
                baseline_outcomes={"t1": 1.0},
                candidate_outcomes={"t1": 1.0},
                discordant_only=True,
            )
        with pytest.raises(SchedulerConfigError):
            schedule_counterfactual_cells(
                task_ids=["t1"],
                runner=bad_runner,  # type: ignore[arg-type]
                axes=["M", "H"],
                baseline_outcomes={"t1": 1.0},
                candidate_outcomes={"t1": 1.0},
                discordant_only=True,
            )
