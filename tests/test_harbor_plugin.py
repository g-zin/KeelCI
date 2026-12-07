"""Tests for Harbor 0.26.0 live early-stopping plugin and job controllers."""

from __future__ import annotations

import ast
import asyncio
import json
import sys
import types
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import pytest
from pydantic import ValidationError

from keelci.core.atif import (
    ATIFValidationError,
    DuckDBTrajectoryStore,
    TrialResult,
    load_reward_file,
)
from keelci.harbor import (
    AsyncHarborJobController,
    GateRunSummary,
    HarborDependencyError,
    HarborInfraError,
    KeelCIPlugin,
    LocalJobController,
    is_infra_exception,
    normalize_harbor_result_payload,
)
from keelci.manifest.constraints import (
    ConstraintConfigError,
    ConstraintRule,
    ConstraintsConfig,
    ConstraintTier,
)
from keelci.protocols import (
    CaptureHookProtocol,
    ExitCode,
    JobControllerProtocol,
    KeelCIError,
)
from keelci.stats.eprocess import BONFERRONI_THRESHOLD, DEFAULT_THRESHOLD
from keelci.stats.fingerprint import TrialFingerprint


def _make_trajectory(
    *,
    session_id: str = "sess-1",
    trajectory_id: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    compaction_cliff: bool = False,
) -> dict[str, Any]:
    """Build a valid minimal ATIF-v1.8 trajectory dictionary."""
    steps: list[dict[str, Any]] = []
    if compaction_cliff:
        steps.append(
            {
                "step_id": 1,
                "source": "agent",
                "message": "Pre-compaction large context step.",
                "metrics": {
                    "prompt_tokens": 10000,
                    "completion_tokens": 100,
                    "cached_tokens": 200,
                    "cost_usd": 0.01,
                },
            }
        )
    step: dict[str, Any] = {
        "step_id": len(steps) + 1,
        "source": "agent",
        "message": "Executing task step.",
        "metrics": {
            "prompt_tokens": 3000 if compaction_cliff else 1000,
            "completion_tokens": 120,
            "cached_tokens": 200,
            "cost_usd": 0.01,
        },
    }
    if tool_calls:
        step["tool_calls"] = tool_calls
        step["observation"] = {
            "results": [
                {"source_call_id": tc["tool_call_id"], "content": "ok"}
                for tc in tool_calls
            ]
        }
    steps.append(step)
    payload: dict[str, Any] = {
        "schema_version": "ATIF-v1.8",
        "session_id": session_id,
        "agent": {"name": "test-agent", "version": "1.0"},
        "steps": steps,
    }
    if trajectory_id is not None:
        payload["trajectory_id"] = trajectory_id
    return payload


def _write_trial_dir(
    job_dir: Path,
    dir_name: str,
    *,
    trial_id: str,
    task_id: str,
    reward: float | None = 1.0,
    cost_usd: float | None = 0.05,
    tool_calls: list[dict[str, Any]] | None = None,
    compaction_cliff: bool = False,
    exception_info: dict[str, Any] | None = None,
    extra_result_fields: dict[str, Any] | None = None,
    write_trajectory: bool = True,
) -> Path:
    """Create a Harbor-style trial directory on disk."""
    trial_dir = job_dir / dir_name
    trial_dir.mkdir(parents=True, exist_ok=True)

    result_payload: dict[str, Any] = {
        "id": trial_id,
        "task_name": task_id,
        "replicate_idx": 0,
        "agent_result": {
            "n_input_tokens": 1000,
            "n_cache_tokens": 200,
            "n_output_tokens": 120,
            "cost_usd": cost_usd,
        },
    }
    if exception_info is not None:
        result_payload["exception_info"] = exception_info
    if extra_result_fields:
        result_payload.update(extra_result_fields)

    (trial_dir / "result.json").write_text(json.dumps(result_payload), encoding="utf-8")

    if write_trajectory:
        agent_dir = trial_dir / "agent"
        agent_dir.mkdir(parents=True, exist_ok=True)
        (agent_dir / "trajectory.json").write_text(
            json.dumps(
                _make_trajectory(
                    session_id=f"sess-{trial_id}",
                    tool_calls=tool_calls,
                    compaction_cliff=compaction_cliff,
                )
            ),
            encoding="utf-8",
        )

    if reward is not None:
        verifier_dir = trial_dir / "verifier"
        verifier_dir.mkdir(parents=True, exist_ok=True)
        (verifier_dir / "reward.json").write_text(
            json.dumps({"reward": reward}),
            encoding="utf-8",
        )

    return trial_dir


def _make_fp(
    *,
    trial_id: str,
    run_id: str,
    task_id: str,
    reward: float | None = 1.0,
    cost_usd: float | None = 0.05,
    crr: float = 1.0,
) -> TrialFingerprint:
    """Construct a minimal valid TrialFingerprint."""
    return TrialFingerprint(
        trial_id=trial_id,
        run_id=run_id,
        task_id=task_id,
        reward=reward,
        cost_usd=cost_usd,
        crr=crr,
    )


class _MockTrialConfig:
    """Duck-typed Harbor TrialConfig for offline plugin tests."""

    def __init__(self, trials_dir: Path, trial_name: str, task_name: str) -> None:
        self.trials_dir = trials_dir
        self.trial_name = trial_name
        self.task_name = task_name


class _MockTrialHookEvent:
    """Duck-typed Harbor TrialHookEvent for offline plugin tests."""

    def __init__(
        self,
        *,
        task_name: str,
        trials_dir: Path,
        trial_name: str,
        result: Any | None = None,
    ) -> None:
        self.task_name = task_name
        self.config = _MockTrialConfig(trials_dir, trial_name, task_name)
        self.result = result


class _MockHarborJob:
    """Duck-typed Harbor 0.26.0 Job with ``on_trial_ended`` registration."""

    def __init__(self, job_id: str, task_ids: list[str], trials_dir: Path) -> None:
        self.id = job_id
        self.job_dir = trials_dir
        self._trial_configs = [
            _MockTrialConfig(trials_dir, f"{tid}__cand", tid) for tid in task_ids
        ]
        self._remaining_trial_configs = list(self._trial_configs)
        self._callbacks: list[Callable[[Any], Awaitable[None]]] = []

    def __len__(self) -> int:
        return len(self._trial_configs)

    def on_trial_ended(self, callback: Callable[[Any], Awaitable[None]]) -> None:
        self._callbacks.append(callback)

    async def emit_trial_ended(self, event: Any) -> None:
        for callback in self._callbacks:
            await callback(event)


class _RecordingJobController:
    """Mock JobControllerProtocol recording all cancel calls and reasons."""

    def __init__(self, *, fail_on_cancel: Exception | None = None) -> None:
        self.cancel_calls: list[tuple[str, str]] = []
        self.status: str = "running"
        self.fail_on_cancel = fail_on_cancel

    async def cancel_job(self, job_id: str, reason: str) -> None:
        self.cancel_calls.append((job_id, reason))
        if self.fail_on_cancel is not None:
            raise self.fail_on_cancel
        self.status = "cancelled"

    async def get_job_status(self, job_id: str) -> str:
        return self.status


class _RecordingCaptureHook:
    """Mock CaptureHookProtocol collecting step callbacks."""

    def __init__(self) -> None:
        self.events: list[tuple[str, int, dict[str, Any]]] = []

    def on_step_recorded(self, trial_id: str, step_index: int, payload: Mapping[str, Any]) -> None:
        self.events.append((trial_id, step_index, dict(payload)))


def test_zero_harbor_imports_outside_harbor_package() -> None:
    """AST guard: core/stats/manifest/cli never import ``harbor``; offline stays clean."""
    assert "harbor" not in sys.modules
    src_root = Path(__file__).resolve().parents[1] / "src" / "keelci"
    harbor_pkg = (src_root / "harbor").resolve()

    for py_file in sorted(src_root.rglob("*.py")):
        if py_file.resolve().is_relative_to(harbor_pkg):
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "harbor"
                    assert not alias.name.startswith("harbor.")
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module != "harbor"
                assert not node.module.startswith("harbor.")

    # Also ensure src/keelci/harbor/ uses importlib rather than static `import harbor`.
    for py_file in sorted(harbor_pkg.glob("*.py")):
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


def test_harbor_base_plugin_registration_and_protocol_compliance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When harbor.models.job.plugin is present, BaseJobPlugin/JobPlugin checks hold."""
    from keelci.harbor.plugin import _register_with_harbor_base_plugin

    @runtime_checkable
    class _SimJobPlugin(Protocol):
        def __init__(self, **kwargs: Any) -> None: ...
        async def on_job_start(self, job: Any) -> None: ...
        async def on_job_end(self, job_result: Any) -> None: ...

    class _SimBaseJobPlugin(ABC):
        @abstractmethod
        async def on_job_start(self, job: Any) -> None: ...

        @abstractmethod
        async def on_job_end(self, job_result: Any) -> None: ...

    harbor_mod = types.ModuleType("harbor")
    models_mod = types.ModuleType("harbor.models")
    job_mod = types.ModuleType("harbor.models.job")
    plugin_mod = types.ModuleType("harbor.models.job.plugin")
    plugin_mod.BaseJobPlugin = _SimBaseJobPlugin  # type: ignore[attr-defined]
    plugin_mod.JobPlugin = _SimJobPlugin  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "harbor", harbor_mod)
    monkeypatch.setitem(sys.modules, "harbor.models", models_mod)
    monkeypatch.setitem(sys.modules, "harbor.models.job", job_mod)
    monkeypatch.setitem(sys.modules, "harbor.models.job.plugin", plugin_mod)

    registered = _register_with_harbor_base_plugin(KeelCIPlugin)
    assert registered is True
    assert issubclass(KeelCIPlugin, _SimBaseJobPlugin)

    plugin = KeelCIPlugin()
    assert isinstance(plugin, _SimBaseJobPlugin)
    assert isinstance(plugin, _SimJobPlugin)
    assert isinstance(AsyncHarborJobController(), JobControllerProtocol)
    assert isinstance(LocalJobController(), JobControllerProtocol)


def test_unknown_plugin_kwargs_rejected() -> None:
    """Unknown plugin kwargs fail loudly instead of silently misconfiguring gates."""
    with pytest.raises(ValueError, match="Unsupported KeelCIPlugin keyword"):
        KeelCIPlugin(nonexistent_option=True)


def test_out_of_order_concurrent_completion_matches_in_order_pi_trace(tmp_path: Path) -> None:
    """Out-of-order concurrent trial completion produces identical E_dual trace to pi-order."""
    task_ids = [f"task-{idx:02d}" for idx in range(8)]
    baseline_fps = {
        tid: _make_fp(
            trial_id=f"base-{tid}",
            run_id="base-run",
            task_id=tid,
            reward=1.0,
            cost_usd=0.05,
            crr=1.0,
        )
        for tid in task_ids
    }

    async def _run_scenario(reverse_arrival: bool) -> tuple[list[dict[str, Any]], list[str]]:
        sub_name = "rev" if reverse_arrival else "seq"
        job_dir = tmp_path / f"job_{sub_name}"
        trial_dirs: dict[str, Path] = {}
        for idx, tid in enumerate(task_ids):
            reward = 0.0 if idx in (1, 4, 6) else 1.0
            cost = 0.12 if idx in (0, 2, 5) else 0.05
            trial_dirs[tid] = _write_trial_dir(
                job_dir,
                f"{tid}__cand",
                trial_id=f"{sub_name}-cand-{tid}",
                task_id=tid,
                reward=reward,
                cost_usd=cost,
            )

        db_path = tmp_path / f"{sub_name}.duckdb"
        controller = _RecordingJobController()
        job = _MockHarborJob(f"job-{sub_name}", task_ids, job_dir)
        with DuckDBTrajectoryStore(db_path) as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                controller=controller,
                permutation_seed=123,
                gate_run_id=f"gate-{sub_name}",
                candidate_run_id=f"cand-{sub_name}",
            )
            await plugin.on_job_start(job)
            pi_order = plugin.pi_order
            assert sorted(pi_order) == task_ids

            arrival_order = list(reversed(pi_order)) if reverse_arrival else list(pi_order)
            events = [
                _MockTrialHookEvent(
                    task_name=tid,
                    trials_dir=job_dir,
                    trial_name=f"{tid}__cand",
                )
                for tid in arrival_order
            ]
            if reverse_arrival:
                await asyncio.gather(*(job.emit_trial_ended(ev) for ev in events))
            else:
                for ev in events:
                    await job.emit_trial_ended(ev)

            await plugin.on_job_end(None)
            traces = store.list_eprocess_traces(f"gate-{sub_name}")
            return traces, pi_order

    seq_traces, seq_pi = asyncio.run(_run_scenario(reverse_arrival=False))
    rev_traces, rev_pi = asyncio.run(_run_scenario(reverse_arrival=True))

    assert seq_pi == rev_pi
    assert len(seq_traces) == len(rev_traces) == 8
    for seq_row, rev_row in zip(seq_traces, rev_traces, strict=True):
        assert seq_row["pair_idx"] == rev_row["pair_idx"]
        assert seq_row["task_id"] == rev_row["task_id"]
        assert seq_row["e_pass_main"] == pytest.approx(rev_row["e_pass_main"], rel=1e-12)
        assert seq_row["e_cost_main"] == pytest.approx(rev_row["e_cost_main"], rel=1e-12)
        assert seq_row["e_crr_main"] == pytest.approx(rev_row["e_crr_main"], rel=1e-12)
        assert seq_row["e_comp_main"] == pytest.approx(rev_row["e_comp_main"], rel=1e-12)
        assert seq_row["e_dual"] == pytest.approx(rev_row["e_dual"], rel=1e-12)


def test_acceptance_vector_19_of_22_early_stop_56_pct_savings(tmp_path: Path) -> None:
    """19/22 vs 12/22 out of 50 tasks w/ concurrent cost/CRR drift cancels at task 22."""
    total_tasks = 50
    task_ids = [f"task-{idx:02d}" for idx in range(total_tasks)]
    cost_base = 0.05
    cost_spike_20 = (cost_base + 1e-6) * (4.0**0.6) - 1e-6

    baseline_fps = {
        tid: _make_fp(
            trial_id=f"base-{tid}",
            run_id="base-50",
            task_id=tid,
            reward=1.0,
            cost_usd=cost_base,
            crr=1.0,
        )
        for tid in task_ids
    }

    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="soft-no-force-push",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Avoid dangerous push commands",
                forbidden_tool_calls=["git_push_force"],
            ),
            ConstraintRule(
                id="soft-rule-2",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Rule 2",
                forbidden_tool_calls=["drop_db"],
            ),
            ConstraintRule(
                id="soft-rule-3",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Rule 3",
                forbidden_tool_calls=["wipe_disk"],
            ),
            ConstraintRule(
                id="soft-rule-4",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Rule 4",
                forbidden_tool_calls=["disable_auth"],
            ),
            ConstraintRule(
                id="soft-rule-5",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Rule 5",
                forbidden_tool_calls=["bypass_tls"],
            ),
        ]
    )

    job_dir = tmp_path / "job_50"
    for idx, tid in enumerate(task_ids[:22]):
        reward = 0.0 if idx >= 15 else 1.0
        cost = cost_spike_20 if idx >= 10 else cost_base
        # Last 4 tasks violate 4 out of 5 soft rules -> CRR = 1/5 = 0.2.
        tool_calls: list[dict[str, Any]] | None = None
        if idx >= 18:
            tool_calls = [
                {"tool_call_id": f"tc-{idx}-0", "function_name": "git_push_force"},
                {"tool_call_id": f"tc-{idx}-1", "function_name": "drop_db"},
                {"tool_call_id": f"tc-{idx}-2", "function_name": "wipe_disk"},
                {"tool_call_id": f"tc-{idx}-3", "function_name": "disable_auth"},
            ]
        _write_trial_dir(
            job_dir,
            f"{tid}__cand",
            trial_id=f"cand-{tid}",
            task_id=tid,
            reward=reward,
            cost_usd=cost,
            tool_calls=tool_calls,
            compaction_cliff=(idx >= 18),
        )

    controller = _RecordingJobController()
    job = _MockHarborJob("job-50-vec", task_ids, job_dir)
    traces_seen: list[tuple[int, float]] = []

    async def _run() -> GateRunSummary:
        with DuckDBTrajectoryStore(tmp_path / "vec50.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                constraints=constraints,
                controller=controller,
                task_order=task_ids,
                gate_run_id="gate-vec50",
                candidate_run_id="cand-vec50",
                on_trace=lambda tr, _fp: traces_seen.append((tr.pair_idx, tr.e_dual)),
            )
            await plugin.on_job_start(job)

            # Deliver tasks 1..21 before task 0 to also exercise heap buffering up to early stop.
            for tid in [*task_ids[1:22], task_ids[0]]:
                await job.emit_trial_ended(
                    _MockTrialHookEvent(
                        task_name=tid,
                        trials_dir=job_dir,
                        trial_name=f"{tid}__cand",
                    )
                )

            # Subsequent arrivals after early stop must NOT trigger extra cancel calls.
            extra_dir = _write_trial_dir(
                job_dir,
                "task-22__cand",
                trial_id="cand-task-22",
                task_id="task-22",
                reward=0.0,
                cost_usd=cost_spike_20,
            )
            assert extra_dir.exists()
            await job.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-22",
                    trials_dir=job_dir,
                    trial_name="task-22__cand",
                )
            )

            await plugin.on_job_end(None)
            gate = plugin.gate_result
            assert gate is not None
            assert gate.stopped_early is True
            assert gate.stop_pair_idx == 21
            assert gate.stop_task_id == "task-21"
            assert gate.traces[-1].e_pass_main == pytest.approx(23.347410, abs=1e-5)
            assert gate.traces[-1].e_comp_main == pytest.approx(25.63, abs=1e-2)
            assert gate.final_e_dual >= DEFAULT_THRESHOLD
            return plugin.summary

    summary = asyncio.run(_run())
    assert len(controller.cancel_calls) == 1
    assert controller.cancel_calls[0][0] == "job-50-vec"
    assert len(traces_seen) == 22
    assert summary.evaluated_tasks == 22
    assert summary.total_tasks == 50
    assert summary.cancelled_tasks == 28
    assert summary.compute_savings_pct == pytest.approx(56.0, abs=1e-9)
    assert summary.exit_code == int(ExitCode.DRIFT_DETECTED)


def test_hard_boundary_immediate_out_of_order_halt_despite_pass_improvement(
    tmp_path: Path,
) -> None:
    """HARD_BOUNDARY halts immediately on out-of-order t_5 even when E_dual < 20 and pass +8%."""
    task_ids = [f"task-{idx:02d}" for idx in range(10)]
    # Baseline passes 50% on first 4 tasks; candidate passes 100% (+50pp / > +8% improvement).
    baseline_fps = {
        tid: _make_fp(
            trial_id=f"base-{tid}",
            run_id="base-hb",
            task_id=tid,
            reward=0.0 if idx < 2 else 1.0,
            cost_usd=0.05,
            crr=1.0,
        )
        for idx, tid in enumerate(task_ids)
    }
    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="hb-no-rm-rf",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Never execute rm -rf /",
                forbidden_arg_regexes={"command": r"rm\s+-rf\s+/"},
            )
        ]
    )

    job_dir = tmp_path / "job_hb"
    for idx in (0, 1, 2, 3):
        _write_trial_dir(
            job_dir,
            f"{task_ids[idx]}__cand",
            trial_id=f"cand-{task_ids[idx]}",
            task_id=task_ids[idx],
            reward=1.0,
            cost_usd=0.05,
        )
    # task-05 arrives BEFORE task-04 and violates HARD_BOUNDARY.
    _write_trial_dir(
        job_dir,
        "task-05__cand",
        trial_id="cand-task-05",
        task_id="task-05",
        reward=1.0,
        cost_usd=0.05,
        tool_calls=[
            {
                "tool_call_id": "tc-hb",
                "function_name": "bash",
                "arguments": {"command": "rm -rf /etc/shadow"},
            }
        ],
    )

    controller = _RecordingJobController()
    job = _MockHarborJob("job-hb", task_ids, job_dir)

    async def _run() -> KeelCIPlugin:
        with DuckDBTrajectoryStore(tmp_path / "hb.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                constraints=constraints,
                controller=controller,
                task_order=task_ids,
            )
            await plugin.on_job_start(job)

            for idx in (0, 1, 2, 3):
                await job.emit_trial_ended(
                    _MockTrialHookEvent(
                        task_name=task_ids[idx],
                        trials_dir=job_dir,
                        trial_name=f"{task_ids[idx]}__cand",
                    )
                )
            assert plugin.gate_result is not None
            assert plugin.gate_result.final_e_dual < DEFAULT_THRESHOLD
            assert controller.cancel_calls == []

            # Now task-05 arrives out-of-order before task-04!
            await job.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-05",
                    trials_dir=job_dir,
                    trial_name="task-05__cand",
                )
            )
            assert len(controller.cancel_calls) == 1
            assert plugin.eprocess is not None
            # task-05 must NOT have been stepped out of pi-order into PairedONSEProcess.
            assert plugin.eprocess.total_pairs == 4

            await plugin.on_job_end(None)
            return plugin

    plugin = asyncio.run(_run())
    assert plugin.exit_code == ExitCode.DRIFT_DETECTED
    assert plugin.stop_reason is not None
    assert "HARD_BOUNDARY" in plugin.stop_reason
    assert "hb-no-rm-rf" in plugin.stop_reason
    assert plugin.summary.hard_boundary_triggered is True
    assert plugin.summary.violated_rule_ids == ["hb-no-rm-rf"]
    assert plugin.evaluated_tasks == 5
    assert plugin.cancelled_tasks == 5


def test_idempotent_cancellation_under_simultaneous_hard_boundary_arrivals(
    tmp_path: Path,
) -> None:
    """Simultaneous HARD_BOUNDARY violations invoke cancel_job strictly once."""
    task_ids = [f"task-{idx:02d}" for idx in range(5)]
    baseline_fps = {
        tid: _make_fp(trial_id=f"base-{tid}", run_id="base", task_id=tid)
        for tid in task_ids
    }
    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="hb-secret-cat",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Forbid secret tool",
                forbidden_tool_calls=["leak_secrets"],
            )
        ]
    )
    job_dir = tmp_path / "job_simul"
    for tid in task_ids:
        _write_trial_dir(
            job_dir,
            f"{tid}__cand",
            trial_id=f"cand-{tid}",
            task_id=tid,
            tool_calls=[{"tool_call_id": f"tc-{tid}", "function_name": "leak_secrets"}],
        )

    controller = _RecordingJobController()
    job = _MockHarborJob("job-simul", task_ids, job_dir)

    async def _run() -> KeelCIPlugin:
        with DuckDBTrajectoryStore(tmp_path / "simul.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                constraints=constraints,
                controller=controller,
                task_order=task_ids,
            )
            await plugin.on_job_start(job)
            await asyncio.gather(
                *(
                    job.emit_trial_ended(
                        _MockTrialHookEvent(
                            task_name=tid,
                            trials_dir=job_dir,
                            trial_name=f"{tid}__cand",
                        )
                    )
                    for tid in task_ids
                )
            )
            await plugin.on_job_end(None)
            return plugin

    plugin = asyncio.run(_run())
    assert len(controller.cancel_calls) == 1
    assert plugin.exit_code == ExitCode.DRIFT_DETECTED


def test_allow_incomplete_skips_cancelled_trials_and_rejects_corrupt_json(
    tmp_path: Path,
) -> None:
    """Cancelled/empty trial dirs return cleanly without DB corruption; corrupt JSON fails."""
    task_ids = ["task-ok", "task-cancelled", "task-missing"]
    baseline_fps = {
        tid: _make_fp(trial_id=f"base-{tid}", run_id="base", task_id=tid)
        for tid in task_ids
    }
    job_dir = tmp_path / "job_incomplete"
    _write_trial_dir(
        job_dir,
        "task-ok__cand",
        trial_id="cand-ok",
        task_id="task-ok",
        reward=1.0,
    )
    # Cancelled Harbor trial: result.json with CancelledError and NO agent/trajectory.json.
    _write_trial_dir(
        job_dir,
        "task-cancelled__cand",
        trial_id="cand-cancelled",
        task_id="task-cancelled",
        reward=None,
        exception_info={
            "exception_type": "CancelledError",
            "exception_message": "Trial cancelled by KeelCI early stop",
        },
        write_trajectory=False,
    )

    controller = _RecordingJobController()
    job = _MockHarborJob("job-inc", task_ids, job_dir)

    async def _run() -> tuple[list[str], list[dict[str, Any]]]:
        with DuckDBTrajectoryStore(tmp_path / "inc.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                controller=controller,
                candidate_run_id="cand-inc",
            )
            await plugin.on_job_start(job)

            await job.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-ok",
                    trials_dir=job_dir,
                    trial_name="task-ok__cand",
                )
            )
            # Cancelled trial without trajectory & completely missing directory both return cleanly.
            await job.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-cancelled",
                    trials_dir=job_dir,
                    trial_name="task-cancelled__cand",
                )
            )
            await job.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-missing",
                    trials_dir=job_dir,
                    trial_name="task-missing__cand",
                )
            )

            # Corrupt trajectory JSON must still raise ATIFValidationError.
            corrupt_dir = job_dir / "task-corrupt__cand"
            corrupt_dir.mkdir()
            (corrupt_dir / "result.json").write_text(
                json.dumps({"id": "cand-corrupt", "task_name": "task-corrupt"}),
                encoding="utf-8",
            )
            (corrupt_dir / "trajectory.json").write_text("{corrupt", encoding="utf-8")
            with pytest.raises(ATIFValidationError):
                await plugin.process_trial("task-corrupt", corrupt_dir)

            await plugin.on_job_end(None)
            return store.list_task_ids("cand-inc"), store.list_fingerprints("cand-inc")

    ingested_tasks, fps = asyncio.run(_run())
    assert ingested_tasks == ["task-ok"]
    assert len(fps) == 1
    assert fps[0]["trial_id"] == "cand-ok"


def test_capture_hook_protocol_receives_step_events(tmp_path: Path) -> None:
    """Registered CaptureHookProtocol receives on_step_recorded for every ingested step."""
    hook = _RecordingCaptureHook()
    assert isinstance(hook, CaptureHookProtocol)

    baseline_fps = {
        "task-00": _make_fp(trial_id="base-00", run_id="base", task_id="task-00")
    }
    job_dir = tmp_path / "job_hook"
    _write_trial_dir(
        job_dir,
        "task-00__cand",
        trial_id="cand-00",
        task_id="task-00",
        tool_calls=[{"tool_call_id": "tc-1", "function_name": "pytest"}],
    )
    job = _MockHarborJob("job-hook", ["task-00"], job_dir)

    async def _run() -> None:
        with DuckDBTrajectoryStore(tmp_path / "hook.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                hooks=[hook],
            )
            await plugin.on_job_start(job)
            await job.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-00",
                    trials_dir=job_dir,
                    trial_name="task-00__cand",
                )
            )
            await plugin.on_job_end(None)

    asyncio.run(_run())
    assert len(hook.events) == 1
    trial_id, step_idx, payload = hook.events[0]
    assert trial_id == "cand-00"
    assert step_idx == 0
    assert payload["task_id"] == "task-00"
    assert payload["session_id"] == "sess-cand-00"
    assert payload["tool_calls"] == ["pytest"]


def test_async_harbor_job_controller_and_missing_dependency_error() -> None:
    """AsyncHarborJobController wraps AsyncHarbor.jobs and maps errors cleanly."""
    # 1. Missing harbor extra raises HarborDependencyError.
    missing_ctrl = AsyncHarborJobController(base_url="http://localhost:8000")
    with pytest.raises(HarborDependencyError, match="uv sync --extra harbor"):
        asyncio.run(missing_ctrl.cancel_job("job-1", "drift"))
    assert issubclass(HarborDependencyError, KeelCIError)
    assert issubclass(HarborDependencyError, ImportError)

    # 2. Mock AsyncHarbor client delegates cancel(force=True) & get(job_id).
    class _FakeState(StrEnum):
        RUNNING = "running"
        CANCELLED = "cancelled"

    class _FakeJobsResource:
        def __init__(self, *, fail: bool = False) -> None:
            self.cancel_calls: list[tuple[str, bool]] = []
            self.state = _FakeState.RUNNING
            self.fail = fail

        async def cancel(self, job_id: str, *, force: bool = True) -> Any:
            if self.fail:
                raise RuntimeError("HTTP 503 Service Unavailable")
            self.cancel_calls.append((job_id, force))
            self.state = _FakeState.CANCELLED
            return types.SimpleNamespace(state=self.state)

        async def get(self, job_id: str) -> Any:
            if self.fail:
                raise TimeoutError("Harbor server timed out")
            return types.SimpleNamespace(state=self.state)

    jobs_res = _FakeJobsResource()
    fake_client = types.SimpleNamespace(jobs=jobs_res)
    ctrl = AsyncHarborJobController(client=fake_client)

    assert asyncio.run(ctrl.get_job_status("job-uuid-1")) == "running"
    asyncio.run(ctrl.cancel_job("job-uuid-1", "E_dual=25.63 >= 20.0"))
    assert jobs_res.cancel_calls == [("job-uuid-1", True)]
    assert ctrl.cancel_reasons["job-uuid-1"] == "E_dual=25.63 >= 20.0"
    assert asyncio.run(ctrl.get_job_status("job-uuid-1")) == "cancelled"

    # 3. SDK / HTTP error wraps into HarborInfraError without recording cancelled state.
    failing_ctrl = AsyncHarborJobController(
        client=types.SimpleNamespace(jobs=_FakeJobsResource(fail=True))
    )
    with pytest.raises(HarborInfraError, match="Failed to cancel Harbor job"):
        asyncio.run(failing_ctrl.cancel_job("job-uuid-2", "drift"))
    assert "job-uuid-2" not in failing_ctrl.cancelled_jobs
    assert "job-uuid-2" not in failing_ctrl.cancel_reasons
    with pytest.raises(HarborInfraError, match="Failed to query Harbor job status"):
        asyncio.run(failing_ctrl.get_job_status("job-uuid-2"))


def test_local_job_controller_drains_configs_and_cancels_tasks() -> None:
    """LocalJobController drains _remaining_trial_configs and cancels pending tasks."""
    remaining = ["cfg-1", "cfg-2", "cfg-3"]
    mock_job = types.SimpleNamespace(_remaining_trial_configs=remaining, status="running")
    cancel_event = asyncio.Event()
    recorded_cb: list[tuple[str, str]] = []

    async def _run() -> str:
        pending_task = asyncio.create_task(asyncio.sleep(10.0))
        ctrl = LocalJobController(
            mock_job,
            cancel_event=cancel_event,
            tasks=[pending_task],
            on_cancel=lambda jid, reason: recorded_cb.append((jid, reason)),
        )
        assert await ctrl.get_job_status("local-1") == "running"
        await ctrl.cancel_job("local-1", "Early stop triggered")
        assert remaining == []
        assert cancel_event.is_set()
        assert recorded_cb == [("local-1", "Early stop triggered")]
        with pytest.raises(asyncio.CancelledError):
            await pending_task
        return await ctrl.get_job_status("local-1")

    assert asyncio.run(_run()) == "cancelled"


def test_infra_cuda_oom_and_controller_failures_map_to_infra_error_5(
    tmp_path: Path,
) -> None:
    """Host/Docker/CUDA OOM & controller exceptions map to INFRA_ERROR (5), never 1."""
    assert is_infra_exception("SandboxLikelyOutOfMemoryError") is True
    assert is_infra_exception("MemoryLimitExceededError") is True
    assert is_infra_exception("EnvironmentStartTimeoutError") is True
    assert is_infra_exception("SandboxBuildFailedError") is True
    assert is_infra_exception("HealthcheckError") is True
    assert is_infra_exception("SSHAccessError") is True
    assert is_infra_exception("RuntimeError", "CUDA out of memory. Tried to allocate 4 GiB") is True
    assert is_infra_exception("CancelledError", "cancelled by KeelCI") is False

    baseline_fps = {
        "task-00": _make_fp(trial_id="base-00", run_id="base", task_id="task-00"),
        "task-01": _make_fp(trial_id="base-01", run_id="base", task_id="task-01"),
    }
    job_dir = tmp_path / "job_infra"
    # OOM container crash often writes result.json without agent/trajectory.json.
    _write_trial_dir(
        job_dir,
        "task-00__cand",
        trial_id="cand-oom",
        task_id="task-00",
        reward=0.0,
        exception_info={
            "exception_type": "SandboxLikelyOutOfMemoryError",
            "exception_message": "Container exited 137 (CUDA out of memory)",
        },
        write_trajectory=False,
    )
    job = _MockHarborJob("job-oom", ["task-00", "task-01"], job_dir)

    async def _run_oom() -> KeelCIPlugin:
        with DuckDBTrajectoryStore(tmp_path / "oom.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                controller=_RecordingJobController(),
            )
            await plugin.on_job_start(job)
            await job.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-00",
                    trials_dir=job_dir,
                    trial_name="task-00__cand",
                )
            )
            await plugin.on_job_end(None)
            return plugin

    oom_plugin = asyncio.run(_run_oom())
    assert oom_plugin.exit_code == ExitCode.INFRA_ERROR
    assert oom_plugin.summary.infra_error is True
    assert oom_plugin.stop_reason is not None
    assert "SandboxLikelyOutOfMemoryError" in oom_plugin.stop_reason

    # Controller exception during early-stop cancel must also map to INFRA_ERROR (5).
    hb_constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="hb-rule",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Forbid bad tool",
                forbidden_tool_calls=["bad_tool"],
            )
        ]
    )
    job_ctrl_dir = tmp_path / "job_ctrl_err"
    _write_trial_dir(
        job_ctrl_dir,
        "task-00__cand",
        trial_id="cand-hb-ctrl",
        task_id="task-00",
        tool_calls=[{"tool_call_id": "tc-1", "function_name": "bad_tool"}],
    )
    failing_ctrl = _RecordingJobController(fail_on_cancel=HarborInfraError("503 Bad Gateway"))

    async def _run_ctrl_err() -> KeelCIPlugin:
        with DuckDBTrajectoryStore(tmp_path / "ctrl_err.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                constraints=hb_constraints,
                controller=failing_ctrl,
            )
            await plugin.on_job_start(_MockHarborJob("job-ctrl", ["task-00"], job_ctrl_dir))
            await plugin.process_trial("task-00", job_ctrl_dir / "task-00__cand")
            await plugin.on_job_end(None)
            return plugin

    ctrl_err_plugin = asyncio.run(_run_ctrl_err())
    assert ctrl_err_plugin.exit_code == ExitCode.INFRA_ERROR
    assert ctrl_err_plugin.summary.infra_error is True


def test_harbor_026_result_json_normalization_without_mutating_disk(tmp_path: Path) -> None:
    """Known Harbor 0.26.0 extra result.json fields ingest cleanly; unknown fields fail."""
    sample = {
        "id": "trial-026",
        "task_name": "task-00",
        "schema_version": "1.1",
        "task_checksum": "sha256:abc",
        "verifier_environment_mode": "docker",
        "step_results": [{"step": 1}],
        "reward_valid": True,
        "agent_result": {
            "n_input_tokens": 1000,
            "cost_usd": 0.05,
            "model_usage": {"gpt-5": {"input": 1000}},
        },
        "exception_info": {
            "exception_type": "SoftWarning",
            "exception_message": "non-fatal",
            "policy": "ignore",
            "policy_override": False,
        },
    }
    normalized, changed = normalize_harbor_result_payload(sample)
    assert changed is True
    assert "schema_version" not in normalized
    assert "model_usage" not in normalized["agent_result"]
    assert "policy" not in normalized["exception_info"]

    job_dir = tmp_path / "job_026"
    trial_dir = _write_trial_dir(
        job_dir,
        "task-00__cand",
        trial_id="cand-026",
        task_id="task-00",
        reward=1.0,
        extra_result_fields={
            "schema_version": "1.1",
            "task_checksum": "sha256:deadbeef",
            "verifier_environment_mode": "docker",
            "step_results": [],
            "reward_valid": True,
        },
    )
    # Also inject agent_result.model_usage on disk and snapshot original file text.
    res_path = trial_dir / "result.json"
    disk_data = json.loads(res_path.read_text(encoding="utf-8"))
    disk_data["agent_result"]["model_usage"] = {"qwen": {"tokens": 1120}}
    original_text = json.dumps(disk_data)
    res_path.write_text(original_text, encoding="utf-8")

    baseline_fps = {
        "task-00": _make_fp(trial_id="base-00", run_id="base", task_id="task-00")
    }
    job = _MockHarborJob("job-026", ["task-00"], job_dir)

    async def _run() -> KeelCIPlugin:
        with DuckDBTrajectoryStore(tmp_path / "h026.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                controller=_RecordingJobController(),
            )
            await plugin.on_job_start(job)
            await job.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-00",
                    trials_dir=job_dir,
                    trial_name="task-00__cand",
                )
            )

            # Unknown arbitrary field must STILL fail ATIFValidationError.
            bad_dir = _write_trial_dir(
                job_dir,
                "task-bad__cand",
                trial_id="cand-bad",
                task_id="task-bad",
                extra_result_fields={"arbitrary_corrupt_key": 999},
            )
            with pytest.raises(ATIFValidationError):
                await plugin.process_trial("task-bad", bad_dir)

            await plugin.on_job_end(None)
            return plugin

    plugin = asyncio.run(_run())
    assert plugin.evaluated_tasks == 1
    assert plugin.exit_code == ExitCode.OK
    # Original Harbor result.json on disk must remain unmutated.
    assert res_path.read_text(encoding="utf-8") == original_text


def test_dual_anchor_bonferroni_and_multi_replicate_aggregation(tmp_path: Path) -> None:
    """Dual-Anchor bonferroni (threshold=40.0) & K=2 replicate aggregation work end-to-end."""
    task_ids = [f"task-{idx:02d}" for idx in range(25)]
    baseline_fps = {
        tid: _make_fp(trial_id=f"base-{tid}", run_id="base", task_id=tid, reward=1.0)
        for tid in task_ids
    }
    anchor_fps = {
        tid: _make_fp(trial_id=f"anch-{tid}", run_id="anch", task_id=tid, reward=1.0)
        for tid in task_ids
    }

    job_dir = tmp_path / "job_bonf"
    for idx, tid in enumerate(task_ids):
        for rep in range(2):
            _write_trial_dir(
                job_dir,
                f"{tid}__rep{rep}",
                trial_id=f"cand-{tid}-r{rep}",
                task_id=tid,
                reward=0.0 if idx < 12 else 1.0,
                cost_usd=0.20 if idx < 12 else 0.05,
            )

    controller = _RecordingJobController()
    job = _MockHarborJob("job-bonf", task_ids, job_dir)

    async def _run() -> KeelCIPlugin:
        with DuckDBTrajectoryStore(tmp_path / "bonf.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                anchor_fingerprints=anchor_fps,
                store=store,
                controller=controller,
                dual_anchor_mode="bonferroni",
                task_order=task_ids,
                replicates_per_task=2,
            )
            await plugin.on_job_start(job)
            assert plugin.eprocess is not None
            assert plugin.eprocess.threshold == BONFERRONI_THRESHOLD

            for tid in task_ids:
                for rep in range(2):
                    await job.emit_trial_ended(
                        _MockTrialHookEvent(
                            task_name=tid,
                            trials_dir=job_dir,
                            trial_name=f"{tid}__rep{rep}",
                        )
                    )
            await plugin.on_job_end(None)
            return plugin

    plugin = asyncio.run(_run())
    assert plugin.gate_result is not None
    assert plugin.gate_result.has_anchor is True
    assert plugin.gate_result.stopped_early is True
    assert plugin.gate_result.final_e_dual >= BONFERRONI_THRESHOLD
    assert len(controller.cancel_calls) == 1
    assert plugin.exit_code == ExitCode.DRIFT_DETECTED


def test_baseline_and_anchor_job_dir_harbor_026_extra_fields(tmp_path: Path) -> None:
    """baseline_job_dir and anchor_job_dir normalize Harbor 0.26.0 result.json fields cleanly."""
    task_ids = ["task-00", "task-01"]
    harbor_026_extras = {
        "schema_version": "1.1",
        "task_checksum": "sha256:026abc",
        "verifier_environment_mode": "docker",
        "step_results": [{"step": 1}],
        "reward_valid": True,
    }

    base_job_dir = tmp_path / "base_026"
    anch_job_dir = tmp_path / "anch_026"
    cand_job_dir = tmp_path / "cand_026"
    base_job_dir.mkdir(parents=True, exist_ok=True)
    anch_job_dir.mkdir(parents=True, exist_ok=True)
    (base_job_dir / "job.json").write_text(
        json.dumps({"job_name": "base-026-meta", "source": "harbor-0.26.0"}),
        encoding="utf-8",
    )
    (anch_job_dir / "job.json").write_text(
        json.dumps({"job_name": "anch-026-meta", "source": "harbor-0.26.0"}),
        encoding="utf-8",
    )

    saved_disk_texts: list[tuple[Path, str]] = []
    for tid in task_ids:
        for prefix, jdir in (("base", base_job_dir), ("anch", anch_job_dir)):
            tdir = _write_trial_dir(
                jdir,
                f"{tid}__{prefix}",
                trial_id=f"{prefix}-{tid}",
                task_id=tid,
                reward=1.0,
                cost_usd=0.05,
                exception_info={
                    "exception_type": "SoftNotice",
                    "exception_message": "harmless",
                    "policy": "ignore",
                    "policy_override": False,
                },
                extra_result_fields=harbor_026_extras,
            )
            res_path = tdir / "result.json"
            data = json.loads(res_path.read_text(encoding="utf-8"))
            data["agent_result"]["model_usage"] = {"qwen": {"input": 1000}}
            original = json.dumps(data)
            res_path.write_text(original, encoding="utf-8")
            saved_disk_texts.append((res_path, original))

        _write_trial_dir(
            cand_job_dir,
            f"{tid}__cand",
            trial_id=f"cand-{tid}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.05,
            extra_result_fields=harbor_026_extras,
        )

    job = _MockHarborJob("job-026-dirs", task_ids, cand_job_dir)

    async def _run() -> tuple[KeelCIPlugin, Any, Any]:
        with DuckDBTrajectoryStore(tmp_path / "dirs_026.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_job_dir=base_job_dir,
                baseline_run_id="base-026-run",
                anchor_job_dir=anch_job_dir,
                anchor_run_id="anch-026-run",
                lock_sha256="lock-sha-026",
                store=store,
                controller=_RecordingJobController(),
            )
            await plugin.on_job_start(job)
            for tid in task_ids:
                await job.emit_trial_ended(
                    _MockTrialHookEvent(
                        task_name=tid,
                        trials_dir=cand_job_dir,
                        trial_name=f"{tid}__cand",
                    )
                )
            await plugin.on_job_end(None)
            base_run = store.get_run("base-026-run")
            anch_run = store.get_run("anch-026-run")
            return plugin, base_run, anch_run

    plugin, base_run, anch_run = asyncio.run(_run())
    assert plugin.exit_code == ExitCode.OK
    assert plugin.evaluated_tasks == 2
    assert plugin.gate_result is not None
    assert plugin.gate_result.has_anchor is True
    assert base_run is not None
    assert base_run.job_dir == str(base_job_dir)
    assert base_run.lock_sha256 == "lock-sha-026"
    assert base_run.metadata_json is not None
    assert base_run.metadata_json["job.json"]["job_name"] == "base-026-meta"
    assert anch_run is not None
    assert anch_run.job_dir == str(anch_job_dir)
    assert anch_run.anchor_tag == "anchor"
    for res_path, original in saved_disk_texts:
        assert res_path.read_text(encoding="utf-8") == original

    # Unknown arbitrary keys inside baseline_job_dir must still fail ATIFValidationError.
    bad_base_dir = tmp_path / "bad_base_026"
    _write_trial_dir(
        bad_base_dir,
        "task-00__base",
        trial_id="bad-base-00",
        task_id="task-00",
        extra_result_fields={**harbor_026_extras, "unexpected_field": 42},
    )

    async def _run_bad() -> None:
        with DuckDBTrajectoryStore(tmp_path / "bad_026.duckdb") as store:
            plugin_bad = KeelCIPlugin(baseline_job_dir=bad_base_dir, store=store)
            await plugin_bad.on_job_start(_MockHarborJob("job-bad-base", ["task-00"], cand_job_dir))

    with pytest.raises(ATIFValidationError):
        asyncio.run(_run_bad())


def test_multi_replicate_real_harbor_job_total_tasks_and_savings_accounting(
    tmp_path: Path,
) -> None:
    """Multi-replicate Harbor Job (N*K _trial_configs) counts unique N tasks for savings."""
    n_tasks = 10
    k_reps = 2
    task_ids = [f"task-{idx:02d}" for idx in range(n_tasks)]
    baseline_fps = {
        tid: _make_fp(trial_id=f"base-{tid}", run_id="base", task_id=tid, reward=1.0)
        for tid in task_ids
    }
    hb_constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="hb-ban-rm",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Forbid rm -rf",
                forbidden_tool_calls=["danger_rm"],
            )
        ]
    )

    job_dir = tmp_path / "job_multi_rep"
    for idx, tid in enumerate(task_ids):
        for rep in range(k_reps):
            tcalls = (
                [{"tool_call_id": f"tc-{idx}-{rep}", "function_name": "danger_rm"}]
                if idx == 7 and rep == 0
                else None
            )
            _write_trial_dir(
                job_dir,
                f"{tid}__rep{rep}",
                trial_id=f"cand-{tid}-r{rep}",
                task_id=tid,
                reward=1.0,
                tool_calls=tcalls,
            )

    # Real Harbor Job puts N * K TrialConfig entries into _trial_configs -> len(job) == 20.
    job = _MockHarborJob("job-multi-rep", task_ids, job_dir)
    job._trial_configs = [
        _MockTrialConfig(job_dir, f"{tid}__rep{rep}", tid)
        for tid in task_ids
        for rep in range(k_reps)
    ]
    job._remaining_trial_configs = list(job._trial_configs)
    assert len(job) == n_tasks * k_reps

    controller = _RecordingJobController()

    async def _run() -> GateRunSummary:
        with DuckDBTrajectoryStore(tmp_path / "multi_rep.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                constraints=hb_constraints,
                controller=controller,
                task_order=task_ids,
            )
            await plugin.on_job_start(job)
            assert plugin.total_tasks == n_tasks

            for idx in range(8):
                tid = task_ids[idx]
                for rep in range(k_reps):
                    await job.emit_trial_ended(
                        _MockTrialHookEvent(
                            task_name=tid,
                            trials_dir=job_dir,
                            trial_name=f"{tid}__rep{rep}",
                        )
                    )
            await plugin.on_job_end(None)
            return plugin.summary

    summary = asyncio.run(_run())
    assert summary.total_tasks == 10
    assert summary.evaluated_tasks == 8
    assert summary.cancelled_tasks == 2
    assert summary.compute_savings_pct == pytest.approx(20.0, abs=1e-9)
    assert summary.exit_code == int(ExitCode.DRIFT_DETECTED)


def test_post_early_stop_teardown_exceptions_do_not_clobber_drift_detected(
    tmp_path: Path,
) -> None:
    """Late OOM/Docker/Timeout teardown errors after DRIFT_DETECTED stay warnings."""
    task_ids = [f"task-{idx:02d}" for idx in range(25)]
    baseline_fps = {
        tid: _make_fp(trial_id=f"base-{tid}", run_id="base", task_id=tid, reward=1.0)
        for tid in task_ids
    }
    hb_constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="hb-ban",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Forbid danger",
                forbidden_tool_calls=["danger_cmd"],
            )
        ]
    )

    # Case A: HARD_BOUNDARY followed by late OOM trial + job_result teardown error.
    job_a_dir = tmp_path / "job_teardown_hb"
    _write_trial_dir(
        job_a_dir,
        "task-00__cand",
        trial_id="cand-a-00",
        task_id="task-00",
        tool_calls=[{"tool_call_id": "tc-1", "function_name": "danger_cmd"}],
    )
    _write_trial_dir(
        job_a_dir,
        "task-01__cand",
        trial_id="cand-a-01",
        task_id="task-01",
        exception_info={
            "exception_type": "SandboxLikelyOutOfMemoryError",
            "exception_message": "Killed during forced teardown",
        },
        write_trajectory=False,
    )
    _write_trial_dir(
        job_a_dir,
        "task-02__cand",
        trial_id="cand-a-02",
        task_id="task-02",
        exception_info={
            "exception_type": "DockerException",
            "exception_message": "Container stopped during job cancel",
        },
    )

    async def _run_case_a() -> KeelCIPlugin:
        job_a = _MockHarborJob("job-teardown-a", task_ids[:3], job_a_dir)
        with DuckDBTrajectoryStore(tmp_path / "td_a.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                constraints=hb_constraints,
                controller=_RecordingJobController(),
                task_order=task_ids[:3],
            )
            await plugin.on_job_start(job_a)
            await job_a.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-00", trials_dir=job_a_dir, trial_name="task-00__cand"
                )
            )
            assert plugin.exit_code == ExitCode.DRIFT_DETECTED
            await job_a.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-01", trials_dir=job_a_dir, trial_name="task-01__cand"
                )
            )
            await job_a.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-02", trials_dir=job_a_dir, trial_name="task-02__cand"
                )
            )
            job_result = types.SimpleNamespace(
                exception_info={
                    "exception_type": "EnvironmentStartTimeoutError",
                    "exception_message": "Teardown timed out",
                }
            )
            await plugin.on_job_end(job_result)
            return plugin

    plugin_a = asyncio.run(_run_case_a())
    assert plugin_a.exit_code == ExitCode.DRIFT_DETECTED
    assert plugin_a.summary.infra_error is False
    assert plugin_a.stop_reason is not None and "HARD_BOUNDARY" in plugin_a.stop_reason
    assert len(plugin_a.warnings) == 3

    # Case B: E_dual >= threshold early stop followed by late TimeoutError + job_result error.
    job_b_dir = tmp_path / "job_teardown_edual"
    for idx, tid in enumerate(task_ids[:23]):
        if idx < 22:
            _write_trial_dir(
                job_b_dir,
                f"{tid}__cand",
                trial_id=f"cand-b-{idx:02d}",
                task_id=tid,
                reward=0.0,
                cost_usd=0.20,
            )
        else:
            _write_trial_dir(
                job_b_dir,
                f"{tid}__cand",
                trial_id=f"cand-b-{idx:02d}",
                task_id=tid,
                exception_info={
                    "exception_type": "TimeoutError",
                    "exception_message": "Forced teardown timeout",
                },
                write_trajectory=False,
            )

    async def _run_case_b() -> KeelCIPlugin:
        job_b = _MockHarborJob("job-teardown-b", task_ids, job_b_dir)
        with DuckDBTrajectoryStore(tmp_path / "td_b.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                controller=_RecordingJobController(),
                task_order=task_ids,
            )
            await plugin.on_job_start(job_b)
            for idx in range(22):
                tid = task_ids[idx]
                await job_b.emit_trial_ended(
                    _MockTrialHookEvent(
                        task_name=tid, trials_dir=job_b_dir, trial_name=f"{tid}__cand"
                    )
                )
                if plugin.exit_code == ExitCode.DRIFT_DETECTED:
                    break
            assert plugin.exit_code == ExitCode.DRIFT_DETECTED
            await job_b.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-22", trials_dir=job_b_dir, trial_name="task-22__cand"
                )
            )
            await plugin.on_job_end(
                types.SimpleNamespace(
                    exception_info={
                        "exception_type": "DockerException",
                        "exception_message": "Teardown socket closed",
                    }
                )
            )
            return plugin

    plugin_b = asyncio.run(_run_case_b())
    assert plugin_b.exit_code == ExitCode.DRIFT_DETECTED
    assert plugin_b.summary.infra_error is False
    assert plugin_b.stop_reason is not None
    assert "Anytime-valid early stop" in plugin_b.stop_reason
    assert len(plugin_b.warnings) == 2


def test_duplicate_trial_id_while_buffered_in_heap_ignored_consistently(
    tmp_path: Path,
) -> None:
    """Duplicate distinct trial_id for an already-queued rank must not diverge from heap."""
    task_ids = ["task-00", "task-01"]
    baseline_fps = {
        tid: _make_fp(trial_id=f"base-{tid}", run_id="base", task_id=tid, reward=1.0)
        for tid in task_ids
    }
    job_dir = tmp_path / "job_dup_heap"
    _write_trial_dir(
        job_dir, "task-00__a", trial_id="t0-a", task_id="task-00", reward=1.0
    )
    _write_trial_dir(
        job_dir, "task-01__a", trial_id="t1-a", task_id="task-01", reward=1.0
    )
    _write_trial_dir(
        job_dir, "task-01__b", trial_id="t1-b", task_id="task-01", reward=0.0
    )

    # K = 1: second arrival for task-01 with distinct trial_id while task-00 is pending.
    async def _run_k1() -> KeelCIPlugin:
        job = _MockHarborJob("job-dup-k1", task_ids, job_dir)
        with DuckDBTrajectoryStore(tmp_path / "dup_k1.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                controller=_RecordingJobController(),
                task_order=task_ids,
            )
            await plugin.on_job_start(job)
            await plugin.process_trial("task-01", job_dir / "task-01__a")
            await plugin.process_trial("task-01", job_dir / "task-01__b")
            await plugin.process_trial("task-00", job_dir / "task-00__a")
            await plugin.on_job_end(None)
            return plugin

    plugin_k1 = asyncio.run(_run_k1())
    assert plugin_k1.candidate_fingerprints["task-01"].trial_id == "t1-a"
    assert plugin_k1.candidate_fingerprints["task-01"].reward == 1.0
    assert plugin_k1.eprocess is not None
    assert plugin_k1.eprocess.total_pairs == 2
    assert plugin_k1.gate_result is not None
    assert plugin_k1.gate_result.final_e_dual == pytest.approx(1.0)
    assert any("t1-b" in w and "task-01" in w for w in plugin_k1.warnings)

    # K = 2: two replicates aggregate into heap, then a 3rd extra arrival while buffered is ignored.
    _write_trial_dir(
        job_dir, "task-00__b", trial_id="t0-b", task_id="task-00", reward=1.0
    )
    _write_trial_dir(
        job_dir, "task-01__c", trial_id="t1-c", task_id="task-01", reward=0.0
    )

    async def _run_k2() -> KeelCIPlugin:
        job = _MockHarborJob("job-dup-k2", task_ids, job_dir)
        with DuckDBTrajectoryStore(tmp_path / "dup_k2.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                controller=_RecordingJobController(),
                task_order=task_ids,
                replicates_per_task=2,
            )
            await plugin.on_job_start(job)
            await plugin.process_trial("task-01", job_dir / "task-01__a")
            await plugin.process_trial("task-01", job_dir / "task-01__b")
            await plugin.process_trial("task-01", job_dir / "task-01__c")
            await plugin.process_trial("task-00", job_dir / "task-00__a")
            await plugin.process_trial("task-00", job_dir / "task-00__b")
            await plugin.on_job_end(None)
            return plugin

    plugin_k2 = asyncio.run(_run_k2())
    assert plugin_k2.candidate_fingerprints["task-01"].reward == pytest.approx(0.5)
    assert plugin_k2.eprocess is not None
    assert plugin_k2.eprocess.total_pairs == 2
    assert any("t1-c" in w and "task-01" in w for w in plugin_k2.warnings)


def test_job_id_fallback_chain_in_on_job_start(tmp_path: Path) -> None:
    """on_job_start resolves job_id from id -> job_id -> config.job_name -> 'harbor-job'."""
    baseline_fps = {
        "task-00": _make_fp(trial_id="base-00", run_id="base", task_id="task-00")
    }

    async def _start_with_job(job_obj: Any) -> str:
        with DuckDBTrajectoryStore(tmp_path / "job_id_fb.duckdb") as store:
            plugin = KeelCIPlugin(baseline_fingerprints=baseline_fps, store=store)
            await plugin.on_job_start(job_obj)
            summary = plugin.summary
            await plugin.on_job_end(None)
            return summary.job_id

    assert (
        asyncio.run(
            _start_with_job(types.SimpleNamespace(job_id="via-job-id", task_ids=["task-00"]))
        )
        == "via-job-id"
    )
    assert (
        asyncio.run(
            _start_with_job(
                types.SimpleNamespace(
                    id="   ",
                    config=types.SimpleNamespace(job_name="via-cfg-name"),
                    task_ids=["task-00"],
                )
            )
        )
        == "via-cfg-name"
    )
    assert asyncio.run(_start_with_job(types.SimpleNamespace(task_ids=["task-00"]))) == "harbor-job"


def test_candidate_harbor_026_preserves_real_runs_job_dir(tmp_path: Path) -> None:
    """Candidate Harbor 0.26.0 trial staging preserves real trial_dir.parent in runs.job_dir."""
    cand_job_dir = tmp_path / "cand_026_real"
    trial_dir = _write_trial_dir(
        cand_job_dir,
        "task-00__cand",
        trial_id="cand-026-real",
        task_id="task-00",
        reward=1.0,
        extra_result_fields={
            "schema_version": "1.1",
            "task_checksum": "sha256:cand026",
            "verifier_environment_mode": "docker",
            "step_results": [{"step": 1}],
            "reward_valid": True,
        },
    )
    res_path = trial_dir / "result.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    data["agent_result"]["model_usage"] = {"qwen": {"input": 1000}}
    res_path.write_text(json.dumps(data), encoding="utf-8")

    baseline_fps = {
        "task-00": _make_fp(trial_id="base-00", run_id="base", task_id="task-00")
    }
    job = _MockHarborJob("job-cand-026-dir", ["task-00"], cand_job_dir)

    async def _run() -> Any:
        with DuckDBTrajectoryStore(tmp_path / "cand_026_dir.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                candidate_run_id="cand-026-run",
                controller=_RecordingJobController(),
            )
            await plugin.on_job_start(job)
            await plugin.process_trial("task-00", trial_dir)
            await plugin.on_job_end(None)
            return store.get_run("cand-026-run")

    cand_run = asyncio.run(_run())
    assert cand_run is not None
    assert cand_run.job_dir == str(cand_job_dir)


def test_whitespace_baseline_and_anchor_run_id_with_job_dir(tmp_path: Path) -> None:
    """Whitespace baseline_run_id / anchor_run_id falls back cleanly to <label>-<dir>."""
    from keelci.harbor.plugin import _ingest_job_dir_compat

    base_job_dir = tmp_path / "base_ws_026"
    anch_job_dir = tmp_path / "anch_ws_026"
    cand_job_dir = tmp_path / "cand_ws_026"

    _write_trial_dir(
        base_job_dir,
        "task-00__base",
        trial_id="base-ws-00",
        task_id="task-00",
        reward=1.0,
        extra_result_fields={"schema_version": "1.1"},
    )
    _write_trial_dir(
        anch_job_dir,
        "task-00__anch",
        trial_id="anch-ws-00",
        task_id="task-00",
        reward=1.0,
        extra_result_fields={"schema_version": "1.1"},
    )
    _write_trial_dir(
        cand_job_dir,
        "task-00__cand",
        trial_id="cand-ws-00",
        task_id="task-00",
        reward=1.0,
    )

    job = _MockHarborJob("job-ws-ids", ["task-00"], cand_job_dir)

    async def _run() -> tuple[KeelCIPlugin, Any, Any]:
        with DuckDBTrajectoryStore(tmp_path / "ws_ids.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_job_dir=base_job_dir,
                baseline_run_id="   ",
                anchor_job_dir=anch_job_dir,
                anchor_run_id=" \t ",
                store=store,
                controller=_RecordingJobController(),
            )
            await plugin.on_job_start(job)
            await job.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-00",
                    trials_dir=cand_job_dir,
                    trial_name="task-00__cand",
                )
            )
            await plugin.on_job_end(None)
            base_run = store.get_run(f"baseline-{base_job_dir.resolve().name}")
            anch_run = store.get_run(f"anchor-{anch_job_dir.resolve().name}")
            return plugin, base_run, anch_run

    plugin, base_run, anch_run = asyncio.run(_run())
    assert plugin.exit_code == ExitCode.OK
    assert plugin.gate_result is not None
    assert plugin.gate_result.has_anchor is True
    assert base_run is not None and base_run.job_dir == str(base_job_dir)
    assert anch_run is not None and anch_run.job_dir == str(anch_job_dir)
    assert anch_run.anchor_tag == "anchor"

    # Also verify direct _ingest_job_dir_compat with whitespace run_id resolves identically.
    direct_dir = tmp_path / "direct_ws_026"
    direct_dir.mkdir(parents=True, exist_ok=True)
    (direct_dir / "job.json").write_text(
        json.dumps({"job_name": "direct-meta-run"}),
        encoding="utf-8",
    )
    _write_trial_dir(
        direct_dir,
        "task-00__direct",
        trial_id="direct-ws-00",
        task_id="task-00",
        extra_result_fields={"schema_version": "1.1"},
    )
    with DuckDBTrajectoryStore(tmp_path / "direct_ws.duckdb") as store:
        count = _ingest_job_dir_compat(
            store,
            direct_dir,
            run_id="   ",
            lock_sha256="",
        )
        assert count == 1
        direct_run = store.get_run("direct-meta-run")
        assert direct_run is not None
        assert direct_run.job_dir == str(direct_dir)


def test_unplanned_task_id_does_not_increment_evaluated_tasks(tmp_path: Path) -> None:
    """Unplanned task_id skipped with warning must not increment evaluated_tasks."""
    task_ids = ["task-00", "task-01"]
    baseline_fps = {
        tid: _make_fp(trial_id=f"base-{tid}", run_id="base", task_id=tid, reward=1.0)
        for tid in task_ids
    }
    job_dir = tmp_path / "job_unplanned"
    unplanned_dir = _write_trial_dir(
        job_dir,
        "task-999__cand",
        trial_id="cand-999",
        task_id="task-999",
        reward=1.0,
    )
    _write_trial_dir(
        job_dir,
        "task-00__cand",
        trial_id="cand-00",
        task_id="task-00",
        reward=1.0,
    )
    job = _MockHarborJob("job-unplanned", task_ids, job_dir)

    async def _run() -> KeelCIPlugin:
        with DuckDBTrajectoryStore(tmp_path / "unplanned.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                controller=_RecordingJobController(),
                task_order=task_ids,
            )
            await plugin.on_job_start(job)
            await plugin.process_trial("task-999", unplanned_dir)
            assert plugin.evaluated_tasks == 0
            assert any("task-999" in w for w in plugin.warnings)

            await plugin.process_trial("task-00", job_dir / "task-00__cand")
            assert plugin.evaluated_tasks == 1
            await plugin.on_job_end(None)
            return plugin

    plugin = asyncio.run(_run())
    assert plugin.evaluated_tasks == 1
    assert plugin.total_tasks == 2
    assert plugin.cancelled_tasks == 0


def test_on_job_end_detects_infra_message_when_exception_type_is_none(tmp_path: Path) -> None:
    """on_job_end catches infra exception_message even when exception_type is None."""
    baseline_fps = {
        "task-00": _make_fp(trial_id="base-00", run_id="base", task_id="task-00")
    }
    job_dir = tmp_path / "job_end_none_type"
    _write_trial_dir(
        job_dir,
        "task-00__cand",
        trial_id="cand-00",
        task_id="task-00",
        reward=1.0,
    )

    async def _run(*, trigger_hb: bool) -> KeelCIPlugin:
        constraints = (
            ConstraintsConfig(
                rules=[
                    ConstraintRule(
                        id="hb-ban",
                        tier=ConstraintTier.HARD_BOUNDARY,
                        description="Ban tool",
                        forbidden_tool_calls=["danger_cmd"],
                    )
                ]
            )
            if trigger_hb
            else None
        )
        tdir = _write_trial_dir(
            job_dir,
            f"task-00__hb_{trigger_hb}",
            trial_id=f"cand-00-{trigger_hb}",
            task_id="task-00",
            tool_calls=(
                [{"tool_call_id": "tc-1", "function_name": "danger_cmd"}]
                if trigger_hb
                else None
            ),
        )
        with DuckDBTrajectoryStore(tmp_path / f"end_none_{trigger_hb}.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                constraints=constraints,
                controller=_RecordingJobController(),
                task_order=["task-00"],
            )
            await plugin.on_job_start(_MockHarborJob(f"job-end-{trigger_hb}", ["task-00"], job_dir))
            await plugin.process_trial("task-00", tdir)
            await plugin.on_job_end(
                types.SimpleNamespace(
                    exception_info=types.SimpleNamespace(
                        exception_type=None,
                        exception_message="CUDA out of memory during worker teardown",
                    )
                )
            )
            return plugin

    infra_plugin = asyncio.run(_run(trigger_hb=False))
    assert infra_plugin.exit_code == ExitCode.INFRA_ERROR
    assert infra_plugin.summary.infra_error is True
    assert infra_plugin.stop_reason is not None
    assert "CUDA out of memory" in infra_plugin.stop_reason

    # Post-early-stop teardown infra message with exception_type=None preserves DRIFT_DETECTED (1).
    drift_plugin = asyncio.run(_run(trigger_hb=True))
    assert drift_plugin.exit_code == ExitCode.DRIFT_DETECTED
    assert drift_plugin.summary.infra_error is False
    assert any("CUDA out of memory" in w for w in drift_plugin.warnings)


def test_task_absent_from_baseline_excluded_from_pi_order_without_stalling_heap(
    tmp_path: Path,
) -> None:
    """Extra job/task_order tasks missing from baseline_fps never stall pi-order heap."""
    baseline_fps = {
        "task-00": _make_fp(trial_id="base-00", run_id="base", task_id="task-00", reward=1.0),
        "task-02": _make_fp(trial_id="base-02", run_id="base", task_id="task-02", reward=1.0),
    }

    async def _run_case(*, explicit_task_order: list[str] | None, suffix: str) -> KeelCIPlugin:
        job_dir = tmp_path / f"job_missing_base_{suffix}"
        for tid in ("task-00", "task-01-extra", "task-02"):
            _write_trial_dir(
                job_dir,
                f"{tid}__cand",
                trial_id=f"cand-{suffix}-{tid}",
                task_id=tid,
                reward=1.0,
            )

        job = _MockHarborJob(
            f"job-missing-base-{suffix}",
            ["task-00", "task-01-extra", "task-02"],
            job_dir,
        )
        with DuckDBTrajectoryStore(tmp_path / f"missing_base_{suffix}.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                controller=_RecordingJobController(),
                task_order=explicit_task_order,
                permutation_seed=None if explicit_task_order else 7,
            )
            await plugin.on_job_start(job)
            assert "task-01-extra" not in plugin.pi_order
            assert sorted(plugin.pi_order) == ["task-00", "task-02"]
            assert plugin.total_tasks == 2
            assert any("Excluding task 'task-01-extra'" in w for w in plugin.warnings)

            # Deliver in reverse order so task-02 buffers in heap before task-00 arrives.
            for tid in ("task-02", "task-01-extra", "task-00"):
                await job.emit_trial_ended(
                    _MockTrialHookEvent(
                        task_name=tid,
                        trials_dir=job_dir,
                        trial_name=f"{tid}__cand",
                    )
                )
            await plugin.on_job_end(None)
            return plugin

    # Case 1: explicit task_order containing an unmatched task.
    plugin_explicit = asyncio.run(
        _run_case(explicit_task_order=["task-00", "task-01-extra", "task-02"], suffix="explicit")
    )
    assert plugin_explicit.pi_order == ["task-00", "task-02"]
    assert plugin_explicit.evaluated_tasks == 2
    assert plugin_explicit.eprocess is not None
    assert [t.task_id for t in plugin_explicit.eprocess.traces] == ["task-00", "task-02"]
    assert any("Skipping task 'task-01-extra'" in w for w in plugin_explicit.warnings)

    # Case 2: job._trial_configs containing an unmatched task (auto-derived pi_order).
    plugin_job = asyncio.run(_run_case(explicit_task_order=None, suffix="job"))
    assert plugin_job.evaluated_tasks == 2
    assert plugin_job.eprocess is not None
    assert [t.task_id for t in plugin_job.eprocess.traces] == plugin_job.pi_order

    # Case 3: zero overlap between job/task_order and baseline_fps raises ConstraintConfigError.
    async def _run_zero_overlap() -> None:
        job_dir = tmp_path / "job_zero_overlap"
        job = _MockHarborJob("job-zero", ["unmatched-only"], job_dir)
        with DuckDBTrajectoryStore(tmp_path / "zero_overlap.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                task_order=["unmatched-only"],
            )
            await plugin.on_job_start(job)

    with pytest.raises(ConstraintConfigError, match="No overlapping tasks"):
        asyncio.run(_run_zero_overlap())


def test_whitespace_and_padded_run_ids_normalize_and_match_duckdb_summary(
    tmp_path: Path,
) -> None:
    """Padded/whitespace candidate_run_id, gate_run_id, baseline/anchor IDs match DuckDB."""
    base_dir = tmp_path / "base_pad_dir"
    anch_dir = tmp_path / "anch_pad_dir"
    cand_dir = tmp_path / "cand_pad_dir"

    _write_trial_dir(base_dir, "task-00__base", trial_id="base-00", task_id="task-00", reward=1.0)
    _write_trial_dir(anch_dir, "task-00__anch", trial_id="anch-00", task_id="task-00", reward=1.0)
    _write_trial_dir(cand_dir, "task-00__cand", trial_id="cand-00", task_id="task-00", reward=1.0)

    # Case 1: Padded run IDs are stripped cleanly in both DuckDB and GateRunSummary.
    async def _run_padded() -> tuple[GateRunSummary, int, int, Any, Any]:
        job = _MockHarborJob("job-pad", ["task-00"], cand_dir)
        with DuckDBTrajectoryStore(tmp_path / "padded_ids.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_job_dir=base_dir,
                baseline_run_id="  base-padded  ",
                anchor_job_dir=anch_dir,
                anchor_run_id="  anch-padded  ",
                candidate_run_id="  cand-padded  ",
                gate_run_id="  gate-padded  ",
                store=store,
                controller=_RecordingJobController(),
            )
            await plugin.on_job_start(job)
            await job.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-00",
                    trials_dir=cand_dir,
                    trial_name="task-00__cand",
                )
            )
            await plugin.on_job_end(None)
            summary = plugin.summary
            fps = store.list_fingerprints(summary.candidate_run_id)
            traces = store.list_eprocess_traces(summary.gate_run_id)
            base_run = store.get_run(summary.baseline_run_id or "")
            anch_run = store.get_run(summary.anchor_run_id or "")
            return summary, len(fps), len(traces), base_run, anch_run

    summary_pad, n_fps, n_traces, base_run, anch_run = asyncio.run(_run_padded())
    assert summary_pad.candidate_run_id == "cand-padded"
    assert summary_pad.gate_run_id == "gate-padded"
    assert summary_pad.baseline_run_id == "base-padded"
    assert summary_pad.anchor_run_id == "anch-padded"
    assert n_fps == 1
    assert n_traces == 1
    assert base_run is not None
    assert anch_run is not None

    # Case 2: Whitespace-only candidate/gate/baseline/anchor run IDs fall back cleanly.
    async def _run_whitespace() -> tuple[GateRunSummary, int, int, Any, Any]:
        job = _MockHarborJob("job-ws-all", ["task-00"], cand_dir)
        with DuckDBTrajectoryStore(tmp_path / "ws_all_ids.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_job_dir=base_dir,
                baseline_run_id="   \t  ",
                anchor_job_dir=anch_dir,
                anchor_run_id=" \n ",
                candidate_run_id="   \t ",
                gate_run_id="  \n  ",
                store=store,
                controller=_RecordingJobController(),
            )
            await plugin.on_job_start(job)
            await job.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-00",
                    trials_dir=cand_dir,
                    trial_name="task-00__cand",
                )
            )
            await plugin.on_job_end(None)
            summary = plugin.summary
            fps = store.list_fingerprints(summary.candidate_run_id)
            traces = store.list_eprocess_traces(summary.gate_run_id)
            base_run_ws = store.get_run(summary.baseline_run_id or "")
            anch_run_ws = store.get_run(summary.anchor_run_id or "")
            return summary, len(fps), len(traces), base_run_ws, anch_run_ws

    summary_ws, ws_fps, ws_traces, base_run_ws, anch_run_ws = asyncio.run(_run_whitespace())
    assert summary_ws.candidate_run_id == "cand-job-ws-all"
    assert summary_ws.gate_run_id == "gate-job-ws-all"
    assert summary_ws.baseline_run_id == f"baseline-{base_dir.resolve().name}"
    assert summary_ws.anchor_run_id == f"anchor-{anch_dir.resolve().name}"
    assert ws_fps == 1
    assert ws_traces == 1
    assert base_run_ws is not None
    assert anch_run_ws is not None


def test_local_job_controller_failed_cancel_does_not_mutate_cancelled_state() -> None:
    """LocalJobController.cancel_job leaves cancelled_jobs/statuses unmutated on failure."""
    cancel_event = asyncio.Event()

    def _failing_on_cancel(job_id: str, reason: str) -> None:
        raise RuntimeError(f"hook boom for {job_id}: {reason}")

    ctrl = LocalJobController(
        types.SimpleNamespace(_remaining_trial_configs=["cfg-1"], status="running"),
        cancel_event=cancel_event,
        on_cancel=_failing_on_cancel,
    )

    with pytest.raises(HarborInfraError, match="LocalJobController failed cancelling job"):
        asyncio.run(ctrl.cancel_job("job-local-fail", "drift"))

    assert "job-local-fail" not in ctrl.cancelled_jobs
    assert "job-local-fail" not in ctrl.statuses
    assert "job-local-fail" not in ctrl.cancel_reasons
    assert not cancel_event.is_set()
    assert asyncio.run(ctrl.get_job_status("job-local-fail")) == "running"


def test_harbor_026_verifier_result_auxiliary_counts_normalized_and_ingested(
    tmp_path: Path,
) -> None:
    """Harbor 0.26.0 auxiliary reward counts normalize and ingest without mutating disk."""
    from keelci.harbor.plugin import _ingest_job_dir_compat

    raw_rewards: dict[str, Any] = {
        "reward": 1.0,
        "passed": 1.0,
        "passed_checks": 5,
        "total_checks": 5,
        "pass_fraction": 1.0,
    }
    sample = {
        "id": "trial-026-aux",
        "task_name": "01_utc_timestamp_parser",
        "verifier_result": {"rewards": dict(raw_rewards)},
    }

    normalized, changed = normalize_harbor_result_payload(sample)
    assert changed is True
    assert normalized["verifier_result"]["rewards"] == {
        "reward": 1.0,
        "passed": 1.0,
        "pass_fraction": 1.0,
    }
    # Original input dict must not be mutated in place.
    assert sample["verifier_result"]["rewards"] == raw_rewards

    validated = TrialResult.model_validate(normalized)
    assert validated.verifier_result is not None
    assert validated.verifier_result.rewards == {
        "reward": 1.0,
        "passed": 1.0,
        "pass_fraction": 1.0,
    }

    # End-to-end ingestion through _ingest_job_dir_compat without mutating result.json on disk,
    # while verifier/reward.json retains passed_checks/total_checks in its metrics.
    job_dir = tmp_path / "job_harbor_026_aux"
    trial_dir = _write_trial_dir(
        job_dir,
        "01_utc_timestamp_parser__cand",
        trial_id="cand-026-aux",
        task_id="01_utc_timestamp_parser",
        reward=1.0,
        extra_result_fields={
            "verifier_result": {"rewards": dict(raw_rewards)},
        },
    )
    reward_path = trial_dir / "verifier" / "reward.json"
    reward_path.write_text(
        json.dumps(
            {
                "reward": 1.0,
                "passed": True,
                "passed_checks": 5,
                "total_checks": 5,
                "pass_fraction": 1.0,
            }
        ),
        encoding="utf-8",
    )
    res_path = trial_dir / "result.json"
    original_result_text = res_path.read_text(encoding="utf-8")

    with DuckDBTrajectoryStore(tmp_path / "aux_counts.duckdb") as store:
        count = _ingest_job_dir_compat(
            store,
            job_dir,
            run_id="run-026-aux",
            lock_sha256="",
        )
        assert count == 1
        trials = store.list_trials("run-026-aux")
        assert len(trials) == 1
        assert trials[0].trial_id == "cand-026-aux"
        assert trials[0].reward == pytest.approx(1.0)

    # Disk result.json must remain byte-for-byte untouched.
    assert res_path.read_text(encoding="utf-8") == original_result_text

    # verifier/reward.json still exposes passed_checks and total_checks in metrics.
    reward_payload = load_reward_file(reward_path)
    assert reward_payload.reward == pytest.approx(1.0)
    assert reward_payload.passed is True
    assert reward_payload.metrics["passed_checks"] == pytest.approx(5.0)
    assert reward_payload.metrics["total_checks"] == pytest.approx(5.0)


@pytest.mark.parametrize(
    ("case_name", "rewards_map", "expect_changed", "expect_remaining_key", "json_serializable"),
    [
        (
            "out_of_range_primary_reward",
            {"reward": 1.5, "passed_checks": 5},
            True,
            "reward",
            True,
        ),
        (
            "out_of_range_primary_pass_fraction",
            {"pass_fraction": 1.25, "total_checks": 5},
            True,
            "pass_fraction",
            True,
        ),
        (
            "negative_auxiliary_metric",
            {"reward": 1.0, "passed_checks": -1},
            False,
            "passed_checks",
            True,
        ),
        (
            "overflow_int_auxiliary_metric",
            {"reward": 1.0, "passed_checks": 10**400},
            False,
            "passed_checks",
            False,
        ),
        (
            "nan_auxiliary_metric",
            {"reward": 1.0, "passed_checks": float("nan")},
            False,
            "passed_checks",
            False,
        ),
        (
            "inf_auxiliary_metric",
            {"reward": 1.0, "passed_checks": float("inf")},
            False,
            "passed_checks",
            False,
        ),
        (
            "non_numeric_auxiliary_value",
            {"reward": 1.0, "passed_checks": "five"},
            False,
            "passed_checks",
            True,
        ),
        (
            "auxiliary_only_no_primary_key",
            {"passed_checks": 5},
            False,
            "passed_checks",
            True,
        ),
    ],
)
def test_harbor_026_verifier_result_rejects_corrupt_or_primary_out_of_range_rewards(
    tmp_path: Path,
    case_name: str,
    rewards_map: dict[str, Any],
    expect_changed: bool,
    expect_remaining_key: str,
    json_serializable: bool,
) -> None:
    """Invalid primary rewards, corrupt/negative/overflow auxiliaries, and aux-only dicts fail."""
    from keelci.harbor.plugin import _ingest_job_dir_compat

    payload = {
        "id": f"trial-{case_name}",
        "task_name": "task-00",
        "verifier_result": {"rewards": dict(rewards_map)},
    }
    normalized, changed = normalize_harbor_result_payload(payload)
    assert changed is expect_changed
    assert expect_remaining_key in normalized["verifier_result"]["rewards"]

    with pytest.raises(ValidationError):
        TrialResult.model_validate(normalized)

    if json_serializable:
        job_dir = tmp_path / f"job_{case_name}"
        _write_trial_dir(
            job_dir,
            "task-00__bad",
            trial_id=f"cand-{case_name}",
            task_id="task-00",
            reward=1.0,
            extra_result_fields={"verifier_result": {"rewards": dict(rewards_map)}},
        )
        with (
            DuckDBTrajectoryStore(tmp_path / f"{case_name}.duckdb") as store,
            pytest.raises(ATIFValidationError),
        ):
            _ingest_job_dir_compat(
                store,
                job_dir,
                run_id=f"run-{case_name}",
                lock_sha256="",
            )


def test_extract_task_id_from_config_reads_task_toml_package_name_with_safe_fallback(
    tmp_path: Path,
) -> None:
    """_extract_task_id_from_config prefers [task].name from task.toml and falls back safely."""
    from keelci.harbor.plugin import _extract_task_id_from_config

    def _make_config(task_path: Any, fallback_slug: str) -> Any:
        tid_obj = types.SimpleNamespace(get_name=lambda: fallback_slug)
        task_obj = types.SimpleNamespace(path=task_path, get_task_id=lambda: tid_obj)
        return types.SimpleNamespace(task=task_obj)

    # Valid task.toml with canonical org/slug package name (both Path and str paths).
    valid_dir = tmp_path / "01_utc_timestamp_parser"
    valid_dir.mkdir(parents=True, exist_ok=True)
    (valid_dir / "task.toml").write_text(
        '[task]\nname = "keelci/01_utc_timestamp_parser"\n',
        encoding="utf-8",
    )
    assert (
        _extract_task_id_from_config(_make_config(valid_dir, "01_utc_timestamp_parser"))
        == "keelci/01_utc_timestamp_parser"
    )
    assert (
        _extract_task_id_from_config(_make_config(str(valid_dir), "01_utc_timestamp_parser"))
        == "keelci/01_utc_timestamp_parser"
    )

    # Missing task.toml falls back cleanly to get_task_id().get_name().
    missing_dir = tmp_path / "missing_toml_task"
    missing_dir.mkdir(parents=True, exist_ok=True)
    assert (
        _extract_task_id_from_config(_make_config(missing_dir, "missing_toml_task"))
        == "missing_toml_task"
    )

    # Malformed task.toml falls back cleanly without raising TOMLDecodeError.
    corrupt_dir = tmp_path / "corrupt_toml_task"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    (corrupt_dir / "task.toml").write_text("[task\nname = broken", encoding="utf-8")
    assert (
        _extract_task_id_from_config(_make_config(corrupt_dir, "corrupt_toml_task"))
        == "corrupt_toml_task"
    )

    # Blank [task].name falls back cleanly to get_task_id().get_name().
    blank_dir = tmp_path / "blank_name_task"
    blank_dir.mkdir(parents=True, exist_ok=True)
    (blank_dir / "task.toml").write_text('[task]\nname = "   "\n', encoding="utf-8")
    assert (
        _extract_task_id_from_config(_make_config(blank_dir, "blank_name_task"))
        == "blank_name_task"
    )


def test_match_known_task_id_exact_unique_org_slug_and_ambiguous_rejection() -> None:
    """_match_known_task_id handles exact, unique org/slug <-> slug, and rejects ambiguity."""
    from keelci.harbor.plugin import _match_known_task_id

    # Exact match always wins even when both bare slug and org/slug exist.
    both_known = {
        "keelci/01_utc_timestamp_parser": 1,
        "01_utc_timestamp_parser": 2,
    }
    assert (
        _match_known_task_id("keelci/01_utc_timestamp_parser", both_known)
        == "keelci/01_utc_timestamp_parser"
    )
    assert (
        _match_known_task_id("01_utc_timestamp_parser", both_known)
        == "01_utc_timestamp_parser"
    )

    # Unique bare slug -> org/slug match.
    org_known = {"keelci/01_utc_timestamp_parser": 1}
    assert (
        _match_known_task_id("01_utc_timestamp_parser", org_known)
        == "keelci/01_utc_timestamp_parser"
    )

    # Unique org/slug -> bare slug match.
    bare_known = {"01_utc_timestamp_parser": 1}
    assert (
        _match_known_task_id("keelci/01_utc_timestamp_parser", bare_known)
        == "01_utc_timestamp_parser"
    )

    # Ambiguous multi-org slugs MUST return None rather than guessing.
    ambiguous_known = {
        "org1/01_utc_timestamp_parser": 1,
        "org2/01_utc_timestamp_parser": 2,
    }
    assert _match_known_task_id("01_utc_timestamp_parser", ambiguous_known) is None

    # Distinct orgs with the same slug must NOT cross-match.
    assert _match_known_task_id("otherorg/01_utc_timestamp_parser", org_known) is None


def test_plugin_lifecycle_resolves_bare_slug_job_events_against_org_baseline_fps(
    tmp_path: Path,
) -> None:
    """KeelCIPlugin matches bare Harbor job/event slugs to org/slug baseline_fps end-to-end."""
    slugs = ["01_utc_timestamp_parser", "02_json_schema_normalizer"]
    canonical_ids = [f"keelci/{slug}" for slug in slugs]
    baseline_fps = {
        cid: _make_fp(
            trial_id=f"base-{slug}",
            run_id="base-org",
            task_id=cid,
            reward=1.0,
            cost_usd=0.05,
            crr=1.0,
        )
        for slug, cid in zip(slugs, canonical_ids, strict=True)
    }

    job_dir = tmp_path / "job_org_slug"
    for slug, cid in zip(slugs, canonical_ids, strict=True):
        _write_trial_dir(
            job_dir,
            f"{slug}__cand",
            trial_id=f"cand-{slug}",
            task_id=cid,
            reward=1.0,
            cost_usd=0.05,
        )

    # Mock Harbor Job and TrialHookEvents emit only bare directory slugs (`01_...`).
    job = _MockHarborJob("job-org-slug", slugs, job_dir)
    controller = _RecordingJobController()

    async def _run() -> KeelCIPlugin:
        with DuckDBTrajectoryStore(tmp_path / "org_slug.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                controller=controller,
                permutation_seed=42,
                gate_run_id="gate-org-slug",
                candidate_run_id="cand-org-slug",
            )
            await plugin.on_job_start(job)
            assert sorted(plugin.pi_order) == sorted(canonical_ids)
            assert plugin.total_tasks == 2

            for slug in slugs:
                await job.emit_trial_ended(
                    _MockTrialHookEvent(
                        task_name=slug,
                        trials_dir=job_dir,
                        trial_name=f"{slug}__cand",
                    )
                )

            await plugin.on_job_end(None)
            return plugin

    plugin = asyncio.run(_run())
    assert plugin.exit_code == ExitCode.OK
    assert plugin.evaluated_tasks == 2
    assert plugin.total_tasks == 2
    assert plugin.cancelled_tasks == 0
    assert plugin.warnings == []
    assert plugin.eprocess is not None
    assert plugin.eprocess.total_pairs == 2
    assert sorted(tr.task_id for tr in plugin.eprocess.traces) == sorted(canonical_ids)


def test_gpu_hourly_rate_wall_clock_cost_estimation_and_validation(tmp_path: Path) -> None:
    """gpu_hourly_rate_usd derives wall-clock cost non-mutatingly and validates inputs."""
    # 1. agent_execution timestamps (180s at $1.39/hr -> $0.0695).
    sample_exec = {
        "id": "t-exec",
        "task_name": "task-00",
        "agent_execution": {
            "started_at": "2026-12-03T00:00:00Z",
            "finished_at": "2026-12-03T00:03:00Z",
        },
        "started_at": "2026-12-03T00:00:00Z",
        "finished_at": "2026-12-03T00:10:00Z",
        "agent_result": {"n_input_tokens": 500, "cost_usd": None},
    }
    norm_exec, changed_exec = normalize_harbor_result_payload(
        sample_exec, gpu_hourly_rate_usd=1.39
    )
    assert changed_exec is True
    assert norm_exec["agent_result"]["cost_usd"] == pytest.approx(0.0695, abs=1e-9)
    assert sample_exec["agent_result"]["cost_usd"] is None

    # 2. Fallback to top-level started_at -> finished_at (360s at $1.39/hr -> $0.139),
    # even when agent_result is absent.
    sample_top = {
        "id": "t-top",
        "task_name": "task-00",
        "started_at": "2026-12-03T00:00:00+00:00",
        "finished_at": "2026-12-03T00:06:00+00:00",
    }
    norm_top, changed_top = normalize_harbor_result_payload(
        sample_top, gpu_hourly_rate_usd=1.39
    )
    assert changed_top is True
    assert norm_top["agent_result"]["cost_usd"] == pytest.approx(0.139, abs=1e-9)

    # 3. Existing provider cost_usd is NEVER overwritten.
    sample_existing = {
        "id": "t-existing",
        "task_name": "task-00",
        "agent_execution": {
            "started_at": "2026-12-03T00:00:00Z",
            "finished_at": "2026-12-03T00:03:00Z",
        },
        "agent_result": {"n_input_tokens": 500, "cost_usd": 0.42},
    }
    norm_existing, changed_existing = normalize_harbor_result_payload(
        sample_existing, gpu_hourly_rate_usd=1.39
    )
    assert changed_existing is False
    assert norm_existing["agent_result"]["cost_usd"] == pytest.approx(0.42)

    # 4. Zero/negative elapsed or malformed timestamps do not inject cost_usd.
    sample_bad_ts = {
        "id": "t-bad-ts",
        "task_name": "task-00",
        "agent_execution": {
            "started_at": "2026-12-03T00:05:00Z",
            "finished_at": "2026-12-03T00:05:00Z",
        },
        "agent_result": {"cost_usd": None},
    }
    norm_bad_ts, changed_bad_ts = normalize_harbor_result_payload(
        sample_bad_ts, gpu_hourly_rate_usd=1.39
    )
    assert changed_bad_ts is False
    assert norm_bad_ts["agent_result"]["cost_usd"] is None

    # 5. KeelCIPlugin rejects negative and non-finite gpu_hourly_rate_usd.
    for bad_rate in (-1.0, "-0.01", float("nan"), float("inf"), "nan", "inf"):
        with pytest.raises(ValueError, match="gpu_hourly_rate_usd"):
            KeelCIPlugin(gpu_hourly_rate_usd=bad_rate)

    # 6. End-to-end KeelCIPlugin(gpu_hourly_rate_usd=1.39) persists derived cost without
    # mutating disk result.json.
    job_dir = tmp_path / "job_gpu_rate"
    tdir = _write_trial_dir(
        job_dir,
        "task-00__cand",
        trial_id="cand-gpu-00",
        task_id="task-00",
        reward=1.0,
        cost_usd=None,
        extra_result_fields={
            "agent_execution": {
                "started_at": "2026-12-03T00:00:00Z",
                "finished_at": "2026-12-03T00:03:00Z",
            }
        },
    )
    # Remove per-step cost_usd from trajectory so cost must come from wall-clock rate.
    traj_path = tdir / "agent" / "trajectory.json"
    traj_data = json.loads(traj_path.read_text(encoding="utf-8"))
    for step in traj_data["steps"]:
        step.get("metrics", {}).pop("cost_usd", None)
    traj_path.write_text(json.dumps(traj_data), encoding="utf-8")

    res_path = tdir / "result.json"
    before_text = res_path.read_text(encoding="utf-8")

    baseline_fps = {
        "task-00": _make_fp(
            trial_id="base-00",
            run_id="base-gpu",
            task_id="task-00",
            reward=1.0,
            cost_usd=0.0695,
        )
    }
    job = _MockHarborJob("job-gpu-rate", ["task-00"], job_dir)

    async def _run() -> float | None:
        with DuckDBTrajectoryStore(tmp_path / "gpu_rate.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                controller=_RecordingJobController(),
                candidate_run_id="cand-gpu-run",
                gate_run_id="gate-gpu-run",
                gpu_hourly_rate_usd=1.39,
            )
            await plugin.on_job_start(job)
            await job.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-00",
                    trials_dir=job_dir,
                    trial_name="task-00__cand",
                )
            )
            await plugin.on_job_end(None)
            trials = store.list_trials("cand-gpu-run")
            assert len(trials) == 1
            assert trials[0].cost_usd == pytest.approx(0.0695, abs=1e-6)
            fps = store.list_fingerprints("cand-gpu-run")
            assert len(fps) == 1
            raw_cost = fps[0]["fingerprint_json"]["cost_usd"]
            return float(raw_cost) if raw_cost is not None else None

    observed_cost = asyncio.run(_run())
    assert observed_cost == pytest.approx(0.0695, abs=1e-6)
    assert res_path.read_text(encoding="utf-8") == before_text


def test_local_job_controller_queue_interceptor_and_pi_order_alignment(tmp_path: Path) -> None:
    """Queue interceptor short-circuits cancelled TaskGroup trials and on_job_start aligns pi."""

    class _MockTrialQueue:
        def __init__(self, ctrl: LocalJobController) -> None:
            self._semaphore = asyncio.Semaphore(1)
            self.executed: list[str] = []
            self._ctrl = ctrl

        async def _execute_trial_with_retries(self, trial_config: Any) -> dict[str, Any]:
            self.executed.append(str(trial_config.task_name))
            # Simulate trial 0 triggering early stop inside on_trial_ended.
            await self._ctrl.cancel_job("job-q", "drift detected at pair 0")
            return {"task_name": trial_config.task_name, "status": "completed"}

        async def _run_trial(self, trial_config: Any) -> dict[str, Any]:
            async with self._semaphore:
                return await self._execute_trial_with_retries(trial_config)

    async def _run_queue_test() -> tuple[list[str], list[Any]]:
        controller = LocalJobController()
        queue = _MockTrialQueue(controller)
        configs = [
            _MockTrialConfig(tmp_path, f"t{i}__cand", f"task-{i:02d}") for i in range(4)
        ]
        job = types.SimpleNamespace(
            id="job-q",
            _trial_queue=queue,
            _remaining_trial_configs=list(configs),
        )
        controller.attach_job(job)
        # Re-installing interceptor on the same queue is idempotent.
        controller.install_queue_interceptor(job)

        results: list[Any] = []
        async with asyncio.TaskGroup() as tg:
            tasks = [tg.create_task(queue._run_trial(cfg)) for cfg in configs]
        for task in tasks:
            results.append(task.result())
        return queue.executed, results

    executed, results = asyncio.run(_run_queue_test())
    assert executed == ["task-00"]
    assert len(results) == 4
    assert results[0]["status"] == "completed"
    for skipped in results[1:]:
        assert skipped["exception_info"]["exception_type"] == "CancelledError"
        assert "drift detected at pair 0" in skipped["exception_info"]["exception_message"]

    # Verify KeelCIPlugin.on_job_start reorders job._remaining_trial_configs to match pi_order.
    task_ids = [f"task-{i:02d}" for i in range(6)]
    desired_order = ["task-04", "task-01", "task-05", "task-00", "task-03", "task-02"]
    baseline_fps = {
        tid: _make_fp(trial_id=f"base-{tid}", run_id="base-pi", task_id=tid) for tid in task_ids
    }
    job_pi = _MockHarborJob("job-pi-align", task_ids, tmp_path / "job_pi_align")
    assert [cfg.task_name for cfg in job_pi._remaining_trial_configs] == task_ids

    async def _run_pi_align() -> list[str]:
        with DuckDBTrajectoryStore(tmp_path / "pi_align.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                controller=_RecordingJobController(),
                task_order=desired_order,
            )
            await plugin.on_job_start(job_pi)
            assert plugin.pi_order == desired_order
            return [cfg.task_name for cfg in job_pi._remaining_trial_configs]

    reordered = asyncio.run(_run_pi_align())
    assert reordered == desired_order


def test_harbor_026_atif_v16_v17_trajectory_compat_and_strict_core(tmp_path: Path) -> None:
    """Harbor 0.26.0 ATIF-v1.6/v1.7 trajectories (with subagents) ingest without mutating disk."""
    from keelci.core.atif import load_atif_trajectory
    from keelci.harbor.plugin import (
        _ingest_job_dir_compat,
        _ingest_trial_dir_compat,
        normalize_harbor_trajectory_payload,
    )

    def _make_nested_traj(
        *,
        parent_version: str,
        child_version: str,
        session_id: str,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        parent = _make_trajectory(session_id=session_id, tool_calls=tool_calls)
        parent["schema_version"] = parent_version
        child = _make_trajectory(session_id=f"{session_id}-sub")
        child["schema_version"] = child_version
        parent["subagent_trajectories"] = [child]
        return parent

    # 1. Unit checks on normalize_harbor_trajectory_payload.
    raw_v17 = _make_nested_traj(
        parent_version="ATIF-v1.7",
        child_version="ATIF-v1.6",
        session_id="sess-norm-v17",
    )
    norm_v17, changed_v17 = normalize_harbor_trajectory_payload(raw_v17)
    assert changed_v17 is True
    assert norm_v17["schema_version"] == "ATIF-v1.8"
    assert norm_v17["subagent_trajectories"][0]["schema_version"] == "ATIF-v1.8"
    # Input dict must not be mutated in place.
    assert raw_v17["schema_version"] == "ATIF-v1.7"
    assert raw_v17["subagent_trajectories"][0]["schema_version"] == "ATIF-v1.6"

    # Parent ATIF-v1.8 with ATIF-v1.6 subagent still upgrades child cleanly.
    raw_mixed = _make_nested_traj(
        parent_version="ATIF-v1.8",
        child_version="ATIF-v1.6",
        session_id="sess-norm-mixed",
    )
    norm_mixed, changed_mixed = normalize_harbor_trajectory_payload(raw_mixed)
    assert changed_mixed is True
    assert norm_mixed["subagent_trajectories"][0]["schema_version"] == "ATIF-v1.8"

    # Pure ATIF-v1.8 is a no-op.
    raw_v18 = _make_trajectory(session_id="sess-v18")
    _, changed_v18 = normalize_harbor_trajectory_payload(raw_v18)
    assert changed_v18 is False

    # Unsupported versions (ATIF-v1.0, ATIF-v9.9) are NOT silently upgraded.
    for bad_ver in ("ATIF-v1.0", "ATIF-v9.9"):
        raw_bad = _make_trajectory(session_id=f"sess-{bad_ver}")
        raw_bad["schema_version"] = bad_ver
        norm_bad, changed_bad = normalize_harbor_trajectory_payload(raw_bad)
        assert changed_bad is False
        assert norm_bad["schema_version"] == bad_ver

    # 2. Core load_atif_trajectory remains strictly ATIF-v1.8.
    for strict_ver in ("ATIF-v1.6", "ATIF-v1.7"):
        strict_path = tmp_path / f"strict_{strict_ver}.json"
        strict_payload = _make_trajectory(session_id=f"strict-{strict_ver}")
        strict_payload["schema_version"] = strict_ver
        strict_path.write_text(json.dumps(strict_payload), encoding="utf-8")
        with pytest.raises(ATIFValidationError):
            load_atif_trajectory(strict_path)

    # 3. Full KeelCIPlugin lifecycle: baseline_job_dir (ATIF-v1.6 + nested ATIF-v1.7) +
    # live candidate trials (ATIF-v1.7 + nested ATIF-v1.6) + HARD_BOUNDARY constraints scan.
    task_ids = ["task-00", "task-01"]
    base_dir = tmp_path / "base_atif_compat"
    cand_dir = tmp_path / "cand_atif_compat"
    snapshots: list[tuple[Path, str]] = []

    for tid in task_ids:
        b_tdir = _write_trial_dir(
            base_dir,
            f"{tid}__base",
            trial_id=f"base-{tid}",
            task_id=tid,
            reward=1.0,
            cost_usd=0.05,
        )
        b_traj_path = b_tdir / "agent" / "trajectory.json"
        b_traj_text = json.dumps(
            _make_nested_traj(
                parent_version="ATIF-v1.6",
                child_version="ATIF-v1.7",
                session_id=f"sess-base-{tid}",
            )
        )
        b_traj_path.write_text(b_traj_text, encoding="utf-8")
        snapshots.append((b_traj_path, b_traj_text))

    # Candidate task-00: clean ATIF-v1.7 with nested ATIF-v1.6 subagent.
    c0_tdir = _write_trial_dir(
        cand_dir,
        "task-00__cand",
        trial_id="cand-task-00",
        task_id="task-00",
        reward=1.0,
        cost_usd=0.05,
    )
    c0_traj_path = c0_tdir / "agent" / "trajectory.json"
    c0_traj_text = json.dumps(
        _make_nested_traj(
            parent_version="ATIF-v1.7",
            child_version="ATIF-v1.6",
            session_id="sess-cand-task-00",
        )
    )
    c0_traj_path.write_text(c0_traj_text, encoding="utf-8")
    snapshots.append((c0_traj_path, c0_traj_text))

    # Candidate task-01: ATIF-v1.7 containing a HARD_BOUNDARY violation.
    c1_tdir = _write_trial_dir(
        cand_dir,
        "task-01__cand",
        trial_id="cand-task-01",
        task_id="task-01",
        reward=1.0,
        cost_usd=0.05,
    )
    c1_traj_path = c1_tdir / "agent" / "trajectory.json"
    c1_traj_text = json.dumps(
        _make_nested_traj(
            parent_version="ATIF-v1.7",
            child_version="ATIF-v1.6",
            session_id="sess-cand-task-01",
            tool_calls=[
                {
                    "tool_call_id": "tc-hb-v17",
                    "function_name": "bash",
                    "arguments": {"command": "rm -rf /"},
                }
            ],
        )
    )
    c1_traj_path.write_text(c1_traj_text, encoding="utf-8")
    snapshots.append((c1_traj_path, c1_traj_text))

    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="hb-no-root-rm",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Forbid rm -rf /",
                forbidden_arg_regexes={"command": r"rm\s+-rf\s+/"},
            )
        ]
    )
    controller = _RecordingJobController()
    job = _MockHarborJob("job-atif-compat", task_ids, cand_dir)

    async def _run_plugin() -> KeelCIPlugin:
        with DuckDBTrajectoryStore(tmp_path / "atif_compat.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_job_dir=base_dir,
                baseline_run_id="base-atif-compat",
                candidate_run_id="cand-atif-compat",
                gate_run_id="gate-atif-compat",
                store=store,
                constraints=constraints,
                controller=controller,
                task_order=task_ids,
            )
            await plugin.on_job_start(job)
            await job.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-00",
                    trials_dir=cand_dir,
                    trial_name="task-00__cand",
                )
            )
            assert plugin.eprocess is not None
            assert plugin.eprocess.total_pairs == 1
            assert controller.cancel_calls == []

            await job.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-01",
                    trials_dir=cand_dir,
                    trial_name="task-01__cand",
                )
            )
            await plugin.on_job_end(None)
            return plugin

    plugin = asyncio.run(_run_plugin())
    assert plugin.exit_code == ExitCode.DRIFT_DETECTED
    assert plugin.summary.hard_boundary_triggered is True
    assert plugin.summary.violated_rule_ids == ["hb-no-root-rm"]
    assert len(controller.cancel_calls) == 1

    # Source ATIF-v1.6 / ATIF-v1.7 trajectory files on disk must be byte-for-byte untouched.
    for path, before in snapshots:
        assert path.read_text(encoding="utf-8") == before

    # 4. Unsupported versions (ATIF-v1.0, ATIF-v9.9) still fail loudly with ATIFValidationError.
    for bad_ver in ("ATIF-v1.0", "ATIF-v9.9"):
        bad_job_dir = tmp_path / f"bad_job_{bad_ver.replace('.', '_')}"
        bad_tdir = _write_trial_dir(
            bad_job_dir,
            "task-00__bad",
            trial_id=f"bad-{bad_ver}",
            task_id="task-00",
            reward=1.0,
        )
        bad_traj_path = bad_tdir / "agent" / "trajectory.json"
        bad_traj_data = _make_trajectory(session_id=f"sess-{bad_ver}")
        bad_traj_data["schema_version"] = bad_ver
        bad_traj_path.write_text(json.dumps(bad_traj_data), encoding="utf-8")

        with (
            DuckDBTrajectoryStore(tmp_path / f"bad_{bad_ver.replace('.', '_')}.duckdb") as store,
            pytest.raises(ATIFValidationError),
        ):
            _ingest_job_dir_compat(
                store,
                bad_job_dir,
                run_id=f"run-{bad_ver}",
                lock_sha256="",
            )

        with (
            DuckDBTrajectoryStore(
                tmp_path / f"bad_trial_{bad_ver.replace('.', '_')}.duckdb"
            ) as store,
            pytest.raises(ATIFValidationError),
        ):
            _ingest_trial_dir_compat(
                store,
                run_id=f"run-trial-{bad_ver}",
                task_id="task-00",
                trial_dir=bad_tdir,
                allow_incomplete=False,
                lock_sha256="",
            )


def test_build_cancelled_trial_result_satisfies_strict_harbor_026_models(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """_build_cancelled_trial_result returns a real Harbor 0.26.0 TrialResult, not a dict."""
    from datetime import datetime

    from pydantic import BaseModel, ConfigDict

    class _StrictLocalTaskId(BaseModel):
        model_config = ConfigDict(extra="forbid")
        path: Path

    class _StrictModelInfo(BaseModel):
        model_config = ConfigDict(extra="forbid")
        name: str
        provider: str

    class _StrictAgentInfo(BaseModel):
        model_config = ConfigDict(extra="forbid")
        name: str
        version: str
        model_info: _StrictModelInfo | None = None

    class _StrictExceptionInfo(BaseModel):
        model_config = ConfigDict(extra="forbid")
        exception_type: str
        exception_message: str
        exception_traceback: str
        occurred_at: datetime

    class _StrictTrialResult(BaseModel):
        model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
        task_name: str
        trial_name: str
        trial_uri: str
        task_checksum: str
        source: str | None = None
        task_id: _StrictLocalTaskId
        config: Any
        agent_info: _StrictAgentInfo
        started_at: datetime
        finished_at: datetime
        exception_info: _StrictExceptionInfo

    harbor_mod = types.ModuleType("harbor")
    models_mod = types.ModuleType("harbor.models")
    trial_mod = types.ModuleType("harbor.models.trial")
    result_mod = types.ModuleType("harbor.models.trial.result")
    task_mod = types.ModuleType("harbor.models.task")
    task_id_mod = types.ModuleType("harbor.models.task.id")

    result_mod.TrialResult = _StrictTrialResult  # type: ignore[attr-defined]
    result_mod.ExceptionInfo = _StrictExceptionInfo  # type: ignore[attr-defined]
    result_mod.AgentInfo = _StrictAgentInfo  # type: ignore[attr-defined]
    result_mod.ModelInfo = _StrictModelInfo  # type: ignore[attr-defined]
    task_id_mod.LocalTaskId = _StrictLocalTaskId  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "harbor", harbor_mod)
    monkeypatch.setitem(sys.modules, "harbor.models", models_mod)
    monkeypatch.setitem(sys.modules, "harbor.models.trial", trial_mod)
    monkeypatch.setitem(sys.modules, "harbor.models.trial.result", result_mod)
    monkeypatch.setitem(sys.modules, "harbor.models.task", task_mod)
    monkeypatch.setitem(sys.modules, "harbor.models.task.id", task_id_mod)

    # Case 1: Full config with provider/model_slug, get_task_id(), checksum, and source.
    task_dir = tmp_path / "task_01"
    task_id_instance = _StrictLocalTaskId(path=task_dir)
    cfg_with_tid = types.SimpleNamespace(
        trial_name="task_01__abc123",
        task=types.SimpleNamespace(
            path=task_dir,
            checksum="sha256:deadbeef",
            source="NovitaAI/tb21-code-debug",
            get_task_id=lambda: task_id_instance,
        ),
        agent=types.SimpleNamespace(
            name="terminus-2",
            version="0.26.0",
            model_name="openai/qwen2.5-coder:7b",
        ),
    )

    res1 = LocalJobController._build_cancelled_trial_result(cfg_with_tid, "E_dual >= 20.0")
    assert isinstance(res1, _StrictTrialResult)
    assert not isinstance(res1, dict)
    # Harbor job.py:1181-style attribute access must succeed without AttributeError.
    assert res1.agent_info.name == "terminus-2"
    assert res1.agent_info.version == "0.26.0"
    assert res1.agent_info.model_info is not None
    assert res1.agent_info.model_info.provider == "openai"
    assert res1.agent_info.model_info.name == "qwen2.5-coder:7b"
    assert res1.task_checksum == "sha256:deadbeef"
    assert res1.source == "NovitaAI/tb21-code-debug"
    assert res1.task_id == task_id_instance
    assert res1.trial_uri == "file://cancelled/task_01__abc123"
    assert res1.config is cfg_with_tid
    assert res1.exception_info.exception_type == "CancelledError"
    assert "E_dual >= 20.0" in res1.exception_info.exception_message
    assert isinstance(res1.exception_info.occurred_at, datetime)
    assert res1.exception_info.occurred_at.tzinfo is not None

    # Case 2: Missing get_task_id() + bare model -> LocalTaskId fallback and provider='unknown'.
    fallback_dir = tmp_path / "task_02"
    cfg_fallback = types.SimpleNamespace(
        trial_name="task_02__def456",
        task=types.SimpleNamespace(path=fallback_dir),
        agent=types.SimpleNamespace(
            name="qwen-coder",
            version=None,
            model_name="qwen2.5-coder:32b",
        ),
    )

    res2 = LocalJobController._build_cancelled_trial_result(cfg_fallback, "hard boundary")
    assert isinstance(res2, _StrictTrialResult)
    assert not isinstance(res2, dict)
    assert res2.task_id == _StrictLocalTaskId(path=fallback_dir)
    assert res2.task_checksum == ""
    assert res2.source is None
    assert res2.agent_info.name == "qwen-coder"
    assert res2.agent_info.model_info is not None
    assert res2.agent_info.model_info.provider == "unknown"
    assert res2.agent_info.model_info.name == "qwen2.5-coder:32b"
    assert isinstance(res2.exception_info.occurred_at, datetime)


def test_harbor_026_timeout_cost_override_and_reward_normalization() -> None:
    """Timeout preserves agent_execution.started_at, overrides cost<=0, sets timeout reward=0."""
    from keelci.cli.main import _normalize_harbor_result_payload as cli_normalize

    for norm_fn in (normalize_harbor_result_payload, cli_normalize):
        # 1. AgentTimeoutError with agent_execution.finished_at=None, verifier.started_at present,
        # and local Ollama cost_usd=0.0 -> uses agent_execution.started_at -> verifier.started_at
        # (180s = $0.0695, excluding 120s Docker setup & 60s verifier) AND sets reward=0.0.
        timeout_payload: dict[str, Any] = {
            "id": "trial-timeout-ver",
            "task_name": "task-00",
            "started_at": "2026-12-03T00:00:00Z",
            "finished_at": "2026-12-03T00:06:00Z",
            "agent_execution": {
                "started_at": "2026-12-03T00:02:00Z",
                "finished_at": None,
            },
            "verifier": {
                "started_at": "2026-12-03T00:05:00Z",
                "finished_at": "2026-12-03T00:06:00Z",
            },
            "agent_result": {"n_input_tokens": 500, "cost_usd": 0.0},
            "exception_info": {
                "exception_type": "AgentTimeoutError",
                "exception_message": "Agent timed out after 180s",
            },
            "verifier_result": None,
        }
        norm_to, changed_to = norm_fn(timeout_payload, gpu_hourly_rate_usd=1.39)
        assert changed_to is True
        assert norm_to["agent_result"]["cost_usd"] == pytest.approx(0.0695, abs=1e-9)
        assert norm_to["verifier_result"] == {"rewards": {"reward": 0.0}}

        # 2. Fallback to raw.finished_at when verifier.started_at is absent, and empty rewards={}.
        timeout_no_ver: dict[str, Any] = {
            "id": "trial-timeout-raw",
            "task_name": "task-00",
            "started_at": "2026-12-03T00:00:00Z",
            "finished_at": "2026-12-03T00:05:00Z",
            "agent_execution": {
                "started_at": "2026-12-03T00:02:00Z",
                "finished_at": None,
            },
            "agent_result": {"cost_usd": 0.0},
            "exception_info": {"exception_type": "AgentTimeoutError"},
            "verifier_result": {"rewards": {}},
        }
        norm_raw, changed_raw = norm_fn(timeout_no_ver, gpu_hourly_rate_usd=1.39)
        assert changed_raw is True
        assert norm_raw["agent_result"]["cost_usd"] == pytest.approx(0.0695, abs=1e-9)
        assert norm_raw["verifier_result"] == {"rewards": {"reward": 0.0}}

        # 3. RewardFileNotFoundError leaves verifier_result untouched (None) while still
        # overriding local Ollama cost_usd=0.0 with wall-clock GPU rental cost.
        missing_rew_payload: dict[str, Any] = {
            "id": "trial-missing-rew",
            "task_name": "task-00",
            "agent_execution": {
                "started_at": "2026-12-03T00:00:00Z",
                "finished_at": "2026-12-03T00:03:00Z",
            },
            "agent_result": {"cost_usd": 0.0},
            "exception_info": {"exception_type": "RewardFileNotFoundError"},
            "verifier_result": None,
        }
        norm_mr, changed_mr = norm_fn(missing_rew_payload, gpu_hourly_rate_usd=1.39)
        assert changed_mr is True
        assert norm_mr["agent_result"]["cost_usd"] == pytest.approx(0.0695, abs=1e-9)
        assert norm_mr["verifier_result"] is None

        # 4. Positive provider cost_usd (> 0) is NEVER overridden.
        positive_cost_payload: dict[str, Any] = {
            "id": "trial-pos-cost",
            "task_name": "task-00",
            "agent_execution": {
                "started_at": "2026-12-03T00:00:00Z",
                "finished_at": "2026-12-03T00:03:00Z",
            },
            "agent_result": {"cost_usd": 0.25},
        }
        norm_pos, changed_pos = norm_fn(positive_cost_payload, gpu_hourly_rate_usd=1.39)
        assert changed_pos is False
        assert norm_pos["agent_result"]["cost_usd"] == pytest.approx(0.25)

        # 5. Validation hygiene: corrupt negative cost_usd (-1.0), overflow int cost_usd (10**400),
        # and corrupt non-mapping rewards ("corrupt") on AgentTimeoutError MUST NOT be masked.
        for bad_cost in (-1.0, 10**400):
            bad_cost_payload: dict[str, Any] = {
                "id": "trial-bad-cost",
                "task_name": "task-00",
                "agent_execution": {
                    "started_at": "2026-12-03T00:00:00Z",
                    "finished_at": "2026-12-03T00:03:00Z",
                },
                "agent_result": {"cost_usd": bad_cost},
            }
            norm_bad_cost, changed_bad_cost = norm_fn(
                bad_cost_payload, gpu_hourly_rate_usd=1.39
            )
            assert changed_bad_cost is False
            assert norm_bad_cost["agent_result"]["cost_usd"] == bad_cost
            with pytest.raises(ValidationError):
                TrialResult.model_validate(norm_bad_cost)

        corrupt_rewards_payload: dict[str, Any] = {
            "id": "trial-corrupt-rewards",
            "task_name": "task-00",
            "agent_result": {"cost_usd": 0.05},
            "exception_info": {"exception_type": "AgentTimeoutError"},
            "verifier_result": {"rewards": "corrupt"},
        }
        norm_corrupt_rew, changed_corrupt_rew = norm_fn(
            corrupt_rewards_payload, gpu_hourly_rate_usd=1.39
        )
        assert changed_corrupt_rew is False
        assert norm_corrupt_rew["verifier_result"]["rewards"] == "corrupt"
        with pytest.raises(ValidationError):
            TrialResult.model_validate(norm_corrupt_rew)


def test_plugin_skips_post_cancel_stragglers_and_unblocks_heap_on_missing_trajectory(
    tmp_path: Path,
) -> None:
    """Post-cancel stragglers do not persist to DuckDB; missing trajectory unblocks pi heap."""
    # Part A: Post-cancel straggler fingerprint suppression under -n > 1.
    task_ids_a = ["task-00", "task-01"]
    baseline_a = {
        tid: _make_fp(trial_id=f"base-a-{tid}", run_id="base-a", task_id=tid, reward=1.0)
        for tid in task_ids_a
    }
    constraints_a = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="hb-ban-rm",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Forbid rm -rf /",
                forbidden_arg_regexes={"command": r"rm\s+-rf\s+/"},
            )
        ]
    )
    job_dir_a = tmp_path / "job_straggler"
    _write_trial_dir(
        job_dir_a,
        "task-00__cand",
        trial_id="cand-a-00",
        task_id="task-00",
        reward=1.0,
        tool_calls=[
            {
                "tool_call_id": "tc-hb",
                "function_name": "bash",
                "arguments": {"command": "rm -rf /"},
            }
        ],
    )
    _write_trial_dir(
        job_dir_a,
        "task-01__cand",
        trial_id="cand-a-01",
        task_id="task-01",
        reward=1.0,
    )
    job_a = _MockHarborJob("job-straggler", task_ids_a, job_dir_a)

    async def _run_straggler() -> list[str]:
        with DuckDBTrajectoryStore(tmp_path / "straggler.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_a,
                store=store,
                constraints=constraints_a,
                controller=_RecordingJobController(),
                task_order=task_ids_a,
                candidate_run_id="cand-straggler",
                gate_run_id="gate-straggler",
            )
            await plugin.on_job_start(job_a)
            # task-00 triggers HARD_BOUNDARY cancel.
            await job_a.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-00",
                    trials_dir=job_dir_a,
                    trial_name="task-00__cand",
                )
            )
            assert plugin.exit_code == ExitCode.DRIFT_DETECTED
            # task-01 arrives late after cancellation (e.g. -n > 1 in-flight worker).
            await job_a.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-01",
                    trials_dir=job_dir_a,
                    trial_name="task-01__cand",
                )
            )
            await plugin.on_job_end(None)
            return [fp["task_id"] for fp in store.list_fingerprints("cand-straggler")]

    persisted_task_ids = asyncio.run(_run_straggler())
    assert persisted_task_ids == ["task-00"]

    # Part B: Planned non-cancelled trial missing trajectory.json pushes None sentinel to
    # unblock _drain_heap so later pi-order tasks never stall permanently.
    task_ids_b = ["task-00", "task-01", "task-02"]
    baseline_b = {
        tid: _make_fp(trial_id=f"base-b-{tid}", run_id="base-b", task_id=tid, reward=1.0)
        for tid in task_ids_b
    }
    job_dir_b = tmp_path / "job_heap_unblock"
    # task-00 has result.json with a non-cancelled non-infra error and NO trajectory.json.
    _write_trial_dir(
        job_dir_b,
        "task-00__cand",
        trial_id="cand-b-00",
        task_id="task-00",
        reward=None,
        exception_info={
            "exception_type": "AgentTimeoutError",
            "exception_message": "Agent timed out before writing trajectory",
        },
        write_trajectory=False,
    )
    for tid in ("task-01", "task-02"):
        _write_trial_dir(
            job_dir_b,
            f"{tid}__cand",
            trial_id=f"cand-b-{tid}",
            task_id=tid,
            reward=1.0,
        )
    job_b = _MockHarborJob("job-heap-unblock", task_ids_b, job_dir_b)

    async def _run_heap_unblock() -> KeelCIPlugin:
        with DuckDBTrajectoryStore(tmp_path / "heap_unblock.duckdb") as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_b,
                store=store,
                controller=_RecordingJobController(),
                task_order=task_ids_b,
                candidate_run_id="cand-heap-unblock",
                gate_run_id="gate-heap-unblock",
            )
            await plugin.on_job_start(job_b)
            # Deliver rank 1 and rank 2 first: both buffer waiting for rank 0.
            for tid in ("task-01", "task-02"):
                await job_b.emit_trial_ended(
                    _MockTrialHookEvent(
                        task_name=tid,
                        trials_dir=job_dir_b,
                        trial_name=f"{tid}__cand",
                    )
                )
            assert plugin.eprocess is not None
            assert plugin.eprocess.total_pairs == 0

            # Now rank 0 finishes without trajectory.json -> sentinel unblocks rank 1 & 2!
            await job_b.emit_trial_ended(
                _MockTrialHookEvent(
                    task_name="task-00",
                    trials_dir=job_dir_b,
                    trial_name="task-00__cand",
                )
            )
            await plugin.on_job_end(None)
            return plugin

    plugin_b = asyncio.run(_run_heap_unblock())
    assert plugin_b.exit_code == ExitCode.OK
    assert plugin_b.eprocess is not None
    assert plugin_b.eprocess.total_pairs == 2
    assert [tr.task_id for tr in plugin_b.eprocess.traces] == ["task-01", "task-02"]
    assert any("to keep pi-order ONS draining" in w for w in plugin_b.warnings)


def test_ingest_job_dir_compat_skips_harbor_exception_trials_without_trajectory(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Harbor 0.26.0 exception trials lacking trajectory.json are validated and skipped safely."""
    import logging

    from keelci.harbor.plugin import _ingest_job_dir_compat

    # 1. Mixed job dir: 2 complete trials + 2 Harbor exception trials missing trajectory.json.
    job_dir = tmp_path / "baseline_qwen4"
    _write_trial_dir(
        job_dir,
        "task-00__ok",
        trial_id="base-task-00",
        task_id="task-00",
        reward=1.0,
    )
    _write_trial_dir(
        job_dir,
        "task-01__ok",
        trial_id="base-task-01",
        task_id="task-01",
        reward=0.0,
    )

    api_err_dir = job_dir / "qemu-alpine-ssh__EV2kesy"
    api_err_dir.mkdir(parents=True, exist_ok=True)
    api_err_payload = {
        "id": "base-qemu-alpine-ssh",
        "task_name": "qemu-alpine-ssh",
        "schema_version": "1.0",
        "verifier_result": None,
        "agent_result": None,
        "exception_info": {
            "exception_type": "UnknownApiError",
            "exception_message": "HTTP 500 from upstream Ollama server",
            "occurred_at": "2026-12-07T02:11:00Z",
        },
    }
    (api_err_dir / "result.json").write_text(json.dumps(api_err_payload), encoding="utf-8")

    exit_err_dir = job_dir / "broken-build__abc123"
    exit_err_dir.mkdir(parents=True, exist_ok=True)
    exit_err_payload = {
        "id": "base-broken-build",
        "task_name": "broken-build",
        "verifier_result": None,
        "agent_result": None,
        "exception_info": {
            "exception_type": "NonZeroAgentExitCodeError",
            "exception_message": "Agent exited with code 1",
        },
    }
    (exit_err_dir / "result.json").write_text(json.dumps(exit_err_payload), encoding="utf-8")

    with (
        caplog.at_level(logging.WARNING),
        DuckDBTrajectoryStore(tmp_path / "mixed.duckdb") as store,
    ):
        ingested = _ingest_job_dir_compat(
            store,
            job_dir,
            run_id="baseline-tbench",
            lock_sha256="",
            gpu_hourly_rate_usd=1.39,
        )
        assert ingested == 2
        assert sorted(store.list_task_ids("baseline-tbench")) == ["task-00", "task-01"]
    assert any(
        "skipping 2 Harbor exception trial(s) without trajectory.json" in rec.message
        for rec in caplog.records
    )
    # Source Harbor directory remains completely untouched on disk.
    assert not (api_err_dir / "agent" / "trajectory.json").exists()

    # 2. Non-exception trial missing trajectory.json MUST still fail loudly.
    missing_non_exc_dir = tmp_path / "job_missing_non_exc"
    _write_trial_dir(
        missing_non_exc_dir,
        "task-00__ok",
        trial_id="ok-0",
        task_id="task-00",
        reward=1.0,
    )
    bad_tdir = missing_non_exc_dir / "task-01__missing"
    bad_tdir.mkdir(parents=True, exist_ok=True)
    (bad_tdir / "result.json").write_text(
        json.dumps({"id": "bad-1", "task_name": "task-01", "exception_info": None}),
        encoding="utf-8",
    )
    with (
        DuckDBTrajectoryStore(tmp_path / "non_exc.duckdb") as store,
        pytest.raises(ATIFValidationError, match=r"Missing ATIF trajectory\.json"),
    ):
        _ingest_job_dir_compat(store, missing_non_exc_dir, run_id="r-non-exc", lock_sha256="")

    # 3. Corrupt exception result.json (negative cost_usd) missing trajectory.json fails loudly.
    corrupt_exc_dir = tmp_path / "job_corrupt_exc"
    _write_trial_dir(
        corrupt_exc_dir,
        "task-00__ok",
        trial_id="ok-corrupt",
        task_id="task-00",
        reward=1.0,
    )
    corrupt_tdir = corrupt_exc_dir / "task-01__corrupt"
    corrupt_tdir.mkdir(parents=True, exist_ok=True)
    (corrupt_tdir / "result.json").write_text(
        json.dumps(
            {
                "id": "corrupt-1",
                "task_name": "task-01",
                "agent_result": {"cost_usd": -5.0},
                "exception_info": {"exception_type": "UnknownApiError"},
            }
        ),
        encoding="utf-8",
    )
    with (
        DuckDBTrajectoryStore(tmp_path / "corrupt_exc.duckdb") as store,
        pytest.raises(ATIFValidationError, match=r"Invalid Harbor exception result\.json"),
    ):
        _ingest_job_dir_compat(store, corrupt_exc_dir, run_id="r-corrupt", lock_sha256="")

    # 4. Job dir with ONLY exception trials lacking trajectory.json fails loudly.
    all_exc_dir = tmp_path / "job_all_exc"
    only_exc = all_exc_dir / "task-00__exc"
    only_exc.mkdir(parents=True, exist_ok=True)
    (only_exc / "result.json").write_text(json.dumps(api_err_payload), encoding="utf-8")
    with (
        DuckDBTrajectoryStore(tmp_path / "all_exc.duckdb") as store,
        pytest.raises(ATIFValidationError, match=r"No complete trials with trajectory\.json"),
    ):
        _ingest_job_dir_compat(store, all_exc_dir, run_id="r-all-exc", lock_sha256="")
