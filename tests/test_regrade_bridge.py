"""Unit and mocked integration tests for Harbor $0 scorer-drift regrade bridge."""

from __future__ import annotations

import ast
import asyncio
import json
import math
import shutil
import subprocess
import sys
import types
import warnings
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from keelci.core.atif import DuckDBTrajectoryStore
from keelci.harbor import (
    HarborDependencyError,
    HarborInfraError,
    HarborRegradeRunner,
    RegradeInputError,
    RegradeIsolationResult,
    isolate_scorer_drift,
    load_duckdb_task_rewards,
    load_job_task_rewards,
)
from keelci.manifest.lockfile import LockDiff
from keelci.protocols import ExitCode, RegradeRunnerProtocol


def _write_regrade_trial(
    job_dir: Path,
    dir_name: str,
    *,
    task_id: str | None = None,
    trial_id: str | None = None,
    replicate_idx: int = 0,
    reward_json: Any = None,
    nested_reward: bool = True,
    verifier_rewards: dict[str, Any] | None = None,
    exception_info: dict[str, Any] | None = None,
    extra_result_fields: dict[str, Any] | None = None,
    write_result_json: bool = True,
) -> Path:
    """Create a minimal Harbor trial directory for regrade bridge tests."""
    trial_dir = job_dir / dir_name
    trial_dir.mkdir(parents=True, exist_ok=True)

    if write_result_json:
        result_payload: dict[str, Any] = {
            "id": trial_id or dir_name,
            "task_name": task_id or dir_name,
            "replicate_idx": replicate_idx,
        }
        if verifier_rewards is not None:
            result_payload["verifier_result"] = {"rewards": verifier_rewards}
        if exception_info is not None:
            result_payload["exception_info"] = exception_info
        if extra_result_fields is not None:
            result_payload.update(extra_result_fields)
        (trial_dir / "result.json").write_text(json.dumps(result_payload), encoding="utf-8")

    if reward_json is not None:
        if nested_reward:
            target = trial_dir / "verifier" / "reward.json"
            target.parent.mkdir(parents=True, exist_ok=True)
        else:
            target = trial_dir / "reward.json"
        if isinstance(reward_json, str):
            target.write_text(reward_json, encoding="utf-8")
        else:
            target.write_text(json.dumps(reward_json), encoding="utf-8")

    return trial_dir


def test_regrade_protocol_compliance_and_ast_import_guards() -> None:
    """HarborRegradeRunner satisfies RegradeRunnerProtocol; AST boundaries hold."""
    assert "harbor" not in sys.modules
    runner = HarborRegradeRunner()
    assert isinstance(runner, RegradeRunnerProtocol)

    src_root = Path(__file__).resolve().parents[1] / "src" / "keelci"
    for rel in ("protocols.py", "harbor/regrade_bridge.py"):
        py_file = src_root / rel
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "harbor"
                    assert not alias.name.startswith("harbor.")
                    if rel == "protocols.py":
                        assert not alias.name.startswith(
                            ("pydantic", "numpy", "scipy", "keelci")
                        )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module != "harbor"
                assert not node.module.startswith("harbor.")
                if rel == "protocols.py":
                    assert not node.module.startswith(
                        ("pydantic", "numpy", "scipy", "keelci")
                    )

    cli_dir = src_root / "cli"
    for py_file in sorted(cli_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("keelci.harbor")
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith("keelci.harbor")


def test_load_job_task_rewards_supports_harbor_026_formats_and_replicates(tmp_path: Path) -> None:
    """Supports nested/flat reward.json, result.json fallback, 0.26.0 extras, and replicates."""
    job_dir = tmp_path / "job_026"
    # Nested verifier/reward.json with Harbor 0.26.0 extra fields in result.json
    _write_regrade_trial(
        job_dir,
        "task_a__r0",
        task_id="task_a",
        replicate_idx=0,
        reward_json={"reward": 1.0, "passed": True},
        extra_result_fields={
            "schema_version": "0.26.0",
            "task_checksum": "sha256:abc",
            "verifier_environment_mode": "docker",
            "step_results": [{"step": 1}],
            "reward_valid": True,
            "agent_result": {"cost_usd": 0.02, "model_usage": {"input": 100}},
        },
    )
    # Second replicate for task_a via flat reward.json without result.json
    _write_regrade_trial(
        job_dir,
        "task_a__r1",
        reward_json=0.0,
        nested_reward=False,
        write_result_json=False,
    )
    # Third task via result.json verifier_result.rewards fallback and -0.0 normalization
    _write_regrade_trial(
        job_dir,
        "task_b__r0",
        task_id="task_b",
        verifier_rewards={"score": -0.0},
    )

    rewards = load_job_task_rewards(job_dir)
    assert rewards == {"task_a": pytest.approx(0.5), "task_b": 0.0}
    assert math.copysign(1.0, rewards["task_b"]) > 0.0


@pytest.mark.parametrize(
    "bad_reward_json",
    [
        "NaN",
        "Infinity",
        "-Infinity",
        "{not-json",
        "true",
        '{"reward": true}',
        '{"reward": -0.1}',
        '{"reward": 1.5}',
        '{"passed": true}',
        "{}",
    ],
)
def test_load_job_task_rewards_rejects_invalid_and_non_finite_inputs(
    tmp_path: Path,
    bad_reward_json: str,
) -> None:
    """Corrupt, non-finite, boolean, or out-of-range rewards raise RegradeInputError (Exit 2)."""
    job_dir = tmp_path / "bad_job"
    _write_regrade_trial(
        job_dir,
        "task_1",
        task_id="task_1",
        reward_json=bad_reward_json,
    )
    with pytest.raises(RegradeInputError):
        load_job_task_rewards(job_dir)


def test_load_job_task_rewards_empty_missing_and_infra_errors(tmp_path: Path) -> None:
    """Missing/empty job_dir raises RegradeInputError; infra exception raises HarborInfraError."""
    with pytest.raises(RegradeInputError):
        load_job_task_rewards(tmp_path / "missing")

    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("hi", encoding="utf-8")
    with pytest.raises(RegradeInputError):
        load_job_task_rewards(file_path)

    empty_dir = tmp_path / "empty_job"
    empty_dir.mkdir()
    (empty_dir / ".hidden").mkdir()
    with pytest.raises(RegradeInputError):
        load_job_task_rewards(empty_dir)

    infra_job = tmp_path / "infra_job"
    _write_regrade_trial(
        infra_job,
        "task_oom",
        task_id="task_oom",
        exception_info={
            "exception_type": "SandboxLikelyOutOfMemoryError",
            "exception_message": "CUDA out of memory while running verifier",
        },
        reward_json={"reward": 0.0},
    )
    with pytest.raises(HarborInfraError):
        load_job_task_rewards(infra_job)

    # CancelledError is NOT an infra error
    cancelled_job = tmp_path / "cancelled_job"
    _write_regrade_trial(
        cancelled_job,
        "task_cancel",
        task_id="task_cancel",
        exception_info={
            "exception_type": "CancelledError",
            "exception_message": "Stopped early by KeelCI",
        },
        reward_json={"reward": 0.0},
    )
    assert load_job_task_rewards(cancelled_job) == {"task_cancel": 0.0}


def test_load_duckdb_task_rewards_success_and_errors(tmp_path: Path) -> None:
    """load_duckdb_task_rewards aggregates replicates and flags stored infra errors."""
    job_dir = tmp_path / "duckdb_job"
    for rep, r_val in ((0, 1.0), (1, 0.0)):
        trial_dir = job_dir / f"t1__r{rep}"
        (trial_dir / "agent").mkdir(parents=True, exist_ok=True)
        (trial_dir / "verifier").mkdir(parents=True, exist_ok=True)
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"trial_{rep}",
                    "task_name": "t1",
                    "replicate_idx": rep,
                    "agent_result": {"cost_usd": 0.01},
                }
            ),
            encoding="utf-8",
        )
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": r_val}),
            encoding="utf-8",
        )
        (trial_dir / "agent" / "trajectory.json").write_text(
            json.dumps(
                {
                    "schema_version": "ATIF-v1.8",
                    "session_id": f"s_{rep}",
                    "agent": {"name": "a", "version": "1.0"},
                    "steps": [{"step_id": 1, "source": "agent", "message": "done"}],
                }
            ),
            encoding="utf-8",
        )

    store = DuckDBTrajectoryStore(tmp_path / "keelci.duckdb")
    try:
        store.ingest_job_dir(job_dir, run_id="run_base", lock_sha256="a" * 64)
        assert load_duckdb_task_rewards(store, "run_base") == {"t1": pytest.approx(0.5)}
        with pytest.raises(RegradeInputError):
            load_duckdb_task_rewards(store, "missing_run")
        with pytest.raises(RegradeInputError):
            load_duckdb_task_rewards(store, "   ")

        store.connection.execute(
            "UPDATE trials SET exception_type = 'DockerDaemonError' WHERE run_id = ?",
            ["run_base"],
        )
        with pytest.raises(HarborInfraError):
            load_duckdb_task_rewards(store, "run_base")
    finally:
        store.close()


def test_harbor_regrade_runner_sdk_async_and_non_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lazy SDK (sync & async) runs on staged copy without mutating archived job_dir."""
    job_dir = tmp_path / "archived_baseline"
    trial_dir = _write_regrade_trial(
        job_dir,
        "task_1",
        task_id="task_1",
        reward_json={"reward": 1.0},
    )
    reward_file = trial_dir / "verifier" / "reward.json"
    original_bytes = reward_file.read_text(encoding="utf-8")

    # Lazy async SDK module that mutates work_dir in place
    harbor_pkg = types.ModuleType("harbor")
    cli_pkg = types.ModuleType("harbor.cli")
    jobs_mod = types.ModuleType("harbor.cli.jobs")

    observed_dirs: list[Path] = []

    async def _fake_async_regrade(work_dir: Path, verifier_override: Path | None = None) -> None:
        observed_dirs.append(work_dir)
        assert work_dir != job_dir
        assert verifier_override is None
        (work_dir / "task_1" / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 0.0}),
            encoding="utf-8",
        )

    jobs_mod.regrade_job = _fake_async_regrade  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "harbor", harbor_pkg)
    monkeypatch.setitem(sys.modules, "harbor.cli", cli_pkg)
    monkeypatch.setitem(sys.modules, "harbor.cli.jobs", jobs_mod)

    runner = HarborRegradeRunner()
    regraded = runner.regrade_job(job_dir)
    assert regraded == {"task_1": 0.0}
    assert len(observed_dirs) == 1
    # Source baseline artifact remains completely untouched
    assert reward_file.read_text(encoding="utf-8") == original_bytes


def test_harbor_regrade_runner_subprocess_fallback_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Subprocess fallback executes harbor job regrade and maps failures to Exit 5/2."""
    job_dir = tmp_path / "cli_job"
    _write_regrade_trial(job_dir, "t1", task_id="t1", reward_json={"reward": 1.0})
    override_dir = tmp_path / "new_tests"
    override_dir.mkdir()

    # Neither SDK nor CLI binary -> HarborDependencyError
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    runner_missing = HarborRegradeRunner()
    with pytest.raises(HarborDependencyError):
        runner_missing.regrade_job(job_dir)

    # Pre-validation -> RegradeInputError
    with pytest.raises(RegradeInputError):
        runner_missing.regrade_job(job_dir, verifier_override=tmp_path / "no_such_override")

    # Successful CLI subprocess fallback mutating staged copy
    recorded_cmds: list[list[str]] = []

    def _ok_subprocess(
        cmd: list[str],
        **_kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(cmd)
        work_dir = Path(cmd[3])
        (work_dir / "t1" / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 0.25}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/harbor")
    runner_cli = HarborRegradeRunner(prefer_sdk=False, subprocess_runner=_ok_subprocess)
    assert runner_cli.regrade_job(job_dir, verifier_override=override_dir) == {"t1": 0.25}
    assert recorded_cmds[0][:3] == ["/usr/bin/harbor", "job", "regrade"]
    assert recorded_cmds[0][4:] == ["--verifier-override", str(override_dir)]

    # Non-zero exit -> HarborInfraError
    def _fail_subprocess(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="docker daemon unreachable")

    runner_fail = HarborRegradeRunner(prefer_sdk=False, subprocess_runner=_fail_subprocess)
    with pytest.raises(HarborInfraError):
        runner_fail.regrade_job(job_dir)

    # TimeoutExpired -> HarborInfraError
    def _timeout_subprocess(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=5.0)

    runner_timeout = HarborRegradeRunner(
        prefer_sdk=False,
        timeout_s=5.0,
        subprocess_runner=_timeout_subprocess,
    )
    with pytest.raises(HarborInfraError):
        runner_timeout.regrade_job(job_dir)


def test_isolate_scorer_drift_detects_shift_and_zero_drift(tmp_path: Path) -> None:
    """isolate_scorer_drift flags SCORER_DRIFT (Exit 3) vs NO_SCORER_DRIFT (Exit 0) at $0."""
    job_dir = tmp_path / "baseline_job"
    _write_regrade_trial(job_dir, "t1", task_id="t1", reward_json={"reward": 1.0})
    _write_regrade_trial(job_dir, "t2", task_id="t2", reward_json={"reward": 0.5})

    lock_diff = LockDiff(
        baseline_lock_sha256="a" * 64,
        candidate_lock_sha256="b" * 64,
        changed_axes=["SCORER"],
        scorer_drift_detected=True,
        recommended_exit_code=int(ExitCode.CONTRACT_MISMATCH),
    )

    class _NoDriftRunner:
        def regrade_job(
            self,
            job_dir: Path,
            verifier_override: Path | None = None,
        ) -> dict[str, float]:
            return {"t1": 1.0, "t2": 0.5}

    res_ok = isolate_scorer_drift(job_dir, runner=_NoDriftRunner(), lock_diff=lock_diff)
    assert res_ok.status == "NO_SCORER_DRIFT"
    assert res_ok.recommended_exit_code == int(ExitCode.OK)
    assert res_ok.shifted_tasks == []
    assert res_ok.reward_deltas == {"t1": 0.0, "t2": 0.0}
    assert res_ok.ai_spend_usd == 0.0
    assert res_ok.lock_scorer_changed is True
    assert res_ok.evaluated_tasks == 2

    class _DriftRunner:
        def regrade_job(
            self,
            job_dir: Path,
            verifier_override: Path | None = None,
        ) -> dict[str, float]:
            return {"t1": 0.0, "t2": 0.5}

    res_drift = isolate_scorer_drift(job_dir, runner=_DriftRunner(), lock_diff=lock_diff)
    assert res_drift.status == "SCORER_DRIFT"
    assert res_drift.recommended_exit_code == int(ExitCode.CONTRACT_MISMATCH)
    assert res_drift.shifted_tasks == ["t1"]
    assert res_drift.reward_deltas == {"t1": -1.0, "t2": 0.0}
    assert res_drift.ai_spend_usd == 0.0

    # Strict vs relaxed task matching
    class _PartialRunner:
        def regrade_job(
            self,
            job_dir: Path,
            verifier_override: Path | None = None,
        ) -> dict[str, float]:
            return {"t1": 1.0, "t3": 0.0}

    with pytest.raises(RegradeInputError):
        isolate_scorer_drift(job_dir, runner=_PartialRunner(), strict_task_match=True)

    res_relaxed = isolate_scorer_drift(
        job_dir,
        runner=_PartialRunner(),
        strict_task_match=False,
    )
    assert res_relaxed.missing_in_regrade == ["t2"]
    assert res_relaxed.extra_in_regrade == ["t3"]
    assert res_relaxed.evaluated_tasks == 1


def test_regrade_isolation_result_strict_model_validation() -> None:
    """RegradeIsolationResult rejects NaN, Inf, bool, non-zero spend, and extra fields."""
    with pytest.raises(ValidationError):
        RegradeIsolationResult(
            status="NO_SCORER_DRIFT",
            recommended_exit_code=0,
            ai_spend_usd=0.01,
        )
    with pytest.raises(ValidationError):
        RegradeIsolationResult(
            status="NO_SCORER_DRIFT",
            recommended_exit_code=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        RegradeIsolationResult(
            status="NO_SCORER_DRIFT",
            recommended_exit_code=0,
            reward_deltas={"t1": float("nan")},
        )
    with pytest.raises(ValidationError):
        RegradeIsolationResult(
            status="NO_SCORER_DRIFT",
            recommended_exit_code=0,
            unexpected_field="x",  # type: ignore[call-arg]
        )


def test_regrade_runner_rejects_dropping_verifier_override_on_one_arg_sdk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1-arg SDK callables never silently drop a non-None verifier_override."""
    job_dir = tmp_path / "job_override"
    _write_regrade_trial(job_dir, "t1", task_id="t1", reward_json={"reward": 1.0})
    override_dir = tmp_path / "override_tests"
    override_dir.mkdir()

    # Injected 1-arg callable -> RegradeInputError (Exit 2), never silently dropped
    called = False

    def _one_arg_sdk(work_dir: Path) -> dict[str, float]:
        nonlocal called
        called = True
        return {"t1": 1.0}

    runner_injected = HarborRegradeRunner(sdk_regrade_fn=_one_arg_sdk)
    with pytest.raises(RegradeInputError):
        runner_injected.regrade_job(job_dir, verifier_override=override_dir)
    assert called is False

    # Keyword-only extra param without verifier_override also rejects
    runner_kw_only = HarborRegradeRunner(sdk_regrade_fn=lambda wd, *, other=1: {"t1": 1.0})
    with pytest.raises(RegradeInputError):
        runner_kw_only.regrade_job(job_dir, verifier_override=override_dir)

    # Without verifier_override, 1-arg injected callable works normally
    assert runner_injected.regrade_job(job_dir) == {"t1": 1.0}
    assert called is True

    # Auto-probed 1-arg SDK module falls back to subprocess when CLI is available
    harbor_pkg = types.ModuleType("harbor")
    cli_pkg = types.ModuleType("harbor.cli")
    jobs_mod = types.ModuleType("harbor.cli.jobs")
    jobs_mod.regrade_job = lambda work_dir: {"t1": 1.0}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "harbor", harbor_pkg)
    monkeypatch.setitem(sys.modules, "harbor.cli", cli_pkg)
    monkeypatch.setitem(sys.modules, "harbor.cli.jobs", jobs_mod)

    recorded_cmds: list[list[str]] = []

    def _ok_subprocess(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(cmd)
        work_dir = Path(cmd[3])
        (work_dir / "t1" / "verifier" / "reward.json").write_text(
            json.dumps({"reward": 0.0}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/harbor")
    runner_auto_cli = HarborRegradeRunner(
        sdk_module_names=("harbor.cli.jobs",),
        subprocess_runner=_ok_subprocess,
    )
    assert runner_auto_cli.regrade_job(job_dir, verifier_override=override_dir) == {"t1": 0.0}
    assert recorded_cmds[0][4:] == ["--verifier-override", str(override_dir)]

    # Auto-probed 1-arg SDK module without CLI raises HarborDependencyError cleanly
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    runner_auto_missing = HarborRegradeRunner(sdk_module_names=("harbor.cli.jobs",))
    with pytest.raises(HarborDependencyError):
        runner_auto_missing.regrade_job(job_dir, verifier_override=override_dir)

    # Auto-probed second SDK module accepting verifier_override is selected over 1-arg first
    job_mod = types.ModuleType("harbor.job")
    job_mod.regrade = (  # type: ignore[attr-defined]
        lambda work_dir, verifier_override=None: {"t1": 0.2 if verifier_override else 1.0}
    )
    monkeypatch.setitem(sys.modules, "harbor.job", job_mod)
    runner_auto_second = HarborRegradeRunner(sdk_module_names=("harbor.cli.jobs", "harbor.job"))
    assert runner_auto_second.regrade_job(job_dir, verifier_override=override_dir) == {"t1": 0.2}


def test_regrade_runner_async_sdk_inside_running_event_loop(tmp_path: Path) -> None:
    """Async sdk_regrade_fn works inside an already-running event loop without warnings."""
    job_dir = tmp_path / "async_loop_job"
    _write_regrade_trial(job_dir, "t1", task_id="t1", reward_json={"reward": 1.0})

    async def _async_ok(
        work_dir: Path,
        verifier_override: Path | None = None,
    ) -> dict[str, float]:
        await asyncio.sleep(0)
        return {"t1": 0.4}

    async def _async_fail(
        work_dir: Path,
        verifier_override: Path | None = None,
    ) -> dict[str, float]:
        await asyncio.sleep(0)
        raise RuntimeError("boom inside async sdk")

    async def _driver() -> dict[str, float]:
        runner_ok = HarborRegradeRunner(sdk_regrade_fn=_async_ok)
        res = runner_ok.regrade_job(job_dir)
        runner_err = HarborRegradeRunner(sdk_regrade_fn=_async_fail)
        with pytest.raises(HarborInfraError):
            runner_err.regrade_job(job_dir)
        return res

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        out = asyncio.run(_driver())
    assert out == {"t1": 0.4}
    assert not [w for w in caught if "was never awaited" in str(w.message)]
