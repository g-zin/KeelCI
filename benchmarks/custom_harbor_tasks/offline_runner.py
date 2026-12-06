"""Offline $0 Harbor custom-task verification runner for KeelCI S4-01."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from keelci.core.atif import load_reward_file
from keelci.manifest.lockfile import build_lock_from_harbor
from keelci.manifest.probe_runner import StdioMCPProbeRunner

TASKS_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True, slots=True)
class CustomTaskEvalResult:
    """Verification outcome for a single custom Harbor task run in oracle or nop mode."""

    task_id: str
    mode: str
    reward: float
    passed: bool
    passed_checks: int
    total_checks: int
    lock_sha256: str
    num_steps: int
    mcp_servers: list[str]


@dataclass(frozen=True, slots=True)
class CustomSuiteSummary:
    """Aggregated oracle vs. nop evaluation summary across all custom Harbor tasks."""

    total_tasks: int
    oracle_pass_rate: float
    oracle_mean_reward: float
    nop_pass_rate: float
    nop_mean_reward: float
    results: list[CustomTaskEvalResult]


def list_custom_tasks() -> list[Path]:
    """Return sorted task directories under ``benchmarks/custom_harbor_tasks/``."""
    return sorted(
        (
            entry
            for entry in TASKS_ROOT.iterdir()
            if entry.is_dir() and (entry / "task.toml").is_file()
        ),
        key=lambda path: path.name,
    )


def _is_disallowed_windows_bash(candidate: str) -> bool:
    normalized = candidate.replace("/", "\\").lower()
    return (
        normalized.endswith("\\system32\\bash.exe")
        or normalized.endswith("\\syswow64\\bash.exe")
        or "\\windowsapps\\bash.exe" in normalized
    )


def resolve_bash_executable() -> str | None:
    """Resolve a POSIX/Git bash executable, never WSL ``System32\\bash.exe`` on Windows."""
    if not sys.platform.startswith("win"):
        return shutil.which("bash")

    env_bash = os.environ.get("KEELCI_BASH")
    if env_bash:
        env_path = Path(env_bash)
        if env_path.is_file() and not _is_disallowed_windows_bash(str(env_path)):
            return str(env_path)

    candidates: list[Path] = [
        Path(r"C:\Program Files\Git\bin\bash.exe"),
        Path(r"C:\Program Files\Git\usr\bin\bash.exe"),
        Path(r"C:\Program Files (x86)\Git\bin\bash.exe"),
        Path(r"C:\Program Files (x86)\Git\usr\bin\bash.exe"),
    ]
    git_exe = shutil.which("git")
    if git_exe:
        git_root = Path(git_exe).resolve().parents[1]
        candidates.extend(
            [
                git_root / "bin" / "bash.exe",
                git_root / "usr" / "bin" / "bash.exe",
            ]
        )

    for candidate in candidates:
        if candidate.is_file() and not _is_disallowed_windows_bash(str(candidate)):
            return str(candidate)

    which_bash = shutil.which("bash")
    if which_bash and not _is_disallowed_windows_bash(which_bash):
        return which_bash
    return None


def _build_subprocess_env(
    *,
    work_dir: Path,
    verifier_dir: Path,
    reward_path: Path,
    sidecar_path: Path,
) -> dict[str, str]:
    env = dict(os.environ)
    python_exe = Path(sys.executable).resolve()
    python_dir = str(python_exe.parent)
    existing_path = env.get("PATH", "")
    env["PATH"] = f"{python_dir}{os.pathsep}{existing_path}" if existing_path else python_dir
    env["WORK_DIR"] = work_dir.resolve().as_posix()
    env["REWARD_DIR"] = verifier_dir.resolve().as_posix()
    env["REWARD_FILE"] = reward_path.resolve().as_posix()
    env["REWARD_PATH"] = reward_path.resolve().as_posix()
    env["PYTHON_BIN"] = python_exe.as_posix()
    env["MCP_SIDECAR_PATH"] = sidecar_path.resolve().as_posix()
    env["MSYS_NO_PATHCONV"] = "1"
    env["PYTHONUTF8"] = "1"
    return env


def run_task_offline(task_dir: Path, mode: Literal["oracle", "nop"]) -> CustomTaskEvalResult:
    """Run a single custom Harbor task offline in ``oracle`` or ``nop`` mode."""
    if mode not in ("oracle", "nop"):
        raise ValueError(f"Unsupported evaluation mode {mode!r}; expected 'oracle' or 'nop'")

    task_path = Path(task_dir).resolve()
    task_toml_path = task_path / "task.toml"
    if not task_toml_path.is_file():
        raise FileNotFoundError(f"Missing task.toml in {task_path}")

    task_data: dict[str, Any] = tomllib.loads(task_toml_path.read_text(encoding="utf-8"))
    meta_tbl = task_data.get("metadata", {})
    steps_raw = task_data.get("steps")
    if not isinstance(steps_raw, list) and isinstance(meta_tbl, dict):
        steps_raw = meta_tbl.get("steps", [])
    num_steps = len(steps_raw) if isinstance(steps_raw, list) else 0
    env_tbl = task_data.get("environment", {})
    mcp_raw = env_tbl.get("mcp_servers", []) if isinstance(env_tbl, dict) else []
    mcp_servers = [str(srv.get("name", "")) for srv in mcp_raw if isinstance(srv, dict)]

    env_dir = task_path / "environment"
    tools_json_path = env_dir / "tools.json"
    tool_probes_path = env_dir / "tool_probes.yaml"
    sidecar_path = env_dir / "mcp_sidecar.py"

    probe_runner: StdioMCPProbeRunner | None = None
    if sidecar_path.is_file() and tool_probes_path.is_file():
        probe_runner = StdioMCPProbeRunner([sys.executable, str(sidecar_path)], timeout_s=10.0)

    lock = build_lock_from_harbor(
        task_toml_path=task_toml_path,
        tools_json_path=tools_json_path if tools_json_path.is_file() else None,
        tool_probes_path=tool_probes_path if tool_probes_path.is_file() else None,
        probe_runner=probe_runner,
    )

    bash_exe = resolve_bash_executable()
    solve_sh = task_path / "solution" / "solve.sh"
    test_sh = task_path / "tests" / "test.sh"
    verify_py = task_path / "tests" / "verify.py"

    with tempfile.TemporaryDirectory(prefix=f"keelci_{task_path.name}_") as tmp_root:
        tmp_path = Path(tmp_root)
        work_dir = tmp_path / "workspace"
        verifier_dir = tmp_path / "verifier"
        verifier_dir.mkdir(parents=True, exist_ok=True)
        reward_path = verifier_dir / "reward.json"

        seed_workspace = env_dir / "workspace"
        if seed_workspace.is_dir():
            shutil.copytree(seed_workspace, work_dir)
        else:
            work_dir.mkdir(parents=True, exist_ok=True)

        env = _build_subprocess_env(
            work_dir=work_dir,
            verifier_dir=verifier_dir,
            reward_path=reward_path,
            sidecar_path=sidecar_path,
        )

        if mode == "oracle":
            if bash_exe is None:
                raise RuntimeError(
                    "Native or Git bash executable not found; cannot execute solution/solve.sh"
                )
            solve_proc = subprocess.run(
                [bash_exe, solve_sh.resolve().as_posix()],
                cwd=str(work_dir),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                check=False,
            )
            if solve_proc.returncode != 0:
                raise RuntimeError(
                    f"Oracle solve.sh failed for {task_path.name} (rc={solve_proc.returncode}): "
                    f"{solve_proc.stderr or solve_proc.stdout}"
                )

        if bash_exe is not None and test_sh.is_file():
            verify_cmd = [bash_exe, test_sh.resolve().as_posix()]
        else:
            verify_cmd = [
                sys.executable,
                str(verify_py),
                "--workspace",
                str(work_dir),
                "--reward-out",
                str(reward_path),
            ]

        verify_proc = subprocess.run(
            verify_cmd,
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
        if verify_proc.returncode != 0:
            raise RuntimeError(
                f"Verifier failed for {task_path.name} (rc={verify_proc.returncode}): "
                f"{verify_proc.stderr or verify_proc.stdout}"
            )
        if not reward_path.is_file():
            raise RuntimeError(f"Verifier did not emit reward.json for {task_path.name}")

        reward_payload = load_reward_file(reward_path)
        raw_json = json.loads(reward_path.read_text(encoding="utf-8"))
        passed_checks = 0
        total_checks = 0
        if isinstance(raw_json, dict):
            raw_passed_checks = raw_json.get("passed_checks")
            raw_total_checks = raw_json.get("total_checks")
            if raw_passed_checks is not None and not isinstance(raw_passed_checks, bool):
                passed_checks = int(raw_passed_checks)
            if raw_total_checks is not None and not isinstance(raw_total_checks, bool):
                total_checks = int(raw_total_checks)
        passed = bool(
            reward_payload.passed
            if reward_payload.passed is not None
            else (reward_payload.reward >= 1.0)
        )

        return CustomTaskEvalResult(
            task_id=task_path.name,
            mode=mode,
            reward=float(reward_payload.reward),
            passed=passed,
            passed_checks=passed_checks,
            total_checks=total_checks,
            lock_sha256=lock.lock_sha256,
            num_steps=num_steps,
            mcp_servers=mcp_servers,
        )


def run_all_custom_tasks_offline() -> CustomSuiteSummary:
    """Evaluate all custom Harbor tasks in both ``oracle`` and ``nop`` modes."""
    tasks = list_custom_tasks()
    results: list[CustomTaskEvalResult] = []
    oracle_results: list[CustomTaskEvalResult] = []
    nop_results: list[CustomTaskEvalResult] = []

    for task_dir in tasks:
        oracle_res = run_task_offline(task_dir, "oracle")
        nop_res = run_task_offline(task_dir, "nop")
        oracle_results.append(oracle_res)
        nop_results.append(nop_res)
        results.extend([oracle_res, nop_res])

    total_tasks = len(tasks)
    if total_tasks == 0:
        return CustomSuiteSummary(
            total_tasks=0,
            oracle_pass_rate=0.0,
            oracle_mean_reward=0.0,
            nop_pass_rate=0.0,
            nop_mean_reward=0.0,
            results=[],
        )

    oracle_pass_rate = sum(1 for r in oracle_results if r.passed) / total_tasks
    oracle_mean_reward = sum(r.reward for r in oracle_results) / total_tasks
    nop_pass_rate = sum(1 for r in nop_results if r.passed) / total_tasks
    nop_mean_reward = sum(r.reward for r in nop_results) / total_tasks

    return CustomSuiteSummary(
        total_tasks=total_tasks,
        oracle_pass_rate=oracle_pass_rate,
        oracle_mean_reward=oracle_mean_reward,
        nop_pass_rate=nop_pass_rate,
        nop_mean_reward=nop_mean_reward,
        results=results,
    )


if __name__ == "__main__":
    repo_root = str(TASKS_ROOT.parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    summary = run_all_custom_tasks_offline()
    print(
        json.dumps(
            {
                "total_tasks": summary.total_tasks,
                "oracle_pass_rate": summary.oracle_pass_rate,
                "oracle_mean_reward": summary.oracle_mean_reward,
                "nop_pass_rate": summary.nop_pass_rate,
                "nop_mean_reward": summary.nop_mean_reward,
            },
            indent=2,
        )
    )
