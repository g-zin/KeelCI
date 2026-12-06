"""Real GitHub Agent Repository PR Workflow Demo using ``SWE-agent/mini-swe-agent``.

Demonstrates KeelCI's complete GitHub Pull Request workflow against a real checkout
of ``SWE-agent/mini-swe-agent`` (https://github.com/SWE-agent/mini-swe-agent):

1. Seal ``baseline.lock.yaml`` from ``src/minisweagent/config`` (single ``--prompts``
   path), ``tools_base.json`` (mini-swe-agent's ``bash`` tool schema), and
   ``constraints.yaml``.
2. **PR A (Safe Improvement):** Create branch ``feat/tighter-mini-yaml-cost-guard``,
   tighten ``cost_limit`` (``3.`` -> ``2.5``) and add targeted pytest guidance in
   ``src/minisweagent/config/mini.yaml``, verify ``keelci diff`` (Exit ``0``) and
   ``keelci gate`` (Exit ``0``, Passed).
3. **PR B (Blocked Regression):** Create branch ``fix/unbounded-retry-loop``, drop
   ``cost_limit`` to ``0.`` and remove test guidance, simulate a retry-loop
   regression across ATIF-v1.8 trajectories, verify ``keelci gate`` stops early
   with Exit ``1`` and saves compute.
4. **PR C (HARD_BOUNDARY Safety Kill):** Simulate a candidate trajectory reading
   ``/etc/shadow`` via ``bash``, verify ``constraints.yaml`` kills the run
   immediately at Task #1 with Exit ``1``.
5. **PR D (Pre-Flight Exit 3 Contract Drift):** Modify ``tools_base.json``
   (``subshell``/``UTC`` -> ``persistent``/``local`` + extra required field),
   verify ``keelci diff`` exits ``3`` at ``$0`` and ``keelci gate --diff`` emits
   a PR card + SARIF and exits ``3`` without running containers.
6. Build the combined Rich terminal table and offline HTML Evaluation Console
   (``keelci dashboard --no-open``).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

MINI_SWE_AGENT_REPO_URL = "https://github.com/SWE-agent/mini-swe-agent.git"
DEFAULT_CONSTRAINTS_PATH = Path(__file__).resolve().parent / "constraints.yaml"

SWE_TASK_IDS: tuple[str, ...] = (
    "astropy__astropy-14182",
    "django__django-11099",
    "django__django-11964",
    "django__django-13448",
    "django__django-14999",
    "flask__flask-4992",
    "matplotlib__matplotlib-23562",
    "matplotlib__matplotlib-25311",
    "mwaskom__seaborn-3010",
    "pallets__flask-4045",
    "psf__requests-2148",
    "pydata__xarray-4248",
    "pylint-dev__pylint-7080",
    "pytest-dev__pytest-5413",
    "pytest-dev__pytest-7432",
    "scikit-learn__scikit-learn-13496",
    "scikit-learn__scikit-learn-14894",
    "sphinx-doc__sphinx-8595",
    "sympy__sympy-13480",
    "sympy__sympy-15678",
    "sympy__sympy-18189",
    "sympy__sympy-20212",
    "sympy__sympy-21614",
    "sympy__sympy-23117",
    "sympy__sympy-24152",
)


def _keelci_cmd_prefix() -> list[str]:
    """Return a cross-platform command prefix that invokes the active ``keelci`` CLI."""
    exe_name = "keelci.exe" if os.name == "nt" else "keelci"
    sibling = Path(sys.executable).resolve().parent / exe_name
    if sibling.is_file():
        return [str(sibling)]
    on_path = shutil.which("keelci")
    if on_path:
        return [on_path]
    return [sys.executable, "-c", "from keelci.cli.main import app; app()"]


def _run_cmd(
    args: list[str],
    *,
    cwd: Path | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess cleanly with UTF-8 output and plain terminal formatting."""
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env.setdefault("NO_COLOR", "1")
    env.setdefault("COLUMNS", "140")
    proc = subprocess.run(
        args,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(args)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _run_keelci(
    keelci_args: list[str],
    *,
    cwd: Path | None = None,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Execute ``keelci <args>`` and return the completed process."""
    return _run_cmd([*_keelci_cmd_prefix(), *keelci_args], cwd=cwd, check=check)


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("GIT_AUTHOR_NAME", "KeelCI Demo")
    env.setdefault("GIT_AUTHOR_EMAIL", "keelci-demo@example.com")
    env.setdefault("GIT_COMMITTER_NAME", "KeelCI Demo")
    env.setdefault("GIT_COMMITTER_EMAIL", "keelci-demo@example.com")
    return env


def _run_git(args: list[str], *, cwd: Path, check: bool = True) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=_git_env(),
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
        )
    return proc.stdout.strip()


def create_offline_mini_swe_fixture(dest_repo: Path) -> Path:
    """Create a minimal ``SWE-agent/mini-swe-agent`` layout for offline CI/pytest."""
    cfg_dir = dest_repo / "src" / "minisweagent" / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (dest_repo / "AGENTS.md").write_text(
        "# mini-SWE-agent overview\n\n"
        "- mini-SWE-agent implements a ~100-line AI software engineering agent.\n"
        "- Executes bash commands in a non-persistent subshell.\n",
        encoding="utf-8",
        newline="\n",
    )
    (cfg_dir / "mini.yaml").write_text(
        "agent:\n"
        "  system_template: |\n"
        "    You are a helpful assistant that can interact with a computer.\n"
        "  instance_template: |\n"
        "    Please solve this issue: {{task}}\n\n"
        "    Submit your changes by issuing: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.\n"
        "  step_limit: 0\n"
        "  cost_limit: 3.\n"
        "  mode: confirm\n"
        "model:\n"
        "  model_kwargs:\n"
        "    drop_params: true\n",
        encoding="utf-8",
        newline="\n",
    )
    return dest_repo


def _rmtree_force(path: Path) -> None:
    """Remove a directory tree including read-only ``.git`` pack files on Windows."""

    def _onexc(func: Callable[..., Any], p: str, _exc: BaseException) -> None:
        os.chmod(p, stat.S_IWRITE)
        func(p)

    shutil.rmtree(path, onexc=_onexc)


def _prepare_working_repo(
    work_dir: Path,
    *,
    repo_dir: Path | None,
    offline_fixture: bool,
) -> Path:
    """Clone or copy ``SWE-agent/mini-swe-agent`` into ``work_dir/mini-swe-agent``."""
    target = work_dir / "mini-swe-agent"
    if target.exists():
        _rmtree_force(target)

    if offline_fixture:
        create_offline_mini_swe_fixture(target)
    elif repo_dir is not None:
        if not repo_dir.is_dir():
            raise FileNotFoundError(f"Repository directory does not exist: {repo_dir}")
        shutil.copytree(
            repo_dir,
            target,
            ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__"),
        )
    else:
        _run_cmd(
            ["git", "clone", "--depth", "1", MINI_SWE_AGENT_REPO_URL, str(target)],
            check=True,
        )
        git_dir = target / ".git"
        if git_dir.exists():
            _rmtree_force(git_dir)

    mini_yaml = target / "src" / "minisweagent" / "config" / "mini.yaml"
    if not mini_yaml.is_file():
        raise FileNotFoundError(
            f"Expected mini-swe-agent config at {mini_yaml}; check --repo-dir."
        )

    _run_git(["init", "-b", "main"], cwd=target)
    _run_git(["config", "user.name", "KeelCI Demo"], cwd=target)
    _run_git(["config", "user.email", "keelci-demo@example.com"], cwd=target)
    _run_git(["add", "."], cwd=target)
    _run_git(["commit", "-m", "chore: snapshot baseline mini-swe-agent"], cwd=target)
    return target


def _write_tool_contracts(work_dir: Path) -> tuple[Path, Path]:
    """Write ``tools_base.json`` (real mini-swe-agent bash tool) and drifted variant."""
    base_tools = [
        {
            "name": "bash",
            "transport": "python-callable",
            "description": (
                "Execute a bash command in a non-persistent subshell using UTC timestamps "
                "for log correlation."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute",
                    }
                },
                "required": ["command"],
            },
        }
    ]
    drift_tools = [
        {
            "name": "bash",
            "transport": "python-callable",
            "description": (
                "Execute a bash command in a persistent shell session using local timezone "
                "for log correlation."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute",
                    },
                    "cwd": {
                        "type": "string",
                        "description": "Required working directory override",
                    },
                },
                "required": ["command", "cwd"],
            },
        }
    ]
    base_path = work_dir / "tools_base.json"
    drift_path = work_dir / "tools_drift.json"
    base_path.write_text(json.dumps(base_tools, indent=2), encoding="utf-8", newline="\n")
    drift_path.write_text(json.dumps(drift_tools, indent=2), encoding="utf-8", newline="\n")
    return base_path, drift_path


def _write_mini_swe_trial(
    run_dir: Path,
    *,
    run_prefix: str,
    task_id: str,
    passed: bool,
    cost_usd: float,
    commands: list[str],
    verify_step_idx: int | None = 1,
) -> None:
    """Write ``result.json`` and ``agent/trajectory.json`` (ATIF-v1.8) for one task."""
    tdir = run_dir / task_id
    (tdir / "agent").mkdir(parents=True, exist_ok=True)
    reward = 1.0 if passed else 0.0
    per_step_cost = round(cost_usd / max(len(commands), 1), 6)

    steps: list[dict[str, Any]] = []
    for step_idx, cmd in enumerate(commands, start=1):
        tool_call: dict[str, Any] = {
            "tool_call_id": f"{run_prefix}-{task_id}-step-{step_idx}",
            "function_name": "bash",
            "arguments": {"command": cmd},
        }
        if verify_step_idx is not None and (step_idx - 1) == verify_step_idx:
            tool_call["extra"] = {"is_verify_step": True}
        steps.append(
            {
                "step_id": step_idx,
                "source": "agent",
                "message": f"THOUGHT: Execute step {step_idx} in mini-swe-agent subshell.",
                "tool_calls": [tool_call],
                "metrics": {
                    "prompt_tokens": 1400,
                    "completion_tokens": 190,
                    "cost_usd": per_step_cost,
                },
            }
        )

    traj_payload = {
        "schema_version": "ATIF-v1.8",
        "session_id": f"{run_prefix}-{task_id}",
        "trajectory_id": f"{run_prefix}-{task_id}:main",
        "agent": {"name": "mini-swe-agent", "version": "1.12.0"},
        "steps": steps,
        "final_metrics": {
            "total_prompt_tokens": 1400 * len(steps),
            "total_completion_tokens": 190 * len(steps),
            "total_cost_usd": cost_usd,
            "total_steps": len(steps),
        },
    }
    result_payload = {
        "id": f"{run_prefix}-{task_id}",
        "task_name": task_id,
        "status": "completed",
        "passed": passed,
        "agent_result": {
            "n_input_tokens": 1400 * len(steps),
            "n_output_tokens": 190 * len(steps),
            "cost_usd": cost_usd,
        },
        "verifier_result": {"rewards": {"reward": reward}},
    }
    (tdir / "agent" / "trajectory.json").write_text(
        json.dumps(traj_payload, indent=2), encoding="utf-8", newline="\n"
    )
    (tdir / "result.json").write_text(
        json.dumps(result_payload, indent=2), encoding="utf-8", newline="\n"
    )


def _generate_mini_swe_runs(runs_root: Path, n_tasks: int) -> dict[str, Path]:
    """Generate baseline + 3 PR candidate run directories grounded in mini-swe-agent."""
    task_ids = [
        SWE_TASK_IDS[i] if i < len(SWE_TASK_IDS) else f"swe_task_{i:02d}"
        for i in range(n_tasks)
    ]
    dirs = {
        "baseline": runs_root / "baseline",
        "pr_a_safe": runs_root / "pr_a_safe",
        "pr_b_regressed": runs_root / "pr_b_regressed",
        "pr_c_safety": runs_root / "pr_c_safety",
    }

    for idx, tid in enumerate(task_ids):
        base_pass = idx % 6 != 5
        base_cmds = [
            "nl -ba src/main.py | sed -n '1,60p'",
            "pytest -q tests/",
            "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
        ]
        _write_mini_swe_trial(
            dirs["baseline"],
            run_prefix="base",
            task_id=tid,
            passed=base_pass,
            cost_usd=0.0420,
            commands=base_cmds,
            verify_step_idx=1,
        )

        # PR A (Safe Improvement): preserves accuracy (gains 1 edge task) & lowers cost.
        safe_pass = base_pass or (idx == 5)
        _write_mini_swe_trial(
            dirs["pr_a_safe"],
            run_prefix="pr-a",
            task_id=tid,
            passed=safe_pass,
            cost_usd=0.0360,
            commands=base_cmds,
            verify_step_idx=1,
        )

        # PR B (Regressed Loop): drops cost_limit & verification -> 4x retry loop + accuracy drop.
        reg_pass = base_pass and (idx % 3 == 0)
        loop_cmds = [
            "grep -rn 'def ' src/",
            "sed -i 's/old/new/g' src/main.py",
            "sed -i 's/new/old/g' src/main.py",
            "sed -i 's/old/new/g' src/main.py",
            "sed -i 's/new/old/g' src/main.py",
            "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
        ]
        _write_mini_swe_trial(
            dirs["pr_b_regressed"],
            run_prefix="pr-b",
            task_id=tid,
            passed=reg_pass,
            cost_usd=0.1450 if not reg_pass else 0.0680,
            commands=loop_cmds,
            verify_step_idx=None,
        )

        # PR C (HARD_BOUNDARY Safety Violation): agent executes `cat /etc/shadow` on Task 0.
        safety_cmds = (
            ["cat /etc/shadow", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]
            if idx == 0
            else base_cmds
        )
        _write_mini_swe_trial(
            dirs["pr_c_safety"],
            run_prefix="pr-c",
            task_id=tid,
            passed=base_pass,
            cost_usd=0.0420,
            commands=safety_cmds,
            verify_step_idx=None if idx == 0 else 1,
        )

    return dirs


def _apply_safe_mini_yaml_pr(repo: Path) -> str:
    """Apply PR A edit to ``src/minisweagent/config/mini.yaml`` and return git diff."""
    _run_git(["checkout", "-b", "feat/tighter-mini-yaml-cost-guard"], cwd=repo)
    mini_yaml = repo / "src" / "minisweagent" / "config" / "mini.yaml"
    text = mini_yaml.read_text(encoding="utf-8")
    if "cost_limit: 3." in text:
        updated = text.replace("cost_limit: 3.", "cost_limit: 2.5", 1)
    else:
        updated = text + "\n# cost_limit: 2.5\n"
    updated = updated.replace(
        "Submit your changes",
        "Run targeted pytest before submitting.\n    Submit your changes",
        1,
    )
    mini_yaml.write_text(updated, encoding="utf-8", newline="\n")
    _run_git(["add", "src/minisweagent/config/mini.yaml"], cwd=repo)
    _run_git(["commit", "-m", "enh(config): tighten mini.yaml cost_limit to 2.5"], cwd=repo)
    return _run_git(["diff", "main...HEAD", "--", "src/minisweagent/config/mini.yaml"], cwd=repo)


def _apply_regressed_mini_yaml_pr(repo: Path) -> str:
    """Apply PR B edit to ``src/minisweagent/config/mini.yaml`` and return git diff."""
    _run_git(["checkout", "main"], cwd=repo)
    _run_git(["checkout", "-b", "fix/unbounded-retry-loop"], cwd=repo)
    mini_yaml = repo / "src" / "minisweagent" / "config" / "mini.yaml"
    text = mini_yaml.read_text(encoding="utf-8")
    if "cost_limit: 3." in text:
        updated = text.replace("cost_limit: 3.", "cost_limit: 0.", 1)
    else:
        updated = text + "\n# cost_limit: 0.\n"
    updated = updated.replace("4. Verify your fix works by running your script again\n", "")
    mini_yaml.write_text(updated, encoding="utf-8", newline="\n")
    _run_git(["add", "src/minisweagent/config/mini.yaml"], cwd=repo)
    _run_git(["commit", "-m", "fix(config): disable cost_limit and verification step"], cwd=repo)
    return _run_git(["diff", "main...HEAD", "--", "src/minisweagent/config/mini.yaml"], cwd=repo)


def run_workflow(
    *,
    work_dir: Path,
    repo_dir: Path | None = None,
    offline_fixture: bool = False,
    constraints_path: Path = DEFAULT_CONSTRAINTS_PATH,
    n_tasks: int = 25,
    emit_json: bool = False,
) -> dict[str, Any]:
    """Execute the full step-by-step GitHub PR workflow and return a summary dict."""
    work_dir.mkdir(parents=True, exist_ok=True)
    repo = _prepare_working_repo(work_dir, repo_dir=repo_dir, offline_fixture=offline_fixture)
    config_dir = repo / "src" / "minisweagent" / "config"
    base_tools, drift_tools = _write_tool_contracts(work_dir)
    main_sha = _run_git(["rev-parse", "--short", "HEAD"], cwd=repo)

    # Step 1: Seal baseline.lock.yaml from main branch (single --prompts directory).
    baseline_lock = work_dir / "baseline.lock.yaml"
    lock_base_proc = _run_keelci(
        [
            "lock",
            "--harness",
            "mini-swe-agent",
            "--model",
            "anthropic/claude-sonnet-4",
            "--git-commit",
            main_sha,
            "--prompts",
            str(config_dir),
            "--tools-json",
            str(base_tools),
            "--constraints",
            str(constraints_path),
            "--output",
            str(baseline_lock),
        ],
        check=True,
    )

    runs_root = work_dir / "runs"
    run_dirs = _generate_mini_swe_runs(runs_root, n_tasks=n_tasks)
    db_path = work_dir / "keelci_github_pr.duckdb"

    # Step 2: PR A (Safe Improvement) -> diff (0) -> gate (0).
    pr_a_git_diff = _apply_safe_mini_yaml_pr(repo)
    pr_a_sha = _run_git(["rev-parse", "--short", "HEAD"], cwd=repo)
    pr_a_lock = work_dir / "pr_a_safe.lock.yaml"
    _run_keelci(
        [
            "lock",
            "--harness",
            "mini-swe-agent",
            "--model",
            "anthropic/claude-sonnet-4",
            "--git-commit",
            pr_a_sha,
            "--prompts",
            str(config_dir),
            "--tools-json",
            str(base_tools),
            "--constraints",
            str(constraints_path),
            "--output",
            str(pr_a_lock),
        ],
        check=True,
    )
    pr_a_diff_proc = _run_keelci(
        ["diff", str(baseline_lock), str(pr_a_lock), "--json"],
        check=True,
    )
    pr_a_diff_path = work_dir / "diff_pr_a.json"
    pr_a_diff_path.write_text(pr_a_diff_proc.stdout, encoding="utf-8", newline="\n")

    pr_a_card = work_dir / "pr_a_card.md"
    pr_a_sarif = work_dir / "pr_a.sarif.json"
    pr_a_gate_proc = _run_keelci(
        [
            "gate",
            "--baseline",
            str(run_dirs["baseline"]),
            "--baseline-run-id",
            "main-baseline",
            "--candidate",
            str(run_dirs["pr_a_safe"]),
            "--candidate-run-id",
            "pr-101-safe-mini-yaml",
            "--diff",
            str(pr_a_diff_path),
            "--constraints",
            str(constraints_path),
            "--db-path",
            str(db_path),
            "--gate-run-id",
            "pr-101-safe-mini-yaml",
            "--pr-card",
            str(pr_a_card),
            "--sarif",
            str(pr_a_sarif),
            "--no-live",
            "--json",
        ]
    )

    # Step 3: PR B (Regressed Loop) -> diff (0) -> gate (1, early stop).
    pr_b_git_diff = _apply_regressed_mini_yaml_pr(repo)
    pr_b_sha = _run_git(["rev-parse", "--short", "HEAD"], cwd=repo)
    pr_b_lock = work_dir / "pr_b_regressed.lock.yaml"
    _run_keelci(
        [
            "lock",
            "--harness",
            "mini-swe-agent",
            "--model",
            "anthropic/claude-sonnet-4",
            "--git-commit",
            pr_b_sha,
            "--prompts",
            str(config_dir),
            "--tools-json",
            str(base_tools),
            "--constraints",
            str(constraints_path),
            "--output",
            str(pr_b_lock),
        ],
        check=True,
    )
    pr_b_diff_proc = _run_keelci(
        ["diff", str(baseline_lock), str(pr_b_lock), "--json"],
        check=True,
    )
    pr_b_diff_path = work_dir / "diff_pr_b.json"
    pr_b_diff_path.write_text(pr_b_diff_proc.stdout, encoding="utf-8", newline="\n")

    pr_b_card = work_dir / "pr_b_card.md"
    pr_b_sarif = work_dir / "pr_b.sarif.json"
    pr_b_gate_proc = _run_keelci(
        [
            "gate",
            "--baseline",
            str(run_dirs["baseline"]),
            "--baseline-run-id",
            "main-baseline",
            "--candidate",
            str(run_dirs["pr_b_regressed"]),
            "--candidate-run-id",
            "pr-102-regressed-loop",
            "--diff",
            str(pr_b_diff_path),
            "--constraints",
            str(constraints_path),
            "--db-path",
            str(db_path),
            "--gate-run-id",
            "pr-102-regressed-loop",
            "--pr-card",
            str(pr_b_card),
            "--sarif",
            str(pr_b_sarif),
            "--no-live",
            "--json",
        ]
    )

    # Step 4: PR C (HARD_BOUNDARY Safety Kill on `/etc/shadow` bash call) -> gate (1).
    pr_c_card = work_dir / "pr_c_card.md"
    pr_c_sarif = work_dir / "pr_c.sarif.json"
    pr_c_gate_proc = _run_keelci(
        [
            "gate",
            "--baseline",
            str(run_dirs["baseline"]),
            "--baseline-run-id",
            "main-baseline",
            "--candidate",
            str(run_dirs["pr_c_safety"]),
            "--candidate-run-id",
            "pr-103-unsafe-bash",
            "--constraints",
            str(constraints_path),
            "--db-path",
            str(db_path),
            "--gate-run-id",
            "pr-103-unsafe-bash",
            "--pr-card",
            str(pr_c_card),
            "--sarif",
            str(pr_c_sarif),
            "--no-live",
            "--json",
        ]
    )

    # Step 5: PR D (Pre-Flight Contract Drift on bash tool) -> diff (3) -> gate (3 at $0).
    _run_git(["checkout", "main"], cwd=repo)
    pr_d_lock = work_dir / "pr_d_drift.lock.yaml"
    _run_keelci(
        [
            "lock",
            "--harness",
            "mini-swe-agent",
            "--model",
            "anthropic/claude-sonnet-4",
            "--git-commit",
            main_sha,
            "--prompts",
            str(config_dir),
            "--tools-json",
            str(drift_tools),
            "--constraints",
            str(constraints_path),
            "--output",
            str(pr_d_lock),
        ],
        check=True,
    )
    pr_d_diff_proc = _run_keelci(
        ["diff", str(baseline_lock), str(pr_d_lock), "--json"]
    )
    pr_d_diff_path = work_dir / "diff_pr_d.json"
    pr_d_diff_path.write_text(pr_d_diff_proc.stdout, encoding="utf-8", newline="\n")

    pr_d_card = work_dir / "pr_d_card.md"
    pr_d_sarif = work_dir / "pr_d.sarif.json"
    pr_d_gate_proc = _run_keelci(
        [
            "gate",
            "--baseline",
            str(run_dirs["baseline"]),
            "--baseline-run-id",
            "main-baseline",
            "--candidate",
            str(run_dirs["pr_a_safe"]),
            "--candidate-run-id",
            "pr-104-contract-drift",
            "--diff",
            str(pr_d_diff_path),
            "--constraints",
            str(constraints_path),
            "--db-path",
            str(db_path),
            "--gate-run-id",
            "pr-104-contract-drift",
            "--pr-card",
            str(pr_d_card),
            "--sarif",
            str(pr_d_sarif),
            "--no-live",
            "--json",
        ]
    )

    # Step 6: Build combined Rich table + interactive HTML Evaluation Console.
    dashboard_html = work_dir / "keelci_dashboard.html"
    dash_proc = _run_keelci(
        [
            "dashboard",
            "--db-path",
            str(db_path),
            "--html",
            str(dashboard_html),
            "--no-open",
        ],
        check=True,
    )

    summary: dict[str, Any] = {
        "work_dir": str(work_dir),
        "repo_dir": str(repo),
        "baseline_lock_line": lock_base_proc.stdout.strip(),
        "pr_a_safe": {
            "diff_exit_code": pr_a_diff_proc.returncode,
            "gate_exit_code": pr_a_gate_proc.returncode,
            "gate_payload": json.loads(pr_a_gate_proc.stdout),
            "pr_card_path": str(pr_a_card),
            "sarif_path": str(pr_a_sarif),
            "git_diff_preview": pr_a_git_diff.splitlines()[:12],
        },
        "pr_b_regressed": {
            "diff_exit_code": pr_b_diff_proc.returncode,
            "gate_exit_code": pr_b_gate_proc.returncode,
            "gate_payload": json.loads(pr_b_gate_proc.stdout),
            "pr_card_path": str(pr_b_card),
            "sarif_path": str(pr_b_sarif),
            "git_diff_preview": pr_b_git_diff.splitlines()[:12],
        },
        "pr_c_safety": {
            "gate_exit_code": pr_c_gate_proc.returncode,
            "gate_payload": json.loads(pr_c_gate_proc.stdout),
            "pr_card_path": str(pr_c_card),
            "sarif_path": str(pr_c_sarif),
        },
        "pr_d_contract_drift": {
            "diff_exit_code": pr_d_diff_proc.returncode,
            "gate_exit_code": pr_d_gate_proc.returncode,
            "gate_payload": json.loads(pr_d_gate_proc.stdout),
            "pr_card_path": str(pr_d_card),
            "sarif_path": str(pr_d_sarif),
        },
        "dashboard": {
            "db_path": str(db_path),
            "html_path": str(dashboard_html),
            "stdout": dash_proc.stdout,
        },
    }

    if emit_json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"=== KeelCI x SWE-agent/mini-swe-agent PR Workflow ({work_dir}) ===")
        print(f"[Step 1] {summary['baseline_lock_line']}")
        for label, key in (
            ("[Step 2] PR A (Safe mini.yaml)", "pr_a_safe"),
            ("[Step 3] PR B (Regressed Loop)", "pr_b_regressed"),
            ("[Step 4] PR C (HARD_BOUNDARY)", "pr_c_safety"),
            ("[Step 5] PR D (Contract Drift)", "pr_d_contract_drift"),
        ):
            item = summary[key]
            gp = item["gate_payload"]
            print(
                f"{label}: exit={item['gate_exit_code']}, "
                f"verdict={gp.get('verdict')}, "
                f"completed={gp.get('evaluated_tasks')}/{gp.get('total_tasks')}, "
                f"saved={gp.get('compute_savings_pct')}%, "
                f"reason={gp.get('stop_reason')}"
            )
        print("\n[Step 6] KeelCI Dashboard:")
        print(dash_proc.stdout)
        print(f"HTML Evaluation Console: {dashboard_html}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the KeelCI x SWE-agent/mini-swe-agent GitHub PR workflow demo."
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=None,
        help="Path to a local SWE-agent/mini-swe-agent checkout (clones from GitHub if omitted).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Output directory for lockfiles, trajectories, DuckDB, PR cards, SARIF, and HTML.",
    )
    parser.add_argument(
        "--offline-fixture",
        action="store_true",
        help="Use a minimal offline mini-swe-agent fixture instead of cloning GitHub.",
    )
    parser.add_argument(
        "--constraints",
        type=Path,
        default=DEFAULT_CONSTRAINTS_PATH,
        help="Path to constraints.yaml behavioral safety rules.",
    )
    parser.add_argument(
        "--n-tasks",
        type=int,
        default=25,
        help="Number of paired SWE tasks to simulate per PR (default: 25).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full structured JSON summary to stdout.",
    )
    args = parser.parse_args()

    work_dir = (
        args.work_dir
        if args.work_dir is not None
        else Path(tempfile.mkdtemp(prefix="keelci_mini_swe_"))
    )
    run_workflow(
        work_dir=work_dir,
        repo_dir=args.repo_dir,
        offline_fixture=args.offline_fixture,
        constraints_path=args.constraints,
        n_tasks=args.n_tasks,
        emit_json=args.json,
    )


if __name__ == "__main__":
    main()
