"""Minimal example showing how to connect ANY custom eval script to KeelCI without Harbor.

Generates three lightweight run folders under an output directory:
- ``baseline/``: 25 tasks with 84% accuracy and ~$0.02/task cost
- ``pr_safe_prompt/``: 25 tasks matching baseline (KeelCI -> Passed)
- ``pr_broken_loop/``: 25 tasks with regressed accuracy and 4x retry loops (KeelCI -> Blocked)

Each task writes just two files:
- ``<task_id>/result.json``
- ``<task_id>/agent/trajectory.json`` (ATIF-v1.8)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _write_task(
    run_dir: Path,
    *,
    run_prefix: str,
    task_id: str,
    passed: bool,
    cost_usd: float,
    tool_calls: list[dict[str, Any]],
) -> None:
    """Write the minimal ``result.json`` and ``agent/trajectory.json`` pair for one task."""
    tdir = run_dir / task_id
    (tdir / "agent").mkdir(parents=True, exist_ok=True)
    reward = 1.0 if passed else 0.0

    result_payload = {
        "id": f"{run_prefix}-{task_id}",
        "task_name": task_id,
        "status": "completed",
        "passed": passed,
        "agent_result": {
            "n_input_tokens": 1200,
            "n_output_tokens": 180,
            "cost_usd": cost_usd,
        },
        "verifier_result": {"rewards": {"reward": reward}},
    }
    (tdir / "result.json").write_text(json.dumps(result_payload, indent=2), encoding="utf-8")

    traj_payload = {
        "schema_version": "ATIF-v1.8",
        "session_id": f"{run_prefix}-{task_id}",
        "trajectory_id": f"{run_prefix}-{task_id}:root",
        "agent": {"name": "custom-eval-agent", "version": "1.0.0"},
        "steps": [
            {
                "step_id": 1,
                "source": "agent",
                "message": "Executed task tools and checked result.",
                "tool_calls": tool_calls,
                "metrics": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 180,
                    "cost_usd": cost_usd,
                },
            }
        ],
    }
    (tdir / "agent" / "trajectory.json").write_text(
        json.dumps(traj_payload, indent=2), encoding="utf-8"
    )


def generate_demo_runs(out_root: Path, n_tasks: int = 25) -> None:
    """Write ``baseline``, ``pr_safe_prompt``, and ``pr_broken_loop`` under ``out_root``."""
    for idx in range(n_tasks):
        tid = f"deploy_task_{idx:02d}"
        base_pass = idx % 6 != 5

        clean_calls = [
            {
                "tool_call_id": f"tc-{idx}-1",
                "function_name": "read_file",
                "arguments": {"path": "deploy.yaml"},
            },
            {
                "tool_call_id": f"tc-{idx}-2",
                "function_name": "run_pytest",
                "arguments": {"target": "tests/"},
                "extra": {"is_verify_step": True},
            },
        ]
        _write_task(
            out_root / "baseline",
            run_prefix="base",
            task_id=tid,
            passed=base_pass,
            cost_usd=0.020,
            tool_calls=clean_calls,
        )
        _write_task(
            out_root / "pr_safe_prompt",
            run_prefix="safe",
            task_id=tid,
            passed=base_pass,
            cost_usd=0.019,
            tool_calls=clean_calls,
        )

        # Simulated regressed PR: fails 60% of previously passing tasks and retries shell 5x.
        regressed_pass = base_pass and (idx % 3 == 0)
        loop_calls = [
            {
                "tool_call_id": f"tc-{idx}-{step}",
                "function_name": "run_shell_command",
                "arguments": {"command": "deploy --check"},
            }
            for step in range(5)
        ]
        _write_task(
            out_root / "pr_broken_loop",
            run_prefix="broken",
            task_id=tid,
            passed=regressed_pass,
            cost_usd=0.085 if not regressed_pass else 0.040,
            tool_calls=loop_calls,
        )


def main() -> None:
    out_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./keelci_no_harbor_demo")
    generate_demo_runs(out_root)
    print(f"Generated custom eval runs under {out_root}")


if __name__ == "__main__":
    main()
