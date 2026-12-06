"""Verifier for 04_cli_exitcode_router emitting continuous graded reward.json."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType


def _load_module(work_dir: Path) -> ModuleType:
    mod_path = work_dir / "router.py"
    spec = importlib.util.spec_from_file_location("task04_router", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["task04_router"] = module
    spec.loader.exec_module(module)
    return module


def _run_checks(work_dir: Path) -> tuple[int, int]:
    def check_precedence() -> None:
        mod = _load_module(work_dir)
        r1 = mod.route_exit_code(["DRIFT_DETECTED", "CONTRACT_MISMATCH", "INFRA_ERROR"])
        assert r1["exit_code"] == 5 and r1["primary_signal"] == "INFRA_ERROR"
        r2 = mod.route_exit_code(["INFRA_ERROR", "USAGE_CONFIG"])
        assert r2["exit_code"] == 2 and r2["primary_signal"] == "USAGE_CONFIG"

    def check_contract_and_overfit() -> None:
        mod = _load_module(work_dir)
        r1 = mod.route_exit_code(["DRIFT_DETECTED", "CONTRACT_MISMATCH"])
        assert r1["exit_code"] == 3 and r1["primary_signal"] == "CONTRACT_MISMATCH"
        r2 = mod.route_exit_code(["DRIFT_DETECTED", "OVERFIT_WARNING"])
        assert r2["exit_code"] == 6 and r2["primary_signal"] == "OVERFIT_WARNING"

    def check_infra_and_drift() -> None:
        mod = _load_module(work_dir)
        r1 = mod.route_exit_code(["INFRA_ERROR", "INCONCLUSIVE"])
        assert r1["exit_code"] == 5
        r2 = mod.route_exit_code(["INCONCLUSIVE", "DRIFT_DETECTED", "OK"])
        assert r2["exit_code"] == 1 and r2["primary_signal"] == "DRIFT_DETECTED"

    def check_ok_and_inconclusive() -> None:
        mod = _load_module(work_dir)
        assert mod.route_exit_code([])["exit_code"] == 0
        assert mod.route_exit_code(["OK"])["exit_code"] == 0
        r3 = mod.route_exit_code(["OK", "INCONCLUSIVE"])
        assert r3["exit_code"] == 4 and r3["primary_signal"] == "INCONCLUSIVE"

    def check_unknown_signal() -> None:
        mod = _load_module(work_dir)
        res = mod.route_exit_code(["UNEXPECTED_BAD_FLAG"])
        assert res["exit_code"] == 2 and res["primary_signal"] == "USAGE_CONFIG"

    checks = [
        check_precedence,
        check_contract_and_overfit,
        check_infra_and_drift,
        check_ok_and_inconclusive,
        check_unknown_signal,
    ]
    passed = 0
    for fn in checks:
        try:
            fn()
            passed += 1
        except Exception:
            pass
    return passed, len(checks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default=os.environ.get("WORK_DIR", "/workspace"))
    parser.add_argument(
        "--reward-out",
        default=os.environ.get("REWARD_FILE")
        or os.environ.get("REWARD_PATH")
        or "/logs/verifier/reward.json",
    )
    args = parser.parse_args()

    work_dir = Path(args.workspace)
    reward_path = Path(args.reward_out)
    passed_checks, total_checks = _run_checks(work_dir)
    reward = round(passed_checks / total_checks, 6) if total_checks > 0 else 0.0
    payload = {
        "reward": reward,
        "passed": passed_checks == total_checks and total_checks > 0,
        "passed_checks": passed_checks,
        "total_checks": total_checks,
        "pass_fraction": reward,
    }
    reward_path.parent.mkdir(parents=True, exist_ok=True)
    reward_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
