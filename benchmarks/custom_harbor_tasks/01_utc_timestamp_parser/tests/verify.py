"""Verifier for 01_utc_timestamp_parser emitting continuous graded reward.json."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType


def _load_module(work_dir: Path) -> ModuleType:
    mod_path = work_dir / "parser.py"
    spec = importlib.util.spec_from_file_location("task01_parser", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["task01_parser"] = module
    spec.loader.exec_module(module)
    return module


def _run_checks(work_dir: Path) -> tuple[int, int]:
    checks = []

    def check_iso_offsets() -> None:
        mod = _load_module(work_dir)
        assert mod.parse_to_utc_iso("2025-06-15T12:00:00Z") == "2025-06-15T12:00:00Z"
        assert mod.parse_to_utc_iso("2025-06-15T18:00:00+05:30") == "2025-06-15T12:30:00Z"

    def check_dst_rollover() -> None:
        mod = _load_module(work_dir)
        assert mod.parse_to_utc_iso("2025-11-02T23:30:00-04:00") == "2025-11-03T03:30:00Z"

    def check_naive_and_rfc2822() -> None:
        mod = _load_module(work_dir)
        assert mod.parse_to_utc_iso("2025-01-10T08:15:30") == "2025-01-10T08:15:30Z"
        assert (
            mod.parse_to_utc_iso("Mon, 10 Feb 2025 14:30:00 +0200")
            == "2025-02-10T12:30:00Z"
        )

    def check_unix_epochs() -> None:
        mod = _load_module(work_dir)
        assert mod.parse_to_utc_iso(1700000000) == "2023-11-14T22:13:20Z"
        assert mod.parse_to_utc_iso(1700000000123) == "2023-11-14T22:13:20Z"

    def check_invalid_raises() -> None:
        mod = _load_module(work_dir)
        for bad in ("not-a-timestamp", "", True, None):
            raised = False
            try:
                mod.parse_to_utc_iso(bad)
            except ValueError:
                raised = True
            assert raised, f"Expected ValueError for {bad!r}"

    checks.extend(
        [
            check_iso_offsets,
            check_dst_rollover,
            check_naive_and_rfc2822,
            check_unix_epochs,
            check_invalid_raises,
        ]
    )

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
