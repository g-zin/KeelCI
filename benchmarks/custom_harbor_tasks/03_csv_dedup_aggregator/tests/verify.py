"""Verifier for 03_csv_dedup_aggregator emitting continuous graded reward.json."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType


def _load_module(work_dir: Path) -> ModuleType:
    mod_path = work_dir / "aggregator.py"
    spec = importlib.util.spec_from_file_location("task03_aggregator", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["task03_aggregator"] = module
    spec.loader.exec_module(module)
    return module


def _run_csv(mod: ModuleType, content: str) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "events.csv"
        p.write_text(content, encoding="utf-8")
        return mod.aggregate_ledger(p)


def _run_checks(work_dir: Path) -> tuple[int, int]:
    def check_dedup_latest_seq() -> None:
        mod = _load_module(work_dir)
        out = _run_csv(
            mod,
            "event_id,seq,account_id,amount\n"
            "e1,1,acct_a,5.00\n"
            "e1,2,acct_a,8.50\n",
        )
        accts = {a["account_id"]: a for a in out["accounts"]}
        assert accts["acct_a"]["net_amount"] == "8.50"
        assert accts["acct_a"]["event_count"] == 1

    def check_negative_refunds() -> None:
        mod = _load_module(work_dir)
        out = _run_csv(
            mod,
            "event_id,seq,account_id,amount\n"
            "e1,1,acct_a,10.00\n"
            "e2,1,acct_a,-2.50\n",
        )
        accts = {a["account_id"]: a for a in out["accounts"]}
        assert accts["acct_a"]["net_amount"] == "7.50"

    def check_decimal_precision() -> None:
        mod = _load_module(work_dir)
        out = _run_csv(
            mod,
            "event_id,seq,account_id,amount\n"
            "e1,1,acct_a,0.1\n"
            "e2,1,acct_a,0.2\n",
        )
        accts = {a["account_id"]: a for a in out["accounts"]}
        assert accts["acct_a"]["net_amount"] == "0.30"

    def check_quarantine_count() -> None:
        mod = _load_module(work_dir)
        out = _run_csv(
            mod,
            "event_id,seq,account_id,amount\n"
            "e1,1,acct_a,1.00\n"
            "bad1,notint,acct_a,5.00\n"
            "bad2,1,,5.00\n"
            "bad3,1,acct_a,NaN\n",
        )
        assert out["quarantined_rows"] == 3

    def check_sorted_and_dedup_count() -> None:
        mod = _load_module(work_dir)
        out = _run_csv(
            mod,
            "event_id,seq,account_id,amount\n"
            "e1,1,acct_z,2.00\n"
            "e2,1,acct_a,3.00\n"
            "e2,2,acct_a,4.00\n",
        )
        assert [a["account_id"] for a in out["accounts"]] == ["acct_a", "acct_z"]
        assert out["deduplicated_events"] == 2

    checks = [
        check_dedup_latest_seq,
        check_negative_refunds,
        check_decimal_precision,
        check_quarantine_count,
        check_sorted_and_dedup_count,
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
