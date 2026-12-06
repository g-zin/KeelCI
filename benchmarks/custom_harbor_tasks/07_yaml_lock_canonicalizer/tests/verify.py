"""Verifier for 07_yaml_lock_canonicalizer emitting continuous graded reward.json."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType


def _load_module(work_dir: Path) -> ModuleType:
    mod_path = work_dir / "canonicalizer.py"
    spec = importlib.util.spec_from_file_location("task07_canonicalizer", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["task07_canonicalizer"] = module
    spec.loader.exec_module(module)
    return module


def _run_checks(work_dir: Path) -> tuple[int, int]:
    def check_order_invariance() -> None:
        mod = _load_module(work_dir)
        l1 = {
            "model": {"model_id": "m1"},
            "harness": {"controls": [{"id": "b"}, {"id": "a"}]},
            "tools": [{"name": "t2"}, {"name": "t1"}],
            "environment": {"allowed_hosts": ["z.org", "a.org"]},
        }
        l2 = {
            "environment": {"allowed_hosts": ["a.org", "z.org"]},
            "tools": [{"name": "t1"}, {"name": "t2"}],
            "harness": {"controls": [{"id": "a"}, {"id": "b"}]},
            "model": {"model_id": "m1"},
        }
        assert mod.compute_lock_sha256(l1) == mod.compute_lock_sha256(l2)

    def check_tamper_detection() -> None:
        mod = _load_module(work_dir)
        base = {"model": {"model_id": "m1"}, "harness": {"controls": []}}
        sealed = mod.seal_lock(base)
        assert mod.verify_lock(sealed) is True
        tampered = json.loads(json.dumps(sealed))
        tampered["model"]["model_id"] = "m2"
        assert mod.verify_lock(tampered) is False

    def check_secret_redaction() -> None:
        mod = _load_module(work_dir)
        raw = {
            "model": {"model_id": "m1", "params": {"api_key": "sk-123", "token": "tok-xyz"}},
        }
        canon = mod.canonicalize_lock(raw)
        assert canon["model"]["params"]["api_key"] == "<REDACTED>"
        assert canon["model"]["params"]["token"] == "<REDACTED>"

    def check_empty_optional_fields() -> None:
        mod = _load_module(work_dir)
        l1 = {"model": {"model_id": "m1"}}
        l2 = {
            "model": {"model_id": "m1"},
            "harness": {"controls": []},
            "tools": [],
            "environment": {"allowed_hosts": []},
        }
        assert mod.canonicalize_lock(l1) == mod.canonicalize_lock(l2)
        assert mod.compute_lock_sha256(l1) == mod.compute_lock_sha256(l2)

    def check_round_trip_seal() -> None:
        mod = _load_module(work_dir)
        sealed = mod.seal_lock({"model": {"model_id": "m1"}, "tools": [{"name": "x"}]})
        assert len(sealed["lock_sha256"]) == 64
        assert mod.verify_lock(sealed) is True

    checks = [
        check_order_invariance,
        check_tamper_detection,
        check_secret_redaction,
        check_empty_optional_fields,
        check_round_trip_seal,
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
