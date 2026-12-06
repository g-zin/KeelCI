"""Verifier for 02_json_schema_normalizer emitting continuous graded reward.json."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import ModuleType


def _load_module(work_dir: Path) -> ModuleType:
    mod_path = work_dir / "normalizer.py"
    spec = importlib.util.spec_from_file_location("task02_normalizer", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["task02_normalizer"] = module
    spec.loader.exec_module(module)
    return module


def _run_checks(work_dir: Path) -> tuple[int, int]:
    def check_key_order_invariance() -> None:
        mod = _load_module(work_dir)
        s1 = {"type": "object", "additionalProperties": False}
        s2 = {"additionalProperties": False, "type": "object"}
        c1 = mod.canonicalize_schema(s1)
        c2 = mod.canonicalize_schema(s2)
        assert list(c1.keys()) == ["additionalProperties", "type"]
        assert json.dumps(c1) == json.dumps(c2)

    def check_prose_stripping() -> None:
        mod = _load_module(work_dir)
        s = {
            "title": "Doc",
            "description": "Ignore me",
            "$comment": "Internal",
            "type": "string",
        }
        c = mod.canonicalize_schema(s)
        assert "title" not in c and "description" not in c and "$comment" not in c
        assert c["type"] == "string"

    def check_nested_recursion() -> None:
        mod = _load_module(work_dir)
        s = {
            "type": "object",
            "properties": {
                "z_field": {"type": "array", "description": "drop", "items": {"type": "integer"}},
                "a_field": {"type": "string", "$comment": "drop"},
            },
        }
        c = mod.canonicalize_schema(s)
        assert list(c["properties"].keys()) == ["a_field", "z_field"]
        assert "description" not in c["properties"]["z_field"]
        assert "$comment" not in c["properties"]["a_field"]

    def check_negative_zero() -> None:
        mod = _load_module(work_dir)
        s = {"type": "number", "minimum": -0.0}
        c = mod.canonicalize_schema(s)
        assert math.copysign(1.0, c["minimum"]) > 0.0
        assert "-0.0" not in json.dumps(c)

    def check_required_dedup_and_hash() -> None:
        mod = _load_module(work_dir)
        s1 = {
            "title": "A",
            "type": "object",
            "required": ["zeta", "alpha", "zeta"],
            "properties": {"alpha": {"type": "string"}, "zeta": {"type": "integer"}},
        }
        s2 = {
            "properties": {"zeta": {"type": "integer"}, "alpha": {"type": "string"}},
            "required": ["alpha", "zeta"],
            "type": "object",
            "description": "B",
        }
        c1 = mod.canonicalize_schema(s1)
        assert c1["required"] == ["alpha", "zeta"]
        assert mod.schema_sha256(s1) == mod.schema_sha256(s2)

    checks = [
        check_key_order_invariance,
        check_prose_stripping,
        check_nested_recursion,
        check_negative_zero,
        check_required_dedup_and_hash,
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
