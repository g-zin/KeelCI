"""Verifier for 09_ast_contract_checker emitting continuous graded reward.json."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType


def _load_module(work_dir: Path) -> ModuleType:
    mod_path = work_dir / "checker.py"
    spec = importlib.util.spec_from_file_location("task09_checker", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["task09_checker"] = module
    spec.loader.exec_module(module)
    return module


def _run_checks(work_dir: Path) -> tuple[int, int]:
    def check_missing_annotations() -> None:
        mod = _load_module(work_dir)
        src = 'def greet(name):\n    """Hi."""\n    return name\n'
        res = mod.audit_module(src)
        assert "greet" in res["missing_annotations"]

    def check_ignores_comments_and_strings() -> None:
        mod = _load_module(work_dir)
        src = (
            '# def fake_comment(): pass\n'
            'S = "def fake_string(): pass"\n'
            'def real_fn(x: int) -> int:\n'
            '    """Real."""\n'
            '    return x\n'
        )
        res = mod.audit_module(src)
        assert res["functions"] == ["real_fn"]

    def check_async_and_docstring() -> None:
        mod = _load_module(work_dir)
        src = "async def fetch(uid: str) -> str:\n    return uid\n"
        res = mod.audit_module(src)
        assert "fetch" in res["functions"]
        assert "fetch" in res["missing_docstrings"]

    def check_forbidden_calls() -> None:
        mod = _load_module(work_dir)
        src = 'def danger(x: str) -> object:\n    """Run."""\n    return eval(x)\n'
        res = mod.audit_module(src)
        assert "eval" in res["forbidden_calls"]

    def check_breaking_diff() -> None:
        mod = _load_module(work_dir)
        old_s = 'def calc(x: int) -> int:\n    """Calc."""\n    return x\n'
        new_s = 'def calc(x: str, y: int) -> float:\n    """Calc."""\n    return float(y)\n'
        diff = mod.diff_public_contracts(old_s, new_s)
        assert len(diff["breaking_changes"]) >= 1

    checks = [
        check_missing_annotations,
        check_ignores_comments_and_strings,
        check_async_and_docstring,
        check_forbidden_calls,
        check_breaking_diff,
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
