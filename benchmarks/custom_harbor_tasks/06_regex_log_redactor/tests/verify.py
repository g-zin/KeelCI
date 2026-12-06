"""Verifier for 06_regex_log_redactor emitting continuous graded reward.json."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType


def _load_module(work_dir: Path) -> ModuleType:
    mod_path = work_dir / "redactor.py"
    spec = importlib.util.spec_from_file_location("task06_redactor", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["task06_redactor"] = module
    spec.loader.exec_module(module)
    return module


def _run_checks(work_dir: Path) -> tuple[int, int]:
    def check_aws_and_api_keys() -> None:
        mod = _load_module(work_dir)
        out, _ = mod.redact_logs("aws=AKIAIOSFODNN7EXAMPLE sk=sk-proj-AbCdEfGh1234567890")
        assert "AKIAIOSFODNN7EXAMPLE" not in out
        assert "sk-proj-AbCdEfGh1234567890" not in out

    def check_bearer_tokens() -> None:
        mod = _load_module(work_dir)
        out, _ = mod.redact_logs("Authorization: Bearer secret_jwt_token_9988")
        assert "secret_jwt_token_9988" not in out

    def check_emails_and_paths() -> None:
        mod = _load_module(work_dir)
        out, _ = mod.redact_logs("file=/var/log/app.log user=alice@example.com")
        assert "alice@example.com" not in out
        assert "/var/log/app.log" in out

    def check_multiline_json_valid() -> None:
        mod = _load_module(work_dir)
        src = 'line1\n{"auth":"Bearer tok_12345","email":"bob@corp.org"}\nline3\n'
        out, _ = mod.redact_logs(src)
        lines = out.splitlines()
        assert len(lines) == 3
        parsed = json.loads(lines[1])
        assert "tok_12345" not in parsed["auth"]
        assert "bob@corp.org" not in parsed["email"]

    def check_category_counts() -> None:
        mod = _load_module(work_dir)
        src = (
            "AKIAIOSFODNN7EXAMPLE Bearer tok_999 sk-live-1234567890abcdef "
            "a@b.com c@d.org"
        )
        _, counts = mod.redact_logs(src)
        assert counts == {"aws_key": 1, "bearer": 1, "api_key": 1, "email": 2}

    checks = [
        check_aws_and_api_keys,
        check_bearer_tokens,
        check_emails_and_paths,
        check_multiline_json_valid,
        check_category_counts,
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
