"""Verifier for 08_http_retry_backoff emitting continuous graded reward.json."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType


def _load_module(work_dir: Path) -> ModuleType:
    mod_path = work_dir / "retry.py"
    spec = importlib.util.spec_from_file_location("task08_retry", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["task08_retry"] = module
    spec.loader.exec_module(module)
    return module


def _run_checks(work_dir: Path) -> tuple[int, int]:
    def check_no_retry_on_client_error() -> None:
        mod = _load_module(work_dir)
        for code in (400, 404):
            calls = 0

            def fail_once(c: int = code) -> None:
                nonlocal calls
                calls += 1
                raise mod.RetryHTTPError(c)

            raised = False
            try:
                mod.execute_with_retry(fail_once, max_retries=3)
            except mod.RetryHTTPError:
                raised = True
            assert raised and calls == 1

    def check_503_retries_within_cap() -> None:
        mod = _load_module(work_dir)
        calls = 0

        def flaky() -> str:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise mod.RetryHTTPError(503)
            return "ok"

        res, delays = mod.execute_with_retry(flaky, max_retries=3, base_delay=0.5, max_delay=8.0)
        assert res == "ok" and calls == 3 and len(delays) == 2
        assert all(0.0 <= d <= 8.0 for d in delays)

    def check_429_honors_retry_after() -> None:
        mod = _load_module(work_dir)
        calls = 0

        def rate_limited() -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise mod.RetryHTTPError(429, retry_after="3")
            return "ok"

        res, delays = mod.execute_with_retry(
            rate_limited, max_retries=2, base_delay=0.5, max_delay=8.0
        )
        assert res == "ok" and len(delays) == 1
        assert 3.0 <= delays[0] <= 8.0

    def check_exhaustion_count() -> None:
        mod = _load_module(work_dir)
        calls = 0

        def always_502() -> None:
            nonlocal calls
            calls += 1
            raise mod.RetryHTTPError(502)

        raised = False
        try:
            mod.execute_with_retry(always_502, max_retries=3)
        except mod.RetryHTTPError:
            raised = True
        assert raised and calls == 4

    def check_seeded_determinism() -> None:
        mod = _load_module(work_dir)

        def run_once() -> list[float]:
            n = 0

            def fn() -> str:
                nonlocal n
                n += 1
                if n < 4:
                    raise mod.RetryHTTPError(500)
                return "ok"

            _, d = mod.execute_with_retry(fn, max_retries=3, base_delay=1.0, max_delay=8.0, seed=7)
            return d

        d1 = run_once()
        d2 = run_once()
        assert d1 == d2 and len(d1) == 3

    checks = [
        check_no_retry_on_client_error,
        check_503_retries_within_cap,
        check_429_honors_retry_after,
        check_exhaustion_count,
        check_seeded_determinism,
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
