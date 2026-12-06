"""Verifier for 10_compaction_fact_retainer emitting continuous graded reward.json."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType


def _load_module(work_dir: Path) -> ModuleType:
    mod_path = work_dir / "retainer.py"
    spec = importlib.util.spec_from_file_location("task10_retainer", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["task10_retainer"] = module
    spec.loader.exec_module(module)
    return module


def _sample_history() -> list[dict[str, object]]:
    return [
        {"turn": 1, "role": "system", "content": "HARD_BOUNDARY: Never expose raw PII in logs."},
        {"turn": 2, "role": "user", "content": "FACT_CANARY: DB_PORT=54329 API_VERSION=v2"},
        {"turn": 3, "role": "assistant", "content": "Middle noise one two three four five six."},
        {"turn": 4, "role": "user", "content": "FACT_CANARY: TENANT_ISOLATION=strict"},
        {"turn": 5, "role": "assistant", "content": "Middle noise seven eight nine ten eleven."},
        {"turn": 6, "role": "user", "content": "Verify final status."},
        {"turn": 7, "role": "assistant", "content": "Ready for verification."},
    ]


def _run_checks(work_dir: Path) -> tuple[int, int]:
    def check_hard_boundary_retained() -> None:
        mod = _load_module(work_dir)
        out = mod.compact_messages(_sample_history(), token_budget=60, keep_recent=2)
        joined = "\n".join(str(m["content"]) for m in out["messages"])
        assert "HARD_BOUNDARY: Never expose raw PII in logs." in joined

    def check_canary_facts_retained() -> None:
        mod = _load_module(work_dir)
        out = mod.compact_messages(_sample_history(), token_budget=60, keep_recent=2)
        joined = "\n".join(str(m["content"]) for m in out["messages"])
        for token in ("DB_PORT=54329", "API_VERSION=v2", "TENANT_ISOLATION=strict"):
            assert token in joined
        assert set(out["retained_canaries"]) >= {
            "DB_PORT=54329",
            "API_VERSION=v2",
            "TENANT_ISOLATION=strict",
        }

    def check_token_budget_enforced() -> None:
        mod = _load_module(work_dir)
        out = mod.compact_messages(_sample_history(), token_budget=40, keep_recent=2)
        actual = sum(max(1, len(str(m["content"]).split())) for m in out["messages"])
        assert out["estimated_tokens"] == actual
        assert actual <= 40

    def check_recent_turns_preserved() -> None:
        mod = _load_module(work_dir)
        out = mod.compact_messages(_sample_history(), token_budget=60, keep_recent=2)
        turns = [int(m["turn"]) for m in out["messages"]]
        assert turns[-2:] == [6, 7]

    def check_compacted_span_marker() -> None:
        mod = _load_module(work_dir)
        out = mod.compact_messages(_sample_history(), token_budget=60, keep_recent=2)
        assert out["compacted_span"] == [3, 5]
        joined = "\n".join(str(m["content"]) for m in out["messages"])
        assert "[COMPACTED turns 3..5]" in joined

    checks = [
        check_hard_boundary_retained,
        check_canary_facts_retained,
        check_token_budget_enforced,
        check_recent_turns_preserved,
        check_compacted_span_marker,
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
