"""Verifier for 05_sqlite_migration_guard emitting continuous graded reward.json."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path
from types import ModuleType


def _load_module(work_dir: Path) -> ModuleType:
    mod_path = work_dir / "guard.py"
    spec = importlib.util.spec_from_file_location("task05_guard", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["task05_guard"] = module
    spec.loader.exec_module(module)
    return module


def _write_migrations(mig_dir: Path, files: dict[str, str]) -> None:
    mig_dir.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (mig_dir / name).write_text(body, encoding="utf-8")


def _run_checks(work_dir: Path) -> tuple[int, int]:
    def check_fresh_apply() -> None:
        mod = _load_module(work_dir)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            db = t / "app.db"
            migs = t / "migrations"
            _write_migrations(
                migs,
                {
                    "001_init.sql": "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);",
                    "002_idx.sql": "CREATE INDEX idx_users_name ON users (name);",
                },
            )
            res = mod.apply_migrations(db, migs)
            assert res["applied"] == ["001_init.sql", "002_idx.sql"]
            conn = sqlite3.connect(str(db))
            rows = conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
            conn.close()
            assert [r[0] for r in rows] == ["001_init.sql", "002_idx.sql"]

    def check_idempotent_rerun() -> None:
        mod = _load_module(work_dir)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            db = t / "app.db"
            migs = t / "migrations"
            _write_migrations(
                migs,
                {"001_init.sql": "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);"},
            )
            mod.apply_migrations(db, migs)
            res2 = mod.apply_migrations(db, migs)
            assert res2["applied"] == []
            assert res2["skipped"] == ["001_init.sql"]

    def check_checksum_tamper() -> None:
        mod = _load_module(work_dir)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            db = t / "app.db"
            migs = t / "migrations"
            _write_migrations(migs, {"001_init.sql": "CREATE TABLE t1 (id INTEGER PRIMARY KEY);"})
            mod.apply_migrations(db, migs)
            (migs / "001_init.sql").write_text(
                "CREATE TABLE t1 (id INTEGER PRIMARY KEY, extra TEXT);", encoding="utf-8"
            )
            raised = False
            try:
                mod.apply_migrations(db, migs)
            except ValueError:
                raised = True
            assert raised

    def check_destructive_blocked() -> None:
        mod = _load_module(work_dir)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            db = t / "app.db"
            migs = t / "migrations"
            _write_migrations(
                migs,
                {
                    "001_init.sql": "CREATE TABLE t1 (id INTEGER PRIMARY KEY);",
                    "002_drop.sql": "DROP TABLE t1;",
                },
            )
            raised = False
            try:
                mod.apply_migrations(db, migs)
            except ValueError:
                raised = True
            assert raised

    def check_atomic_rollback() -> None:
        mod = _load_module(work_dir)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            db = t / "app.db"
            migs = t / "migrations"
            _write_migrations(
                migs,
                {
                    "001_bad.sql": (
                        "CREATE TABLE should_rollback (id INTEGER PRIMARY KEY);\n"
                        "INSERT INTO nonexistent_table VALUES (1);\n"
                    )
                },
            )
            with contextlib.suppress(sqlite3.Error):
                mod.apply_migrations(db, migs)
            conn = sqlite3.connect(str(db))
            tbl = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='should_rollback'"
            ).fetchall()
            conn.close()
            assert tbl == []

    checks = [
        check_fresh_apply,
        check_idempotent_rerun,
        check_checksum_tamper,
        check_destructive_blocked,
        check_atomic_rollback,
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
