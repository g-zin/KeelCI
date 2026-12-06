"""Starter buggy SQLite migration runner for 05_sqlite_migration_guard."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


def apply_migrations(
    db_path: Path,
    migrations_dir: Path,
    *,
    allow_destructive: bool = False,
) -> dict[str, Any]:
    """Broken starter implementation: blind executescript without tracking or guards."""
    _ = allow_destructive
    applied: list[str] = []
    conn = sqlite3.connect(str(db_path))
    try:
        for sql_file in Path(migrations_dir).glob("*.sql"):
            conn.executescript(sql_file.read_text(encoding="utf-8"))
            applied.append(sql_file.name)
    finally:
        conn.close()
    return {"applied": applied, "skipped": []}
