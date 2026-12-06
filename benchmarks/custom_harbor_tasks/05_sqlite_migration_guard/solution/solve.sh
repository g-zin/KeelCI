#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${WORK_DIR:-/workspace}"
mkdir -p "$WORK_DIR"

cat <<'EOF' > "$WORK_DIR/guard.py"
"""Idempotent, tamper-checked, DDL-guarded SQLite migration runner."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DESTRUCTIVE_RE = re.compile(r"\b(?:DROP\s+TABLE|DROP\s+DATABASE|TRUNCATE)\b", re.IGNORECASE)


def _split_statements(sql_text: str) -> list[str]:
    statements: list[str] = []
    buffer: list[str] = []
    for line in sql_text.splitlines(keepends=True):
        buffer.append(line)
        joined = "".join(buffer)
        if sqlite3.complete_statement(joined):
            cleaned = joined.strip()
            if cleaned:
                statements.append(cleaned)
            buffer.clear()
    trailing = "".join(buffer).strip()
    if trailing:
        statements.append(trailing)
    return statements


def apply_migrations(
    db_path: Path,
    migrations_dir: Path,
    *,
    allow_destructive: bool = False,
) -> dict[str, Any]:
    """Apply sorted ``*.sql`` migrations idempotently with SHA-256 and DDL guards."""
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    sql_files = sorted(Path(migrations_dir).glob("*.sql"), key=lambda p: p.name)

    applied: list[str] = []
    skipped: list[str] = []

    conn = sqlite3.connect(str(db_file), isolation_level=None)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version TEXT PRIMARY KEY, "
            "sha256 TEXT NOT NULL, "
            "applied_at TEXT NOT NULL)"
        )
        rows = conn.execute("SELECT version, sha256 FROM schema_migrations").fetchall()
        recorded = {str(ver): str(digest) for ver, digest in rows}

        for sql_file in sql_files:
            content = sql_file.read_text(encoding="utf-8")
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            version = sql_file.name

            if version in recorded:
                if recorded[version] != digest:
                    raise ValueError(f"Checksum mismatch for applied migration {version}")
                skipped.append(version)
                continue

            if not allow_destructive and DESTRUCTIVE_RE.search(content):
                raise ValueError(f"Destructive DDL blocked in migration {version}")

            statements = _split_statements(content)
            conn.execute("BEGIN")
            try:
                for stmt in statements:
                    conn.execute(stmt)
                conn.execute(
                    "INSERT INTO schema_migrations (version, sha256, applied_at) VALUES (?, ?, ?)",
                    (version, digest, datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            applied.append(version)
    finally:
        conn.close()

    return {"applied": applied, "skipped": skipped}
EOF
