#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${WORK_DIR:-/workspace}"
mkdir -p "$WORK_DIR"

cat <<'EOF' > "$WORK_DIR/parser.py"
"""Canonical UTC ISO-8601 timestamp parser."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

MS_THRESHOLD = 100_000_000_000


def parse_to_utc_iso(raw: object) -> str:
    """Parse ISO-8601, RFC-2822, or Unix s/ms epoch into ``YYYY-MM-DDTHH:MM:SSZ``."""
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"Unsupported timestamp value: {raw!r}")

    if isinstance(raw, (int, float)):
        num = float(raw)
        if not math.isfinite(num):
            raise ValueError(f"Non-finite numeric timestamp: {raw!r}")
        secs = num / 1000.0 if abs(num) >= MS_THRESHOLD else num
        dt = datetime.fromtimestamp(secs, tz=UTC)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    if not isinstance(raw, str):
        raise ValueError(f"Unsupported timestamp type: {type(raw).__name__}")

    text = raw.strip()
    if not text:
        raise ValueError("Empty timestamp string")

    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        try:
            dt = parsedate_to_datetime(text)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Unparseable timestamp: {raw!r}") from exc
        if dt is None:
            raise ValueError(f"Unparseable timestamp: {raw!r}")

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    else:
        dt = dt.astimezone(UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_events(events: list[dict[str, object]]) -> list[dict[str, object]]:
    """Return event copies with canonical ``utc_ts`` populated."""
    return [{**item, "utc_ts": parse_to_utc_iso(item.get("ts"))} for item in events]
EOF
