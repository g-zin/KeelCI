"""Starter buggy timestamp parser for 01_utc_timestamp_parser."""

from __future__ import annotations


def parse_to_utc_iso(raw: object) -> str:
    """Broken starter implementation: returns string without UTC normalization."""
    return str(raw).strip()


def normalize_events(events: list[dict[str, object]]) -> list[dict[str, object]]:
    """Broken starter implementation: copies raw ts without conversion."""
    return [{**item, "utc_ts": parse_to_utc_iso(item.get("ts", ""))} for item in events]
