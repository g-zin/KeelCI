#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${WORK_DIR:-/workspace}"
mkdir -p "$WORK_DIR"

cat <<'EOF' > "$WORK_DIR/normalizer.py"
"""Deterministic JSON Schema canonicalizer and SHA-256 hasher."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

PROSE_FIELDS = frozenset({"$comment", "description", "title"})


def _normalize_value(value: Any, *, key_name: str | None = None) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float in schema: {value!r}")
        return 0.0 if value == 0.0 else value
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for k in sorted(value.keys()):
            if k in PROSE_FIELDS and key_name != "properties":
                continue
            result[str(k)] = _normalize_value(value[k], key_name=str(k))
        return result
    if isinstance(value, list):
        if key_name == "required" and all(isinstance(x, str) for x in value):
            return sorted(set(value))
        return [_normalize_value(item) for item in value]
    return value


def canonicalize_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively canonicalize a JSON Schema mapping."""
    if not isinstance(schema, dict):
        raise TypeError("schema must be a dict")
    normalized = _normalize_value(schema)
    assert isinstance(normalized, dict)
    return normalized


def schema_sha256(schema: dict[str, Any]) -> str:
    """Compute SHA-256 over compact sorted canonical JSON Schema."""
    canon = canonicalize_schema(schema)
    encoded = json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
EOF
