"""Starter buggy JSON Schema normalizer for 02_json_schema_normalizer."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def canonicalize_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Broken starter implementation: returns shallow copy preserving prose and unsorted keys."""
    return dict(schema)


def schema_sha256(schema: dict[str, Any]) -> str:
    """Broken starter implementation: hashes unnormalized schema without sorted keys."""
    return hashlib.sha256(json.dumps(schema).encode("utf-8")).hexdigest()
