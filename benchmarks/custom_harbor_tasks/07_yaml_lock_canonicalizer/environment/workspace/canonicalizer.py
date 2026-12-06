"""Starter buggy lock canonicalizer for 07_yaml_lock_canonicalizer."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def canonicalize_lock(lock_data: dict[str, Any]) -> dict[str, Any]:
    """Broken starter implementation: returns shallow copy with unsorted lists and secrets."""
    return dict(lock_data)


def compute_lock_sha256(lock_data: dict[str, Any]) -> str:
    """Broken starter implementation: hashes unsorted raw dict."""
    return hashlib.sha256(json.dumps(lock_data).encode("utf-8")).hexdigest()


def seal_lock(lock_data: dict[str, Any]) -> dict[str, Any]:
    """Broken starter implementation: attaches static placeholder hash."""
    out = dict(lock_data)
    out["lock_sha256"] = "0" * 64
    return out


def verify_lock(lock_data: dict[str, Any]) -> bool:
    """Broken starter implementation: always returns False."""
    _ = lock_data
    return False
