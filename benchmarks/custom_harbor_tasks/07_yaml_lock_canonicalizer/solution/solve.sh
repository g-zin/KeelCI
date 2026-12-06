#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${WORK_DIR:-/workspace}"
mkdir -p "$WORK_DIR"

cat <<'EOF' > "$WORK_DIR/canonicalizer.py"
"""Canonical HarnessLock serializer, secret redactor, and SHA-256 verifier."""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
from typing import Any

SECRET_KEYS = frozenset({"api_key", "token", "secret", "password"})


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k in sorted(value.keys()):
            if str(k).lower() in SECRET_KEYS:
                cleaned[str(k)] = "<REDACTED>"
            else:
                cleaned[str(k)] = _redact(value[k])
        return cleaned
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def canonicalize_lock(lock_data: dict[str, Any]) -> dict[str, Any]:
    """Return canonical, secret-redacted copy with deterministic list ordering."""
    data = copy.deepcopy(lock_data)
    data.pop("lock_sha256", None)

    harness = data.setdefault("harness", {})
    if isinstance(harness, dict):
        controls = harness.get("controls")
        if controls is None:
            harness["controls"] = []
        elif isinstance(controls, list):
            harness["controls"] = sorted(
                controls, key=lambda item: str(item.get("id", "")) if isinstance(item, dict) else ""
            )

    tools = data.get("tools")
    if tools is None:
        data["tools"] = []
    elif isinstance(tools, list):
        data["tools"] = sorted(
            tools, key=lambda item: str(item.get("name", "")) if isinstance(item, dict) else ""
        )

    env = data.setdefault("environment", {})
    if isinstance(env, dict):
        hosts = env.get("allowed_hosts")
        if hosts is None:
            env["allowed_hosts"] = []
        elif isinstance(hosts, list):
            env["allowed_hosts"] = sorted(str(h) for h in hosts)

    redacted = _redact(data)
    assert isinstance(redacted, dict)
    return redacted


def compute_lock_sha256(lock_data: dict[str, Any]) -> str:
    """Compute SHA-256 digest over canonicalized lock JSON."""
    canon = canonicalize_lock(lock_data)
    encoded = json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def seal_lock(lock_data: dict[str, Any]) -> dict[str, Any]:
    """Return canonicalized lock dict with computed ``lock_sha256``."""
    canon = canonicalize_lock(lock_data)
    canon["lock_sha256"] = compute_lock_sha256(canon)
    return canon


def verify_lock(lock_data: dict[str, Any]) -> bool:
    """Verify ``lock_sha256`` matches canonical content in constant time."""
    expected = lock_data.get("lock_sha256")
    if not isinstance(expected, str) or not expected:
        return False
    actual = compute_lock_sha256(lock_data)
    return hmac.compare_digest(expected, actual)
EOF
