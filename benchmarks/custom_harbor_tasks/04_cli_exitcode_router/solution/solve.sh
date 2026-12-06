#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${WORK_DIR:-/workspace}"
mkdir -p "$WORK_DIR"

cat <<'EOF' > "$WORK_DIR/router.py"
"""Deterministic KeelCI CLI exit-code router."""

from __future__ import annotations

from typing import Any

SIGNAL_CODES: dict[str, int] = {
    "OK": 0,
    "DRIFT_DETECTED": 1,
    "USAGE_CONFIG": 2,
    "CONTRACT_MISMATCH": 3,
    "INCONCLUSIVE": 4,
    "INFRA_ERROR": 5,
    "OVERFIT_WARNING": 6,
}

PRECEDENCE: tuple[str, ...] = (
    "USAGE_CONFIG",
    "INFRA_ERROR",
    "CONTRACT_MISMATCH",
    "OVERFIT_WARNING",
    "DRIFT_DETECTED",
    "INCONCLUSIVE",
    "OK",
)


def route_exit_code(signals: list[str]) -> dict[str, Any]:
    """Route evaluation signals to canonical exit code and primary signal."""
    normalized = [str(sig).strip().upper() for sig in signals if str(sig).strip()]
    if not normalized:
        return {"exit_code": 0, "primary_signal": "OK", "signals": []}

    mapped = [sig if sig in SIGNAL_CODES else "USAGE_CONFIG" for sig in normalized]
    for candidate in PRECEDENCE:
        if candidate in mapped:
            return {
                "exit_code": SIGNAL_CODES[candidate],
                "primary_signal": candidate,
                "signals": normalized,
            }
    return {"exit_code": 0, "primary_signal": "OK", "signals": normalized}
EOF
