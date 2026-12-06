"""Starter buggy CLI exit-code router for 04_cli_exitcode_router."""

from __future__ import annotations

from typing import Any


def route_exit_code(signals: list[str]) -> dict[str, Any]:
    """Broken starter implementation: collapses all states to DRIFT_DETECTED (1)."""
    return {
        "exit_code": 1,
        "primary_signal": "DRIFT_DETECTED",
        "signals": list(signals),
    }
