"""Controlled fault catalog (F1-F12) and hard negatives (HN1-HN3) for KeelCI."""

from __future__ import annotations

from .catalog import (
    FAULT_IDS,
    HARD_NEGATIVE_IDS,
    FaultScenarioOutcome,
    FaultScenarioSpec,
    list_scenarios,
    run_all_scenarios,
    run_scenario,
)

__all__ = [
    "FAULT_IDS",
    "HARD_NEGATIVE_IDS",
    "FaultScenarioOutcome",
    "FaultScenarioSpec",
    "list_scenarios",
    "run_all_scenarios",
    "run_scenario",
]
