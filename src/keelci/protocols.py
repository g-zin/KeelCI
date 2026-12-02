"""Core protocol boundaries and standard POSIX/CI exit codes for KeelCI.

All optional Harbor SDK integrations (``keelci[harbor]``) and v0.2 capture/replay
extensions implement these Protocols so the core package stays zero-dependency on
Harbor internals and runs instantaneously in offline CI.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

AxisCode = Literal["M", "H", "E", "S"]
CANONICAL_AXIS_ORDER: tuple[AxisCode, ...] = ("M", "H", "E", "S")


class KeelCIError(Exception):
    """Base exception for all KeelCI domain and integrity errors."""


class ExitCode(IntEnum):
    """Standardized POSIX / CI exit codes for all KeelCI CLI commands."""

    OK = 0
    DRIFT_DETECTED = 1
    USAGE_CONFIG = 2
    CONTRACT_MISMATCH = 3
    INCONCLUSIVE = 4
    INFRA_ERROR = 5
    OVERFIT_OR_STALE = 6


@runtime_checkable
class JobControllerProtocol(Protocol):
    """Abstraction over Harbor's AsyncHarbor job lifecycle controller."""

    async def cancel_job(self, job_id: str, reason: str) -> None:
        """Cancel remaining rollouts in a live Harbor job upon early stopping."""
        ...

    async def get_job_status(self, job_id: str) -> str:
        """Return the current lifecycle state of a Harbor job."""
        ...


@runtime_checkable
class RegradeRunnerProtocol(Protocol):
    """Abstraction over `harbor job regrade` for $0 Tier-1 Scorer-Drift isolation."""

    def regrade_job(
        self,
        job_dir: Path,
        verifier_override: Path | None = None,
    ) -> Mapping[str, float]:
        """Re-verify archived trial artifacts and return task_id -> reward mapping."""
        ...


@runtime_checkable
class TrajectoryStoreProtocol(Protocol):
    """Read/write interface for normalized ATIF-v1.8 + TrialResult records."""

    def ingest_job_dir(self, job_dir: Path) -> int:
        """Load all trials from a Harbor jobs/<job-name>/ directory; return trial count."""
        ...

    def list_task_ids(self, run_id: str) -> Sequence[str]:
        """List deterministic task IDs recorded under a given run ID."""
        ...


@runtime_checkable
class CaptureHookProtocol(Protocol):
    """v0.2 extension hook for Wire VCR, Git-tree CAS, and Wire-Level Context Forking."""

    def on_step_recorded(self, trial_id: str, step_index: int, payload: Mapping[str, Any]) -> None:
        """Observe a step event without coupling the core engine to transport internals."""
        ...


@dataclass(frozen=True, slots=True)
class CounterfactualCell:
    """CLI-safe descriptor for one :math:`2^n` counterfactual combination over changed axes.

    Attributes:
        cell_id: Bitstring identifier ordered along ``axes`` (e.g. ``"01"``).
        axes: Canonical axis tuple (subset of ``("M", "H", "E", "S")``).
        bits: Binary assignment tuple matching ``axes`` (``0`` = baseline, ``1`` = candidate).
        active_axes: Subset of ``axes`` whose bit is ``1`` (taken from candidate).
        is_baseline: ``True`` iff all bits are ``0`` (``00..0``).
        is_candidate: ``True`` iff all bits are ``1`` (``11..1``).
    """

    cell_id: str
    axes: tuple[AxisCode, ...]
    bits: tuple[int, ...]
    active_axes: tuple[AxisCode, ...]
    is_baseline: bool
    is_candidate: bool

    @property
    def axis_assignments(self) -> dict[AxisCode, int]:
        """Return mapping from each axis code to its binary ``0``/``1`` assignment."""
        return dict(zip(self.axes, self.bits, strict=True))


@dataclass(frozen=True, slots=True)
class CellTaskOutcome:
    """Normalized outcome returned by a ``CellRunnerProtocol`` implementation."""

    reward: float
    cost_usd: float | None = None
    trial_id: str | None = None
    exception_type: str | None = None
    exception_message: str | None = None
    metadata: Mapping[str, Any] | None = None


@runtime_checkable
class CellRunnerProtocol(Protocol):
    """Abstraction over single-cell counterfactual task execution (mock or live Harbor)."""

    def run_cell_task(
        self,
        task_id: str,
        cell: CounterfactualCell,
        *,
        baseline_ref: Path | str | None = None,
        candidate_ref: Path | str | None = None,
    ) -> CellTaskOutcome | float:
        """Execute one counterfactual ``(task_id, cell)`` evaluation and return its outcome."""
        ...
