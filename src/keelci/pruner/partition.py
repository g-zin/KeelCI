"""Locked 50/30/20 evaluation partition (``suite.lock.yaml``) and hash-chained holdout ledger.

Pure Python + Pydantic + PyYAML + RFC 8785 JCS canonical hashing with zero ``numpy``,
``scipy``, ``harbor``, or ``keelci.harbor`` dependencies. Enforces:

- Disjoint, seeded 50/30/20 Hamilton-allocated ``dev_search`` / ``val_confirm`` /
  ``canary_holdout`` splits sealed with ``sha256_canonical()`` (``SuiteLock``).
- Append-only hash-chained ``.keelci/holdout_audit.jsonl`` ledger capping
  ``canary_holdout`` usage at ``K_max = 5`` evaluations per quarter (``HoldoutAuditLedger``).
- Strict tamper and budget exhaustion enforcement mapped to ``ExitCode.OVERFIT_OR_STALE (6)``.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError, field_validator, model_validator

from keelci.manifest.canonical import canonical_json_str, sha256_canonical
from keelci.manifest.schema import StrictModel
from keelci.protocols import KeelCIError

DEFAULT_PARTITION_RATIOS: tuple[float, float, float] = (0.50, 0.30, 0.20)
DEFAULT_HOLDOUT_AUDIT_PATH: Path = Path(".keelci") / "holdout_audit.jsonl"
DEFAULT_HOLDOUT_MAX_USES: int = 5
SHA256_PATTERN: str = r"^sha256:[0-9a-f]{64}$"
GENESIS_HASH: str = "sha256:" + ("0" * 64)


class PartitionConfigError(KeelCIError, ValueError):
    """Raised when partition parameters or missing paths are invalid (Exit 2)."""


class SuiteLockIntegrityError(KeelCIError, ValueError):
    """Raised when ``suite.lock.yaml`` fails SHA-256 or partition integrity checks (Exit 6)."""


class HoldoutBudgetError(KeelCIError, ValueError):
    """Raised on holdout budget exhaustion (``K > 5``) or ledger tampering (Exit 6)."""


def _reject_bool_int(value: Any, *, field_name: str = "integer") -> int:
    """Reject boolean or non-integer values before Pydantic coercion."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise PartitionConfigError(
            f"Field '{field_name}' must be a non-bool integer, got {value!r}"
        )
    return value


def _validate_non_empty_str(value: Any, *, field_name: str = "value") -> str:
    """Validate a stripped non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise PartitionConfigError(
            f"Field '{field_name}' must be a non-empty string, got {value!r}"
        )
    return value.strip()


def _validate_ratios(ratios: tuple[float, float, float]) -> tuple[float, float, float]:
    """Validate a 3-tuple of positive finite partition ratios summing to ``1.0``."""
    if len(ratios) != 3:
        raise PartitionConfigError(
            f"Partition ratios must have exactly 3 elements, got {len(ratios)}"
        )
    cleaned: list[float] = []
    for idx, val in enumerate(ratios):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise PartitionConfigError(
                f"Partition ratio[{idx}] must be numeric, got {val!r}"
            )
        fval = float(val)
        if not math.isfinite(fval) or fval <= 0.0:
            raise PartitionConfigError(
                f"Partition ratio[{idx}] must be finite and > 0, got {val!r}"
            )
        cleaned.append(fval)
    total = math.fsum(cleaned)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise PartitionConfigError(
            f"Partition ratios must sum to 1.0, got {total!r} from {cleaned!r}"
        )
    return (cleaned[0], cleaned[1], cleaned[2])


def _reject_non_finite_json(token: str) -> Any:
    """Reject NaN/Infinity constants in JSONL ledger parsing."""
    raise HoldoutBudgetError(f"Non-finite JSON constant {token!r} in holdout audit ledger")


def _validate_finite_metadata(value: Any, *, path: str = "metadata") -> Any:
    """Recursively validate metadata for finite JSON-serializable values."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PartitionConfigError(
                f"Non-finite float {value!r} is not allowed in {path}"
            )
        return 0.0 if value == 0.0 else value
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise PartitionConfigError(
                    f"Metadata keys must be strings at {path}, got {type(k).__name__}"
                )
            cleaned[k] = _validate_finite_metadata(v, path=f"{path}.{k}")
        return cleaned
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [
            _validate_finite_metadata(item, path=f"{path}[{idx}]")
            for idx, item in enumerate(value)
        ]
    raise PartitionConfigError(
        f"Unsupported non-JSON value type {type(value).__name__} at {path}"
    )


def current_quarter_id(dt: datetime | None = None) -> str:
    """Return canonical UTC calendar quarter identifier (e.g. ``'2026-Q4'``)."""
    resolved = datetime.now(UTC) if dt is None else dt.astimezone(UTC)
    quarter = (resolved.month - 1) // 3 + 1
    return f"{resolved.year}-Q{quarter}"


def hamilton_partition_counts(
    total_tasks: int,
    ratios: tuple[float, float, float] = DEFAULT_PARTITION_RATIOS,
) -> tuple[int, int, int]:
    """Allocate ``total_tasks >= 3`` into 3 non-empty buckets via Hamilton largest remainder.

    Args:
        total_tasks: Total unique tasks (must be ``>= 3``).
        ratios: Positive 3-tuple summing to ``1.0`` (default ``(0.50, 0.30, 0.20)``).

    Returns:
        ``(n_dev, n_val, n_canary)`` summing to ``total_tasks`` with each count ``>= 1``.
    """
    n = _reject_bool_int(total_tasks, field_name="total_tasks")
    if n < 3:
        raise PartitionConfigError(
            f"Locked 50/30/20 partition requires at least 3 tasks, got {n}"
        )
    clean_ratios = _validate_ratios(ratios)

    raw = [n * r for r in clean_ratios]
    counts = [math.floor(x) for x in raw]
    # Guarantee every bucket has at least 1 task for tiny pools (n in {3, 4}).
    for idx in range(3):
        if counts[idx] < 1:
            counts[idx] = 1
    while sum(counts) > n:
        # Trim from the bucket furthest above its raw quota while preserving >= 1.
        excess_idx = max(
            (i for i in range(3) if counts[i] > 1),
            key=lambda i: counts[i] - raw[i],
        )
        counts[excess_idx] -= 1

    remaining = n - sum(counts)
    if remaining > 0:
        remainders = sorted(
            range(3),
            key=lambda i: (raw[i] - counts[i], -i),
            reverse=True,
        )
        for idx in remainders[:remaining]:
            counts[idx] += 1

    return (counts[0], counts[1], counts[2])


class SuiteLock(StrictModel):
    """Cryptographically sealed 50/30/20 partition lock (``suite.lock.yaml``)."""

    schema_version: Literal["1.0"] = "1.0"
    seed: int = Field(default=42, ge=0)
    quarter_id: str
    dev_search: list[str]
    val_confirm: list[str]
    canary_holdout: list[str]
    ratios: tuple[float, float, float] = DEFAULT_PARTITION_RATIOS
    suite_sha256: str = Field(default="", pattern=r"^$|^sha256:[0-9a-f]{64}$")

    @field_validator("seed", mode="before")
    @classmethod
    def _check_seed_not_bool(cls, value: Any) -> int:
        return _reject_bool_int(value, field_name="seed")

    @field_validator("quarter_id", mode="before")
    @classmethod
    def _check_quarter_id(cls, value: Any) -> str:
        return _validate_non_empty_str(value, field_name="quarter_id")

    @model_validator(mode="after")
    def _validate_partition_invariants(self) -> SuiteLock:
        # Step 1: Validate ratios and non-empty bucket membership.
        self.ratios = _validate_ratios(self.ratios)
        buckets = (
            ("dev_search", self.dev_search),
            ("val_confirm", self.val_confirm),
            ("canary_holdout", self.canary_holdout),
        )
        seen_global: set[str] = set()
        for bucket_name, items in buckets:
            if not items:
                raise ValueError(f"SuiteLock bucket '{bucket_name}' cannot be empty")
            seen_bucket: set[str] = set()
            for task_id in items:
                if not isinstance(task_id, str) or not task_id.strip():
                    raise ValueError(
                        f"SuiteLock bucket '{bucket_name}' contains invalid task_id: {task_id!r}"
                    )
                if task_id in seen_bucket:
                    raise ValueError(
                        f"Duplicate task_id {task_id!r} inside SuiteLock bucket '{bucket_name}'"
                    )
                if task_id in seen_global:
                    raise ValueError(
                        f"Task {task_id!r} appears in multiple SuiteLock buckets (must be disjoint)"
                    )
                seen_bucket.add(task_id)
                seen_global.add(task_id)

        # Step 2: Verify 50/30/20 proportion bounds against Hamilton allocation.
        total = len(seen_global)
        expected = hamilton_partition_counts(total, self.ratios)
        tol = max(1.0, 0.05 * total)
        actual = (len(self.dev_search), len(self.val_confirm), len(self.canary_holdout))
        for (bucket_name, _), act_n, exp_n in zip(buckets, actual, expected, strict=True):
            if abs(act_n - exp_n) > tol:
                raise ValueError(
                    f"SuiteLock bucket '{bucket_name}' size {act_n} deviates from expected "
                    f"50/30/20 allocation {exp_n} (total={total}, tol={tol:.2f})"
                )
        return self

    @property
    def total_tasks(self) -> int:
        """Return total number of locked tasks across all three buckets."""
        return len(self.dev_search) + len(self.val_confirm) + len(self.canary_holdout)

    @property
    def all_task_ids(self) -> set[str]:
        """Return union of task IDs across ``dev_search``, ``val_confirm``, ``canary_holdout``."""
        return set(self.dev_search) | set(self.val_confirm) | set(self.canary_holdout)

    def canonical_payload(self) -> dict[str, Any]:
        """Return canonical JSON-serializable body excluding ``suite_sha256``."""
        data = self.model_dump(mode="json")
        data.pop("suite_sha256", None)
        return data

    def compute_suite_sha256(self) -> str:
        """Compute deterministic RFC 8785 SHA-256 digest of the locked partition."""
        return sha256_canonical(self.canonical_payload())

    def seal(self) -> SuiteLock:
        """Populate and return ``self`` with a verified ``suite_sha256`` digest."""
        self.suite_sha256 = self.compute_suite_sha256()
        return self

    def verify_integrity(self) -> bool:
        """Return True iff ``suite_sha256`` is populated and matches recomputed digest."""
        return bool(self.suite_sha256) and self.suite_sha256 == self.compute_suite_sha256()


def create_suite_lock(
    task_ids: Sequence[str],
    *,
    seed: int = 42,
    quarter_id: str | None = None,
    ratios: tuple[float, float, float] = DEFAULT_PARTITION_RATIOS,
) -> SuiteLock:
    """Create and seal a deterministic 50/30/20 :class:`SuiteLock` over ``task_ids``.

    Args:
        task_ids: Unique task identifiers (minimum 3).
        seed: Deterministic PRNG seed controlling the partition shuffle.
        quarter_id: Quarter identifier (defaults to current UTC quarter).
        ratios: Partition proportions (default ``(0.50, 0.30, 0.20)``).

    Returns:
        Sealed :class:`SuiteLock` instance.

    Raises:
        PartitionConfigError: On invalid seed, fewer than 3 tasks, blank IDs, or duplicates.
    """
    clean_seed = _reject_bool_int(seed, field_name="seed")
    if clean_seed < 0:
        raise PartitionConfigError(f"seed must be >= 0, got {clean_seed!r}")
    if isinstance(task_ids, (str, bytes, bytearray)) or not isinstance(task_ids, Sequence):
        raise PartitionConfigError(
            f"task_ids must be a sequence of strings, got {type(task_ids).__name__}"
        )

    cleaned_ids: list[str] = []
    seen: set[str] = set()
    for idx, raw_id in enumerate(task_ids):
        clean_id = _validate_non_empty_str(raw_id, field_name=f"task_ids[{idx}]")
        if clean_id in seen:
            raise PartitionConfigError(f"Duplicate task_id in create_suite_lock: {clean_id!r}")
        seen.add(clean_id)
        cleaned_ids.append(clean_id)

    n_dev, n_val, _ = hamilton_partition_counts(len(cleaned_ids), ratios=ratios)
    ordered = sorted(cleaned_ids)
    rng = random.Random(clean_seed)
    rng.shuffle(ordered)

    dev_search = ordered[:n_dev]
    val_confirm = ordered[n_dev : n_dev + n_val]
    canary_holdout = ordered[n_dev + n_val :]
    resolved_quarter = (
        current_quarter_id()
        if quarter_id is None
        else _validate_non_empty_str(quarter_id, field_name="quarter_id")
    )

    try:
        lock = SuiteLock(
            seed=clean_seed,
            quarter_id=resolved_quarter,
            dev_search=dev_search,
            val_confirm=val_confirm,
            canary_holdout=canary_holdout,
            ratios=_validate_ratios(ratios),
        )
    except (ValidationError, ValueError) as exc:
        if isinstance(exc, PartitionConfigError):
            raise
        raise PartitionConfigError(f"Invalid SuiteLock parameters: {exc}") from exc
    return lock.seal()


def save_suite_lock(suite_lock: SuiteLock, output_path: Path) -> Path:
    """Seal and persist a :class:`SuiteLock` to ``suite.lock.yaml``."""
    suite_lock.seal()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dumped = yaml.safe_dump(
        suite_lock.model_dump(mode="json"),
        sort_keys=False,
        allow_unicode=True,
    )
    output_path.write_text(dumped, encoding="utf-8")
    return output_path


def load_suite_lock(path: Path, *, verify: bool = True) -> SuiteLock:
    """Load a ``suite.lock.yaml`` file and verify its SHA-256 cryptographic digest.

    Raises:
        PartitionConfigError: When ``path`` does not exist.
        SuiteLockIntegrityError: On corrupt UTF-8/YAML, schema failure, or SHA-256 mismatch.
    """
    if not path.exists():
        raise PartitionConfigError(f"SuiteLock file not found: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise SuiteLockIntegrityError(
            f"Invalid UTF-8 in SuiteLock file {path}: {exc}"
        ) from exc

    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SuiteLockIntegrityError(
            f"Invalid YAML in SuiteLock file {path}: {exc}"
        ) from exc

    if not isinstance(raw, dict):
        kind = "empty" if raw is None else type(raw).__name__
        raise SuiteLockIntegrityError(
            f"SuiteLock file {path} must contain a YAML mapping, got {kind}"
        )

    try:
        lock = SuiteLock.model_validate(raw)
    except (ValidationError, ValueError) as exc:
        raise SuiteLockIntegrityError(
            f"SuiteLock schema/partition validation failed for {path}: {exc}"
        ) from exc

    if verify and not lock.verify_integrity():
        raise SuiteLockIntegrityError(
            f"SuiteLock integrity check failed for {path}: "
            f"recorded={lock.suite_sha256!r}, computed={lock.compute_suite_sha256()!r}"
        )
    return lock


class HoldoutAuditEntry(StrictModel):
    """Single hash-chained entry in ``.keelci/holdout_audit.jsonl``."""

    schema_version: Literal["1.0"] = "1.0"
    seq: int = Field(ge=0)
    quarter_id: str
    suite_sha256: str = Field(pattern=SHA256_PATTERN)
    control_id: str
    candidate_sha256: str = Field(pattern=SHA256_PATTERN)
    timestamp_utc: str
    passed: bool = True
    prev_hash: str = Field(pattern=SHA256_PATTERN)
    entry_sha256: str = Field(pattern=SHA256_PATTERN)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("seq", mode="before")
    @classmethod
    def _check_seq_not_bool(cls, value: Any) -> int:
        return _reject_bool_int(value, field_name="seq")

    @field_validator("passed", mode="before")
    @classmethod
    def _check_passed_bool(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise HoldoutBudgetError(
                f"HoldoutAuditEntry 'passed' must be bool, got {type(value).__name__}"
            )
        return value

    @field_validator("quarter_id", "control_id", "timestamp_utc", mode="before")
    @classmethod
    def _check_required_strs(cls, value: Any, info: Any) -> str:
        return _validate_non_empty_str(value, field_name=str(info.field_name))

    def canonical_payload(self) -> dict[str, Any]:
        """Return canonical JSON body excluding ``entry_sha256``."""
        data = self.model_dump(mode="json")
        data.pop("entry_sha256", None)
        return data

    def compute_entry_sha256(self) -> str:
        """Compute deterministic RFC 8785 SHA-256 digest of this audit entry."""
        return sha256_canonical(self.canonical_payload())

    def verify_entry(self) -> bool:
        """Return True iff ``entry_sha256`` matches the recomputed canonical digest."""
        return self.entry_sha256 == self.compute_entry_sha256()


class HoldoutAuditLedger:
    """Append-only hash-chained ``.keelci/holdout_audit.jsonl`` budget enforcer.

    Caps ``canary_holdout`` evaluations at ``max_per_quarter = 5`` per ``quarter_id``
    and verifies complete hash-chain integrity on every read and write.
    """

    def __init__(
        self,
        ledger_path: Path = DEFAULT_HOLDOUT_AUDIT_PATH,
        *,
        max_per_quarter: int = DEFAULT_HOLDOUT_MAX_USES,
    ) -> None:
        """Initialize a holdout audit ledger handle.

        Args:
            ledger_path: Path to ``.keelci/holdout_audit.jsonl``.
            max_per_quarter: Maximum permitted holdout evaluations per quarter (default ``5``).
        """
        clean_max = _reject_bool_int(max_per_quarter, field_name="max_per_quarter")
        if clean_max < 1:
            raise PartitionConfigError(
                f"max_per_quarter must be >= 1, got {clean_max!r}"
            )
        self._ledger_path = ledger_path
        self._max_per_quarter = clean_max

    @property
    def ledger_path(self) -> Path:
        """Return path to the JSONL audit ledger file."""
        return self._ledger_path

    @property
    def max_per_quarter(self) -> int:
        """Return the quarterly holdout evaluation cap (default ``5``)."""
        return self._max_per_quarter

    def read_entries(self, *, verify_chain: bool = True) -> list[HoldoutAuditEntry]:
        """Read and optionally hash-chain-verify all entries in the JSONL ledger.

        Raises:
            HoldoutBudgetError: On corrupted JSON, hash-chain break, tampered entry,
                or quarterly cap overflow in the persisted file (Exit 6).
        """
        if not self._ledger_path.exists():
            return []
        try:
            text = self._ledger_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise HoldoutBudgetError(
                f"Invalid UTF-8 in holdout audit ledger {self._ledger_path}: {exc}"
            ) from exc

        if not text:
            return []

        lines = text.splitlines()
        entries: list[HoldoutAuditEntry] = []
        expected_prev = GENESIS_HASH
        quarter_counts: dict[str, int] = {}

        for idx, line in enumerate(lines):
            if not line.strip():
                raise HoldoutBudgetError(
                    f"Empty or whitespace-only line at index {idx} in {self._ledger_path}"
                )
            try:
                raw = json.loads(line, parse_constant=_reject_non_finite_json)
            except json.JSONDecodeError as exc:
                raise HoldoutBudgetError(
                    f"Malformed JSON at line {idx + 1} in {self._ledger_path}: {exc}"
                ) from exc
            if not isinstance(raw, dict):
                raise HoldoutBudgetError(
                    f"Holdout audit line {idx + 1} must be a JSON object, got {type(raw).__name__}"
                )
            try:
                entry = HoldoutAuditEntry.model_validate(raw)
            except (ValidationError, ValueError) as exc:
                raise HoldoutBudgetError(
                    f"Invalid HoldoutAuditEntry at line {idx + 1}: {exc}"
                ) from exc

            if verify_chain:
                if entry.seq != idx:
                    raise HoldoutBudgetError(
                        f"Holdout ledger sequence mismatch at line {idx + 1}: "
                        f"expected seq={idx}, got seq={entry.seq}"
                    )
                if entry.prev_hash != expected_prev:
                    raise HoldoutBudgetError(
                        f"Holdout ledger hash-chain break at seq={idx}: "
                        f"expected prev_hash={expected_prev}, got {entry.prev_hash}"
                    )
                if not entry.verify_entry():
                    raise HoldoutBudgetError(
                        f"Holdout ledger tamper detected at seq={idx}: "
                        f"recorded entry_sha256={entry.entry_sha256}, "
                        f"computed={entry.compute_entry_sha256()}"
                    )
                quarter_counts[entry.quarter_id] = quarter_counts.get(entry.quarter_id, 0) + 1
                if quarter_counts[entry.quarter_id] > self._max_per_quarter:
                    raise HoldoutBudgetError(
                        f"Holdout budget already exceeded in ledger for {entry.quarter_id}: "
                        f"{quarter_counts[entry.quarter_id]} > K_max={self._max_per_quarter}"
                    )
                expected_prev = entry.entry_sha256

            entries.append(entry)

        return entries

    def verify(self) -> list[HoldoutAuditEntry]:
        """Verify full hash-chain integrity and return all entries."""
        return self.read_entries(verify_chain=True)

    def used_in_quarter(self, quarter_id: str | None = None) -> int:
        """Return verified holdout evaluation count for ``quarter_id``."""
        resolved_quarter = current_quarter_id() if quarter_id is None else _validate_non_empty_str(
            quarter_id, field_name="quarter_id"
        )
        entries = self.read_entries(verify_chain=True)
        return sum(1 for entry in entries if entry.quarter_id == resolved_quarter)

    def count_for_quarter(self, quarter_id: str | None = None) -> int:
        """Alias for :meth:`used_in_quarter`."""
        return self.used_in_quarter(quarter_id=quarter_id)

    def remaining_budget(self, quarter_id: str | None = None) -> int:
        """Return remaining quarterly holdout budget (``max(0, K_max - used)``)."""
        used = self.used_in_quarter(quarter_id=quarter_id)
        return max(0, self._max_per_quarter - used)

    def record_evaluation(
        self,
        *,
        control_id: str,
        suite_lock: SuiteLock,
        candidate_sha256: str | None = None,
        quarter_id: str | None = None,
        passed: bool = True,
        timestamp_utc: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> HoldoutAuditEntry:
        """Verify suite & chain, enforce ``K_max``, and append a hash-chained audit entry.

        Args:
            control_id: Identifier of the pruned control under evaluation.
            suite_lock: Sealed :class:`SuiteLock` governing the 50/30/20 partition.
            candidate_sha256: Optional ``sha256:<hex>`` digest of the candidate lock/harness.
            quarter_id: Optional override quarter ID (defaults to ``suite_lock.quarter_id``).
            passed: Whether the canary holdout evaluation passed.
            timestamp_utc: Optional ISO-8601 UTC timestamp string.
            metadata: Optional JSON-serializable metadata dictionary.

        Returns:
            Newly appended :class:`HoldoutAuditEntry`.

        Raises:
            SuiteLockIntegrityError: If ``suite_lock`` fails integrity verification (Exit 6).
            HoldoutBudgetError: If ledger is tampered or quarterly budget exhausted (Exit 6).
        """
        # Step 1: Verify SuiteLock integrity and existing ledger hash chain.
        if not suite_lock.verify_integrity():
            raise SuiteLockIntegrityError(
                "Refusing holdout audit entry: SuiteLock failed SHA-256 integrity verification"
            )
        clean_control = _validate_non_empty_str(control_id, field_name="control_id")
        if not isinstance(passed, bool):
            raise HoldoutBudgetError(
                f"passed must be a boolean, got {type(passed).__name__}"
            )
        resolved_quarter = (
            suite_lock.quarter_id
            if quarter_id is None
            else _validate_non_empty_str(quarter_id, field_name="quarter_id")
        )

        entries = self.read_entries(verify_chain=True)
        used = sum(1 for entry in entries if entry.quarter_id == resolved_quarter)
        if used >= self._max_per_quarter:
            raise HoldoutBudgetError(
                f"Quarterly canary_holdout budget exhausted for {resolved_quarter}: "
                f"used={used} >= K_max={self._max_per_quarter}. "
                "Wait for quarterly suite rotation before running additional holdout evaluations."
            )

        # Step 2: Validate inputs & construct and seal the next hash-chained entry.
        if candidate_sha256 is not None and (
            not isinstance(candidate_sha256, str)
            or not re.fullmatch(SHA256_PATTERN, candidate_sha256)
        ):
            raise PartitionConfigError(
                f"candidate_sha256 must match {SHA256_PATTERN}, got {candidate_sha256!r}"
            )
        if metadata is not None and not isinstance(metadata, Mapping):
            raise PartitionConfigError(
                f"metadata must be a mapping, got {type(metadata).__name__}"
            )
        meta_dict: dict[str, Any] = (
            _validate_finite_metadata(metadata, path="metadata")
            if metadata is not None
            else {}
        )

        seq = len(entries)
        prev_hash = GENESIS_HASH if seq == 0 else entries[-1].entry_sha256
        resolved_cand_sha = (
            candidate_sha256
            if candidate_sha256 is not None
            else sha256_canonical(
                {
                    "control_id": clean_control,
                    "quarter_id": resolved_quarter,
                    "seq": seq,
                    "suite_sha256": suite_lock.suite_sha256,
                }
            )
        )
        resolved_ts = (
            datetime.now(UTC).isoformat().replace("+00:00", "Z")
            if timestamp_utc is None
            else _validate_non_empty_str(timestamp_utc, field_name="timestamp_utc")
        )

        try:
            draft = HoldoutAuditEntry(
                seq=seq,
                quarter_id=resolved_quarter,
                suite_sha256=suite_lock.suite_sha256,
                control_id=clean_control,
                candidate_sha256=resolved_cand_sha,
                timestamp_utc=resolved_ts,
                passed=passed,
                prev_hash=prev_hash,
                entry_sha256=GENESIS_HASH,
                metadata=meta_dict,
            )
        except (ValidationError, ValueError) as exc:
            if isinstance(exc, KeelCIError):
                raise
            raise PartitionConfigError(
                f"Invalid HoldoutAuditEntry fields: {exc}"
            ) from exc
        sealed_entry = draft.model_copy(
            update={"entry_sha256": draft.compute_entry_sha256()}
        )

        # Step 3: Append atomically as one newline-terminated canonical JSON record.
        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
        line = canonical_json_str(sealed_entry.model_dump(mode="json")) + "\n"
        with self._ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
        return sealed_entry
