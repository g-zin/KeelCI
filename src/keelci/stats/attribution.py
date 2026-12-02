"""Exact 2nd-order Shapley-Taylor counterfactual attribution (Sundararajan et al., 2020).

Pure Python 3.12 stdlib implementation with zero ``numpy``, ``scipy``, or ``harbor``
dependencies. Computes exact singleton main effects and 2nd-order pairwise interaction
attributions over changed counterfactual axes ``N_delta <= {M, H, E, S}`` (``n in {1..4}``),
preserving additive efficiency to machine precision (``<= 1e-12``) across both
discordant tasks and full evaluation suites.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field, field_validator

from keelci.manifest.schema import StrictModel
from keelci.protocols import CANONICAL_AXIS_ORDER, AxisCode, KeelCIError

_AXIS_TOKEN_MAP: dict[str, AxisCode] = {
    "M": "M",
    "MODEL": "M",
    "H": "H",
    "HARNESS": "H",
    "E": "E",
    "TOOL_ENV": "E",
    "S": "S",
    "SCORER": "S",
}
_SUBSET_SEPARATORS: tuple[str, ...] = (":", ",", "+", "*", "\u00d7")
_EMPTY_CELL_TOKENS: frozenset[str] = frozenset({"", "()", "{}", "∅"})


class AttributionError(KeelCIError, ValueError):
    """Raised when counterfactual attribution inputs or subset keys are invalid."""


@runtime_checkable
class CounterfactualScheduleProtocol(Protocol):
    """Structural protocol for M1 ``CounterfactualScheduleResult`` interoperability."""

    @property
    def axes(self) -> Sequence[AxisCode]:
        """Ordered canonical axes evaluated in the counterfactual schedule."""
        ...

    @property
    def outcomes_by_task(self) -> Mapping[str, Mapping[str, float]]:
        """Mapping from ``task_id`` to ``{cell_id: reward}`` outcomes."""
        ...

    @property
    def discordant_task_ids(self) -> Sequence[str]:
        """Task IDs whose candidate outcome differs from baseline beyond tolerance."""
        ...

    @property
    def n_disc(self) -> int:
        """Number of discordant tasks."""
        ...

    @property
    def n_total(self) -> int:
        """Total number of tasks in the evaluation suite."""
        ...


def _reject_bool_int(value: Any, *, field_name: str = "integer") -> int:
    """Reject boolean or non-integer values before Pydantic coercion."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise AttributionError(
            f"Field '{field_name}' must be a non-bool integer, got {value!r}"
        )
    return value


def _validate_finite_float(value: Any, *, field_name: str = "value") -> float:
    """Validate a scalar as a finite non-boolean float and normalize ``-0.0``."""
    if isinstance(value, bool):
        raise AttributionError(f"Boolean value is not allowed for float field '{field_name}'")
    if not isinstance(value, (int, float)):
        raise AttributionError(
            f"Expected numeric value for '{field_name}', got {type(value).__name__}"
        )
    try:
        num = float(value)
    except OverflowError as exc:
        raise AttributionError(
            f"Float value for '{field_name}' overflows IEEE-754 range: {value!r}"
        ) from exc
    if not math.isfinite(num):
        raise AttributionError(
            f"Float value for '{field_name}' must be finite, got {value!r}"
        )
    return 0.0 if num == 0.0 else num


def _normalize_axis_token(raw_token: Any) -> AxisCode:
    """Normalize a single axis alias (e.g. ``'MODEL'`` -> ``'M'``)."""
    if not isinstance(raw_token, str):
        raise AttributionError(
            f"Axis token must be a string, got {type(raw_token).__name__}"
        )
    cleaned = raw_token.strip().upper()
    mapped = _AXIS_TOKEN_MAP.get(cleaned)
    if mapped is None:
        raise AttributionError(
            f"Unrecognized counterfactual axis token {raw_token!r}; "
            "expected M/MODEL, H/HARNESS, E/TOOL_ENV, or S/SCORER"
        )
    return mapped


def _normalize_input_axes(axes: Sequence[str]) -> tuple[AxisCode, ...]:
    """Validate 1..4 unique axis tokens, preserving caller positional order for bitmasks."""
    if isinstance(axes, (str, bytes, bytearray)) or not isinstance(axes, Sequence):
        raise AttributionError(
            f"axes must be a sequence of axis codes, got {type(axes).__name__}"
        )
    if not axes:
        raise AttributionError("axes must contain at least 1 axis code")
    if len(axes) > len(CANONICAL_AXIS_ORDER):
        raise AttributionError(
            f"axes cannot contain more than {len(CANONICAL_AXIS_ORDER)} axes, got {len(axes)}"
        )

    normalized: list[AxisCode] = []
    seen: set[AxisCode] = set()
    for raw_ax in axes:
        code = _normalize_axis_token(raw_ax)
        if code in seen:
            raise AttributionError(f"Duplicate counterfactual axis code: {raw_ax!r}")
        seen.add(code)
        normalized.append(code)
    return tuple(normalized)


def _canonical_axis_tuple(axes: Sequence[AxisCode]) -> tuple[AxisCode, ...]:
    """Sort validated unique axis codes into ``CANONICAL_AXIS_ORDER``."""
    present = frozenset(axes)
    return tuple(ax for ax in CANONICAL_AXIS_ORDER if ax in present)


def _strip_matching_enclosure(text: str) -> str:
    """Strip one balanced pair of outer ``(...)`` or ``{...}`` delimiters if present."""
    if len(text) >= 2 and (
        (text[0] == "(" and text[-1] == ")") or (text[0] == "{" and text[-1] == "}")
    ):
        return text[1:-1].strip()
    return text


def _split_delimited_tokens(text: str) -> list[str]:
    """Split a subset token string across supported separators, rejecting empty segments."""
    normalized = text
    for sep in _SUBSET_SEPARATORS:
        if sep != ":":
            normalized = normalized.replace(sep, ":")
    parts = [part.strip() for part in normalized.split(":")]
    if any(part == "" for part in parts):
        raise AttributionError(f"Malformed subset specification with empty token: {text!r}")
    return parts


def canonicalize_cell_key(raw_key: str, axes: Sequence[str]) -> tuple[AxisCode, ...]:
    """Normalize a counterfactual cell key into a canonical ``AxisCode`` tuple.

    Bitstrings (e.g. ``"10"``) are decoded using the positional order of ``axes``
    and re-ordered into :data:`keelci.protocols.CANONICAL_AXIS_ORDER`. Empty
    tokens (``""``, ``"()"``, ``"{}"``, ``"∅"``) map to ``()``. Delimited subsets
    (e.g. ``"M"``, ``"M:H"``, ``"H,M"``, ``"M+H"``, ``"M*H"``, or multiplication-sign
    separated ``"M\\u00d7H"``) are validated against ``axes`` and emitted in canonical order.

    Args:
        raw_key: Raw cell identifier string from a task outcome mapping.
        axes: Sequence of 1 to 4 unique counterfactual axes defining bit positions.

    Returns:
        Sorted tuple of active :data:`AxisCode` members in canonical order.

    Raises:
        AttributionError: If ``axes`` or ``raw_key`` is malformed, references an axis
            outside ``axes``, or contains duplicate axes.
    """
    # Step 1: Validate caller axis ordering and allowed canonical axis set.
    input_axes = _normalize_input_axes(axes)
    allowed = frozenset(input_axes)

    if not isinstance(raw_key, str):
        raise AttributionError(
            f"Cell key must be a string, got {type(raw_key).__name__}"
        )
    trimmed = raw_key.strip()

    # Step 2: Handle empty-subset tokens cleanly.
    if trimmed in _EMPTY_CELL_TOKENS:
        return ()

    # Step 3: Decode positional bitstrings matching len(axes).
    if len(trimmed) == len(input_axes) and all(ch in ("0", "1") for ch in trimmed):
        active = {
            ax for ax, bit in zip(input_axes, trimmed, strict=True) if bit == "1"
        }
        return tuple(ax for ax in CANONICAL_AXIS_ORDER if ax in active)

    # Step 4: Parse delimited subset expressions (optional outer () / {}).
    inner = _strip_matching_enclosure(trimmed)
    if inner in _EMPTY_CELL_TOKENS:
        return ()

    tokens = _split_delimited_tokens(inner)
    seen: set[AxisCode] = set()
    for token in tokens:
        ax = _normalize_axis_token(token)
        if ax not in allowed:
            raise AttributionError(
                f"Cell key {raw_key!r} references axis {ax!r} not in {input_axes!r}"
            )
        if ax in seen:
            raise AttributionError(
                f"Cell key {raw_key!r} contains duplicate axis {ax!r}"
            )
        seen.add(ax)

    return tuple(ax for ax in CANONICAL_AXIS_ORDER if ax in seen)


def canonicalize_subset_key(subset: Sequence[str] | str) -> str:
    """Canonicalize a non-empty axis subset into ``"M"`` or ``"M:H"`` form.

    Accepts sequences (e.g. ``("H", "M")``, ``["MODEL", "HARNESS"]``) and string
    representations (e.g. ``"M"``, ``"M:H"``, ``"H,M"``, ``"M+H"``, ``"M*H"``,
    ``"M\\u00d7H"``, ``"MH"``).

    Args:
        subset: Axis subset as a non-empty sequence of axis tokens or string.

    Returns:
        Canonical colon-joined key ordered by ``CANONICAL_AXIS_ORDER``.

    Raises:
        AttributionError: If ``subset`` is empty, malformed, or contains unknown
            or duplicate axes.
    """
    if isinstance(subset, str):
        trimmed = _strip_matching_enclosure(subset.strip())
        if trimmed in _EMPTY_CELL_TOKENS:
            raise AttributionError(f"Subset key cannot be empty: {subset!r}")

        has_sep = any(sep in trimmed for sep in _SUBSET_SEPARATORS)
        if has_sep:
            tokens = _split_delimited_tokens(trimmed)
        else:
            upper = trimmed.upper()
            if upper in _AXIS_TOKEN_MAP:
                tokens = [upper]
            elif len(upper) >= 2 and all(ch in ("M", "H", "E", "S") for ch in upper):
                tokens = list(upper)
            else:
                raise AttributionError(f"Invalid counterfactual subset key: {subset!r}")
    elif isinstance(subset, Sequence) and not isinstance(subset, (bytes, bytearray)):
        if not subset:
            raise AttributionError("Subset sequence cannot be empty")
        tokens = []
        for item in subset:
            if not isinstance(item, str):
                raise AttributionError(
                    f"Subset axis must be a string, got {type(item).__name__}"
                )
            tokens.append(item)
    else:
        raise AttributionError(
            f"subset must be a string or sequence of strings, got {type(subset).__name__}"
        )

    seen: set[AxisCode] = set()
    for token in tokens:
        ax = _normalize_axis_token(token)
        if ax in seen:
            raise AttributionError(f"Duplicate axis {ax!r} in subset {subset!r}")
        seen.add(ax)

    ordered = tuple(ax for ax in CANONICAL_AXIS_ORDER if ax in seen)
    return ":".join(ordered)


def lookup_phi(phi_map: Mapping[str, float], axes: Sequence[str] | str) -> float:
    """Resolve a singleton or pairwise subset key inside a ``phi`` attribution map.

    Supports flexible caller forms such as ``"M:H"``, ``"M,H"``, ``"M+H"``,
    ``"M*H"``, ``"M\\u00d7H"``, ``"MH"``, ``("H", "M")``, and ``("M",)``.

    Args:
        phi_map: Canonical attribution mapping (e.g. ``result.phi_disc``).
        axes: Subset specification to resolve.

    Returns:
        Finite float attribution value associated with the canonical key.

    Raises:
        AttributionError: If ``axes`` is invalid, missing from ``phi_map``, or
            the stored value is non-finite.
    """
    if not isinstance(phi_map, Mapping):
        raise AttributionError(
            f"phi_map must be a mapping, got {type(phi_map).__name__}"
        )
    key = canonicalize_subset_key(axes)
    if key not in phi_map:
        raise AttributionError(
            f"Attribution key {key!r} (from {axes!r}) not found in mapping keys "
            f"{sorted(phi_map.keys())!r}"
        )
    return _validate_finite_float(phi_map[key], field_name=f"phi_map[{key!r}]")


class ShapleyTaylorResult(StrictModel):
    """Exact 2nd-order Shapley-Taylor attribution summary across discordant and suite scopes."""

    axes: list[AxisCode]
    total_delta_disc: float
    total_delta_suite: float
    efficiency_error: float = Field(ge=0.0)
    phi_disc: dict[str, float]
    phi_suite: dict[str, float]
    se_disc: dict[str, float]
    se_suite: dict[str, float]
    n_disc: int = Field(ge=0)
    n_total: int = Field(ge=0)
    clash_flag: Literal["INTERACTION_MODEL_X_HARNESS"] | None = None

    @field_validator("axes", mode="before")
    @classmethod
    def _check_canonical_axes(cls, value: Any) -> list[AxisCode]:
        normalized = _normalize_input_axes(value)
        return list(_canonical_axis_tuple(normalized))

    @field_validator("n_disc", "n_total", mode="before")
    @classmethod
    def _check_int_counts(cls, value: Any, info: Any) -> int:
        return _reject_bool_int(value, field_name=str(info.field_name))

    @field_validator(
        "total_delta_disc",
        "total_delta_suite",
        "efficiency_error",
        mode="before",
    )
    @classmethod
    def _check_scalar_floats(cls, value: Any, info: Any) -> float:
        field_name = str(info.field_name)
        num = _validate_finite_float(value, field_name=field_name)
        if field_name == "efficiency_error" and num < 0.0:
            raise AttributionError(
                f"efficiency_error must be >= 0.0, got {num!r}"
            )
        return num

    @field_validator("phi_disc", "phi_suite", "se_disc", "se_suite", mode="before")
    @classmethod
    def _check_float_maps(cls, value: Any, info: Any) -> dict[str, float]:
        field_name = str(info.field_name)
        if not isinstance(value, Mapping):
            raise AttributionError(f"Field '{field_name}' must be a mapping")
        cleaned: dict[str, float] = {}
        is_se = field_name.startswith("se_")
        for raw_k, raw_v in value.items():
            if not isinstance(raw_k, str) or not raw_k.strip():
                raise AttributionError(
                    f"Key in '{field_name}' must be a non-empty string, got {raw_k!r}"
                )
            num = _validate_finite_float(raw_v, field_name=f"{field_name}[{raw_k!r}]")
            if is_se and num < 0.0:
                raise AttributionError(
                    f"Standard error '{field_name}[{raw_k!r}]' must be >= 0.0, got {num!r}"
                )
            cleaned[raw_k] = num
        return cleaned

    def lookup_phi(self, axes: Sequence[str] | str, *, suite: bool = False) -> float:
        """Look up a singleton or 2nd-order attribution value by axis subset.

        Args:
            axes: Subset specifier (e.g. ``"M:H"``, ``"H,M"``, ``("M", "H")``, ``"M"``).
            suite: If ``True``, query ``phi_suite``; otherwise query ``phi_disc``.

        Returns:
            Finite float attribution value for the requested subset.
        """
        return lookup_phi(self.phi_suite if suite else self.phi_disc, axes)


def _safe_fsum(terms: Iterable[float], *, context: str) -> float:
    """Compute ``math.fsum`` and raise AttributionError on overflow or non-finite values."""
    try:
        total = math.fsum(terms)
    except OverflowError as exc:
        raise AttributionError(
            f"Shapley-Taylor calculation overflowed IEEE-754 finite range ({context})"
        ) from exc
    if not math.isfinite(total):
        raise AttributionError(
            f"Shapley-Taylor calculation produced non-finite value ({context}): {total!r}"
        )
    return 0.0 if total == 0.0 else total


def _safe_rms_se(
    values: Sequence[float],
    *,
    mean: float,
    n_omitted: int,
    total_n: int,
    context: str,
) -> float:
    """Compute paired standard error via max-abs scaling to avoid ``** 2`` overflow."""
    if total_n <= 1:
        return 0.0
    diffs: list[float] = []
    for val in values:
        diff = val - mean
        if not math.isfinite(diff):
            raise AttributionError(
                f"Shapley-Taylor difference overflowed IEEE-754 finite range ({context})"
            )
        diffs.append(diff)
    scale = max((abs(d) for d in diffs), default=0.0)
    if n_omitted > 0:
        scale = max(scale, abs(mean))
    if scale == 0.0:
        return 0.0
    scaled_ss = _safe_fsum(((d / scale) ** 2 for d in diffs), context=context)
    if n_omitted > 0:
        scaled_ss = _safe_fsum(
            [scaled_ss, float(n_omitted) * ((mean / scale) ** 2)],
            context=context,
        )
    se = scale * math.sqrt(scaled_ss / float(total_n * (total_n - 1)))
    if not math.isfinite(se):
        raise AttributionError(
            f"Shapley-Taylor standard error overflowed IEEE-754 finite range ({context})"
        )
    return 0.0 if se == 0.0 else se


def _canonical_subset_keys(canonical_axes: tuple[AxisCode, ...]) -> list[str]:
    """Return all singleton and pairwise keys in canonical order."""
    keys: list[str] = [ax for ax in canonical_axes]
    for a, b in itertools.combinations(canonical_axes, 2):
        keys.append(f"{a}:{b}")
    return keys


def _compute_task_shapley_taylor(
    cell_values: Mapping[tuple[AxisCode, ...], float],
    canonical_axes: tuple[AxisCode, ...],
) -> dict[str, float]:
    """Compute exact 2nd-order Shapley-Taylor terms for one complete 2^n task."""
    n = len(canonical_axes)
    base_val = cell_values[()]
    phi: dict[str, float] = {}

    # Step 1: Singleton main effects: Phi_{a} = v({a}) - v(empty).
    for ax in canonical_axes:
        phi[ax] = _safe_fsum([cell_values[(ax,)], -base_val], context=f"singleton {ax}")

    # Step 2: 2nd-order interactions (n >= 2) using exact Sundararajan et al. weights.
    if n >= 2:
        weights_by_size = {
            t_size: 2.0 / (n * math.comb(n - 1, t_size))
            for t_size in range(n - 1)
        }
        for ax_a, ax_b in itertools.combinations(canonical_axes, 2):
            others = [ax for ax in canonical_axes if ax not in (ax_a, ax_b)]
            weighted_terms: list[float] = []
            for t_size in range(len(others) + 1):
                weight = weights_by_size[t_size]
                for subset_t in itertools.combinations(others, t_size):
                    t_set = frozenset(subset_t)
                    key_00 = tuple(ax for ax in canonical_axes if ax in t_set)
                    key_10 = tuple(
                        ax for ax in canonical_axes if ax in t_set or ax == ax_a
                    )
                    key_01 = tuple(
                        ax for ax in canonical_axes if ax in t_set or ax == ax_b
                    )
                    key_11 = tuple(
                        ax
                        for ax in canonical_axes
                        if ax in t_set or ax in (ax_a, ax_b)
                    )
                    weighted_terms.extend(
                        [
                            weight * cell_values[key_11],
                            -weight * cell_values[key_10],
                            -weight * cell_values[key_01],
                            weight * cell_values[key_00],
                        ]
                    )
            phi[f"{ax_a}:{ax_b}"] = _safe_fsum(
                weighted_terms, context=f"interaction {ax_a}:{ax_b}"
            )

    return phi


def _build_zero_result(
    *,
    canonical_axes: tuple[AxisCode, ...],
    n_total: int,
) -> ShapleyTaylorResult:
    """Construct a valid zeroed ``ShapleyTaylorResult`` when ``n_disc == 0``."""
    keys = _canonical_subset_keys(canonical_axes)
    zero_map = {k: 0.0 for k in keys}
    return ShapleyTaylorResult(
        axes=list(canonical_axes),
        total_delta_disc=0.0,
        total_delta_suite=0.0,
        efficiency_error=0.0,
        phi_disc=dict(zero_map),
        phi_suite=dict(zero_map),
        se_disc=dict(zero_map),
        se_suite=dict(zero_map),
        n_disc=0,
        n_total=n_total,
        clash_flag=None,
    )


def compute_shapley_taylor(
    cell_outcomes_by_task: Mapping[str, Mapping[str, float]] | CounterfactualScheduleProtocol,
    axes: Sequence[str] | None = None,
    total_tasks: int | None = None,
    *,
    discordant_tol: float = 1e-9,
) -> ShapleyTaylorResult:
    """Compute exact 2nd-order Shapley-Taylor attributions across counterfactual cells.

    Supports both raw ``task_id -> {cell_key: value}`` mappings and M1
    ``CounterfactualScheduleResult`` instances (via
    :class:`CounterfactualScheduleProtocol`), including ``discordant_only=True``
    schedules where concordant tasks contain only baseline/candidate endpoints.

    Args:
        cell_outcomes_by_task: Either a per-task counterfactual cell mapping or a
            :class:`CounterfactualScheduleProtocol` result object.
        axes: Sequence of 1 to 4 changed axis tokens (required when passing a raw
            mapping; optional consistency check when passing a schedule).
        total_tasks: Total evaluation suite task count ``N_total`` (defaults to
            ``schedule.n_total`` or ``len(cell_outcomes_by_task)``).
        discordant_tol: Non-negative threshold separating concordant vs discordant
            tasks (``abs(cand - base) > discordant_tol``).

    Returns:
        :class:`ShapleyTaylorResult` containing discordant and suite-level
        attributions, paired standard errors, exact efficiency error, and
        ``clash_flag`` when applicable.

    Raises:
        AttributionError: If axes, cell keys, task completeness, totals, or
            numeric outcome values are invalid.
    """
    # Step 1: Validate tolerance and unpack mapping vs CounterfactualScheduleProtocol.
    tol = _validate_finite_float(discordant_tol, field_name="discordant_tol")
    if tol < 0.0:
        raise AttributionError(f"discordant_tol must be >= 0.0, got {tol!r}")

    schedule_disc_ids: list[str] | None = None
    if isinstance(cell_outcomes_by_task, CounterfactualScheduleProtocol):
        schedule = cell_outcomes_by_task
        schedule_axes = _normalize_input_axes(schedule.axes)
        if axes is not None:
            caller_axes = _normalize_input_axes(axes)
            if caller_axes != schedule_axes:
                raise AttributionError(
                    f"Provided axes {caller_axes!r} do not match schedule.axes {schedule_axes!r}"
                )
        input_axes = schedule_axes
        outcomes_map = schedule.outcomes_by_task
        sched_n_total = _reject_bool_int(schedule.n_total, field_name="schedule.n_total")
        sched_n_disc = _reject_bool_int(schedule.n_disc, field_name="schedule.n_disc")
        if sched_n_total < 1:
            raise AttributionError(f"schedule.n_total must be >= 1, got {sched_n_total!r}")
        if sched_n_disc < 0 or sched_n_disc > sched_n_total:
            raise AttributionError(
                f"schedule.n_disc={sched_n_disc!r} is inconsistent with "
                f"schedule.n_total={sched_n_total!r}"
            )
        raw_disc_ids = list(schedule.discordant_task_ids)
        if len(raw_disc_ids) != sched_n_disc:
            raise AttributionError(
                f"schedule.n_disc ({sched_n_disc}) does not match "
                f"len(schedule.discordant_task_ids) ({len(raw_disc_ids)})"
            )
        seen_disc: set[str] = set()
        cleaned_disc_ids: list[str] = []
        for raw_tid in raw_disc_ids:
            if not isinstance(raw_tid, str) or not raw_tid.strip():
                raise AttributionError(
                    f"Invalid task ID in schedule.discordant_task_ids: {raw_tid!r}"
                )
            tid = raw_tid.strip()
            if tid in seen_disc:
                raise AttributionError(
                    f"Duplicate task ID in schedule.discordant_task_ids: {tid!r}"
                )
            seen_disc.add(tid)
            cleaned_disc_ids.append(tid)
        schedule_disc_ids = cleaned_disc_ids
        resolved_total = (
            _reject_bool_int(total_tasks, field_name="total_tasks")
            if total_tasks is not None
            else sched_n_total
        )
    else:
        if not isinstance(cell_outcomes_by_task, Mapping):
            raise AttributionError(
                "cell_outcomes_by_task must be a mapping or CounterfactualScheduleProtocol, "
                f"got {type(cell_outcomes_by_task).__name__}"
            )
        if axes is None:
            raise AttributionError(
                "axes must be provided when cell_outcomes_by_task is a mapping"
            )
        input_axes = _normalize_input_axes(axes)
        outcomes_map = cell_outcomes_by_task
        resolved_total = (
            _reject_bool_int(total_tasks, field_name="total_tasks")
            if total_tasks is not None
            else len(outcomes_map)
        )

    canonical_axes = _canonical_axis_tuple(input_axes)
    n_axes = len(canonical_axes)
    expected_full_cells = 1 << n_axes

    if resolved_total < 1:
        raise AttributionError(f"total_tasks must be >= 1, got {resolved_total!r}")
    if resolved_total < len(outcomes_map):
        raise AttributionError(
            f"total_tasks ({resolved_total}) cannot be smaller than number of tasks "
            f"in outcomes_by_task ({len(outcomes_map)})"
        )

    # Step 2: Handle empty outcome mapping cleanly when total_tasks >= 1.
    if not outcomes_map:
        if schedule_disc_ids:
            raise AttributionError(
                "schedule.discordant_task_ids is non-empty while outcomes_by_task is empty"
            )
        return _build_zero_result(canonical_axes=canonical_axes, n_total=resolved_total)

    # Step 3: Validate and canonicalize every task's cell outcomes.
    base_subset: tuple[AxisCode, ...] = ()
    cand_subset: tuple[AxisCode, ...] = canonical_axes
    schedule_disc_set = set(schedule_disc_ids) if schedule_disc_ids is not None else set()

    complete_task_ids: list[str] = []
    complete_phi_by_task: dict[str, dict[str, float]] = {}
    complete_delta_by_task: dict[str, float] = {}
    seen_tasks: set[str] = set()

    for raw_tid, raw_cells in outcomes_map.items():
        if not isinstance(raw_tid, str) or not raw_tid.strip():
            raise AttributionError(f"Task ID must be a non-empty string, got {raw_tid!r}")
        tid = raw_tid.strip()
        if tid in seen_tasks:
            raise AttributionError(f"Duplicate task ID in outcomes_by_task: {tid!r}")
        seen_tasks.add(tid)

        if not isinstance(raw_cells, Mapping):
            raise AttributionError(
                f"Cell outcomes for task {tid!r} must be a mapping, "
                f"got {type(raw_cells).__name__}"
            )

        parsed_cells: dict[tuple[AxisCode, ...], float] = {}
        for raw_key, raw_val in raw_cells.items():
            subset_tuple = canonicalize_cell_key(raw_key, input_axes)
            if subset_tuple in parsed_cells:
                raise AttributionError(
                    f"Task {tid!r} has conflicting cell keys resolving to {subset_tuple!r}"
                )
            parsed_cells[subset_tuple] = _validate_finite_float(
                raw_val,
                field_name=f"outcomes[{tid!r}][{raw_key!r}]",
            )

        if len(parsed_cells) == expected_full_cells:
            task_delta = _safe_fsum(
                [parsed_cells[cand_subset], -parsed_cells[base_subset]],
                context=f"task {tid!r} delta",
            )
            complete_task_ids.append(tid)
            complete_delta_by_task[tid] = task_delta
            complete_phi_by_task[tid] = _compute_task_shapley_taylor(
                parsed_cells, canonical_axes
            )
        elif n_axes >= 2 and set(parsed_cells.keys()) == {base_subset, cand_subset}:
            endpoint_diff = abs(parsed_cells[cand_subset] - parsed_cells[base_subset])
            if endpoint_diff > tol or tid in schedule_disc_set:
                raise AttributionError(
                    f"Discordant task {tid!r} is missing intermediate counterfactual cells"
                )
        else:
            raise AttributionError(
                f"Task {tid!r} has incomplete counterfactual cells "
                f"({len(parsed_cells)}/{expected_full_cells})"
            )

    # Step 4: Determine discordant task set and validate against schedule if provided.
    if schedule_disc_ids is not None:
        for tid in schedule_disc_ids:
            if tid not in complete_phi_by_task:
                raise AttributionError(
                    f"Discordant task {tid!r} from schedule is missing from complete tasks"
                )
        disc_task_ids = schedule_disc_ids
    else:
        disc_task_ids = [
            tid for tid in complete_task_ids if abs(complete_delta_by_task[tid]) > tol
        ]

    n_disc = len(disc_task_ids)
    n_eval = len(complete_task_ids)
    if resolved_total < n_disc:
        raise AttributionError(
            f"total_tasks ({resolved_total}) cannot be smaller than n_disc ({n_disc})"
        )

    # Step 5: Aggregate discordant and suite-weighted means and paired SEs.
    keys = _canonical_subset_keys(canonical_axes)
    phi_disc: dict[str, float] = {}
    se_disc: dict[str, float] = {}
    phi_suite: dict[str, float] = {}
    se_suite: dict[str, float] = {}

    if n_disc > 0:
        raw_delta_disc = (
            _safe_fsum(
                (complete_delta_by_task[tid] for tid in disc_task_ids),
                context="total_delta_disc",
            )
            / n_disc
        )
        total_delta_disc = 0.0 if raw_delta_disc == 0.0 else raw_delta_disc
    else:
        total_delta_disc = 0.0

    raw_delta_suite = (
        _safe_fsum(
            (complete_delta_by_task[tid] for tid in complete_task_ids),
            context="total_delta_suite",
        )
        / resolved_total
    )
    total_delta_suite = 0.0 if raw_delta_suite == 0.0 else raw_delta_suite

    n_omitted = resolved_total - n_eval
    for key in keys:
        if n_disc > 0:
            disc_vals = [complete_phi_by_task[tid][key] for tid in disc_task_ids]
            mean_d = _safe_fsum(disc_vals, context=f"phi_disc[{key!r}]") / n_disc
            mean_d = 0.0 if mean_d == 0.0 else mean_d
            se_d = _safe_rms_se(
                disc_vals,
                mean=mean_d,
                n_omitted=0,
                total_n=n_disc,
                context=f"se_disc[{key!r}]",
            )
        else:
            mean_d = 0.0
            se_d = 0.0

        suite_vals = [complete_phi_by_task[tid][key] for tid in complete_task_ids]
        mean_s = _safe_fsum(suite_vals, context=f"phi_suite[{key!r}]") / resolved_total
        mean_s = 0.0 if mean_s == 0.0 else mean_s
        se_s = _safe_rms_se(
            suite_vals,
            mean=mean_s,
            n_omitted=n_omitted,
            total_n=resolved_total,
            context=f"se_suite[{key!r}]",
        )

        phi_disc[key] = mean_d
        se_disc[key] = se_d
        phi_suite[key] = mean_s
        se_suite[key] = se_s

    # Step 6: Compute efficiency error and Model x Harness interaction clash flag.
    err_disc = abs(
        _safe_fsum(phi_disc.values(), context="phi_disc efficiency") - total_delta_disc
    )
    err_suite = abs(
        _safe_fsum(phi_suite.values(), context="phi_suite efficiency") - total_delta_suite
    )
    efficiency_error = max(err_disc, err_suite)
    if not math.isfinite(efficiency_error):
        raise AttributionError("efficiency_error overflowed IEEE-754 finite range")
    efficiency_error = 0.0 if efficiency_error == 0.0 else efficiency_error

    clash_flag: Literal["INTERACTION_MODEL_X_HARNESS"] | None = None
    if (
        "M" in canonical_axes
        and "H" in canonical_axes
        and n_disc >= 1
        and phi_disc["M:H"] < -2.0 * se_disc["M:H"]
    ):
        clash_flag = "INTERACTION_MODEL_X_HARNESS"

    return ShapleyTaylorResult(
        axes=list(canonical_axes),
        total_delta_disc=total_delta_disc,
        total_delta_suite=total_delta_suite,
        efficiency_error=efficiency_error,
        phi_disc=phi_disc,
        phi_suite=phi_suite,
        se_disc=se_disc,
        se_suite=se_suite,
        n_disc=n_disc,
        n_total=resolved_total,
        clash_flag=clash_flag,
    )


def compute_shapley_taylor_from_schedule(
    schedule: CounterfactualScheduleProtocol,
    *,
    discordant_tol: float = 1e-9,
) -> ShapleyTaylorResult:
    """Compute exact 2nd-order Shapley-Taylor attribution directly from an M1 schedule.

    Args:
        schedule: M1 ``CounterfactualScheduleResult`` (or compatible protocol object).
        discordant_tol: Non-negative tolerance used when validating concordant endpoints.

    Returns:
        :class:`ShapleyTaylorResult` for the schedule.
    """
    if not isinstance(schedule, CounterfactualScheduleProtocol):
        raise AttributionError(
            "schedule must satisfy CounterfactualScheduleProtocol, "
            f"got {type(schedule).__name__}"
        )
    return compute_shapley_taylor(schedule, discordant_tol=discordant_tol)


__all__ = [
    "AttributionError",
    "CounterfactualScheduleProtocol",
    "ShapleyTaylorResult",
    "canonicalize_cell_key",
    "canonicalize_subset_key",
    "compute_shapley_taylor",
    "compute_shapley_taylor_from_schedule",
    "lookup_phi",
]
