"""Unit, M1 integration, validation, and Hypothesis tests for ``keelci.stats.attribution``."""

from __future__ import annotations

import ast
import itertools
import math
import sys
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from keelci.harbor.scheduler import CounterfactualScheduler
from keelci.protocols import CANONICAL_AXIS_ORDER, AxisCode
from keelci.stats import (
    AttributionError,
    CounterfactualScheduleProtocol,
    ShapleyTaylorResult,
    canonicalize_cell_key,
    canonicalize_subset_key,
    compute_shapley_taylor,
    compute_shapley_taylor_from_schedule,
    lookup_phi,
)


def _eval_subset_weights(
    subset_weights: dict[tuple[AxisCode, ...], float],
    axes: tuple[AxisCode, ...],
) -> dict[str, float]:
    """Generate a full 2^n bitstring cell mapping from subset weights."""
    cells: dict[str, float] = {}
    for bits in itertools.product((0, 1), repeat=len(axes)):
        bit_str = "".join(str(b) for b in bits)
        active = tuple(ax for ax, b in zip(axes, bits, strict=True) if b == 1)
        val = 0.0
        for r in range(len(active) + 1):
            for sub in itertools.combinations(active, r):
                val += subset_weights.get(sub, 0.0)
        cells[bit_str] = val
    return cells


def test_attribution_and_stats_init_zero_forbidden_imports() -> None:
    """Ensure ``attribution.py`` and ``stats/__init__.py`` have zero forbidden imports."""
    repo_root = Path(__file__).resolve().parents[1]
    targets = (
        repo_root / "src" / "keelci" / "stats" / "attribution.py",
        repo_root / "src" / "keelci" / "stats" / "__init__.py",
    )
    forbidden = ("harbor", "keelci.harbor", "numpy", "scipy")

    for target in targets:
        tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for mod in forbidden:
                        assert alias.name != mod
                        assert not alias.name.startswith(f"{mod}.")
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                for mod in forbidden:
                    assert node.module != mod
                    assert not node.module.startswith(f"{mod}.")

    assert "harbor" not in sys.modules


def test_sdd_exact_numeric_vector_and_clash_flag() -> None:
    """Verify the authoritative SDD / Guide vector ``-0.091 - 0.045 - 0.182 = -0.318``."""
    outcomes = {
        "task-01": {
            "00": 0.900,
            "10": 0.809,
            "01": 0.855,
            "11": 0.582,
        }
    }
    res = compute_shapley_taylor(outcomes, axes=["M", "H"])

    assert res.axes == ["M", "H"]
    assert res.n_disc == 1
    assert res.n_total == 1
    assert res.total_delta_disc == pytest.approx(-0.318, abs=1e-12)
    assert res.total_delta_suite == pytest.approx(-0.318, abs=1e-12)
    assert res.efficiency_error <= 1e-12

    assert res.phi_disc["M"] == pytest.approx(-0.091, abs=1e-12)
    assert res.phi_disc["H"] == pytest.approx(-0.045, abs=1e-12)
    assert res.phi_disc["M:H"] == pytest.approx(-0.182, abs=1e-12)
    assert res.phi_suite == res.phi_disc
    assert res.se_disc == {"M": 0.0, "H": 0.0, "M:H": 0.0}
    assert res.se_suite == {"M": 0.0, "H": 0.0, "M:H": 0.0}
    assert res.clash_flag == "INTERACTION_MODEL_X_HARNESS"


def test_exact_shapley_taylor_n1_n2_n3_n4_closed_form() -> None:
    """Verify exact closed-form weights for n=1, n=2, n=3, and n=4."""
    # n = 1
    res_1 = compute_shapley_taylor({"t1": {"0": 0.25, "1": 0.75}}, axes=["M"])
    assert res_1.axes == ["M"]
    assert res_1.phi_disc == {"M": 0.5}
    assert res_1.total_delta_disc == 0.5
    assert res_1.efficiency_error <= 1e-12
    assert res_1.clash_flag is None

    # n = 2 with 2 distinct discordant tasks -> check exact paired SE
    res_2 = compute_shapley_taylor(
        {
            "t1": {"00": 0.0, "10": 0.2, "01": 0.1, "11": 0.5},  # phi = (0.2, 0.1, 0.2)
            "t2": {"00": 0.0, "10": 0.6, "01": 0.3, "11": 0.7},  # phi = (0.6, 0.3, -0.2)
        },
        axes=["M", "H"],
    )
    assert res_2.phi_disc["M"] == pytest.approx(0.4, abs=1e-12)
    assert res_2.phi_disc["H"] == pytest.approx(0.2, abs=1e-12)
    assert res_2.phi_disc["M:H"] == pytest.approx(0.0, abs=1e-12)
    assert res_2.se_disc["M"] == pytest.approx(0.2, abs=1e-12)
    assert res_2.se_disc["H"] == pytest.approx(0.1, abs=1e-12)
    assert res_2.se_disc["M:H"] == pytest.approx(0.2, abs=1e-12)
    assert res_2.efficiency_error <= 1e-12
    assert res_2.clash_flag is None

    # n = 3 pure 3-way interaction v(S) = 1 iff S == {M, H, E}
    # Weights: w(0) = 2/3 (Delta=0), w(1) = 1/3 (Delta=1) -> each pair gets 1/3, singletons 0.
    pure_3 = {
        "000": 0.0,
        "100": 0.0,
        "010": 0.0,
        "001": 0.0,
        "110": 0.0,
        "101": 0.0,
        "011": 0.0,
        "111": 1.0,
    }
    res_3 = compute_shapley_taylor({"t1": pure_3}, axes=["M", "H", "E"])
    assert res_3.axes == ["M", "H", "E"]
    assert res_3.phi_disc["M"] == pytest.approx(0.0, abs=1e-12)
    assert res_3.phi_disc["H"] == pytest.approx(0.0, abs=1e-12)
    assert res_3.phi_disc["E"] == pytest.approx(0.0, abs=1e-12)
    assert res_3.phi_disc["M:H"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert res_3.phi_disc["M:E"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert res_3.phi_disc["H:E"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert res_3.total_delta_disc == pytest.approx(1.0, abs=1e-12)
    assert res_3.efficiency_error <= 1e-12

    # n = 4 pure 4-way interaction v(S) = 1 iff S == {M, H, E, S}
    # Weights: w(2) = 1/6 -> each of the 6 pairs gets 1/6, singletons 0.
    pure_4 = _eval_subset_weights({("M", "H", "E", "S"): 1.0}, ("M", "H", "E", "S"))
    res_4 = compute_shapley_taylor({"t1": pure_4}, axes=["M", "H", "E", "S"])
    assert res_4.axes == ["M", "H", "E", "S"]
    for ax in ("M", "H", "E", "S"):
        assert res_4.phi_disc[ax] == pytest.approx(0.0, abs=1e-12)
    for pair in ("M:H", "M:E", "M:S", "H:E", "H:S", "E:S"):
        assert res_4.phi_disc[pair] == pytest.approx(1.0 / 6.0, abs=1e-12)
    assert res_4.total_delta_disc == pytest.approx(1.0, abs=1e-12)
    assert res_4.efficiency_error <= 1e-12


def test_canonicalize_keys_lookup_and_noncanonical_input_order() -> None:
    """Verify bitstring decoding, subset normalization, and flexible ``lookup_phi``."""
    assert canonicalize_cell_key("", ["H", "M"]) == ()
    assert canonicalize_cell_key("()", ["H", "M"]) == ()
    assert canonicalize_cell_key("{}", ["H", "M"]) == ()
    assert canonicalize_cell_key("\u2205", ["H", "M"]) == ()
    assert canonicalize_cell_key("10", ["H", "M"]) == ("H",)
    assert canonicalize_cell_key("01", ["H", "M"]) == ("M",)
    assert canonicalize_cell_key("11", ["HARNESS", "MODEL"]) == ("M", "H")
    assert canonicalize_cell_key("H,M", ["M", "H"]) == ("M", "H")
    assert canonicalize_cell_key("M+H", ["M", "H"]) == ("M", "H")
    assert canonicalize_cell_key("M*H", ["M", "H"]) == ("M", "H")
    assert canonicalize_cell_key("M\u00d7H", ["M", "H"]) == ("M", "H")
    assert canonicalize_cell_key("{TOOL_ENV:SCORER}", ["S", "E"]) == ("E", "S")

    assert canonicalize_subset_key("MODEL") == "M"
    assert canonicalize_subset_key("M:H") == "M:H"
    assert canonicalize_subset_key("H,M") == "M:H"
    assert canonicalize_subset_key("M+H") == "M:H"
    assert canonicalize_subset_key("M*H") == "M:H"
    assert canonicalize_subset_key("M\u00d7H") == "M:H"
    assert canonicalize_subset_key("MH") == "M:H"
    assert canonicalize_subset_key(("H", "M")) == "M:H"
    assert canonicalize_subset_key(["SCORER", "TOOL_ENV"]) == "E:S"

    # Caller supplies axes in reversed order ["H", "M"]: "10" means H=1, M=0!
    res = compute_shapley_taylor(
        {
            "t1": {
                "00": 0.90,
                "10": 0.50,  # H=1, M=0 -> delta_H = -0.40
                "01": 0.80,  # H=0, M=1 -> delta_M = -0.10
                "11": 0.30,  # interaction = 0.30 - 0.50 - 0.80 + 0.90 = -0.10
            }
        },
        axes=["HARNESS", "MODEL"],
    )
    assert res.axes == ["M", "H"]
    assert res.phi_disc["M"] == pytest.approx(-0.10, abs=1e-12)
    assert res.phi_disc["H"] == pytest.approx(-0.40, abs=1e-12)
    assert res.phi_disc["M:H"] == pytest.approx(-0.10, abs=1e-12)

    for variant in ("M:H", "H,M", "M+H", "M*H", "M\u00d7H", "MH", ("H", "M")):
        assert lookup_phi(res.phi_disc, variant) == pytest.approx(-0.10, abs=1e-12)
        assert res.lookup_phi(variant) == pytest.approx(-0.10, abs=1e-12)
        assert res.lookup_phi(variant, suite=True) == pytest.approx(-0.10, abs=1e-12)
    assert res.lookup_phi(("M",)) == pytest.approx(-0.10, abs=1e-12)
    assert res.lookup_phi("HARNESS") == pytest.approx(-0.40, abs=1e-12)


def test_discordant_vs_suite_scaling_n_disc_zero_and_clash_boundaries() -> None:
    """Check 3/10 suite scaling, full-suite SEs, zero-discordant handling, and clash edges."""
    # 1. 3 identical discordant tasks out of 10 total tasks (via endpoint-only concordant tasks).
    outcomes_3_of_10: dict[str, dict[str, float]] = {
        f"disc-{i}": {"00": 1.0, "10": 0.9, "01": 0.8, "11": 0.5}  # phi=( -0.1, -0.2, -0.2 )
        for i in range(3)
    }
    for j in range(7):
        outcomes_3_of_10[f"conc-{j}"] = {"00": 1.0, "11": 1.0}

    res = compute_shapley_taylor(outcomes_3_of_10, axes=["M", "H"])
    assert res.n_disc == 3
    assert res.n_total == 10
    assert res.total_delta_disc == pytest.approx(-0.5, abs=1e-12)
    assert res.total_delta_suite == pytest.approx(-0.15, abs=1e-12)
    assert res.phi_disc["M"] == pytest.approx(-0.1, abs=1e-12)
    assert res.phi_disc["H"] == pytest.approx(-0.2, abs=1e-12)
    assert res.phi_disc["M:H"] == pytest.approx(-0.2, abs=1e-12)
    for k in ("M", "H", "M:H"):
        assert res.phi_suite[k] == pytest.approx(0.3 * res.phi_disc[k], abs=1e-12)
        assert res.se_disc[k] == pytest.approx(0.0, abs=1e-12)
        # Exact full-suite SE: 3 values equal x, 7 values equal 0 -> mean=0.3x,
        # SS = 3*(0.7x)^2 + 7*(-0.3x)^2 = 2.1*x^2, SE = sqrt(2.1*x^2 / (10*9)).
        expected_se = math.sqrt((2.1 * (res.phi_disc[k] ** 2)) / 90.0)
        assert res.se_suite[k] == pytest.approx(expected_se, abs=1e-12)
    assert res.efficiency_error <= 1e-12
    assert res.clash_flag == "INTERACTION_MODEL_X_HARNESS"

    # 2. n_disc == 0 with empty mapping + total_tasks >= 1 and with endpoint-only concordant tasks.
    res_empty = compute_shapley_taylor({}, axes=["M", "H"], total_tasks=5)
    assert res_empty.n_disc == 0
    assert res_empty.n_total == 5
    assert res_empty.total_delta_disc == 0.0
    assert res_empty.total_delta_suite == 0.0
    assert res_empty.efficiency_error == 0.0
    assert res_empty.phi_disc == {"M": 0.0, "H": 0.0, "M:H": 0.0}
    assert res_empty.clash_flag is None

    res_conc = compute_shapley_taylor(
        {"c1": {"00": 1.0, "11": 1.0}, "c2": {"00": 0.0, "11": 0.0}},
        axes=["M", "H"],
    )
    assert res_conc.n_disc == 0
    assert res_conc.n_total == 2
    assert res_conc.clash_flag is None

    # 3. Clash boundary: phi_disc["M:H"] == -2 * se_disc["M:H"] must NOT trigger (strict <).
    # Two tasks with dyadic interactions (-0.75, -0.25) -> mean = -0.5, se = 0.25 -> -2 * se = -0.5.
    res_borderline = compute_shapley_taylor(
        {
            "t1": {"00": 0.0, "10": 0.0, "01": 0.0, "11": -0.75},
            "t2": {"00": 0.0, "10": 0.0, "01": 0.0, "11": -0.25},
        },
        axes=["M", "H"],
    )
    assert res_borderline.phi_disc["M:H"] == pytest.approx(-0.5, abs=1e-12)
    assert res_borderline.se_disc["M:H"] == pytest.approx(0.25, abs=1e-12)
    assert res_borderline.clash_flag is None

    # Positive interaction or missing H -> None.
    res_pos = compute_shapley_taylor(
        {"t1": {"00": 0.0, "10": 0.0, "01": 0.0, "11": 0.4}},
        axes=["M", "H"],
    )
    assert res_pos.clash_flag is None

    res_me = compute_shapley_taylor(
        {"t1": {"00": 1.0, "10": 1.0, "01": 1.0, "11": 0.0}},
        axes=["M", "E"],
    )
    assert res_me.clash_flag is None


def test_m1_counterfactual_scheduler_integration() -> None:
    """Verify seamless interop with M1 ``CounterfactualScheduler`` across all modes."""
    class _StubRunner:
        def run_cell_task(
            self,
            task_id: str,
            cell: Any,
            *,
            baseline_ref: Any = None,
            candidate_ref: Any = None,
        ) -> float:
            del baseline_ref, candidate_ref
            table: dict[str, dict[str, float]] = {
                "t-disc-1": {
                    "000": 0.90,
                    "100": 0.80,
                    "010": 0.85,
                    "001": 0.90,
                    "110": 0.50,
                    "101": 0.80,
                    "011": 0.85,
                    "111": 0.50,
                },
                "t-disc-2": {
                    "000": 1.00,
                    "100": 0.90,
                    "010": 0.90,
                    "001": 1.00,
                    "110": 0.60,
                    "101": 0.90,
                    "011": 0.90,
                    "111": 0.60,
                },
            }
            return table[task_id][cell.cell_id]

    scheduler = CounterfactualScheduler()
    schedule = scheduler.schedule_and_run(
        task_ids=["t-disc-1", "t-disc-2", "t-conc-1", "t-conc-2"],
        cell_runner=_StubRunner(),
        axes=["M", "H", "E"],
        baseline_outcomes={"t-disc-1": 0.90, "t-disc-2": 1.00, "t-conc-1": 1.0, "t-conc-2": 0.0},
        candidate_outcomes={"t-disc-1": 0.50, "t-disc-2": 0.60, "t-conc-1": 1.0, "t-conc-2": 0.0},
        discordant_only=True,
    )
    assert isinstance(schedule, CounterfactualScheduleProtocol)

    res_direct = compute_shapley_taylor(schedule)
    res_helper = compute_shapley_taylor_from_schedule(schedule)
    assert res_direct == res_helper
    assert res_direct.axes == ["M", "H", "E"]
    assert res_direct.n_disc == 2
    assert res_direct.n_total == 4
    assert res_direct.total_delta_disc == pytest.approx(-0.40, abs=1e-12)
    assert res_direct.total_delta_suite == pytest.approx(-0.20, abs=1e-12)
    assert res_direct.efficiency_error <= 1e-12
    assert res_direct.clash_flag == "INTERACTION_MODEL_X_HARNESS"

    # Zero-discordant M1 schedule
    zero_schedule = scheduler.schedule_and_run(
        task_ids=["c1", "c2"],
        cell_runner=_StubRunner(),
        axes=["M", "H"],
        baseline_outcomes={"c1": 1.0, "c2": 0.0},
        candidate_outcomes={"c1": 1.0, "c2": 0.0},
        discordant_only=True,
    )
    zero_res = compute_shapley_taylor_from_schedule(zero_schedule)
    assert zero_res.n_disc == 0
    assert zero_res.n_total == 2
    assert zero_res.total_delta_disc == 0.0
    assert zero_res.clash_flag is None


def test_validation_errors_and_negative_zero_normalization() -> None:
    """Reject malformed keys, bools, non-finite values, extra fields, and normalize -0.0."""
    # -0.0 normalization
    res_zero = compute_shapley_taylor(
        {"t1": {"00": -0.0, "10": -0.0, "01": -0.0, "11": -0.0}},
        axes=["M", "H"],
    )
    assert math.copysign(1.0, res_zero.total_delta_disc) == 1.0
    assert math.copysign(1.0, res_zero.efficiency_error) == 1.0
    for v in res_zero.phi_disc.values():
        assert math.copysign(1.0, v) == 1.0

    # Bad keys in canonicalize_cell_key / canonicalize_subset_key / lookup_phi
    for bad_key in ("010", "X", "M:", ":M", "M:M", "M:MODEL", "MH", "E"):
        with pytest.raises(AttributionError):
            canonicalize_cell_key(bad_key, ["M", "H"])
    for bad_sub in ("", "()", "{}", "MM", "MX", "M:", []):
        with pytest.raises(AttributionError):
            canonicalize_subset_key(bad_sub)
    with pytest.raises(AttributionError):
        lookup_phi({"M": 0.1}, "M:H")

    # Conflicting cell keys in same task ("10" and "M" both map to ("M",))
    with pytest.raises(AttributionError):
        compute_shapley_taylor(
            {"t1": {"00": 0.0, "10": 0.1, "M": 0.1, "01": 0.2, "11": 0.3}},
            axes=["M", "H"],
        )

    # Partial task or discordant endpoint-only task missing intermediate cells
    with pytest.raises(AttributionError):
        compute_shapley_taylor({"t1": {"00": 0.0, "10": 0.5, "11": 1.0}}, axes=["M", "H"])
    with pytest.raises(AttributionError):
        compute_shapley_taylor({"t1": {"00": 0.0, "11": 1.0}}, axes=["M", "H"])

    # Invalid axes / totals / tolerances / bool / non-finite outcomes
    with pytest.raises(AttributionError):
        compute_shapley_taylor({"t1": {"0": 0.0, "1": 1.0}}, axes=[])
    with pytest.raises(AttributionError):
        compute_shapley_taylor({"t1": {"00": 0.0, "11": 1.0}}, axes=["M", "MODEL"])
    with pytest.raises(AttributionError):
        compute_shapley_taylor({"t1": {"0": 0.0, "1": 1.0}}, axes=None)
    with pytest.raises(AttributionError):
        compute_shapley_taylor({}, axes=["M"], total_tasks=0)
    with pytest.raises(AttributionError):
        compute_shapley_taylor({"t1": {"0": 0.0, "1": 1.0}}, axes=["M"], total_tasks=0)
    with pytest.raises(AttributionError):
        compute_shapley_taylor({"t1": {"0": 0.0, "1": 1.0}}, axes=["M"], discordant_tol=-1e-3)

    for bad_val in (True, False, float("nan"), float("inf"), float("-inf"), "0.5"):
        with pytest.raises(AttributionError):
            compute_shapley_taylor({"t1": {"0": 0.0, "1": bad_val}}, axes=["M"])  # type: ignore[dict-item]

    # StrictModel validation on ShapleyTaylorResult
    with pytest.raises(ValidationError):
        ShapleyTaylorResult(
            axes=["M"],
            total_delta_disc=0.0,
            total_delta_suite=0.0,
            efficiency_error=0.0,
            phi_disc={"M": 0.0},
            phi_suite={"M": 0.0},
            se_disc={"M": 0.0},
            se_suite={"M": 0.0},
            n_disc=True,  # type: ignore[arg-type]
            n_total=1,
        )
    with pytest.raises(ValidationError):
        ShapleyTaylorResult(
            axes=["M"],
            total_delta_disc=0.0,
            total_delta_suite=0.0,
            efficiency_error=0.0,
            phi_disc={"M": 0.0},
            phi_suite={"M": 0.0},
            se_disc={"M": -0.1},
            se_suite={"M": 0.0},
            n_disc=0,
            n_total=1,
            extra_field="forbidden",  # type: ignore[call-arg]
        )


@given(
    n_axes=st.integers(min_value=1, max_value=4),
    data=st.data(),
)
@settings(deadline=None)
def test_hypothesis_efficiency_and_non_negative_se(
    n_axes: int,
    data: st.DataObject,
) -> None:
    """Efficiency error <= 1e-12 and non-negative SEs for all n in {1, 2, 3, 4}."""
    axes = list(CANONICAL_AXIS_ORDER[:n_axes])
    bitstrings = [
        "".join(str(b) for b in bits) for bits in itertools.product((0, 1), repeat=n_axes)
    ]
    n_tasks = data.draw(st.integers(min_value=1, max_value=6))
    extra_concordant = data.draw(st.integers(min_value=0, max_value=5))

    outcomes: dict[str, dict[str, float]] = {}
    for t_idx in range(n_tasks):
        vals = data.draw(
            st.lists(
                st.floats(
                    min_value=-100.0,
                    max_value=100.0,
                    allow_nan=False,
                    allow_infinity=False,
                ),
                min_size=len(bitstrings),
                max_size=len(bitstrings),
            )
        )
        outcomes[f"task-{t_idx}"] = dict(zip(bitstrings, vals, strict=True))

    res = compute_shapley_taylor(
        outcomes,
        axes=axes,
        total_tasks=n_tasks + extra_concordant,
    )
    assert res.efficiency_error <= 1e-12
    assert abs(math.fsum(res.phi_disc.values()) - res.total_delta_disc) <= 1e-12
    assert abs(math.fsum(res.phi_suite.values()) - res.total_delta_suite) <= 1e-12
    assert all(se >= 0.0 for se in res.se_disc.values())
    assert all(se >= 0.0 for se in res.se_suite.values())


@given(
    n_axes=st.integers(min_value=2, max_value=4),
    data=st.data(),
)
@settings(deadline=None)
def test_hypothesis_additive_game_zero_interactions(
    n_axes: int,
    data: st.DataObject,
) -> None:
    """Additive games v(S) = c0 + sum_{a in S} w_a yield zero pairwise interactions."""
    axes = CANONICAL_AXIS_ORDER[:n_axes]
    c0 = data.draw(
        st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False)
    )
    weights = {
        ax: data.draw(
            st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False)
        )
        for ax in axes
    }
    subset_weights: dict[tuple[AxisCode, ...], float] = {(): c0}
    for ax in axes:
        subset_weights[(ax,)] = weights[ax]

    cells = _eval_subset_weights(subset_weights, axes)
    res = compute_shapley_taylor({"task-0": cells}, axes=list(axes))
    for ax in axes:
        assert res.phi_suite[ax] == pytest.approx(weights[ax], abs=1e-11)
    for ax_a, ax_b in itertools.combinations(axes, 2):
        assert res.phi_suite[f"{ax_a}:{ax_b}"] == pytest.approx(0.0, abs=1e-11)
    assert res.efficiency_error <= 1e-11


@given(
    perm=st.permutations(["M", "H", "E", "S"]),
    vals=st.lists(
        st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False),
        min_size=16,
        max_size=16,
    ),
)
@settings(deadline=None)
def test_hypothesis_axis_order_invariance(
    perm: list[str],
    vals: list[float],
) -> None:
    """Permuting input axes alongside bitstrings preserves canonical Shapley-Taylor outputs."""
    canonical_cells = {
        "".join(str(b) for b in bits): val
        for bits, val in zip(itertools.product((0, 1), repeat=4), vals, strict=True)
    }
    res_canon = compute_shapley_taylor({"t1": canonical_cells}, axes=list(CANONICAL_AXIS_ORDER))

    # Re-encode canonical subset values into the permuted bitstring order.
    perm_pos = {ax: idx for idx, ax in enumerate(perm)}
    perm_cells: dict[str, float] = {}
    for bits, val in zip(itertools.product((0, 1), repeat=4), vals, strict=True):
        active = {ax for ax, b in zip(CANONICAL_AXIS_ORDER, bits, strict=True) if b == 1}
        perm_bits = ["1" if ax in active else "0" for ax in perm]
        assert len(perm_bits) == len(perm_pos)
        perm_cells["".join(perm_bits)] = val

    res_perm = compute_shapley_taylor({"t1": perm_cells}, axes=perm)
    assert res_perm.axes == res_canon.axes
    assert res_perm.clash_flag == res_canon.clash_flag
    for k in res_canon.phi_disc:
        assert res_perm.phi_disc[k] == pytest.approx(res_canon.phi_disc[k], abs=1e-12)
        assert res_perm.phi_suite[k] == pytest.approx(res_canon.phi_suite[k], abs=1e-12)
