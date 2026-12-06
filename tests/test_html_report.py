"""Unit and security tests for ``keelci.cli.html_report`` (single-file HTML5/SVG dashboard)."""

from __future__ import annotations

import math
from typing import Any

import pytest

from keelci.cli.html_report import render_html_dashboard
from keelci.cli.reporters import (
    AxisDeltaSummary,
    BlameReportSummary,
    GateReportPayload,
    PruneReportSummary,
    build_gate_report_payload,
)
from keelci.protocols import ExitCode


def _sample_blame() -> BlameReportSummary:
    return BlameReportSummary(
        axes=["M", "H", "E"],
        n_disc=8,
        n_total=20,
        total_delta_disc=-0.50,
        total_delta_suite=-0.20,
        efficiency_error=1e-15,
        phi_disc={
            "M": -0.15,
            "H": -0.10,
            "E": 0.05,
            "M:H": -0.25,
            "M:E": -0.05,
            "H:E": 0.0,
        },
        phi_suite={
            "M": -0.06,
            "H": -0.04,
            "E": 0.02,
            "M:H": -0.10,
            "M:E": -0.02,
            "H:E": 0.0,
        },
        se_disc={"M": 0.03, "H": 0.03, "E": 0.02, "M:H": 0.04, "M:E": 0.02, "H:E": 0.01},
        se_suite={"M": 0.01, "H": 0.01, "E": 0.01, "M:H": 0.02, "M:E": 0.01, "H:E": 0.01},
        clash_flag="INTERACTION_MODEL_X_HARNESS",
        regrade_status="NO_SCORER_DRIFT",
        regrade_ai_spend_usd=0.0,
        regrade_evaluated_tasks=20,
        shifted_tasks=[],
        changepoint_detector="cusum",
        changepoint_triggered=True,
        changepoint_alarm_idx=12,
        changepoint_onset_idx=10,
        changepoint_direction="down",
        changepoint_max_stat=5.42,
    )


def _sample_prune() -> PruneReportSummary:
    return PruneReportSummary(
        control_id="legacy-retry-wrapper",
        mode="mode-b",
        approved=True,
        recommended_exit_code=0,
        delta_dev=0.01,
        delta_val=0.005,
        generalization_gap=0.005,
        max_generalization_gap=0.05,
        cost_save_pct=14.5,
        token_save_pct=18.2,
        ni_margin=0.05,
        ni_lcb=-0.012,
        ni_p_value=0.018,
        gate_1_ni_passed=True,
        gate_2_efficiency_passed=True,
        gate_2_matched_budget_passed=True,
        gate_3_zero_hard_boundary_decay_passed=True,
        gate_4_generalization_gap_passed=True,
        gate_5_dual_anchor_safety_passed=True,
        matched_budget_cand_mean=0.82,
        matched_budget_bare_mean=0.79,
        matched_budget_delta=0.03,
        base_hard_boundary_violations=0,
        cand_hard_boundary_violations=0,
        hard_boundary_decay=0,
        dev_tasks_count=50,
        val_tasks_count=30,
        canary_tasks_count=20,
        quarter_id="2026-Q4",
        holdout_uses_quarter=2,
        holdout_budget_max=5,
        canary_evaluated=True,
        canary_passed=True,
        failure_reasons=[],
    )


def test_html_dashboard_renders_all_four_sections_and_zero_external_deps() -> None:
    """Single-file HTML5/SVG dashboard contains all 4 sections and zero external URLs/scripts."""
    payload = build_gate_report_payload(
        gate_run_id="gate-html-001",
        candidate_run_id="cand-001",
        baseline_run_id="base-001",
        anchor_run_id="anchor-001",
        exit_code=int(ExitCode.DRIFT_DETECTED),
        dual_anchor_mode="vovk-wang",
        has_anchor=True,
        threshold=20.0,
        evaluated_tasks=22,
        total_tasks=50,
        cancelled_tasks=28,
        stopped_early=True,
        stop_pair_idx=22,
        stop_task_id="task_022",
        stop_reason="ONS threshold crossed",
        e_pass_main=23.3,
        e_cost_main=1.4,
        e_crr_main=1.8,
        e_comp_main=25.63,
        e_comp_anchor=21.2,
        final_e_dual=23.415,
        max_e_dual=23.415,
        p_value_bound=0.0427,
        blame=_sample_blame(),
        prune=_sample_prune(),
    )
    traces = [
        {"pair_idx": 1, "e_dual": 1.1, "e_comp_main": 1.2, "e_comp_anchor": 1.0},
        {"pair_idx": 10, "e_dual": 6.4, "e_comp_main": 7.1, "e_comp_anchor": 5.7},
        {"pair_idx": 22, "e_dual": 23.415, "e_comp_main": 25.63, "e_comp_anchor": 21.2},
    ]

    html_doc = render_html_dashboard(payload, traces=traces)

    assert html_doc.startswith("<!DOCTYPE html>")
    assert "<svg" in html_doc
    assert "</svg>" in html_doc
    # Strict zero external dependency / zero JS invariants
    lowered = html_doc.lower()
    assert "<script" not in lowered
    assert "<link" not in lowered
    assert "http://" not in lowered
    assert "https://" not in lowered

    # Section 1: ONS Wealth Curve + threshold + shaded cancelled zone + savings
    assert "1. Dual-Anchor ONS Wealth Curve" in html_doc
    assert "Cancelled Zone (28/50)" in html_doc
    assert "cancelledHatch" in html_doc
    assert "Compute Saved: 56.0%" in html_doc
    assert "Threshold: 20.0" in html_doc

    # Section 2: 6-Axis Health Cards
    assert "2. 6-Axis Behavioral Health Cards" in html_doc
    for axis in (
        "1. Outcome/SemaPLC",
        "2. Process/AgentLens",
        "3. Tool Health",
        "4. Context/Thinking",
        "5. Cost/Efficiency",
        "6. ConstraintRot/Safety",
    ):
        assert axis in html_doc

    # Section 3: Blame Waterfall + $0 regrade + clash + changepoint
    assert "3. Root-Cause Blame Waterfall" in html_doc
    assert "NO_SCORER_DRIFT" in html_doc
    assert "AI Spend: $0.00" in html_doc
    assert "INTERACTION_MODEL_X_HARNESS" in html_doc
    assert "CUSUM" in html_doc
    assert "onset_idx=10" in html_doc

    # Section 4: 3-Bucket Pruner Exam & Holdout Burn-Down Meter
    assert "4. 3-Bucket Pruner Exam" in html_doc
    assert "50% dev_search (50)" in html_doc
    assert "30% val_confirm (30)" in html_doc
    assert "20% canary_holdout (20)" in html_doc
    assert "2 / 5" in html_doc
    assert "Gate 4: Generalization Gap" in html_doc


def test_html_dashboard_empty_traces_fallback_placeholders_and_log_scale() -> None:
    """Empty traces, missing blame/prune, and large e-values (>250) render cleanly."""
    payload = GateReportPayload(
        gate_run_id="gate-empty-traces",
        candidate_run_id="cand-x",
        exit_code=int(ExitCode.OK),
        verdict="OK",
        evaluated_tasks=10,
        total_tasks=10,
        cancelled_tasks=0,
        final_e_dual=450.0,
        max_e_dual=800.0,
        p_value_bound=1.0 / 800.0,
        repro_command="keelci report --gate-run-id gate-empty-traces",
    )
    html_doc = render_html_dashboard(payload, traces=[])
    assert "<polyline" in html_doc
    assert "log10(1 + E)" in html_doc
    assert "No blame attribution attached" in html_doc
    assert "0 / 5 HOLDOUT" in html_doc


def test_html_dashboard_escapes_xss_payloads_and_rejects_non_finite() -> None:
    """XSS strings in all fields are escaped and NaN/Inf/bool traces raise ValueError."""
    xss = '<script>alert("xss")</script>" onclick="evil()'
    blame_xss = BlameReportSummary(
        axes=["M", "H"],
        n_disc=2,
        n_total=2,
        total_delta_disc=-0.2,
        total_delta_suite=-0.2,
        phi_disc={f"M{xss}": -0.2},
        phi_suite={f"M{xss}": -0.2},
        se_disc={f"M{xss}": 0.05},
        se_suite={f"M{xss}": 0.05},
        regrade_status="SCORER_DRIFT",
        shifted_tasks=[f"task_{xss}"],
    )
    prune_xss = PruneReportSummary(
        control_id=f"ctrl_{xss}",
        mode="mode-a",
        approved=False,
        recommended_exit_code=1,
        delta_dev=0.0,
        delta_val=-0.1,
        generalization_gap=0.1,
        max_generalization_gap=0.05,
        cost_save_pct=1.0,
        token_save_pct=1.0,
        ni_margin=0.05,
        ni_lcb=-0.15,
        ni_p_value=0.9,
        gate_1_ni_passed=False,
        gate_2_efficiency_passed=False,
        gate_2_matched_budget_passed=True,
        gate_3_zero_hard_boundary_decay_passed=True,
        gate_4_generalization_gap_passed=False,
        gate_5_dual_anchor_safety_passed=True,
        quarter_id=f"Q_{xss}",
        failure_reasons=[f"reason_{xss}"],
    )
    payload = GateReportPayload(
        gate_run_id=f"gate_{xss}",
        candidate_run_id=f"cand_{xss}",
        baseline_run_id=f"base_{xss}",
        exit_code=int(ExitCode.DRIFT_DETECTED),
        verdict="DRIFT_DETECTED",
        stop_reason=f"stop_{xss}",
        repro_command=f"keelci gate --baseline {xss}",
        axis_deltas=[
            AxisDeltaSummary(
                axis="1. Outcome/SemaPLC",
                status="FAIL",
                baseline_value=xss,
                candidate_value=xss,
                delta_summary=xss,
            )
        ],
        blame=blame_xss,
        prune=prune_xss,
    )

    html_doc = render_html_dashboard(payload)
    assert "<script>" not in html_doc
    assert 'onclick="evil()' not in html_doc
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_doc

    # Non-finite or boolean trace values must fail loudly
    clean_payload = GateReportPayload(
        gate_run_id="gate-clean",
        candidate_run_id="cand-clean",
        exit_code=0,
        verdict="OK",
    )
    bad_traces: list[list[dict[str, Any]]] = [
        [{"pair_idx": 1, "e_dual": float("nan")}],
        [{"pair_idx": 1, "e_dual": math.inf}],
        [{"pair_idx": True, "e_dual": 1.0}],
    ]
    for bad in bad_traces:
        with pytest.raises(ValueError):
            render_html_dashboard(clean_payload, traces=bad)


def test_html_dashboard_normalizes_zero_based_traces_and_anchors_cancelled_zone() -> None:
    """0-based traces shift to 1..k, 1-based stay 1..k, and cancelled zone starts at evaluated."""
    import re

    from keelci.cli.html_report import _normalize_trace_points, _render_ons_wealth_svg

    payload = GateReportPayload(
        gate_run_id="gate-zero-based",
        candidate_run_id="cand-zb",
        exit_code=int(ExitCode.DRIFT_DETECTED),
        verdict="DRIFT_DETECTED",
        evaluated_tasks=3,
        total_tasks=10,
        cancelled_tasks=7,
        compute_savings_pct=70.0,
        stopped_early=True,
        stop_pair_idx=2,
        final_e_dual=24.0,
        max_e_dual=24.0,
        threshold=20.0,
    )

    zero_based = [
        {"pair_idx": 0, "e_dual": 2.0, "e_comp_main": 2.0},
        {"pair_idx": 1, "e_dual": 8.0, "e_comp_main": 8.0},
        {"pair_idx": 2, "e_dual": 24.0, "e_comp_main": 24.0},
    ]
    one_based = [
        {"pair_idx": 1, "e_dual": 2.0, "e_comp_main": 2.0},
        {"pair_idx": 2, "e_dual": 8.0, "e_comp_main": 8.0},
        {"pair_idx": 3, "e_dual": 24.0, "e_comp_main": 24.0},
    ]

    norm_zero = _normalize_trace_points(payload, zero_based)
    norm_one = _normalize_trace_points(payload, one_based)
    assert [pt["pair_idx"] for pt in norm_zero] == [0.0, 1.0, 2.0, 3.0]
    assert norm_zero == norm_one

    html_doc = render_html_dashboard(payload, traces=zero_based)
    # Extract last polyline x-coordinate and cancelled zone rect x-coordinate: they must match!
    poly_match = re.search(r'<polyline[^>]*points="([^"]+)"', html_doc)
    rect_match = re.search(r'<rect x="([0-9.]+)"[^>]*fill="url\(#cancelledHatch\)"', html_doc)
    assert poly_match is not None
    assert rect_match is not None
    last_x = float(poly_match.group(1).strip().split()[-1].split(",")[0])
    cancelled_x = float(rect_match.group(1))
    assert cancelled_x == pytest.approx(last_x, abs=0.2)

    svg_direct = _render_ons_wealth_svg(payload, norm_zero)
    assert f'<rect x="{cancelled_x:.2f}"' in svg_direct
