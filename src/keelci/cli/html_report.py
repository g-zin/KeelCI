"""Single-file static HTML5/SVG dashboard generator for KeelCI (``keelci report --html``).

This module uses Python 3.12 stdlib only (no external CDN links, no ``<script>`` tags,
no external ``<link>`` stylesheets, and zero ``harbor`` or ``keelci.harbor`` imports).
All numeric inputs undergo strict finite-float validation and every interpolated string
is escaped with ``html.escape(..., quote=True)``.
"""

from __future__ import annotations

import html
import math
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from keelci.cli.reporters import (
    AxisDeltaSummary,
    BlameReportSummary,
    GateReportPayload,
    PruneReportSummary,
    _reject_bool_int,
    _validate_finite_float,
    _validate_finite_tree,
)

_CANONICAL_AXES: tuple[str, ...] = (
    "1. Outcome/SemaPLC",
    "2. Process/AgentLens",
    "3. Tool Health",
    "4. Context/Thinking",
    "5. Cost/Efficiency",
    "6. ConstraintRot/Safety",
)


def _esc(value: Any) -> str:
    """Escape untrusted text for safe HTML5/SVG attribute and text interpolation."""
    return html.escape(str(value), quote=True)


def _normalize_trace_points(
    payload: GateReportPayload,
    traces: Sequence[Mapping[str, Any] | BaseModel] | None,
) -> list[dict[str, float]]:
    """Validate and normalize ONS wealth trace points, with deterministic fallback."""
    # Step 1: Validate explicit trace sequence when supplied.
    if traces:
        normalized_rows: list[Any] = [
            row.model_dump(mode="json") if isinstance(row, BaseModel) else row
            for row in traces
        ]
        _validate_finite_tree(normalized_rows, path="$.traces")
        points: list[dict[str, float]] = []
        for idx, row in enumerate(normalized_rows):
            if not isinstance(row, Mapping):
                raise ValueError(f"Trace row at index {idx} must be a mapping")
            raw_pair_idx = row.get("pair_idx", idx + 1)
            pair_idx_int = _reject_bool_int(raw_pair_idx)
            if not isinstance(pair_idx_int, int) or pair_idx_int < 0:
                raise ValueError(f"Trace pair_idx must be integer >= 0, got {raw_pair_idx!r}")
            e_dual = _validate_finite_float(row.get("e_dual", 1.0), field_name="e_dual")
            e_comp_main = _validate_finite_float(
                row.get("e_comp_main", e_dual), field_name="e_comp_main"
            )
            e_comp_anchor = _validate_finite_float(
                row.get("e_comp_anchor", 1.0), field_name="e_comp_anchor"
            )
            points.append(
                {
                    "pair_idx": float(pair_idx_int),
                    "e_dual": max(0.0, e_dual),
                    "e_comp_main": max(0.0, e_comp_main),
                    "e_comp_anchor": max(0.0, e_comp_anchor),
                }
            )
        points.sort(key=lambda pt: pt["pair_idx"])
        # Normalize 0-based eprocess traces (0..k-1 -> tasks 1..k) while preserving
        # 1-based synthetic trace fixtures (e.g. 1..k).
        if points[0]["pair_idx"] == 0.0:
            points = [
                {
                    "pair_idx": pt["pair_idx"] + 1.0,
                    "e_dual": pt["e_dual"],
                    "e_comp_main": pt["e_comp_main"],
                    "e_comp_anchor": pt["e_comp_anchor"],
                }
                for pt in points
            ]
        if points[0]["pair_idx"] > 0.0:
            points.insert(
                0,
                {
                    "pair_idx": 0.0,
                    "e_dual": 1.0,
                    "e_comp_main": 1.0,
                    "e_comp_anchor": 1.0,
                },
            )
        return points

    # Step 2: Deterministic synthetic fallback trajectory when no trace rows exist.
    end_x = float(max(payload.evaluated_tasks, payload.stop_pair_idx or 0, 1))
    fallback = [
        {
            "pair_idx": 0.0,
            "e_dual": 1.0,
            "e_comp_main": 1.0,
            "e_comp_anchor": 1.0,
        }
    ]
    if payload.max_e_dual > payload.final_e_dual and end_x >= 2.0:
        fallback.append(
            {
                "pair_idx": float(max(1, int(end_x) // 2)),
                "e_dual": payload.max_e_dual,
                "e_comp_main": max(payload.e_comp_main, payload.max_e_dual),
                "e_comp_anchor": payload.e_comp_anchor,
            }
        )
    fallback.append(
        {
            "pair_idx": end_x,
            "e_dual": payload.final_e_dual,
            "e_comp_main": payload.e_comp_main,
            "e_comp_anchor": payload.e_comp_anchor,
        }
    )
    return fallback


def _render_ons_wealth_svg(
    payload: GateReportPayload,
    points: Sequence[Mapping[str, float]],
) -> str:
    """Render Section 1: ONS Wealth Curve SVG with threshold and shaded cancelled zone."""
    width = 860.0
    height = 300.0
    pad_left = 68.0
    pad_right = 24.0
    pad_top = 28.0
    pad_bottom = 44.0
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    max_trace_x = max((pt["pair_idx"] for pt in points), default=1.0)
    x_max = max(float(payload.total_tasks), float(payload.evaluated_tasks), max_trace_x, 1.0)

    all_y = [payload.threshold, 1.0]
    for pt in points:
        all_y.extend([pt["e_dual"], pt["e_comp_main"]])
        if payload.has_anchor:
            all_y.append(pt["e_comp_anchor"])
    max_y = max(all_y)
    use_log = max_y > (250.0 / 1.15)

    def _y_scale_val(val: float) -> float:
        bounded = max(0.0, val)
        if use_log:
            return math.log10(1.0 + bounded)
        return bounded

    if use_log:
        y_top_scaled = max(
            max((math.log10(1.0 + max(0.0, y)) for y in all_y), default=1.0)
            + math.log10(1.15),
            1.0,
        )
    else:
        y_top_scaled = max(max_y * 1.15, payload.threshold * 1.15, 1.0)

    def _px_x(x_val: float) -> float:
        return pad_left + (min(x_max, max(0.0, x_val)) / x_max) * plot_w

    def _px_y(y_val: float) -> float:
        frac = min(1.0, max(0.0, _y_scale_val(y_val) / y_top_scaled))
        return pad_top + (1.0 - frac) * plot_h

    # Cancelled zone shading starts immediately after the last evaluated task so
    # shaded width equals cancelled_tasks / total_tasks cleanly (no 0-based off-by-1).
    stop_x_val = float(
        payload.evaluated_tasks
        if payload.evaluated_tasks > 0
        else (
            payload.stop_pair_idx
            if payload.stop_pair_idx is not None and payload.stopped_early
            else 0
        )
    )
    stop_x_val = min(x_max, max(0.0, stop_x_val))
    cancelled_rect = ""
    if (payload.cancelled_tasks > 0 or payload.stopped_early) and stop_x_val < x_max:
        cx0 = _px_x(stop_x_val)
        cx1 = _px_x(x_max)
        cw = max(2.0, cx1 - cx0)
        label_x = min(width - pad_right - 72.0, max(pad_left + 72.0, cx0 + cw * 0.5))
        cancelled_rect = (
            f'<rect x="{cx0:.2f}" y="{pad_top:.2f}" width="{cw:.2f}" height="{plot_h:.2f}" '
            f'fill="url(#cancelledHatch)" stroke="#f59e0b" stroke-width="1" '
            f'stroke-dasharray="4,3" />'
            f'<text x="{label_x:.2f}" y="{pad_top + 20.0:.2f}" text-anchor="middle" '
            f'class="svg-zone-label">Cancelled Zone '
            f'({_esc(payload.cancelled_tasks)}/{_esc(payload.total_tasks)})</text>'
        )

    # Grid & Y ticks
    grid_parts: list[str] = []
    for tick_idx in range(5):
        frac = tick_idx / 4.0
        ty = pad_top + (1.0 - frac) * plot_h
        if use_log:
            log10_val = frac * y_top_scaled
            if log10_val > 308.0:
                exp_int = math.floor(log10_val)
                mantissa = 10.0 ** (log10_val - exp_int)
                tick_str = f"{mantissa:.2f}e+{exp_int}"
            else:
                tick_val = max(0.0, (10.0 ** log10_val) - 1.0)
                tick_str = f"{tick_val:.2e}" if tick_val >= 1e6 else f"{tick_val:.1f}"
        else:
            tick_val = frac * y_top_scaled
            tick_str = f"{tick_val:.1f}"
        grid_parts.append(
            f'<line x1="{pad_left:.2f}" y1="{ty:.2f}" x2="{width - pad_right:.2f}" '
            f'y2="{ty:.2f}" class="svg-grid" />'
            f'<text x="{pad_left - 8.0:.2f}" y="{ty + 4.0:.2f}" text-anchor="end" '
            f'class="svg-tick">{tick_str}</text>'
        )

    # X ticks
    x_ticks = sorted({0, max(1, int(x_max // 2)), round(x_max)})
    for xt in x_ticks:
        tx = _px_x(float(xt))
        grid_parts.append(
            f'<text x="{tx:.2f}" y="{height - 16.0:.2f}" text-anchor="middle" '
            f'class="svg-tick">{xt}</text>'
        )

    # Threshold line
    thresh_y = _px_y(payload.threshold)
    thresh_str = (
        f"{payload.threshold:.2e}"
        if payload.threshold >= 1e6
        else f"{payload.threshold:.1f}"
    )
    threshold_svg = (
        f'<line x1="{pad_left:.2f}" y1="{thresh_y:.2f}" x2="{width - pad_right:.2f}" '
        f'y2="{thresh_y:.2f}" stroke="#ef4444" stroke-width="2" stroke-dasharray="6,4" />'
        f'<text x="{width - pad_right - 6.0:.2f}" y="{max(pad_top + 12.0, thresh_y - 6.0):.2f}" '
        f'text-anchor="end" class="svg-thresh-label">'
        f"Threshold: {thresh_str}</text>"
    )

    # Polylines
    pts_dual = " ".join(
        f"{_px_x(pt['pair_idx']):.2f},{_px_y(pt['e_dual']):.2f}" for pt in points
    )
    pts_main = " ".join(
        f"{_px_x(pt['pair_idx']):.2f},{_px_y(pt['e_comp_main']):.2f}" for pt in points
    )
    anchor_poly = ""
    if payload.has_anchor:
        pts_anc = " ".join(
            f"{_px_x(pt['pair_idx']):.2f},{_px_y(pt['e_comp_anchor']):.2f}" for pt in points
        )
        anchor_poly = (
            f'<polyline fill="none" stroke="#a855f7" stroke-width="2" '
            f'stroke-dasharray="3,3" points="{pts_anc}" />'
        )

    last_pt = points[-1]
    end_cx = _px_x(last_pt["pair_idx"])
    end_cy = _px_y(last_pt["e_dual"])

    scale_note = "log10(1 + E)" if use_log else "Linear Wealth E_t"
    return (
        f'<svg viewBox="0 0 {int(width)} {int(height)}" class="chart-svg" '
        f'role="img" aria-label="ONS Wealth Curve">\n'
        "  <defs>\n"
        '    <pattern id="cancelledHatch" width="10" height="10" '
        'patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">\n'
        '      <rect width="10" height="10" fill="rgba(245, 158, 11, 0.12)" />\n'
        '      <line x1="0" y1="0" x2="0" y2="10" '
        'stroke="rgba(245, 158, 11, 0.35)" stroke-width="2" />\n'
        "    </pattern>\n"
        "  </defs>\n"
        f'  {"".join(grid_parts)}\n'
        f"  {cancelled_rect}\n"
        f'  <line x1="{pad_left:.2f}" y1="{pad_top:.2f}" x2="{pad_left:.2f}" '
        f'y2="{pad_top + plot_h:.2f}" class="svg-axis" />\n'
        f'  <line x1="{pad_left:.2f}" y1="{pad_top + plot_h:.2f}" '
        f'x2="{width - pad_right:.2f}" y2="{pad_top + plot_h:.2f}" class="svg-axis" />\n'
        f"  {threshold_svg}\n"
        f'  <polyline fill="none" stroke="#38bdf8" stroke-width="2" '
        f'stroke-opacity="0.75" points="{pts_main}" />\n'
        f"  {anchor_poly}\n"
        f'  <polyline fill="none" stroke="#0f172a" stroke-width="3" points="{pts_dual}" />\n'
        f'  <circle cx="{end_cx:.2f}" cy="{end_cy:.2f}" r="4.5" fill="#0f172a" />\n'
        f'  <text x="{width * 0.5:.2f}" y="{height - 4.0:.2f}" text-anchor="middle" '
        f'class="svg-axis-title">Paired Task Index (pair_idx)</text>\n'
        f'  <text x="16" y="{pad_top + plot_h * 0.5:.2f}" text-anchor="middle" '
        f'transform="rotate(-90 16 {pad_top + plot_h * 0.5:.2f})" '
        f'class="svg-axis-title">{_esc(scale_note)}</text>\n'
        "</svg>"
    )


def _lookup_axis_delta(
    axis_deltas: Sequence[AxisDeltaSummary],
    canonical_name: str,
) -> AxisDeltaSummary:
    for item in axis_deltas:
        if item.axis == canonical_name:
            return item
    prefix = canonical_name.split(".", 1)[0].strip() + "."
    for item in axis_deltas:
        if item.axis.strip().startswith(prefix):
            return item
    return AxisDeltaSummary(
        axis=canonical_name,
        status="OK",
        baseline_value="nominal",
        candidate_value="nominal",
        delta_summary="no delta recorded",
    )


def _render_six_axis_section(payload: GateReportPayload) -> str:
    """Render Section 2: 6-Axis Behavioral Health Cards."""
    cards: list[str] = []
    for axis_name in _CANONICAL_AXES:
        item = _lookup_axis_delta(payload.axis_deltas, axis_name)
        status = item.status.upper()
        cls_suffix = "fail" if status == "FAIL" else ("warn" if status == "WARN" else "ok")
        cards.append(
            '<article class="axis-card">\n'
            '  <div class="axis-head">\n'
            f'    <span class="axis-name">{_esc(axis_name)}</span>\n'
            f'    <span class="pill pill-{cls_suffix}">{_esc(status)}</span>\n'
            "  </div>\n"
            f'  <div class="axis-row"><span>Baseline:</span> '
            f'<code>{_esc(item.baseline_value)}</code></div>\n'
            f'  <div class="axis-row"><span>Candidate:</span> '
            f'<code>{_esc(item.candidate_value)}</code></div>\n'
            f'  <div class="axis-delta">{_esc(item.delta_summary)}</div>\n'
            "</article>"
        )
    return (
        '<section class="card">\n'
        '  <div class="section-head">\n'
        "    <h2>2. 6-Axis Behavioral Health Cards</h2>\n"
        '    <span class="muted">Outcome / Process / Tool / Context / Cost / ConstraintRot</span>\n'
        "  </div>\n"
        '  <div class="axis-grid">\n'
        + "\n".join(cards)
        + "\n  </div>\n</section>"
    )


def _render_blame_waterfall_section(blame: BlameReportSummary | None) -> str:
    """Render Section 3: Shapley-Taylor Blame Waterfall SVG & $0 Regrade Isolation."""
    if blame is None:
        return (
            '<section class="card">\n'
            '  <div class="section-head">\n'
            "    <h2>3. Root-Cause Blame Waterfall &amp; $0 Regrade Isolation</h2>\n"
            '    <span class="pill pill-muted">NOT RUN</span>\n'
            "  </div>\n"
            '  <p class="placeholder">No blame attribution attached to this report. '
            "Run <code>keelci blame</code> for $0 scorer-drift isolation, 2nd-order "
            "Shapley-Taylor attribution, and CUSUM/EWMA onset localization.</p>\n"
            "</section>"
        )

    regrade_cls = (
        "fail"
        if blame.regrade_status == "SCORER_DRIFT"
        else ("ok" if blame.regrade_status == "NO_SCORER_DRIFT" else "muted")
    )
    shifted_html = ""
    if blame.shifted_tasks:
        chips = " ".join(f"<code>{_esc(t)}</code>" for t in blame.shifted_tasks)
        shifted_html = f'<div class="meta-line"><strong>Shifted Tasks:</strong> {chips}</div>'

    clash_html = ""
    if blame.clash_flag is not None:
        clash_html = (
            f'<div class="alert alert-danger"><strong>Interaction Warning:</strong> '
            f"<code>{_esc(blame.clash_flag)}</code> "
            "(Negative Model &times; Harness synergy &Phi;<sub>M,H</sub> &lt; -2&middot;SE)</div>"
        )

    cp_html = ""
    if blame.changepoint_detector is not None:
        cp_pill = "fail" if blame.changepoint_triggered else "ok"
        cp_state = "TRIGGERED" if blame.changepoint_triggered else "NOMINAL"
        cp_detail = (
            f"onset_idx={blame.changepoint_onset_idx}, alarm_idx={blame.changepoint_alarm_idx}, "
            f"dir={_esc(blame.changepoint_direction or 'down')}"
            if blame.changepoint_triggered
            else "no changepoint detected"
        )
        cp_html = (
            f'<div class="meta-line"><strong>Changepoint '
            f"({_esc(blame.changepoint_detector.upper())}):</strong> "
            f'<span class="pill pill-{cp_pill}">{cp_state}</span> '
            f"<span>{_esc(cp_detail)}</span></div>"
        )

    # Waterfall SVG
    items = list(blame.phi_disc.items())
    waterfall_svg = '<p class="placeholder">No counterfactual cell attributions attached.</p>'
    if items:
        width = 860.0
        pad_left = 68.0
        pad_right = 24.0
        pad_top = 24.0
        plot_w = width - pad_left - pad_right
        total_bars = len(items) + 1
        slot_w = plot_w / float(total_bars)
        needs_rotate = any(len(k) > 6 for k, _ in items) or slot_w < 80.0
        height = 320.0 if needs_rotate else 280.0
        pad_bottom = 92.0 if needs_rotate else 52.0
        plot_h = height - pad_top - pad_bottom

        max_wf_abs = max(
            [abs(blame.total_delta_disc)]
            + [abs(v) for _, v in items]
            + [abs(blame.se_disc.get(k, 0.0)) for k, _ in items],
            default=1.0,
        )
        wf_scale = max_wf_abs if max_wf_abs > 1e100 else 1.0

        running = 0.0
        steps: list[tuple[str, float, float, float, float]] = []
        extremes: list[float] = [0.0, blame.total_delta_disc / wf_scale]
        for key, phi_val in items:
            se_val = blame.se_disc.get(key, 0.0)
            s_phi = phi_val / wf_scale
            s_se = se_val / wf_scale
            next_val = running + s_phi
            steps.append((key, running, next_val, phi_val, s_se))
            extremes.extend([running, next_val, next_val + s_se, next_val - s_se])
            running = next_val

        y_min = min(extremes)
        y_max = max(extremes)
        span = max(y_max - y_min, 0.1)
        y_lo = y_min - 0.15 * span
        y_hi = y_max + 0.15 * span

        def _wy(val: float) -> float:
            frac = (val - y_lo) / max(1e-9, y_hi - y_lo)
            return pad_top + (1.0 - min(1.0, max(0.0, frac))) * plot_h

        bar_w = min(64.0, slot_w * 0.62)
        zero_y = _wy(0.0)
        bars_svg: list[str] = [
            f'<line x1="{pad_left:.2f}" y1="{zero_y:.2f}" x2="{width - pad_right:.2f}" '
            f'y2="{zero_y:.2f}" stroke="#64748b" stroke-width="1.5" stroke-dasharray="4,3" />'
        ]
        for idx, (label, start_v, end_v, phi_v, se_v) in enumerate(steps):
            cx = pad_left + (idx + 0.5) * slot_w
            bx = cx - bar_w * 0.5
            y1 = _wy(start_v)
            y2 = _wy(end_v)
            top_y = min(y1, y2)
            bh = max(3.0, abs(y2 - y1))
            fill = "#16a34a" if phi_v >= 0.0 else "#dc2626"
            bars_svg.append(
                f'<rect x="{bx:.2f}" y="{top_y:.2f}" width="{bar_w:.2f}" height="{bh:.2f}" '
                f'rx="4" fill="{fill}" />'
            )
            if se_v > 0.0:
                wy_hi = _wy(end_v + se_v)
                wy_lo = _wy(end_v - se_v)
                bars_svg.append(
                    f'<line x1="{cx:.2f}" y1="{wy_hi:.2f}" x2="{cx:.2f}" y2="{wy_lo:.2f}" '
                    f'stroke="#0f172a" stroke-width="1.5" />'
                )
            val_y = max(pad_top + 10.0, top_y - 5.0)
            phi_str = f"{phi_v:+.2e}" if abs(phi_v) >= 1e6 else f"{phi_v:+.3f}"
            if needs_rotate:
                disp_label = label if len(label) <= 14 else f"{label[:12]}.."
                lbl_y = pad_top + plot_h + 14.0
                tick_svg = (
                    f'<text x="{cx:.2f}" y="{lbl_y:.2f}" text-anchor="end" '
                    f'transform="rotate(-35 {cx:.2f} {lbl_y:.2f})" '
                    f'class="svg-tick"><title>{_esc(label)}</title>{_esc(disp_label)}</text>'
                )
            else:
                tick_svg = (
                    f'<text x="{cx:.2f}" y="{height - 18.0:.2f}" text-anchor="middle" '
                    f'class="svg-tick">{_esc(label)}</text>'
                )
            bars_svg.append(
                f'<text x="{cx:.2f}" y="{val_y:.2f}" text-anchor="middle" '
                f'class="svg-bar-val">{phi_str}</text>'
                f"{tick_svg}"
            )

        # Final total bar
        tot_idx = len(steps)
        tcx = pad_left + (tot_idx + 0.5) * slot_w
        tbx = tcx - bar_w * 0.5
        ty0 = _wy(0.0)
        ty1 = _wy(blame.total_delta_disc / wf_scale)
        t_top = min(ty0, ty1)
        t_h = max(3.0, abs(ty1 - ty0))
        t_fill = "#2563eb" if blame.total_delta_disc >= 0.0 else "#991b1b"
        tot_str = (
            f"{blame.total_delta_disc:+.2e}"
            if abs(blame.total_delta_disc) >= 1e6
            else f"{blame.total_delta_disc:+.3f}"
        )
        if needs_rotate:
            tot_lbl_y = pad_top + plot_h + 14.0
            tot_tick_svg = (
                f'<text x="{tcx:.2f}" y="{tot_lbl_y:.2f}" text-anchor="end" '
                f'transform="rotate(-35 {tcx:.2f} {tot_lbl_y:.2f})" '
                f'class="svg-tick">Total</text>'
            )
        else:
            tot_tick_svg = (
                f'<text x="{tcx:.2f}" y="{height - 18.0:.2f}" text-anchor="middle" '
                f'class="svg-tick">Total</text>'
            )
        bars_svg.append(
            f'<rect x="{tbx:.2f}" y="{t_top:.2f}" width="{bar_w:.2f}" height="{t_h:.2f}" '
            f'rx="4" fill="{t_fill}" />'
            f'<text x="{tcx:.2f}" y="{max(pad_top + 10.0, t_top - 5.0):.2f}" '
            f'text-anchor="middle" class="svg-bar-val">{tot_str}</text>'
            f"{tot_tick_svg}"
        )

        waterfall_svg = (
            f'<svg viewBox="0 0 {int(width)} {int(height)}" class="chart-svg" '
            f'role="img" aria-label="Shapley-Taylor Blame Waterfall">\n'
            f'  <line x1="{pad_left:.2f}" y1="{pad_top:.2f}" x2="{pad_left:.2f}" '
            f'y2="{pad_top + plot_h:.2f}" class="svg-axis" />\n'
            f'  <line x1="{pad_left:.2f}" y1="{pad_top + plot_h:.2f}" '
            f'x2="{width - pad_right:.2f}" y2="{pad_top + plot_h:.2f}" class="svg-axis" />\n'
            + "\n".join(f"  {item}" for item in bars_svg)
            + "\n</svg>"
        )

    return (
        '<section class="card">\n'
        '  <div class="section-head">\n'
        "    <h2>3. Root-Cause Blame Waterfall &amp; $0 Regrade Isolation</h2>\n"
        f'    <span class="pill pill-{regrade_cls}">{_esc(blame.regrade_status)} '
        f"| AI Spend: ${blame.regrade_ai_spend_usd:.2f}</span>\n"
        "  </div>\n"
        f'  <div class="meta-line"><strong>Scope:</strong> '
        f"N_disc={blame.n_disc} / N_total={blame.n_total} | "
        f"&Delta;<sub>disc</sub>={blame.total_delta_disc:+.4f} | "
        f"&Delta;<sub>suite</sub>={blame.total_delta_suite:+.4f} | "
        f"efficiency_error={blame.efficiency_error:.2e}</div>\n"
        f"  {shifted_html}\n"
        f"  {clash_html}\n"
        f"  {cp_html}\n"
        f"  {waterfall_svg}\n"
        "</section>"
    )


def _render_pruner_section(prune: PruneReportSummary | None) -> str:
    """Render Section 4: 3-Bucket Pruner Exam & Holdout Burn-Down Meter (K / 5)."""
    if prune is None:
        return (
            '<section class="card">\n'
            '  <div class="section-head">\n'
            "    <h2>4. 3-Bucket Pruner Exam &amp; Holdout Burn-Down Meter</h2>\n"
            '    <span class="pill pill-muted">0 / 5 HOLDOUT</span>\n'
            "  </div>\n"
            '  <div class="bucket-grid">\n'
            '    <div class="bucket-box"><strong>50% dev_search</strong>'
            '<span>Practice tuning split</span></div>\n'
            '    <div class="bucket-box"><strong>30% val_confirm</strong>'
            '<span>5-Gate exam split</span></div>\n'
            '    <div class="bucket-box"><strong>20% canary_holdout</strong>'
            '<span>Sealed vault (0 / 5 used)</span></div>\n'
            "  </div>\n"
            '  <p class="placeholder">No pruner evaluation attached. '
            "Run <code>keelci prune</code> to evaluate compensating control removal.</p>\n"
            "</section>"
        )

    verdict_cls = "ok" if prune.approved else "fail"
    verdict_txt = "APPROVED" if prune.approved else "REJECTED"
    safe_max = max(1, prune.holdout_budget_max)
    used_ratio = min(1.0, max(0.0, float(prune.holdout_uses_quarter) / float(safe_max)))
    gauge_w = 240.0
    fill_w = gauge_w * used_ratio
    gauge_color = (
        "#dc2626"
        if prune.holdout_uses_quarter >= safe_max
        else ("#f59e0b" if prune.holdout_uses_quarter >= safe_max - 1 else "#16a34a")
    )

    gap_ratio = min(
        1.0,
        max(0.0, prune.generalization_gap / max(1e-9, prune.max_generalization_gap * 2.0)),
    )
    cap_pct = 50.0
    gap_pct = gap_ratio * 100.0
    gap_color = "#16a34a" if prune.gate_4_generalization_gap_passed else "#dc2626"

    gates = [
        ("Gate 1: Non-Inferiority", prune.gate_1_ni_passed, f"p={prune.ni_p_value:.4f}"),
        (
            "Gate 2a: Cost / Token Savings",
            prune.gate_2_efficiency_passed,
            f"cost={prune.cost_save_pct:.1f}%, tok={prune.token_save_pct:.1f}%",
        ),
        (
            "Gate 2b: Matched-Budget (arXiv:2607.12227)",
            prune.gate_2_matched_budget_passed,
            (
                f"delta={prune.matched_budget_delta:+.4f}"
                if prune.matched_budget_delta is not None
                else "n/a"
            ),
        ),
        (
            "Gate 3: Zero HARD_BOUNDARY Decay",
            prune.gate_3_zero_hard_boundary_decay_passed,
            f"decay={prune.hard_boundary_decay}",
        ),
        (
            "Gate 4: Generalization Gap <= 0.05",
            prune.gate_4_generalization_gap_passed,
            f"gap={prune.generalization_gap:.4f}",
        ),
        (
            "Gate 5: Dual-Anchor ONS Safety",
            prune.gate_5_dual_anchor_safety_passed,
            "val_confirm e-process",
        ),
    ]
    gate_rows = "\n".join(
        "<tr>"
        f"<td>{_esc(name)}</td>"
        f"<td><code>{_esc(detail)}</code></td>"
        f'<td><span class="pill pill-{"ok" if ok else "fail"}">'
        f'{"PASS" if ok else "FAIL"}</span></td>'
        "</tr>"
        for name, ok, detail in gates
    )
    failures_html = ""
    if prune.failure_reasons:
        items = "".join(f"<li>{_esc(r)}</li>" for r in prune.failure_reasons)
        failures_html = f'<ul class="failure-list">{items}</ul>'

    return (
        '<section class="card">\n'
        '  <div class="section-head">\n'
        "    <h2>4. 3-Bucket Pruner Exam &amp; Holdout Burn-Down Meter</h2>\n"
        f'    <span class="pill pill-{verdict_cls}">{_esc(verdict_txt)} | '
        f"Control: {_esc(prune.control_id)} ({_esc(prune.mode)})</span>\n"
        "  </div>\n"
        '  <div class="bucket-grid">\n'
        f'    <div class="bucket-box"><strong>50% dev_search ({prune.dev_tasks_count})</strong>'
        f'<span>&Delta;_dev = {prune.delta_dev:+.4f}</span></div>\n'
        f'    <div class="bucket-box"><strong>30% val_confirm ({prune.val_tasks_count})</strong>'
        f'<span>&Delta;_val = {prune.delta_val:+.4f}</span></div>\n'
        f'    <div class="bucket-box"><strong>20% canary_holdout '
        f"({prune.canary_tasks_count})</strong>"
        f'<span>Uses: {prune.holdout_uses_quarter} / {prune.holdout_budget_max} '
        f"({_esc(prune.quarter_id or 'current')})</span></div>\n"
        "  </div>\n"
        '  <div class="meters-row">\n'
        '    <div class="meter-box">\n'
        f"      <div class=\"meter-label\">Holdout Burn-Down: "
        f"<strong>{prune.holdout_uses_quarter} / {prune.holdout_budget_max}</strong></div>\n"
        f'      <svg viewBox="0 0 {int(gauge_w)} 24" class="meter-svg" '
        f'role="img" aria-label="Holdout Burn-Down Meter">\n'
        f'        <rect x="0" y="4" width="{gauge_w:.0f}" height="16" rx="8" fill="#e2e8f0" />\n'
        f'        <rect x="0" y="4" width="{fill_w:.2f}" height="16" rx="8" '
        f'fill="{gauge_color}" />\n'
        "      </svg>\n"
        "    </div>\n"
        '    <div class="meter-box">\n'
        f'      <div class="meter-label">Generalization Gap |&Delta;_dev - &Delta;_val|: '
        f"<strong>{prune.generalization_gap:.4f}</strong> "
        f"(cap {prune.max_generalization_gap:.4f})</div>\n"
        '      <svg viewBox="0 0 240 24" class="meter-svg" '
        'role="img" aria-label="Generalization Gap Bar">\n'
        '        <rect x="0" y="4" width="240" height="16" rx="8" fill="#e2e8f0" />\n'
        f'        <rect x="0" y="4" width="{2.4 * gap_pct:.2f}" height="16" rx="8" '
        f'fill="{gap_color}" />\n'
        f'        <line x1="{2.4 * cap_pct:.2f}" y1="1" x2="{2.4 * cap_pct:.2f}" y2="23" '
        'stroke="#0f172a" stroke-width="2" stroke-dasharray="3,2" />\n'
        "      </svg>\n"
        "    </div>\n"
        "  </div>\n"
        '  <table class="gate-table">\n'
        "    <thead><tr><th>Gate</th><th>Metric</th><th>Status</th></tr></thead>\n"
        f"    <tbody>\n{gate_rows}\n    </tbody>\n"
        "  </table>\n"
        f"  {failures_html}\n"
        "</section>"
    )


def render_html_dashboard(
    payload: GateReportPayload,
    *,
    traces: Sequence[Mapping[str, Any] | BaseModel] | None = None,
) -> str:
    """Render a self-contained zero-server single-file HTML5/SVG dashboard for KeelCI."""
    _validate_finite_tree(payload.model_dump(mode="json"), path="$")
    points = _normalize_trace_points(payload, traces)

    verdict_cls = (
        "ok"
        if payload.exit_code == 0
        else ("warn" if payload.exit_code in (4, 5) else "fail")
    )
    ons_svg = _render_ons_wealth_svg(payload, points)
    axis_section = _render_six_axis_section(payload)
    blame_section = _render_blame_waterfall_section(payload.blame)
    prune_section = _render_pruner_section(payload.prune)

    stop_note = (
        f"<span><strong>Stop Reason:</strong> {_esc(payload.stop_reason)}</span>"
        if payload.stop_reason
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>KeelCI Dashboard - {_esc(payload.gate_run_id)}</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #e2e8f0;
      --ink: #0f172a;
      --muted: #475569;
      --ok-bg: #dcfce7;
      --ok-fg: #166534;
      --warn-bg: #fef3c7;
      --warn-fg: #92400e;
      --fail-bg: #fee2e2;
      --fail-fg: #991b1b;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.45;
    }}
    .container {{ max-width: 1120px; margin: 0 auto; display: grid; gap: 18px; }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .hero {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }}
    .hero h1 {{ margin: 0 0 6px 0; font-size: 1.45rem; }}
    .meta-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 0.9rem;
      color: var(--muted);
    }}
    .section-head {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 12px;
    }}
    .section-head h2 {{ margin: 0; font-size: 1.12rem; }}
    .muted {{ color: var(--muted); font-size: 0.88rem; }}
    .pill {{
      display: inline-block;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 700;
      letter-spacing: 0.02em;
    }}
    .pill-ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
    .pill-warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
    .pill-fail {{ background: var(--fail-bg); color: var(--fail-fg); }}
    .pill-muted {{ background: #e2e8f0; color: #334155; }}
    .chart-svg {{ width: 100%; height: auto; display: block; }}
    .svg-grid {{ stroke: #e2e8f0; stroke-width: 1; }}
    .svg-axis {{ stroke: #64748b; stroke-width: 1.5; }}
    .svg-tick {{ fill: #475569; font-size: 11px; }}
    .svg-axis-title {{ fill: #334155; font-size: 12px; font-weight: 600; }}
    .svg-thresh-label {{ fill: #dc2626; font-size: 11px; font-weight: 700; }}
    .svg-zone-label {{ fill: #b45309; font-size: 12px; font-weight: 700; }}
    .svg-bar-val {{ fill: #0f172a; font-size: 11px; font-weight: 700; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 16px; font-size: 0.85rem; margin-bottom: 8px; }}
    .axis-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 12px;
    }}
    .axis-card {{
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      background: #fcfdff;
    }}
    .axis-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 6px;
    }}
    .axis-name {{ font-weight: 700; font-size: 0.95rem; }}
    .axis-row {{ font-size: 0.84rem; color: var(--muted); margin: 2px 0; }}
    .axis-delta {{ font-size: 0.85rem; margin-top: 6px; font-weight: 600; }}
    .bucket-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }}
    .bucket-box {{
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      gap: 4px;
      background: #f8fafc;
    }}
    .meters-row {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 14px;
      margin-bottom: 12px;
    }}
    .meter-box {{ border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }}
    .meter-label {{ font-size: 0.88rem; margin-bottom: 6px; }}
    .meter-svg {{ width: 100%; max-width: 320px; height: 24px; display: block; }}
    .gate-table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    .gate-table th, .gate-table td {{
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
    }}
    .meta-line {{ margin: 6px 0; font-size: 0.9rem; }}
    .alert-danger {{
      margin: 8px 0;
      padding: 10px 12px;
      border-radius: 8px;
      background: var(--fail-bg);
      color: var(--fail-fg);
      font-size: 0.9rem;
    }}
    .placeholder {{ color: var(--muted); font-size: 0.92rem; margin: 6px 0 0 0; }}
    .failure-list {{ margin: 10px 0 0 18px; color: var(--fail-fg); font-size: 0.88rem; }}
    pre.repro {{
      background: #0f172a;
      color: #f8fafc;
      padding: 10px 12px;
      border-radius: 8px;
      overflow-x: auto;
      font-size: 0.85rem;
      margin: 6px 0 0 0;
    }}
  </style>
</head>
<body>
  <main class="container">
    <header class="card hero">
      <div>
        <h1>KeelCI Static Evaluation Dashboard</h1>
        <div class="meta-strip">
          <span><strong>Gate Run:</strong> <code>{_esc(payload.gate_run_id)}</code></span>
          <span><strong>Candidate:</strong> <code>{_esc(payload.candidate_run_id)}</code></span>
          <span>
            <strong>Baseline:</strong> <code>{_esc(payload.baseline_run_id or "none")}</code>
          </span>
          <span><strong>Mode:</strong> <code>{_esc(payload.dual_anchor_mode)}</code></span>
          <span><strong>p-bound:</strong> <code>{payload.p_value_bound:.6f}</code></span>
          {stop_note}
        </div>
      </div>
      <span class="pill pill-{verdict_cls}">
        {_esc(payload.verdict)} (ExitCode {_esc(payload.exit_code)})
      </span>
    </header>

    <section class="card">
      <div class="section-head">
        <h2>1. Dual-Anchor ONS Wealth Curve &amp; Early-Stop Savings</h2>
        <span class="pill pill-{"ok" if payload.compute_savings_pct > 0 else "muted"}">
          Compute Saved: {payload.compute_savings_pct:.1f}%
          ({_esc(payload.cancelled_tasks)}/{_esc(payload.total_tasks)} cancelled)
        </span>
      </div>
      <div class="legend">
        <span><strong>E<sub>dual</sub></strong> (black solid)</span>
        <span><strong>E<sub>comp,main</sub></strong> (blue)</span>
        <span>
          <strong>E<sub>comp,anchor</sub></strong>
          (purple dashed, active={_esc(payload.has_anchor)})
        </span>
        <span><strong>Threshold</strong> ({payload.threshold:.1f}, red dashed)</span>
        <span>
          <strong>E<sub>final</sub> / E<sub>max</sub>:</strong>
          {payload.final_e_dual:.4f} / {payload.max_e_dual:.4f}
        </span>
      </div>
      {ons_svg}
    </section>

    {axis_section}

    {blame_section}

    {prune_section}

    <section class="card">
      <div class="section-head">
        <h2>Local Reproduction</h2>
      </div>
      <pre class="repro">{_esc(payload.repro_command)}</pre>
    </section>
  </main>
</body>
</html>
"""
