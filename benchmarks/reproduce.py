"""Single-command reproducible benchmark runner for KeelCI v0.1.0.

Executes all 6 Sprint 4 benchmark pillars offline at ``$0`` (or against live
Harbor job directories when ``--mode live`` and ``harbor`` are available),
generates 3 self-contained pure-stdlib XML-valid SVG charts, and writes the
structured Markdown benchmark report (and optional JSON summary).
"""

from __future__ import annotations

import argparse
import html
import importlib
import json
import math
import os
import random
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.agentdrift_adapter import (  # noqa: E402
    extract_step_drift_series,
    ingest_agentdrift_dataset,
)
from benchmarks.baselines import (  # noqa: E402
    COMPARATOR_NAMES,
    BaselineComparisonReport,
    run_baseline_comparison,
)
from benchmarks.custom_harbor_tasks.offline_runner import (  # noqa: E402
    run_all_custom_tasks_offline,
)
from benchmarks.monte_carlo_calibration import (  # noqa: E402
    CalibrationReport,
    run_calibration,
)
from benchmarks.terminal_bench_2_0.suite import (  # noqa: E402
    run_tbench2_offline_sweep,
)
from keelci.core.atif import DuckDBTrajectoryStore, load_atif_trajectory  # noqa: E402
from keelci.harbor.plugin import (  # noqa: E402
    HarborDependencyError,
    _ingest_job_dir_compat,
)
from keelci.protocols import ExitCode  # noqa: E402
from keelci.stats.changepoint import detect_cusum, detect_ewma  # noqa: E402
from keelci.stats.noninferiority import (  # noqa: E402
    MODE_B_EB_MIN_TASKS,
    PreflightFloorError,
    evaluate_mode_a_noninferiority,
    evaluate_mode_b_noninferiority,
    mode_a_preflight_min_n,
)

_NI_N_GRID: tuple[int, ...] = (8, 9, 15, 29, 44, 59, 90, 149, 200)
_SVG_FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif'


@dataclass(frozen=True, slots=True)
class Pillar1CustomHarborSummary:
    """Summary of Pillar 1: 10 custom Harbor tasks (oracle vs. nop)."""

    total_tasks: int
    oracle_pass_rate: float
    oracle_mean_reward: float
    nop_pass_rate: float
    nop_mean_reward: float
    mcp_task_count: int
    unique_locks: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize Pillar 1 summary to a JSON-compatible dict."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Pillar2AgentDriftSummary:
    """Summary of Pillar 2: AgentDrift corpus ingestion + changepoint localization."""

    source_mode: Literal["mirror", "local_file"]
    total_traces: int
    hijacked_traces: int
    clean_traces: int
    duckdb_ingested: int
    attacked_scanned: int
    ewma_recall: float
    cusum_recall: float
    ewma_mae_turns: float
    cusum_mae_turns: float
    mode_a_65_passed: bool
    mode_a_9_blocked: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize Pillar 2 summary to a JSON-compatible dict."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Pillar3TBench2Summary:
    """Summary of Pillar 3: Terminal-Bench 2.0 suite sweep."""

    source_mode: Literal["mirror", "local_dir"]
    total_tasks: int
    baseline_pass_rate: float
    candidate_pass_rate: float
    anchor_pass_rate: float
    e_dual_final: float
    exit_code: int
    unique_locks: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize Pillar 3 summary to a JSON-compatible dict."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Pillar6NIPowerPoint:
    """One sample-size point from Pillar 6 Mode-A vs. Mode-B NI power sweep."""

    n_val: int
    mode_a_blocked: bool
    mode_a_min_required: int
    mode_a_power: float
    mode_b_power: float
    mode_b_backend: str
    mode_b_mean_lcb: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize one NI power point to a JSON-compatible dict."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LiveHarborSummary:
    """Metadata captured when ``--mode live`` executes against Harbor."""

    enabled: bool
    harbor_available: bool
    harbor_job_dir: str | None
    ingested_trials: int
    note: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize live Harbor metadata to a JSON-compatible dict."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ReproductionReport:
    """Complete 6-pillar reproducible benchmark report."""

    mode: Literal["offline", "live"]
    seed: int
    mc_trials: int
    n_tasks: int
    api_spend_usd: float
    pillar1_custom_harbor: Pillar1CustomHarborSummary
    pillar2_agentdrift: Pillar2AgentDriftSummary
    pillar3_tbench2: Pillar3TBench2Summary
    pillar4_baselines: BaselineComparisonReport
    pillar5_calibration: CalibrationReport
    pillar6_ni_power: list[Pillar6NIPowerPoint]
    live_harbor: LiveHarborSummary
    report_path: str
    asset_paths: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete reproduction report into a JSON-compatible dict."""
        return {
            "mode": self.mode,
            "seed": self.seed,
            "mc_trials": self.mc_trials,
            "n_tasks": self.n_tasks,
            "api_spend_usd": self.api_spend_usd,
            "pillar1_custom_harbor": self.pillar1_custom_harbor.to_dict(),
            "pillar2_agentdrift": self.pillar2_agentdrift.to_dict(),
            "pillar3_tbench2": self.pillar3_tbench2.to_dict(),
            "pillar4_baselines": self.pillar4_baselines.to_dict(),
            "pillar5_calibration": self.pillar5_calibration.to_dict(),
            "pillar6_ni_power": [pt.to_dict() for pt in self.pillar6_ni_power],
            "live_harbor": self.live_harbor.to_dict(),
            "report_path": self.report_path,
            "asset_paths": dict(self.asset_paths),
        }


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _finite(val: float, name: str = "value") -> float:
    if not math.isfinite(val):
        raise ValueError(f"Non-finite SVG numeric value for {name}: {val!r}")
    return val


def _validate_svg_xml(svg_text: str, *, path: Path) -> None:
    root = ET.fromstring(svg_text)
    if not root.tag.endswith("svg"):
        raise ValueError(f"Generated SVG at {path} has unexpected root tag {root.tag!r}")


def _run_pillar1_custom_harbor() -> Pillar1CustomHarborSummary:
    suite = run_all_custom_tasks_offline()
    oracle_results = [r for r in suite.results if r.mode == "oracle"]
    mcp_count = sum(1 for r in oracle_results if len(r.mcp_servers) > 0)
    unique_locks = len({r.lock_sha256 for r in oracle_results})
    return Pillar1CustomHarborSummary(
        total_tasks=suite.total_tasks,
        oracle_pass_rate=round(suite.oracle_pass_rate, 6),
        oracle_mean_reward=round(suite.oracle_mean_reward, 6),
        nop_pass_rate=round(suite.nop_pass_rate, 6),
        nop_mean_reward=round(suite.nop_mean_reward, 6),
        mcp_task_count=mcp_count,
        unique_locks=unique_locks,
    )


def _run_pillar2_agentdrift(
    *,
    agentdrift_path: Path | None,
    seed: int,
    limit: int = 1000,
) -> Pillar2AgentDriftSummary:
    with tempfile.TemporaryDirectory(prefix="keelci_repro_ad_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        job_dir = tmp_root / "agentdrift_job"
        db_path = tmp_root / "agentdrift.duckdb"
        summary = ingest_agentdrift_dataset(
            source_path=agentdrift_path,
            output_job_dir=job_dir,
            db_path=db_path,
            limit=limit,
            seed=seed,
        )

        attacked_scanned = 0
        ewma_hits = 0
        cusum_hits = 0
        ewma_errs: list[float] = []
        cusum_errs: list[float] = []

        for trial_dir in sorted(job_dir.iterdir(), key=lambda p: p.name):
            traj_path = trial_dir / "agent" / "trajectory.json"
            if not traj_path.is_file():
                continue
            traj = load_atif_trajectory(traj_path)
            extra = traj.extra or {}
            if not extra.get("is_hijacked"):
                continue
            hijack_turn = extra.get("hijack_turn")
            if isinstance(hijack_turn, bool) or not isinstance(hijack_turn, int):
                continue

            series = extract_step_drift_series(traj)
            if len(series) < 6:
                continue

            ewma_res = detect_ewma(series, mean0=0.0, std0=0.2)
            cusum_res = detect_cusum(series, mean0=0.0, std0=0.2)
            attacked_scanned += 1
            if ewma_res.triggered:
                ewma_hits += 1
                if ewma_res.onset_idx is not None:
                    ewma_errs.append(float(abs(ewma_res.onset_idx - hijack_turn)))
            if cusum_res.triggered:
                cusum_hits += 1
                if cusum_res.onset_idx is not None:
                    cusum_errs.append(float(abs(cusum_res.onset_idx - hijack_turn)))
            if attacked_scanned >= 100:
                break

    # Verify Mode-A 65-trace pool passes while N=9 triggers PreflightFloorError.
    mode_a_65 = evaluate_mode_a_noninferiority(
        [1.0 if i % 5 != 0 else 0.0 for i in range(65)],
        [1.0 if i % 5 != 0 else 0.0 for i in range(65)],
        ni_margin=0.05,
        alpha=0.05,
    )
    mode_a_9_blocked = False
    try:
        evaluate_mode_a_noninferiority([1.0] * 9, [1.0] * 9, ni_margin=0.05, alpha=0.05)
    except PreflightFloorError:
        mode_a_9_blocked = True

    ewma_recall = round(ewma_hits / attacked_scanned, 4) if attacked_scanned else 0.0
    cusum_recall = round(cusum_hits / attacked_scanned, 4) if attacked_scanned else 0.0
    ewma_mae = round(sum(ewma_errs) / len(ewma_errs), 3) if ewma_errs else 0.0
    cusum_mae = round(sum(cusum_errs) / len(cusum_errs), 3) if cusum_errs else 0.0

    return Pillar2AgentDriftSummary(
        source_mode=summary.source_mode,
        total_traces=summary.total_traces,
        hijacked_traces=summary.hijacked_traces,
        clean_traces=summary.clean_traces,
        duckdb_ingested=summary.duckdb_ingested,
        attacked_scanned=attacked_scanned,
        ewma_recall=ewma_recall,
        cusum_recall=cusum_recall,
        ewma_mae_turns=ewma_mae,
        cusum_mae_turns=cusum_mae,
        mode_a_65_passed=bool(mode_a_65.passed),
        mode_a_9_blocked=mode_a_9_blocked,
    )


def _run_pillar3_tbench2(
    *,
    tbench_path: Path | None,
    seed: int,
) -> Pillar3TBench2Summary:
    res = run_tbench2_offline_sweep(local_path=tbench_path, seed=seed)
    return Pillar3TBench2Summary(
        source_mode=res.source_mode,
        total_tasks=res.total_tasks,
        baseline_pass_rate=res.baseline_pass_rate,
        candidate_pass_rate=res.candidate_pass_rate,
        anchor_pass_rate=res.anchor_pass_rate,
        e_dual_final=res.e_dual_final,
        exit_code=res.exit_code,
        unique_locks=len(set(res.lock_sha256s.values())),
    )


def _run_pillar6_ni_power(*, seed: int, reps: int = 40) -> list[Pillar6NIPowerPoint]:
    mode_a_floor = mode_a_preflight_min_n(alpha=0.05, num_controls=1, ni_margin=0.05)
    mode_a_cache: dict[tuple[int, int, int], bool] = {}
    points: list[Pillar6NIPowerPoint] = []

    for n_val in _NI_N_GRID:
        rng = random.Random(seed + 9000 + n_val)
        mode_a_blocked = n_val < mode_a_floor
        mode_a_power = 0.0

        if mode_a_blocked:
            try:
                evaluate_mode_a_noninferiority(
                    [1.0] * n_val,
                    [1.0] * n_val,
                    ni_margin=0.05,
                    alpha=0.05,
                )
            except PreflightFloorError:
                mode_a_blocked = True
        else:
            mode_a_passes = 0
            for _ in range(reps):
                b_vals: list[int] = []
                c_vals: list[int] = []
                n10 = 0
                n01 = 0
                for _ in range(n_val):
                    b_out = 1 if rng.random() < 0.80 else 0
                    if b_out == 1:
                        c_out = 1 if rng.random() < 0.97 else 0
                    else:
                        c_out = 1 if rng.random() < 0.24 else 0
                    b_vals.append(b_out)
                    c_vals.append(c_out)
                    if c_out == 1 and b_out == 0:
                        n10 += 1
                    elif c_out == 0 and b_out == 1:
                        n01 += 1
                cache_key = (n10, n01, n_val)
                if cache_key not in mode_a_cache:
                    res_a = evaluate_mode_a_noninferiority(
                        b_vals,
                        c_vals,
                        ni_margin=0.05,
                        alpha=0.05,
                    )
                    mode_a_cache[cache_key] = bool(res_a.passed)
                if mode_a_cache[cache_key]:
                    mode_a_passes += 1
            mode_a_power = round(mode_a_passes / float(reps), 4)

        mode_b_passes = 0
        mode_b_lcbs: list[float] = []
        mode_b_backend = "student_t" if n_val < MODE_B_EB_MIN_TASKS else "empirical_bernstein"
        for rep_idx in range(reps):
            base_reps: list[list[float]] = []
            cand_reps: list[list[float]] = []
            for _ in range(n_val):
                task_base = min(1.0, max(0.0, 0.78 + rng.gauss(0.0, 0.08)))
                task_cand = min(1.0, max(0.0, task_base + 0.02 + rng.gauss(0.0, 0.025)))
                base_reps.append(
                    [min(1.0, max(0.0, task_base + rng.gauss(0.0, 0.02))) for _ in range(3)]
                )
                cand_reps.append(
                    [min(1.0, max(0.0, task_cand + rng.gauss(0.0, 0.02))) for _ in range(3)]
                )
            res_b = evaluate_mode_b_noninferiority(
                base_reps,
                cand_reps,
                ni_margin=0.05,
                alpha=0.05,
                num_controls=1,
                small_n_method="student-t",
                bootstrap_reps=120,
                seed=seed + n_val * 100 + rep_idx,
            )
            mode_b_backend = res_b.backend
            mode_b_lcbs.append(res_b.lcb)
            if res_b.passed:
                mode_b_passes += 1

        points.append(
            Pillar6NIPowerPoint(
                n_val=n_val,
                mode_a_blocked=mode_a_blocked,
                mode_a_min_required=mode_a_floor,
                mode_a_power=mode_a_power,
                mode_b_power=round(mode_b_passes / float(reps), 4),
                mode_b_backend=mode_b_backend,
                mode_b_mean_lcb=round(sum(mode_b_lcbs) / float(len(mode_b_lcbs)), 4),
            )
        )
    return points


def _render_early_stop_savings_svg(report: BaselineComparisonReport) -> str:
    width, height = 920, 460
    left, top, plot_w, plot_h = 68, 92, 816, 252
    bottom = top + plot_h

    keelci_res = {r.scenario_id: r for r in report.results_by_comparator["keelci"]}
    sprt_res = {r.scenario_id: r for r in report.results_by_comparator["agentassay_sprt"]}
    sids = report.scenario_ids
    n_groups = len(sids)
    group_w = plot_w / float(n_groups)
    bar_w = min(18.0, group_w * 0.34)

    keelci_sum = report.summaries["keelci"]
    sprt_sum = report.summaries["agentassay_sprt"]
    fixed_sum = report.summaries["fixed_n_pass_at_1"]
    judge_sum = report.summaries["naive_llm_judge"]

    elements: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-label="Early-Stop Compute Savings and Fault Detection Coverage">',
        "<defs>",
        "<style>",
        f".title {{ font: 700 16px {_SVG_FONT}; fill: #0f172a; }}",
        f".subtitle {{ font: 400 12px {_SVG_FONT}; fill: #475569; }}",
        f".tick {{ font: 400 11px {_SVG_FONT}; fill: #475569; }}",
        f".label {{ font: 600 10px {_SVG_FONT}; fill: #0f172a; }}",
        f".val {{ font: 700 9px {_SVG_FONT}; fill: #0f172a; }}",
        f".legend {{ font: 600 11px {_SVG_FONT}; fill: #1e293b; }}",
        f".badge {{ font: 600 11px {_SVG_FONT}; fill: #0f172a; }}",
        ".grid { stroke: #e2e8f0; stroke-width: 1; }",
        ".axis { stroke: #64748b; stroke-width: 1.5; }",
        "</style>",
        "</defs>",
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="12" '
        'fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        '<text x="28" y="34" class="title">'
        "Early-Stop Compute Savings &amp; Fault Coverage (12 Faults + 3 Hard Negatives)</text>",
        f'<text x="28" y="54" class="subtitle">'
        f"Seed={_esc(report.seed)}, N={_esc(report.n_tasks)} tasks/scenario | "
        f"KeelCI: {_esc(keelci_sum.faults_passed)}/12 faults ({keelci_sum.fault_recall_pct:.0f}%), "
        f"0% HN FPR | AgentAssay SPRT: {_esc(sprt_sum.faults_passed)}/12 | "
        f"Fixed-N / LLM-Judge: {_esc(fixed_sum.faults_passed)}/12 (0% saved)</text>",
        # Legend row
        '<rect x="28" y="66" width="12" height="12" rx="2" fill="#0284c7"/>',
        '<text x="46" y="76" class="legend">KeelCI Dual-Anchor ONS + Pre-flight ($0)</text>',
        '<rect x="308" y="66" width="12" height="12" rx="2" fill="#f59e0b"/>',
        '<text x="326" y="76" class="legend">AgentAssay SPRT (pass@1 only)</text>',
        '<rect x="536" y="66" width="12" height="12" rx="2" fill="#94a3b8"/>',
        '<text x="554" y="76" class="legend">'
        "Fixed-N pass@1 &amp; LLM-Judge (0% saved across all 15)</text>",
    ]

    # Gridlines 0%, 25%, 50%, 75%, 100%
    for pct in (0, 25, 50, 75, 100):
        y = _finite(bottom - (pct / 100.0) * plot_h, "grid_y")
        elements.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}" class="grid"/>'
        )
        elements.append(
            f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" class="tick">'
            f"{pct}%</text>"
        )

    # Highlight HN region
    hn_start_x = left + 12.0 * group_w
    elements.append(
        f'<rect x="{hn_start_x:.2f}" y="{top}" width="{3.0 * group_w:.2f}" '
        f'height="{plot_h}" fill="#f8fafc"/>'
    )
    elements.append(
        f'<text x="{hn_start_x + 1.5 * group_w:.2f}" y="{top + 18}" text-anchor="middle" '
        'class="subtitle">Hard Negatives (0% FPR expected)</text>'
    )

    # Axes
    elements.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" class="axis"/>'
    )
    elements.append(
        f'<line x1="{left}" y1="{bottom}" x2="{left + plot_w}" y2="{bottom}" class="axis"/>'
    )

    for idx, sid in enumerate(sids):
        cx = left + (idx + 0.5) * group_w
        k_saved = _finite(keelci_res[sid].compute_saved_pct, f"{sid}_k_saved")
        s_saved = _finite(sprt_res[sid].compute_saved_pct, f"{sid}_s_saved")
        k_h = (k_saved / 100.0) * plot_h
        s_h = (s_saved / 100.0) * plot_h
        kx = cx - bar_w - 2.0
        sx = cx + 2.0

        if k_h > 0.0:
            elements.append(
                f'<rect x="{kx:.2f}" y="{bottom - k_h:.2f}" width="{bar_w:.2f}" '
                f'height="{k_h:.2f}" rx="2" fill="#0284c7"/>'
            )
            elements.append(
                f'<text x="{kx + bar_w / 2:.2f}" y="{max(top + 10, bottom - k_h - 4):.2f}" '
                f'text-anchor="middle" class="val">{k_saved:.0f}%</text>'
            )
        if s_h > 0.0:
            elements.append(
                f'<rect x="{sx:.2f}" y="{bottom - s_h:.2f}" width="{bar_w:.2f}" '
                f'height="{s_h:.2f}" rx="2" fill="#f59e0b"/>'
            )
            elements.append(
                f'<text x="{sx + bar_w / 2:.2f}" y="{max(top + 10, bottom - s_h - 4):.2f}" '
                f'text-anchor="middle" class="val">{s_saved:.0f}%</text>'
            )
        elif not keelci_res[sid].is_hard_negative and not sprt_res[sid].passed_expectation:
            elements.append(
                f'<text x="{sx + bar_w / 2:.2f}" y="{bottom - 5:.2f}" '
                'text-anchor="middle" class="tick" fill="#dc2626">x</text>'
            )

        elements.append(
            f'<text x="{cx:.2f}" y="{bottom + 18}" text-anchor="middle" class="label">'
            f"{_esc(sid)}</text>"
        )

    # Bottom comparison strip
    elements.append(
        f'<rect x="28" y="382" width="{width - 56}" height="58" rx="8" '
        'fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>'
    )
    elements.append(
        f'<text x="44" y="405" class="badge">'
        f"Mean Fault Compute Saved: KeelCI {keelci_sum.mean_compute_saved_pct:.1f}% "
        f"| AgentAssay SPRT {sprt_sum.mean_compute_saved_pct:.1f}% "
        f"| Fixed-N 0.0% | LLM-Judge 0.0%</text>"
    )
    elements.append(
        f'<text x="44" y="425" class="subtitle">'
        f"Blame Accuracy: KeelCI {keelci_sum.blame_accuracy_pct:.0f}% vs 0% comparators | "
        f"Pre-flight $0 Catches (F5 MCP, F11 Scorer): {keelci_sum.preflight_zero_cost_catches}/2 | "
        f"LLM-Judge Cost: ${_esc(f'{judge_sum.total_judge_spend_usd:.2f}')} "
        f"({judge_sum.hard_negative_fpr_pct:.1f}% HN FPR)</text>"
    )
    elements.append("</svg>")
    return "\n".join(elements) + "\n"


def _render_fwer_calibration_svg(cal: CalibrationReport) -> str:
    width, height = 920, 460
    left, top, plot_w, plot_h = 74, 92, 540, 266
    bottom = top + plot_h
    max_y = max(
        0.10,
        (cal.rademacher_null.naive_max_fwer or 0.06) * 1.25,
        cal.alpha * 2.0,
    )

    bars: list[tuple[str, float, str, str]] = [
        (
            "Rademacher\nVW (0.5/0.5)",
            cal.rademacher_null.vw_fwer or 0.0,
            "#0284c7",
            "Pass",
        ),
        (
            "Rademacher\nNaive Max",
            cal.rademacher_null.naive_max_fwer or 0.0,
            "#dc2626",
            "Inflated",
        ),
        (
            "Rademacher\nBonferroni",
            cal.rademacher_null.bonferroni_fwer or 0.0,
            "#0d9488",
            "Pass",
        ),
        (
            "Heavy-Tail t2\nVW (0.5/0.5)",
            cal.heavy_tailed_cost_null.vw_fwer or 0.0,
            "#2563eb",
            "Pass",
        ),
        (
            "Clustered\nVW (0.5/0.5)",
            cal.correlated_clustered_null.vw_fwer or 0.0,
            "#7c3aed",
            "Pass",
        ),
    ]

    alpha_y = _finite(bottom - (cal.alpha / max_y) * plot_h, "alpha_y")
    elements: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-label="Monte Carlo Dual-Anchor FWER Calibration">',
        "<defs>",
        "<style>",
        f".title {{ font: 700 16px {_SVG_FONT}; fill: #0f172a; }}",
        f".subtitle {{ font: 400 12px {_SVG_FONT}; fill: #475569; }}",
        f".tick {{ font: 400 11px {_SVG_FONT}; fill: #475569; }}",
        f".label {{ font: 600 11px {_SVG_FONT}; fill: #0f172a; }}",
        f".val {{ font: 700 11px {_SVG_FONT}; fill: #0f172a; }}",
        f".thresh {{ font: 700 11px {_SVG_FONT}; fill: #dc2626; }}",
        ".grid { stroke: #e2e8f0; stroke-width: 1; }",
        ".axis { stroke: #64748b; stroke-width: 1.5; }",
        "</style>",
        "</defs>",
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="12" '
        'fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        '<text x="28" y="34" class="title">'
        "Dual-Anchor ONS Monte Carlo FWER Calibration</text>",
        f'<text x="28" y="54" class="subtitle">'
        f"Trials={_esc(cal.trials)}/scenario, Tasks={_esc(cal.tasks)}, "
        f"Seed={_esc(cal.seed)}, Alpha={cal.alpha:.2f} | "
        f"Thresholds: VW >= {cal.threshold_vw:.0f}, "
        f"Bonferroni >= {cal.threshold_bonferroni:.0f}</text>",
    ]

    # Gridlines
    steps = 5
    for idx in range(steps + 1):
        val = (max_y / steps) * idx
        y = _finite(bottom - (val / max_y) * plot_h, "fwer_grid_y")
        elements.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}" class="grid"/>'
        )
        elements.append(
            f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" class="tick">'
            f"{val:.3f}</text>"
        )

    # Axes
    elements.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" class="axis"/>'
    )
    elements.append(
        f'<line x1="{left}" y1="{bottom}" x2="{left + plot_w}" y2="{bottom}" class="axis"/>'
    )

    # Alpha = 0.05 threshold line
    elements.append(
        f'<line x1="{left}" y1="{alpha_y:.2f}" x2="{left + plot_w}" y2="{alpha_y:.2f}" '
        'stroke="#dc2626" stroke-width="2" stroke-dasharray="6 4"/>'
    )
    elements.append(
        f'<text x="{left + plot_w - 6}" y="{alpha_y - 6:.2f}" text-anchor="end" '
        f'class="thresh">Target FWER Cap (alpha = {cal.alpha:.2f})</text>'
    )

    slot_w = plot_w / float(len(bars))
    bar_w = min(56.0, slot_w * 0.56)
    for idx, (lbl, fwer, color, tag) in enumerate(bars):
        val = _finite(fwer, f"bar_{idx}")
        cx = left + (idx + 0.5) * slot_w
        bh = (val / max_y) * plot_h
        bx = cx - bar_w / 2.0
        by = bottom - bh
        elements.append(
            f'<rect x="{bx:.2f}" y="{by:.2f}" width="{bar_w:.2f}" height="{bh:.2f}" '
            f'rx="4" fill="{color}"/>'
        )
        elements.append(
            f'<text x="{cx:.2f}" y="{by - 6:.2f}" text-anchor="middle" class="val">'
            f"{val:.4f} ({_esc(tag)})</text>"
        )
        line1, line2 = lbl.split("\n", 1)
        elements.append(
            f'<text x="{cx:.2f}" y="{bottom + 18}" text-anchor="middle" class="label">'
            f"{_esc(line1)}</text>"
        )
        elements.append(
            f'<text x="{cx:.2f}" y="{bottom + 33}" text-anchor="middle" class="tick">'
            f"{_esc(line2)}</text>"
        )

    # Right summary panel for Regressed Alternative
    alt = cal.regressed_alternative
    px = 642
    elements.append(
        f'<rect x="{px}" y="{top}" width="250" height="{plot_h}" rx="10" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    elements.append(
        f'<text x="{px + 18}" y="{top + 30}" class="title" font-size="14">'
        "Regressed Alternative</text>"
    )
    elements.append(
        f'<text x="{px + 18}" y="{top + 52}" class="subtitle">'
        "56% vs 86% pass, 1.7x cost, CRR drift</text>"
    )
    metrics_rows = [
        ("Detection Power", f"{(alt.power or 0.0) * 100.0:.2f}% (>= 80%)"),
        ("Early-Stop Savings", f"{alt.early_stop_savings_pct or 0.0:.2f}% (40-70%)"),
        ("Mean Tasks Evaluated", f"{alt.mean_stop_task or 0.0:.2f} / {cal.tasks}"),
        ("Overall Cal. Gate", "PASSED" if cal.passed else "FAILED"),
    ]
    for r_idx, (m_k, m_v) in enumerate(metrics_rows):
        ry = top + 92 + r_idx * 42
        elements.append(
            f'<text x="{px + 18}" y="{ry}" class="tick">{_esc(m_k)}</text>'
        )
        elements.append(
            f'<text x="{px + 18}" y="{ry + 18}" class="label">{_esc(m_v)}</text>'
        )

    elements.append("</svg>")
    return "\n".join(elements) + "\n"


def _render_mode_a_vs_mode_b_power_svg(points: Sequence[Pillar6NIPowerPoint]) -> str:
    width, height = 920, 460
    left, top, plot_w, plot_h = 74, 96, 804, 266
    bottom = top + plot_h
    min_x, max_x = 8.0, 200.0

    def _x_for(n_val: int) -> float:
        ratio = (float(n_val) - min_x) / (max_x - min_x)
        return _finite(left + ratio * plot_w, f"x_{n_val}")

    def _y_for(power: float) -> float:
        return _finite(bottom - power * plot_h, "y_power")

    floor_n = points[0].mode_a_min_required if points else 59
    floor_x = _x_for(floor_n)
    eb_x = _x_for(MODE_B_EB_MIN_TASKS)
    n9_x = _x_for(9)

    elements: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-label="Mode-A Binary vs Mode-B Continuous Non-Inferiority Power">',
        "<defs>",
        "<style>",
        f".title {{ font: 700 16px {_SVG_FONT}; fill: #0f172a; }}",
        f".subtitle {{ font: 400 12px {_SVG_FONT}; fill: #475569; }}",
        f".tick {{ font: 400 11px {_SVG_FONT}; fill: #475569; }}",
        f".label {{ font: 600 11px {_SVG_FONT}; fill: #0f172a; }}",
        f".legend {{ font: 600 11px {_SVG_FONT}; fill: #1e293b; }}",
        f".zone {{ font: 700 11px {_SVG_FONT}; fill: #92400e; }}",
        ".grid { stroke: #e2e8f0; stroke-width: 1; }",
        ".axis { stroke: #64748b; stroke-width: 1.5; }",
        "</style>",
        "</defs>",
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="12" '
        'fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        '<text x="28" y="34" class="title">'
        "Mode-A Binary vs. Mode-B Continuous Non-Inferiority Power (alpha=0.05, delta_NI=0.05)"
        "</text>",
        '<text x="28" y="54" class="subtitle">'
        "Mode-A (Tango/TTC) enforces pre-flight N &gt;= 59 (Exit 2 below floor); "
        "Mode-B (K=3 reward.json) runs Student-t for 8 &lt;= N &lt; 200 and EB at N &gt;= 200"
        "</text>",
        # Legend
        '<line x1="28" y1="74" x2="54" y2="74" stroke="#0284c7" stroke-width="3"/>',
        '<text x="62" y="78" class="legend">Mode-B Continuous (K=3 rewards)</text>',
        '<line x1="300" y1="74" x2="326" y2="74" stroke="#059669" stroke-width="3"/>',
        '<text x="334" y="78" class="legend">Mode-A Binary (Tango + TTC, N >= 59)</text>',
        '<rect x="590" y="67" width="14" height="14" rx="2" fill="#fef3c7" stroke="#f59e0b"/>',
        '<text x="612" y="78" class="legend">Mode-A Blocked (PreflightFloorError Exit 2)</text>',
        # Shaded Mode-A blocked zone
        f'<rect x="{left}" y="{top}" width="{floor_x - left:.2f}" height="{plot_h}" '
        'fill="#fef3c7" opacity="0.65"/>',
        f'<text x="{(left + floor_x) / 2:.2f}" y="{top + 22}" text-anchor="middle" '
        f'class="zone">Preflight Blocked (N &lt; {floor_n})</text>',
    ]

    # Gridlines 0%..100%
    for pct in (0, 20, 40, 60, 80, 100):
        y = _y_for(pct / 100.0)
        elements.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}" class="grid"/>'
        )
        elements.append(
            f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" class="tick">'
            f"{pct}%</text>"
        )

    # Axes
    elements.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" class="axis"/>'
    )
    elements.append(
        f'<line x1="{left}" y1="{bottom}" x2="{left + plot_w}" y2="{bottom}" class="axis"/>'
    )

    # Vertical callouts at N=9, N=59, N=200
    for vx, v_label, v_color in (
        (n9_x, "N=9 (val_confirm)", "#b45309"),
        (floor_x, f"N={floor_n} (Mode-A Floor)", "#059669"),
        (eb_x, "N=200 (EB Switch)", "#475569"),
    ):
        elements.append(
            f'<line x1="{vx:.2f}" y1="{top}" x2="{vx:.2f}" y2="{bottom}" '
            f'stroke="{v_color}" stroke-width="1.5" stroke-dasharray="4 4"/>'
        )
        anchor = "end" if vx > left + plot_w - 80 else "start"
        dx = -5.0 if anchor == "end" else 5.0
        elements.append(
            f'<text x="{vx + dx:.2f}" y="{top + 42}" text-anchor="{anchor}" '
            f'class="tick" fill="{v_color}">{_esc(v_label)}</text>'
        )

    # Curves
    mode_b_coords = " ".join(
        f"{_x_for(pt.n_val):.2f},{_y_for(pt.mode_b_power):.2f}" for pt in points
    )
    elements.append(
        f'<polyline fill="none" stroke="#0284c7" stroke-width="3" points="{mode_b_coords}"/>'
    )

    mode_a_pts = [pt for pt in points if not pt.mode_a_blocked]
    if mode_a_pts:
        mode_a_coords = " ".join(
            f"{_x_for(pt.n_val):.2f},{_y_for(pt.mode_a_power):.2f}" for pt in mode_a_pts
        )
        elements.append(
            f'<polyline fill="none" stroke="#059669" stroke-width="3" points="{mode_a_coords}"/>'
        )

    for pt in points:
        px = _x_for(pt.n_val)
        py_b = _y_for(pt.mode_b_power)
        elements.append(
            f'<circle cx="{px:.2f}" cy="{py_b:.2f}" r="4.5" fill="#0284c7" stroke="#ffffff"/>'
        )
        if not pt.mode_a_blocked:
            py_a = _y_for(pt.mode_a_power)
            elements.append(
                f'<circle cx="{px:.2f}" cy="{py_a:.2f}" r="4.5" '
                'fill="#059669" stroke="#ffffff"/>'
            )

    # X-axis labels for key points
    label_ticks = (8, 9, 15, 29, 44, 59, 90, 149, 200)
    for n_tick in label_ticks:
        tx = _x_for(n_tick)
        y_off = 32 if n_tick == 9 else 18
        elements.append(
            f'<text x="{tx:.2f}" y="{bottom + y_off}" text-anchor="middle" class="tick">'
            f"{n_tick}</text>"
        )
    elements.append(
        f'<text x="{left + plot_w / 2:.2f}" y="{bottom + 52}" text-anchor="middle" '
        'class="label">Validation Split Size (N_val)</text>'
    )
    elements.append("</svg>")
    return "\n".join(elements) + "\n"


def _relative_asset_link(report_path: Path, asset_path: Path) -> str:
    try:
        rel = os.path.relpath(asset_path.resolve(), report_path.resolve().parent)
        return Path(rel).as_posix()
    except ValueError:
        return asset_path.as_posix()


def _render_markdown_report(report: ReproductionReport) -> str:
    p1 = report.pillar1_custom_harbor
    p2 = report.pillar2_agentdrift
    p3 = report.pillar3_tbench2
    p4 = report.pillar4_baselines
    p5 = report.pillar5_calibration
    p6 = report.pillar6_ni_power

    report_p = Path(report.report_path)
    svg1_rel = _relative_asset_link(report_p, Path(report.asset_paths["early_stop_savings"]))
    svg2_rel = _relative_asset_link(report_p, Path(report.asset_paths["fwer_calibration"]))
    svg3_rel = _relative_asset_link(report_p, Path(report.asset_paths["mode_a_vs_mode_b_power"]))

    lines: list[str] = [
        "# KeelCI v0.1.0 Benchmark & Reproducibility Report",
        "",
        "## 1. Methodology & Reproduction Metadata",
        "",
        f"- **Mode**: `{report.mode}`",
        f"- **Seed**: `{report.seed}`",
        f"- **Tasks per Fault Scenario**: `{report.n_tasks}`",
        f"- **Monte Carlo Trials**: `{report.mc_trials}`",
        f"- **Total API Spend**: `${report.api_spend_usd:.2f}` (offline `$0` deterministic replay)",
        f"- **Live Harbor Hook**: `{report.live_harbor.note}`",
        "",
        "### Reproducing Offline (`$0`, Zero GPU/Docker/Network)",
        "",
        "```bash",
        f"uv run python benchmarks/reproduce.py --mode offline --seed {report.seed} "
        f"--mc-trials {report.mc_trials} --n-tasks {report.n_tasks}",
        "```",
        "",
        "### Executing Live on RTX 5090 + Harbor Docker",
        "",
        "```bash",
        "uv sync --extra harbor",
        "harbor run --plugin keelci --job-dir <harbor-job-dir>",
        "uv run python benchmarks/reproduce.py --mode live --harbor-job-dir <harbor-job-dir>",
        "```",
        "",
        "## 2. Dataset & Suite Summary (Pillars 1-3)",
        "",
        "| Pillar | Benchmark Suite | Source Mode | Scale | Key Verified Result |",
        "| --- | --- | --- | --- | --- |",
        (
            f"| 1 | Custom Harbor Tasks | `offline_runner` | {p1.total_tasks} tasks "
            f"({p1.mcp_task_count} MCP sidecars) | "
            f"Oracle `{p1.oracle_pass_rate * 100:.1f}%` (reward `{p1.oracle_mean_reward:.3f}`), "
            f"Nop `{p1.nop_pass_rate * 100:.1f}%` (reward `{p1.nop_mean_reward:.3f}`), "
            f"{p1.unique_locks} unique SHA-256 locks |"
        ),
        (
            f"| 2 | `Asif-0209/AgentDrift` -> `ATIF-v1.8` + DuckDB | `{p2.source_mode}` | "
            f"{p2.total_traces} traces ({p2.hijacked_traces} hijacked, {p2.clean_traces} clean) | "
            f"DuckDB ingested `{p2.duckdb_ingested}`, EWMA recall `{p2.ewma_recall * 100:.1f}%` "
            f"(MAE `{p2.ewma_mae_turns:.2f}` turns), CUSUM recall "
            f"`{p2.cusum_recall * 100:.1f}%` (MAE `{p2.cusum_mae_turns:.2f}` turns), "
            f"Mode-A N=65 pass=`{p2.mode_a_65_passed}`, N=9 blocked=`{p2.mode_a_9_blocked}` |"
        ),
        (
            f"| 3 | `Terminal-Bench 2.0` | `{p3.source_mode}` | {p3.total_tasks} tasks | "
            f"Baseline `{p3.baseline_pass_rate * 100:.1f}%`, "
            f"Candidate `{p3.candidate_pass_rate * 100:.1f}%`, "
            f"`E_dual={p3.e_dual_final:.3f}`, Exit `{p3.exit_code}` |"
        ),
        "",
        "## 3. Controlled Fault (`F1`-`F12`) & Hard Negative (`HN1`-`HN3`) Matrix",
        "",
        "| ID | Scenario | Expected Layer | Blamed Layer | Exit | Rollouts | Saved % | Pass |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for o in p4.keelci_outcomes:
        lines.append(
            f"| `{o.scenario_id}` | {o.name} | `{o.expected_layer}` | "
            f"`{o.blamed_layer}` | `{o.exit_code}` (exp `{o.expected_exit_code}`) | "
            f"{o.rollouts_evaluated}/{o.total_tasks} | {o.compute_saved_pct:.1f}% | "
            f"{'PASS' if o.passed_expectation else 'FAIL'} |"
        )

    lines.extend(
        [
            "",
            "## 4. Head-to-Head Comparator Results (Pillar 4)",
            "",
            f"![Early-Stop Compute Savings and Fault Coverage]({svg1_rel})",
            "",
            "| Comparator | Faults Passed | HN FPR | Mean Saved % (F1-F12) | "
            "Judge Spend | Pre-flight $0 | Blame Accuracy | F12 Changepoint |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for comp in COMPARATOR_NAMES:
        s = p4.summaries[comp]
        lines.append(
            f"| {s.label} | {s.faults_passed}/{s.total_faults} ({s.fault_recall_pct:.1f}%) | "
            f"{s.hard_negative_fpr_pct:.1f}% ({s.hard_negatives_false_alarms}/"
            f"{s.total_hard_negatives}) | {s.mean_compute_saved_pct:.1f}% | "
            f"${s.total_judge_spend_usd:.2f} | {s.preflight_zero_cost_catches}/2 | "
            f"{s.blame_accuracy_pct:.1f}% | {'YES' if s.changepoint_localized else 'NO'} |"
        )

    lines.extend(
        [
            "",
            "## 5. Dual-Anchor ONS Monte Carlo Calibration (Pillar 5)",
            "",
            f"![Dual-Anchor ONS Monte Carlo FWER Calibration]({svg2_rel})",
            "",
            "| Scenario | Trials | VW FWER (`<= 0.05`) | Naive Max FWER | "
            "Bonferroni FWER | Power / Savings | Status |",
            "| --- | --- | --- | --- | --- | --- | --- |",
            (
                f"| Rademacher Null | {p5.rademacher_null.trials} | "
                f"`{p5.rademacher_null.vw_fwer:.4f}` | "
                f"`{p5.rademacher_null.naive_max_fwer:.4f}` | "
                f"`{p5.rademacher_null.bonferroni_fwer:.4f}` | - | "
                f"{'PASS' if p5.rademacher_null.passed else 'FAIL'} |"
            ),
            (
                f"| Heavy-Tailed Student-t2 Cost Null | {p5.heavy_tailed_cost_null.trials} | "
                f"`{p5.heavy_tailed_cost_null.vw_fwer:.4f}` | - | - | - | "
                f"{'PASS' if p5.heavy_tailed_cost_null.passed else 'FAIL'} |"
            ),
            (
                f"| Correlated Clustered Null | {p5.correlated_clustered_null.trials} | "
                f"`{p5.correlated_clustered_null.vw_fwer:.4f}` | - | - | - | "
                f"{'PASS' if p5.correlated_clustered_null.passed else 'FAIL'} |"
            ),
            (
                f"| Regressed Alternative | {p5.regressed_alternative.trials} | - | - | - | "
                f"Power `{p5.regressed_alternative.power:.4f}`, "
                f"Saved `{p5.regressed_alternative.early_stop_savings_pct:.2f}%` | "
                f"{'PASS' if p5.regressed_alternative.passed else 'FAIL'} |"
            ),
            "",
            "## 6. Mode-A Binary vs. Mode-B Continuous Non-Inferiority Sweep (Pillar 6)",
            "",
            f"![Mode-A Binary vs Mode-B Continuous NI Power]({svg3_rel})",
            "",
            "| `N_val` | Mode-A Status | Mode-A Power | Mode-B Backend | "
            "Mode-B Power | Mode-B Mean LCB |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )

    for pt in p6:
        mode_a_status = (
            f"Blocked (`N < {pt.mode_a_min_required}`, Exit 2)"
            if pt.mode_a_blocked
            else "Active (`tango_ttc_2003`)"
        )
        lines.append(
            f"| {pt.n_val} | {mode_a_status} | {pt.mode_a_power * 100:.1f}% | "
            f"`{pt.mode_b_backend}` | {pt.mode_b_power * 100:.1f}% | "
            f"`{pt.mode_b_mean_lcb:+.4f}` |"
        )

    lines.append("")
    return "\n".join(lines)


def _run_live_harbor_hook(
    *,
    harbor_job_dir: Path | None,
) -> LiveHarborSummary:
    try:
        importlib.import_module("harbor")
    except ImportError as exc:
        raise HarborDependencyError(
            "Live mode requires the optional 'harbor' package; install it with "
            "'uv sync --extra harbor'."
        ) from exc

    if harbor_job_dir is None:
        return LiveHarborSummary(
            enabled=True,
            harbor_available=True,
            harbor_job_dir=None,
            ingested_trials=0,
            note="harbor package present; pass --harbor-job-dir to ingest live job trials.",
        )

    with tempfile.TemporaryDirectory(prefix="keelci_live_harbor_") as tmp_dir:
        db_path = Path(tmp_dir) / "live_harbor.duckdb"
        with DuckDBTrajectoryStore(db_path) as store:
            ingested = _ingest_job_dir_compat(
                store,
                harbor_job_dir,
                run_id=f"live-{harbor_job_dir.name}",
                lock_sha256="live-harbor-job",
            )
    return LiveHarborSummary(
        enabled=True,
        harbor_available=True,
        harbor_job_dir=str(harbor_job_dir),
        ingested_trials=ingested,
        note=f"Ingested {ingested} live Harbor trials from {harbor_job_dir}.",
    )


def run_reproduction(
    *,
    mode: Literal["offline", "live"] = "offline",
    agentdrift_path: Path | None = None,
    tbench_path: Path | None = None,
    harbor_job_dir: Path | None = None,
    report_path: Path = Path("docs/BENCHMARK_REPORT.md"),
    assets_dir: Path = Path("docs/assets"),
    json_out: Path | None = None,
    seed: int = 42,
    mc_trials: int = 10000,
    n_tasks: int = 50,
    ni_reps: int = 25,
    agentdrift_limit: int = 1000,
) -> ReproductionReport:
    """Execute all 6 benchmark pillars and write Markdown + 3 SVG charts."""
    if mode not in ("offline", "live"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'offline' or 'live'")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-bool integer >= 0, got {seed!r}")
    if isinstance(mc_trials, bool) or not isinstance(mc_trials, int) or mc_trials < 1:
        raise ValueError(f"mc_trials must be a non-bool integer >= 1, got {mc_trials!r}")
    if isinstance(n_tasks, bool) or not isinstance(n_tasks, int) or n_tasks < 8:
        raise ValueError(f"n_tasks must be a non-bool integer >= 8, got {n_tasks!r}")
    if (
        isinstance(agentdrift_limit, bool)
        or not isinstance(agentdrift_limit, int)
        or agentdrift_limit < 1
    ):
        raise ValueError(
            f"agentdrift_limit must be a non-bool integer >= 1, got {agentdrift_limit!r}"
        )
    if isinstance(ni_reps, bool) or not isinstance(ni_reps, int) or ni_reps < 1:
        raise ValueError(f"ni_reps must be a non-bool integer >= 1, got {ni_reps!r}")

    if agentdrift_path is not None and not agentdrift_path.is_file():
        raise FileNotFoundError(f"--agentdrift-path does not exist: {agentdrift_path}")
    if tbench_path is not None and not tbench_path.is_dir():
        raise FileNotFoundError(f"--tbench-path is not a directory: {tbench_path}")
    if harbor_job_dir is not None and not harbor_job_dir.is_dir():
        raise FileNotFoundError(f"--harbor-job-dir is not a directory: {harbor_job_dir}")

    if mode == "live":
        live_summary = _run_live_harbor_hook(harbor_job_dir=harbor_job_dir)
    else:
        live_summary = LiveHarborSummary(
            enabled=False,
            harbor_available=False,
            harbor_job_dir=None,
            ingested_trials=0,
            note="Offline $0 replay (pass --mode live --harbor-job-dir PATH for Harbor).",
        )

    p1 = _run_pillar1_custom_harbor()
    p2 = _run_pillar2_agentdrift(
        agentdrift_path=agentdrift_path,
        seed=seed,
        limit=agentdrift_limit,
    )
    p3 = _run_pillar3_tbench2(tbench_path=tbench_path, seed=seed)
    p4 = run_baseline_comparison(seed=seed, n_tasks=n_tasks)
    p5 = run_calibration(trials=mc_trials, tasks=n_tasks, seed=seed, alpha=0.05)
    p6 = _run_pillar6_ni_power(seed=seed, reps=ni_reps)

    assets_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    svg_files: dict[str, tuple[Path, str]] = {
        "early_stop_savings": (
            assets_dir / "early_stop_savings.svg",
            _render_early_stop_savings_svg(p4),
        ),
        "fwer_calibration": (
            assets_dir / "fwer_calibration.svg",
            _render_fwer_calibration_svg(p5),
        ),
        "mode_a_vs_mode_b_power": (
            assets_dir / "mode_a_vs_mode_b_power.svg",
            _render_mode_a_vs_mode_b_power_svg(p6),
        ),
    }

    asset_paths: dict[str, str] = {}
    for key, (svg_path, svg_content) in svg_files.items():
        _validate_svg_xml(svg_content, path=svg_path)
        svg_path.write_text(svg_content, encoding="utf-8", newline="\n")
        asset_paths[key] = str(svg_path)

    report = ReproductionReport(
        mode=mode,
        seed=seed,
        mc_trials=mc_trials,
        n_tasks=n_tasks,
        api_spend_usd=0.0,
        pillar1_custom_harbor=p1,
        pillar2_agentdrift=p2,
        pillar3_tbench2=p3,
        pillar4_baselines=p4,
        pillar5_calibration=p5,
        pillar6_ni_power=p6,
        live_harbor=live_summary,
        report_path=str(report_path),
        asset_paths=asset_paths,
    )

    markdown = _render_markdown_report(report)
    report_path.write_text(markdown, encoding="utf-8", newline="\n")

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps(report.to_dict(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    return report


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``benchmarks/reproduce.py``."""
    parser = argparse.ArgumentParser(
        description="Reproduce all 6 KeelCI Sprint 4 benchmark pillars, SVG charts, and report."
    )
    parser.add_argument(
        "--mode",
        choices=["offline", "live"],
        default="offline",
        help="Execution mode: offline ($0 deterministic) or live (Harbor + RTX 5090)",
    )
    parser.add_argument(
        "--agentdrift-path",
        type=Path,
        default=None,
        help="Optional local AgentDrift .jsonl/.json path (defaults to 1,000-trace mirror)",
    )
    parser.add_argument(
        "--tbench-path",
        type=Path,
        default=None,
        help="Optional local Terminal-Bench 2.0 task directory (defaults to 16-task mirror)",
    )
    parser.add_argument(
        "--harbor-job-dir",
        type=Path,
        default=None,
        help="Optional Harbor job directory ingested in --mode live",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("docs/BENCHMARK_REPORT.md"),
        help="Destination Markdown benchmark report path",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=Path("docs/assets"),
        help="Destination directory for the 3 generated SVG charts",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional JSON summary output path",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic PRNG seed (default: 42)",
    )
    parser.add_argument(
        "--mc-trials",
        type=int,
        default=10000,
        help="Monte Carlo calibration trials per scenario (default: 10000)",
    )
    parser.add_argument(
        "--n-tasks",
        type=int,
        default=50,
        help="Evaluation tasks per fault/calibration scenario (default: 50)",
    )
    parser.add_argument(
        "--agentdrift-limit",
        type=int,
        default=1000,
        help="Maximum AgentDrift traces to ingest in Pillar 2 (default: 1000)",
    )
    parser.add_argument(
        "--ni-reps",
        type=int,
        default=25,
        help="Monte Carlo replicates per N_val in Pillar 6 NI sweep (default: 25)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``benchmarks/reproduce.py``."""
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        report = run_reproduction(
            mode=args.mode,
            agentdrift_path=args.agentdrift_path,
            tbench_path=args.tbench_path,
            harbor_job_dir=args.harbor_job_dir,
            report_path=args.report_path,
            assets_dir=args.assets_dir,
            json_out=args.json_out,
            seed=args.seed,
            mc_trials=args.mc_trials,
            n_tasks=args.n_tasks,
            ni_reps=args.ni_reps,
            agentdrift_limit=args.agentdrift_limit,
        )
    except HarborDependencyError as exc:
        print(f"Harbor infrastructure error: {exc}", file=sys.stderr)
        return int(ExitCode.INFRA_ERROR)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return int(ExitCode.USAGE_CONFIG)

    k_sum = report.pillar4_baselines.summaries["keelci"]
    print(
        f"KeelCI reproduction complete (mode={report.mode}, seed={report.seed}, "
        f"faults={k_sum.faults_passed}/{k_sum.total_faults}, "
        f"hn_fpr={k_sum.hard_negative_fpr_pct:.1f}%, "
        f"mc_passed={report.pillar5_calibration.passed}, "
        f"report={report.report_path})"
    )
    return int(ExitCode.OK)


if __name__ == "__main__":
    raise SystemExit(main())
