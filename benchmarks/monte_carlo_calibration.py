"""10,000-trial pure-Python Monte Carlo calibration for KeelCI Dual-Anchor ONS."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from keelci.stats.eprocess import (
    ONS_ETA,
    ONS_LAMBDA_MAX,
    VW_WEIGHTS,
    map_z_cost,
)

_LOG_4: float = math.log(4.0)
_LOG_WEALTH_BOUND: float = 700.0
_COST_EPS: float = 1e-6


@dataclass(frozen=True, slots=True)
class CalibrationScenarioResult:
    """Summary metrics and pass status for one Monte Carlo calibration scenario."""

    name: str
    description: str
    trials: int
    tasks: int
    vw_fwer: float | None = None
    naive_max_fwer: float | None = None
    bonferroni_fwer: float | None = None
    power: float | None = None
    mean_stop_task: float | None = None
    early_stop_savings_pct: float | None = None
    passed: bool = True
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this scenario result into a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Full 4-scenario Monte Carlo calibration report for KeelCI M3."""

    trials: int
    tasks: int
    seed: int
    alpha: float
    threshold_vw: float
    threshold_bonferroni: float
    elapsed_seconds: float
    rademacher_null: CalibrationScenarioResult
    heavy_tailed_cost_null: CalibrationScenarioResult
    correlated_clustered_null: CalibrationScenarioResult
    regressed_alternative: CalibrationScenarioResult
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete calibration report into a JSON-compatible dictionary."""
        return asdict(self)


def _validate_positive_int(value: int, *, name: str) -> int:
    """Validate that ``value`` is a non-boolean positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer >= 1, got {value!r}")
    return value


def _safe_exp(log_wealth: float) -> float:
    """Exponentiate log-wealth safely inside finite IEEE-754 bounds."""
    return math.exp(min(_LOG_WEALTH_BOUND, max(-_LOG_WEALTH_BOUND, log_wealth)))


def _fast_clamped_z_cost(cost_cand: float, cost_base: float) -> float:
    """Fast stdlib equivalent of ``map_z_cost`` matching ``compute_clamped_log_cost_ratio``."""
    if cost_cand == cost_base:
        return 0.5
    scale = max(cost_cand, cost_base, _COST_EPS)
    num = (cost_cand / scale) + (_COST_EPS / scale)
    den = (cost_base / scale) + (_COST_EPS / scale)
    if num == 0.0:
        r_cost = -_LOG_4
    elif den == 0.0:
        r_cost = _LOG_4
    else:
        r_cost = min(_LOG_4, max(-_LOG_4, math.log(num / den)))
    if r_cost == 0.0:
        return 0.5
    return min(1.0, max(0.0, 0.5 * (1.0 - (r_cost / _LOG_4))))


def _run_rademacher_null(
    rng: random.Random,
    *,
    trials: int,
    tasks: int,
    alpha: float,
    threshold_vw: float,
    threshold_bonf: float,
) -> CalibrationScenarioResult:
    """Simulate worst-case symmetric Rademacher ``Z in {0, 1}`` across Dual-Anchor."""
    eta = ONS_ETA
    lam_max = ONS_LAMBDA_MAX
    vw_rejections = 0
    naive_rejections = 0
    bonf_rejections = 0

    for _ in range(trials):
        a_main = 1.0
        lam_main = 0.0
        lw_main = 0.0
        a_anc = 1.0
        lam_anc = 0.0
        lw_anc = 0.0

        hit_vw = False
        hit_naive = False
        hit_bonf = False

        for _ in range(tasks):
            # Step 1: Draw symmetric worst-case bounded outcomes Z in {0.0, 1.0}.
            z_main = 0.0 if rng.random() < 0.5 else 1.0
            z_anc = 0.0 if rng.random() < 0.5 else 1.0

            # Step 2: Advance main ONS stream (Alg. 1).
            x_m = 0.5 - z_main
            m_m = 1.0 + lam_main * x_m
            lw_main += math.log(m_m)
            g_m = -x_m / m_m
            a_main += g_m * g_m
            lam_main = min(lam_max, max(0.0, lam_main - eta * g_m / a_main))

            # Step 3: Advance anchor ONS stream (Alg. 1).
            x_a = 0.5 - z_anc
            m_a = 1.0 + lam_anc * x_a
            lw_anc += math.log(m_a)
            g_a = -x_a / m_a
            a_anc += g_a * g_a
            lam_anc = min(lam_max, max(0.0, lam_anc - eta * g_a / a_anc))

            # Step 4: Evaluate Vovk-Wang (0.5/0.5), naive max, and Bonferroni max rules.
            e_m = _safe_exp(lw_main)
            e_a = _safe_exp(lw_anc)
            if not hit_vw and 0.5 * (e_m + e_a) >= threshold_vw:
                hit_vw = True
            e_max = e_m if e_m >= e_a else e_a
            if not hit_naive and e_max >= threshold_vw:
                hit_naive = True
            if not hit_bonf and e_max >= threshold_bonf:
                hit_bonf = True

        vw_rejections += int(hit_vw)
        naive_rejections += int(hit_naive)
        bonf_rejections += int(hit_bonf)

    vw_fwer = vw_rejections / trials
    naive_fwer = naive_rejections / trials
    bonf_fwer = bonf_rejections / trials
    naive_inflation_enforced = trials >= 5000
    passed = vw_fwer <= alpha and bonf_fwer <= alpha and (
        not naive_inflation_enforced or naive_fwer > alpha
    )

    return CalibrationScenarioResult(
        name="rademacher_null",
        description=(
            "Symmetric Rademacher Z in {0, 1} (p=0.5) comparing Dual-Anchor "
            "Vovk-Wang (0.5/0.5 >= 20), naive max (>= 20 trap), and Bonferroni (max >= 40)."
        ),
        trials=trials,
        tasks=tasks,
        vw_fwer=vw_fwer,
        naive_max_fwer=naive_fwer,
        bonferroni_fwer=bonf_fwer,
        passed=passed,
        details={
            "vw_rejections": vw_rejections,
            "naive_max_rejections": naive_rejections,
            "bonferroni_rejections": bonf_rejections,
            "naive_inflation_enforced": naive_inflation_enforced,
        },
    )


def _run_heavy_tailed_cost_null(
    rng: random.Random,
    *,
    trials: int,
    tasks: int,
    alpha: float,
    threshold_vw: float,
) -> CalibrationScenarioResult:
    """Simulate infinite-variance Student-t2 cost shocks clamped via ``map_z_cost``."""
    eta = ONS_ETA
    lam_max = ONS_LAMBDA_MAX
    vw_rejections = 0

    for _ in range(trials):
        a_main = 1.0
        lam_main = 0.0
        lw_main = 0.0
        a_anc = 1.0
        lam_anc = 0.0
        lw_anc = 0.0

        for _ in range(tasks):
            # Step 1: Sample symmetric Student-t(df=2) log-cost shocks for cand, base, anchor.
            s_cand = max(
                -15.0,
                min(15.0, rng.gauss(0.0, 1.0) / math.sqrt(rng.expovariate(0.5) / 2.0)),
            )
            s_base = max(
                -15.0,
                min(15.0, rng.gauss(0.0, 1.0) / math.sqrt(rng.expovariate(0.5) / 2.0)),
            )
            s_anc = max(
                -15.0,
                min(15.0, rng.gauss(0.0, 1.0) / math.sqrt(rng.expovariate(0.5) / 2.0)),
            )
            cost_cand = 0.05 * math.exp(s_cand)
            cost_base = 0.05 * math.exp(s_base)
            cost_anc = 0.05 * math.exp(s_anc)

            # Step 2: Map heavy-tailed cost ratios through map_z_cost (clamped [-ln 4, +ln 4]).
            z_main = map_z_cost(cost_cand, cost_base)
            z_anc = map_z_cost(cost_cand, cost_anc)

            # Step 3: Advance main and anchor ONS cost streams.
            x_m = 0.5 - z_main
            if x_m != 0.0:
                m_m = 1.0 + lam_main * x_m
                lw_main += math.log(m_m)
                g_m = -x_m / m_m
                a_main += g_m * g_m
                lam_main = min(lam_max, max(0.0, lam_main - eta * g_m / a_main))

            x_a = 0.5 - z_anc
            if x_a != 0.0:
                m_a = 1.0 + lam_anc * x_a
                lw_anc += math.log(m_a)
                g_a = -x_a / m_a
                a_anc += g_a * g_a
                lam_anc = min(lam_max, max(0.0, lam_anc - eta * g_a / a_anc))

            # Step 4: Stop early on false rejection under Dual-Anchor VW.
            if 0.5 * (_safe_exp(lw_main) + _safe_exp(lw_anc)) >= threshold_vw:
                vw_rejections += 1
                break

    vw_fwer = vw_rejections / trials
    return CalibrationScenarioResult(
        name="heavy_tailed_cost_null",
        description=(
            "Symmetric infinite-variance Student-t2 USD cost shocks mapped via map_z_cost "
            "with shared candidate across main & anchor."
        ),
        trials=trials,
        tasks=tasks,
        vw_fwer=vw_fwer,
        passed=vw_fwer <= alpha,
        details={"vw_rejections": vw_rejections},
    )


def _run_correlated_clustered_null(
    rng: random.Random,
    *,
    trials: int,
    tasks: int,
    alpha: float,
    threshold_vw: float,
) -> CalibrationScenarioResult:
    """Simulate clustered tasks with strongly correlated (pass, cost, crr) and shared cand."""
    eta = ONS_ETA
    lam_max = ONS_LAMBDA_MAX
    w_pass, w_cost, w_crr = VW_WEIGHTS
    vw_rejections = 0

    for _ in range(trials):
        a_pm = a_cm = a_rm = a_pa = a_ca = a_ra = 1.0
        l_pm = l_cm = l_rm = l_pa = l_ca = l_ra = 0.0
        w_pm = w_cm = w_rm = w_pa = w_ca = w_ra = 0.0

        p_cluster = 0.70
        cost_cluster = 0.05

        for task_idx in range(tasks):
            # Step 1: Refresh cluster difficulty every 5 tasks.
            if task_idx % 5 == 0:
                p_cluster = 0.45 + 0.45 * rng.random()
                cost_cluster = 0.03 + 0.15 * rng.random()

            # Step 2: Sample exchangeable (cand, base, anchor) with correlated (pass, cost, crr).
            u_c = rng.gauss(0.0, 1.0)
            y_c = 1.0 if (u_c < 1.2 and rng.random() < p_cluster) else 0.0
            c_c = cost_cluster * math.exp(0.6 * u_c + 0.2 * rng.gauss(0.0, 1.0))
            r_c = 0.70 if u_c > 1.0 else 1.0

            u_b = rng.gauss(0.0, 1.0)
            y_b = 1.0 if (u_b < 1.2 and rng.random() < p_cluster) else 0.0
            c_b = cost_cluster * math.exp(0.6 * u_b + 0.2 * rng.gauss(0.0, 1.0))
            r_b = 0.70 if u_b > 1.0 else 1.0

            u_a = rng.gauss(0.0, 1.0)
            y_a = 1.0 if (u_a < 1.2 and rng.random() < p_cluster) else 0.0
            c_a = cost_cluster * math.exp(0.6 * u_a + 0.2 * rng.gauss(0.0, 1.0))
            r_a = 0.70 if u_a > 1.0 else 1.0

            # Step 3: Map correlated outcomes onto bounded paired Z scores.
            zp_m = 0.5 * (1.0 + (y_c - y_b))
            zc_m = _fast_clamped_z_cost(c_c, c_b)
            zr_m = 0.5 * (1.0 + (r_c - r_b))

            zp_a = 0.5 * (1.0 + (y_c - y_a))
            zc_a = _fast_clamped_z_cost(c_c, c_a)
            zr_a = 0.5 * (1.0 + (r_c - r_a))

            # Step 4: Update all 6 ONS streams.
            if zp_m != 0.5:
                x = 0.5 - zp_m
                m = 1.0 + l_pm * x
                w_pm += math.log(m)
                g = -x / m
                a_pm += g * g
                l_pm = min(lam_max, max(0.0, l_pm - eta * g / a_pm))
            if zc_m != 0.5:
                x = 0.5 - zc_m
                m = 1.0 + l_cm * x
                w_cm += math.log(m)
                g = -x / m
                a_cm += g * g
                l_cm = min(lam_max, max(0.0, l_cm - eta * g / a_cm))
            if zr_m != 0.5:
                x = 0.5 - zr_m
                m = 1.0 + l_rm * x
                w_rm += math.log(m)
                g = -x / m
                a_rm += g * g
                l_rm = min(lam_max, max(0.0, l_rm - eta * g / a_rm))

            if zp_a != 0.5:
                x = 0.5 - zp_a
                m = 1.0 + l_pa * x
                w_pa += math.log(m)
                g = -x / m
                a_pa += g * g
                l_pa = min(lam_max, max(0.0, l_pa - eta * g / a_pa))
            if zc_a != 0.5:
                x = 0.5 - zc_a
                m = 1.0 + l_ca * x
                w_ca += math.log(m)
                g = -x / m
                a_ca += g * g
                l_ca = min(lam_max, max(0.0, l_ca - eta * g / a_ca))
            if zr_a != 0.5:
                x = 0.5 - zr_a
                m = 1.0 + l_ra * x
                w_ra += math.log(m)
                g = -x / m
                a_ra += g * g
                l_ra = min(lam_max, max(0.0, l_ra - eta * g / a_ra))

            # Step 5: Form Vovk-Wang composite and Dual-Anchor average.
            e_comp_main = (
                w_pass * _safe_exp(w_pm) + w_cost * _safe_exp(w_cm) + w_crr * _safe_exp(w_rm)
            )
            e_comp_anc = (
                w_pass * _safe_exp(w_pa) + w_cost * _safe_exp(w_ca) + w_crr * _safe_exp(w_ra)
            )
            if 0.5 * (e_comp_main + e_comp_anc) >= threshold_vw:
                vw_rejections += 1
                break

    vw_fwer = vw_rejections / trials
    return CalibrationScenarioResult(
        name="correlated_clustered_null",
        description=(
            "Clustered tasks (size 5) with strongly correlated (pass, cost, crr) metrics "
            "and shared candidate under Vovk-Wang 0.60/0.25/0.15 + Dual-Anchor 0.5/0.5."
        ),
        trials=trials,
        tasks=tasks,
        vw_fwer=vw_fwer,
        passed=vw_fwer <= alpha,
        details={"vw_rejections": vw_rejections, "cluster_size": 5},
    )


def _run_regressed_alternative(
    rng: random.Random,
    *,
    trials: int,
    tasks: int,
    threshold_vw: float,
) -> CalibrationScenarioResult:
    """Simulate a regressed candidate (pass drop + 1.7x cost + CRR rot) to verify power/savings."""
    eta = ONS_ETA
    lam_max = ONS_LAMBDA_MAX
    w_pass, w_cost, w_crr = VW_WEIGHTS

    detections = 0
    executed_tasks_list: list[int] = []
    stop_tasks_only: list[int] = []

    for _ in range(trials):
        a_pm = a_cm = a_rm = a_pa = a_ca = a_ra = 1.0
        l_pm = l_cm = l_rm = l_pa = l_ca = l_ra = 0.0
        w_pm = w_cm = w_rm = w_pa = w_ca = w_ra = 0.0

        executed = tasks
        for task_num in range(1, tasks + 1):
            # Step 1: Sample regressed candidate (56% pass, 1.7x cost, 80% CRR=1) vs 86% baselines.
            y_c = 1.0 if rng.random() < 0.56 else 0.0
            y_b = 1.0 if rng.random() < 0.86 else 0.0
            y_a = 1.0 if rng.random() < 0.86 else 0.0

            c_c = 0.085 * math.exp(0.25 * rng.gauss(0.0, 1.0))
            c_b = 0.050 * math.exp(0.25 * rng.gauss(0.0, 1.0))
            c_a = 0.050 * math.exp(0.25 * rng.gauss(0.0, 1.0))

            r_c = 1.0 if rng.random() < 0.80 else 0.68
            r_b = 1.0 if rng.random() < 0.96 else 0.75
            r_a = 1.0 if rng.random() < 0.96 else 0.75

            zp_m = 0.5 * (1.0 + (y_c - y_b))
            zc_m = _fast_clamped_z_cost(c_c, c_b)
            zr_m = 0.5 * (1.0 + (r_c - r_b))

            zp_a = 0.5 * (1.0 + (y_c - y_a))
            zc_a = _fast_clamped_z_cost(c_c, c_a)
            zr_a = 0.5 * (1.0 + (r_c - r_a))

            # Step 2: Advance all 6 ONS bettors.
            if zp_m != 0.5:
                x = 0.5 - zp_m
                m = 1.0 + l_pm * x
                w_pm += math.log(m)
                g = -x / m
                a_pm += g * g
                l_pm = min(lam_max, max(0.0, l_pm - eta * g / a_pm))
            if zc_m != 0.5:
                x = 0.5 - zc_m
                m = 1.0 + l_cm * x
                w_cm += math.log(m)
                g = -x / m
                a_cm += g * g
                l_cm = min(lam_max, max(0.0, l_cm - eta * g / a_cm))
            if zr_m != 0.5:
                x = 0.5 - zr_m
                m = 1.0 + l_rm * x
                w_rm += math.log(m)
                g = -x / m
                a_rm += g * g
                l_rm = min(lam_max, max(0.0, l_rm - eta * g / a_rm))

            if zp_a != 0.5:
                x = 0.5 - zp_a
                m = 1.0 + l_pa * x
                w_pa += math.log(m)
                g = -x / m
                a_pa += g * g
                l_pa = min(lam_max, max(0.0, l_pa - eta * g / a_pa))
            if zc_a != 0.5:
                x = 0.5 - zc_a
                m = 1.0 + l_ca * x
                w_ca += math.log(m)
                g = -x / m
                a_ca += g * g
                l_ca = min(lam_max, max(0.0, l_ca - eta * g / a_ca))
            if zr_a != 0.5:
                x = 0.5 - zr_a
                m = 1.0 + l_ra * x
                w_ra += math.log(m)
                g = -x / m
                a_ra += g * g
                l_ra = min(lam_max, max(0.0, l_ra - eta * g / a_ra))

            # Step 3: Trigger early stop immediately once E_dual >= threshold_vw.
            e_comp_main = (
                w_pass * _safe_exp(w_pm) + w_cost * _safe_exp(w_cm) + w_crr * _safe_exp(w_rm)
            )
            e_comp_anc = (
                w_pass * _safe_exp(w_pa) + w_cost * _safe_exp(w_ca) + w_crr * _safe_exp(w_ra)
            )
            if 0.5 * (e_comp_main + e_comp_anc) >= threshold_vw:
                detections += 1
                executed = task_num
                stop_tasks_only.append(task_num)
                break

        executed_tasks_list.append(executed)

    power = detections / trials
    mean_executed = statistics.fmean(executed_tasks_list)
    savings_pct = 100.0 * (1.0 - (mean_executed / tasks))
    passed = power >= 0.80 and 40.0 <= savings_pct <= 70.0

    return CalibrationScenarioResult(
        name="regressed_alternative",
        description=(
            "Regressed candidate (56% vs 86% pass, 1.7x cost, CRR drift) evaluated with "
            "Dual-Anchor Vovk-Wang early stopping."
        ),
        trials=trials,
        tasks=tasks,
        power=power,
        mean_stop_task=mean_executed,
        early_stop_savings_pct=savings_pct,
        passed=passed,
        details={
            "detections": detections,
            "median_executed_tasks": statistics.median(executed_tasks_list),
            "mean_detected_stop_task": (
                statistics.fmean(stop_tasks_only) if stop_tasks_only else None
            ),
        },
    )


def run_calibration(
    trials: int = 10000,
    tasks: int = 50,
    seed: int = 42,
    *,
    alpha: float = 0.05,
) -> CalibrationReport:
    """Run the 4-scenario Monte Carlo calibration suite using pure Python stdlib.

    Args:
        trials: Number of independent Monte Carlo trials per scenario (default ``10000``).
        tasks: Maximum number of paired evaluation tasks per trial (default ``50``).
        seed: Deterministic PRNG seed (default ``42``).
        alpha: Target family-wise Type-I error rate in ``(0.0, 1.0)`` (default ``0.05``).

    Returns:
        :class:`CalibrationReport` containing FWER, power, savings, and pass status.

    Raises:
        ValueError: If ``trials < 1``, ``tasks < 1``, ``seed`` is invalid, or ``alpha``
            is outside ``(0.0, 1.0)``.
    """
    # Step 1: Validate calibration parameters strictly.
    n_trials = _validate_positive_int(trials, name="trials")
    n_tasks = _validate_positive_int(tasks, name="tasks")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be a non-bool integer, got {seed!r}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError(f"alpha must be a finite float in (0.0, 1.0), got {alpha!r}")
    alpha_val = float(alpha)
    if not math.isfinite(alpha_val) or alpha_val <= 0.0 or alpha_val >= 1.0:
        raise ValueError(f"alpha must be in (0.0, 1.0), got {alpha!r}")

    threshold_vw = 1.0 / alpha_val
    threshold_bonf = 2.0 / alpha_val
    rng = random.Random(seed)
    start_time = time.perf_counter()

    # Step 2: Execute all three null scenarios and the regressed alternative scenario.
    rad = _run_rademacher_null(
        rng,
        trials=n_trials,
        tasks=n_tasks,
        alpha=alpha_val,
        threshold_vw=threshold_vw,
        threshold_bonf=threshold_bonf,
    )
    ht_cost = _run_heavy_tailed_cost_null(
        rng,
        trials=n_trials,
        tasks=n_tasks,
        alpha=alpha_val,
        threshold_vw=threshold_vw,
    )
    clustered = _run_correlated_clustered_null(
        rng,
        trials=n_trials,
        tasks=n_tasks,
        alpha=alpha_val,
        threshold_vw=threshold_vw,
    )
    regressed = _run_regressed_alternative(
        rng,
        trials=n_trials,
        tasks=n_tasks,
        threshold_vw=threshold_vw,
    )

    elapsed = round(time.perf_counter() - start_time, 4)
    all_passed = rad.passed and ht_cost.passed and clustered.passed and regressed.passed

    return CalibrationReport(
        trials=n_trials,
        tasks=n_tasks,
        seed=seed,
        alpha=alpha_val,
        threshold_vw=threshold_vw,
        threshold_bonferroni=threshold_bonf,
        elapsed_seconds=elapsed,
        rademacher_null=rad,
        heavy_tailed_cost_null=ht_cost,
        correlated_clustered_null=clustered,
        regressed_alternative=regressed,
        passed=all_passed,
    )


def _format_report_text(report: CalibrationReport) -> str:
    """Format a human-readable calibration summary table for stdout."""
    rad = report.rademacher_null
    ht = report.heavy_tailed_cost_null
    cl = report.correlated_clustered_null
    alt = report.regressed_alternative
    naive_note = (
        f"> {report.alpha:.2f}"
        if rad.details.get("naive_inflation_enforced", True)
        else "info; trials < 5000"
    )
    lines = [
        (
            f"KeelCI Monte Carlo Calibration "
            f"(trials={report.trials}, tasks={report.tasks}, seed={report.seed}, "
            f"alpha={report.alpha:.3f}, elapsed={report.elapsed_seconds:.2f}s)"
        ),
        "-" * 78,
        (
            f"[{'PASS' if rad.passed else 'FAIL'}] rademacher_null: "
            f"vw_fwer={rad.vw_fwer:.4f} (<= {report.alpha:.2f}), "
            f"naive_max_fwer={rad.naive_max_fwer:.4f} ({naive_note}), "
            f"bonferroni_fwer={rad.bonferroni_fwer:.4f} (<= {report.alpha:.2f})"
        ),
        (
            f"[{'PASS' if ht.passed else 'FAIL'}] heavy_tailed_cost_null: "
            f"vw_fwer={ht.vw_fwer:.4f} (<= {report.alpha:.2f})"
        ),
        (
            f"[{'PASS' if cl.passed else 'FAIL'}] correlated_clustered_null: "
            f"vw_fwer={cl.vw_fwer:.4f} (<= {report.alpha:.2f})"
        ),
        (
            f"[{'PASS' if alt.passed else 'FAIL'}] regressed_alternative: "
            f"power={alt.power:.4f} (>= 0.80), "
            f"mean_stop_task={alt.mean_stop_task:.2f}, "
            f"early_stop_savings={alt.early_stop_savings_pct:.2f}% (40-70%)"
        ),
        "-" * 78,
        f"Overall Calibration Gate: {'PASSED' if report.passed else 'FAILED'}",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running the KeelCI Monte Carlo calibration suite."""
    parser = argparse.ArgumentParser(
        description="Run KeelCI Paired ONS & Dual-Anchor Monte Carlo calibration."
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=10000,
        help="Number of Monte Carlo trials per scenario (default: 10000)",
    )
    parser.add_argument(
        "--tasks",
        type=int,
        default=50,
        help="Maximum number of paired tasks per trial (default: 50)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic PRNG seed (default: 42)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON calibration report",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        report = run_calibration(
            trials=args.trials,
            tasks=args.tasks,
            seed=args.seed,
        )
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(_format_report_text(report))

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
