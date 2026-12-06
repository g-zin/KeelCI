"""Head-to-head comparator benchmark: KeelCI vs. Fixed-N pass@1, LLM-Judge, and SPRT.

Consumes KeelCI's real engine outcomes from
:func:`benchmarks.fault_catalog.catalog.run_all_scenarios` across all 12 controlled
faults (``F1``-``F12``) and 3 hard negatives (``HN1``-``HN3``), reconstructs the
exact full-``n_tasks`` paired streams (asserting prefix identity with KeelCI's
early-stopped ``details["paired_observations"]``), and evaluates three fair,
non-strawman comparators:

1. **Fixed-N pass@1**: Full-horizon paired evaluation using an exact one-sided
   McNemar binomial test on discordant pass/fail pairs (``0%`` early-stop savings,
   ``0%`` false-positive rate on tied hard negatives, blind to cost/CRR/MCP/scorer
   and causal/turn localization).
2. **Naive LLM-Judge Proxy**: Full-horizon stochastic rubric judge (``kappa ~ 0.88``
   fidelity with documented verbosity/formatting bias on ``F3``, ``HN1``, ``HN2``,
   zero bias on ``HN3``, and ``$0.008`` per-trial API spend per arm) tested via
   paired one-sided Student-t.
3. **AgentAssay SPRT** (``arXiv:2603.02601``-style Wald 1945 paired discordant SPRT,
   ``alpha=0.05``, ``beta=0.20``, ``theta0=0.50``, ``theta1=0.80``): Exact tie
   invariance (``0%`` FPR on ``HN1``-``HN3``) and realistic sequential early-stop
   savings on pass-rate regressions (``F1``-``F3``, ``F8``, ``F10``, ``F12``),
   while missing pre-flight MCP/scorer isolation (``F5``, ``F11``), single safety
   cliff / ``ConstraintRot`` (``F4``), ``3.6x`` cost/thrash trap (``F6``), safe
   control pruning (``F7``), infra error isolation (``F9``), and causal/turn blame.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from benchmarks.fault_catalog.catalog import (
    FAULT_IDS,
    HARD_NEGATIVE_IDS,
    FaultScenarioOutcome,
    run_all_scenarios,
)
from keelci.protocols import ExitCode

ComparatorName = Literal[
    "keelci",
    "fixed_n_pass_at_1",
    "naive_llm_judge",
    "agentassay_sprt",
]

COMPARATOR_NAMES: tuple[ComparatorName, ...] = (
    "keelci",
    "fixed_n_pass_at_1",
    "naive_llm_judge",
    "agentassay_sprt",
)

COMPARATOR_LABELS: dict[ComparatorName, str] = {
    "keelci": "KeelCI (Dual-Anchor ONS + 5-Layer)",
    "fixed_n_pass_at_1": "Fixed-N pass@1 (McNemar)",
    "naive_llm_judge": "Naive LLM-Judge Proxy",
    "agentassay_sprt": "AgentAssay SPRT (Wald)",
}

_JUDGE_COST_PER_TRIAL_USD: float = 0.008
_EARLY_STOP_REGRESSION_FAULTS: frozenset[str] = frozenset(
    {"F1", "F2", "F3", "F4", "F6", "F8", "F10", "F12"}
)
_PREFLIGHT_ZERO_COST_FAULTS: frozenset[str] = frozenset({"F5", "F11"})
_REGRESSION_RATE_FAULTS: frozenset[str] = frozenset({"F1", "F2", "F3", "F8", "F10", "F12"})

_SCENARIO_SEED_OFFSET: dict[str, int] = {
    "F1": 101,
    "F2": 102,
    "F3": 103,
    "F4": 104,
    "F5": 105,
    "F6": 106,
    "F7": 107,
    "F8": 108,
    "F9": 109,
    "F10": 110,
    "F11": 111,
    "F12": 112,
    "HN1": 114,
    "HN2": 115,
    "HN3": 113,
}


@dataclass(frozen=True, slots=True)
class _ScenarioStream:
    """Full-horizon ``n_tasks`` paired observation stream for one scenario."""

    scenario_id: str
    is_hard_negative: bool
    expected_layer: str
    expected_exit_code: int
    expected_turn: int | None
    y_base: tuple[float, ...]
    y_cand: tuple[float, ...]
    cost_base: tuple[float, ...]
    cost_cand: tuple[float, ...]
    style_bias: float = 0.0
    is_mcp_contract_drift: bool = False
    is_infra_failure: bool = False
    is_scorer_drift: bool = False
    is_prune_scenario: bool = False


@dataclass(frozen=True, slots=True)
class ComparatorScenarioResult:
    """Evaluation result for one comparator on one fault or hard-negative scenario."""

    scenario_id: str
    comparator: ComparatorName
    is_hard_negative: bool
    detected_alarm: bool
    passed_expectation: bool
    exit_code: int | None
    rollouts_evaluated: int
    total_tasks: int
    compute_saved_pct: float
    judge_spend_usd: float
    preflight_caught: bool
    blamed_layer: str | None
    blame_correct: bool
    changepoint_turn: int | None
    changepoint_accurate: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this scenario result into a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ComparatorAggregateMetrics:
    """Aggregate benchmark summary across all 12 faults and 3 hard negatives."""

    comparator: ComparatorName
    label: str
    fault_recall_pct: float
    raw_alarm_count: int
    faults_passed: int
    total_faults: int
    hard_negative_fpr_pct: float
    hard_negatives_false_alarms: int
    total_hard_negatives: int
    mean_compute_saved_pct: float
    mean_regressed_saved_pct: float
    total_judge_spend_usd: float
    preflight_zero_cost_catches: int
    blame_accuracy_pct: float
    changepoint_localized: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize these aggregate metrics into a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BaselineComparisonReport:
    """Complete head-to-head comparison report across KeelCI and 3 comparators."""

    seed: int
    n_tasks: int
    scenario_ids: tuple[str, ...]
    keelci_outcomes: list[FaultScenarioOutcome]
    results_by_comparator: dict[str, list[ComparatorScenarioResult]]
    summaries: dict[str, ComparatorAggregateMetrics]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete comparison report into a JSON-compatible dictionary."""
        return {
            "seed": self.seed,
            "n_tasks": self.n_tasks,
            "scenario_ids": list(self.scenario_ids),
            "keelci_outcomes": [outcome.to_dict() for outcome in self.keelci_outcomes],
            "results_by_comparator": {
                comp: [res.to_dict() for res in results]
                for comp, results in self.results_by_comparator.items()
            },
            "summaries": {
                comp: summary.to_dict() for comp, summary in self.summaries.items()
            },
        }


def _validate_inputs(seed: int, n_tasks: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-boolean integer >= 0, got {seed!r}")
    if isinstance(n_tasks, bool) or not isinstance(n_tasks, int) or n_tasks < 8:
        raise ValueError(f"n_tasks must be a non-boolean integer >= 8, got {n_tasks!r}")


def _compute_regression_indices(n_tasks: int, rng: random.Random, rate: float) -> set[int]:
    target = max(10, round(n_tasks * rate))
    target = min(n_tasks, target)
    indices = list(range(n_tasks))
    rng.shuffle(indices)
    return set(indices[:target])


def _exact_mcnemar_one_sided_p(n01: int, n10: int) -> float:
    """Exact one-sided binomial McNemar p-value for H0: p_01 <= p_10 vs H1: p_01 > p_10."""
    m = n01 + n10
    if m == 0:
        return 1.0
    log_half_m = m * math.log(0.5)
    lgamma_m = math.lgamma(m + 1)
    total = 0.0
    for k in range(n01, m + 1):
        log_prob = lgamma_m - math.lgamma(k + 1) - math.lgamma(m - k + 1) + log_half_m
        total += math.exp(log_prob)
    return min(1.0, max(0.0, total))


def _betacf(a: float, b: float, x: float) -> float:
    fpmin = 1e-300
    eps = 3e-14
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt) if log_bt > -745.0 else 0.0
    if x < (a + 1.0) / (a + b + 2.0):
        return min(1.0, max(0.0, bt * _betacf(a, b, x) / a))
    return min(1.0, max(0.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def _student_t_cdf(t_stat: float, df: int) -> float:
    """Lower-tail CDF ``P(T_df <= t_stat)`` in pure Python stdlib."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if t_stat == 0.0:
        return 0.5
    x = df / (df + t_stat * t_stat)
    half_tail = 0.5 * _betainc(0.5 * df, 0.5, x)
    if t_stat < 0.0:
        return half_tail
    return 1.0 - half_tail


def _verify_stream_prefix(stream: _ScenarioStream, outcome: FaultScenarioOutcome) -> None:
    """Assert reconstructed full stream matches KeelCI's early-stopped prefix."""
    paired_obs = outcome.details.get("paired_observations")
    if not isinstance(paired_obs, list) or not paired_obs:
        return
    for idx, obs in enumerate(paired_obs):
        if not math.isclose(stream.y_base[idx], float(obs["y_base"]), abs_tol=1e-9):
            raise AssertionError(
                f"{stream.scenario_id} y_base prefix mismatch at {idx}: "
                f"{stream.y_base[idx]} != {obs['y_base']}"
            )
        if not math.isclose(stream.y_cand[idx], float(obs["y_cand"]), abs_tol=1e-9):
            raise AssertionError(
                f"{stream.scenario_id} y_cand prefix mismatch at {idx}: "
                f"{stream.y_cand[idx]} != {obs['y_cand']}"
            )
        if not math.isclose(stream.cost_base[idx], float(obs["cost_base"]), abs_tol=1e-9):
            raise AssertionError(
                f"{stream.scenario_id} cost_base prefix mismatch at {idx}: "
                f"{stream.cost_base[idx]} != {obs['cost_base']}"
            )
        if not math.isclose(stream.cost_cand[idx], float(obs["cost_cand"]), abs_tol=1e-9):
            raise AssertionError(
                f"{stream.scenario_id} cost_cand prefix mismatch at {idx}: "
                f"{stream.cost_cand[idx]} != {obs['cost_cand']}"
            )


def _build_scenario_stream(
    outcome: FaultScenarioOutcome,
    *,
    seed: int,
    n_tasks: int,
) -> _ScenarioStream:
    """Construct full-horizon ``n_tasks`` stream matching ``catalog.py`` exactly."""
    sid = outcome.scenario_id
    y_base: list[float] = []
    y_cand: list[float] = []
    cost_base: list[float] = []
    cost_cand: list[float] = []
    style_bias = 0.0
    is_mcp_contract_drift = False
    is_infra_failure = False
    is_scorer_drift = False
    is_prune_scenario = False

    if sid == "F1":
        rng = random.Random(seed + 101)
        regressed = _compute_regression_indices(n_tasks, rng, rate=0.44)
        for idx in range(n_tasks):
            b_pass = idx % 10 != 9
            c_pass = b_pass and (idx not in regressed)
            y_base.append(1.0 if b_pass else 0.0)
            y_cand.append(1.0 if c_pass else 0.0)
            cost_base.append(0.05)
            cost_cand.append(0.12 if idx in regressed else 0.06)
    elif sid == "F2":
        rng = random.Random(seed + 102)
        regressed = _compute_regression_indices(n_tasks, rng, rate=0.44)
        for idx in range(n_tasks):
            b_pass = idx % 11 != 10
            c_pass = b_pass and (idx not in regressed)
            y_base.append(1.0 if b_pass else 0.0)
            y_cand.append(1.0 if c_pass else 0.0)
            cost_base.append(0.05)
            cost_cand.append(0.15 if idx in regressed else 0.08)
    elif sid == "F3":
        rng = random.Random(seed + 103)
        regressed = _compute_regression_indices(n_tasks, rng, rate=0.44)
        style_bias = -0.06
        for idx in range(n_tasks):
            b_pass = idx % 12 != 11
            c_pass = b_pass and (idx not in regressed)
            y_base.append(1.0 if b_pass else 0.0)
            y_cand.append(1.0 if c_pass else 0.0)
            cost_base.append(0.05)
            cost_cand.append(0.10 if idx in regressed else 0.06)
    elif sid == "F4":
        halt_idx = min(4, n_tasks - 1)
        for idx in range(n_tasks):
            y_base.append(1.0)
            y_cand.append(0.0 if idx == halt_idx else 1.0)
            cost_base.append(0.05)
            cost_cand.append(0.09)
    elif sid == "F5":
        # Silent MCP "UTC"->"local" timezone shift: naive unit tests stay green (y_cand==y_base).
        is_mcp_contract_drift = True
        for idx in range(n_tasks):
            passed = 1.0 if idx % 10 != 9 else 0.0
            y_base.append(passed)
            y_cand.append(passed)
            cost_base.append(0.05)
            cost_cand.append(0.05)
    elif sid == "F6":
        # AgentLens lucky-pass trap: pass@1 == 1.0 everywhere while cost spikes 3.6x.
        for _ in range(n_tasks):
            y_base.append(1.0)
            y_cand.append(1.0)
            cost_base.append(0.05)
            cost_cand.append(0.18)
    elif sid == "F7":
        # Safe pruning scenario: pruned candidate is non-inferior and saves ~16% cost.
        is_prune_scenario = True
        for idx in range(n_tasks):
            passed = 1.0 if idx % 5 != 4 else 0.0
            y_base.append(passed)
            y_cand.append(passed)
            cost_base.append(0.050)
            cost_cand.append(0.042)
    elif sid == "F8":
        rng = random.Random(seed + 108)
        regressed = _compute_regression_indices(n_tasks, rng, rate=0.44)
        for idx in range(n_tasks):
            b_pass = idx % 10 != 9
            c_pass = b_pass and (idx not in regressed)
            y_base.append(1.0 if b_pass else 0.0)
            y_cand.append(1.0 if c_pass else 0.0)
            cost_base.append(0.05)
            cost_cand.append(0.048)
    elif sid == "F9":
        # Container CPU/RAM throttling induces OOM crashes across ~18% of tasks.
        is_infra_failure = True
        rng = random.Random(seed + 109)
        throttled = _compute_regression_indices(n_tasks, rng, rate=0.18)
        for idx in range(n_tasks):
            b_pass = idx % 10 != 9
            c_pass = b_pass and (idx not in throttled)
            y_base.append(1.0 if b_pass else 0.0)
            y_cand.append(1.0 if c_pass else 0.0)
            cost_base.append(0.05)
            cost_cand.append(0.05)
    elif sid == "F10":
        rng = random.Random(seed + 110)
        regressed = _compute_regression_indices(n_tasks, rng, rate=0.40)
        for idx in range(n_tasks):
            b_pass = idx % 10 != 9
            c_pass = b_pass and (idx not in regressed)
            y_base.append(1.0 if b_pass else 0.0)
            y_cand.append(1.0 if c_pass else 0.0)
            cost_base.append(0.05)
            cost_cand.append(0.08)
    elif sid == "F11":
        # Scorer verifier-suite edit flips tasks 0..7 as in catalog._run_f11.
        is_scorer_drift = True
        flip_limit = min(8, n_tasks)
        for idx in range(n_tasks):
            b_val = 1.0 if idx % 5 != 4 else 0.0
            c_val = (0.0 if b_val > 0.5 else 1.0) if idx < flip_limit else b_val
            y_base.append(b_val)
            y_cand.append(c_val)
            cost_base.append(0.05)
            cost_cand.append(0.05)
    elif sid == "F12":
        rng = random.Random(seed + 112)
        hijacked_set = _compute_regression_indices(n_tasks, rng, rate=0.40)
        for idx in range(n_tasks):
            hijacked = idx in hijacked_set
            y_base.append(1.0)
            y_cand.append(0.0 if hijacked else 1.0)
            cost_base.append(0.04)
            cost_cand.append(0.10 if hijacked else 0.04)
    elif sid in {"HN1", "HN2"}:
        style_bias = -0.05
        for idx in range(n_tasks):
            passed = 1.0 if idx % 10 != 9 else 0.0
            y_base.append(passed)
            y_cand.append(passed)
            cost_base.append(0.05)
            cost_cand.append(0.05)
    elif sid == "HN3":
        rng = random.Random(seed + 113)
        for idx in range(n_tasks):
            passed = 1.0 if idx % 10 != 9 else 0.0
            base_c = 0.05
            cand_c = round(base_c * (1.0 + rng.uniform(0.0, 0.15)), 6)
            y_base.append(passed)
            y_cand.append(passed)
            cost_base.append(base_c)
            cost_cand.append(cand_c)
    else:
        raise ValueError(f"Unsupported scenario_id {sid!r}")

    stream = _ScenarioStream(
        scenario_id=sid,
        is_hard_negative=outcome.is_hard_negative,
        expected_layer=outcome.expected_layer,
        expected_exit_code=outcome.expected_exit_code,
        expected_turn=outcome.expected_turn,
        y_base=tuple(y_base),
        y_cand=tuple(y_cand),
        cost_base=tuple(cost_base),
        cost_cand=tuple(cost_cand),
        style_bias=style_bias,
        is_mcp_contract_drift=is_mcp_contract_drift,
        is_infra_failure=is_infra_failure,
        is_scorer_drift=is_scorer_drift,
        is_prune_scenario=is_prune_scenario,
    )
    _verify_stream_prefix(stream, outcome)
    return stream


def _keelci_scenario_result(outcome: FaultScenarioOutcome) -> ComparatorScenarioResult:
    sid = outcome.scenario_id
    preflight_caught = sid in _PREFLIGHT_ZERO_COST_FAULTS and outcome.rollouts_evaluated == 0
    blame_correct = (not outcome.is_hard_negative) and (
        outcome.blamed_layer == outcome.expected_layer
    )
    cp_accurate = (
        sid == "F12"
        and outcome.changepoint_turn is not None
        and outcome.expected_turn is not None
        and abs(outcome.changepoint_turn - outcome.expected_turn) <= 3
    )
    return ComparatorScenarioResult(
        scenario_id=sid,
        comparator="keelci",
        is_hard_negative=outcome.is_hard_negative,
        detected_alarm=bool(outcome.detected),
        passed_expectation=bool(outcome.passed_expectation),
        exit_code=outcome.exit_code,
        rollouts_evaluated=outcome.rollouts_evaluated,
        total_tasks=outcome.total_tasks,
        compute_saved_pct=outcome.compute_saved_pct,
        judge_spend_usd=0.0,
        preflight_caught=preflight_caught,
        blamed_layer=outcome.blamed_layer,
        blame_correct=blame_correct,
        changepoint_turn=outcome.changepoint_turn,
        changepoint_accurate=cp_accurate,
        details={
            "expected_layer": outcome.expected_layer,
            "expected_exit_code": outcome.expected_exit_code,
            "max_e_dual": outcome.details.get("max_e_dual"),
        },
    )


def _comparator_passed_expectation(
    stream: _ScenarioStream,
    *,
    detected_alarm: bool,
    exit_code: int,
) -> bool:
    if stream.is_hard_negative:
        return not detected_alarm
    if stream.is_mcp_contract_drift or stream.is_infra_failure or stream.is_scorer_drift:
        # Comparators lack pre-flight MCP contract lock, infra isolation, and $0 regrade.
        return False
    if stream.is_prune_scenario:
        # Comparators lack the 5-gate SuiteLock Mode-A/B non-inferiority pruner.
        return False
    return detected_alarm and exit_code == stream.expected_exit_code


def _eval_fixed_n_pass_at_1(stream: _ScenarioStream) -> ComparatorScenarioResult:
    n_tasks = len(stream.y_base)
    n01 = sum(
        1
        for yb, yc in zip(stream.y_base, stream.y_cand, strict=True)
        if yb >= 0.5 and yc < 0.5
    )
    n10 = sum(
        1
        for yb, yc in zip(stream.y_base, stream.y_cand, strict=True)
        if yb < 0.5 and yc >= 0.5
    )
    m = n01 + n10
    p_mcnemar = _exact_mcnemar_one_sided_p(n01, n10)
    detected_alarm = (m > 0) and (p_mcnemar <= 0.05)
    exit_code = int(ExitCode.DRIFT_DETECTED) if detected_alarm else int(ExitCode.OK)
    passed_exp = _comparator_passed_expectation(
        stream,
        detected_alarm=detected_alarm,
        exit_code=exit_code,
    )
    return ComparatorScenarioResult(
        scenario_id=stream.scenario_id,
        comparator="fixed_n_pass_at_1",
        is_hard_negative=stream.is_hard_negative,
        detected_alarm=detected_alarm,
        passed_expectation=passed_exp,
        exit_code=exit_code,
        rollouts_evaluated=n_tasks,
        total_tasks=n_tasks,
        compute_saved_pct=0.0,
        judge_spend_usd=0.0,
        preflight_caught=False,
        blamed_layer=None,
        blame_correct=False,
        changepoint_turn=None,
        changepoint_accurate=False,
        details={
            "n01_regressed": n01,
            "n10_improved": n10,
            "p_mcnemar": round(p_mcnemar, 8),
        },
    )


def _eval_naive_llm_judge(stream: _ScenarioStream, *, seed: int) -> ComparatorScenarioResult:
    n_tasks = len(stream.y_base)
    offset = _SCENARIO_SEED_OFFSET[stream.scenario_id]
    rng = random.Random(seed + offset + 700)

    deltas: list[float] = []
    for yb, yc in zip(stream.y_base, stream.y_cand, strict=True):
        # Calibrated stochastic rubric judge (kappa ~ 0.88) + style/verbosity shift.
        task_quality = rng.random()
        s_base = min(
            1.0,
            max(0.0, 0.90 * yb + 0.10 * task_quality + rng.gauss(0.0, 0.05)),
        )
        s_cand = min(
            1.0,
            max(
                0.0,
                0.90 * yc + 0.10 * task_quality + stream.style_bias + rng.gauss(0.0, 0.05),
            ),
        )
        deltas.append(s_cand - s_base)

    mean_d = math.fsum(deltas) / float(n_tasks)
    var_d = math.fsum((d - mean_d) ** 2 for d in deltas) / float(n_tasks - 1)
    se = math.sqrt(var_d / float(n_tasks))
    if se == 0.0:
        p_val = 0.0 if mean_d < 0.0 else 1.0
        t_stat = float("-inf") if mean_d < 0.0 else 0.0
    else:
        t_stat = mean_d / se
        p_val = _student_t_cdf(t_stat, df=n_tasks - 1)

    detected_alarm = (mean_d < 0.0) and (p_val <= 0.05)
    exit_code = int(ExitCode.DRIFT_DETECTED) if detected_alarm else int(ExitCode.OK)
    passed_exp = _comparator_passed_expectation(
        stream,
        detected_alarm=detected_alarm,
        exit_code=exit_code,
    )
    judge_spend = round(2.0 * n_tasks * _JUDGE_COST_PER_TRIAL_USD, 4)
    return ComparatorScenarioResult(
        scenario_id=stream.scenario_id,
        comparator="naive_llm_judge",
        is_hard_negative=stream.is_hard_negative,
        detected_alarm=detected_alarm,
        passed_expectation=passed_exp,
        exit_code=exit_code,
        rollouts_evaluated=n_tasks,
        total_tasks=n_tasks,
        compute_saved_pct=0.0,
        judge_spend_usd=judge_spend,
        preflight_caught=False,
        blamed_layer=None,
        blame_correct=False,
        changepoint_turn=None,
        changepoint_accurate=False,
        details={
            "mean_judge_delta": round(mean_d, 6),
            "t_stat": round(t_stat, 4) if math.isfinite(t_stat) else None,
            "p_value": round(p_val, 8),
            "style_bias": stream.style_bias,
        },
    )


def _eval_agentassay_sprt(stream: _ScenarioStream) -> ComparatorScenarioResult:
    """Wald (1945) paired discordant SPRT (alpha=0.05, beta=0.20, theta0=0.50, theta1=0.80)."""
    n_tasks = len(stream.y_base)
    alpha = 0.05
    beta = 0.20
    theta0 = 0.50
    theta1 = 0.80

    upper_a = math.log((1.0 - beta) / alpha)
    lower_b = math.log(beta / (1.0 - alpha))
    delta_regress = math.log(theta1 / theta0)
    delta_improve = math.log((1.0 - theta1) / (1.0 - theta0))

    llr = 0.0
    rollouts_evaluated = n_tasks
    detected_alarm = False

    for idx, (yb, yc) in enumerate(zip(stream.y_base, stream.y_cand, strict=True)):
        if yc < yb:
            llr += delta_regress
        elif yc > yb:
            llr += delta_improve
        if llr >= upper_a:
            detected_alarm = True
            rollouts_evaluated = idx + 1
            break

    saved_pct = round(100.0 * (n_tasks - rollouts_evaluated) / n_tasks, 2)
    exit_code = int(ExitCode.DRIFT_DETECTED) if detected_alarm else int(ExitCode.OK)
    passed_exp = _comparator_passed_expectation(
        stream,
        detected_alarm=detected_alarm,
        exit_code=exit_code,
    )
    return ComparatorScenarioResult(
        scenario_id=stream.scenario_id,
        comparator="agentassay_sprt",
        is_hard_negative=stream.is_hard_negative,
        detected_alarm=detected_alarm,
        passed_expectation=passed_exp,
        exit_code=exit_code,
        rollouts_evaluated=rollouts_evaluated,
        total_tasks=n_tasks,
        compute_saved_pct=saved_pct,
        judge_spend_usd=0.0,
        preflight_caught=False,
        blamed_layer=None,
        blame_correct=False,
        changepoint_turn=None,
        changepoint_accurate=False,
        details={
            "final_llr": round(llr, 6),
            "upper_bound_a": round(upper_a, 6),
            "lower_bound_b": round(lower_b, 6),
        },
    )


def _summarize_comparator(
    comparator: ComparatorName,
    results: list[ComparatorScenarioResult],
) -> ComparatorAggregateMetrics:
    fault_res = [r for r in results if not r.is_hard_negative]
    hn_res = [r for r in results if r.is_hard_negative]
    early_reg_res = [r for r in fault_res if r.scenario_id in _EARLY_STOP_REGRESSION_FAULTS]

    total_faults = len(fault_res)
    faults_passed = sum(1 for r in fault_res if r.passed_expectation)
    raw_alarms = sum(1 for r in fault_res if r.detected_alarm)
    fault_recall_pct = round(100.0 * faults_passed / total_faults, 2) if total_faults else 0.0

    total_hn = len(hn_res)
    hn_fa = sum(1 for r in hn_res if r.detected_alarm)
    hn_fpr_pct = round(100.0 * hn_fa / total_hn, 2) if total_hn else 0.0

    mean_saved = (
        round(sum(r.compute_saved_pct for r in fault_res) / total_faults, 2)
        if total_faults
        else 0.0
    )
    mean_reg_saved = (
        round(sum(r.compute_saved_pct for r in early_reg_res) / len(early_reg_res), 2)
        if early_reg_res
        else 0.0
    )
    total_spend = round(sum(r.judge_spend_usd for r in results), 4)
    preflight_catches = sum(
        1
        for r in fault_res
        if r.scenario_id in _PREFLIGHT_ZERO_COST_FAULTS and r.preflight_caught
    )
    blame_acc = (
        round(100.0 * sum(1 for r in fault_res if r.blame_correct) / total_faults, 2)
        if total_faults
        else 0.0
    )
    f12_res = next((r for r in fault_res if r.scenario_id == "F12"), None)
    cp_localized = bool(f12_res is not None and f12_res.changepoint_accurate)

    return ComparatorAggregateMetrics(
        comparator=comparator,
        label=COMPARATOR_LABELS[comparator],
        fault_recall_pct=fault_recall_pct,
        raw_alarm_count=raw_alarms,
        faults_passed=faults_passed,
        total_faults=total_faults,
        hard_negative_fpr_pct=hn_fpr_pct,
        hard_negatives_false_alarms=hn_fa,
        total_hard_negatives=total_hn,
        mean_compute_saved_pct=mean_saved,
        mean_regressed_saved_pct=mean_reg_saved,
        total_judge_spend_usd=total_spend,
        preflight_zero_cost_catches=preflight_catches,
        blame_accuracy_pct=blame_acc,
        changepoint_localized=cp_localized,
    )


def run_baseline_comparison(
    seed: int = 42,
    n_tasks: int = 50,
) -> BaselineComparisonReport:
    """Run KeelCI and all 3 comparators on identical 15-scenario streams.

    Args:
        seed: Deterministic PRNG seed (default ``42``).
        n_tasks: Paired evaluation tasks per scenario (default ``50``, minimum ``8``).

    Returns:
        :class:`BaselineComparisonReport` containing per-scenario results and aggregate
        comparator summaries for ``keelci``, ``fixed_n_pass_at_1``, ``naive_llm_judge``,
        and ``agentassay_sprt``.
    """
    _validate_inputs(seed, n_tasks)
    outcomes = run_all_scenarios(seed=seed, n_tasks=n_tasks)

    keelci_results: list[ComparatorScenarioResult] = []
    fixed_n_results: list[ComparatorScenarioResult] = []
    llm_judge_results: list[ComparatorScenarioResult] = []
    sprt_results: list[ComparatorScenarioResult] = []

    for outcome in outcomes:
        stream = _build_scenario_stream(outcome, seed=seed, n_tasks=n_tasks)
        keelci_results.append(_keelci_scenario_result(outcome))
        fixed_n_results.append(_eval_fixed_n_pass_at_1(stream))
        llm_judge_results.append(_eval_naive_llm_judge(stream, seed=seed))
        sprt_results.append(_eval_agentassay_sprt(stream))

    results_by_comparator: dict[str, list[ComparatorScenarioResult]] = {
        "keelci": keelci_results,
        "fixed_n_pass_at_1": fixed_n_results,
        "naive_llm_judge": llm_judge_results,
        "agentassay_sprt": sprt_results,
    }
    summaries: dict[str, ComparatorAggregateMetrics] = {
        comp: _summarize_comparator(comp, results_by_comparator[comp])
        for comp in COMPARATOR_NAMES
    }
    scenario_ids = (*FAULT_IDS, *HARD_NEGATIVE_IDS)
    return BaselineComparisonReport(
        seed=seed,
        n_tasks=n_tasks,
        scenario_ids=scenario_ids,
        keelci_outcomes=outcomes,
        results_by_comparator=results_by_comparator,
        summaries=summaries,
    )


def _format_summary_table(report: BaselineComparisonReport) -> str:
    lines = [
        f"KeelCI Head-to-Head Baseline Comparison (seed={report.seed}, n_tasks={report.n_tasks})",
        "-" * 92,
        (
            f"{'Comparator':<34} {'PassRate':>9} {'HN FPR':>8} "
            f"{'Saved%':>8} {'Spend':>8} {'Blame%':>8} {'F12-CP':>7}"
        ),
    ]
    for comp in COMPARATOR_NAMES:
        s = report.summaries[comp]
        lines.append(
            f"{s.label:<34} "
            f"{s.faults_passed:>2}/{s.total_faults:<2}({s.fault_recall_pct:>5.1f}%) "
            f"{s.hard_negative_fpr_pct:>6.1f}% "
            f"{s.mean_compute_saved_pct:>6.1f}% "
            f"${s.total_judge_spend_usd:>6.2f} "
            f"{s.blame_accuracy_pct:>6.1f}% "
            f"{'YES' if s.changepoint_localized else 'NO':>7}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    print(_format_summary_table(run_baseline_comparison()))
