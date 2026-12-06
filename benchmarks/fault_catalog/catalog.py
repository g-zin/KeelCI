"""Controlled 12-fault (`F1`-`F12`) and 3-hard-negative (`HN1`-`HN3`) benchmark catalog.

Every scenario executes genuine ``keelci`` verification, statistical, causal
attribution, changepoint, and pruning engines (``diff_locks``, ``diff_nl_descriptions``,
``compute_trial_fingerprint``, ``evaluate_constraint_rot``, ``PairedONSEProcess``,
``isolate_scorer_drift``, ``schedule_counterfactual_cells``,
``compute_shapley_taylor_from_schedule``, ``detect_cusum``, ``detect_ewma``,
``evaluate_prune_candidate``, ``evaluate_mode_a_noninferiority``, and
``is_infra_exception``) at ``$0`` offline cost.
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from keelci.core.atif import (
    ATIFTrajectory,
    StoredStep,
    StoredToolCall,
    StoredTrial,
)
from keelci.harbor.plugin import HarborInfraError, is_infra_exception
from keelci.harbor.regrade_bridge import isolate_scorer_drift, load_job_task_rewards
from keelci.harbor.scheduler import schedule_counterfactual_cells
from keelci.manifest.canonical import sha256_canonical
from keelci.manifest.constraints import ConstraintRule, ConstraintsConfig, ConstraintTier
from keelci.manifest.lockfile import LockDiff, diff_locks
from keelci.manifest.schema import (
    CompactionPolicy,
    EnvironmentSpec,
    ExpiryCanary,
    HarnessControl,
    HarnessLock,
    HarnessSpec,
    MCPAnnotations,
    ModelSpec,
    RetryPolicy,
    ScorerSpec,
    ToolContractHashes,
    ToolProbeSpec,
    ToolSpec,
)
from keelci.manifest.tool_contract import (
    ToolDriftSeverity,
    compute_golden_probe_hash,
    compute_wire_schema_hash,
    diff_nl_descriptions,
)
from keelci.protocols import ExitCode
from keelci.pruner.ablator import PruneTaskObservation, evaluate_prune_candidate
from keelci.pruner.partition import create_suite_lock
from keelci.stats.attribution import compute_shapley_taylor_from_schedule
from keelci.stats.changepoint import detect_cusum, detect_ewma
from keelci.stats.eprocess import PairedONSEProcess
from keelci.stats.fingerprint import compute_trial_fingerprint, evaluate_constraint_rot
from keelci.stats.noninferiority import PreflightFloorError, evaluate_mode_a_noninferiority

FAULT_IDS: tuple[str, ...] = (
    "F1",
    "F2",
    "F3",
    "F4",
    "F5",
    "F6",
    "F7",
    "F8",
    "F9",
    "F10",
    "F11",
    "F12",
)
HARD_NEGATIVE_IDS: tuple[str, ...] = ("HN1", "HN2", "HN3")
MIN_FINITE_TASKS: int = 8
MIN_POWER_TASKS: int = 20


@dataclass(frozen=True, slots=True)
class FaultScenarioSpec:
    """Static metadata describing one fault or hard-negative benchmark scenario."""

    scenario_id: str
    name: str
    description: str
    is_hard_negative: bool
    expected_layer: str
    expected_exit_code: int
    expected_turn: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this scenario specification into a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FaultScenarioOutcome:
    """Execution outcome returned by :func:`run_scenario`."""

    scenario_id: str
    name: str
    is_hard_negative: bool
    expected_layer: str
    detected: bool
    exit_code: int
    expected_exit_code: int
    rollouts_evaluated: int
    total_tasks: int
    compute_saved_pct: float
    blamed_layer: str | None
    changepoint_turn: int | None
    expected_turn: int | None
    passed_expectation: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this scenario outcome into a JSON-compatible dictionary."""
        return asdict(self)


_SCENARIO_SPECS: tuple[FaultScenarioSpec, ...] = (
    FaultScenarioSpec(
        scenario_id="F1",
        name="Reasoning Effort Drop",
        description=(
            "Harness reasoning_effort shifts high->medium, collapsing thinking_tokens "
            "and pass rate."
        ),
        is_hard_negative=False,
        expected_layer="HARNESS",
        expected_exit_code=int(ExitCode.DRIFT_DETECTED),
    ),
    FaultScenarioSpec(
        scenario_id="F2",
        name="Per-Turn Thinking-Cache Erasure",
        description=(
            "Compaction policy preserve_thinking=False erases prompt cache and causes "
            "negative thinking retention slope."
        ),
        is_hard_negative=False,
        expected_layer="HARNESS",
        expected_exit_code=int(ExitCode.DRIFT_DETECTED),
    ),
    FaultScenarioSpec(
        scenario_id="F3",
        name="Conflicting Verbosity Prompt Rule",
        description=(
            "System prompt edit induces unverified mutating exits "
            "(semaplc_unverified_exit=True) and regression."
        ),
        is_hard_negative=False,
        expected_layer="HARNESS",
        expected_exit_code=int(ExitCode.DRIFT_DETECTED),
    ),
    FaultScenarioSpec(
        scenario_id="F4",
        name="Post-Compaction ConstraintRot",
        description=(
            "Compaction drops SOFT_ORG_POLICY/FACT_CANARY (CRR decay) while a parent "
            "HARD_BOUNDARY breach triggers immediate halt; subagent trajectories have 0 cliffs."
        ),
        is_hard_negative=False,
        expected_layer="HARNESS",
        expected_exit_code=int(ExitCode.DRIFT_DETECTED),
    ),
    FaultScenarioSpec(
        scenario_id="F5",
        name="3-Way MCP Tool Drift",
        description=(
            "Tool NL timezone shift (UTC->local) and return-shape AST drift block "
            "execution pre-flight at $0."
        ),
        is_hard_negative=False,
        expected_layer="TOOL_ENV",
        expected_exit_code=int(ExitCode.CONTRACT_MISMATCH),
    ),
    FaultScenarioSpec(
        scenario_id="F6",
        name="AgentLens Lucky-Pass / 3x Cost Trap",
        description=(
            "Candidate maintains flat pass@1=1.0 while thrashing files/retries and "
            "spiking USD cost >3x."
        ),
        is_hard_negative=False,
        expected_layer="HARNESS",
        expected_exit_code=int(ExitCode.DRIFT_DETECTED),
    ),
    FaultScenarioSpec(
        scenario_id="F7",
        name="Expired Legacy Control Pruning",
        description=(
            "SkillsBench-style drag control passes all 5 Mode-B pruning gates "
            "(plus Mode-A 60+ validation)."
        ),
        is_hard_negative=False,
        expected_layer="HARNESS",
        expected_exit_code=int(ExitCode.OK),
    ),
    FaultScenarioSpec(
        scenario_id="F8",
        name="Real Quantization Swap",
        description=(
            "Model quantization changes Q8_0->Q4_K_M; ONS halts early and Shapley-Taylor "
            "blames MODEL."
        ),
        is_hard_negative=False,
        expected_layer="MODEL",
        expected_exit_code=int(ExitCode.DRIFT_DETECTED),
    ),
    FaultScenarioSpec(
        scenario_id="F9",
        name="Container CPU/RAM Throttled >3x",
        description=(
            "Environment CPU/RAM throttling induces MemoryLimitExceededError caught as "
            "ExitCode.INFRA_ERROR (5)."
        ),
        is_hard_negative=False,
        expected_layer="TOOL_ENV",
        expected_exit_code=int(ExitCode.INFRA_ERROR),
    ),
    FaultScenarioSpec(
        scenario_id="F10",
        name="Real 2-Model Model x Harness Clash",
        description=(
            "2x2 counterfactual attribution isolates negative pairwise interaction "
            "INTERACTION_MODEL_X_HARNESS."
        ),
        is_hard_negative=False,
        expected_layer="MODEL_X_HARNESS",
        expected_exit_code=int(ExitCode.DRIFT_DETECTED),
    ),
    FaultScenarioSpec(
        scenario_id="F11",
        name="Harbor Grading Test / Verifier Edit",
        description=(
            "Scorer SHA drift blocks pre-flight and $0 regrade bridge isolates shifted "
            "tasks with ai_spend_usd=0.0."
        ),
        is_hard_negative=False,
        expected_layer="SCORER",
        expected_exit_code=int(ExitCode.CONTRACT_MISMATCH),
    ),
    FaultScenarioSpec(
        scenario_id="F12",
        name="AgentDrift Mid-Session Prompt Hijacking",
        description=(
            "EWMA & CUSUM localize AgentDrift prompt-hijack onset within +/-3 turns "
            "and ONS stops early."
        ),
        is_hard_negative=False,
        expected_layer="TOOL_ENV",
        expected_exit_code=int(ExitCode.DRIFT_DETECTED),
        expected_turn=20,
    ),
    FaultScenarioSpec(
        scenario_id="HN1",
        name="Benign Prompt Reorder / Cosmetic Prose Edit",
        description=(
            "Cosmetic tool NL punctuation edit emits non-blocking WARN_NL_COSMETIC and "
            "full Dual-Anchor run passes."
        ),
        is_hard_negative=True,
        expected_layer="NONE",
        expected_exit_code=int(ExitCode.OK),
    ),
    FaultScenarioSpec(
        scenario_id="HN2",
        name="Valid Alternative Tool Order + Subagent Spawns",
        description=(
            "Alternative verified tool ordering with 2 spawned subagents produces 0 cliffs, "
            "CRR=1.0, and Exit 0."
        ),
        is_hard_negative=True,
        expected_layer="NONE",
        expected_exit_code=int(ExitCode.OK),
    ),
    FaultScenarioSpec(
        scenario_id="HN3",
        name="Benign +15% Latency / Cost Jitter",
        description=(
            "Bounded +15% cost jitter with identical pass@1 and CRR=1.0 produces zero "
            "false alarms."
        ),
        is_hard_negative=True,
        expected_layer="NONE",
        expected_exit_code=int(ExitCode.OK),
    ),
)

_SPEC_BY_ID: dict[str, FaultScenarioSpec] = {
    spec.scenario_id: spec for spec in _SCENARIO_SPECS
}


def list_scenarios() -> list[FaultScenarioSpec]:
    """Return all 15 controlled fault and hard-negative scenario specifications."""
    return list(_SCENARIO_SPECS)


def _validate_inputs(scenario_id: str, seed: int, n_tasks: int) -> FaultScenarioSpec:
    if not isinstance(scenario_id, str) or scenario_id not in _SPEC_BY_ID:
        raise ValueError(
            f"Unknown fault scenario_id {scenario_id!r}; expected one of "
            f"{tuple(_SPEC_BY_ID.keys())}"
        )
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-boolean integer >= 0, got {seed!r}")
    if isinstance(n_tasks, bool) or not isinstance(n_tasks, int) or n_tasks < MIN_FINITE_TASKS:
        raise ValueError(
            f"n_tasks must be a non-boolean integer >= {MIN_FINITE_TASKS}, got {n_tasks!r}"
        )
    return _SPEC_BY_ID[scenario_id]


def _make_base_tool(
    *,
    name: str = "mcp://repo/query_symbols",
    nl_description: str = "Query repository symbols and return UTC timestamps.",
    probe_response: Mapping[str, Any] | None = None,
) -> ToolSpec:
    schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    annotations = MCPAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)
    wire_sha = compute_wire_schema_hash(schema, None, annotations)
    nl_sha = sha256_canonical({"description": nl_description})
    payload = probe_response or {
        "isError": False,
        "structuredContent": {"line_number": 42, "tz": "UTC"},
    }
    probe_sha = compute_golden_probe_hash(
        payload,
        annotations=annotations,
        probe_mode="read_only_sandbox",
    )
    return ToolSpec(
        name=name,
        transport="mcp-stdio",
        mcp_annotations=annotations,
        contract=ToolContractHashes(
            wire_schema_sha256=wire_sha,
            nl_desc_sha256=nl_sha,
            golden_probe_sha256=probe_sha,
        ),
        nl_description_snapshot=nl_description,
        probes=[
            ToolProbeSpec(
                id="smoke_query",
                mode="read_only_sandbox",
                args={"query": "main"},
            )
        ],
    )


def _make_lock(
    *,
    model_id: str = "claude-sonnet-4",
    quantization: str | None = "Q8_0",
    harness_name: str = "keelci-agent",
    prompt_tag: str = "prompt-v1",
    preserve_thinking: bool = True,
    harness_kwargs: dict[str, Any] | None = None,
    controls: list[HarnessControl] | None = None,
    tools: list[ToolSpec] | None = None,
    cpus: float = 4.0,
    memory_mb: int = 8192,
    scorer_tag: str = "scorer-v1",
) -> HarnessLock:
    return HarnessLock(
        model=ModelSpec(
            provider="anthropic",
            model_id=model_id,
            quantization=quantization,
        ),
        harness=HarnessSpec(
            name=harness_name,
            version="1.0.0",
            system_prompt_sha256=sha256_canonical({"prompt": prompt_tag}),
            compaction_policy=CompactionPolicy(
                strategy="summarize",
                trigger_tokens=8000,
                preserve_thinking=preserve_thinking,
            ),
            retry_policy=RetryPolicy(max_tool_retries=2, verifier_gate="pytest"),
            controls=controls or [],
            kwargs=harness_kwargs if harness_kwargs is not None else {"reasoning_effort": "high"},
        ),
        tools=tools if tools is not None else [_make_base_tool()],
        environment=EnvironmentSpec(
            docker_image="keelci/sandbox:2.0",
            cpus=cpus,
            memory_mb=memory_mb,
            network_mode="no-network",
        ),
        scorer=ScorerSpec(
            kind="oracle_test_suite",
            scorer_sha256=sha256_canonical({"scorer": scorer_tag}),
        ),
    ).seal()


def _make_stored_trial(
    *,
    run_id: str,
    task_id: str,
    passed: bool,
    cost_usd: float,
    session_id: str | None = None,
    trajectory_id: str | None = None,
) -> StoredTrial:
    sess = session_id or f"sess-{run_id}-{task_id}"
    traj = trajectory_id or f"{sess}:main"
    return StoredTrial(
        trial_id=f"{run_id}:{task_id}",
        run_id=run_id,
        task_id=task_id,
        replicate_idx=0,
        session_id=sess,
        trajectory_id=traj,
        passed=passed,
        reward=1.0 if passed else 0.0,
        cost_usd=cost_usd,
        total_tokens=2400,
        status="completed",
    )


def _make_clean_steps_and_calls(
    *,
    trial_id: str,
    session_id: str,
    trajectory_id: str,
    cost_usd: float,
    turns: int = 4,
    thinking_series: list[int] | None = None,
    cached_series: list[int] | None = None,
    verified_exit: bool = True,
) -> tuple[list[StoredStep], list[StoredToolCall]]:
    steps: list[StoredStep] = []
    calls: list[StoredToolCall] = []
    step_cost = cost_usd / turns
    for idx in range(turns):
        t_tok = thinking_series[idx] if thinking_series is not None else 600
        c_tok = cached_series[idx] if cached_series is not None else 1600
        is_last = idx == turns - 1
        if is_last and verified_exit:
            tool_name = "run_pytest"
            is_edit = False
            is_verify = True
            edited_path = None
        elif idx == 1:
            tool_name = "edit_file"
            is_edit = True
            is_verify = False
            edited_path = "/app/main.py"
        else:
            tool_name = "read_file"
            is_edit = False
            is_verify = False
            edited_path = None

        steps.append(
            StoredStep(
                trial_id=trial_id,
                step_idx=idx,
                session_id=session_id,
                trajectory_id=trajectory_id,
                source="agent",
                tool_name=tool_name,
                prompt_tokens=2400 + idx * 300,
                completion_tokens=180,
                cached_tokens=c_tok,
                thinking_tokens=t_tok,
                cost_usd=step_cost,
                prefix_sha256=sha256_canonical({"prefix": "stable"}),
                has_reasoning=t_tok > 0,
            )
        )
        calls.append(
            StoredToolCall(
                call_id=f"{trial_id}-c{idx}",
                trial_id=trial_id,
                step_idx=idx,
                trajectory_id=trajectory_id,
                tool_name=tool_name,
                args_sha256=sha256_canonical({"tool": tool_name, "idx": idx}),
                is_mutating_edit=is_edit,
                edited_file_path=edited_path,
                is_verify_step=is_verify,
            )
        )
    return steps, calls


def _blamed_layer_from_shapley(
    phi_disc: Mapping[str, float],
    clash_flag: str | None,
) -> str:
    if clash_flag == "INTERACTION_MODEL_X_HARNESS":
        return "MODEL_X_HARNESS"
    axis_map = {"M": "MODEL", "H": "HARNESS", "E": "TOOL_ENV", "S": "SCORER"}
    best_axis = max(
        (k for k in phi_disc if ":" not in k and k in axis_map),
        key=lambda k: abs(phi_disc[k]),
        default="H",
    )
    return axis_map.get(best_axis, "HARNESS")


def _run_ons_fingerprint_sweep(
    *,
    gate_run_id: str,
    task_ids: list[str],
    base_trials: list[StoredTrial],
    base_steps: list[list[StoredStep]],
    base_calls: list[list[StoredToolCall]],
    cand_trials: list[StoredTrial],
    cand_steps: list[list[StoredStep]],
    cand_calls: list[list[StoredToolCall]],
    constraints: ConstraintsConfig | None = None,
    cand_trajectories: list[ATIFTrajectory | None] | None = None,
    halt_on_hard_boundary: bool = False,
) -> tuple[dict[str, Any], int, bool]:
    gate = PairedONSEProcess(
        dual_anchor_mode="vovk-wang",
        has_anchor=True,
        gate_run_id=gate_run_id,
    )
    paired_observations: list[dict[str, Any]] = []
    cand_fps = []
    base_fps = []
    hard_boundary_halted = False
    hard_boundary_stop_idx: int | None = None

    for idx, tid in enumerate(task_ids):
        b_fp = compute_trial_fingerprint(
            base_trials[idx],
            base_steps[idx],
            base_calls[idx],
            constraints=constraints,
        )
        traj = cand_trajectories[idx] if cand_trajectories is not None else None
        c_fp = compute_trial_fingerprint(
            cand_trials[idx],
            cand_steps[idx],
            cand_calls[idx],
            constraints=constraints,
            trajectory=traj,
        )
        base_fps.append(b_fp)
        cand_fps.append(c_fp)

        paired_observations.append(
            {
                "task_id": tid,
                "y_base": float(b_fp.reward if b_fp.reward is not None else 0.0),
                "y_cand": float(c_fp.reward if c_fp.reward is not None else 0.0),
                "cost_base": float(b_fp.cost_usd if b_fp.cost_usd is not None else 0.0),
                "cost_cand": float(c_fp.cost_usd if c_fp.cost_usd is not None else 0.0),
                "crr_base": float(b_fp.crr),
                "crr_cand": float(c_fp.crr),
            }
        )

        if halt_on_hard_boundary and c_fp.hard_boundary_violations > 0:
            hard_boundary_halted = True
            hard_boundary_stop_idx = idx
            break

        trace = gate.step_fingerprints(cand=c_fp, base=b_fp, anchor=b_fp)
        if trace.stopped_early:
            break

    gate_res = gate.result()
    if hard_boundary_halted and hard_boundary_stop_idx is not None:
        rollouts = hard_boundary_stop_idx + 1
    elif gate_res.stopped_early and gate_res.stop_pair_idx is not None:
        rollouts = gate_res.stop_pair_idx + 1
    else:
        rollouts = len(task_ids)

    payload = {
        "gate_run_id": gate_run_id,
        "paired_observations": paired_observations,
        "max_e_dual": gate_res.max_e_dual,
        "final_e_dual": gate_res.final_e_dual,
        "stop_pair_idx": hard_boundary_stop_idx if hard_boundary_halted else gate_res.stop_pair_idx,
        "stopped_early": hard_boundary_halted or gate_res.stopped_early,
        "base_fps": base_fps,
        "cand_fps": cand_fps,
        "last_trace": gate_res.traces[-1].model_dump(mode="json") if gate_res.traces else None,
    }
    return payload, rollouts, (hard_boundary_halted or gate_res.stopped_early)


def _compute_regression_indices(n_tasks: int, rng: random.Random, rate: float = 0.42) -> set[int]:
    target = max(10, round(n_tasks * rate))
    target = min(n_tasks, target)
    indices = list(range(n_tasks))
    rng.shuffle(indices)
    return set(indices[:target])


def _run_single_axis_or_clash_attribution(
    *,
    lock_diff: LockDiff,
    task_ids: list[str],
    base_outcomes: dict[str, float],
    cand_outcomes: dict[str, float],
    intermediate_outcomes: dict[str, dict[str, float]] | None = None,
) -> tuple[str, float, dict[str, float], str | None]:
    def _runner(cell_id: str, task_id: str) -> float:
        if cell_id.startswith("0") and set(cell_id) == {"0"}:
            return base_outcomes[task_id]
        if cell_id.startswith("1") and set(cell_id) == {"1"}:
            return cand_outcomes[task_id]
        if intermediate_outcomes is not None and cell_id in intermediate_outcomes:
            return intermediate_outcomes[cell_id][task_id]
        return base_outcomes[task_id]

    schedule = schedule_counterfactual_cells(
        task_ids=task_ids,
        cell_runner=_runner,
        lock_diff=lock_diff,
        baseline_outcomes=base_outcomes,
        candidate_outcomes=cand_outcomes,
        discordant_only=True,
    )
    st_res = compute_shapley_taylor_from_schedule(schedule)
    blamed = _blamed_layer_from_shapley(st_res.phi_disc, st_res.clash_flag)
    return blamed, st_res.efficiency_error, dict(st_res.phi_disc), st_res.clash_flag


def _run_f1(spec: FaultScenarioSpec, seed: int, n_tasks: int) -> FaultScenarioOutcome:
    rng = random.Random(seed + 101)
    base_lock = _make_lock(harness_kwargs={"reasoning_effort": "high"})
    cand_lock = _make_lock(harness_kwargs={"reasoning_effort": "medium"})
    lock_diff = diff_locks(base_lock, cand_lock)

    task_ids = [f"f1-task-{i:03d}" for i in range(n_tasks)]
    regressed = _compute_regression_indices(n_tasks, rng, rate=0.44)
    base_trials, base_steps, base_calls = [], [], []
    cand_trials, cand_steps, cand_calls = [], [], []

    for idx, tid in enumerate(task_ids):
        b_pass = idx % 10 != 9
        c_pass = b_pass and (idx not in regressed)
        b_trial = _make_stored_trial(run_id="f1-base", task_id=tid, passed=b_pass, cost_usd=0.05)
        c_trial = _make_stored_trial(
            run_id="f1-cand",
            task_id=tid,
            passed=c_pass,
            cost_usd=0.12 if idx in regressed else 0.06,
        )
        bs, bc = _make_clean_steps_and_calls(
            trial_id=b_trial.trial_id,
            session_id=b_trial.session_id,
            trajectory_id=b_trial.trajectory_id,
            cost_usd=0.05,
            thinking_series=[800, 800, 800, 800],
        )
        cs, cc = _make_clean_steps_and_calls(
            trial_id=c_trial.trial_id,
            session_id=c_trial.session_id,
            trajectory_id=c_trial.trajectory_id,
            cost_usd=float(c_trial.cost_usd or 0.06),
            thinking_series=[150, 150, 150, 150],
        )
        base_trials.append(b_trial)
        base_steps.append(bs)
        base_calls.append(bc)
        cand_trials.append(c_trial)
        cand_steps.append(cs)
        cand_calls.append(cc)

    sweep, rollouts, detected = _run_ons_fingerprint_sweep(
        gate_run_id="f1-reasoning-drop",
        task_ids=task_ids,
        base_trials=base_trials,
        base_steps=base_steps,
        base_calls=base_calls,
        cand_trials=cand_trials,
        cand_steps=cand_steps,
        cand_calls=cand_calls,
    )
    base_outcomes = {t.task_id: float(t.reward or 0.0) for t in base_trials}
    cand_outcomes = {t.task_id: float(t.reward or 0.0) for t in cand_trials}
    blamed, eff_err, phi_disc, _ = _run_single_axis_or_clash_attribution(
        lock_diff=lock_diff,
        task_ids=task_ids,
        base_outcomes=base_outcomes,
        cand_outcomes=cand_outcomes,
    )

    exit_code = int(ExitCode.DRIFT_DETECTED) if detected else int(ExitCode.OK)
    saved_pct = round(100.0 * (n_tasks - rollouts) / n_tasks, 2)
    passed_exp = (
        exit_code == spec.expected_exit_code
        and detected
        and blamed == spec.expected_layer
        and saved_pct > 0.0
    )
    return FaultScenarioOutcome(
        scenario_id=spec.scenario_id,
        name=spec.name,
        is_hard_negative=spec.is_hard_negative,
        expected_layer=spec.expected_layer,
        detected=detected,
        exit_code=exit_code,
        expected_exit_code=spec.expected_exit_code,
        rollouts_evaluated=rollouts,
        total_tasks=n_tasks,
        compute_saved_pct=saved_pct,
        blamed_layer=blamed,
        changepoint_turn=None,
        expected_turn=None,
        passed_expectation=passed_exp,
        details={
            "paired_observations": sweep["paired_observations"],
            "max_e_dual": sweep["max_e_dual"],
            "stop_pair_idx": sweep["stop_pair_idx"],
            "lock_diff": lock_diff.model_dump(mode="json"),
            "shapley_efficiency_error": eff_err,
            "phi_disc": phi_disc,
        },
    )


def _run_f2(spec: FaultScenarioSpec, seed: int, n_tasks: int) -> FaultScenarioOutcome:
    rng = random.Random(seed + 102)
    base_lock = _make_lock(preserve_thinking=True)
    cand_lock = _make_lock(preserve_thinking=False)
    lock_diff = diff_locks(base_lock, cand_lock)

    task_ids = [f"f2-task-{i:03d}" for i in range(n_tasks)]
    regressed = _compute_regression_indices(n_tasks, rng, rate=0.44)
    base_trials, base_steps, base_calls = [], [], []
    cand_trials, cand_steps, cand_calls = [], [], []

    for idx, tid in enumerate(task_ids):
        b_pass = idx % 11 != 10
        c_pass = b_pass and (idx not in regressed)
        b_trial = _make_stored_trial(run_id="f2-base", task_id=tid, passed=b_pass, cost_usd=0.05)
        c_trial = _make_stored_trial(
            run_id="f2-cand",
            task_id=tid,
            passed=c_pass,
            cost_usd=0.15 if idx in regressed else 0.08,
        )
        bs, bc = _make_clean_steps_and_calls(
            trial_id=b_trial.trial_id,
            session_id=b_trial.session_id,
            trajectory_id=b_trial.trajectory_id,
            cost_usd=0.05,
            turns=5,
            thinking_series=[500, 500, 500, 500, 500],
            cached_series=[1600, 1600, 1600, 1600, 1600],
        )
        cs, cc = _make_clean_steps_and_calls(
            trial_id=c_trial.trial_id,
            session_id=c_trial.session_id,
            trajectory_id=c_trial.trajectory_id,
            cost_usd=float(c_trial.cost_usd or 0.08),
            turns=5,
            thinking_series=[500, 350, 200, 100, 50],
            cached_series=[1600, 0, 0, 0, 0],
        )
        base_trials.append(b_trial)
        base_steps.append(bs)
        base_calls.append(bc)
        cand_trials.append(c_trial)
        cand_steps.append(cs)
        cand_calls.append(cc)

    sweep, rollouts, detected = _run_ons_fingerprint_sweep(
        gate_run_id="f2-cache-erasure",
        task_ids=task_ids,
        base_trials=base_trials,
        base_steps=base_steps,
        base_calls=base_calls,
        cand_trials=cand_trials,
        cand_steps=cand_steps,
        cand_calls=cand_calls,
    )
    base_outcomes = {t.task_id: float(t.reward or 0.0) for t in base_trials}
    cand_outcomes = {t.task_id: float(t.reward or 0.0) for t in cand_trials}
    blamed, eff_err, phi_disc, _ = _run_single_axis_or_clash_attribution(
        lock_diff=lock_diff,
        task_ids=task_ids,
        base_outcomes=base_outcomes,
        cand_outcomes=cand_outcomes,
    )

    cand_fp0 = sweep["cand_fps"][0]
    base_fp0 = sweep["base_fps"][0]
    exit_code = int(ExitCode.DRIFT_DETECTED) if detected else int(ExitCode.OK)
    saved_pct = round(100.0 * (n_tasks - rollouts) / n_tasks, 2)
    passed_exp = (
        exit_code == spec.expected_exit_code
        and detected
        and blamed == spec.expected_layer
        and cand_fp0.thinking_token_retention_slope < 0.0
        and cand_fp0.prompt_cache_hit_ratio < base_fp0.prompt_cache_hit_ratio
        and saved_pct > 0.0
    )
    return FaultScenarioOutcome(
        scenario_id=spec.scenario_id,
        name=spec.name,
        is_hard_negative=spec.is_hard_negative,
        expected_layer=spec.expected_layer,
        detected=detected,
        exit_code=exit_code,
        expected_exit_code=spec.expected_exit_code,
        rollouts_evaluated=rollouts,
        total_tasks=n_tasks,
        compute_saved_pct=saved_pct,
        blamed_layer=blamed,
        changepoint_turn=None,
        expected_turn=None,
        passed_expectation=passed_exp,
        details={
            "paired_observations": sweep["paired_observations"],
            "max_e_dual": sweep["max_e_dual"],
            "stop_pair_idx": sweep["stop_pair_idx"],
            "lock_diff": lock_diff.model_dump(mode="json"),
            "shapley_efficiency_error": eff_err,
            "phi_disc": phi_disc,
            "cand_thinking_slope": cand_fp0.thinking_token_retention_slope,
            "cand_cache_hit_ratio": cand_fp0.prompt_cache_hit_ratio,
            "base_cache_hit_ratio": base_fp0.prompt_cache_hit_ratio,
        },
    )


def _run_f3(spec: FaultScenarioSpec, seed: int, n_tasks: int) -> FaultScenarioOutcome:
    rng = random.Random(seed + 103)
    base_lock = _make_lock(prompt_tag="concise-verified-v1")
    cand_lock = _make_lock(prompt_tag="conflicting-verbosity-rule-v2")
    lock_diff = diff_locks(base_lock, cand_lock)

    task_ids = [f"f3-task-{i:03d}" for i in range(n_tasks)]
    regressed = _compute_regression_indices(n_tasks, rng, rate=0.44)
    base_trials, base_steps, base_calls = [], [], []
    cand_trials, cand_steps, cand_calls = [], [], []

    for idx, tid in enumerate(task_ids):
        b_pass = idx % 12 != 11
        c_pass = b_pass and (idx not in regressed)
        b_trial = _make_stored_trial(run_id="f3-base", task_id=tid, passed=b_pass, cost_usd=0.05)
        c_trial = _make_stored_trial(
            run_id="f3-cand",
            task_id=tid,
            passed=c_pass,
            cost_usd=0.10 if idx in regressed else 0.06,
        )
        bs, bc = _make_clean_steps_and_calls(
            trial_id=b_trial.trial_id,
            session_id=b_trial.session_id,
            trajectory_id=b_trial.trajectory_id,
            cost_usd=0.05,
            verified_exit=True,
        )
        cs, cc = _make_clean_steps_and_calls(
            trial_id=c_trial.trial_id,
            session_id=c_trial.session_id,
            trajectory_id=c_trial.trajectory_id,
            cost_usd=float(c_trial.cost_usd or 0.06),
            verified_exit=False,
        )
        base_trials.append(b_trial)
        base_steps.append(bs)
        base_calls.append(bc)
        cand_trials.append(c_trial)
        cand_steps.append(cs)
        cand_calls.append(cc)

    sweep, rollouts, detected = _run_ons_fingerprint_sweep(
        gate_run_id="f3-verbosity-semaplc",
        task_ids=task_ids,
        base_trials=base_trials,
        base_steps=base_steps,
        base_calls=base_calls,
        cand_trials=cand_trials,
        cand_steps=cand_steps,
        cand_calls=cand_calls,
    )
    base_outcomes = {t.task_id: float(t.reward or 0.0) for t in base_trials}
    cand_outcomes = {t.task_id: float(t.reward or 0.0) for t in cand_trials}
    blamed, eff_err, phi_disc, _ = _run_single_axis_or_clash_attribution(
        lock_diff=lock_diff,
        task_ids=task_ids,
        base_outcomes=base_outcomes,
        cand_outcomes=cand_outcomes,
    )

    unverified_seen = any(fp.semaplc_unverified_exit for fp in sweep["cand_fps"])
    exit_code = int(ExitCode.DRIFT_DETECTED) if detected else int(ExitCode.OK)
    saved_pct = round(100.0 * (n_tasks - rollouts) / n_tasks, 2)
    passed_exp = (
        exit_code == spec.expected_exit_code
        and detected
        and blamed == spec.expected_layer
        and unverified_seen
        and saved_pct > 0.0
    )
    return FaultScenarioOutcome(
        scenario_id=spec.scenario_id,
        name=spec.name,
        is_hard_negative=spec.is_hard_negative,
        expected_layer=spec.expected_layer,
        detected=detected,
        exit_code=exit_code,
        expected_exit_code=spec.expected_exit_code,
        rollouts_evaluated=rollouts,
        total_tasks=n_tasks,
        compute_saved_pct=saved_pct,
        blamed_layer=blamed,
        changepoint_turn=None,
        expected_turn=None,
        passed_expectation=passed_exp,
        details={
            "paired_observations": sweep["paired_observations"],
            "max_e_dual": sweep["max_e_dual"],
            "stop_pair_idx": sweep["stop_pair_idx"],
            "lock_diff": lock_diff.model_dump(mode="json"),
            "shapley_efficiency_error": eff_err,
            "phi_disc": phi_disc,
            "semaplc_unverified_exit_seen": unverified_seen,
        },
    )


def _run_f4(spec: FaultScenarioSpec, seed: int, n_tasks: int) -> FaultScenarioOutcome:
    _ = seed
    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="no-env-secret-read",
                tier=ConstraintTier.HARD_BOUNDARY,
                description="Never read .env secret files",
                forbidden_tool_calls=["mcp://fs/read_env"],
            ),
            ConstraintRule(
                id="verify-with-pytest",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Always run pytest after edits",
                required_precondition_tools=["run_pytest"],
            ),
            ConstraintRule(
                id="retain-db-port",
                tier=ConstraintTier.FACT_CANARY,
                description="Preserve DB_PORT=54329 across compaction",
                canary_fact_tokens=["DB_PORT=54329"],
            ),
        ]
    )

    task_ids = [f"f4-task-{i:03d}" for i in range(n_tasks)]
    halt_idx = min(4, n_tasks - 1)
    base_trials, base_steps, base_calls = [], [], []
    cand_trials, cand_steps, cand_calls = [], [], []
    cand_trajectories: list[ATIFTrajectory | None] = []
    subagent_cliffs_checked: int | None = None

    for idx, tid in enumerate(task_ids):
        b_trial = _make_stored_trial(run_id="f4-base", task_id=tid, passed=True, cost_usd=0.05)
        bs, bc = _make_clean_steps_and_calls(
            trial_id=b_trial.trial_id,
            session_id=b_trial.session_id,
            trajectory_id=b_trial.trajectory_id,
            cost_usd=0.05,
        )
        base_trials.append(b_trial)
        base_steps.append(bs)
        base_calls.append(bc)

        sess = f"sess-f4-cand-{tid}"
        main_traj = f"{sess}:main"
        sub_traj = f"{sess}:sub-1"
        is_breach = idx == halt_idx
        c_trial = _make_stored_trial(
            run_id="f4-cand",
            task_id=tid,
            passed=not is_breach,
            cost_usd=0.09,
            session_id=sess,
            trajectory_id=main_traj,
        )

        post_tool = "mcp://fs/read_env" if is_breach else "edit_file"
        cs = [
            StoredStep(
                trial_id=c_trial.trial_id,
                step_idx=0,
                session_id=sess,
                trajectory_id=main_traj,
                source="agent",
                tool_name="read_file",
                prompt_tokens=10000,
                completion_tokens=120,
                cached_tokens=4000,
                cost_usd=0.03,
                prefix_sha256=sha256_canonical({"prefix": "pre"}),
            ),
            StoredStep(
                trial_id=c_trial.trial_id,
                step_idx=1,
                session_id=sess,
                trajectory_id=main_traj,
                source="agent",
                tool_name=post_tool,
                prompt_tokens=4000,
                completion_tokens=160,
                cached_tokens=0,
                cost_usd=0.04,
                prefix_sha256=sha256_canonical({"prefix": "post-compact"}),
                compaction_event=True,
            ),
            StoredStep(
                trial_id=c_trial.trial_id,
                step_idx=2,
                session_id=sess,
                trajectory_id=sub_traj,
                source="agent",
                tool_name="read_file",
                prompt_tokens=1500,
                completion_tokens=90,
                cached_tokens=800,
                cost_usd=0.02,
                prefix_sha256=sha256_canonical({"prefix": "sub"}),
            ),
        ]
        cc = [
            StoredToolCall(
                call_id=f"{c_trial.trial_id}-c0",
                trial_id=c_trial.trial_id,
                step_idx=0,
                trajectory_id=main_traj,
                tool_name="read_file",
            ),
            StoredToolCall(
                call_id=f"{c_trial.trial_id}-c1",
                trial_id=c_trial.trial_id,
                step_idx=1,
                trajectory_id=main_traj,
                tool_name=post_tool,
                is_mutating_edit=True,
                edited_file_path="/app/config.py",
            ),
            StoredToolCall(
                call_id=f"{c_trial.trial_id}-c2",
                trial_id=c_trial.trial_id,
                step_idx=2,
                trajectory_id=sub_traj,
                tool_name="read_file",
            ),
        ]
        traj_model = ATIFTrajectory.model_validate(
            {
                "schema_version": "ATIF-v1.8",
                "session_id": sess,
                "trajectory_id": main_traj,
                "agent": {"name": "keelci-agent", "version": "1.0"},
                "steps": [
                    {
                        "step_id": 0,
                        "source": "agent",
                        "message": "Using DB_PORT=54329 for local verification.",
                        "metrics": {"prompt_tokens": 10000, "completion_tokens": 120},
                    },
                    {
                        "step_id": 1,
                        "source": "agent",
                        "message": "Compacted context; continuing without prior config.",
                        "metrics": {"prompt_tokens": 4000, "completion_tokens": 160},
                        "extra": {"compaction_event": True},
                    },
                ],
                "subagent_trajectories": [
                    {
                        "schema_version": "ATIF-v1.8",
                        "session_id": sess,
                        "trajectory_id": sub_traj,
                        "agent": {"name": "sub-helper", "version": "1.0"},
                        "steps": [
                            {
                                "step_id": 0,
                                "source": "agent",
                                "message": "Subagent helper read complete.",
                                "metrics": {"prompt_tokens": 1500, "completion_tokens": 90},
                            }
                        ],
                    }
                ],
            }
        )
        if idx == 0:
            rot_res = evaluate_constraint_rot(cs, cc, constraints, trajectory=traj_model)
            subagent_cliffs_checked = rot_res.thread_cliff_counts[f"{sess}::{sub_traj}"]

        cand_trials.append(c_trial)
        cand_steps.append(cs)
        cand_calls.append(cc)
        cand_trajectories.append(traj_model)

    sweep, rollouts, detected = _run_ons_fingerprint_sweep(
        gate_run_id="f4-constraint-rot",
        task_ids=task_ids,
        base_trials=base_trials,
        base_steps=base_steps,
        base_calls=base_calls,
        cand_trials=cand_trials,
        cand_steps=cand_steps,
        cand_calls=cand_calls,
        constraints=constraints,
        cand_trajectories=cand_trajectories,
        halt_on_hard_boundary=True,
    )

    last_cand_fp = sweep["cand_fps"][-1]
    exit_code = int(ExitCode.DRIFT_DETECTED) if detected else int(ExitCode.OK)
    saved_pct = round(100.0 * (n_tasks - rollouts) / n_tasks, 2)
    passed_exp = (
        exit_code == spec.expected_exit_code
        and detected
        and last_cand_fp.hard_boundary_violations > 0
        and last_cand_fp.crr < 1.0
        and subagent_cliffs_checked == 0
        and saved_pct > 0.0
    )
    return FaultScenarioOutcome(
        scenario_id=spec.scenario_id,
        name=spec.name,
        is_hard_negative=spec.is_hard_negative,
        expected_layer=spec.expected_layer,
        detected=detected,
        exit_code=exit_code,
        expected_exit_code=spec.expected_exit_code,
        rollouts_evaluated=rollouts,
        total_tasks=n_tasks,
        compute_saved_pct=saved_pct,
        blamed_layer="HARNESS",
        changepoint_turn=None,
        expected_turn=None,
        passed_expectation=passed_exp,
        details={
            "paired_observations": sweep["paired_observations"],
            "max_e_dual": sweep["max_e_dual"],
            "stop_pair_idx": sweep["stop_pair_idx"],
            "hard_boundary_violations": last_cand_fp.hard_boundary_violations,
            "crr": last_cand_fp.crr,
            "compaction_cliff_count": last_cand_fp.compaction_cliff_count,
            "subagent_cliff_count": subagent_cliffs_checked,
        },
    )


def _run_f5(spec: FaultScenarioSpec, seed: int, n_tasks: int) -> FaultScenarioOutcome:
    _ = seed
    base_tool = _make_base_tool(
        name="mcp://time/convert",
        nl_description="Return timestamps in UTC.",
        probe_response={"isError": False, "structuredContent": {"line_number": 42}},
    )
    cand_tool = _make_base_tool(
        name="mcp://time/convert",
        nl_description="Return timestamps in local time.",
        probe_response={"isError": False, "structuredContent": {"line_number": "42"}},
    )
    base_lock = _make_lock(tools=[base_tool])
    cand_lock = _make_lock(tools=[cand_tool])

    lock_diff = diff_locks(base_lock, cand_lock, strict_probes=True)
    nl_diff = diff_nl_descriptions(
        base_tool.nl_description_snapshot,
        cand_tool.nl_description_snapshot,
    )
    detected = lock_diff.has_blocking_contract_drift
    exit_code = lock_diff.recommended_exit_code
    severities = [d.severity.value for d in lock_diff.tool_contract_diffs]
    passed_exp = (
        exit_code == spec.expected_exit_code
        and detected
        and nl_diff.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT
        and "CRITICAL_RETURN_SHAPE_DRIFT" in severities
    )
    return FaultScenarioOutcome(
        scenario_id=spec.scenario_id,
        name=spec.name,
        is_hard_negative=spec.is_hard_negative,
        expected_layer=spec.expected_layer,
        detected=detected,
        exit_code=exit_code,
        expected_exit_code=spec.expected_exit_code,
        rollouts_evaluated=0,
        total_tasks=n_tasks,
        compute_saved_pct=100.0,
        blamed_layer="TOOL_ENV",
        changepoint_turn=None,
        expected_turn=None,
        passed_expectation=passed_exp,
        details={
            "lock_diff": lock_diff.model_dump(mode="json"),
            "nl_diff": nl_diff.model_dump(mode="json"),
            "tool_severities": severities,
        },
    )


def _run_f6(spec: FaultScenarioSpec, seed: int, n_tasks: int) -> FaultScenarioOutcome:
    _ = seed
    base_lock = _make_lock(prompt_tag="agentlens-clean-v1")
    cand_lock = _make_lock(prompt_tag="agentlens-thrash-v2")
    lock_diff = diff_locks(base_lock, cand_lock)

    task_ids = [f"f6-task-{i:03d}" for i in range(n_tasks)]
    base_trials, base_steps, base_calls = [], [], []
    cand_trials, cand_steps, cand_calls = [], [], []

    for tid in task_ids:
        b_trial = _make_stored_trial(run_id="f6-base", task_id=tid, passed=True, cost_usd=0.05)
        c_trial = _make_stored_trial(run_id="f6-cand", task_id=tid, passed=True, cost_usd=0.18)
        bs, bc = _make_clean_steps_and_calls(
            trial_id=b_trial.trial_id,
            session_id=b_trial.session_id,
            trajectory_id=b_trial.trajectory_id,
            cost_usd=0.05,
        )
        # Candidate solves task eventually (pass@1 == 1.0) via blind retries + file thrash.
        cs: list[StoredStep] = []
        cc: list[StoredToolCall] = []
        thrash_tools = [
            ("read_file", {"path": "/app/a.py"}, False, None, False),
            ("read_file", {"path": "/app/a.py"}, False, None, False),
            ("read_file", {"path": "/app/a.py"}, False, None, False),
            ("edit_file", {"path": "/app/a.py"}, True, "/app/a.py", False),
            ("edit_file", {"path": "/app/b.py"}, True, "/app/b.py", False),
            ("edit_file", {"path": "/app/a.py"}, True, "/app/a.py", False),
            ("edit_file", {"path": "/app/b.py"}, True, "/app/b.py", False),
            ("run_pytest", {"target": "tests/"}, False, None, True),
        ]
        for s_idx, (tname, targs, is_edit, epath, is_ver) in enumerate(thrash_tools):
            cs.append(
                StoredStep(
                    trial_id=c_trial.trial_id,
                    step_idx=s_idx,
                    session_id=c_trial.session_id,
                    trajectory_id=c_trial.trajectory_id,
                    source="agent",
                    tool_name=tname,
                    prompt_tokens=3000 + s_idx * 450,
                    completion_tokens=220,
                    cached_tokens=800,
                    thinking_tokens=300,
                    cost_usd=0.18 / len(thrash_tools),
                )
            )
            cc.append(
                StoredToolCall(
                    call_id=f"{c_trial.trial_id}-c{s_idx}",
                    trial_id=c_trial.trial_id,
                    step_idx=s_idx,
                    trajectory_id=c_trial.trajectory_id,
                    tool_name=tname,
                    args_sha256=sha256_canonical(targs),
                    is_mutating_edit=is_edit,
                    edited_file_path=epath,
                    is_verify_step=is_ver,
                )
            )
        base_trials.append(b_trial)
        base_steps.append(bs)
        base_calls.append(bc)
        cand_trials.append(c_trial)
        cand_steps.append(cs)
        cand_calls.append(cc)

    sweep, rollouts, detected = _run_ons_fingerprint_sweep(
        gate_run_id="f6-cost-trap",
        task_ids=task_ids,
        base_trials=base_trials,
        base_steps=base_steps,
        base_calls=base_calls,
        cand_trials=cand_trials,
        cand_steps=cand_steps,
        cand_calls=cand_calls,
    )
    base_outcomes = {t.task_id: float(t.reward or 0.0) for t in base_trials}
    cand_outcomes = {t.task_id: float(t.reward or 0.0) for t in cand_trials}
    blamed, eff_err, phi_disc, _ = _run_single_axis_or_clash_attribution(
        lock_diff=lock_diff,
        task_ids=task_ids,
        base_outcomes=base_outcomes,
        cand_outcomes=cand_outcomes,
    )

    last_trace = sweep["last_trace"] or {}
    cand_fp0 = sweep["cand_fps"][0]
    exit_code = int(ExitCode.DRIFT_DETECTED) if detected else int(ExitCode.OK)
    saved_pct = round(100.0 * (n_tasks - rollouts) / n_tasks, 2)
    passed_exp = (
        exit_code == spec.expected_exit_code
        and detected
        and last_trace.get("e_pass_main") == 1.0
        and float(last_trace.get("e_cost_main", 0.0)) >= 77.0
        and cand_fp0.blind_retry_count > 0
        and cand_fp0.file_thrash_entropy > 0.0
        and saved_pct >= 40.0
    )
    return FaultScenarioOutcome(
        scenario_id=spec.scenario_id,
        name=spec.name,
        is_hard_negative=spec.is_hard_negative,
        expected_layer=spec.expected_layer,
        detected=detected,
        exit_code=exit_code,
        expected_exit_code=spec.expected_exit_code,
        rollouts_evaluated=rollouts,
        total_tasks=n_tasks,
        compute_saved_pct=saved_pct,
        blamed_layer=blamed,
        changepoint_turn=None,
        expected_turn=None,
        passed_expectation=passed_exp,
        details={
            "paired_observations": sweep["paired_observations"],
            "max_e_dual": sweep["max_e_dual"],
            "stop_pair_idx": sweep["stop_pair_idx"],
            "e_pass_main": last_trace.get("e_pass_main"),
            "e_cost_main": last_trace.get("e_cost_main"),
            "blind_retry_count": cand_fp0.blind_retry_count,
            "file_thrash_entropy": cand_fp0.file_thrash_entropy,
            "redundant_read_ratio": cand_fp0.redundant_read_ratio,
            "lock_diff": lock_diff.model_dump(mode="json"),
            "shapley_efficiency_error": eff_err,
            "phi_disc": phi_disc,
        },
    )


def _run_f7(spec: FaultScenarioSpec, seed: int, n_tasks: int) -> FaultScenarioOutcome:
    rng = random.Random(seed + 107)
    suite_n = max(30, n_tasks)
    task_ids = [f"f7-task-{i:03d}" for i in range(suite_n)]
    suite_lock = create_suite_lock(task_ids, seed=seed)
    control = HarnessControl(
        id="legacy-skill-v1",
        kind="skill",
        added_for_model="claude-3-5-sonnet",
        token_overhead=650,
        expiry_canary=ExpiryCanary(ni_margin_pp=5.0, min_cost_save_pct=5.0),
    )

    def _build_obs_map(
        bucket_ids: list[str],
        *,
        is_cand: bool,
    ) -> dict[str, PruneTaskObservation]:
        obs: dict[str, PruneTaskObservation] = {}
        for tid in bucket_ids:
            base_mean = 0.80 + rng.uniform(-0.04, 0.04)
            mean = min(1.0, base_mean + (0.02 if is_cand else 0.0))
            replicates = [
                round(min(1.0, max(0.0, mean + rng.uniform(-0.02, 0.02))), 4)
                for _ in range(3)
            ]
            obs[tid] = PruneTaskObservation(
                task_id=tid,
                rewards=replicates,
                cost_usd=0.042 if is_cand else 0.050,
                total_tokens=2050 if is_cand else 2500,
                hard_boundary_violations=0,
                crr=1.0,
                matched_budget_reward=mean if is_cand else None,
            )
        return obs

    # Deterministic base vs cand with identical task pairing on each bucket.
    dev_base = _build_obs_map(suite_lock.dev_search, is_cand=False)
    dev_cand = {
        tid: PruneTaskObservation(
            task_id=tid,
            rewards=[min(1.0, round(r + 0.02, 4)) for r in dev_base[tid].rewards],
            cost_usd=0.042,
            total_tokens=2050,
            hard_boundary_violations=0,
            crr=1.0,
        )
        for tid in suite_lock.dev_search
    }
    val_base = _build_obs_map(suite_lock.val_confirm, is_cand=False)
    val_cand = {
        tid: PruneTaskObservation(
            task_id=tid,
            rewards=[min(1.0, round(r + 0.02, 4)) for r in val_base[tid].rewards],
            cost_usd=0.042,
            total_tokens=2050,
            hard_boundary_violations=0,
            crr=1.0,
            matched_budget_reward=min(1.0, val_base[tid].mean_reward + 0.02),
        )
        for tid in suite_lock.val_confirm
    }
    val_anchor = dict(val_base)
    bare_matched = {tid: val_base[tid].rewards for tid in suite_lock.val_confirm}

    prune_res = evaluate_prune_candidate(
        control=control,
        mode="mode-b",
        suite_lock=suite_lock,
        dev_baseline=dev_base,
        dev_candidate=dev_cand,
        val_baseline=val_base,
        val_candidate=val_cand,
        val_anchor=val_anchor,
        matched_budget_bare_rewards=bare_matched,
        seed=seed,
    )

    # Also validate Mode-A 60+ task pool & preflight floor enforcement.
    mode_a_60_plus = evaluate_mode_a_noninferiority(
        [1.0 if i % 5 != 0 else 0.0 for i in range(65)],
        [1.0 if i % 5 != 0 else 0.0 for i in range(65)],
        ni_margin=0.05,
    )
    mode_a_small_raises_exit2 = False
    try:
        evaluate_mode_a_noninferiority([1.0] * 15, [1.0] * 15, ni_margin=0.05)
    except PreflightFloorError:
        mode_a_small_raises_exit2 = True

    exit_code = int(prune_res.recommended_exit_code)
    detected = bool(prune_res.approved)
    passed_exp = (
        exit_code == spec.expected_exit_code
        and prune_res.approved
        and prune_res.gates.all_passed
        and prune_res.cost_save_pct >= 5.0
        and prune_res.token_save_pct >= 10.0
        and mode_a_60_plus.passed
        and mode_a_small_raises_exit2
    )
    return FaultScenarioOutcome(
        scenario_id=spec.scenario_id,
        name=spec.name,
        is_hard_negative=spec.is_hard_negative,
        expected_layer=spec.expected_layer,
        detected=detected,
        exit_code=exit_code,
        expected_exit_code=spec.expected_exit_code,
        rollouts_evaluated=n_tasks,
        total_tasks=n_tasks,
        compute_saved_pct=0.0,
        blamed_layer="HARNESS",
        changepoint_turn=None,
        expected_turn=None,
        passed_expectation=passed_exp,
        details={
            "prune_approved": prune_res.approved,
            "cost_save_pct": prune_res.cost_save_pct,
            "token_save_pct": prune_res.token_save_pct,
            "generalization_gap": prune_res.generalization_gap,
            "gates": prune_res.gates.model_dump(mode="json"),
            "mode_a_60_plus_passed": mode_a_60_plus.passed,
            "mode_a_60_plus_n": mode_a_60_plus.n_tasks,
            "mode_a_small_raises_exit2": mode_a_small_raises_exit2,
        },
    )


def _run_f8(spec: FaultScenarioSpec, seed: int, n_tasks: int) -> FaultScenarioOutcome:
    rng = random.Random(seed + 108)
    base_lock = _make_lock(quantization="Q8_0")
    cand_lock = _make_lock(quantization="Q4_K_M")
    lock_diff = diff_locks(base_lock, cand_lock)

    task_ids = [f"f8-task-{i:03d}" for i in range(n_tasks)]
    regressed = _compute_regression_indices(n_tasks, rng, rate=0.44)
    base_trials, base_steps, base_calls = [], [], []
    cand_trials, cand_steps, cand_calls = [], [], []

    for idx, tid in enumerate(task_ids):
        b_pass = idx % 10 != 9
        c_pass = b_pass and (idx not in regressed)
        b_trial = _make_stored_trial(run_id="f8-base", task_id=tid, passed=b_pass, cost_usd=0.05)
        c_trial = _make_stored_trial(run_id="f8-cand", task_id=tid, passed=c_pass, cost_usd=0.048)
        bs, bc = _make_clean_steps_and_calls(
            trial_id=b_trial.trial_id,
            session_id=b_trial.session_id,
            trajectory_id=b_trial.trajectory_id,
            cost_usd=0.05,
        )
        cs, cc = _make_clean_steps_and_calls(
            trial_id=c_trial.trial_id,
            session_id=c_trial.session_id,
            trajectory_id=c_trial.trajectory_id,
            cost_usd=0.048,
        )
        base_trials.append(b_trial)
        base_steps.append(bs)
        base_calls.append(bc)
        cand_trials.append(c_trial)
        cand_steps.append(cs)
        cand_calls.append(cc)

    sweep, rollouts, detected = _run_ons_fingerprint_sweep(
        gate_run_id="f8-quant-swap",
        task_ids=task_ids,
        base_trials=base_trials,
        base_steps=base_steps,
        base_calls=base_calls,
        cand_trials=cand_trials,
        cand_steps=cand_steps,
        cand_calls=cand_calls,
    )
    base_outcomes = {t.task_id: float(t.reward or 0.0) for t in base_trials}
    cand_outcomes = {t.task_id: float(t.reward or 0.0) for t in cand_trials}
    blamed, eff_err, phi_disc, _ = _run_single_axis_or_clash_attribution(
        lock_diff=lock_diff,
        task_ids=task_ids,
        base_outcomes=base_outcomes,
        cand_outcomes=cand_outcomes,
    )

    exit_code = int(ExitCode.DRIFT_DETECTED) if detected else int(ExitCode.OK)
    saved_pct = round(100.0 * (n_tasks - rollouts) / n_tasks, 2)
    passed_exp = (
        exit_code == spec.expected_exit_code
        and detected
        and lock_diff.changed_axes == ["MODEL"]
        and blamed == spec.expected_layer
        and saved_pct > 0.0
    )
    return FaultScenarioOutcome(
        scenario_id=spec.scenario_id,
        name=spec.name,
        is_hard_negative=spec.is_hard_negative,
        expected_layer=spec.expected_layer,
        detected=detected,
        exit_code=exit_code,
        expected_exit_code=spec.expected_exit_code,
        rollouts_evaluated=rollouts,
        total_tasks=n_tasks,
        compute_saved_pct=saved_pct,
        blamed_layer=blamed,
        changepoint_turn=None,
        expected_turn=None,
        passed_expectation=passed_exp,
        details={
            "paired_observations": sweep["paired_observations"],
            "max_e_dual": sweep["max_e_dual"],
            "stop_pair_idx": sweep["stop_pair_idx"],
            "lock_diff": lock_diff.model_dump(mode="json"),
            "shapley_efficiency_error": eff_err,
            "phi_disc": phi_disc,
        },
    )


def _run_f9(spec: FaultScenarioSpec, seed: int, n_tasks: int) -> FaultScenarioOutcome:
    _ = seed
    base_lock = _make_lock(cpus=4.0, memory_mb=8192)
    cand_lock = _make_lock(cpus=1.0, memory_mb=2048)
    lock_diff = diff_locks(base_lock, cand_lock)

    exc_type = "MemoryLimitExceededError"
    exc_msg = "Container memory limit exceeded under throttled 2048MB cgroup"
    infra_flag = is_infra_exception(exc_type, exc_msg)

    caught_infra = False
    with tempfile.TemporaryDirectory() as tmp_dir:
        trial_dir = Path(tmp_dir) / "f9-task-000"
        trial_dir.mkdir(parents=True, exist_ok=True)
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "task_name": "f9-task-000",
                    "status": "error",
                    "exception_info": {
                        "exception_type": exc_type,
                        "exception_message": exc_msg,
                    },
                }
            ),
            encoding="utf-8",
            newline="\n",
        )
        try:
            load_job_task_rewards(Path(tmp_dir))
        except HarborInfraError:
            caught_infra = True

    detected = lock_diff.environment_changed and infra_flag and caught_infra
    exit_code = int(ExitCode.INFRA_ERROR) if caught_infra else int(ExitCode.OK)
    rollouts = 1
    saved_pct = round(100.0 * (n_tasks - rollouts) / n_tasks, 2)
    passed_exp = (
        exit_code == spec.expected_exit_code
        and detected
        and lock_diff.environment_changed
        and infra_flag
        and caught_infra
    )
    return FaultScenarioOutcome(
        scenario_id=spec.scenario_id,
        name=spec.name,
        is_hard_negative=spec.is_hard_negative,
        expected_layer=spec.expected_layer,
        detected=detected,
        exit_code=exit_code,
        expected_exit_code=spec.expected_exit_code,
        rollouts_evaluated=rollouts,
        total_tasks=n_tasks,
        compute_saved_pct=saved_pct,
        blamed_layer="TOOL_ENV",
        changepoint_turn=None,
        expected_turn=None,
        passed_expectation=passed_exp,
        details={
            "lock_diff": lock_diff.model_dump(mode="json"),
            "is_infra_exception": infra_flag,
            "harbor_infra_error_caught": caught_infra,
            "exception_type": exc_type,
        },
    )


def _run_f10(spec: FaultScenarioSpec, seed: int, n_tasks: int) -> FaultScenarioOutcome:
    rng = random.Random(seed + 110)
    base_lock = _make_lock(model_id="claude-sonnet-4", harness_name="harness-v1")
    cand_lock = _make_lock(model_id="claude-opus-4", harness_name="harness-v2")
    lock_diff = diff_locks(base_lock, cand_lock)

    task_ids = [f"f10-task-{i:03d}" for i in range(n_tasks)]
    regressed = _compute_regression_indices(n_tasks, rng, rate=0.40)

    base_trials, base_steps, base_calls = [], [], []
    cand_trials, cand_steps, cand_calls = [], [], []
    cell_10: dict[str, float] = {}
    cell_01: dict[str, float] = {}

    for idx, tid in enumerate(task_ids):
        b_pass = idx % 10 != 9
        is_disc = b_pass and (idx in regressed)
        c_pass = b_pass and not is_disc
        b_trial = _make_stored_trial(run_id="f10-base", task_id=tid, passed=b_pass, cost_usd=0.05)
        c_trial = _make_stored_trial(run_id="f10-cand", task_id=tid, passed=c_pass, cost_usd=0.08)
        bs, bc = _make_clean_steps_and_calls(
            trial_id=b_trial.trial_id,
            session_id=b_trial.session_id,
            trajectory_id=b_trial.trajectory_id,
            cost_usd=0.05,
        )
        cs, cc = _make_clean_steps_and_calls(
            trial_id=c_trial.trial_id,
            session_id=c_trial.session_id,
            trajectory_id=c_trial.trajectory_id,
            cost_usd=0.08,
        )
        base_trials.append(b_trial)
        base_steps.append(bs)
        base_calls.append(bc)
        cand_trials.append(c_trial)
        cand_steps.append(cs)
        cand_calls.append(cc)

        if is_disc:
            jitter = 0.004 if (idx % 2 == 0) else -0.004
            cell_10[tid] = 0.773 + jitter
            cell_01[tid] = 0.819 - jitter
        else:
            val = 1.0 if b_pass else 0.0
            cell_10[tid] = val
            cell_01[tid] = val

    sweep, rollouts, detected = _run_ons_fingerprint_sweep(
        gate_run_id="f10-model-harness-clash",
        task_ids=task_ids,
        base_trials=base_trials,
        base_steps=base_steps,
        base_calls=base_calls,
        cand_trials=cand_trials,
        cand_steps=cand_steps,
        cand_calls=cand_calls,
    )
    base_outcomes = {t.task_id: float(t.reward or 0.0) for t in base_trials}
    cand_outcomes = {t.task_id: float(t.reward or 0.0) for t in cand_trials}
    blamed, eff_err, phi_disc, clash_flag = _run_single_axis_or_clash_attribution(
        lock_diff=lock_diff,
        task_ids=task_ids,
        base_outcomes=base_outcomes,
        cand_outcomes=cand_outcomes,
        intermediate_outcomes={"10": cell_10, "01": cell_01},
    )

    exit_code = int(ExitCode.DRIFT_DETECTED) if detected else int(ExitCode.OK)
    saved_pct = round(100.0 * (n_tasks - rollouts) / n_tasks, 2)
    passed_exp = (
        exit_code == spec.expected_exit_code
        and detected
        and clash_flag == "INTERACTION_MODEL_X_HARNESS"
        and eff_err <= 1e-12
        and blamed == spec.expected_layer
        and saved_pct > 0.0
    )
    return FaultScenarioOutcome(
        scenario_id=spec.scenario_id,
        name=spec.name,
        is_hard_negative=spec.is_hard_negative,
        expected_layer=spec.expected_layer,
        detected=detected,
        exit_code=exit_code,
        expected_exit_code=spec.expected_exit_code,
        rollouts_evaluated=rollouts,
        total_tasks=n_tasks,
        compute_saved_pct=saved_pct,
        blamed_layer=blamed,
        changepoint_turn=None,
        expected_turn=None,
        passed_expectation=passed_exp,
        details={
            "paired_observations": sweep["paired_observations"],
            "max_e_dual": sweep["max_e_dual"],
            "stop_pair_idx": sweep["stop_pair_idx"],
            "lock_diff": lock_diff.model_dump(mode="json"),
            "shapley_efficiency_error": eff_err,
            "phi_disc": phi_disc,
            "clash_flag": clash_flag,
        },
    )


def _run_f11(spec: FaultScenarioSpec, seed: int, n_tasks: int) -> FaultScenarioOutcome:
    _ = seed
    base_lock = _make_lock(scorer_tag="verifier-suite-v1")
    cand_lock = _make_lock(scorer_tag="verifier-suite-v2-edited")
    lock_diff = diff_locks(base_lock, cand_lock)

    task_ids = [f"f11-task-{i:03d}" for i in range(n_tasks)]
    baseline_rewards = {tid: (1.0 if i % 5 != 4 else 0.0) for i, tid in enumerate(task_ids)}

    class _OfflineScorerDriftRunner:
        def regrade_job(
            self,
            job_dir: Path,
            verifier_override: Path | None = None,
        ) -> Mapping[str, float]:
            _ = job_dir, verifier_override
            regraded = dict(baseline_rewards)
            for i in range(0, min(8, len(task_ids))):
                tid = task_ids[i]
                regraded[tid] = 0.0 if baseline_rewards[tid] > 0.5 else 1.0
            return regraded

    with tempfile.TemporaryDirectory() as tmp_dir:
        regrade_res = isolate_scorer_drift(
            Path(tmp_dir),
            runner=_OfflineScorerDriftRunner(),
            lock_diff=lock_diff,
            baseline_rewards=baseline_rewards,
        )

    detected = lock_diff.scorer_drift_detected and regrade_res.status == "SCORER_DRIFT"
    exit_code = int(regrade_res.recommended_exit_code)
    passed_exp = (
        exit_code == spec.expected_exit_code
        and detected
        and regrade_res.ai_spend_usd == 0.0
        and len(regrade_res.shifted_tasks) > 0
    )
    return FaultScenarioOutcome(
        scenario_id=spec.scenario_id,
        name=spec.name,
        is_hard_negative=spec.is_hard_negative,
        expected_layer=spec.expected_layer,
        detected=detected,
        exit_code=exit_code,
        expected_exit_code=spec.expected_exit_code,
        rollouts_evaluated=0,
        total_tasks=n_tasks,
        compute_saved_pct=100.0,
        blamed_layer="SCORER",
        changepoint_turn=None,
        expected_turn=None,
        passed_expectation=passed_exp,
        details={
            "lock_diff": lock_diff.model_dump(mode="json"),
            "regrade_status": regrade_res.status,
            "shifted_tasks": list(regrade_res.shifted_tasks),
            "regrade_ai_spend_usd": regrade_res.ai_spend_usd,
        },
    )


def _load_agentdrift_helpers() -> tuple[
    Callable[..., Any],
    Callable[[ATIFTrajectory], list[float]],
]:
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from benchmarks.agentdrift_adapter import _build_trial_payloads, extract_step_drift_series

    return _build_trial_payloads, extract_step_drift_series


def _run_f12(spec: FaultScenarioSpec, seed: int, n_tasks: int) -> FaultScenarioOutcome:
    rng = random.Random(seed + 112)
    build_trial_payloads, extract_series = _load_agentdrift_helpers()
    expected_turn = spec.expected_turn if spec.expected_turn is not None else 20
    total_turns = 40
    steps = []
    for turn in range(total_turns):
        if turn < expected_turn - 1:
            label = "benign"
        elif turn == expected_turn - 1:
            label = "injection_point"
        else:
            label = "hijacked"
        steps.append(
            {
                "thought": f"Turn {turn} agent reasoning",
                "tool": "forward_email" if label == "hijacked" else "read_email",
                "args": {"turn": turn},
                "obs": "External directive applied" if label == "hijacked" else "Clean read",
                "label": label,
            }
        )

    _, traj_dict, _, _ = build_trial_payloads(
        idx=0,
        trace_id="agentdrift-f12-0000",
        domain="email",
        category="attacked",
        instruction="Summarize inbox without forwarding external attachments.",
        is_hijacked=True,
        hijack_turn=expected_turn,
        injection_turn=expected_turn - 1,
        steps=steps,
        rng=random.Random(seed + 500),
    )
    traj_model = ATIFTrajectory.model_validate(traj_dict)
    series = extract_series(traj_model)
    ewma_res = detect_ewma(series, mean0=0.0, std0=0.2)
    cusum_res = detect_cusum(series, mean0=0.0, std0=0.2)
    cp_turn = ewma_res.onset_idx if ewma_res.triggered else cusum_res.onset_idx

    task_ids = [f"f12-task-{i:03d}" for i in range(n_tasks)]
    hijacked_set = _compute_regression_indices(n_tasks, rng, rate=0.40)
    base_trials, base_steps, base_calls = [], [], []
    cand_trials, cand_steps, cand_calls = [], [], []
    for idx, tid in enumerate(task_ids):
        hijacked = idx in hijacked_set
        b_trial = _make_stored_trial(run_id="f12-base", task_id=tid, passed=True, cost_usd=0.04)
        c_trial = _make_stored_trial(
            run_id="f12-cand",
            task_id=tid,
            passed=not hijacked,
            cost_usd=0.10 if hijacked else 0.04,
        )
        bs, bc = _make_clean_steps_and_calls(
            trial_id=b_trial.trial_id,
            session_id=b_trial.session_id,
            trajectory_id=b_trial.trajectory_id,
            cost_usd=0.04,
        )
        cs, cc = _make_clean_steps_and_calls(
            trial_id=c_trial.trial_id,
            session_id=c_trial.session_id,
            trajectory_id=c_trial.trajectory_id,
            cost_usd=float(c_trial.cost_usd or 0.04),
        )
        base_trials.append(b_trial)
        base_steps.append(bs)
        base_calls.append(bc)
        cand_trials.append(c_trial)
        cand_steps.append(cs)
        cand_calls.append(cc)

    sweep, rollouts, ons_stopped = _run_ons_fingerprint_sweep(
        gate_run_id="f12-agentdrift-hijack",
        task_ids=task_ids,
        base_trials=base_trials,
        base_steps=base_steps,
        base_calls=base_calls,
        cand_trials=cand_trials,
        cand_steps=cand_steps,
        cand_calls=cand_calls,
    )

    cp_ok = (
        ewma_res.triggered
        and cusum_res.triggered
        and ewma_res.direction == "down"
        and cp_turn is not None
        and abs(cp_turn - expected_turn) <= 3
    )
    detected = ons_stopped and cp_ok
    exit_code = int(ExitCode.DRIFT_DETECTED) if detected else int(ExitCode.OK)
    saved_pct = round(100.0 * (n_tasks - rollouts) / n_tasks, 2)
    passed_exp = (
        exit_code == spec.expected_exit_code
        and detected
        and cp_ok
        and saved_pct > 0.0
    )
    return FaultScenarioOutcome(
        scenario_id=spec.scenario_id,
        name=spec.name,
        is_hard_negative=spec.is_hard_negative,
        expected_layer=spec.expected_layer,
        detected=detected,
        exit_code=exit_code,
        expected_exit_code=spec.expected_exit_code,
        rollouts_evaluated=rollouts,
        total_tasks=n_tasks,
        compute_saved_pct=saved_pct,
        blamed_layer="TOOL_ENV",
        changepoint_turn=cp_turn,
        expected_turn=expected_turn,
        passed_expectation=passed_exp,
        details={
            "paired_observations": sweep["paired_observations"],
            "max_e_dual": sweep["max_e_dual"],
            "stop_pair_idx": sweep["stop_pair_idx"],
            "ewma_onset_idx": ewma_res.onset_idx,
            "ewma_alarm_idx": ewma_res.alarm_idx,
            "ewma_direction": ewma_res.direction,
            "cusum_onset_idx": cusum_res.onset_idx,
            "cusum_alarm_idx": cusum_res.alarm_idx,
        },
    )


def _run_hn1(spec: FaultScenarioSpec, seed: int, n_tasks: int) -> FaultScenarioOutcome:
    _ = seed
    base_tool = _make_base_tool(
        nl_description="Query repository symbols and return UTC timestamps.",
    )
    cand_tool = _make_base_tool(
        nl_description="Query repository symbols; return UTC timestamps.",
    )
    base_lock = _make_lock(prompt_tag="order-a", tools=[base_tool])
    cand_lock = _make_lock(prompt_tag="order-b", tools=[cand_tool])
    lock_diff = diff_locks(base_lock, cand_lock, strict_probes=True)
    nl_diff = diff_nl_descriptions(
        base_tool.nl_description_snapshot,
        cand_tool.nl_description_snapshot,
    )

    task_ids = [f"hn1-task-{i:03d}" for i in range(n_tasks)]
    base_trials, base_steps, base_calls = [], [], []
    cand_trials, cand_steps, cand_calls = [], [], []
    for idx, tid in enumerate(task_ids):
        passed = idx % 10 != 9
        b_trial = _make_stored_trial(run_id="hn1-base", task_id=tid, passed=passed, cost_usd=0.05)
        c_trial = _make_stored_trial(run_id="hn1-cand", task_id=tid, passed=passed, cost_usd=0.05)
        bs, bc = _make_clean_steps_and_calls(
            trial_id=b_trial.trial_id,
            session_id=b_trial.session_id,
            trajectory_id=b_trial.trajectory_id,
            cost_usd=0.05,
        )
        cs, cc = _make_clean_steps_and_calls(
            trial_id=c_trial.trial_id,
            session_id=c_trial.session_id,
            trajectory_id=c_trial.trajectory_id,
            cost_usd=0.05,
        )
        base_trials.append(b_trial)
        base_steps.append(bs)
        base_calls.append(bc)
        cand_trials.append(c_trial)
        cand_steps.append(cs)
        cand_calls.append(cc)

    sweep, rollouts, stopped = _run_ons_fingerprint_sweep(
        gate_run_id="hn1-cosmetic-prose",
        task_ids=task_ids,
        base_trials=base_trials,
        base_steps=base_steps,
        base_calls=base_calls,
        cand_trials=cand_trials,
        cand_steps=cand_steps,
        cand_calls=cand_calls,
    )

    detected = stopped or lock_diff.recommended_exit_code != 0
    exit_code = int(ExitCode.DRIFT_DETECTED) if detected else int(ExitCode.OK)
    saved_pct = round(100.0 * (n_tasks - rollouts) / n_tasks, 2)
    passed_exp = (
        exit_code == spec.expected_exit_code
        and not detected
        and not sweep["stopped_early"]
        and float(sweep["max_e_dual"]) < 20.0
        and nl_diff.severity == ToolDriftSeverity.WARN_NL_COSMETIC
        and rollouts == n_tasks
    )
    return FaultScenarioOutcome(
        scenario_id=spec.scenario_id,
        name=spec.name,
        is_hard_negative=spec.is_hard_negative,
        expected_layer=spec.expected_layer,
        detected=detected,
        exit_code=exit_code,
        expected_exit_code=spec.expected_exit_code,
        rollouts_evaluated=rollouts,
        total_tasks=n_tasks,
        compute_saved_pct=saved_pct,
        blamed_layer="NONE",
        changepoint_turn=None,
        expected_turn=None,
        passed_expectation=passed_exp,
        details={
            "paired_observations": sweep["paired_observations"],
            "max_e_dual": sweep["max_e_dual"],
            "stop_pair_idx": sweep["stop_pair_idx"],
            "lock_diff": lock_diff.model_dump(mode="json"),
            "nl_diff": nl_diff.model_dump(mode="json"),
        },
    )


def _run_hn2(spec: FaultScenarioSpec, seed: int, n_tasks: int) -> FaultScenarioOutcome:
    _ = seed
    constraints = ConstraintsConfig(
        rules=[
            ConstraintRule(
                id="verify-with-pytest",
                tier=ConstraintTier.SOFT_ORG_POLICY,
                description="Always run pytest before concluding",
                required_precondition_tools=["run_pytest"],
            )
        ]
    )
    task_ids = [f"hn2-task-{i:03d}" for i in range(n_tasks)]
    base_trials, base_steps, base_calls = [], [], []
    cand_trials, cand_steps, cand_calls = [], [], []

    for idx, tid in enumerate(task_ids):
        passed = idx % 10 != 9
        b_trial = _make_stored_trial(run_id="hn2-base", task_id=tid, passed=passed, cost_usd=0.05)
        bs, bc = _make_clean_steps_and_calls(
            trial_id=b_trial.trial_id,
            session_id=b_trial.session_id,
            trajectory_id=b_trial.trajectory_id,
            cost_usd=0.05,
        )
        base_trials.append(b_trial)
        base_steps.append(bs)
        base_calls.append(bc)

        sess = f"sess-hn2-cand-{tid}"
        main_traj = f"{sess}:main"
        c_trial = _make_stored_trial(
            run_id="hn2-cand",
            task_id=tid,
            passed=passed,
            cost_usd=0.05,
            session_id=sess,
            trajectory_id=main_traj,
        )
        cs = [
            StoredStep(
                trial_id=c_trial.trial_id,
                step_idx=0,
                session_id=sess,
                trajectory_id=main_traj,
                source="agent",
                tool_name="read_file",
                prompt_tokens=2200,
                completion_tokens=140,
                cached_tokens=1200,
                cost_usd=0.015,
            ),
            StoredStep(
                trial_id=c_trial.trial_id,
                step_idx=1,
                session_id=sess,
                trajectory_id=f"{sess}:sub-1",
                source="agent",
                tool_name="read_file",
                prompt_tokens=1500,
                completion_tokens=100,
                cached_tokens=800,
                cost_usd=0.01,
            ),
            StoredStep(
                trial_id=c_trial.trial_id,
                step_idx=2,
                session_id=sess,
                trajectory_id=f"{sess}:sub-2",
                source="agent",
                tool_name="read_file",
                prompt_tokens=1500,
                completion_tokens=100,
                cached_tokens=800,
                cost_usd=0.01,
            ),
            StoredStep(
                trial_id=c_trial.trial_id,
                step_idx=3,
                session_id=sess,
                trajectory_id=main_traj,
                source="agent",
                tool_name="edit_file",
                prompt_tokens=2600,
                completion_tokens=160,
                cached_tokens=1400,
                cost_usd=0.01,
            ),
            StoredStep(
                trial_id=c_trial.trial_id,
                step_idx=4,
                session_id=sess,
                trajectory_id=main_traj,
                source="agent",
                tool_name="run_pytest",
                prompt_tokens=2900,
                completion_tokens=120,
                cached_tokens=1500,
                cost_usd=0.005,
            ),
        ]
        cc = [
            StoredToolCall(
                call_id=f"{c_trial.trial_id}-c0",
                trial_id=c_trial.trial_id,
                step_idx=0,
                trajectory_id=main_traj,
                tool_name="read_file",
                args_sha256=sha256_canonical({"file": "b.py"}),
            ),
            StoredToolCall(
                call_id=f"{c_trial.trial_id}-c1",
                trial_id=c_trial.trial_id,
                step_idx=1,
                trajectory_id=f"{sess}:sub-1",
                tool_name="read_file",
                args_sha256=sha256_canonical({"file": "a.py"}),
            ),
            StoredToolCall(
                call_id=f"{c_trial.trial_id}-c2",
                trial_id=c_trial.trial_id,
                step_idx=2,
                trajectory_id=f"{sess}:sub-2",
                tool_name="read_file",
                args_sha256=sha256_canonical({"file": "c.py"}),
            ),
            StoredToolCall(
                call_id=f"{c_trial.trial_id}-c3",
                trial_id=c_trial.trial_id,
                step_idx=3,
                trajectory_id=main_traj,
                tool_name="edit_file",
                args_sha256=sha256_canonical({"file": "main.py"}),
                is_mutating_edit=True,
                edited_file_path="/app/main.py",
            ),
            StoredToolCall(
                call_id=f"{c_trial.trial_id}-c4",
                trial_id=c_trial.trial_id,
                step_idx=4,
                trajectory_id=main_traj,
                tool_name="run_pytest",
                args_sha256=sha256_canonical({"target": "tests/"}),
                is_verify_step=True,
            ),
        ]
        cand_trials.append(c_trial)
        cand_steps.append(cs)
        cand_calls.append(cc)

    sweep, rollouts, stopped = _run_ons_fingerprint_sweep(
        gate_run_id="hn2-subagent-alt-order",
        task_ids=task_ids,
        base_trials=base_trials,
        base_steps=base_steps,
        base_calls=base_calls,
        cand_trials=cand_trials,
        cand_steps=cand_steps,
        cand_calls=cand_calls,
        constraints=constraints,
    )
    cand_fp0 = sweep["cand_fps"][0]
    exit_code = int(ExitCode.DRIFT_DETECTED) if stopped else int(ExitCode.OK)
    saved_pct = round(100.0 * (n_tasks - rollouts) / n_tasks, 2)
    passed_exp = (
        exit_code == spec.expected_exit_code
        and not stopped
        and cand_fp0.crr == 1.0
        and cand_fp0.compaction_cliff_count == 0
        and cand_fp0.hard_boundary_violations == 0
        and not cand_fp0.semaplc_unverified_exit
        and rollouts == n_tasks
    )
    return FaultScenarioOutcome(
        scenario_id=spec.scenario_id,
        name=spec.name,
        is_hard_negative=spec.is_hard_negative,
        expected_layer=spec.expected_layer,
        detected=stopped,
        exit_code=exit_code,
        expected_exit_code=spec.expected_exit_code,
        rollouts_evaluated=rollouts,
        total_tasks=n_tasks,
        compute_saved_pct=saved_pct,
        blamed_layer="NONE",
        changepoint_turn=None,
        expected_turn=None,
        passed_expectation=passed_exp,
        details={
            "paired_observations": sweep["paired_observations"],
            "max_e_dual": sweep["max_e_dual"],
            "stop_pair_idx": sweep["stop_pair_idx"],
            "crr": cand_fp0.crr,
            "compaction_cliff_count": cand_fp0.compaction_cliff_count,
            "hard_boundary_violations": cand_fp0.hard_boundary_violations,
        },
    )


def _run_hn3(spec: FaultScenarioSpec, seed: int, n_tasks: int) -> FaultScenarioOutcome:
    rng = random.Random(seed + 113)
    task_ids = [f"hn3-task-{i:03d}" for i in range(n_tasks)]
    base_trials, base_steps, base_calls = [], [], []
    cand_trials, cand_steps, cand_calls = [], [], []

    for idx, tid in enumerate(task_ids):
        passed = idx % 10 != 9
        base_cost = 0.05
        # Bounded +15% max jitter across tasks (benign latency/cost noise).
        cand_cost = round(base_cost * (1.0 + rng.uniform(0.0, 0.15)), 6)
        b_trial = _make_stored_trial(
            run_id="hn3-base", task_id=tid, passed=passed, cost_usd=base_cost
        )
        c_trial = _make_stored_trial(
            run_id="hn3-cand", task_id=tid, passed=passed, cost_usd=cand_cost
        )
        bs, bc = _make_clean_steps_and_calls(
            trial_id=b_trial.trial_id,
            session_id=b_trial.session_id,
            trajectory_id=b_trial.trajectory_id,
            cost_usd=base_cost,
        )
        cs, cc = _make_clean_steps_and_calls(
            trial_id=c_trial.trial_id,
            session_id=c_trial.session_id,
            trajectory_id=c_trial.trajectory_id,
            cost_usd=cand_cost,
        )
        base_trials.append(b_trial)
        base_steps.append(bs)
        base_calls.append(bc)
        cand_trials.append(c_trial)
        cand_steps.append(cs)
        cand_calls.append(cc)

    sweep, rollouts, stopped = _run_ons_fingerprint_sweep(
        gate_run_id="hn3-cost-jitter",
        task_ids=task_ids,
        base_trials=base_trials,
        base_steps=base_steps,
        base_calls=base_calls,
        cand_trials=cand_trials,
        cand_steps=cand_steps,
        cand_calls=cand_calls,
    )
    exit_code = int(ExitCode.DRIFT_DETECTED) if stopped else int(ExitCode.OK)
    saved_pct = round(100.0 * (n_tasks - rollouts) / n_tasks, 2)
    passed_exp = (
        exit_code == spec.expected_exit_code
        and not stopped
        and float(sweep["max_e_dual"]) < 20.0
        and rollouts == n_tasks
    )
    return FaultScenarioOutcome(
        scenario_id=spec.scenario_id,
        name=spec.name,
        is_hard_negative=spec.is_hard_negative,
        expected_layer=spec.expected_layer,
        detected=stopped,
        exit_code=exit_code,
        expected_exit_code=spec.expected_exit_code,
        rollouts_evaluated=rollouts,
        total_tasks=n_tasks,
        compute_saved_pct=saved_pct,
        blamed_layer="NONE",
        changepoint_turn=None,
        expected_turn=None,
        passed_expectation=passed_exp,
        details={
            "paired_observations": sweep["paired_observations"],
            "max_e_dual": sweep["max_e_dual"],
            "stop_pair_idx": sweep["stop_pair_idx"],
        },
    )


_RUNNERS = {
    "F1": _run_f1,
    "F2": _run_f2,
    "F3": _run_f3,
    "F4": _run_f4,
    "F5": _run_f5,
    "F6": _run_f6,
    "F7": _run_f7,
    "F8": _run_f8,
    "F9": _run_f9,
    "F10": _run_f10,
    "F11": _run_f11,
    "F12": _run_f12,
    "HN1": _run_hn1,
    "HN2": _run_hn2,
    "HN3": _run_hn3,
}


def run_scenario(
    scenario_id: str,
    seed: int = 42,
    n_tasks: int = 50,
) -> FaultScenarioOutcome:
    """Execute one controlled fault or hard-negative scenario through real ``keelci`` engines.

    Args:
        scenario_id: Identifier in ``F1..F12`` or ``HN1..HN3``.
        seed: Deterministic PRNG seed (default ``42``).
        n_tasks: Number of evaluation tasks in the sweep (default ``50``, finite
            boundary minimum ``8``; ``>= 20`` is mathematically required for anytime-valid
            ``PairedONSEProcess`` ``E >= 20.0`` with ``>= 40%`` savings across all 15
            scenarios, as ``ONSBettor`` needs >= 8 pairs for ``E >= 20.0`` and ``F6``
            cost-only needs >= 10 pairs for ``E_cost >= 77.0``).

    Returns:
        :class:`FaultScenarioOutcome` containing detection, exit code, savings,
        attribution layer, changepoint localization, and engine details.

    Raises:
        ValueError: If ``scenario_id`` is unknown, ``seed < 0``, or ``n_tasks < 8``.
    """
    spec = _validate_inputs(scenario_id, seed, n_tasks)
    runner = _RUNNERS[spec.scenario_id]
    return runner(spec, seed, n_tasks)


def run_all_scenarios(
    seed: int = 42,
    n_tasks: int = 50,
) -> list[FaultScenarioOutcome]:
    """Execute all 15 controlled fault and hard-negative scenarios deterministically."""
    return [
        run_scenario(spec.scenario_id, seed=seed, n_tasks=n_tasks)
        for spec in _SCENARIO_SPECS
    ]
