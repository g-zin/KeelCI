"""Terminal-Bench 2.0 suite loader and `$0` offline Paired-ONS sweep runner.

Supports both the 16 bundled deterministic mirror tasks under
``benchmarks/terminal_bench_2_0/tasks/`` (``source_mode="mirror"``) and real local
Terminal-Bench 2.0 task directories (``source_mode="local_dir"``), sealing every
task through :func:`keelci.manifest.lockfile.build_lock_from_harbor`.
"""

from __future__ import annotations

import json
import random
import re
import tempfile
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from keelci.manifest.lockfile import build_lock_from_harbor
from keelci.manifest.schema import HarnessLock
from keelci.protocols import ExitCode
from keelci.stats.eprocess import PairedONSEProcess

_TASKS_DIR = Path(__file__).resolve().parent / "tasks"
_NETWORK_NONE_RE = re.compile(r'(?m)^(\s*network_mode\s*=\s*)(["\'])none\2(\s*(?:#.*)?)$')


@dataclass(frozen=True, slots=True)
class TBench2TaskSpec:
    """Metadata and cryptographic lock digests for one Terminal-Bench 2.0 task."""

    task_id: str
    slug: str
    category: str
    description: str
    task_dir: Path
    task_toml_path: Path
    lock_sha256: str
    scorer_sha256: str
    cpus: float | None
    memory_mb: int | None
    timeout_sec: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this task specification into a JSON-compatible dictionary."""
        raw = asdict(self)
        raw["task_dir"] = str(self.task_dir)
        raw["task_toml_path"] = str(self.task_toml_path)
        return raw


@dataclass(frozen=True, slots=True)
class TBench2Suite:
    """Loaded Terminal-Bench 2.0 task collection and paired reward maps."""

    source_mode: Literal["mirror", "local_dir"]
    tasks: list[TBench2TaskSpec]
    baseline_rewards: dict[str, float]
    candidate_rewards: dict[str, float]
    anchor_rewards: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this suite into a JSON-compatible dictionary."""
        return {
            "source_mode": self.source_mode,
            "tasks": [task.to_dict() for task in self.tasks],
            "baseline_rewards": dict(self.baseline_rewards),
            "candidate_rewards": dict(self.candidate_rewards),
            "anchor_rewards": dict(self.anchor_rewards),
        }


@dataclass(frozen=True, slots=True)
class TBench2SweepSummary:
    """Summary returned by :func:`run_tbench2_offline_sweep`."""

    source_mode: Literal["mirror", "local_dir"]
    total_tasks: int
    baseline_pass_rate: float
    candidate_pass_rate: float
    anchor_pass_rate: float
    e_dual_final: float
    exit_code: int
    lock_sha256s: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this sweep summary into a JSON-compatible dictionary."""
        return asdict(self)


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be a non-boolean integer, got {seed!r}")
    return seed


def _build_task_lock(task_toml_path: Path) -> HarnessLock:
    """Build a sealed HarnessLock, normalizing upstream ``network_mode="none"`` in memory."""
    try:
        return build_lock_from_harbor(
            task_toml_path=task_toml_path,
            model_name="local/tbench2-eval",
            harness_name="terminal-bench-2.0",
        )
    except ValidationError:
        raw_text = task_toml_path.read_text(encoding="utf-8")
        patched_text, num_subs = _NETWORK_NONE_RE.subn(r'\1"no-network"\3', raw_text)
        if num_subs == 0:
            raise
        tests_dir = task_toml_path.parent / "tests"
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_toml = Path(tmp_dir) / "task.toml"
            tmp_toml.write_text(patched_text, encoding="utf-8", newline="\n")
            return build_lock_from_harbor(
                task_toml_path=tmp_toml,
                verifier_path=tests_dir if tests_dir.exists() else None,
                model_name="local/tbench2-eval",
                harness_name="terminal-bench-2.0",
            )


def _discover_task_dirs(root_dir: Path) -> list[Path]:
    task_dirs = [
        entry
        for entry in sorted(root_dir.iterdir(), key=lambda p: p.name)
        if entry.is_dir()
        and not entry.name.startswith(".")
        and entry.name != "__pycache__"
        and (entry / "task.toml").is_file()
    ]
    if not task_dirs:
        raise ValueError(f"No Terminal-Bench 2.0 task directories found under {root_dir}")
    return task_dirs


def _load_rewards_override(
    rewards_path: Path,
    task_ids: list[str],
) -> tuple[dict[str, float], dict[str, float], dict[str, float]] | None:
    if not rewards_path.is_file():
        return None
    raw = json.loads(rewards_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"rewards.json in {rewards_path} must be a JSON object")

    def _extract_arm(arm_key: str, fallback: dict[str, float] | None = None) -> dict[str, float]:
        arm_raw = raw.get(arm_key)
        if arm_raw is None:
            if fallback is not None:
                return dict(fallback)
            raise ValueError(f"rewards.json in {rewards_path} is missing '{arm_key}'")
        if not isinstance(arm_raw, dict):
            raise ValueError(
                f"rewards.json['{arm_key}'] must be an object mapping task_id -> float"
            )
        out: dict[str, float] = {}
        for tid in task_ids:
            val = arm_raw.get(tid)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(
                    f"rewards.json['{arm_key}'][{tid!r}] must be numeric in [0.0, 1.0]"
                )
            fval = float(val)
            if not (0.0 <= fval <= 1.0):
                raise ValueError(f"Reward for {tid!r} out of [0.0, 1.0]: {fval!r}")
            out[tid] = fval
        return out

    baseline = _extract_arm("baseline_rewards")
    candidate = _extract_arm("candidate_rewards")
    anchor = _extract_arm("anchor_rewards", fallback=baseline)
    return baseline, candidate, anchor


def _generate_seeded_rewards(
    task_ids: list[str],
    seed: int,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    rng = random.Random(seed)
    baseline: dict[str, float] = {}
    candidate: dict[str, float] = {}
    anchor: dict[str, float] = {}

    for idx, tid in enumerate(task_ids):
        # Deterministic realistic ~81-88% non-regressed pass profile across 16 tasks.
        base_pass = 1.0 if (idx % 6 != 5 and rng.random() < 0.88) else 0.0
        cand_pass = base_pass
        if idx == 5:
            cand_pass = 1.0
        anc_pass = base_pass
        baseline[tid] = base_pass
        candidate[tid] = cand_pass
        anchor[tid] = anc_pass
    return baseline, candidate, anchor


def load_tbench2_suite(
    local_path: Path | None = None,
    seed: int = 42,
) -> TBench2Suite:
    """Load Terminal-Bench 2.0 tasks from the bundled mirror or a local directory.

    Args:
        local_path: Optional directory containing task subdirectories with ``task.toml``.
            When ``None``, loads the 16 deterministic bundled mirror tasks.
        seed: Deterministic PRNG seed for baseline/candidate/anchor reward generation.

    Returns:
        :class:`TBench2Suite` containing validated :class:`TBench2TaskSpec` entries and
        paired baseline/candidate/anchor rewards.

    Raises:
        FileNotFoundError: If ``local_path`` is provided but does not exist.
        ValueError: If ``local_path`` is not a directory, contains no tasks, or ``seed`` is invalid.
    """
    clean_seed = _validate_seed(seed)
    source_mode: Literal["mirror", "local_dir"]
    if local_path is None:
        source_mode = "mirror"
        root_dir = _TASKS_DIR
    else:
        source_mode = "local_dir"
        root_dir = Path(local_path)
        if not root_dir.exists():
            raise FileNotFoundError(f"Terminal-Bench 2.0 directory not found: {root_dir}")
        if not root_dir.is_dir():
            raise ValueError(f"Terminal-Bench 2.0 local_path must be a directory: {root_dir}")

    task_dirs = _discover_task_dirs(root_dir)
    specs: list[TBench2TaskSpec] = []
    seen_task_ids: dict[str, Path] = {}

    for task_dir in task_dirs:
        task_toml_path = task_dir / "task.toml"
        parsed_toml = tomllib.loads(task_toml_path.read_text(encoding="utf-8"))
        task_tbl = parsed_toml.get("task", {})
        if not isinstance(task_tbl, dict):
            task_tbl = {}
        slug = task_dir.name
        task_id = str(task_tbl.get("id") or slug).strip() or slug
        if task_id in seen_task_ids:
            raise ValueError(
                f"Duplicate task_id {task_id!r} in {task_toml_path} "
                f"(already defined in {seen_task_ids[task_id]})"
            )
        seen_task_ids[task_id] = task_toml_path
        category = str(task_tbl.get("category") or "general").strip() or "general"
        description = str(task_tbl.get("description") or f"Terminal-Bench 2.0 task {slug}").strip()

        lock = _build_task_lock(task_toml_path)
        specs.append(
            TBench2TaskSpec(
                task_id=task_id,
                slug=slug,
                category=category,
                description=description,
                task_dir=task_dir,
                task_toml_path=task_toml_path,
                lock_sha256=lock.lock_sha256,
                scorer_sha256=lock.scorer.scorer_sha256,
                cpus=lock.environment.cpus,
                memory_mb=lock.environment.memory_mb,
                timeout_sec=lock.environment.tool_timeout_s,
            )
        )

    task_ids = [spec.task_id for spec in specs]
    rewards_override = _load_rewards_override(root_dir / "rewards.json", task_ids)
    if rewards_override is not None:
        baseline_rewards, candidate_rewards, anchor_rewards = rewards_override
    else:
        baseline_rewards, candidate_rewards, anchor_rewards = _generate_seeded_rewards(
            task_ids, clean_seed
        )

    return TBench2Suite(
        source_mode=source_mode,
        tasks=specs,
        baseline_rewards=baseline_rewards,
        candidate_rewards=candidate_rewards,
        anchor_rewards=anchor_rewards,
    )


def run_tbench2_offline_sweep(
    local_path: Path | None = None,
    seed: int = 42,
) -> TBench2SweepSummary:
    """Run an offline `$0` Paired-ONS Dual-Anchor sweep over Terminal-Bench 2.0 tasks."""
    suite = load_tbench2_suite(local_path=local_path, seed=seed)
    rng = random.Random(seed + 17)
    gate = PairedONSEProcess(
        dual_anchor_mode="vovk-wang",
        has_anchor=True,
        gate_run_id=f"tbench2-{suite.source_mode}-{seed}",
    )

    for task in suite.tasks:
        tid = task.task_id
        y_base = suite.baseline_rewards[tid]
        y_cand = suite.candidate_rewards[tid]
        y_anc = suite.anchor_rewards[tid]
        base_cost = round(0.045 + rng.uniform(0.0, 0.015), 6)
        cand_cost = round(base_cost * rng.uniform(0.96, 1.04), 6)
        trace = gate.step(
            task_id=tid,
            y_cand=y_cand,
            y_base=y_base,
            cost_cand=cand_cost,
            cost_base=base_cost,
            crr_cand=1.0,
            crr_base=1.0,
            y_anchor=y_anc,
            cost_anchor=base_cost,
            crr_anchor=1.0,
        )
        if trace.stopped_early:
            break

    gate_res = gate.result()
    total = len(suite.tasks)
    base_rate = sum(suite.baseline_rewards[t.task_id] for t in suite.tasks) / total
    cand_rate = sum(suite.candidate_rewards[t.task_id] for t in suite.tasks) / total
    anc_rate = sum(suite.anchor_rewards[t.task_id] for t in suite.tasks) / total
    exit_code = int(ExitCode.DRIFT_DETECTED) if gate_res.stopped_early else int(ExitCode.OK)

    return TBench2SweepSummary(
        source_mode=suite.source_mode,
        total_tasks=total,
        baseline_pass_rate=round(base_rate, 6),
        candidate_pass_rate=round(cand_rate, 6),
        anchor_pass_rate=round(anc_rate, 6),
        e_dual_final=round(gate_res.final_e_dual, 6),
        exit_code=exit_code,
        lock_sha256s={t.task_id: t.lock_sha256 for t in suite.tasks},
    )
