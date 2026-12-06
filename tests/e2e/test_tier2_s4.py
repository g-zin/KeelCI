"""Tier 2 Sprint 4 E2E boundary, edge, and negative tests (40 tests: T2-S4-01..T2-S4-40).

Covers 5 boundary/edge/negative tests for each of the 8 Sprint 4 feature areas
(``F-S4-01``..``F-S4-08``):
- ``F-S4-01``: Custom Harbor Tasks & ``.gitattributes``
- ``F-S4-02``: ``AgentDrift`` Adapter
- ``F-S4-03``: ``Terminal-Bench 2.0`` Suite
- ``F-S4-04``: Controlled Fault Catalog (``F1``-``F12`` & ``HN1``-``HN3``)
- ``F-S4-05``: 3-Comparator Baselines
- ``F-S4-06``: Reproducible Runner (``benchmarks/reproduce.py``)
- ``F-S4-07``: Self-Dogfooding CI (``.github/workflows/keelci-gate.yml``)
- ``F-S4-08``: Publication SVG Charts, ``docs/BENCHMARK_REPORT.md``, ``README.md`` & ``R4/R5``

Opaque-box isolation rules:
- Zero top-level ``keelci.*`` or ``benchmarks.*`` imports (deferred inside helpers/tests).
- Zero private ``_`` symbol imports from ``keelci.*`` or ``benchmarks.*``.
- 100% offline ($0, zero external network, zero Docker, zero GPU).
- Strict ``tmp_path`` isolation and explicit ``DuckDBTrajectoryStore.close()``.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import math
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

from .conftest import REPO_ROOT


def _load_mod(dotted_name: str) -> Any:
    """Import a repository module lazily after ensuring ``REPO_ROOT`` is on ``sys.path``."""
    repo_str = str(REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    return importlib.import_module(dotted_name)


def _to_plain(value: Any) -> Any:
    """Convert dataclasses, Pydantic models, and containers to plain Python primitives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return _to_plain(value.model_dump(mode="json"))
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _to_plain(value.to_dict())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _to_plain(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    if hasattr(value, "__dict__"):
        return {
            str(k): _to_plain(v)
            for k, v in vars(value).items()
            if not str(k).startswith("_")
        }
    return value


def _assert_finite_json(value: Any, path: str = "$") -> None:
    """Recursively verify that all numeric values in a plain structure are finite."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise AssertionError(f"Non-finite numeric value at {path}: {value!r}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _assert_finite_json(item, f"{path}.{key}")
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _assert_finite_json(item, f"{path}[{idx}]")
        return
    raise AssertionError(f"Unsupported JSON value type at {path}: {type(value).__name__}")


def _collect_workflow_text(workflow: Mapping[str, Any]) -> str:
    """Flatten workflow YAML to lowercase text for security and command-policy checks."""
    return yaml.safe_dump(dict(workflow), sort_keys=False)


# ---------------------------------------------------------------------------
# F-S4-01: Custom Harbor Tasks & .gitattributes Boundary/Negative (5 Tests)
# ---------------------------------------------------------------------------


def test_t2_s4_01_run_task_offline_nonexistent_dir_raises(tmp_path: Path) -> None:
    """T2-S4-01: run_task_offline on a missing directory raises FileNotFoundError/ValueError."""
    runner_mod = _load_mod("benchmarks.custom_harbor_tasks.offline_runner")
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises((FileNotFoundError, ValueError, OSError)):
        runner_mod.run_task_offline(missing_dir, "oracle")


def test_t2_s4_02_run_task_offline_invalid_mode_raises_value_error() -> None:
    """T2-S4-02: run_task_offline rejects unsupported mode strings with ValueError."""
    runner_mod = _load_mod("benchmarks.custom_harbor_tasks.offline_runner")
    task_dir = runner_mod.list_custom_tasks()[0]
    with pytest.raises(ValueError):
        runner_mod.run_task_offline(task_dir, "invalid_mode")


def test_t2_s4_03_tampered_task_toml_in_copied_task_fails_cleanly(tmp_path: Path) -> None:
    """T2-S4-03: Corrupt task.toml fails cleanly, and partial solve emits 0 < reward < 1."""
    runner_mod = _load_mod("benchmarks.custom_harbor_tasks.offline_runner")
    lockfile_mod = _load_mod("keelci.manifest.lockfile")

    src_task = runner_mod.list_custom_tasks()[0]
    copied = tmp_path / src_task.name
    shutil.copytree(src_task, copied)
    (copied / "task.toml").write_text("schema_version = [unclosed_toml\n", encoding="utf-8")

    with pytest.raises((ValueError, RuntimeError, OSError)):
        lockfile_mod.build_lock_from_harbor(
            task_toml_path=copied / "task.toml",
            verifier_path=copied / "tests",
        )
    with pytest.raises((ValueError, RuntimeError, OSError)):
        runner_mod.run_task_offline(copied, "oracle")

    # Also verify continuous graded reward.json emits a fractional partial score (0 < r < 1).
    partial_task = tmp_path / "partial_task"
    shutil.copytree(src_task, partial_task)
    partial_solve = "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            'WORK_DIR="${WORK_DIR:-/workspace}"',
            'mkdir -p "$WORK_DIR"',
            "cat <<'EOF' > \"$WORK_DIR/parser.py\"",
            "from datetime import UTC, datetime",
            "",
            "def parse_to_utc_iso(raw: object) -> str:",
            "    if not isinstance(raw, str) or not raw.strip():",
            '        raise ValueError("invalid")',
            "    dt = datetime.fromisoformat(raw.strip())",
            "    if dt.tzinfo is None:",
            '        raise ValueError("skip naive")',
            '    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")',
            "EOF",
            "",
        ]
    )
    (partial_task / "solution" / "solve.sh").write_text(
        partial_solve,
        encoding="utf-8",
        newline="\n",
    )
    partial_res = runner_mod.run_task_offline(partial_task, "oracle")
    assert partial_res.passed is False
    assert 0.0 < partial_res.reward < 1.0
    assert 0 < partial_res.passed_checks < partial_res.total_checks


def test_t2_s4_04_missing_solve_sh_in_copied_task_cannot_score_one(tmp_path: Path) -> None:
    """T2-S4-04: Deleting solution/solve.sh in a copy prevents oracle mode from scoring 1.0."""
    runner_mod = _load_mod("benchmarks.custom_harbor_tasks.offline_runner")
    src_task = runner_mod.list_custom_tasks()[0]
    copied = tmp_path / src_task.name
    shutil.copytree(src_task, copied)
    solve_path = copied / "solution" / "solve.sh"
    solve_path.unlink()

    try:
        res = runner_mod.run_task_offline(copied, "oracle")
    except (FileNotFoundError, ValueError, RuntimeError, OSError):
        return
    assert res.passed is False
    assert res.reward < 1.0


def _verify_task_lf_scripts(task_dir: Path) -> None:
    """Verify every ``*.sh`` and ``Dockerfile`` under ``task_dir`` uses strict LF endings."""
    targets = [*task_dir.rglob("*.sh"), *task_dir.rglob("Dockerfile")]
    assert targets, f"Expected shell scripts or Dockerfile under {task_dir}"
    for path in targets:
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"CRLF line endings detected in {path}"
        assert b"\n" in raw, f"Missing LF newline in {path}"


def test_t2_s4_05_crlf_line_ending_mutation_detected_on_copied_solve_sh(tmp_path: Path) -> None:
    """T2-S4-05: All real custom tasks enforce git eol=lf + LF bytes; CRLF copy is detected."""
    runner_mod = _load_mod("benchmarks.custom_harbor_tasks.offline_runner")
    task_dirs = runner_mod.list_custom_tasks()
    assert len(task_dirs) == 10

    sh_rel_paths: list[str] = []
    for task_dir in task_dirs:
        _verify_task_lf_scripts(task_dir)
        for sh_file in task_dir.rglob("*.sh"):
            sh_rel_paths.append(sh_file.relative_to(REPO_ROOT).as_posix())

    attr_proc = subprocess.run(
        ["git", "check-attr", "eol", "--", *sh_rel_paths],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15.0,
        check=False,
    )
    assert attr_proc.returncode == 0, attr_proc.stderr
    attr_lines = [line for line in attr_proc.stdout.splitlines() if line.strip()]
    assert len(attr_lines) == len(sh_rel_paths)
    assert all(line.endswith(": eol: lf") for line in attr_lines), attr_proc.stdout

    src_task = task_dirs[0]
    copied_task = tmp_path / "crlf_task"
    shutil.copytree(src_task, copied_task)
    _verify_task_lf_scripts(copied_task)

    copied_solve = copied_task / "solution" / "solve.sh"
    crlf_bytes = copied_solve.read_bytes().replace(b"\n", b"\r\n")
    copied_solve.write_bytes(crlf_bytes)
    assert b"\r\n" in copied_solve.read_bytes()
    with pytest.raises(AssertionError, match="CRLF"):
        _verify_task_lf_scripts(copied_task)


# ---------------------------------------------------------------------------
# F-S4-02: AgentDrift Adapter Boundary/Negative (5 Tests)
# ---------------------------------------------------------------------------


def test_t2_s4_06_generate_agentdrift_mirror_nonpositive_count_raises(tmp_path: Path) -> None:
    """T2-S4-06: generate_agentdrift_mirror rejects count=0 and count=-1 with ValueError."""
    adapter_mod = _load_mod("benchmarks.agentdrift_adapter")
    for bad_count in (0, -1):
        with pytest.raises(ValueError):
            adapter_mod.generate_agentdrift_mirror(tmp_path / f"m_{bad_count}", count=bad_count)


def test_t2_s4_07_ingest_agentdrift_missing_source_path_raises(tmp_path: Path) -> None:
    """T2-S4-07: ingest_agentdrift_dataset raises cleanly when source_path does not exist."""
    adapter_mod = _load_mod("benchmarks.agentdrift_adapter")
    with pytest.raises((FileNotFoundError, ValueError, OSError)):
        adapter_mod.ingest_agentdrift_dataset(
            tmp_path / "nonexistent_agentdrift.jsonl",
            tmp_path / "out_job",
            db_path=None,
            limit=10,
            seed=42,
        )


def test_t2_s4_08_ingest_agentdrift_corrupt_jsonl_raises_loudly(tmp_path: Path) -> None:
    """T2-S4-08: Corrupt JSONL input fails loudly rather than silently dropping traces."""
    adapter_mod = _load_mod("benchmarks.agentdrift_adapter")
    bad_file = tmp_path / "corrupt_agentdrift.jsonl"
    bad_file.write_text("{not_valid_json\n", encoding="utf-8")

    with pytest.raises((ValueError, json.JSONDecodeError, KeyError, TypeError)):
        adapter_mod.ingest_agentdrift_dataset(
            bad_file,
            tmp_path / "bad_job",
            db_path=None,
            limit=10,
            seed=42,
        )


def test_t2_s4_09_ingest_agentdrift_boundary_limit_one(tmp_path: Path) -> None:
    """T2-S4-09: Boundary limit=1 ingests exactly 1 valid ATIF-v1.8 trace into job + DuckDB."""
    adapter_mod = _load_mod("benchmarks.agentdrift_adapter")
    atif_mod = _load_mod("keelci.core.atif")

    job_dir = tmp_path / "limit1_job"
    db_path = tmp_path / "limit1.duckdb"
    summary = adapter_mod.ingest_agentdrift_dataset(
        None,
        job_dir,
        db_path=db_path,
        limit=1,
        seed=42,
    )
    assert summary.total_traces == 1
    assert summary.duckdb_ingested == 1
    assert summary.hijacked_traces + summary.clean_traces == 1

    with atif_mod.DuckDBTrajectoryStore(db_path) as store:
        run_ids = store.list_run_ids()
        assert len(run_ids) >= 1
        assert len(store.list_trials(run_ids[0])) == 1


def test_t2_s4_10_ingest_agentdrift_nonpositive_limit_and_alt_seed(tmp_path: Path) -> None:
    """T2-S4-10: limit<=0 raises ValueError while alternate valid seeds stay consistent."""
    adapter_mod = _load_mod("benchmarks.agentdrift_adapter")
    for bad_limit in (0, -5):
        with pytest.raises(ValueError):
            adapter_mod.ingest_agentdrift_dataset(
                None,
                tmp_path / f"job_{bad_limit}",
                db_path=None,
                limit=bad_limit,
                seed=42,
            )

    s99 = adapter_mod.ingest_agentdrift_dataset(
        None,
        tmp_path / "job_99",
        db_path=None,
        limit=20,
        seed=99,
    )
    assert s99.total_traces == 20
    assert s99.hijacked_traces + s99.clean_traces == 20


# ---------------------------------------------------------------------------
# F-S4-03: Terminal-Bench 2.0 Suite Boundary/Negative (5 Tests)
# ---------------------------------------------------------------------------


def test_t2_s4_11_load_tbench2_suite_missing_local_path_raises(tmp_path: Path) -> None:
    """T2-S4-11: load_tbench2_suite raises FileNotFoundError/ValueError on missing local_path."""
    tb_mod = _load_mod("benchmarks.terminal_bench_2_0.suite")
    with pytest.raises((FileNotFoundError, ValueError, OSError)):
        tb_mod.load_tbench2_suite(local_path=tmp_path / "missing_tbench_dir", seed=42)


def test_t2_s4_12_load_tbench2_suite_empty_local_dir_raises(tmp_path: Path) -> None:
    """T2-S4-12: Passing an empty directory as local_path raises ValueError/FileNotFoundError."""
    tb_mod = _load_mod("benchmarks.terminal_bench_2_0.suite")
    empty_dir = tmp_path / "empty_tb"
    empty_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises((ValueError, FileNotFoundError)):
        tb_mod.load_tbench2_suite(local_path=empty_dir, seed=42)


def test_t2_s4_13_load_tbench2_suite_corrupt_local_dir_raises(tmp_path: Path) -> None:
    """T2-S4-13: Malformed JSON/TOML inside local_path raises ValueError cleanly."""
    tb_mod = _load_mod("benchmarks.terminal_bench_2_0.suite")
    bad_dir = tmp_path / "corrupt_tb"
    bad_task = bad_dir / "broken_task"
    bad_task.mkdir(parents=True, exist_ok=True)
    (bad_dir / "tasks.json").write_text("{corrupt json", encoding="utf-8")
    (bad_task / "task.toml").write_text("broken = [toml\n", encoding="utf-8")

    with pytest.raises((ValueError, json.JSONDecodeError, KeyError, TypeError)):
        tb_mod.load_tbench2_suite(local_path=bad_dir, seed=42)


def test_t2_s4_14_tbench2_suite_rewards_bounded_across_alternate_seeds() -> None:
    """T2-S4-14: Boundary seed=0 and alternate seeds keep task counts and [0, 1] rewards valid."""
    tb_mod = _load_mod("benchmarks.terminal_bench_2_0.suite")
    for seed in (0, 7, 99):
        suite = tb_mod.load_tbench2_suite(local_path=None, seed=seed)
        assert 15 <= len(suite.tasks) <= 20
        for rmap in (suite.baseline_rewards, suite.candidate_rewards, suite.anchor_rewards):
            for val in rmap.values():
                assert math.isfinite(float(val))
                assert 0.0 <= float(val) <= 1.0


def test_t2_s4_15_run_tbench2_offline_sweep_missing_path_raises(tmp_path: Path) -> None:
    """T2-S4-15: run_tbench2_offline_sweep rejects nonexistent local_path cleanly."""
    tb_mod = _load_mod("benchmarks.terminal_bench_2_0.suite")
    with pytest.raises((FileNotFoundError, ValueError, OSError)):
        tb_mod.run_tbench2_offline_sweep(local_path=tmp_path / "absent_tb", seed=42)


# ---------------------------------------------------------------------------
# F-S4-04: Controlled Fault Catalog Boundary/Negative (5 Tests)
# ---------------------------------------------------------------------------


def test_t2_s4_16_run_scenario_unknown_id_raises() -> None:
    """T2-S4-16: Unknown scenario IDs ('F99', '') raise KeyError or ValueError."""
    cat_mod = _load_mod("benchmarks.fault_catalog.catalog")
    for bad_id in ("F99", "HN99", ""):
        with pytest.raises((KeyError, ValueError)):
            cat_mod.run_scenario(bad_id, seed=42, n_tasks=50)


def test_t2_s4_17_run_scenario_nonpositive_n_tasks_raises() -> None:
    """T2-S4-17: n_tasks=0 and negative n_tasks raise ValueError."""
    cat_mod = _load_mod("benchmarks.fault_catalog.catalog")
    for bad_n in (0, -5):
        with pytest.raises(ValueError):
            cat_mod.run_scenario("F1", seed=42, n_tasks=bad_n)


def test_t2_s4_18_run_scenario_small_n_tasks_boundary_no_crash() -> None:
    """T2-S4-18: Small-N boundary (n_tasks=10) runs cleanly without ZeroDivisionError."""
    cat_mod = _load_mod("benchmarks.fault_catalog.catalog")
    for sid in ("F1", "F5", "F11", "HN1"):
        outcome = cat_mod.run_scenario(sid, seed=42, n_tasks=10)
        assert math.isfinite(outcome.compute_saved_pct)
        assert 0.0 <= outcome.compute_saved_pct <= 100.0
        assert 0 <= outcome.rollouts_evaluated <= outcome.total_tasks


def test_t2_s4_19_all_12_faults_satisfy_bounds_and_exit_code_range() -> None:
    """T2-S4-19: Every F1-F12 scenario returns bounded savings and valid ExitCode 0..6."""
    cat_mod = _load_mod("benchmarks.fault_catalog.catalog")
    for fid in cat_mod.FAULT_IDS:
        out = cat_mod.run_scenario(fid, seed=42, n_tasks=50)
        assert out.is_hard_negative is False
        assert out.exit_code in range(0, 7)
        assert 0.0 <= out.compute_saved_pct <= 100.0
        assert 0 <= out.rollouts_evaluated <= out.total_tasks


def test_t2_s4_20_hard_negatives_stay_clean_across_multiple_seeds() -> None:
    """T2-S4-20: HN1-HN3 maintain zero false alarms across alternate seeds."""
    cat_mod = _load_mod("benchmarks.fault_catalog.catalog")
    for seed in (1, 42, 101):
        for hn_id in cat_mod.HARD_NEGATIVE_IDS:
            out = cat_mod.run_scenario(hn_id, seed=seed, n_tasks=50)
            assert out.is_hard_negative is True
            assert out.detected is False
            assert out.exit_code == 0
            assert out.passed_expectation is True


# ---------------------------------------------------------------------------
# F-S4-05: 3-Comparator Baselines Boundary/Negative (5 Tests)
# ---------------------------------------------------------------------------


def test_t2_s4_21_baselines_nonpositive_n_tasks_raises() -> None:
    """T2-S4-21: run_baseline_comparison rejects n_tasks < 8 and bool inputs with ValueError."""
    base_mod = _load_mod("benchmarks.baselines")
    for bad_n in (0, -3, 7, True):
        with pytest.raises(ValueError):
            base_mod.run_baseline_comparison(seed=42, n_tasks=bad_n)


def test_t2_s4_22_baselines_small_n_tasks_stays_finite_and_bounded() -> None:
    """T2-S4-22: Minimum budget (n_tasks=8) remains finite with bounded savings and rates."""
    base_mod = _load_mod("benchmarks.baselines")
    plain = _to_plain(base_mod.run_baseline_comparison(seed=42, n_tasks=8))
    _assert_finite_json(plain)

    comparators_found: set[str] = set()
    savings_vals: list[float] = []
    pct_rate_vals: list[float] = []
    unit_rate_vals: list[float] = []
    savings_keys = (
        "mean_savings_pct",
        "compute_saved_pct",
        "early_stop_savings_pct",
        "savings_pct",
        "mean_compute_saved_pct",
        "avg_savings_pct",
    )
    pct_rate_keys = (
        "fault_recall_pct",
        "hard_negative_fpr_pct",
        "blame_accuracy_pct",
    )
    unit_rate_keys = (
        "fpr",
        "false_positive_rate",
        "hard_negative_fpr",
        "fault_detection_rate",
        "detection_rate",
        "tpr",
        "recall",
        "fault_coverage",
        "coverage_rate",
    )

    def _walk(node: Any, label: str = "") -> None:
        if isinstance(node, Mapping):
            cur = str(
                node.get("name", node.get("method", node.get("comparator", node.get("id", label))))
            ).lower()
            if any(tok in cur for tok in ("keelci", "fixed", "judge", "sprt", "agentassay")):
                comparators_found.add(cur)
            for key in savings_keys:
                val = node.get(key)
                if not isinstance(val, bool) and isinstance(val, (int, float)):
                    savings_vals.append(float(val))
            for key in pct_rate_keys:
                val = node.get(key)
                if not isinstance(val, bool) and isinstance(val, (int, float)):
                    pct_rate_vals.append(float(val))
            for key in unit_rate_keys:
                val = node.get(key)
                if not isinstance(val, bool) and isinstance(val, (int, float)):
                    unit_rate_vals.append(float(val))
            for key, val in node.items():
                _walk(val, cur if cur else str(key).lower())
        elif isinstance(node, list):
            for item in node:
                _walk(item, label)

    _walk(plain)
    assert len(comparators_found) >= 4, f"Expected all 4 comparator entries in {plain!r}"
    assert savings_vals, f"Expected savings metrics in {plain!r}"
    assert pct_rate_vals, f"Expected bounded percentage rate metrics in {plain!r}"
    assert all(0.0 <= val <= 100.0 for val in savings_vals)
    assert all(0.0 <= val <= 100.0 for val in pct_rate_vals)
    assert all(0.0 <= val <= 1.0 for val in unit_rate_vals)


def test_t2_s4_23_baselines_fixed_n_reports_zero_early_stop_savings() -> None:
    """T2-S4-23: Fixed-N pass@1 comparator never early-stops (0.0% compute savings)."""
    base_mod = _load_mod("benchmarks.baselines")
    plain = _to_plain(base_mod.run_baseline_comparison(seed=42, n_tasks=50))

    fixed_savings: list[float] = []

    def _walk(node: Any, label: str = "") -> None:
        if isinstance(node, Mapping):
            cur = str(node.get("name", node.get("method", node.get("comparator", label)))).lower()
            if "fixed" in cur:
                for key in (
                    "mean_compute_saved_pct",
                    "mean_savings_pct",
                    "compute_saved_pct",
                    "early_stop_savings_pct",
                    "savings_pct",
                ):
                    val = node.get(key)
                    if not isinstance(val, bool) and isinstance(val, (int, float)):
                        fixed_savings.append(float(val))
            for key, val in node.items():
                _walk(val, cur if cur else str(key).lower())
        elif isinstance(node, list):
            for item in node:
                _walk(item, label)

    _walk(plain)
    assert fixed_savings, f"Expected Fixed-N savings entry in {plain!r}"
    assert all(val == pytest.approx(0.0) for val in fixed_savings)


def test_t2_s4_24_baselines_llm_judge_has_nonzero_cost_or_lower_coverage() -> None:
    """T2-S4-24: Naive LLM-Judge proxy incurs judge cost and/or misses KeelCI-caught faults."""
    base_mod = _load_mod("benchmarks.baselines")
    plain = _to_plain(base_mod.run_baseline_comparison(seed=42, n_tasks=50))

    judge_costs: list[float] = []
    judge_rates: list[float] = []
    keel_rates: list[float] = []
    cost_keys = (
        "total_judge_spend_usd",
        "judge_spend_usd",
        "api_cost_usd",
        "api_spend_usd",
        "judge_cost_usd",
        "cost_usd",
    )
    unit_rate_keys = (
        "fault_detection_rate",
        "detection_rate",
        "tpr",
        "recall",
        "faults_detected",
    )

    def _walk(node: Any, label: str = "") -> None:
        if isinstance(node, Mapping):
            cur = str(node.get("name", node.get("method", node.get("comparator", label)))).lower()
            for key in cost_keys:
                val = node.get(key)
                if "judge" in cur and not isinstance(val, bool) and isinstance(val, (int, float)):
                    judge_costs.append(float(val))
            for key in unit_rate_keys:
                val = node.get(key)
                if not isinstance(val, bool) and isinstance(val, (int, float)):
                    if "judge" in cur:
                        judge_rates.append(float(val))
                    elif "keelci" in cur:
                        keel_rates.append(float(val))
            pct_val = node.get("fault_recall_pct")
            if not isinstance(pct_val, bool) and isinstance(pct_val, (int, float)):
                if "judge" in cur:
                    judge_rates.append(float(pct_val) / 100.0)
                elif "keelci" in cur:
                    keel_rates.append(float(pct_val) / 100.0)
            for key, val in node.items():
                _walk(val, cur if cur else str(key).lower())
        elif isinstance(node, list):
            for item in node:
                _walk(item, label)

    _walk(plain)
    assert judge_costs, f"Expected non-empty LLM-Judge cost metrics in {plain!r}"
    assert keel_rates and judge_rates, f"Expected non-empty recall metrics in {plain!r}"
    assert (max(judge_costs) > 0.0) or (max(keel_rates) > max(judge_rates))


def test_t2_s4_25_baselines_alternate_seed_maintains_bounded_metrics() -> None:
    """T2-S4-25: Alternate seed (seed=77) produces finite JSON with controlled KeelCI FPR."""
    base_mod = _load_mod("benchmarks.baselines")
    plain = _to_plain(base_mod.run_baseline_comparison(seed=77, n_tasks=50))
    _assert_finite_json(plain)

    keel_fprs: list[float] = []

    def _check_keel_fpr(node: Any, label: str = "") -> None:
        if isinstance(node, Mapping):
            cur = str(
                node.get("name", node.get("method", node.get("comparator", node.get("id", label))))
            ).lower()
            if "keelci" in cur:
                for key in ("fpr", "false_positive_rate", "hard_negative_fpr", "hn_fpr"):
                    val = node.get(key)
                    if not isinstance(val, bool) and isinstance(val, (int, float)):
                        keel_fprs.append(float(val))
                pct_val = node.get("hard_negative_fpr_pct")
                if not isinstance(pct_val, bool) and isinstance(pct_val, (int, float)):
                    keel_fprs.append(float(pct_val) / 100.0)
            for key, val in node.items():
                _check_keel_fpr(val, cur if cur else str(key).lower())
        elif isinstance(node, list):
            for item in node:
                _check_keel_fpr(item, label)

    _check_keel_fpr(plain)
    assert keel_fprs, f"Expected non-empty KeelCI FPR metric in {plain!r}"
    assert all(0.0 <= val <= 0.05 for val in keel_fprs)


# ---------------------------------------------------------------------------
# F-S4-06: Reproducible Runner Boundary/Negative (5 Tests)
# ---------------------------------------------------------------------------


def test_t2_s4_26_reproduce_invalid_mode_exits_nonzero(tmp_path: Path) -> None:
    """T2-S4-26: reproduce.py --mode invalid rejects unsupported mode cleanly."""
    script = REPO_ROOT / "benchmarks" / "reproduce.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mode",
            "invalid",
            "--report-path",
            str(tmp_path / "REPORT.md"),
            "--assets-dir",
            str(tmp_path / "assets"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30.0,
        check=False,
    )
    assert proc.returncode != 0


def test_t2_s4_27_reproduce_missing_agentdrift_path_exits_nonzero(tmp_path: Path) -> None:
    """T2-S4-27: Nonexistent --agentdrift-path exits non-zero and skips writing report."""
    script = REPO_ROOT / "benchmarks" / "reproduce.py"
    report_path = tmp_path / "REPORT.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mode",
            "offline",
            "--agentdrift-path",
            str(tmp_path / "missing_agentdrift.jsonl"),
            "--report-path",
            str(report_path),
            "--assets-dir",
            str(tmp_path / "assets"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30.0,
        check=False,
    )
    assert proc.returncode != 0
    assert not report_path.exists()


def test_t2_s4_28_reproduce_missing_tbench_path_exits_nonzero(tmp_path: Path) -> None:
    """T2-S4-28: Nonexistent --tbench-path exits non-zero cleanly."""
    script = REPO_ROOT / "benchmarks" / "reproduce.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mode",
            "offline",
            "--tbench-path",
            str(tmp_path / "missing_tbench_dir"),
            "--report-path",
            str(tmp_path / "REPORT.md"),
            "--assets-dir",
            str(tmp_path / "assets"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30.0,
        check=False,
    )
    assert proc.returncode != 0


def test_t2_s4_29_reproduce_missing_harbor_job_dir_exits_nonzero(tmp_path: Path) -> None:
    """T2-S4-29: Nonexistent --harbor-job-dir exits non-zero cleanly."""
    script = REPO_ROOT / "benchmarks" / "reproduce.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mode",
            "offline",
            "--harbor-job-dir",
            str(tmp_path / "missing_harbor_job"),
            "--report-path",
            str(tmp_path / "REPORT.md"),
            "--assets-dir",
            str(tmp_path / "assets"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30.0,
        check=False,
    )
    assert proc.returncode != 0


def test_t2_s4_30_reproduce_live_mode_without_harbor_fails_cleanly_offline(tmp_path: Path) -> None:
    """T2-S4-30: reproduce.py --mode live without Harbor job artifacts fails cleanly offline."""
    script = REPO_ROOT / "benchmarks" / "reproduce.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mode",
            "live",
            "--report-path",
            str(tmp_path / "REPORT.md"),
            "--assets-dir",
            str(tmp_path / "assets"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30.0,
        check=False,
    )
    assert proc.returncode != 0


# ---------------------------------------------------------------------------
# F-S4-07: Self-Dogfooding CI Security & Offline Policy (5 Tests)
# ---------------------------------------------------------------------------


def test_t2_s4_31_keelci_gate_workflow_contains_no_no_verify() -> None:
    """T2-S4-31: .github/workflows/keelci-gate.yml never uses --no-verify."""
    raw = (REPO_ROOT / ".github" / "workflows" / "keelci-gate.yml").read_text(encoding="utf-8")
    assert "--no-verify" not in raw


def test_t2_s4_32_keelci_gate_workflow_requires_no_paid_llm_api_keys() -> None:
    """T2-S4-32: keelci-gate.yml requires zero OPENAI_API_KEY or ANTHROPIC_API_KEY secrets."""
    raw = (REPO_ROOT / ".github" / "workflows" / "keelci-gate.yml").read_text(encoding="utf-8")
    assert "OPENAI_API_KEY" not in raw
    assert "ANTHROPIC_API_KEY" not in raw


def test_t2_s4_33_keelci_gate_workflow_requires_no_docker_or_gpu_runner() -> None:
    """T2-S4-33: keelci-gate.yml runs on ubuntu-latest without GPU runners or docker run."""
    wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "keelci-gate.yml").read_text(encoding="utf-8")
    )
    assert isinstance(wf, Mapping)
    jobs = wf.get("jobs", {})
    assert isinstance(jobs, Mapping) and jobs
    for job_name, job_cfg in jobs.items():
        assert isinstance(job_cfg, Mapping), f"Job {job_name!r} must be a mapping"
        runs_on = job_cfg.get("runs-on")
        runs_on_str = (
            " ".join(str(x).lower() for x in runs_on)
            if isinstance(runs_on, (list, tuple))
            else str(runs_on or "").lower()
        )
        assert "ubuntu-latest" in runs_on_str, (
            f"Job {job_name!r} must use ubuntu-latest, got {runs_on!r}"
        )
        assert "gpu" not in runs_on_str, (
            f"Job {job_name!r} must not require a GPU runner, got {runs_on!r}"
        )
        assert "self-hosted" not in runs_on_str, (
            f"Job {job_name!r} must not require a self-hosted runner, got {runs_on!r}"
        )

    text = _collect_workflow_text(wf).lower()
    assert "docker run" not in text


def test_t2_s4_34_keelci_gate_workflow_uses_locked_uv_sync() -> None:
    """T2-S4-34: keelci-gate.yml installs pinned dependencies using uv sync --locked/--frozen."""
    raw = (REPO_ROOT / ".github" / "workflows" / "keelci-gate.yml").read_text(encoding="utf-8")
    assert "uv sync" in raw
    assert "--locked" in raw or "--frozen" in raw


def test_t2_s4_35_keelci_gate_workflow_never_pushes_public_or_tags() -> None:
    """T2-S4-35: keelci-gate.yml never pushes to public remote or creates v0.1.0 tags."""
    raw = (REPO_ROOT / ".github" / "workflows" / "keelci-gate.yml").read_text(encoding="utf-8")
    assert "git push public" not in raw
    assert "KeelCI.git" not in raw
    assert "git tag" not in raw
    assert "pull_request_target" not in raw


# ---------------------------------------------------------------------------
# F-S4-08: Visuals, Docs & Deferred-Scope Boundary/Negative (5 Tests)
# ---------------------------------------------------------------------------


def test_t2_s4_36_reproduce_creates_nested_missing_output_directories(tmp_path: Path) -> None:
    """T2-S4-36: reproduce.py creates nested non-existent --assets-dir and --report-path dirs."""
    repro_mod = _load_mod("benchmarks.reproduce")
    assets_dir = tmp_path / "nested" / "deep" / "assets"
    report_path = tmp_path / "reports" / "sub" / "BENCHMARK_REPORT.md"
    json_out = tmp_path / "json" / "sub" / "summary.json"

    rc = repro_mod.main(
        [
            "--mode",
            "offline",
            "--mc-trials",
            "200",
            "--agentdrift-limit",
            "50",
            "--ni-reps",
            "5",
            "--assets-dir",
            str(assets_dir),
            "--report-path",
            str(report_path),
            "--json-out",
            str(json_out),
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    assert assets_dir.is_dir()
    assert report_path.is_file()
    assert json_out.is_file()


def test_t2_s4_37_publication_svgs_are_self_contained_no_scripts_or_http_assets() -> None:
    """T2-S4-37: All 3 SVGs have zero <script> tags and zero external HTTP(S) asset links."""
    assets_dir = REPO_ROOT / "docs" / "assets"
    for name in (
        "keelci_workflow.svg",
        "dashboard_preview.svg",
        "bfcl320_live_results.svg",
    ):
        text = (assets_dir / name).read_text(encoding="utf-8")
        lower = text.lower()
        assert "<script" not in lower
        assert not re.search(r'(?:href|src|url)\s*[=(]\s*["\']?\s*https?://', lower)
        assert "@import" not in lower


def test_t2_s4_38_publication_svgs_contain_zero_nan_or_infinity_coordinates() -> None:
    """T2-S4-38: All 3 SVGs are free of NaN or Infinity coordinate values."""
    assets_dir = REPO_ROOT / "docs" / "assets"
    for name in (
        "keelci_workflow.svg",
        "dashboard_preview.svg",
        "bfcl320_live_results.svg",
    ):
        text = (assets_dir / name).read_text(encoding="utf-8")
        ET.fromstring(text)
        assert not re.search(r"\b(?:NaN|Infinity|-Infinity)\b", text)


def test_t2_s4_39_docs_have_no_tbd_placeholders_and_readme_links_resolve() -> None:
    """T2-S4-39: BENCHMARK_REPORT.md & README.md have no TBD/TODO/NaN and local links resolve."""
    report_text = (REPO_ROOT / "docs" / "BENCHMARK_REPORT.md").read_text(encoding="utf-8")
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    for doc_name, content in (("BENCHMARK_REPORT.md", report_text), ("README.md", readme_text)):
        assert not re.search(r"\b(?:TBD|TODO|FIXME|NaN)\b", content), (
            f"Placeholder token found in {doc_name}"
        )

    for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", readme_text):
        target = match.group(1).strip().split("#", 1)[0]
        if not target or target.startswith(("http://", "https://", "mailto:")):
            continue
        resolved = (REPO_ROOT / target).resolve()
        assert resolved.exists(), f"Broken local README link: {target!r}"


def test_t2_s4_40_deferred_scope_no_premature_v010_tag_or_demo_gif() -> None:
    """T2-S4-40: Live-only 90s demo GIF and v0.1.0 git tag remain deferred in Sprint 4."""
    gif_files = list(REPO_ROOT.glob("*.gif")) + list((REPO_ROOT / "docs").rglob("*.gif"))
    assert not gif_files, f"Unexpected deferred GIF files present: {gif_files!r}"

    proc = subprocess.run(
        ["git", "tag", "-l", "v0.1.0"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15.0,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == "", f"Premature v0.1.0 tag exists: {proc.stdout!r}"
