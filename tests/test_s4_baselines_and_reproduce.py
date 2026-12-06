"""Unit and integration tests for Sprint 4 M3 deliverables.

Covers:
1. ``benchmarks/baselines.py`` (KeelCI vs Fixed-N pass@1, Naive LLM-Judge, AgentAssay SPRT)
2. ``benchmarks/reproduce.py`` (6-pillar offline execution, 3 XML-valid SVGs, Markdown,
   determinism, and ``--mode live`` / config error handling using ``tmp_path`` ONLY)
3. ``.github/workflows/keelci-gate.yml`` (strict LF, YAML schema, required CI steps & guards)
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.baselines import (  # noqa: E402
    COMPARATOR_NAMES,
    BaselineComparisonReport,
    run_baseline_comparison,
)
from benchmarks.fault_catalog.catalog import FAULT_IDS, HARD_NEGATIVE_IDS  # noqa: E402
from benchmarks.reproduce import main as reproduce_main  # noqa: E402
from benchmarks.reproduce import run_reproduction  # noqa: E402

from keelci.protocols import ExitCode  # noqa: E402

_PLAIN_ENV: dict[str, str] = {
    **os.environ,
    "NO_COLOR": "1",
    "TERM": "dumb",
    "COLUMNS": "160",
    "PYTHONUTF8": "1",
}


def _reject_non_finite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {token!r}")


# ---------------------------------------------------------------------------
# 1. benchmarks/baselines.py
# ---------------------------------------------------------------------------


def test_baseline_comparison_covers_all_15_scenarios_and_4_comparators() -> None:
    report = run_baseline_comparison(seed=42, n_tasks=50)
    assert isinstance(report, BaselineComparisonReport)
    assert report.scenario_ids == (*FAULT_IDS, *HARD_NEGATIVE_IDS)
    assert len(report.keelci_outcomes) == 15
    assert set(report.results_by_comparator.keys()) == set(COMPARATOR_NAMES)
    assert set(report.summaries.keys()) == set(COMPARATOR_NAMES)
    for comp in COMPARATOR_NAMES:
        assert len(report.results_by_comparator[comp]) == 15


def test_baseline_comparison_deterministic_and_json_safe() -> None:
    r1 = run_baseline_comparison(seed=42, n_tasks=50)
    r2 = run_baseline_comparison(seed=42, n_tasks=50)
    d1 = r1.to_dict()
    d2 = r2.to_dict()
    assert d1 == d2
    serialized = json.dumps(d1, allow_nan=False)
    json.loads(serialized, parse_constant=_reject_non_finite_json)


def test_baseline_comparison_fair_non_strawman_invariants() -> None:
    report = run_baseline_comparison(seed=42, n_tasks=50)

    keelci_sum = report.summaries["keelci"]
    fixed_sum = report.summaries["fixed_n_pass_at_1"]
    judge_sum = report.summaries["naive_llm_judge"]
    sprt_sum = report.summaries["agentassay_sprt"]

    # KeelCI: 12/12 scenario expectations met, 0% HN FPR, $0 spend, 100% blame, F12 localized.
    assert keelci_sum.faults_passed == 12
    assert keelci_sum.fault_recall_pct == 100.0
    assert keelci_sum.hard_negative_fpr_pct == 0.0
    assert keelci_sum.mean_compute_saved_pct >= 50.0
    assert keelci_sum.total_judge_spend_usd == 0.0
    assert keelci_sum.preflight_zero_cost_catches == 2
    assert keelci_sum.blame_accuracy_pct == 100.0
    assert keelci_sum.changepoint_localized is True

    # Fixed-N pass@1: non-strawman paired McNemar gives 0% HN FPR and catches pass-rate drops,
    # while yielding 0% early-stop savings and missing F4/F5/F6/F7/F9/F11.
    assert fixed_sum.hard_negative_fpr_pct == 0.0
    assert fixed_sum.mean_compute_saved_pct == 0.0
    assert fixed_sum.total_judge_spend_usd == 0.0
    assert fixed_sum.blame_accuracy_pct == 0.0
    assert fixed_sum.preflight_zero_cost_catches == 0
    fixed_by_id = {r.scenario_id: r for r in report.results_by_comparator["fixed_n_pass_at_1"]}
    for sid in ("F1", "F2", "F3", "F8", "F10", "F12"):
        assert fixed_by_id[sid].detected_alarm is True
        assert fixed_by_id[sid].compute_saved_pct == 0.0
    for sid in ("F4", "F5", "F6", "F7", "F9", "F11"):
        assert fixed_by_id[sid].passed_expectation is False

    # Naive LLM-Judge Proxy: pays per-trial judge API overhead, 0% early-stop savings,
    # suffers style/verbosity bias on HN1/HN2 while remaining unbiased on HN3.
    assert judge_sum.mean_compute_saved_pct == 0.0
    assert judge_sum.total_judge_spend_usd > 0.0
    assert judge_sum.hard_negative_fpr_pct > 0.0
    judge_by_id = {r.scenario_id: r for r in report.results_by_comparator["naive_llm_judge"]}
    assert judge_by_id["HN3"].details["style_bias"] == 0.0
    assert judge_by_id["HN3"].detected_alarm is False
    for sid in ("F4", "F5", "F6", "F7", "F9", "F11"):
        assert judge_by_id[sid].passed_expectation is False

    # AgentAssay SPRT: tie-invariant (0% HN FPR) with strong early-stop savings on pass drops,
    # but misses preflight MCP/scorer, single safety cliff, 3.6x cost trap, pruner, and blame.
    assert sprt_sum.hard_negative_fpr_pct == 0.0
    assert sprt_sum.total_judge_spend_usd == 0.0
    assert sprt_sum.blame_accuracy_pct == 0.0
    assert sprt_sum.changepoint_localized is False
    sprt_by_id = {r.scenario_id: r for r in report.results_by_comparator["agentassay_sprt"]}
    for sid in ("F1", "F2", "F3", "F8", "F10", "F12"):
        assert sprt_by_id[sid].detected_alarm is True
        assert sprt_by_id[sid].compute_saved_pct >= 50.0
    for sid in ("F4", "F5", "F6", "F7", "F9", "F11"):
        assert sprt_by_id[sid].passed_expectation is False


def test_baseline_comparison_validates_inputs() -> None:
    with pytest.raises(ValueError, match="seed"):
        run_baseline_comparison(seed=-1, n_tasks=50)
    with pytest.raises(ValueError, match="seed"):
        run_baseline_comparison(seed=True, n_tasks=50)
    with pytest.raises(ValueError, match="n_tasks"):
        run_baseline_comparison(seed=42, n_tasks=7)


# ---------------------------------------------------------------------------
# 2. benchmarks/reproduce.py (all outputs strictly inside tmp_path)
# ---------------------------------------------------------------------------


def test_reproduce_api_runs_all_6_pillars_and_generates_valid_svgs(tmp_path: Path) -> None:
    report_path = tmp_path / "docs" / "BENCHMARK_REPORT.md"
    assets_dir = tmp_path / "docs" / "assets"
    json_out = tmp_path / "summary.json"

    rep = run_reproduction(
        mode="offline",
        report_path=report_path,
        assets_dir=assets_dir,
        json_out=json_out,
        seed=42,
        mc_trials=200,
        n_tasks=50,
        ni_reps=10,
    )

    assert rep.api_spend_usd == 0.0
    assert rep.pillar1_custom_harbor.total_tasks == 10
    assert rep.pillar1_custom_harbor.oracle_pass_rate == 1.0
    assert rep.pillar1_custom_harbor.nop_pass_rate == 0.0

    assert rep.pillar2_agentdrift.total_traces == 1000
    assert rep.pillar2_agentdrift.duckdb_ingested == 1000
    assert rep.pillar2_agentdrift.ewma_recall >= 0.90
    assert rep.pillar2_agentdrift.cusum_recall >= 0.90
    assert rep.pillar2_agentdrift.ewma_mae_turns <= 3.0
    assert rep.pillar2_agentdrift.mode_a_65_passed is True
    assert rep.pillar2_agentdrift.mode_a_9_blocked is True

    assert rep.pillar3_tbench2.total_tasks == 16
    assert rep.pillar3_tbench2.exit_code == 0

    assert rep.pillar4_baselines.summaries["keelci"].faults_passed == 12
    assert rep.pillar5_calibration.trials == 200
    assert (rep.pillar5_calibration.rademacher_null.vw_fwer or 0.0) <= 0.05

    grid_n = [pt.n_val for pt in rep.pillar6_ni_power]
    for required_n in (9, 15, 29, 59, 149, 200):
        assert required_n in grid_n
    by_n = {pt.n_val: pt for pt in rep.pillar6_ni_power}
    assert by_n[9].mode_a_blocked is True
    assert by_n[29].mode_a_blocked is True
    assert by_n[59].mode_a_blocked is False
    assert by_n[9].mode_b_backend == "student_t"
    assert by_n[200].mode_b_backend == "empirical_bernstein"

    assert report_path.is_file()
    assert json_out.is_file()
    parsed_json = json.loads(
        json_out.read_text(encoding="utf-8"),
        parse_constant=_reject_non_finite_json,
    )
    assert parsed_json["seed"] == 42

    md_text = report_path.read_text(encoding="utf-8")
    for expected_token in (
        "KeelCI v0.1.0 Benchmark",
        "assets/early_stop_savings.svg",
        "assets/fwer_calibration.svg",
        "assets/mode_a_vs_mode_b_power.svg",
        "`F1`",
        "`F12`",
        "`HN1`",
        "`HN3`",
        "KeelCI (Dual-Anchor ONS + 5-Layer)",
        "Fixed-N pass@1",
        "Naive LLM-Judge Proxy",
        "AgentAssay SPRT",
    ):
        assert expected_token in md_text

    expected_svgs = (
        "early_stop_savings.svg",
        "fwer_calibration.svg",
        "mode_a_vs_mode_b_power.svg",
    )
    for svg_name in expected_svgs:
        svg_path = assets_dir / svg_name
        assert svg_path.is_file()
        svg_text = svg_path.read_text(encoding="utf-8")
        assert "NaN" not in svg_text
        assert "Infinity" not in svg_text
        assert 'xmlns="http://www.w3.org/2000/svg"' in svg_text
        root = ET.fromstring(svg_text)
        assert root.tag.endswith("svg")
        assert "viewBox" in root.attrib


def test_reproduce_cli_subprocess_and_determinism(tmp_path: Path) -> None:
    run1_dir = tmp_path / "run1"
    run2_dir = tmp_path / "run2"

    for run_dir in (run1_dir, run2_dir):
        cmd = [
            sys.executable,
            str(_REPO_ROOT / "benchmarks" / "reproduce.py"),
            "--mode",
            "offline",
            "--seed",
            "42",
            "--mc-trials",
            "120",
            "--n-tasks",
            "50",
            "--agentdrift-limit",
            "25",
            "--ni-reps",
            "4",
            "--report-path",
            str(run_dir / "BENCHMARK_REPORT.md"),
            "--assets-dir",
            str(run_dir / "assets"),
            "--json-out",
            str(run_dir / "summary.json"),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=_PLAIN_ENV,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=300,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "KeelCI reproduction complete" in proc.stdout

    assert (run1_dir / "BENCHMARK_REPORT.md").read_text(encoding="utf-8") == (
        run2_dir / "BENCHMARK_REPORT.md"
    ).read_text(encoding="utf-8")
    for svg_name in (
        "early_stop_savings.svg",
        "fwer_calibration.svg",
        "mode_a_vs_mode_b_power.svg",
    ):
        assert (run1_dir / "assets" / svg_name).read_text(encoding="utf-8") == (
            run2_dir / "assets" / svg_name
        ).read_text(encoding="utf-8")


def test_reproduce_live_mode_without_harbor_exits_infra_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> Any:
        if name == "harbor" or name.startswith("harbor."):
            raise ModuleNotFoundError("No module named 'harbor'")
        return real_import(name, package=package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    rc = reproduce_main(
        [
            "--mode",
            "live",
            "--report-path",
            str(tmp_path / "BENCHMARK_REPORT.md"),
            "--assets-dir",
            str(tmp_path / "assets"),
        ]
    )
    captured = capsys.readouterr()
    assert rc == int(ExitCode.INFRA_ERROR)
    assert "harbor" in captured.err.lower()


def test_reproduce_invalid_args_exit_usage_config(tmp_path: Path) -> None:
    rc_bad_trials = reproduce_main(
        [
            "--mc-trials",
            "0",
            "--report-path",
            str(tmp_path / "r.md"),
            "--assets-dir",
            str(tmp_path / "a"),
        ]
    )
    assert rc_bad_trials == int(ExitCode.USAGE_CONFIG)

    rc_missing_path = reproduce_main(
        [
            "--agentdrift-path",
            str(tmp_path / "does_not_exist.jsonl"),
            "--report-path",
            str(tmp_path / "r.md"),
            "--assets-dir",
            str(tmp_path / "a"),
        ]
    )
    assert rc_missing_path == int(ExitCode.USAGE_CONFIG)


# ---------------------------------------------------------------------------
# 3. .github/workflows/keelci-gate.yml
# ---------------------------------------------------------------------------


def test_keelci_gate_workflow_yaml_lf_and_required_gates() -> None:
    wf_path = _REPO_ROOT / ".github" / "workflows" / "keelci-gate.yml"
    assert wf_path.is_file()

    raw_bytes = wf_path.read_bytes()
    assert b"\r\n" not in raw_bytes, "Workflow must use strict LF line endings"

    parsed = yaml.safe_load(raw_bytes.decode("utf-8"))
    assert isinstance(parsed, dict)
    # PyYAML parses unquoted `on` under YAML 1.1 as boolean True; accept either "on" or True.
    assert "on" in parsed or True in parsed
    assert parsed.get("permissions", {}).get("contents") == "read"

    jobs = parsed.get("jobs", {})
    assert isinstance(jobs, dict) and jobs
    gate_job = jobs["keelci-gate"]
    steps = gate_job["steps"]
    assert isinstance(steps, list) and len(steps) >= 8

    all_runs = "\n".join(str(step.get("run", "")) for step in steps)
    for required_cmd in (
        "uv run ruff check src tests benchmarks",
        "uv run mypy src --strict",
        "uv run pytest -v",
        "keelci lock",
        "keelci diff",
        "keelci gate",
        "keelci blame",
        "keelci prune",
        "keelci report",
        "keelci calibrate --trials 10000",
        "validate_sarif_210",
        "--no-live",
        "benchmarks/reproduce.py",
    ):
        assert required_cmd in all_runs, f"Missing CI command: {required_cmd}"

    assert "--no-verify" not in all_runs

    upload_steps = [
        s for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact@")
    ]
    assert len(upload_steps) == 1

    pr_comment_steps = [
        s for s in steps if str(s.get("uses", "")).startswith("actions/github-script@")
    ]
    assert len(pr_comment_steps) == 1
    pr_if = str(pr_comment_steps[0].get("if", ""))
    assert "github.event_name == 'pull_request'" in pr_if
    assert "github.event.pull_request.head.repo.full_name == github.repository" in pr_if
