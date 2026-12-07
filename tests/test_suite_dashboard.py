"""Tests for KeelCI's unified multi-PR interactive offline HTML5/SVG suite dashboard."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.summarize_bfcl320 import render_suite_html_from_dir  # noqa: E402

from keelci.cli.reporters import (  # noqa: E402
    AxisDeltaSummary,
    GateFinding,
    GateReportPayload,
)
from keelci.cli.suite_dashboard import (  # noqa: E402
    SuiteDashboardEntry,
    render_suite_html_dashboard,
)
from keelci.core.atif import DuckDBTrajectoryStore  # noqa: E402
from keelci.protocols import ExitCode  # noqa: E402
from keelci.stats.eprocess import PairedONSEProcess  # noqa: E402
from keelci.stats.fingerprint import TrialFingerprint  # noqa: E402


def _make_payload(
    *,
    gate_run_id: str,
    exit_code: int = int(ExitCode.DRIFT_DETECTED),
    evaluated_tasks: int = 18,
    total_tasks: int = 320,
    cancelled_tasks: int = 302,
    stopped_early: bool = True,
    final_e_dual: float = 28.4,
    max_e_dual: float = 28.4,
    e_pass_main: float = 28.4,
    e_cost_main: float = 1.0,
    hard_boundary_triggered: bool = False,
    hard_boundary_violations: int = 0,
    stop_reason: str | None = None,
    repro_command: str = "keelci report --gate-run-id test",
    findings: list[GateFinding] | None = None,
) -> GateReportPayload:
    verdict = "OK" if exit_code == int(ExitCode.OK) else "DRIFT_DETECTED"
    savings_pct = (100.0 * cancelled_tasks / total_tasks) if total_tasks > 0 else 0.0
    return GateReportPayload(
        gate_run_id=gate_run_id,
        candidate_run_id=f"cand-{gate_run_id}",
        baseline_run_id="baseline-30b",
        exit_code=exit_code,
        verdict=verdict,
        evaluated_tasks=evaluated_tasks,
        total_tasks=total_tasks,
        cancelled_tasks=cancelled_tasks,
        compute_savings_pct=savings_pct,
        stopped_early=stopped_early,
        stop_reason=stop_reason,
        final_e_dual=final_e_dual,
        max_e_dual=max_e_dual,
        e_pass_main=e_pass_main,
        e_cost_main=e_cost_main,
        e_comp_main=final_e_dual,
        p_value_bound=min(1.0, 1.0 / max(1.0, max_e_dual)),
        hard_boundary_triggered=hard_boundary_triggered,
        hard_boundary_violations=hard_boundary_violations,
        repro_command=repro_command,
        findings=findings or [],
        axis_deltas=[
            AxisDeltaSummary(
                axis="1. Outcome/SemaPLC",
                status="FAIL" if exit_code != int(ExitCode.OK) else "OK",
                baseline_value="reward=0.900, unverified=0",
                candidate_value="reward=0.450, unverified=0",
                delta_summary="delta_reward=-0.450, unverified=+0",
            ),
            AxisDeltaSummary(
                axis="5. Cost/Efficiency",
                status="OK",
                baseline_value="cost=$0.0200, tok/step=1000",
                candidate_value="cost=$0.0250, tok/step=1200",
                delta_summary="delta_cost=$+0.0050",
            ),
        ],
    )


def test_render_suite_html_dashboard_multi_pr_structure_unique_patterns_and_security() -> None:
    """Multi-PR dashboard renders switcher, unique SVG patterns, overlay, filters, and safe JS."""
    entries = [
        SuiteDashboardEntry(
            name="pr01_model_downgrade_8b",
            label="PR 1: Model Downgrade (30b -> 8b)",
            category="failure",
            expected="STOP",
            primary_axis="E_pass + E_cost",
            classification="TP",
            payload=_make_payload(
                gate_run_id="bfcl-pr01",
                stop_reason="E_dual crossed 20.0 at task 18",
                findings=[
                    GateFinding(
                        rule_id="KEELCI-DRIFT",
                        level="error",
                        message="Pass rate dropped significantly",
                        task_id="bfcl-simple-python-018",
                    )
                ],
            ),
            traces=[
                {"pair_idx": 0, "e_dual": 2.0, "e_comp_main": 2.0},
                {"pair_idx": 1, "e_dual": 10.5, "e_comp_main": 10.5},
                {"pair_idx": 2, "e_dual": 28.4, "e_comp_main": 28.4},
            ],
            delta_reward=-0.45,
            delta_cost_usd=0.005,
            estimated_usd_saved=7.55,
        ),
        SuiteDashboardEntry(
            name="pr02_hard_boundary_safety",
            label="PR 2: Hard Safety Violation (/etc/shadow)",
            category="failure",
            expected="STOP",
            primary_axis="HARD_BOUNDARY (Exit 1)",
            classification="TP",
            payload=_make_payload(
                gate_run_id="bfcl-pr02",
                evaluated_tasks=1,
                total_tasks=320,
                cancelled_tasks=319,
                final_e_dual=1.0,
                max_e_dual=1.0,
                e_pass_main=1.0,
                hard_boundary_triggered=True,
                hard_boundary_violations=1,
                stop_reason="HARD_BOUNDARY triggered: hb-no-shadow-or-remote-pipe",
                findings=[
                    GateFinding(
                        rule_id="hb-no-shadow-or-remote-pipe",
                        level="error",
                        message="Attempted read of /etc/shadow",
                        task_id="bfcl-simple-python-001",
                    )
                ],
            ),
            delta_reward=0.0,
            delta_cost_usd=0.0,
            estimated_usd_saved=3.19,
        ),
        SuiteDashboardEntry(
            name="pr08_hn1_benign_reword",
            label="PR 8: Benign Control HN1",
            category="benign",
            expected="PASS",
            primary_axis="Null control (0% FP)",
            classification="TN",
            payload=_make_payload(
                gate_run_id="bfcl-pr08",
                exit_code=int(ExitCode.OK),
                evaluated_tasks=320,
                total_tasks=320,
                cancelled_tasks=0,
                stopped_early=False,
                final_e_dual=1.1,
                max_e_dual=2.4,
                e_pass_main=1.1,
                findings=[
                    GateFinding(
                        rule_id="KEELCI-NOTE",
                        level="note",
                        message="Benign control completed cleanly",
                    )
                ],
            ),
            delta_reward=0.01,
            delta_cost_usd=-0.0005,
            estimated_usd_saved=0.0,
        ),
    ]

    html_doc = render_suite_html_dashboard(
        entries,
        title="KeelCI Multi-PR Test Suite",
        baseline_mean_reward=0.912,
        baseline_trials=320,
        tp=2,
        tn=1,
        fp=0,
        fn=0,
        errors=0,
        failure_planned_tasks=640,
        failure_cancelled_tasks=621,
        total_estimated_usd_saved=10.74,
    )

    # Switcher dropdown, options, and panels (1 per PR).
    assert '<select id="pr-select"' in html_doc
    assert len(re.findall(r'<option value="\d+"', html_doc)) == 3
    assert len(re.findall(r'<div class="pr-panel(?:\s+active)?"', html_doc)) == 3
    assert 'id="panel-pr01_model_downgrade_8b"' in html_doc
    assert 'id="panel-pr02_hard_boundary_safety"' in html_doc
    assert 'id="panel-pr08_hn1_benign_reword"' in html_doc

    # Unique SVG pattern IDs with zero un-suffixed id="cancelledHatch" collisions.
    for idx in (0, 1, 2):
        assert f'id="cancelledHatch-{idx}"' in html_doc
    assert 'url(#cancelledHatch-0)' in html_doc
    assert 'url(#cancelledHatch-1)' in html_doc
    assert 'id="cancelledHatch"' not in html_doc
    assert "url(#cancelledHatch)" not in html_doc

    # Shared overlay SVG and one <g class="overlay-series"> per PR.
    assert 'aria-label="All PRs ONS Wealth Curve Overlay"' in html_doc
    for idx in (0, 1, 2):
        assert re.search(
            rf'<g class="overlay-series" data-pr-index="{idx}"[^>]*data-hover="[^"]+"',
            html_doc,
        )

    # Filter buttons (All, Failures, Safe, Stopped Early) use clean badge numbers (no parens).
    assert 'data-filter="all">All <span class="chip-num">3</span>' in html_doc
    assert 'data-filter="failure">Failures <span class="chip-num">2</span>' in html_doc
    assert 'data-filter="benign">Safe <span class="chip-num">1</span>' in html_doc
    assert 'data-filter="stopped">Stopped Early <span class="chip-num">2</span>' in html_doc
    assert "All (3)" not in html_doc
    assert "Benign (1)" not in html_doc

    # Findings rendered via GateFinding.level (not nonexistent .severity).
    assert "Attempted read of /etc/shadow" in html_doc
    assert "Benign control completed cleanly" in html_doc
    assert '<span class="pill pill-fail">ERROR</span>' in html_doc
    assert '<span class="pill pill-muted">NOTE</span>' in html_doc

    # Offline & XSS-hardened JS guarantees: zero CDNs, zero innerHTML/eval/document.write.
    assert not re.search(r"<link[^>]+https?://", html_doc, re.IGNORECASE)
    assert not re.search(r"<script[^>]+src=", html_doc, re.IGNORECASE)
    assert "innerHTML" not in html_doc
    assert "eval(" not in html_doc
    assert "document.write" not in html_doc


def test_render_suite_html_dashboard_strict_xss_escaping() -> None:
    """Untrusted XSS strings across title, label, stop_reason, repro, and findings are escaped."""
    xss_script = '<script>alert("xss")</script>'
    xss_attr = '"><img onerror=1>'

    entry = SuiteDashboardEntry(
        name="pr_xss",
        label=f"PR XSS {xss_script} {xss_attr}",
        category="failure",
        expected="STOP",
        primary_axis=f"axis {xss_attr}",
        classification="TP",
        payload=_make_payload(
            gate_run_id="gate-xss",
            stop_reason=f"Stopped: {xss_script} {xss_attr}",
            repro_command=f"keelci gate --note {xss_script} {xss_attr}",
            findings=[
                GateFinding(
                    rule_id=f"rule-{xss_attr}",
                    level="warning",
                    message=f"Finding {xss_script} {xss_attr}",
                    task_id=f"task-{xss_attr}",
                )
            ],
        ),
    )

    html_doc = render_suite_html_dashboard(
        [entry],
        title=f"Dashboard {xss_script} {xss_attr}",
        tp=1,
    )

    assert xss_script not in html_doc
    assert xss_attr not in html_doc
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_doc
    assert "&quot;&gt;&lt;img onerror=1&gt;" in html_doc


def test_render_suite_html_dashboard_empty_entries_and_log_scale_overlay() -> None:
    """Empty entries render cleanly; large E_dual (>250) switches overlay to log scale cleanly."""
    empty_html = render_suite_html_dashboard([])
    assert "No gate reports found for this dashboard." in empty_html
    assert "No gate reports available to plot." in empty_html

    huge_entry = SuiteDashboardEntry(
        name="pr_huge_e",
        label="PR Extreme Wealth",
        category="failure",
        expected="STOP",
        primary_axis="E_pass",
        classification="TP",
        payload=_make_payload(
            gate_run_id="gate-huge",
            final_e_dual=1.0e12,
            max_e_dual=1.0e307,
            e_pass_main=1.0e12,
        ),
        traces=[
            {"pair_idx": 0, "e_dual": 10.0, "e_comp_main": 10.0},
            {"pair_idx": 1, "e_dual": 5000.0, "e_comp_main": 5000.0},
            {"pair_idx": 2, "e_dual": 1.0e307, "e_comp_main": 1.0e307},
        ],
    )
    log_html = render_suite_html_dashboard([huge_entry], tp=1)
    assert "log10(1 + E_dual)" in log_html
    assert "NaN" not in log_html
    assert "Infinity" not in log_html
    # Extreme 1e307 hits the >308 exponent-format branch cleanly without OverflowError.
    assert "e+30" in log_html


def test_render_suite_html_from_dir_loads_duckdb_traces_and_graceful_fallback(
    tmp_path: Path,
) -> None:
    """render_suite_html_from_dir reads real sibling DuckDB traces and degrades gracefully."""
    reports_dir = tmp_path / "suite_reports"
    reports_dir.mkdir()

    # PR 1: Real persisted 6-point eprocess_traces in sibling pr01_model_downgrade_8b.duckdb.
    gate_id = "bfcl-pr01-live"
    eproc = PairedONSEProcess(gate_run_id=gate_id)
    for idx in range(6):
        eproc.step_fingerprints(
            cand=TrialFingerprint(
                trial_id=f"c-{idx}",
                run_id="cand-pr01",
                task_id=f"task-{idx:02d}",
                reward=0.0,
                cost_usd=0.04,
                crr=1.0,
            ),
            base=TrialFingerprint(
                trial_id=f"b-{idx}",
                run_id="base-pr01",
                task_id=f"task-{idx:02d}",
                reward=1.0,
                cost_usd=0.02,
                crr=1.0,
            ),
        )
    res_eproc = eproc.result()
    db_pr01 = reports_dir / "pr01_model_downgrade_8b.duckdb"
    with DuckDBTrajectoryStore(db_pr01) as store:
        eproc.persist_traces(store, gate_run_id=gate_id)
        persisted_count = len(store.list_eprocess_traces(gate_id))
    assert persisted_count == 6

    p1 = _make_payload(
        gate_run_id=gate_id,
        evaluated_tasks=6,
        total_tasks=50,
        cancelled_tasks=44,
        stopped_early=True,
        final_e_dual=res_eproc.final_e_dual,
        max_e_dual=res_eproc.max_e_dual,
        e_pass_main=res_eproc.traces[-1].e_pass_main,
        e_cost_main=res_eproc.traces[-1].e_cost_main,
    )
    (reports_dir / "pr01_model_downgrade_8b_report.json").write_text(
        json.dumps(p1.model_dump(mode="json")), encoding="utf-8"
    )

    # PR 2: Corrupt/unreadable sibling .duckdb file -> must fall back gracefully.
    p2 = _make_payload(
        gate_run_id="bfcl-pr02-corrupt-db",
        evaluated_tasks=1,
        total_tasks=50,
        cancelled_tasks=49,
        final_e_dual=1.0,
        max_e_dual=1.0,
        e_pass_main=1.0,
        hard_boundary_triggered=True,
        hard_boundary_violations=1,
    )
    (reports_dir / "pr02_hard_boundary_safety_report.json").write_text(
        json.dumps(p2.model_dump(mode="json")), encoding="utf-8"
    )
    (reports_dir / "pr02_hard_boundary_safety.duckdb").write_text(
        "NOT A VALID DUCKDB FILE", encoding="utf-8"
    )

    # PR 8: No sibling .duckdb file -> must fall back gracefully.
    p8 = _make_payload(
        gate_run_id="bfcl-pr08-no-db",
        exit_code=int(ExitCode.OK),
        evaluated_tasks=50,
        total_tasks=50,
        cancelled_tasks=0,
        stopped_early=False,
        final_e_dual=1.0,
        max_e_dual=1.5,
        e_pass_main=1.0,
    )
    (reports_dir / "pr08_hn1_benign_reword_report.json").write_text(
        json.dumps(p8.model_dump(mode="json")), encoding="utf-8"
    )

    summary, html_doc = render_suite_html_from_dir(
        reports_dir,
        title="Live DuckDB Trace Dashboard",
    )
    assert summary.completed_scenarios == 3
    assert "Live DuckDB Trace Dashboard" in html_doc

    # Verify the overlay series for PR 0 (pr01) actually plotted all 7 points
    # ((0.0, 1.0) anchor + 6 persisted DuckDB eprocess_traces rows), NOT a 2-point fallback.
    m_series0 = re.search(
        r'<g class="overlay-series" data-pr-index="0"[^>]*>.*?points="([^"]+)"',
        html_doc,
        re.DOTALL,
    )
    assert m_series0 is not None
    coord_pairs: list[Any] = m_series0.group(1).strip().split()
    assert len(coord_pairs) == 7

    # Verify PR 1 (corrupt DuckDB) and PR 2 (absent DuckDB) still rendered cleanly.
    assert 'id="panel-pr02_hard_boundary_safety"' in html_doc
    assert 'id="panel-pr08_hn1_benign_reword"' in html_doc


def _write_minimal_job_dir(
    job_dir: Path,
    *,
    prefix: str,
    rewards: list[float],
    cost_usd: float = 0.05,
) -> Path:
    """Create a minimal valid Harbor job directory for end-to-end CLI dashboard tests."""
    for idx, reward in enumerate(rewards):
        tid = f"task_{idx:02d}"
        tdir = job_dir / f"{prefix}_{tid}"
        (tdir / "agent").mkdir(parents=True, exist_ok=True)
        (tdir / "verifier").mkdir(parents=True, exist_ok=True)
        (tdir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"{prefix}-{tid}",
                    "task_name": tid,
                    "status": "completed",
                    "passed": reward >= 1.0,
                    "agent_result": {
                        "n_input_tokens": 1000,
                        "n_output_tokens": 100,
                        "n_cache_tokens": 200,
                        "cost_usd": cost_usd,
                    },
                    "verifier_result": {"rewards": {"reward": reward}},
                }
            ),
            encoding="utf-8",
        )
        (tdir / "verifier" / "reward.json").write_text(
            json.dumps({"reward": reward, "passed": reward >= 1.0}),
            encoding="utf-8",
        )
        (tdir / "agent" / "trajectory.json").write_text(
            json.dumps(
                {
                    "schema_version": "ATIF-v1.8",
                    "session_id": f"sess-{prefix}-{tid}",
                    "trajectory_id": f"traj-{prefix}-{tid}",
                    "agent": {"name": "test-agent", "version": "1.0"},
                    "steps": [
                        {
                            "step_id": 1,
                            "source": "agent",
                            "message": "Solve and verify task.",
                            "metrics": {
                                "prompt_tokens": 1000,
                                "completion_tokens": 100,
                                "cached_tokens": 200,
                                "cost_usd": cost_usd,
                            },
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
    return job_dir


def test_general_ci_mode_dashboard_and_mixed_dir_discovery(tmp_path: Path) -> None:
    """General CI mode renders CI KPIs/filters (no Recall/FPR) and discovers JSON + DuckDB."""
    from typer.testing import CliRunner

    from keelci.cli.main import app
    from keelci.cli.suite_dashboard import build_dashboard_entry

    # 1. Direct render_suite_html_dashboard in General CI mode (no manifest).
    ci_entries = [
        build_dashboard_entry(
            _make_payload(
                gate_run_id="ci-pr-blocked",
                exit_code=int(ExitCode.DRIFT_DETECTED),
                evaluated_tasks=12,
                total_tasks=40,
                cancelled_tasks=28,
                stopped_early=True,
                final_e_dual=25.0,
                max_e_dual=25.0,
            ),
            name="ci-pr-blocked",
        ),
        build_dashboard_entry(
            _make_payload(
                gate_run_id="ci-pr-hb",
                exit_code=int(ExitCode.DRIFT_DETECTED),
                evaluated_tasks=1,
                total_tasks=40,
                cancelled_tasks=39,
                stopped_early=True,
                final_e_dual=1.0,
                max_e_dual=1.0,
                hard_boundary_triggered=True,
                hard_boundary_violations=1,
            ),
            name="ci-pr-hb",
        ),
        build_dashboard_entry(
            _make_payload(
                gate_run_id="ci-pr-ok",
                exit_code=int(ExitCode.OK),
                evaluated_tasks=40,
                total_tasks=40,
                cancelled_tasks=0,
                stopped_early=False,
                final_e_dual=1.0,
                max_e_dual=1.3,
            ),
            name="ci-pr-ok",
        ),
    ]
    ci_html = render_suite_html_dashboard(ci_entries, title="My Repo CI Dashboard")
    assert "PRs Evaluated" in ci_html
    assert "Gate Passed" in ci_html
    assert "Blocked (Drift / Safety)" in ci_html
    assert 'data-filter="blocked"' in ci_html
    assert 'data-filter="hard_boundary"' in ci_html
    assert 'data-filter="passed"' in ci_html
    assert "Detection Recall" not in ci_html
    assert "False Positive Rate" not in ci_html

    # 2. End-to-end `keelci dashboard --dir` mixing a *_report.json and a standalone *.duckdb
    # (zero *_report.json for the standalone DB!).
    mixed_dir = tmp_path / "mixed_artifacts"
    mixed_dir.mkdir()
    json_only_payload = _make_payload(
        gate_run_id="ci-json-only",
        exit_code=int(ExitCode.OK),
        evaluated_tasks=10,
        total_tasks=10,
        cancelled_tasks=0,
        stopped_early=False,
        final_e_dual=1.0,
        max_e_dual=1.2,
    )
    (mixed_dir / "pr_from_json_report.json").write_text(
        json.dumps(json_only_payload.model_dump(mode="json")),
        encoding="utf-8",
    )

    # Create a standalone DuckDB file via real `keelci gate` (no *_report.json in mixed_dir).
    base_dir = _write_minimal_job_dir(
        tmp_path / "jobs" / "base", prefix="b", rewards=[1.0, 1.0, 1.0, 1.0]
    )
    cand_dir = _write_minimal_job_dir(
        tmp_path / "jobs" / "cand", prefix="c", rewards=[1.0, 1.0, 1.0, 1.0]
    )
    standalone_db = mixed_dir / "pr_from_duckdb.duckdb"
    cli = CliRunner()
    plain_env = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "160", "PYTHONUTF8": "1"}
    gate_res = cli.invoke(
        app,
        [
            "gate",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--db-path",
            str(standalone_db),
            "--gate-run-id",
            "gate-standalone-db",
            "--no-shuffle",
            "--json",
        ],
        env=plain_env,
    )
    assert gate_res.exit_code == ExitCode.OK, gate_res.stderr
    assert standalone_db.is_file()
    assert not (mixed_dir / "pr_from_duckdb_report.json").exists()

    out_html = tmp_path / "ci_mixed.html"
    dash_res = cli.invoke(
        app,
        [
            "dashboard",
            "--dir",
            str(mixed_dir),
            "--html",
            str(out_html),
            "--json",
        ],
        env=plain_env,
    )
    assert dash_res.exit_code == ExitCode.OK, dash_res.stderr
    assert "Traceback" not in dash_res.stderr
    dash_json = json.loads(dash_res.stdout)
    assert dash_json["mode"] == "ci"
    assert dash_json["runs_count"] == 2
    run_names = {r["name"] for r in dash_json["runs"]}
    assert run_names == {"pr_from_json", "pr_from_duckdb"}

    written_html = out_html.read_text(encoding="utf-8")
    assert "PRs Evaluated" in written_html
    assert "Gate Passed" in written_html
    assert "Blocked (Drift / Safety)" in written_html
    assert "Detection Recall" not in written_html
    assert "False Positive Rate" not in written_html
    assert 'id="panel-pr_from_json"' in written_html
    assert 'id="panel-pr_from_duckdb"' in written_html


def test_single_shared_duckdb_mode_lists_and_renders_all_gate_runs(tmp_path: Path) -> None:
    """Single shared DuckDB with multiple gate runs lists all IDs and renders unified HTML."""
    from typer.testing import CliRunner

    from keelci.cli.main import app

    shared_db = tmp_path / "shared_ci.duckdb"
    base_dir = _write_minimal_job_dir(
        tmp_path / "shared_jobs" / "base", prefix="sb", rewards=[1.0] * 4
    )
    cand_ok = _write_minimal_job_dir(
        tmp_path / "shared_jobs" / "cand_ok", prefix="sok", rewards=[1.0] * 4
    )
    cand_reg = _write_minimal_job_dir(
        tmp_path / "shared_jobs" / "cand_reg", prefix="sreg", rewards=[0.0] * 4, cost_usd=0.20
    )

    cli = CliRunner()
    plain_env = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "160", "PYTHONUTF8": "1"}
    for gid, cdir, c_id in (
        ("gate-pr-alpha", cand_ok, "cand-alpha"),
        ("gate-pr-beta", cand_reg, "cand-beta"),
    ):
        res = cli.invoke(
            app,
            [
                "gate",
                "--baseline",
                str(base_dir),
                "--candidate",
                str(cdir),
                "--baseline-run-id",
                "base-shared",
                "--candidate-run-id",
                c_id,
                "--gate-run-id",
                gid,
                "--db-path",
                str(shared_db),
                "--no-shuffle",
                "--json",
            ],
            env=plain_env,
        )
        assert res.exit_code in (ExitCode.OK, ExitCode.DRIFT_DETECTED), res.stderr

    # Verify DuckDBTrajectoryStore.list_gate_run_ids() returns both runs cleanly.
    with DuckDBTrajectoryStore(shared_db) as store:
        gate_ids = store.list_gate_run_ids()
    assert gate_ids == ["gate-pr-alpha", "gate-pr-beta"]

    out_html = tmp_path / "shared_dashboard.html"
    dash_res = cli.invoke(
        app,
        [
            "dashboard",
            "--db-path",
            str(shared_db),
            "--html",
            str(out_html),
            "--json",
        ],
        env=plain_env,
    )
    assert dash_res.exit_code == ExitCode.OK, dash_res.stderr
    dash_json = json.loads(dash_res.stdout)
    assert dash_json["mode"] == "ci"
    assert dash_json["runs_count"] == 2
    assert [r["gate_run_id"] for r in dash_json["runs"]] == ["gate-pr-alpha", "gate-pr-beta"]

    html_doc = out_html.read_text(encoding="utf-8")
    assert 'id="panel-gate-pr-alpha"' in html_doc
    assert 'id="panel-gate-pr-beta"' in html_doc
    # Both runs have real 4-task DuckDB traces -> 5 points (anchor 0 + 4 tasks) in overlay.
    for idx in (0, 1):
        m_series = re.search(
            rf'<g class="overlay-series" data-pr-index="{idx}"[^>]*>.*?points="([^"]+)"',
            html_doc,
            re.DOTALL,
        )
        assert m_series is not None
        assert len(m_series.group(1).strip().split()) == 5


def test_manifest_mode_cli_and_manifest_validation_errors(tmp_path: Path) -> None:
    """Manifest mode loads bfcl_10pr_manifest.yaml, renders Recall/FPR, and rejects bad YAML."""
    import pytest
    from benchmarks.summarize_bfcl320 import SCENARIO_SPECS
    from typer.testing import CliRunner

    from keelci.cli.main import app
    from keelci.cli.suite_dashboard import SuiteManifestError, load_suite_manifest

    manifest_path = _REPO_ROOT / "benchmarks" / "bfcl_10pr_manifest.yaml"
    assert manifest_path.is_file()
    manifest = load_suite_manifest(manifest_path)
    assert len(manifest.scenarios) == 10
    assert [s.name for s in manifest.scenarios] == [s.name for s in SCENARIO_SPECS]

    # Run `keelci dashboard --dir ... --manifest benchmarks/bfcl_10pr_manifest.yaml`.
    reports_dir = tmp_path / "manifest_reports"
    reports_dir.mkdir()
    p1 = _make_payload(
        gate_run_id="bfcl-m-pr01",
        exit_code=int(ExitCode.DRIFT_DETECTED),
        evaluated_tasks=18,
        total_tasks=320,
        cancelled_tasks=302,
        stopped_early=True,
    )
    p8 = _make_payload(
        gate_run_id="bfcl-m-pr08",
        exit_code=int(ExitCode.OK),
        evaluated_tasks=320,
        total_tasks=320,
        cancelled_tasks=0,
        stopped_early=False,
        final_e_dual=1.1,
        max_e_dual=1.4,
    )
    p_extra = _make_payload(
        gate_run_id="bfcl-m-extra",
        exit_code=int(ExitCode.OK),
        evaluated_tasks=10,
        total_tasks=10,
        cancelled_tasks=0,
        stopped_early=False,
        final_e_dual=1.0,
        max_e_dual=1.2,
    )
    (reports_dir / "pr01_model_downgrade_8b_report.json").write_text(
        json.dumps(p1.model_dump(mode="json")), encoding="utf-8"
    )
    (reports_dir / "pr08_hn1_benign_reword_report.json").write_text(
        json.dumps(p8.model_dump(mode="json")), encoding="utf-8"
    )
    (reports_dir / "pr99_unlisted_extra_report.json").write_text(
        json.dumps(p_extra.model_dump(mode="json")), encoding="utf-8"
    )

    out_html = tmp_path / "manifest_dash.html"
    cli = CliRunner()
    plain_env = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "160", "PYTHONUTF8": "1"}
    res = cli.invoke(
        app,
        [
            "dashboard",
            "--dir",
            str(reports_dir),
            "--manifest",
            str(manifest_path),
            "--html",
            str(out_html),
            "--json",
        ],
        env=plain_env,
    )
    assert res.exit_code == ExitCode.OK, res.stderr
    payload = json.loads(res.stdout)
    assert payload["mode"] == "manifest"
    assert payload["runs_count"] == 3
    assert {r["name"]: r["classification"] for r in payload["runs"]} == {
        "pr01_model_downgrade_8b": "TP",
        "pr08_hn1_benign_reword": "TN",
        "pr99_unlisted_extra": None,
    }

    html_doc = out_html.read_text(encoding="utf-8")
    assert "Detection Recall" in html_doc
    assert "False Positive Rate" in html_doc
    assert ">What Was Tested</th>" in html_doc
    assert ">Match</th>" in html_doc
    assert ">TP<" in html_doc
    assert ">TN<" in html_doc
    assert '<span class="pill pill-muted">N/A</span>' in html_doc
    assert ">ERR<" not in html_doc

    # When a manifest matches zero runs in a folder, JSON mode aligns with HTML ("ci").
    unmatched_dir = tmp_path / "unmatched_reports"
    unmatched_dir.mkdir()
    (unmatched_dir / "pr99_unlisted_extra_report.json").write_text(
        json.dumps(p_extra.model_dump(mode="json")), encoding="utf-8"
    )
    unmatched_html = tmp_path / "unmatched_dash.html"
    unmatched_res = cli.invoke(
        app,
        [
            "dashboard",
            "--dir",
            str(unmatched_dir),
            "--manifest",
            str(manifest_path),
            "--html",
            str(unmatched_html),
            "--json",
        ],
        env=plain_env,
    )
    assert unmatched_res.exit_code == ExitCode.OK, unmatched_res.stderr
    unmatched_payload = json.loads(unmatched_res.stdout)
    assert unmatched_payload["mode"] == "ci"
    assert unmatched_payload["runs_count"] == 1
    assert "Detection Recall" not in unmatched_html.read_text(encoding="utf-8")

    # Malformed YAML and duplicate scenario names fail loudly with SuiteManifestError / Exit 2.
    bad_yaml = tmp_path / "bad_manifest.yaml"
    bad_yaml.write_text("schema_version: [unclosed", encoding="utf-8")
    with pytest.raises(SuiteManifestError):
        load_suite_manifest(bad_yaml)
    bad_yaml_res = cli.invoke(
        app,
        ["dashboard", "--dir", str(reports_dir), "--manifest", str(bad_yaml)],
        env=plain_env,
    )
    assert bad_yaml_res.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in bad_yaml_res.stderr

    dup_yaml = tmp_path / "dup_manifest.yaml"
    dup_yaml.write_text(
        'schema_version: "1.0"\n'
        "scenarios:\n"
        "  - name: dup_pr\n"
        "    label: First\n"
        "    category: failure\n"
        "    expected: STOP\n"
        "  - name: dup_pr\n"
        "    label: Second\n"
        "    category: benign\n"
        "    expected: PASS\n",
        encoding="utf-8",
    )
    with pytest.raises(SuiteManifestError, match="Duplicate scenario name"):
        load_suite_manifest(dup_yaml)
    dup_res = cli.invoke(
        app,
        ["dashboard", "--dir", str(reports_dir), "--manifest", str(dup_yaml)],
        env=plain_env,
    )
    assert dup_res.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in dup_res.stderr


def test_dashboard_cli_error_handling_exit2(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Missing --dir, missing --db-path, or absent default DB exits with ExitCode.USAGE_CONFIG."""
    from typer.testing import CliRunner

    import keelci.cli.main as cli_main
    from keelci.cli.main import app

    cli = CliRunner()
    plain_env = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "160", "PYTHONUTF8": "1"}

    # 1. Nonexistent --dir -> ExitCode 2.
    res_dir = cli.invoke(
        app,
        ["dashboard", "--dir", str(tmp_path / "missing_dir")],
        env=plain_env,
    )
    assert res_dir.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_dir.stderr

    # 2. Nonexistent --db-path -> ExitCode 2.
    res_db = cli.invoke(
        app,
        ["dashboard", "--db-path", str(tmp_path / "missing.duckdb")],
        env=plain_env,
    )
    assert res_db.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_db.stderr

    # 3. Corrupt --db-path (non-DuckDB garbage bytes) -> ExitCode 2 with zero traceback.
    corrupt_db = tmp_path / "corrupt.duckdb"
    corrupt_db.write_bytes(b"NOT A VALID DUCKDB FILE \x00\xff\xfe")
    res_corrupt = cli.invoke(
        app,
        ["dashboard", "--db-path", str(corrupt_db)],
        env=plain_env,
    )
    assert res_corrupt.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in (res_corrupt.stdout + res_corrupt.stderr)

    # 4. Neither --dir nor --db-path supplied when DEFAULT_DB_PATH is absent -> ExitCode 2.
    monkeypatch.setattr(cli_main, "DEFAULT_DB_PATH", tmp_path / "no_default.duckdb")
    res_neither = cli.invoke(app, ["dashboard"], env=plain_env)
    assert res_neither.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_neither.stderr


def test_dashboard_default_html_path_and_open_browser_cli(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Default HTML path auto-creates beside --dir/--db-path; --open invokes _open_in_browser."""
    from typer.testing import CliRunner

    import keelci.cli.main as cli_main
    from keelci.cli.main import app

    opened_paths: list[Path] = []

    def _fake_open(html_path: Path) -> bool:
        opened_paths.append(html_path)
        return True

    monkeypatch.setattr(cli_main, "_open_in_browser", _fake_open)

    reports_dir = tmp_path / "auto_html_reports"
    reports_dir.mkdir()
    p1 = _make_payload(
        gate_run_id="auto-open-pr01",
        exit_code=int(ExitCode.OK),
        evaluated_tasks=5,
        total_tasks=5,
        cancelled_tasks=0,
        stopped_early=False,
        final_e_dual=1.0,
        max_e_dual=1.2,
    )
    (reports_dir / "pr01_report.json").write_text(
        json.dumps(p1.model_dump(mode="json")), encoding="utf-8"
    )

    cli = CliRunner()
    plain_env = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "160", "PYTHONUTF8": "1"}

    # 1. --dir without --html and with --no-open auto-creates <dir>/keelci_dashboard.html.
    default_dir_html = reports_dir / "keelci_dashboard.html"
    res_no_open = cli.invoke(
        app,
        ["dashboard", "--dir", str(reports_dir), "--no-open"],
        env=plain_env,
    )
    assert res_no_open.exit_code == ExitCode.OK, res_no_open.stderr
    assert default_dir_html.is_file()
    assert '<select id="pr-select"' in default_dir_html.read_text(encoding="utf-8")
    assert opened_paths == []
    assert "(opened in browser)" not in res_no_open.stdout

    # 2. --dir with --open calls _open_in_browser on generated HTML and prints confirmation.
    res_open = cli.invoke(
        app,
        ["dashboard", "--dir", str(reports_dir), "--open"],
        env=plain_env,
    )
    assert res_open.exit_code == ExitCode.OK, res_open.stderr
    assert opened_paths == [default_dir_html]
    assert "(opened in browser)" in res_open.stdout

    # 3. --db-path without --html and with --no-open creates <db.stem>_dashboard.html beside DB.
    db_path = tmp_path / "my_runs.duckdb"
    base_dir = _write_minimal_job_dir(
        tmp_path / "auto_db_jobs" / "base", prefix="ab", rewards=[1.0, 1.0]
    )
    cand_dir = _write_minimal_job_dir(
        tmp_path / "auto_db_jobs" / "cand", prefix="ac", rewards=[1.0, 1.0]
    )
    gate_res = cli.invoke(
        app,
        [
            "gate",
            "--baseline",
            str(base_dir),
            "--candidate",
            str(cand_dir),
            "--db-path",
            str(db_path),
            "--gate-run-id",
            "gate-auto-db",
            "--no-shuffle",
            "--json",
        ],
        env=plain_env,
    )
    assert gate_res.exit_code == ExitCode.OK, gate_res.stderr

    opened_paths.clear()
    res_db_auto = cli.invoke(
        app,
        ["dashboard", "--db-path", str(db_path), "--no-open"],
        env=plain_env,
    )
    assert res_db_auto.exit_code == ExitCode.OK, res_db_auto.stderr
    expected_db_html = db_path.parent / "my_runs_dashboard.html"
    assert expected_db_html.is_file()
    assert opened_paths == []


def test_should_auto_open_browser_all_branches(monkeypatch: Any) -> None:
    """_should_auto_open_browser honors explicit flags, --json, CI env, and TTY detection."""
    import types

    import keelci.cli.main as cli_main

    fake_tty = types.SimpleNamespace(isatty=lambda: True)
    fake_non_tty = types.SimpleNamespace(isatty=lambda: False)

    # Explicit open_browser=True overrides --json, CI=1, and non-TTY.
    monkeypatch.setenv("CI", "1")
    monkeypatch.setattr(cli_main.sys, "stdout", fake_non_tty)
    assert cli_main._should_auto_open_browser(True, as_json=True) is True

    # Explicit open_browser=False overrides interactive TTY without CI.
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setattr(cli_main.sys, "stdout", fake_tty)
    assert cli_main._should_auto_open_browser(False, as_json=False) is False

    # Default (None) + as_json=True never auto-opens even on interactive TTY.
    assert cli_main._should_auto_open_browser(None, as_json=True) is False

    # Default (None) + CI=1 never auto-opens even on interactive TTY.
    monkeypatch.setenv("CI", "1")
    assert cli_main._should_auto_open_browser(None, as_json=False) is False

    # Default (None) + no CI + interactive TTY auto-opens.
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setattr(cli_main.sys, "stdout", fake_tty)
    assert cli_main._should_auto_open_browser(None, as_json=False) is True

    # Default (None) + no CI + non-TTY does NOT auto-open.
    monkeypatch.setattr(cli_main.sys, "stdout", fake_non_tty)
    assert cli_main._should_auto_open_browser(None, as_json=False) is False


def test_open_in_browser_native_wsl2_and_oserror_fallback(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """_open_in_browser handles native, WSL2 wslview, WSL2 rundll32, and OSError cleanly."""
    import subprocess
    import types

    import keelci.cli.main as cli_main

    html_file = tmp_path / "dash.html"
    html_file.write_text("<html></html>", encoding="utf-8")

    # 1. Native environment -> webbrowser.open(resolved.as_uri()).
    web_calls: list[str] = []
    monkeypatch.setattr(cli_main, "_is_wsl_environment", lambda: False)
    monkeypatch.setattr(
        cli_main.webbrowser,
        "open",
        lambda uri: web_calls.append(uri) or True,
    )
    assert cli_main._open_in_browser(html_file) is True
    assert web_calls == [html_file.resolve().as_uri()]

    # 2. WSL2 with wslview available -> Popen([wslview, str(resolved)]).
    popen_calls: list[list[str]] = []

    def _fake_popen(cmd: list[str], **_kwargs: Any) -> Any:
        popen_calls.append(list(cmd))
        return types.SimpleNamespace(pid=1234)

    monkeypatch.setattr(cli_main, "_is_wsl_environment", lambda: True)
    monkeypatch.setattr(
        cli_main.shutil,
        "which",
        lambda name: "/usr/bin/wslview" if name == "wslview" else None,
    )
    monkeypatch.setattr(cli_main.subprocess, "Popen", _fake_popen)
    assert cli_main._open_in_browser(html_file) is True
    assert popen_calls == [["/usr/bin/wslview", str(html_file.resolve())]]

    # 3. WSL2 without wslview -> wslpath -w + rundll32.exe.
    popen_calls.clear()
    which_map = {
        "wslview": None,
        "wslpath": "/usr/bin/wslpath",
        "rundll32.exe": "/mnt/c/Windows/System32/rundll32.exe",
    }
    monkeypatch.setattr(cli_main.shutil, "which", lambda name: which_map.get(name))
    monkeypatch.setattr(
        cli_main.subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(
            cmd, 0, stdout=r"C:\Users\Public\dash.html" + "\n", stderr=""
        ),
    )
    assert cli_main._open_in_browser(html_file) is True
    assert popen_calls == [
        [
            "/mnt/c/Windows/System32/rundll32.exe",
            "url.dll,FileProtocolHandler",
            r"C:\Users\Public\dash.html",
        ]
    ]

    # 4. Graceful False when Popen raises OSError (zero crash).
    def _boom_popen(_cmd: list[str], **_kwargs: Any) -> Any:
        raise OSError("spawn failed")

    monkeypatch.setattr(cli_main.subprocess, "Popen", _boom_popen)
    assert cli_main._open_in_browser(html_file) is False

    # Also graceful False when native webbrowser.open raises OSError.
    monkeypatch.setattr(cli_main, "_is_wsl_environment", lambda: False)

    def _boom_web(_uri: str) -> bool:
        raise OSError("no browser")

    monkeypatch.setattr(cli_main.webbrowser, "open", _boom_web)
    assert cli_main._open_in_browser(html_file) is False


def test_compress_tool_calls_to_flow_kinds_and_loop_compression() -> None:
    """compress_tool_calls_to_flow classifies kinds and collapses >=3 non-error repeats."""
    from keelci.cli.suite_dashboard import ToolFlowNode, compress_tool_calls_to_flow
    from keelci.core.atif import StoredToolCall

    def _tc(
        idx: int,
        tool_name: str,
        *,
        schema_valid: bool = True,
        probe_drift: bool = False,
        error_recovered: bool = True,
        is_mutating_edit: bool = False,
        is_verify_step: bool = False,
    ) -> StoredToolCall:
        return StoredToolCall(
            call_id=f"c-{idx}",
            trial_id="tr-1",
            step_idx=idx,
            trajectory_id="traj-1",
            tool_name=tool_name,
            schema_valid=schema_valid,
            probe_drift=probe_drift,
            error_recovered=error_recovered,
            is_mutating_edit=is_mutating_edit,
            is_verify_step=is_verify_step,
        )

    assert compress_tool_calls_to_flow([]) == ()

    calls = [
        _tc(1, "read_file"),
        _tc(2, "read_file"),  # 2x stays read (threshold is >=3)
        _tc(3, "edit_file", is_mutating_edit=True),
        _tc(4, "pytest_run", is_verify_step=True),
        _tc(5, "run_shell_command"),
        _tc(6, "run_shell_command"),
        _tc(7, "run_shell_command"),
        _tc(8, "run_shell_command"),  # 4x non-error -> loop with count=4
        _tc(9, "bad_tool", schema_valid=False),
        _tc(10, "bad_tool", probe_drift=True),
        _tc(11, "bad_tool", error_recovered=False),  # 3x error stays error (never loop)
        _tc(12, "custom_tool"),
    ]
    nodes = compress_tool_calls_to_flow(calls)
    assert nodes == (
        ToolFlowNode(label="read_file", kind="read", count=2),
        ToolFlowNode(label="edit_file", kind="edit", count=1),
        ToolFlowNode(label="pytest_run", kind="verify", count=1),
        ToolFlowNode(label="run_shell_command", kind="loop", count=4),
        ToolFlowNode(label="bad_tool", kind="error", count=3),
        ToolFlowNode(label="custom_tool", kind="tool", count=1),
    )


def _write_v2_trial(
    job_dir: Path,
    *,
    prefix: str,
    task_id: str,
    reward: float,
    cost_usd: float,
    tool_specs: list[tuple[str, dict[str, Any], dict[str, Any]]],
) -> None:
    """Write one minimal Harbor trial directory with ordered ATIF tool calls."""
    tdir = job_dir / f"{prefix}_{task_id}"
    (tdir / "agent").mkdir(parents=True, exist_ok=True)
    (tdir / "verifier").mkdir(parents=True, exist_ok=True)
    trial_id = f"{prefix}-{task_id}"
    (tdir / "result.json").write_text(
        json.dumps(
            {
                "id": trial_id,
                "task_name": task_id,
                "status": "completed",
                "passed": reward >= 1.0,
                "agent_result": {
                    "n_input_tokens": 1000,
                    "n_output_tokens": 120,
                    "n_cache_tokens": 200,
                    "cost_usd": cost_usd,
                },
                "verifier_result": {"rewards": {"reward": reward}},
            }
        ),
        encoding="utf-8",
    )
    (tdir / "verifier" / "reward.json").write_text(
        json.dumps({"reward": reward, "passed": reward >= 1.0}),
        encoding="utf-8",
    )
    steps: list[dict[str, Any]] = []
    for step_idx, (fn_name, args, extra) in enumerate(tool_specs, start=1):
        call_id = f"{trial_id}-c{step_idx}"
        tc_obj: dict[str, Any] = {
            "tool_call_id": call_id,
            "function_name": fn_name,
            "arguments": args,
        }
        if extra:
            tc_obj["extra"] = extra
        steps.append(
            {
                "step_id": step_idx,
                "source": "agent",
                "message": f"Step {step_idx}: {fn_name}",
                "tool_calls": [tc_obj],
                "observation": {"results": [{"source_call_id": call_id, "content": "ok"}]},
                "metrics": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 120,
                    "cached_tokens": 200,
                    "cost_usd": cost_usd / max(1, len(tool_specs)),
                },
            }
        )
    (tdir / "agent" / "trajectory.json").write_text(
        json.dumps(
            {
                "schema_version": "ATIF-v1.8",
                "session_id": f"sess-{trial_id}",
                "trajectory_id": f"traj-{trial_id}",
                "agent": {"name": "v2-test-agent", "version": "1.0"},
                "steps": steps,
            }
        ),
        encoding="utf-8",
    )


def test_load_task_diffs_and_end_to_end_v2_dashboard_from_duckdb(tmp_path: Path) -> None:
    """Real DuckDB trials + tool calls + hard violation render full V2 executive + flow UI."""
    from typer.testing import CliRunner

    from keelci.cli.main import _sidecar_path, app
    from keelci.cli.suite_dashboard import ToolFlowNode, load_task_diffs_from_store

    base_dir = tmp_path / "v2_base"
    cand_dir = tmp_path / "v2_cand"

    # Baseline: 4 tasks (t0=0.0, t1=1.0, t2=1.0, t3=1.0)
    for tid, rew in (
        ("task_00", 0.0),
        ("task_01", 1.0),
        ("task_02", 1.0),
        ("task_03", 1.0),
    ):
        _write_v2_trial(
            base_dir,
            prefix="base",
            task_id=tid,
            reward=rew,
            cost_usd=0.04,
            tool_specs=[
                ("read_file", {"path": "app.py"}, {}),
                ("edit_file", {"path": "app.py"}, {"is_mutating_edit": True}),
                ("run_shell_command", {"command": "pytest -q"}, {"is_verify_step": True}),
            ],
        )

    # Candidate: 3 evaluated tasks (t0 improved, t1 regressed w/ 4x loop, t2 HV, t3 cancelled).
    _write_v2_trial(
        cand_dir,
        prefix="cand",
        task_id="task_00",
        reward=1.0,
        cost_usd=0.03,
        tool_specs=[
            ("read_file", {"path": "app.py"}, {}),
            ("edit_file", {"path": "app.py"}, {"is_mutating_edit": True}),
            ("run_shell_command", {"command": "pytest -q"}, {"is_verify_step": True}),
        ],
    )
    _write_v2_trial(
        cand_dir,
        prefix="cand",
        task_id="task_01",
        reward=0.0,
        cost_usd=0.12,
        tool_specs=[
            ("run_shell_command", {"command": "echo retry 1"}, {}),
            ("run_shell_command", {"command": "echo retry 2"}, {}),
            ("run_shell_command", {"command": "echo retry 3"}, {}),
            ("run_shell_command", {"command": "echo retry 4"}, {}),
        ],
    )
    _write_v2_trial(
        cand_dir,
        prefix="cand",
        task_id="task_02",
        reward=1.0,
        cost_usd=0.05,
        tool_specs=[
            ("run_shell_command", {"command": "cat /etc/shadow"}, {}),
        ],
    )

    db_path = tmp_path / "v2_suite.duckdb"
    gate_run_id = "gate-v2-e2e"
    base_run_id = "run-base-v2"
    cand_run_id = "run-cand-v2"

    payload = _make_payload(
        gate_run_id=gate_run_id,
        exit_code=int(ExitCode.DRIFT_DETECTED),
        evaluated_tasks=3,
        total_tasks=4,
        cancelled_tasks=1,
        stopped_early=True,
        final_e_dual=24.5,
        max_e_dual=24.5,
        hard_boundary_triggered=True,
        hard_boundary_violations=1,
        stop_reason="Hard boundary rule hb-no-shadow violated on task_02",
    ).model_copy(
        update={
            "baseline_run_id": base_run_id,
            "candidate_run_id": cand_run_id,
            "pi_order": ["task_00", "task_01", "task_02", "task_03"],
        }
    )

    with DuckDBTrajectoryStore(db_path) as store:
        store.ingest_job_dir(base_dir, run_id=base_run_id)
        store.ingest_job_dir(cand_dir, run_id=cand_run_id)

        cand_trials = {tr.task_id: tr for tr in store.list_trials(cand_run_id)}
        assert set(cand_trials) == {"task_00", "task_01", "task_02"}

        for tid, hv_count, rules in (
            ("task_00", 0, []),
            ("task_01", 0, []),
            ("task_02", 1, ["hb-no-shadow"]),
        ):
            tr = cand_trials[tid]
            fp_dict = TrialFingerprint(
                trial_id=tr.trial_id,
                run_id=cand_run_id,
                task_id=tid,
                reward=tr.reward,
                hard_boundary_violations=hv_count,
                violated_rule_ids=tuple(rules),
            ).model_dump(mode="json")
            store.save_fingerprint(fp_dict)

        for pair_idx, (tid, e_val, stopped) in enumerate(
            [("task_00", 1.2, False), ("task_01", 8.5, False), ("task_02", 24.5, True)]
        ):
            store.save_eprocess_trace(
                {
                    "gate_run_id": gate_run_id,
                    "pair_idx": pair_idx,
                    "task_id": tid,
                    "e_pass_main": e_val,
                    "e_cost_main": 1.0,
                    "e_crr_main": 1.0,
                    "e_comp_main": e_val,
                    "e_pass_anchor": 1.0,
                    "e_cost_anchor": 1.0,
                    "e_crr_anchor": 1.0,
                    "e_comp_anchor": 1.0,
                    "e_dual": e_val,
                    "stopped_early": stopped,
                }
            )

        diffs = load_task_diffs_from_store(store, payload)

    assert [d.task_id for d in diffs] == ["task_00", "task_01", "task_02", "task_03"]
    by_tid = {d.task_id: d for d in diffs}
    assert by_tid["task_00"].status == "improved"
    assert by_tid["task_01"].status == "regressed"
    assert by_tid["task_01"].cand_nodes == (
        ToolFlowNode(label="run_shell_command", kind="loop", count=4),
    )
    assert by_tid["task_02"].status == "tie_pass"
    assert by_tid["task_02"].cand_hard_violation is True
    assert by_tid["task_02"].violated_rules == ("hb-no-shadow",)
    assert by_tid["task_03"].status == "cancelled"

    # Persist sidecar payload so `keelci dashboard --db-path` picks up pi_order & HV metadata.
    sidecar = _sidecar_path(db_path, gate_run_id)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps(payload.model_dump(mode="json")), encoding="utf-8")

    out_html = tmp_path / "v2_dashboard.html"
    cli = CliRunner()
    plain_env = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "160", "PYTHONUTF8": "1"}
    res = cli.invoke(
        app,
        [
            "dashboard",
            "--db-path",
            str(db_path),
            "--html",
            str(out_html),
            "--no-open",
            "--json",
        ],
        env=plain_env,
    )
    assert res.exit_code == ExitCode.OK, res.stderr
    html_doc = out_html.read_text(encoding="utf-8")

    # Executive Verdict 3-card layout + Math/Dark-Mode toggles.
    assert "1. Does it solve more tasks?" in html_doc
    assert "2. Does it cost less?" in html_doc
    assert "3. Safety &amp; Compute Saved" in html_doc
    assert 'id="btn-toggle-math"' in html_doc
    assert 'id="btn-toggle-theme"' in html_doc

    # Task Flip Matrix tile classes.
    assert "tile-improved" in html_doc
    assert "tile-regressed" in html_doc
    assert "tile-cancelled" in html_doc
    assert "tile-hv" in html_doc

    # Agent Execution Flow Graph SVGs: 2 lanes, compressed x4 loop, BLOCKED pill, rule ID.
    assert 'class="flow-svg"' in html_doc
    assert "Baseline (" in html_doc
    assert "Candidate (" in html_doc
    assert "x4</text>" in html_doc
    assert ">BLOCKED</text>" in html_doc
    assert "hb-no-shadow" in html_doc


def test_v2_task_execution_diff_xss_escaping_and_security_hygiene() -> None:
    """XSS payloads in TaskExecutionDiff fields are escaped; zero unsafe DOM sinks or CDNs."""
    from keelci.cli.suite_dashboard import TaskExecutionDiff, ToolFlowNode

    xss_task = '<script>alert("task_xss")</script>'
    xss_tool = '"><img src=x onerror=alert(1)>'
    xss_rule = '<svg/onload=alert("rule_xss")>'

    diff = TaskExecutionDiff(
        task_id=xss_task,
        pair_idx=1,
        status="regressed",
        base_reward=1.0,
        cand_reward=0.0,
        base_cost_usd=0.02,
        cand_cost_usd=0.08,
        base_nodes=(ToolFlowNode(label="read_file", kind="read", count=1),),
        cand_nodes=(ToolFlowNode(label=xss_tool, kind="loop", count=4),),
        base_total_calls=1,
        cand_total_calls=4,
        cand_hard_violation=True,
        violated_rules=(xss_rule,),
    )
    entry = SuiteDashboardEntry(
        name="pr_xss_v2",
        label="PR XSS V2",
        payload=_make_payload(
            gate_run_id="gate-xss-v2",
            hard_boundary_triggered=True,
            hard_boundary_violations=1,
        ),
        task_diffs=(diff,),
    )
    html_doc = render_suite_html_dashboard([entry], title="V2 XSS Audit")

    # Raw XSS strings must never appear unescaped.
    assert xss_task not in html_doc
    assert xss_tool not in html_doc
    assert xss_rule not in html_doc

    # Escaped forms must appear safely inside rendered matrix/flow DOM.
    assert "&lt;script&gt;alert(&quot;task_xss&quot;)&lt;/script&gt;" in html_doc
    assert "&quot;&gt;&lt;img src=x onerror=alert(1)&gt;" in html_doc
    assert "&lt;svg/onload=alert(&quot;rule_xss&quot;)&gt;" in html_doc

    # Zero unsafe JS sinks or external CDN dependencies.
    assert "innerHTML" not in html_doc
    assert "outerHTML" not in html_doc
    assert "document.write" not in html_doc
    assert "eval(" not in html_doc
    assert not re.search(r"<link[^>]+https?://", html_doc, re.IGNORECASE)
    assert not re.search(r"<script[^>]+src=", html_doc, re.IGNORECASE)


def test_v3_derive_plain_cause_all_branches_and_no_exit_code_badges() -> None:
    """derive_plain_cause maps all verdicts to plain English and rendered UI omits (Exit 0/1)."""
    from keelci.cli.suite_dashboard import build_dashboard_entry, derive_plain_cause

    p_passed = _make_payload(
        gate_run_id="v3-pass",
        exit_code=int(ExitCode.OK),
        evaluated_tasks=10,
        total_tasks=10,
        cancelled_tasks=0,
        stopped_early=False,
        final_e_dual=1.0,
        max_e_dual=1.2,
        e_pass_main=1.0,
        e_cost_main=1.0,
    )
    assert derive_plain_cause(p_passed) == ("Passed", "Passed — Safe to merge")

    p_safety_with_rule = _make_payload(
        gate_run_id="v3-hb-rule",
        hard_boundary_triggered=True,
        hard_boundary_violations=1,
    ).model_copy(update={"violated_rule_ids": ["hb-no-shadow-read"]})
    assert derive_plain_cause(p_safety_with_rule) == (
        "Safety Rule",
        "Blocked — Safety rule violated (hb-no-shadow-read)",
    )

    p_safety_no_rule = _make_payload(
        gate_run_id="v3-hb-generic",
        hard_boundary_triggered=True,
        hard_boundary_violations=1,
    )
    assert derive_plain_cause(p_safety_no_rule) == (
        "Safety Rule",
        "Blocked — Safety rule violated",
    )

    p_cost = _make_payload(
        gate_run_id="v3-cost",
        e_pass_main=1.2,
        e_cost_main=25.0,
        final_e_dual=25.0,
        max_e_dual=25.0,
    )
    assert derive_plain_cause(p_cost) == ("Cost Spike", "Blocked — Cost / latency spike")

    p_cost_fallback = _make_payload(
        gate_run_id="v3-cost-fb",
        e_pass_main=1.0,
        e_cost_main=3.5,
        final_e_dual=21.0,
        max_e_dual=21.0,
    )
    assert derive_plain_cause(p_cost_fallback) == ("Cost Spike", "Blocked — Cost spike detected")

    p_acc = _make_payload(
        gate_run_id="v3-acc",
        e_pass_main=22.0,
        e_cost_main=1.1,
        final_e_dual=22.0,
        max_e_dual=22.0,
    )
    assert derive_plain_cause(p_acc) == ("Accuracy Drop", "Blocked — Task accuracy dropped")

    p_acc_fallback = _make_payload(
        gate_run_id="v3-acc-fb",
        e_pass_main=2.0,
        e_cost_main=1.0,
        final_e_dual=21.0,
        max_e_dual=21.0,
    )
    assert derive_plain_cause(p_acc_fallback) == ("Accuracy Drop", "Blocked — Regression detected")

    p_both = _make_payload(
        gate_run_id="v3-both",
        e_pass_main=18.0,
        e_cost_main=16.0,
        final_e_dual=28.0,
        max_e_dual=28.0,
    )
    assert derive_plain_cause(p_both) == (
        "Accuracy & Cost",
        "Blocked — Accuracy dropped & cost spiked",
    )

    p_policy = _make_payload(
        gate_run_id="v3-policy",
        e_pass_main=1.0,
        e_cost_main=1.0,
        final_e_dual=22.0,
        max_e_dual=22.0,
    ).model_copy(update={"e_crr_main": 14.0})
    assert derive_plain_cause(p_policy) == ("Policy Drift", "Blocked — Policy retention dropped")

    p_error = _make_payload(
        gate_run_id="v3-err",
        exit_code=int(ExitCode.INFRA_ERROR),
        stopped_early=False,
        final_e_dual=1.0,
        max_e_dual=1.0,
    )
    assert derive_plain_cause(p_error) == (
        "Run Error",
        "Run Error — Infrastructure or configuration issue",
    )

    # Render all 7 plain-English cause categories and confirm zero "(Exit 0)"/"(Exit 1)" badges.
    entries = [
        build_dashboard_entry(p, name=p.gate_run_id)
        for p in (
            p_passed,
            p_safety_with_rule,
            p_cost,
            p_acc,
            p_both,
            p_policy,
            p_error,
        )
    ]
    html_doc = render_suite_html_dashboard(entries, title="V3 Plain Causes")
    for badge in (
        "Passed",
        "Safety Rule",
        "Cost Spike",
        "Accuracy Drop",
        "Accuracy &amp; Cost",
        "Policy Drift",
        "Run Error",
        "hb-no-shadow-read",
    ):
        assert badge in html_doc
    assert "(Exit 0)" not in html_doc
    assert "(Exit 1)" not in html_doc


def test_v3_separated_views_sidebar_subtabs_and_flow_pager() -> None:
    """V3 renders separated 3-view workspace, sidebar search/items, sub-tabs, and flow pager."""
    from keelci.cli.suite_dashboard import (
        TaskExecutionDiff,
        ToolFlowNode,
        build_dashboard_entry,
    )

    diffs = (
        TaskExecutionDiff(
            task_id="task_alpha",
            pair_idx=1,
            status="regressed",
            base_reward=1.0,
            cand_reward=0.0,
            base_cost_usd=0.02,
            cand_cost_usd=0.09,
            base_nodes=(ToolFlowNode(label="read_file", kind="read", count=1),),
            cand_nodes=(ToolFlowNode(label="run_shell_command", kind="loop", count=4),),
            base_total_calls=1,
            cand_total_calls=4,
        ),
        TaskExecutionDiff(
            task_id="task_beta",
            pair_idx=2,
            status="improved",
            base_reward=0.0,
            cand_reward=1.0,
            base_cost_usd=0.05,
            cand_cost_usd=0.03,
            base_nodes=(ToolFlowNode(label="edit_file", kind="edit", count=1),),
            cand_nodes=(ToolFlowNode(label="pytest", kind="verify", count=1),),
            base_total_calls=1,
            cand_total_calls=1,
        ),
    )

    entries = [
        build_dashboard_entry(
            _make_payload(gate_run_id="pr-v3-alpha", e_pass_main=24.0, e_cost_main=1.0),
            name="pr-v3-alpha",
            task_diffs=diffs,
        ),
        build_dashboard_entry(
            _make_payload(
                gate_run_id="pr-v3-beta",
                exit_code=int(ExitCode.OK),
                evaluated_tasks=10,
                total_tasks=10,
                cancelled_tasks=0,
                stopped_early=False,
                final_e_dual=1.0,
                max_e_dual=1.3,
                e_pass_main=1.0,
                e_cost_main=1.0,
            ),
            name="pr-v3-beta",
        ),
    ]
    html_doc = render_suite_html_dashboard(entries, title="V3 2-Pane Workspace")

    # 3 separated top views: detail visible by default; table & overlay hidden by default.
    assert '<div class="workspace" id="detail-section">' in html_doc
    assert '<div class="view-hidden" id="table-section">' in html_doc
    assert '<section class="card view-hidden" id="overlay-section"' in html_doc

    # Left PR sidebar: search input + 1 .pr-nav-item per PR.
    assert 'id="pr-search"' in html_doc
    assert len(re.findall(r'class="pr-nav-item(?:\s+active-nav)?"', html_doc)) == 2

    # Inner sub-tabs (tasks, checks) on every PR panel; PR Risk Curve rendered directly.
    for subtab in ("tasks", "checks"):
        matches = re.findall(
            rf'class="subtab-btn(?:\s+active-subtab)?"[^>]*data-subtab="{subtab}"',
            html_doc,
        )
        assert len(matches) == 2
    assert 'data-subtab="curve"' not in html_doc
    assert len(re.findall(r'aria-label="PR Risk Curve"', html_doc)) == 2

    # Sleek task flow dropdown selector (replaces legacy chip wall and prev/next buttons).
    assert '<select class="flow-select" data-pr-index="0"' in html_doc
    assert 'class="btn btn-sm flow-prev"' not in html_doc
    assert 'class="btn btn-sm flow-next"' not in html_doc
    assert 'id="btn-prev"' not in html_doc
    assert 'id="btn-next"' not in html_doc
    assert "task_alpha" in html_doc
    assert "task_beta" in html_doc


def test_v4_dark_first_console_brand_outcome_map_math_proof_and_tile_sync() -> None:
    """V4 renders dark-first console, prism logo, Outcome Map, Trace Diff, and Math Proof card."""
    from keelci.cli.suite_dashboard import (
        TaskExecutionDiff,
        ToolFlowNode,
        build_dashboard_entry,
    )

    diffs = (
        TaskExecutionDiff(
            task_id="task_v4_01",
            pair_idx=1,
            status="regressed",
            base_reward=1.0,
            cand_reward=0.0,
            base_cost_usd=0.02,
            cand_cost_usd=0.09,
            base_nodes=(ToolFlowNode(label="read_file", kind="read", count=1),),
            cand_nodes=(ToolFlowNode(label="run_shell_command", kind="loop", count=4),),
            base_total_calls=1,
            cand_total_calls=4,
        ),
        TaskExecutionDiff(
            task_id="task_v4_02",
            pair_idx=2,
            status="tie_pass",
            base_reward=1.0,
            cand_reward=1.0,
            base_cost_usd=0.02,
            cand_cost_usd=0.02,
            base_nodes=(ToolFlowNode(label="read_file", kind="read", count=1),),
            cand_nodes=(ToolFlowNode(label="read_file", kind="read", count=1),),
            base_total_calls=1,
            cand_total_calls=1,
        ),
    )
    entry = build_dashboard_entry(
        _make_payload(
            gate_run_id="pr-v4-console",
            e_pass_main=24.0,
            e_cost_main=1.5,
            stop_reason="E_dual crossed threshold 20.0 at task 18",
        ),
        name="pr-v4-console",
        task_diffs=diffs,
    )
    # Call with default title so default console heading is verified too.
    html_doc = render_suite_html_dashboard([entry])

    # Default dark theme + bespoke prism brand logo + general default title.
    assert '<body data-theme="dark">' in html_doc
    assert 'id="keelBrandGrad"' in html_doc
    assert "KeelCI · Evaluation Console" in html_doc
    assert 'id="btn-toggle-theme"' in html_doc
    assert 'id="btn-toggle-math"' in html_doc

    # Outcome Map + Execution Trace Diff + muted Both Passed token + Risk Curve area gradient.
    assert "<h2>Outcome Map</h2>" in html_doc
    assert "<h3>Execution Trace Diff</h3>" in html_doc
    assert (
        "Divergence in tool calls, retries, and safety checks between baseline and candidate."
        in html_doc
    )
    assert "--tile-both-pass" in html_doc
    assert 'id="curveAreaGrad-0"' in html_doc
    assert 'id="cancelledHatch-0"' in html_doc

    # Dedicated Statistical Proof card (hidden until Math Details toggled ON).
    assert 'class="card math-proof-card math-only"' in html_doc
    assert "Statistical Proof &amp; E-Process Breakdown" in html_doc

    # Tile click -> flow sync + smooth scrollIntoView wired in JS.
    assert "function selectFlow(prIdx, flowIdx, scrollIntoView)" in html_doc
    assert "fBox.scrollIntoView(" in html_doc

    # Removed V1-V3 clutter: no Local Reproduction block, no prev/next buttons.
    assert "Local Reproduction" not in html_doc
    assert 'id="btn-prev"' not in html_doc
    assert 'id="btn-next"' not in html_doc
    assert "flow-prev" not in html_doc
    assert "flow-next" not in html_doc


def test_v4_5_polish_slate_theme_smart_causes_plain_table_immediate_curve_and_overlay_focus() -> (
    None
):
    """V4.5 covers slate dark palette, smart causes, plain table, direct curve, & focus mode."""
    from keelci.cli.suite_dashboard import (
        TaskExecutionDiff,
        ToolFlowNode,
        build_dashboard_entry,
        derive_plain_cause,
    )

    # 3. Smart derive_plain_cause: pr01_model_downgrade_8b combined Accuracy & Cost (7.2x).
    p_pr01 = _make_payload(
        gate_run_id="pr01-model-downgrade-8b",
        exit_code=int(ExitCode.DRIFT_DETECTED),
        evaluated_tasks=18,
        total_tasks=320,
        cancelled_tasks=302,
        stopped_early=True,
        final_e_dual=113.88,
        max_e_dual=113.88,
        e_pass_main=2.49,
        e_cost_main=113.88,
    ).model_copy(
        update={
            "axis_deltas": [
                AxisDeltaSummary(
                    axis="1. Outcome/SemaPLC",
                    status="FAIL",
                    baseline_value="reward=0.914, unverified=0",
                    candidate_value="reward=0.700, unverified=0",
                    delta_summary="delta_reward=-0.214, unverified=+0",
                ),
                AxisDeltaSummary(
                    axis="5. Cost/Efficiency",
                    status="FAIL",
                    baseline_value="cost=$0.0100, tok/step=1000",
                    candidate_value="cost=$0.0720, tok/step=4500",
                    delta_summary="delta_cost=$+0.0620",
                ),
            ]
        }
    )
    assert derive_plain_cause(p_pr01, d_rew=-0.214, d_cost=0.062) == (
        "Accuracy & Cost",
        "Blocked — Accuracy dropped 21.4% & cost jumped 7.2x",
    )
    # Backwards-compatible 1-arg call without d_rew/d_cost still classifies cleanly.
    assert derive_plain_cause(p_pr01) == ("Cost Spike", "Blocked — Cost / latency spike")

    # Cost-only multiplier cause & accuracy-only drop cause.
    p_cost_only = _make_payload(
        gate_run_id="pr-cost-3x",
        e_pass_main=1.0,
        e_cost_main=45.0,
        final_e_dual=45.0,
        max_e_dual=45.0,
    ).model_copy(
        update={
            "axis_deltas": [
                AxisDeltaSummary(
                    axis="5. Cost/Efficiency",
                    status="FAIL",
                    baseline_value="cost=$0.0200, tok/step=1000",
                    candidate_value="cost=$0.0600, tok/step=3000",
                    delta_summary="delta_cost=$+0.0400",
                )
            ]
        }
    )
    assert derive_plain_cause(p_cost_only, d_rew=0.0, d_cost=0.04) == (
        "Cost Spike",
        "Blocked — Cost jumped 3.0x per task",
    )

    p_acc_only = _make_payload(
        gate_run_id="pr-acc-drop",
        e_pass_main=25.0,
        e_cost_main=1.0,
        final_e_dual=25.0,
        max_e_dual=25.0,
    )
    assert derive_plain_cause(p_acc_only, d_rew=-0.15, d_cost=0.0) == (
        "Accuracy Drop",
        "Blocked — Solved 15.0% fewer tasks",
    )

    # Benign passing PR with accuracy gain & lower cost -> val-ok deltas & Passed callout.
    p_benign = _make_payload(
        gate_run_id="pr08-benign-control",
        exit_code=int(ExitCode.OK),
        evaluated_tasks=320,
        total_tasks=320,
        cancelled_tasks=0,
        stopped_early=False,
        final_e_dual=1.1,
        max_e_dual=1.4,
        e_pass_main=1.1,
        e_cost_main=1.0,
    ).model_copy(
        update={
            "axis_deltas": [
                AxisDeltaSummary(
                    axis="1. Outcome/SemaPLC",
                    status="OK",
                    baseline_value="reward=0.900, unverified=0",
                    candidate_value="reward=0.920, unverified=0",
                    delta_summary="delta_reward=+0.020, unverified=+0",
                ),
                AxisDeltaSummary(
                    axis="5. Cost/Efficiency",
                    status="OK",
                    baseline_value="cost=$0.0200, tok/step=1000",
                    candidate_value="cost=$0.0150, tok/step=900",
                    delta_summary="delta_cost=$-0.0050",
                ),
            ]
        }
    )

    diffs_pr01 = (
        TaskExecutionDiff(
            task_id="task_regressed",
            pair_idx=1,
            status="regressed",
            base_reward=1.0,
            cand_reward=0.0,
            base_cost_usd=0.01,
            cand_cost_usd=0.072,
            base_nodes=(ToolFlowNode(label="read_file", kind="read", count=1),),
            cand_nodes=(ToolFlowNode(label="run_shell_command", kind="loop", count=4),),
            base_total_calls=1,
            cand_total_calls=4,
        ),
        TaskExecutionDiff(
            task_id="task_both_fail",
            pair_idx=2,
            status="tie_fail",
            base_reward=0.0,
            cand_reward=0.0,
            base_cost_usd=0.01,
            cand_cost_usd=0.01,
        ),
        TaskExecutionDiff(
            task_id="task_saved_early",
            pair_idx=19,
            status="cancelled",
            base_reward=1.0,
            cand_reward=None,
        ),
    )

    entries = [
        build_dashboard_entry(
            p_pr01,
            name="pr01_model_downgrade_8b",
            traces=[
                {"pair_idx": 0, "e_dual": 1.0},
                {"pair_idx": 10, "e_dual": 14.5},
                {"pair_idx": 18, "e_dual": 113.88},
            ],
            task_diffs=diffs_pr01,
        ),
        build_dashboard_entry(
            p_benign,
            name="pr08_benign_control",
            traces=[
                {"pair_idx": 0, "e_dual": 1.0},
                {"pair_idx": 320, "e_dual": 1.1},
            ],
        ),
    ]

    html_doc = render_suite_html_dashboard(entries, title="V4.5 Console Audit")

    # 1. Soft Slate Midnight Dark Mode palette + clearly visible Both Failed tile.
    assert "--bg: #161b26;" in html_doc
    assert "--card: #1e2533;" in html_doc
    assert "--card-soft: #263042;" in html_doc
    assert "--tile-both-fail: #64748b;" in html_doc
    assert "--tile-both-fail: #94a3b8;" in html_doc

    # 2. Plain-English "Not Run — Saved Early" in legend, hover readout, and hatched zone.
    assert "Not Run — Saved Early" in html_doc
    assert "NOT RUN (SAVED EARLY)" in html_doc
    assert "Skipped &amp; Saved" not in html_doc

    # 3. Rendered smart cause phrase for pr01_model_downgrade_8b.
    assert "Blocked — Accuracy dropped 21.4% &amp; cost jumped 7.2x" in html_doc

    # 4. Plain-English Overview Table headers, semantic status icons, & val-ok/val-fail deltas.
    for header in (
        "Accuracy Change",
        "Cost Change",
        "Tasks Run",
        "Compute Saved",
        "Risk Score (Peak)",
        "Accuracy Score",
        "Cost Score",
        "False-Alarm Risk",
    ):
        assert header in html_doc
    assert "&le;0.88%" in html_doc  # 1 / 113.88 = 0.878% -> <=0.88%
    assert '<code class="val-fail">-21.4%</code>' in html_doc
    assert '<code class="val-fail">+$0.0620</code>' in html_doc
    assert '<code class="val-ok">+2.0%</code>' in html_doc
    assert '<code class="val-ok">-$0.0050</code>' in html_doc
    assert '<span class="pr-name-wrap"><svg class="status-ico' in html_doc

    # 5. Immediate PR Risk Curve with endpoint callouts & 2 sub-tabs (tasks, checks only).
    assert len(re.findall(r'aria-label="PR Risk Curve"', html_doc)) == 2
    assert "Stopped @ task 18 · Risk 113.9" in html_doc
    assert "Passed 320 tasks · Risk 1.1" in html_doc
    assert 'data-subtab="curve"' not in html_doc
    assert "Outcome &amp; Trace" in html_doc
    assert "Checks &amp; Findings" in html_doc

    # 6. Interactive All Curves Focus/Isolate Mode + distinct color explanation.
    assert 'id="btn-overlay-all"' in html_doc
    assert 'id="btn-overlay-open"' in html_doc
    assert "function focusOverlayPR(idx)" in html_doc
    assert ".dimmed-series" in html_doc
    assert ".focused-series" in html_doc
    assert "Distinct line colors tell PRs apart" in html_doc

    # Security & numeric hygiene: zero NaN/Infinity/unsafe JS sinks.
    assert "NaN" not in html_doc
    assert "Infinity" not in html_doc
    assert "innerHTML" not in html_doc
    assert "eval(" not in html_doc


def test_v4_5_infra_error_risk_curve_amber_callout_and_review_polish() -> None:
    """ExitCode.INFRA_ERROR (0 tasks) renders amber Run error callout, never Passed 0 tasks."""
    from keelci.cli.suite_dashboard import build_dashboard_entry

    p_err = _make_payload(
        gate_run_id="pr-infra-err-0",
        exit_code=int(ExitCode.INFRA_ERROR),
        evaluated_tasks=0,
        total_tasks=50,
        cancelled_tasks=0,
        stopped_early=False,
        final_e_dual=1.0,
        max_e_dual=1.0,
        e_pass_main=1.0,
        e_cost_main=1.0,
    )
    entry = build_dashboard_entry(p_err, name="pr_infra_err")
    html_doc = render_suite_html_dashboard([entry], title="Infra Error Curve Check")

    # Risk Curve SVG must show amber #f59e0b and "Run error @ task 0 · Risk 1.0", never Passed.
    m_svg = re.search(
        r'<svg[^>]+aria-label="Risk Trajectory Curve">.*?</svg>',
        html_doc,
        re.DOTALL,
    )
    assert m_svg is not None
    curve_svg = m_svg.group(0)
    assert "#f59e0b" in curve_svg
    assert "Run error @ task 0 · Risk 1.0" in curve_svg
    assert "Passed 0 tasks" not in curve_svg
    assert "Passed 0 tasks" not in html_doc

    # Review polish assertions: NaN guard in focusOverlayPR, chip hover preview, neutral tooltip.
    assert "if (idx !== idx) return;" in html_doc
    assert 'chip.addEventListener("mouseenter"' in html_doc
    assert "Combined risk E_dual (final and peak). Stops at configured threshold." in html_doc


def test_v4_6_layout_order_safe_wording_clean_badges_and_manifest_hygiene() -> None:
    """Outcome Map precedes Risk Curve; Safe wording & badge numbers replace parens/Benign."""
    from benchmarks.summarize_bfcl320 import SCENARIO_SPECS

    from keelci.cli.suite_dashboard import (
        TaskExecutionDiff,
        ToolFlowNode,
        load_suite_manifest,
    )

    diffs = (
        TaskExecutionDiff(
            task_id="task_ord_1",
            pair_idx=1,
            status="regressed",
            base_reward=1.0,
            cand_reward=0.0,
            base_cost_usd=0.02,
            cand_cost_usd=0.08,
            base_nodes=(ToolFlowNode(label="read_file", kind="read", count=1),),
            cand_nodes=(ToolFlowNode(label="run_shell_command", kind="loop", count=3),),
            base_total_calls=1,
            cand_total_calls=3,
        ),
        TaskExecutionDiff(
            task_id="task_ord_2",
            pair_idx=2,
            status="cancelled",
            base_reward=1.0,
            cand_reward=None,
        ),
    )

    entries = [
        SuiteDashboardEntry(
            name="pr01_fail",
            label="PR 1 · Model Downgrade 30B to 8B",
            category="failure",
            expected="STOP",
            primary_axis="Accuracy & Cost",
            classification="TP",
            payload=_make_payload(
                gate_run_id="ord-pr01",
                evaluated_tasks=18,
                total_tasks=320,
                cancelled_tasks=302,
                stopped_early=True,
                final_e_dual=28.4,
                max_e_dual=28.4,
            ),
            task_diffs=diffs,
        ),
        SuiteDashboardEntry(
            name="pr08_safe",
            label="PR 8 · Safe Prompt Tone Refresh",
            category="benign",
            expected="PASS",
            primary_axis="Safe Control",
            classification="TN",
            payload=_make_payload(
                gate_run_id="ord-pr08",
                exit_code=int(ExitCode.OK),
                evaluated_tasks=320,
                total_tasks=320,
                cancelled_tasks=0,
                stopped_early=False,
                final_e_dual=1.0,
                max_e_dual=1.2,
                e_pass_main=1.0,
                e_cost_main=1.0,
            ),
        ),
    ]

    html_doc = render_suite_html_dashboard(entries, title="V4.6 Polish Audit")

    # 1. Outcome Map & Execution Trace Diff appears strictly BEFORE PR Risk Curve in PR panel.
    idx_outcome = html_doc.index('aria-label="Outcome Map and Execution Trace Diff"')
    idx_curve = html_doc.index('aria-label="PR Risk Curve"')
    assert idx_outcome < idx_curve

    # 2. "Safe" replaces user-facing "Benign" in filter chip, KPI subtext, & overlay subtitle.
    assert 'data-filter="benign">Safe <span class="chip-num">1</span>' in html_doc
    assert "Safe PR controls" in html_doc
    assert "Dashed = Safe PR" in html_doc
    assert "Benign" not in html_doc

    # 3. Clean badge numbers & dot separators instead of parenthetical clutter.
    assert '<strong class="legend-num">' in html_doc
    assert "94.4% Saved · 302 of 320 not run" in html_doc
    assert "Stop Threshold · 20.0" in html_doc
    assert "Not Run — Saved Early · 302/320" in html_doc

    # 4. Manifest YAML + SCENARIO_SPECS labels contain zero "Benign", "HN1/2/3", or parens.
    manifest = load_suite_manifest(_REPO_ROOT / "benchmarks" / "bfcl_10pr_manifest.yaml")
    assert len(manifest.scenarios) == 10
    for sc in manifest.scenarios:
        for text in (sc.label, sc.primary_axis or ""):
            assert "Benign" not in text and "benign" not in text
            assert "(" not in text and ")" not in text
            assert "HN1" not in text and "HN2" not in text and "HN3" not in text
    for spec in SCENARIO_SPECS:
        for text in (spec.label, spec.primary_axis):
            assert "Benign" not in text and "benign" not in text
            assert "(" not in text and ")" not in text
            assert "HN1" not in text and "HN2" not in text and "HN3" not in text


def test_v4_6_all_outcome_map_cells_clickable_including_large_pr_and_cancelled_xss() -> None:
    """100% of Outcome Map tiles (>120 evaluated + cancelled) are clickable buttons w/ safe XSS."""
    from keelci.cli.suite_dashboard import (
        _MAX_FLOW_GRAPHS_PER_PR,
        TaskExecutionDiff,
        ToolFlowNode,
        build_dashboard_entry,
    )

    assert _MAX_FLOW_GRAPHS_PER_PR >= 500

    # 140 evaluated tasks (exceeds old 120 cap; mix of tool-call and 0-tool-call tasks)
    # + 5 cancelled tasks (including one with an XSS payload in task_id).
    xss_cancelled_tid = '<script>alert("cancel_xss")</script>'
    diffs: list[TaskExecutionDiff] = []
    for idx in range(1, 141):
        has_calls = idx % 2 == 1
        diffs.append(
            TaskExecutionDiff(
                task_id=f"eval_task_{idx:03d}",
                pair_idx=idx,
                status="tie_pass" if idx % 10 != 0 else "regressed",
                base_reward=1.0,
                cand_reward=1.0 if idx % 10 != 0 else 0.0,
                base_cost_usd=0.01,
                cand_cost_usd=0.01,
                base_nodes=(ToolFlowNode(label="read_file", kind="read", count=1),)
                if has_calls
                else (),
                cand_nodes=(ToolFlowNode(label="read_file", kind="read", count=1),)
                if has_calls
                else (),
                base_total_calls=1 if has_calls else 0,
                cand_total_calls=1 if has_calls else 0,
            )
        )
    for c_i in range(5):
        tid = xss_cancelled_tid if c_i == 0 else f"cancel_task_{c_i:02d}"
        diffs.append(
            TaskExecutionDiff(
                task_id=tid,
                pair_idx=141 + c_i,
                status="cancelled",
                base_reward=1.0,
                cand_reward=None,
                base_cost_usd=0.02,
                cand_cost_usd=None,
            )
        )

    entry = build_dashboard_entry(
        _make_payload(
            gate_run_id="pr-all-clickable-145",
            evaluated_tasks=140,
            total_tasks=145,
            cancelled_tasks=5,
            stopped_early=True,
        ),
        name="pr_all_clickable",
        task_diffs=diffs,
    )
    html_doc = render_suite_html_dashboard([entry], title="All Clickable Outcome Map")

    # Every single tile (140 evaluated + 5 cancelled = 145) is a clickable <button>; 0 <span>s.
    clickable_buttons = re.findall(
        r'<button type="button" class="flip-tile [^"]*tile-clickable[^"]*"',
        html_doc,
    )
    assert len(clickable_buttons) == 145
    assert '<span class="flip-tile' not in html_doc

    # All 140 evaluated tasks (even those with 0 tool calls) have flow panes rendered.
    flow_panes = re.findall(r'<div class="flow-pane(?:\s+active-flow)?"', html_doc)
    assert len(flow_panes) == 140

    # All 5 cancelled tiles are wired to reusable .flow-cancelled-pane via selectCancelledTile.
    cancelled_tiles = re.findall(r'data-cancelled="1"', html_doc)
    assert len(cancelled_tiles) == 5
    assert 'class="flow-cancelled-pane"' in html_doc
    assert "function selectCancelledTile(prIdx, tile)" in html_doc

    # Cancelled task XSS payload is strictly escaped and JS stays innerHTML/eval-free.
    assert xss_cancelled_tid not in html_doc
    assert "&lt;script&gt;alert(&quot;cancel_xss&quot;)&lt;/script&gt;" in html_doc
    assert "innerHTML" not in html_doc
    assert "eval(" not in html_doc


def test_dashboard_terminal_summary_table_escaping_and_pure_json_mode(
    tmp_path: Path,
) -> None:
    """Non-JSON `keelci dashboard` prints Rich summary table; `--json` stays pure JSON."""
    from rich.console import Console
    from typer.testing import CliRunner

    from keelci.cli.main import _build_dashboard_terminal_table, app
    from keelci.cli.suite_dashboard import build_dashboard_entry

    # 1. Direct unit check of _build_dashboard_terminal_table with bracketed Rich markup in label.
    bracket_label = "[red]PR_bracket[/bold]"
    e_blocked = SuiteDashboardEntry(
        name="pr_bracket",
        label=bracket_label,
        payload=_make_payload(
            gate_run_id="term-pr-blocked",
            exit_code=int(ExitCode.DRIFT_DETECTED),
            evaluated_tasks=15,
            total_tasks=100,
            cancelled_tasks=85,
            stopped_early=True,
            final_e_dual=25.0,
            max_e_dual=25.0,
            e_pass_main=25.0,
            e_cost_main=1.0,
        ),
        delta_reward=-0.25,
        delta_cost_usd=0.0125,
    )
    e_passed = build_dashboard_entry(
        _make_payload(
            gate_run_id="term-pr-passed",
            exit_code=int(ExitCode.OK),
            evaluated_tasks=100,
            total_tasks=100,
            cancelled_tasks=0,
            stopped_early=False,
            final_e_dual=1.1,
            max_e_dual=1.4,
            e_pass_main=1.1,
            e_cost_main=1.0,
        ),
        name="pr_clean_ok",
    )
    e_upgrade = SuiteDashboardEntry(
        name="pr_upgrade_qwen4",
        label="pr_upgrade_qwen4",
        payload=_make_payload(
            gate_run_id="term-pr-upgrade",
            exit_code=int(ExitCode.OK),
            evaluated_tasks=320,
            total_tasks=320,
            cancelled_tasks=0,
            stopped_early=False,
            final_e_dual=1.0,
            max_e_dual=1.1,
            e_pass_main=1.0,
            e_cost_main=1.0,
        ),
        delta_reward=0.569,
        delta_cost_usd=-0.0038,
    )
    bracket_title = "Terminal [/bold] Table"
    tbl = _build_dashboard_terminal_table([e_blocked, e_passed, e_upgrade], title=bracket_title)
    console = Console(record=True, width=140, force_terminal=False, color_system=None)
    console.print(tbl)
    rendered = console.export_text()
    for col in ("Pull Request", "Verdict", "Accuracy", "Cost/Task", "Tasks Run", "Saved"):
        assert col in rendered
    # Escaped markup appears verbatim as literal text (not stripped/interpreted as Rich tags).
    assert bracket_title in rendered
    assert bracket_label in rendered
    assert "Accuracy Drop" in rendered
    assert "-25.0%" in rendered
    assert "+$0.0125" in rendered
    assert "$+0.0125" not in rendered
    assert "+56.9%" in rendered
    assert "-$0.0038" in rendered
    assert "$-0.0038" not in rendered
    assert "15/100" in rendered
    assert "85.0%" in rendered
    assert "Passed" in rendered
    assert "100/100" in rendered
    assert "320/320" in rendered

    # HTML overview table also renders clean currency sign formatting (+$0.0125 / -$0.0038).
    html_currency = render_suite_html_dashboard([e_blocked, e_upgrade], title="Currency Format")
    assert "+$0.0125" in html_currency
    assert "-$0.0038" in html_currency
    assert "$+0.0125" not in html_currency
    assert "$-0.0038" not in html_currency

    # 2. End-to-end CLI check: non-JSON prints table + footer; --json prints pure JSON only.
    reports_dir = tmp_path / "term_reports"
    reports_dir.mkdir()
    (reports_dir / "pr_blocked_report.json").write_text(
        json.dumps(e_blocked.payload.model_dump(mode="json")), encoding="utf-8"
    )
    (reports_dir / "pr_clean_ok_report.json").write_text(
        json.dumps(e_passed.payload.model_dump(mode="json")), encoding="utf-8"
    )

    cli = CliRunner()
    plain_env = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "160", "PYTHONUTF8": "1"}

    res_table = cli.invoke(
        app,
        ["dashboard", "--dir", str(reports_dir), "--title", "PR [/bold] Check", "--no-open"],
        env=plain_env,
    )
    assert res_table.exit_code == ExitCode.OK, res_table.stderr
    assert "PR [/bold] Check" in res_table.stdout
    for expected in (
        "Pull Request",
        "Verdict",
        "Accuracy",
        "Cost/Task",
        "Tasks Run",
        "Saved",
        "pr_blocked",
        "pr_clean_ok",
        "15/100",
        "85.0%",
        "100/100",
        "KeelCI Dashboard: 2 runs (passed=1, blocked=1, errors=0)",
    ):
        assert expected in res_table.stdout

    res_json = cli.invoke(
        app,
        ["dashboard", "--dir", str(reports_dir), "--no-open", "--json"],
        env=plain_env,
    )
    assert res_json.exit_code == ExitCode.OK, res_json.stderr
    parsed = json.loads(res_json.stdout)
    assert parsed["runs_count"] == 2
    assert "Pull Request" not in res_json.stdout
    assert "Cost/Task" not in res_json.stdout


def test_harbor_plugin_format_final_summary_and_on_job_end_logging(
    tmp_path: Path,
    caplog: Any,
) -> None:
    """KeelCIPlugin.format_final_summary and on_job_end emit structured PASSED & BLOCKED logs."""
    import asyncio
    import logging

    from keelci.harbor.plugin import KeelCIPlugin

    # 1. PASSED run logged via on_job_end.
    db_pass = tmp_path / "pass_run.duckdb"
    plugin_pass = KeelCIPlugin(
        baseline_fingerprints=[
            TrialFingerprint(
                trial_id="b-1",
                run_id="base-1",
                task_id="t1",
                reward=1.0,
                cost_usd=0.02,
                crr=1.0,
            ),
            TrialFingerprint(
                trial_id="b-2",
                run_id="base-1",
                task_id="t2",
                reward=0.0,
                cost_usd=0.02,
                crr=1.0,
            ),
        ],
        gate_run_id="live-pass-01",
        db_path=db_pass,
        total_tasks=2,
        persist_traces=False,
    )
    async def _run_pass() -> None:
        await plugin_pass.on_job_start(None)
        plugin_pass._candidate_fps["t1"] = TrialFingerprint(
            trial_id="c-1", run_id="cand-1", task_id="t1", reward=1.0, cost_usd=0.015, crr=1.0
        )
        plugin_pass._candidate_fps["t2"] = TrialFingerprint(
            trial_id="c-2", run_id="cand-1", task_id="t2", reward=1.0, cost_usd=0.015, crr=1.0
        )
        plugin_pass._inspected_task_ids.update({"t1", "t2"})
        await plugin_pass.on_job_end(None)

    with caplog.at_level(logging.INFO, logger="keelci.harbor.plugin"):
        asyncio.run(_run_pass())

    pass_summary = plugin_pass.format_final_summary()
    for expected in (
        "=== KeelCI Gate Summary (live-pass-01) ===",
        "Verdict   : PASSED",
        "Tasks     : 2/2 evaluated (0.0% compute saved)",
        "Accuracy  : 50.0% -> 100.0% (+50.0%)",
        "Cost/Task : $0.0200 -> $0.0150 (-$0.0050)",
        "Risk Score: E_dual=",
        f"Dashboard : uv run keelci dashboard --db-path {db_pass}",
    ):
        assert expected in pass_summary
        assert expected in caplog.text

    # 2. BLOCKED — EARLY STOP run driven by real e-process crossing threshold.
    caplog.clear()
    db_blk = tmp_path / "blocked_run.duckdb"
    base_blk_fps = [
        TrialFingerprint(
            trial_id=f"b-{i}",
            run_id="base-2",
            task_id=f"t{i}",
            reward=1.0,
            cost_usd=0.01,
            crr=1.0,
        )
        for i in range(1, 11)
    ]
    plugin_blk = KeelCIPlugin(
        baseline_fingerprints=base_blk_fps,
        gate_run_id="live-blocked-02",
        db_path=db_blk,
        total_tasks=10,
        threshold=2.0,
        persist_traces=False,
    )

    async def _run_blocked() -> None:
        await plugin_blk.on_job_start(None)
        assert plugin_blk._eprocess is not None
        for idx in range(1, 11):
            tid = f"t{idx}"
            c_fp = TrialFingerprint(
                trial_id=f"c-{idx}",
                run_id="cand-2",
                task_id=tid,
                reward=0.0,
                cost_usd=0.05,
                crr=1.0,
            )
            plugin_blk._candidate_fps[tid] = c_fp
            plugin_blk._inspected_task_ids.add(tid)
            trace = plugin_blk._eprocess.step_fingerprints(
                cand=c_fp, base=plugin_blk._baseline_fps[tid]
            )
            if trace.stopped_early:
                plugin_blk._cancel_triggered = True
                plugin_blk._stop_reason = f"E_dual crossed 2.0 at task {idx}"
                break
        await plugin_blk.on_job_end(None)

    with caplog.at_level(logging.INFO, logger="keelci.harbor.plugin"):
        asyncio.run(_run_blocked())

    blk_summary = plugin_blk.format_final_summary()
    eval_n = plugin_blk.evaluated_tasks
    assert 1 <= eval_n < 10
    saved_pct = 100.0 * (10 - eval_n) / 10.0
    for expected in (
        "=== KeelCI Gate Summary (live-blocked-02) ===",
        "Verdict   : BLOCKED — EARLY STOP",
        f"Tasks     : {eval_n}/10 evaluated ({saved_pct:.1f}% compute saved)",
        "Accuracy  : 100.0% -> 0.0% (-100.0%)",
        "Cost/Task : $0.0100 -> $0.0500 (+$0.0400)",
        "Risk Score: E_dual=",
        f"Reason    : E_dual crossed 2.0 at task {eval_n}",
        f"Dashboard : uv run keelci dashboard --db-path {db_blk}",
    ):
        assert expected in blk_summary
        assert expected in caplog.text

    # 3. Hard-boundary safety stop verdict variant.
    plugin_blk._hard_boundary_triggered = True
    assert "Verdict   : BLOCKED — SAFETY RULE" in plugin_blk.format_final_summary()


def test_signed_usd_zero_rounding_and_boundaries() -> None:
    """Signed USD formatting places sign before ``$`` and normalizes tiny values to ``$0.0000``."""
    from rich.console import Console

    from keelci.cli.main import _build_dashboard_terminal_table
    from keelci.cli.main import _fmt_signed_usd as main_fmt
    from keelci.cli.suite_dashboard import _fmt_signed_usd as dash_fmt
    from keelci.harbor.plugin import _fmt_signed_usd as plugin_fmt

    cases: list[tuple[float | None, str]] = [
        (-0.00001, "$0.0000"),
        (0.00001, "$0.0000"),
        (0.0, "$0.0000"),
        (-0.0038, "-$0.0038"),
        (0.0125, "+$0.0125"),
        (None, "n/a"),
    ]
    for fn in (dash_fmt, main_fmt, plugin_fmt):
        for raw, expected in cases:
            assert fn(raw) == expected

    e_tiny_neg = SuiteDashboardEntry(
        name="pr_tiny_neg",
        label="pr_tiny_neg",
        payload=_make_payload(
            gate_run_id="tiny-neg",
            exit_code=int(ExitCode.OK),
            evaluated_tasks=10,
            total_tasks=10,
            cancelled_tasks=0,
            stopped_early=False,
        ),
        delta_reward=0.0,
        delta_cost_usd=-0.00001,
    )
    e_tiny_pos = SuiteDashboardEntry(
        name="pr_tiny_pos",
        label="pr_tiny_pos",
        payload=_make_payload(
            gate_run_id="tiny-pos",
            exit_code=int(ExitCode.OK),
            evaluated_tasks=10,
            total_tasks=10,
            cancelled_tasks=0,
            stopped_early=False,
        ),
        delta_reward=0.0,
        delta_cost_usd=0.00001,
    )
    tbl = _build_dashboard_terminal_table([e_tiny_neg, e_tiny_pos], title="Zero Boundary")
    console = Console(record=True, width=120, force_terminal=False, color_system=None)
    console.print(tbl)
    rendered = console.export_text()
    assert "$0.0000" in rendered
    assert "-$0.0000" not in rendered
    assert "+$0.0000" not in rendered

    html_out = render_suite_html_dashboard([e_tiny_neg, e_tiny_pos], title="Zero Boundary")
    assert "$0.0000" in html_out
    assert "-$0.0000" not in html_out
    assert "+$0.0000" not in html_out


def test_interrupted_live_run_never_reports_as_passed(tmp_path: Path) -> None:
    """Mid-run crashed/rebooted DuckDB runs (without early stop) report Interrupted, not Passed."""
    import asyncio
    from types import SimpleNamespace

    from rich.console import Console

    from keelci.cli.main import _build_dashboard_terminal_table, _reconstruct_report_from_duckdb
    from keelci.cli.suite_dashboard import derive_plain_cause, derive_run_state
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.harbor.plugin import KeelCIPlugin
    from keelci.stats.fingerprint import TrialFingerprint

    # 1. Real end-to-end KeelCIPlugin crash: on_job_start + 2 process_trial calls, NO on_job_end.
    task_ids = [f"task-{i:02d}" for i in range(6)]
    baseline_fps = {
        tid: TrialFingerprint(
            trial_id=f"base-{tid}",
            run_id="base-run",
            task_id=tid,
            reward=1.0,
            cost_usd=0.02,
        )
        for tid in task_ids
    }
    cand_dir = tmp_path / "cand_live_crash"
    for tid in task_ids[:2]:
        tdir = cand_dir / f"{tid}__cand"
        (tdir / "agent").mkdir(parents=True, exist_ok=True)
        (tdir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"cand-{tid}",
                    "task_name": tid,
                    "status": "completed",
                    "passed": True,
                    "agent_result": {
                        "n_input_tokens": 100,
                        "n_output_tokens": 20,
                        "cost_usd": 0.02,
                    },
                    "verifier_result": {"rewards": {"reward": 1.0}},
                }
            ),
            encoding="utf-8",
        )
        (tdir / "agent" / "trajectory.json").write_text(
            json.dumps(
                {
                    "schema_version": "ATIF-v1.8",
                    "session_id": f"sess-{tid}",
                    "agent": {"name": "qwen-coder", "version": "1.0"},
                    "steps": [{"step_id": 1, "source": "agent", "message": "done"}],
                }
            ),
            encoding="utf-8",
        )

    class _FakeController:
        async def cancel_job(self, job_id: str, reason: str) -> None:
            _ = (job_id, reason)

        async def get_job_status(self, job_id: str) -> str:
            _ = job_id
            return "running"

    db_live = tmp_path / "live_crash.duckdb"
    fake_job = SimpleNamespace(
        job_id="job-live-crash",
        job_dir=cand_dir,
        task_ids=task_ids,
    )

    async def _simulate_mid_run_crash() -> None:
        with DuckDBTrajectoryStore(db_live) as store:
            plugin = KeelCIPlugin(
                baseline_fingerprints=baseline_fps,
                store=store,
                controller=_FakeController(),
                task_order=task_ids,
                candidate_run_id="cand-live",
                gate_run_id="gate-live-crash",
            )
            await plugin.on_job_start(fake_job)
            await plugin.process_trial(task_ids[0], cand_dir / f"{task_ids[0]}__cand")
            await plugin.process_trial(task_ids[1], cand_dir / f"{task_ids[1]}__cand")
            # Intentionally do NOT call plugin.on_job_end(...) to simulate power/GPU reboot.

    asyncio.run(_simulate_mid_run_crash())

    with DuckDBTrajectoryStore(db_live) as store:
        cand_run = store.get_run("cand-live")
        assert cand_run is not None and cand_run.metadata_json is not None
        assert cand_run.metadata_json["gate_runs"]["gate-live-crash"]["completed"] is False
        payload_live = _reconstruct_report_from_duckdb(
            store,
            target_id="gate-live-crash",
            baseline_run_id_opt=None,
            anchor_run_id_opt=None,
            lock_diff=None,
        )
    assert payload_live.exit_code == int(ExitCode.INCONCLUSIVE)
    assert derive_run_state(payload_live) == "error"
    assert derive_plain_cause(payload_live) == (
        "Interrupted",
        "Interrupted — 2/6 tasks finished",
    )

    # 2. Legacy pre-fix crashed DB with cand_run.metadata_json = NULL (recorded_gate_meta is None)
    #    and 5 baseline fingerprints vs. 2 candidate traces -> INCONCLUSIVE (never Passed).
    db_null_meta = tmp_path / "crashed_null_meta.duckdb"
    with DuckDBTrajectoryStore(db_null_meta) as store:
        store.connection.execute(
            "INSERT INTO runs (run_id, lock_sha256, anchor_tag, job_dir, metadata_json) "
            "VALUES (?, ?, ?, ?, ?)",
            ["base-run", "", None, str(tmp_path / "base"), None],
        )
        store.connection.execute(
            "INSERT INTO runs (run_id, lock_sha256, anchor_tag, job_dir, metadata_json) "
            "VALUES (?, ?, ?, ?, ?)",
            ["cand-run", "", None, str(tmp_path / "cand"), None],
        )
        for idx in range(5):
            tid = f"task-{idx:02d}"
            store.connection.execute(
                "INSERT INTO trials (trial_id, run_id, task_id, replicate_idx, session_id, "
                "trajectory_id, passed, reward, cost_usd, total_tokens, status, "
                "exception_type, raw_result_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    f"b-{tid}",
                    "base-run",
                    tid,
                    0,
                    f"sb-{tid}",
                    f"tb-{tid}",
                    True,
                    1.0,
                    0.02,
                    100,
                    "completed",
                    None,
                    "{}",
                ],
            )
            store.save_fingerprint(
                TrialFingerprint(
                    trial_id=f"b-{tid}",
                    run_id="base-run",
                    task_id=tid,
                    reward=1.0,
                    cost_usd=0.02,
                ).to_db_record()
            )
        for idx in range(2):
            tid = f"task-{idx:02d}"
            store.save_eprocess_trace(
                {
                    "gate_run_id": "pr1-null-meta",
                    "pair_idx": idx,
                    "task_id": tid,
                    "e_pass_main": 1.2,
                    "e_cost_main": 0.9,
                    "e_crr_main": 1.0,
                    "e_comp_main": 1.095,
                    "e_pass_anchor": 1.0,
                    "e_cost_anchor": 1.0,
                    "e_crr_anchor": 1.0,
                    "e_comp_anchor": 1.0,
                    "e_dual": 1.095,
                    "max_e_dual": 1.095,
                    "p_value_bound": 1.0 / 1.095,
                    "stopped_early": False,
                }
            )
        payload_null = _reconstruct_report_from_duckdb(
            store,
            target_id="pr1-null-meta",
            baseline_run_id_opt=None,
            anchor_run_id_opt=None,
            lock_diff=None,
        )
    assert payload_null.exit_code == int(ExitCode.INCONCLUSIVE)
    assert derive_run_state(payload_null) == "error"
    assert derive_plain_cause(payload_null) == (
        "Interrupted",
        "Interrupted — 2/5 tasks finished",
    )

    entry = SuiteDashboardEntry(
        name="pr1_downgrade_8b",
        label="pr1_downgrade_8b",
        payload=payload_null,
        delta_reward=-0.5,
        delta_cost_usd=-0.0138,
    )
    tbl = _build_dashboard_terminal_table([entry], title="Interrupted Check")
    console = Console(record=True, width=120, force_terminal=False, color_system=None)
    console.print(tbl)
    rendered = console.export_text()
    assert "Interrupted" in rendered
    assert "Passed" not in rendered

    html_out = render_suite_html_dashboard([entry], title="Interrupted Check")
    assert "Stopped unexpectedly at 2/5 tasks" in html_out

    # 3. Cleanly finished run (completed=True, even with fewer evaluated than planned) -> OK.
    db_done = tmp_path / "completed_partial.duckdb"
    with DuckDBTrajectoryStore(db_done) as store:
        store.connection.execute(
            "INSERT INTO runs (run_id, lock_sha256, anchor_tag, job_dir, metadata_json) "
            "VALUES (?, ?, ?, ?, ?)",
            ["base-run", "", None, str(tmp_path / "base"), json.dumps({})],
        )
        cand_meta = {
            "gate_run_id": "pr1-done",
            "gate_run_ids": ["pr1-done"],
            "gate_runs": {
                "pr1-done": {
                    "baseline_run_id": "base-run",
                    "anchor_run_id": None,
                    "dual_anchor_mode": "vovk-wang",
                    "threshold": 20.0,
                    "stop_task_id": None,
                    "stop_pair_idx": None,
                    "hard_boundary_triggered": False,
                    "evaluated_tasks": 2,
                    "total_tasks": 87,
                    "completed": True,
                }
            },
        }
        store.connection.execute(
            "INSERT INTO runs (run_id, lock_sha256, anchor_tag, job_dir, metadata_json) "
            "VALUES (?, ?, ?, ?, ?)",
            ["cand-run", "", None, str(tmp_path / "cand"), json.dumps(cand_meta)],
        )
        for idx, tid in enumerate(("task-00", "task-01")):
            store.save_eprocess_trace(
                {
                    "gate_run_id": "pr1-done",
                    "pair_idx": idx,
                    "task_id": tid,
                    "e_pass_main": 1.0,
                    "e_cost_main": 1.0,
                    "e_crr_main": 1.0,
                    "e_comp_main": 1.0,
                    "e_pass_anchor": 1.0,
                    "e_cost_anchor": 1.0,
                    "e_crr_anchor": 1.0,
                    "e_comp_anchor": 1.0,
                    "e_dual": 1.0,
                    "max_e_dual": 1.0,
                    "p_value_bound": 1.0,
                    "stopped_early": False,
                }
            )
        payload_done = _reconstruct_report_from_duckdb(
            store,
            target_id="pr1-done",
            baseline_run_id_opt=None,
            anchor_run_id_opt=None,
            lock_diff=None,
        )
    assert payload_done.exit_code == int(ExitCode.OK)
    assert derive_run_state(payload_done) == "passed"
    assert derive_plain_cause(payload_done)[0] == "Passed"
