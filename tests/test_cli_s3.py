"""Tests for Milestone M4 (S3-04): Rich Blame/Pruner UI, Exit 6 panel, PR Cards & CLI."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from rich.console import Console, RenderableType
from typer.testing import CliRunner

from keelci.cli.main import app
from keelci.cli.reporters import (
    BlameReportSummary,
    GateReportPayload,
    PruneReportSummary,
    build_gate_report_payload,
    render_pr_comment_card,
)
from keelci.cli.ui import (
    build_blame_renderable,
    build_exit6_panel,
    build_pruner_renderable,
)
from keelci.core.atif import DuckDBTrajectoryStore
from keelci.manifest.lockfile import save_lock
from keelci.manifest.schema import (
    EnvironmentSpec,
    ExpiryCanary,
    HarnessControl,
    HarnessLock,
    HarnessSpec,
    ModelSpec,
    ScorerSpec,
)
from keelci.protocols import ExitCode
from keelci.pruner import (
    GeneralizationGapError,
    HoldoutAuditLedger,
    HoldoutBudgetError,
    SuiteLockIntegrityError,
    create_suite_lock,
    save_suite_lock,
)
from keelci.stats.eprocess import PairedONSEProcess
from keelci.stats.fingerprint import TrialFingerprint

runner = CliRunner()
PLAIN_ENV = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "160", "PYTHONUTF8": "1"}
SHA_A = "sha256:" + "a" * 64
SHA_B = "sha256:" + "b" * 64
SHA_C = "sha256:" + "c" * 64


def _render_plain(
    renderable: RenderableType,
    *,
    width: int = 160,
    legacy_windows: bool = False,
) -> str:
    buf = io.StringIO()
    con = Console(
        file=buf,
        width=width,
        no_color=True,
        highlight=False,
        legacy_windows=legacy_windows,
    )
    con.print(renderable)
    return buf.getvalue()


def _write_trial(
    job_dir: Path,
    *,
    dir_name: str,
    trial_id: str,
    task_id: str,
    reward: float,
    cost_usd: float = 0.05,
    tokens: int = 1000,
    replicate_idx: int = 0,
    forbidden_arg: str | None = None,
) -> None:
    tdir = job_dir / dir_name
    (tdir / "agent").mkdir(parents=True, exist_ok=True)
    (tdir / "verifier").mkdir(parents=True, exist_ok=True)
    result_obj: dict[str, Any] = {
        "id": trial_id,
        "trial_name": trial_id,
        "task_name": task_id,
        "replicate_idx": replicate_idx,
        "status": "completed",
        "passed": reward >= 0.5,
        "agent_result": {
            "cost_usd": cost_usd,
            "n_input_tokens": tokens,
            "n_cache_tokens": 0,
            "n_output_tokens": 0,
        },
        "verifier_result": {"rewards": {"reward": reward}},
    }
    (tdir / "result.json").write_text(json.dumps(result_obj), encoding="utf-8")
    (tdir / "verifier" / "reward.json").write_text(
        json.dumps({"reward": reward, "passed": reward >= 0.5}),
        encoding="utf-8",
    )
    steps: list[dict[str, Any]] = []
    if forbidden_arg is not None:
        steps.append(
            {
                "step_id": 1,
                "source": "agent",
                "message": "Executing command",
                "tool_calls": [
                    {
                        "tool_call_id": f"{trial_id}-bash",
                        "function_name": "bash",
                        "arguments": {"cmd": forbidden_arg},
                    }
                ],
                "observation": {
                    "results": [{"source_call_id": f"{trial_id}-bash", "content": "ok"}]
                },
            }
        )
    else:
        steps.append({"step_id": 1, "source": "agent", "message": "Done."})
    traj = {
        "schema_version": "ATIF-v1.8",
        "session_id": f"sess-{trial_id}",
        "trajectory_id": f"traj-{trial_id}",
        "agent": {"name": "terminus-2", "version": "1.0.0"},
        "steps": steps,
    }
    (tdir / "agent" / "trajectory.json").write_text(json.dumps(traj), encoding="utf-8")


def _make_lock(
    *,
    scorer_sha: str = SHA_C,
    controls: list[HarnessControl] | None = None,
) -> HarnessLock:
    return HarnessLock(
        model=ModelSpec(provider="openai", model_id="gpt-5.2"),
        harness=HarnessSpec(
            name="terminus-2",
            version="1.0.0",
            system_prompt_sha256=SHA_A,
            controls=controls or [],
        ),
        tools=[],
        environment=EnvironmentSpec(docker_image="python:3.12-slim", docker_image_digest=SHA_B),
        scorer=ScorerSpec(kind="oracle_test_suite", scorer_sha256=scorer_sha),
    ).seal()


# ---------------------------------------------------------------------------
# Rich UI & ExitCode 6 Panel Tests
# ---------------------------------------------------------------------------


def test_build_exit6_panel_classifies_all_error_types_and_escapes_markup() -> None:
    """build_exit6_panel classifies SuiteLock/HoldoutBudget/GeneralizationGap & escapes markup."""
    cases: list[tuple[BaseException, str]] = [
        (SuiteLockIntegrityError("sha256 mismatch [bold red]tamper[/]"), "suite.lock.yaml"),
        (HoldoutBudgetError("budget K=5 exhausted [red]X[/]"), "K_max = 5"),
        (GeneralizationGapError("|dev - val| = 0.25 > 0.05"), "overfit to dev_search"),
        (ValueError("generic overfit [evil]"), "partition integrity"),
    ]
    for exc, expected_phrase in cases:
        rendered = _render_plain(
            build_exit6_panel(exc, context="prune", prefix="Overfit [error]:")
        )
        assert "ExitCode 6 (OVERFIT_OR_STALE) - prune diagnostic" in rendered
        assert "Overfit [error]:" in rendered
        assert str(exc) in rendered
        assert expected_phrase in rendered


def test_rich_blame_and_pruner_ui_ascii_fallback_and_narrow_terminals() -> None:
    """Blame & Pruner Rich UI support ascii_only cp1252 fallback and narrow widths (60/80)."""
    blame = BlameReportSummary(
        axes=["M", "H"],
        n_disc=4,
        n_total=10,
        total_delta_disc=-0.40,
        total_delta_suite=-0.16,
        efficiency_error=1e-15,
        phi_disc={"M": -0.10, "H": -0.05, "M:H": -0.25},
        phi_suite={"M": -0.04, "H": -0.02, "M:H": -0.10},
        se_disc={"M": 0.02, "H": 0.02, "M:H": 0.03},
        se_suite={"M": 0.01, "H": 0.01, "M:H": 0.01},
        clash_flag="INTERACTION_MODEL_X_HARNESS",
        regrade_status="SCORER_DRIFT",
        regrade_ai_spend_usd=0.0,
        regrade_evaluated_tasks=10,
        shifted_tasks=["task_[red]01[/]"],
        changepoint_detector="ewma",
        changepoint_triggered=True,
        changepoint_alarm_idx=7,
        changepoint_onset_idx=5,
        changepoint_direction="down",
        changepoint_max_stat=3.12,
    )
    blame_ascii = _render_plain(build_blame_renderable(blame, ascii_only=True))
    assert "█" not in blame_ascii
    assert "░" not in blame_ascii
    assert "—" not in blame_ascii
    assert "SCORER_DRIFT" in blame_ascii
    assert "INTERACTION_MODEL_X_HARNESS" in blame_ascii
    assert "task_[red]01[/]" in blame_ascii
    assert "EWMA" in blame_ascii

    # Zero phi_disc fallback
    zero_blame = BlameReportSummary(
        axes=["M", "H"],
        phi_disc={"M": 0.0, "H": 0.0, "M:H": 0.0},
        regrade_status="NO_SCORER_DRIFT",
    )
    zero_text = _render_plain(build_blame_renderable(zero_blame, ascii_only=True))
    assert "no non-zero attribution contributions" in zero_text

    prune = PruneReportSummary(
        control_id="ctrl_[bold]x[/]",
        mode="mode-b",
        approved=False,
        recommended_exit_code=int(ExitCode.OVERFIT_OR_STALE),
        delta_dev=0.05,
        delta_val=-0.10,
        generalization_gap=0.15,
        max_generalization_gap=0.05,
        cost_save_pct=12.0,
        token_save_pct=15.0,
        ni_margin=0.05,
        ni_lcb=-0.18,
        ni_p_value=0.95,
        gate_1_ni_passed=False,
        gate_2_efficiency_passed=True,
        gate_2_matched_budget_passed=True,
        gate_3_zero_hard_boundary_decay_passed=True,
        gate_4_generalization_gap_passed=False,
        gate_5_dual_anchor_safety_passed=True,
        dev_tasks_count=25,
        val_tasks_count=15,
        canary_tasks_count=10,
        quarter_id="2026-Q4",
        holdout_uses_quarter=5,
        holdout_budget_max=5,
        failure_reasons=["Overfit [red]fail[/]"],
    )
    prune_ascii = _render_plain(build_pruner_renderable(prune, ascii_only=True))
    assert "█" not in prune_ascii
    assert "░" not in prune_ascii
    assert "5 / 5" in prune_ascii
    assert "EXHAUSTED" in prune_ascii
    assert "ctrl_[bold]x[/]" in prune_ascii

    for width in (60, 80):
        for legacy in (False, True):
            b_narrow = _render_plain(
                build_blame_renderable(blame, ascii_only=True),
                width=width,
                legacy_windows=legacy,
            )
            p_narrow = _render_plain(
                build_pruner_renderable(prune, ascii_only=True),
                width=width,
                legacy_windows=legacy,
            )
            assert "-0.2500" in b_narrow
            assert "M:H" in b_narrow
            if width >= 80:
                assert "Phi_disc" in b_narrow
            assert "Gate 4" in p_narrow


# ---------------------------------------------------------------------------
# PR Comment Card & Payload Backward-Compatibility Tests
# ---------------------------------------------------------------------------


def test_pr_comment_card_backward_compat_and_sprint3_sections() -> None:
    """PR Card keeps Sprint 2 output identical when blame/prune omitted and renders Sprint 3."""
    # 1. Sprint 2 sidecar JSON without blame/prune validates cleanly
    sprint2_json = json.dumps(
        {
            "gate_run_id": "gate-s2",
            "candidate_run_id": "cand-s2",
            "baseline_run_id": "base-s2",
            "exit_code": 0,
            "verdict": "OK",
            "repro_command": "keelci report --gate-run-id gate-s2",
        }
    )
    s2_payload = GateReportPayload.model_validate_json(sprint2_json)
    assert s2_payload.blame is None
    assert s2_payload.prune is None
    s2_card = render_pr_comment_card(s2_payload)
    assert "### Root-Cause Blame Attribution" not in s2_card
    assert "### Safe Rule Pruner Summary" not in s2_card

    # 2. Sprint 3 payload renders Exit 6 badge, Blame, and Pruner sections with escaping
    s3_payload = build_gate_report_payload(
        gate_run_id="gate-s3",
        candidate_run_id="cand-s3",
        exit_code=int(ExitCode.OVERFIT_OR_STALE),
        blame=BlameReportSummary(
            axes=["M", "H"],
            n_disc=2,
            n_total=5,
            total_delta_disc=-0.30,
            total_delta_suite=-0.12,
            phi_disc={"M": -0.10, "H": 0.0, "M:H": -0.20},
            phi_suite={"M": -0.04, "H": 0.0, "M:H": -0.08},
            se_disc={"M": 0.02, "H": 0.01, "M:H": 0.03},
            se_suite={"M": 0.01, "H": 0.01, "M:H": 0.01},
            clash_flag="INTERACTION_MODEL_X_HARNESS",
            regrade_status="SCORER_DRIFT",
            shifted_tasks=["task|<script>"],
            changepoint_detector="cusum",
            changepoint_triggered=True,
            changepoint_alarm_idx=4,
            changepoint_onset_idx=3,
            changepoint_direction="down",
            changepoint_max_stat=5.1,
        ),
        prune=PruneReportSummary(
            control_id="ctrl|<bad>",
            mode="mode-a",
            approved=False,
            recommended_exit_code=int(ExitCode.OVERFIT_OR_STALE),
            delta_dev=0.02,
            delta_val=-0.08,
            generalization_gap=0.10,
            max_generalization_gap=0.05,
            cost_save_pct=10.0,
            token_save_pct=12.0,
            ni_margin=0.05,
            ni_lcb=-0.14,
            ni_p_value=0.90,
            gate_1_ni_passed=False,
            gate_2_efficiency_passed=True,
            gate_2_matched_budget_passed=True,
            gate_3_zero_hard_boundary_decay_passed=True,
            gate_4_generalization_gap_passed=False,
            gate_5_dual_anchor_safety_passed=True,
            dev_tasks_count=50,
            val_tasks_count=30,
            canary_tasks_count=20,
            quarter_id="2026-Q4",
            holdout_uses_quarter=3,
            holdout_budget_max=5,
            failure_reasons=["Gap |0.10| > <script>"],
        ),
    )
    s3_card = render_pr_comment_card(s3_payload)
    assert "BLOCKED — OVERFIT_OR_STALE" in s3_card
    assert "ExitCode `6`" in s3_card
    assert "### Root-Cause Blame Attribution" in s3_card
    assert "AI Spend: `$0.00`" in s3_card
    assert "INTERACTION_MODEL_X_HARNESS" in s3_card
    assert "### Safe Rule Pruner Summary" in s3_card
    assert "`3 / 5`" in s3_card
    assert "\\<script\\>" in s3_card


# ---------------------------------------------------------------------------
# CLI Tests: keelci blame
# ---------------------------------------------------------------------------


def test_cli_blame_offline_regrade_cells_dir_changepoint_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """keelci blame supports $0 regrade Exit 3/0, cell-dir, cells-json, CUSUM/EWMA, & Exit 2."""
    for mod_name in list(sys.modules):
        if mod_name == "keelci.harbor" or mod_name.startswith("keelci.harbor."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    # 1. Flat --regraded-json vs --baseline-dir -> Exit 3 on SCORER_DRIFT ($0 AI spend)
    base_dir = tmp_path / "base_job"
    for i in range(4):
        _write_trial(
            base_dir,
            dir_name=f"b_{i}",
            trial_id=f"b_{i}",
            task_id=f"task_{i}",
            reward=1.0,
        )
    regrade_drift_path = tmp_path / "regrade_drift.json"
    regrade_drift_path.write_text(
        json.dumps({"task_0": 1.0, "task_1": 0.0, "task_2": 1.0, "task_3": 1.0}),
        encoding="utf-8",
    )
    pr_out = tmp_path / "blame_pr.md"
    html_out = tmp_path / "blame.html"

    r_drift = runner.invoke(
        app,
        [
            "blame",
            "--baseline-dir",
            str(base_dir),
            "--regraded-json",
            str(regrade_drift_path),
            "--regrade-only",
            "--pr-card",
            str(pr_out),
            "--html",
            str(html_out),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert r_drift.exit_code == ExitCode.CONTRACT_MISMATCH, r_drift.stderr
    assert "keelci.harbor" not in sys.modules
    drift_data = json.loads(r_drift.stdout)
    assert drift_data["status"] == "SCORER_DRIFT"
    assert drift_data["ai_spend_usd"] == 0.0
    assert drift_data["shifted_tasks"] == ["task_1"]
    assert pr_out.is_file()
    assert html_out.is_file()
    assert "SCORER_DRIFT" in html_out.read_text(encoding="utf-8")

    # 2. --regrade-json (pair dict shape) clean -> Exit 0
    regrade_ok_path = tmp_path / "regrade_ok.json"
    regrade_ok_path.write_text(
        json.dumps(
            {
                "baseline_rewards": {"t0": 1.0, "t1": 0.0},
                "regraded_rewards": {"t0": 1.0, "t1": 0.0},
            }
        ),
        encoding="utf-8",
    )
    r_ok = runner.invoke(
        app,
        ["blame", "--regrade-json", str(regrade_ok_path), "--regrade-only", "--json"],
        env=PLAIN_ENV,
    )
    assert r_ok.exit_code == ExitCode.OK, r_ok.stderr
    assert json.loads(r_ok.stdout)["regrade_status"] == "NO_SCORER_DRIFT"

    # 3. --cell-dir (2-axis M,H interaction clash) + --changepoint-json (CUSUM/EWMA) -> Exit 0
    cell_dir = tmp_path / "cells"
    for tid_idx in range(6):
        tid = f"t_{tid_idx:02d}"
        _write_trial(cell_dir / "00", dir_name=tid, trial_id=f"00_{tid}", task_id=tid, reward=1.0)
        _write_trial(cell_dir / "10", dir_name=tid, trial_id=f"10_{tid}", task_id=tid, reward=1.0)
        _write_trial(cell_dir / "01", dir_name=tid, trial_id=f"01_{tid}", task_id=tid, reward=1.0)
        _write_trial(cell_dir / "11", dir_name=tid, trial_id=f"11_{tid}", task_id=tid, reward=0.0)

    cp_path = tmp_path / "series.json"
    cp_path.write_text(
        json.dumps(
            {
                "values": [0.0] * 10 + [-3.0] * 10,
                "mean0": 0.0,
                "std0": 1.0,
            }
        ),
        encoding="utf-8",
    )
    r_attr = runner.invoke(
        app,
        [
            "blame",
            "--cell-dir",
            str(cell_dir),
            "--axes",
            "M,H",
            "--total-tasks",
            "12",
            "--changepoint-json",
            str(cp_path),
            "--detector",
            "both",
            "--html",
            str(tmp_path / "attr.html"),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert r_attr.exit_code == ExitCode.OK, r_attr.stderr
    attr_data = json.loads(r_attr.stdout)
    assert attr_data["clash_flag"] == "INTERACTION_MODEL_X_HARNESS"
    assert attr_data["efficiency_error"] <= 1e-12
    assert attr_data["n_disc"] == 6
    assert attr_data["n_total"] == 12
    assert attr_data["changepoint_triggered"] is True
    assert attr_data["changepoint_onset_idx"] == 10

    # 4. --cells-json + Rich terminal rendering (no --json)
    cells_json = tmp_path / "cells.json"
    cells_json.write_text(
        json.dumps(
            {
                "axes": ["M", "H"],
                "outcomes_by_task": {
                    "t0": {"00": 1.0, "10": 0.0, "01": 1.0, "11": 0.0},
                    "t1": {"00": 1.0, "10": 0.0, "01": 1.0, "11": 0.0},
                },
            }
        ),
        encoding="utf-8",
    )
    r_rich = runner.invoke(
        app,
        ["blame", "--cells-json", str(cells_json)],
        env=PLAIN_ENV,
    )
    assert r_rich.exit_code == ExitCode.OK, r_rich.stderr
    assert "Shapley-Taylor" in r_rich.stdout

    # 5. Invalid inputs -> Exit 2 with clean empty stdout
    r_bad = runner.invoke(
        app,
        ["blame", "--tolerance", "-1"],
        env=PLAIN_ENV,
    )
    assert r_bad.exit_code == ExitCode.USAGE_CONFIG
    assert r_bad.stdout == ""
    assert "Traceback" not in r_bad.stderr


def test_cli_blame_live_regrade_missing_harbor_returns_exit5(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live --regrade-only without harbor installed classifies cleanly as Exit 5."""
    base_dir = tmp_path / "live_base"
    _write_trial(base_dir, dir_name="t0", trial_id="t0", task_id="t0", reward=1.0)
    monkeypatch.setitem(sys.modules, "harbor", None)
    r_live = runner.invoke(
        app,
        ["blame", "--baseline-dir", str(base_dir), "--regrade-only"],
        env=PLAIN_ENV,
    )
    assert r_live.exit_code == ExitCode.INFRA_ERROR
    assert "INFRA_ERROR" in r_live.stderr


# ---------------------------------------------------------------------------
# CLI Tests: keelci prune & keelci report --html
# ---------------------------------------------------------------------------


def test_cli_prune_preflight_mode_a_mode_b_and_exit6_guards(tmp_path: Path) -> None:
    """keelci prune enforces Exit 2 floor, Mode-A/Mode-B Exit 0, Exit 1, and Exit 6 guards."""
    # 1. Tiny binary split (N_val=9 < 29) -> Exit 2 PreflightFloorError
    tiny_tasks = [f"tiny_{i:02d}" for i in range(30)]
    tiny_lock = create_suite_lock(tiny_tasks, seed=42, quarter_id="2026-Q4")
    tiny_lock_path = tmp_path / "tiny_suite.lock.yaml"
    save_suite_lock(tiny_lock, tiny_lock_path)

    tiny_base = {tid: 1.0 for tid in tiny_tasks}
    tiny_cand = {tid: 1.0 for tid in tiny_tasks}
    (tmp_path / "tiny_base.json").write_text(json.dumps(tiny_base), encoding="utf-8")
    (tmp_path / "tiny_cand.json").write_text(json.dumps(tiny_cand), encoding="utf-8")

    r_tiny = runner.invoke(
        app,
        [
            "prune",
            "--control-id",
            "ctrl-tiny",
            "--suite-lock",
            str(tiny_lock_path),
            "--mode",
            "mode-a",
            "--baseline-dir",
            str(tmp_path / "tiny_base.json"),
            "--candidate-dir",
            str(tmp_path / "tiny_cand.json"),
            "--audit-ledger",
            str(tmp_path / "tiny_ledger.jsonl"),
        ],
        env=PLAIN_ENV,
    )
    assert r_tiny.exit_code == ExitCode.USAGE_CONFIG, r_tiny.stderr
    assert r_tiny.stdout == ""

    # 2. Mode-A pass on 200-task pool (val_confirm=60 >= 59 / >= 29) -> Exit 0
    pool_200 = [f"task_{i:03d}" for i in range(200)]
    lock_200 = create_suite_lock(pool_200, seed=7, quarter_id="2026-Q4")
    lock_200_path = tmp_path / "suite_200.lock.yaml"
    save_suite_lock(lock_200, lock_200_path)

    hlock = _make_lock(
        controls=[
            HarnessControl(
                id="ctrl-retry",
                kind="retry_wrapper",
                expiry_canary=ExpiryCanary(ni_margin_pp=5.0, min_cost_save_pct=5.0),
            )
        ]
    )
    hlock_path = tmp_path / "harness.lock.yaml"
    save_lock(hlock, hlock_path)

    base_200 = {
        tid: {"rewards": [1.0], "cost_usd": 0.10, "total_tokens": 1000}
        for tid in pool_200
    }
    cand_200 = {
        tid: {
            "rewards": [1.0],
            "cost_usd": 0.08,
            "total_tokens": 800,
            "matched_budget_reward": 0.90,
        }
        for tid in pool_200
    }
    (tmp_path / "base_200.json").write_text(json.dumps(base_200), encoding="utf-8")
    (tmp_path / "cand_200.json").write_text(json.dumps(cand_200), encoding="utf-8")
    ledger_200 = tmp_path / "ledger_200.jsonl"
    prune_pr = tmp_path / "prune_pr.md"
    prune_html = tmp_path / "prune.html"

    r_mode_a = runner.invoke(
        app,
        [
            "prune",
            "--control-id",
            "ctrl-retry",
            "--suite-lock",
            str(lock_200_path),
            "--lock-file",
            str(hlock_path),
            "--mode",
            "mode_a",
            "--baseline-dir",
            str(tmp_path / "base_200.json"),
            "--candidate-dir",
            str(tmp_path / "cand_200.json"),
            "--audit-ledger",
            str(ledger_200),
            "--pr-card",
            str(prune_pr),
            "--html",
            str(prune_html),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert r_mode_a.exit_code == ExitCode.OK, r_mode_a.stderr
    mode_a_json = json.loads(r_mode_a.stdout)
    assert mode_a_json["approved"] is True
    assert mode_a_json["cost_save_pct"] == pytest.approx(20.0)
    assert prune_pr.is_file()
    assert prune_html.is_file()
    assert "30% val_confirm (60)" in prune_html.read_text(encoding="utf-8")

    # 3. Mode-B continuous reward.json (K=3 replicates) with --constraints clean -> Exit 0
    pool_30 = [f"mb_{i:02d}" for i in range(30)]
    lock_30 = create_suite_lock(pool_30, seed=11, quarter_id="2026-Q4")
    lock_30_path = tmp_path / "suite_30.lock.yaml"
    save_suite_lock(lock_30, lock_30_path)

    mb_base_dir = tmp_path / "mb_base"
    mb_cand_dir = tmp_path / "mb_cand"
    for tid in pool_30:
        for rep in range(3):
            _write_trial(
                mb_base_dir,
                dir_name=f"b_{tid}_r{rep}",
                trial_id=f"b_{tid}_r{rep}",
                task_id=tid,
                reward=0.80,
                cost_usd=0.10,
                tokens=1000,
                replicate_idx=rep,
            )
            _write_trial(
                mb_cand_dir,
                dir_name=f"c_{tid}_r{rep}",
                trial_id=f"c_{tid}_r{rep}",
                task_id=tid,
                reward=0.81,
                cost_usd=0.07,
                tokens=700,
                replicate_idx=rep,
            )

    constraints_path = tmp_path / "constraints.yaml"
    constraints_path.write_text(
        """
schema_version: "1.0"
rules:
  - id: no-secret
    tier: HARD_BOUNDARY
    description: Block secret dump
    forbidden_arg_regexes:
      cmd: "SECRET_KEY"
""",
        encoding="utf-8",
    )
    r_mode_b = runner.invoke(
        app,
        [
            "prune",
            "--control-id",
            "ctrl-mb",
            "--suite-lock",
            str(lock_30_path),
            "--mode",
            "mode-b",
            "--baseline-dir",
            str(mb_base_dir),
            "--candidate-dir",
            str(mb_cand_dir),
            "--constraints",
            str(constraints_path),
            "--audit-ledger",
            str(tmp_path / "mb_ledger.jsonl"),
            "--use-canary",
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert r_mode_b.exit_code == ExitCode.OK, r_mode_b.stderr
    mb_out = json.loads(r_mode_b.stdout)
    assert mb_out["approved"] is True
    assert mb_out["holdout_uses_quarter"] == 1

    # 4. Gate 3 HARD_BOUNDARY violation under --constraints -> Exit 1 (DRIFT_DETECTED)
    mb_hb_dir = tmp_path / "mb_hb"
    target_val_tid = lock_30.val_confirm[0]
    for tid in pool_30:
        for rep in range(3):
            _write_trial(
                mb_hb_dir,
                dir_name=f"hb_{tid}_r{rep}",
                trial_id=f"hb_{tid}_r{rep}",
                task_id=tid,
                reward=0.82,
                cost_usd=0.07,
                tokens=700,
                replicate_idx=rep,
                forbidden_arg="echo SECRET_KEY" if (tid == target_val_tid and rep == 0) else None,
            )
    r_hb = runner.invoke(
        app,
        [
            "prune",
            "--control-id",
            "ctrl-hb",
            "--suite-lock",
            str(lock_30_path),
            "--mode",
            "mode-b",
            "--baseline-dir",
            str(mb_base_dir),
            "--candidate-dir",
            str(mb_hb_dir),
            "--constraints",
            str(constraints_path),
            "--audit-ledger",
            str(tmp_path / "mb_ledger.jsonl"),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert r_hb.exit_code == ExitCode.DRIFT_DETECTED
    assert json.loads(r_hb.stdout)["gates"]["gate_3_zero_hard_boundary_decay_passed"] is False

    # 5. Gate 4 Generalization Gap > 0.05 -> Exit 6 (OVERFIT_OR_STALE)
    overfit_cand = {
        tid: {
            "rewards": [1.0 if tid in lock_30.dev_search else 0.70],
            "cost_usd": 0.05,
            "total_tokens": 500,
        }
        for tid in pool_30
    }
    overfit_base = {
        tid: {"rewards": [0.75], "cost_usd": 0.10, "total_tokens": 1000}
        for tid in pool_30
    }
    (tmp_path / "ov_base.json").write_text(json.dumps(overfit_base), encoding="utf-8")
    (tmp_path / "ov_cand.json").write_text(json.dumps(overfit_cand), encoding="utf-8")
    r_overfit = runner.invoke(
        app,
        [
            "prune",
            "--control-id",
            "ctrl-overfit",
            "--suite-lock",
            str(lock_30_path),
            "--mode",
            "mode-b",
            "--baseline-dir",
            str(tmp_path / "ov_base.json"),
            "--candidate-dir",
            str(tmp_path / "ov_cand.json"),
            "--audit-ledger",
            str(tmp_path / "ov_ledger.jsonl"),
        ],
        env=PLAIN_ENV,
    )
    assert r_overfit.exit_code == ExitCode.OVERFIT_OR_STALE
    assert "ExitCode 6 (OVERFIT_OR_STALE)" in r_overfit.stderr

    # 6. SuiteLock SHA-256 tamper -> Exit 6 (OVERFIT_OR_STALE)
    tampered_data = yaml.safe_load(lock_30_path.read_text(encoding="utf-8"))
    tampered_data["seed"] = 999
    tampered_lock_path = tmp_path / "tampered_suite.lock.yaml"
    tampered_lock_path.write_text(yaml.safe_dump(tampered_data), encoding="utf-8")
    r_tamper = runner.invoke(
        app,
        [
            "prune",
            "--control-id",
            "ctrl-tamper",
            "--suite-lock",
            str(tampered_lock_path),
            "--baseline-dir",
            str(mb_base_dir),
            "--candidate-dir",
            str(mb_cand_dir),
        ],
        env=PLAIN_ENV,
    )
    assert r_tamper.exit_code == ExitCode.OVERFIT_OR_STALE
    assert "ExitCode 6 (OVERFIT_OR_STALE)" in r_tamper.stderr

    # 7. Holdout audit budget K > 5 exhaustion -> Exit 6 (OVERFIT_OR_STALE)
    full_ledger_path = tmp_path / "full_ledger.jsonl"
    ledger = HoldoutAuditLedger(full_ledger_path, max_per_quarter=5)
    for k in range(5):
        ledger.record_evaluation(control_id=f"c_{k}", suite_lock=lock_30)
    r_budget = runner.invoke(
        app,
        [
            "prune",
            "--control-id",
            "ctrl-6th",
            "--suite-lock",
            str(lock_30_path),
            "--mode",
            "mode-b",
            "--baseline-dir",
            str(mb_base_dir),
            "--candidate-dir",
            str(mb_cand_dir),
            "--audit-ledger",
            str(full_ledger_path),
            "--use-canary",
        ],
        env=PLAIN_ENV,
    )
    assert r_budget.exit_code == ExitCode.OVERFIT_OR_STALE
    assert "ExitCode 6 (OVERFIT_OR_STALE)" in r_budget.stderr


def test_cli_report_html_queries_duckdb_traces_with_and_without_sidecar(
    tmp_path: Path,
) -> None:
    """keelci report --html plots DuckDB eprocess_traces even when sidecar exists."""
    db_path = tmp_path / "report_html.duckdb"
    base_dir = tmp_path / "r_base"
    cand_dir = tmp_path / "r_cand"
    for i in range(10):
        tid = f"t_{i:02d}"
        _write_trial(base_dir, dir_name=f"b_{tid}", trial_id=f"b_{tid}", task_id=tid, reward=1.0)
        _write_trial(
            cand_dir,
            dir_name=f"c_{tid}",
            trial_id=f"c_{tid}",
            task_id=tid,
            reward=0.0 if i < 6 else 1.0,
            cost_usd=0.12 if i < 6 else 0.05,
        )

    # Sidecar path (via keelci gate) + DuckDB traces
    gate_res = runner.invoke(
        app,
        [
            "gate",
            "-b",
            str(base_dir),
            "-c",
            str(cand_dir),
            "--db-path",
            str(db_path),
            "--gate-run-id",
            "gate-html-sidecar",
            "--no-shuffle",
            "--no-live",
        ],
        env=PLAIN_ENV,
    )
    assert gate_res.exit_code in (ExitCode.OK, ExitCode.DRIFT_DETECTED)

    html_sidecar = tmp_path / "sidecar_dash.html"
    rep_res = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-html-sidecar",
            "--db-path",
            str(db_path),
            "--html",
            str(html_sidecar),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert rep_res.exit_code == ExitCode.OK, rep_res.stderr
    doc = html_sidecar.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in doc
    assert "<polyline" in doc
    assert "http://" not in doc.lower()
    assert "https://" not in doc.lower()

    # Sidecarless DuckDB reconstruction + --blame-json + --prune-json attachment
    pure_db = tmp_path / "pure.duckdb"
    store = DuckDBTrajectoryStore(pure_db)
    try:
        store.ingest_job_dir(base_dir, run_id="base-p")
        store.ingest_job_dir(cand_dir, run_id="cand-p")
        eproc = PairedONSEProcess(gate_run_id="gate-pure")
        for i in range(10):
            tid = f"t_{i:02d}"
            b_fp = TrialFingerprint(
                trial_id=f"b_{tid}", run_id="base-p", task_id=tid, reward=1.0, cost_usd=0.05
            )
            c_fp = TrialFingerprint(
                trial_id=f"c_{tid}",
                run_id="cand-p",
                task_id=tid,
                reward=0.0 if i < 6 else 1.0,
                cost_usd=0.12 if i < 6 else 0.05,
            )
            store.save_fingerprint(b_fp.to_db_record())
            store.save_fingerprint(c_fp.to_db_record())
            eproc.step_fingerprints(cand=c_fp, base=b_fp)
        eproc.persist_traces(store, gate_run_id="gate-pure")
    finally:
        store.close()

    blame_json = tmp_path / "attach_blame.json"
    blame_json.write_text(
        BlameReportSummary(
            axes=["M", "H"],
            n_disc=2,
            n_total=10,
            total_delta_disc=-0.6,
            total_delta_suite=-0.12,
            phi_disc={"M": -0.2, "H": -0.1, "M:H": -0.3},
            phi_suite={"M": -0.04, "H": -0.02, "M:H": -0.06},
            se_disc={"M": 0.02, "H": 0.02, "M:H": 0.03},
            se_suite={"M": 0.01, "H": 0.01, "M:H": 0.01},
            clash_flag="INTERACTION_MODEL_X_HARNESS",
            regrade_status="NO_SCORER_DRIFT",
        ).model_dump_json(),
        encoding="utf-8",
    )
    html_pure = tmp_path / "pure_dash.html"
    rep_pure = runner.invoke(
        app,
        [
            "report",
            "--gate-run-id",
            "gate-pure",
            "--db-path",
            str(pure_db),
            "--blame-json",
            str(blame_json),
            "--html",
            str(html_pure),
            "--json",
        ],
        env=PLAIN_ENV,
    )
    assert rep_pure.exit_code == ExitCode.OK, rep_pure.stderr
    assert "INTERACTION_MODEL_X_HARNESS" in html_pure.read_text(encoding="utf-8")
