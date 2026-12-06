"""Tests for Sprint 1 S1-04: 5-layer CLI diff cards, Golden Probe tables, and diagnostics."""

from __future__ import annotations

import io
import json
import tomllib
from pathlib import Path

import pytest
import yaml
from rich.console import Console, RenderableType
from typer.testing import CliRunner

import keelci.cli.main as cli_main
from keelci.cli.main import app
from keelci.cli.ui import (
    build_diff_probe_table,
    build_exit2_panel,
    build_exit3_panel,
    build_exit5_panel,
    build_five_layer_summary,
    build_lock_probe_table,
    build_tool_contract_table,
)
from keelci.core.baseline_store import BaselineIntegrityError, BaselineIOError
from keelci.manifest.constraints import ConstraintConfigError
from keelci.manifest.lockfile import LockDiff, LockIntegrityError, diff_locks, save_lock
from keelci.manifest.probe_runner import (
    ProbeConfigError,
    ProbeExecutionError,
    ProbeExecutionRecord,
    ProbeInvariantError,
    ToolProbeReport,
)
from keelci.manifest.schema import (
    EnvironmentSpec,
    HarnessLock,
    HarnessSpec,
    MCPAnnotations,
    ModelSpec,
    ScorerSpec,
    ToolContractHashes,
    ToolProbeSpec,
    ToolSpec,
)
from keelci.manifest.tool_contract import (
    NLContractDiff,
    ToolContractDiff,
    ToolDriftSeverity,
    UnsafeProbeError,
)
from keelci.protocols import ExitCode

runner = CliRunner()
WIDE_ENV = {"COLUMNS": "160"}
SHA_A = "sha256:" + "a" * 64
SHA_B = "sha256:" + "b" * 64
SHA_C = "sha256:" + "c" * 64
SHA_D = "sha256:" + "d" * 64
SHA_E = "sha256:" + "e" * 64
EXPECTED_LOCK_DIFF_KEYS = {
    "baseline_lock_sha256",
    "candidate_lock_sha256",
    "changed_axes",
    "model_changed",
    "harness_changed",
    "environment_changed",
    "scorer_drift_detected",
    "tool_contract_diffs",
    "field_changes",
    "recommended_exit_code",
}


def _render_plain(renderable: RenderableType, *, width: int = 160) -> str:
    buf = io.StringIO()
    con = Console(file=buf, width=width, no_color=True, highlight=False)
    con.print(renderable)
    return buf.getvalue()


def _render_color(renderable: RenderableType, *, width: int = 160) -> str:
    buf = io.StringIO()
    con = Console(
        file=buf,
        width=width,
        force_terminal=True,
        color_system="truecolor",
        highlight=False,
    )
    con.print(renderable)
    return buf.getvalue()


def _make_lock(
    *,
    model_id: str = "qwen2.5-coder:32b",
    harness_version: str | None = "1.0.0",
    memory_mb: int = 8192,
    scorer_sha256: str = SHA_C,
    tools: list[ToolSpec] | None = None,
) -> HarnessLock:
    return HarnessLock(
        model=ModelSpec(
            provider="ollama",
            model_id=model_id,
            endpoint_fingerprint="localhost:11434/v1",
            quantization="q4_k_m",
        ),
        harness=HarnessSpec(
            name="terminus-2",
            version=harness_version,
            system_prompt_sha256=SHA_A,
        ),
        tools=tools if tools is not None else [],
        environment=EnvironmentSpec(
            docker_image="python:3.12-slim",
            docker_image_digest=SHA_B,
            os="linux",
            cpus=4.0,
            memory_mb=memory_mb,
            network_mode="allowlist",
            allowed_hosts=["localhost"],
        ),
        scorer=ScorerSpec(kind="oracle_test_suite", scorer_sha256=scorer_sha256),
    ).seal()


def _ro_tool(
    name: str = "mcp://repo/search",
    *,
    nl_sha: str = SHA_B,
    nl_desc: str = "",
    probe_sha: str | None = SHA_D,
    probes: list[ToolProbeSpec] | None = None,
) -> ToolSpec:
    return ToolSpec(
        name=name,
        transport="mcp-stdio",
        mcp_annotations=MCPAnnotations(readOnlyHint=True, destructiveHint=False),
        contract=ToolContractHashes(
            wire_schema_sha256=SHA_A,
            nl_desc_sha256=nl_sha,
            golden_probe_sha256=probe_sha,
        ),
        nl_description_snapshot=nl_desc,
        probes=probes
        if probes is not None
        else ([ToolProbeSpec(id="smoke", mode="read_only_sandbox")] if probe_sha else []),
    )


def _mutating_tool(
    name: str = "mcp://fs/write_file",
    *,
    probe_sha: str | None = None,
    probes: list[ToolProbeSpec] | None = None,
) -> ToolSpec:
    return ToolSpec(
        name=name,
        transport="mcp-stdio",
        mcp_annotations=MCPAnnotations(readOnlyHint=False, destructiveHint=True),
        contract=ToolContractHashes(
            wire_schema_sha256=SHA_A,
            nl_desc_sha256=SHA_B,
            golden_probe_sha256=probe_sha,
        ),
        probes=probes if probes is not None else [],
    )


def test_five_layer_summary_cards_ansi_and_plain_isolation() -> None:
    ro = _ro_tool()
    mut = _mutating_tool()
    base = _make_lock(tools=[ro, mut])
    cand_clean = _make_lock(tools=[ro, mut])
    clean_diff = diff_locks(base, cand_clean)

    summary_clean = build_five_layer_summary(base, cand_clean, clean_diff)
    plain_clean = _render_plain(summary_clean)
    color_clean = _render_color(summary_clean)

    assert "\x1b[" not in plain_clean
    assert "\x1b[" in color_clean
    assert "OK (ExitCode 0)" in plain_clean
    for layer_title in ("1. Model", "2. Harness", "3. Tools", "4. Environment", "5. Scorer"):
        assert layer_title in plain_clean

    # Environment-only change: Tools stays OK, Environment shows CHANGED
    cand_env = _make_lock(memory_mb=16384, tools=[ro, mut])
    env_diff = diff_locks(base, cand_env)
    plain_env = _render_plain(build_five_layer_summary(base, cand_env, env_diff))
    assert "OK (ExitCode 0)" in plain_env
    assert "CHANGED" in plain_env
    assert "0 blocking, 0 warn" in plain_env

    # Tools-only critical drift: Tools shows BLOCKED while Environment stays OK
    cand_tool_drift = _make_lock(tools=[_ro_tool(probe_sha=SHA_E), mut])
    tool_diff = diff_locks(base, cand_tool_drift)
    assert tool_diff.environment_changed is False
    assert tool_diff.changed_axes == ["TOOL_ENV"]
    plain_tool = _render_plain(build_five_layer_summary(base, cand_tool_drift, tool_diff))
    assert "CONTRACT_MISMATCH (ExitCode 3)" in plain_tool
    assert "BLOCKED" in plain_tool
    assert "1 blocking, 0 warn" in plain_tool

    # Scorer drift: Scorer shows SCORER_DRIFT
    cand_scorer = _make_lock(scorer_sha256=SHA_E, tools=[ro, mut])
    scorer_diff = diff_locks(base, cand_scorer)
    plain_scorer = _render_plain(build_five_layer_summary(base, cand_scorer, scorer_diff))
    assert "SCORER_DRIFT" in plain_scorer
    assert "CONTRACT_MISMATCH (ExitCode 3)" in plain_scorer


def test_tool_contract_table_and_diff_probe_table_render_all_postures() -> None:
    tools_base = [
        _ro_tool("mcp://repo/read_ok", probe_sha=SHA_D),
        _ro_tool("mcp://repo/read_drift", probe_sha=SHA_D),
        _mutating_tool(
            "mcp://db/fixture_ok",
            probe_sha=SHA_D,
            probes=[ToolProbeSpec(id="fx", mode="fixture_server")],
        ),
        _mutating_tool("mcp://fs/unprobed_mutating"),
        _ro_tool("mcp://repo/unprobed_ro", probe_sha=None, probes=[]),
        _mutating_tool(
            "mcp://fs/crafted_unsafe",
            probe_sha=None,
            probes=[ToolProbeSpec(id="bad", mode="read_only_sandbox")],
        ),
    ]
    tools_cand = [
        _ro_tool("mcp://repo/read_ok", probe_sha=SHA_D),
        _ro_tool("mcp://repo/read_drift", probe_sha=SHA_E),
        _mutating_tool(
            "mcp://db/fixture_ok",
            probe_sha=SHA_D,
            probes=[ToolProbeSpec(id="fx", mode="fixture_server")],
        ),
        _mutating_tool("mcp://fs/unprobed_mutating"),
        _ro_tool("mcp://repo/unprobed_ro", probe_sha=None, probes=[]),
        _mutating_tool(
            "mcp://fs/crafted_unsafe",
            probe_sha=None,
            probes=[ToolProbeSpec(id="bad", mode="read_only_sandbox")],
        ),
        _ro_tool("mcp://repo/added_tool", probe_sha=SHA_D),
    ]
    base = _make_lock(tools=tools_base)
    cand = _make_lock(tools=tools_cand)
    diff = diff_locks(base, cand)

    probe_text = _render_plain(build_diff_probe_table(base, cand, diff))
    assert "SAFE (read_only_sandbox)" in probe_text
    assert "SAFE (fixture_server)" in probe_text
    assert "ELIGIBLE (read_only, unprobed)" in probe_text
    assert "BLOCKED (unsafe; needs fixture)" in probe_text
    assert "BLOCKED (unsafe probe)" in probe_text
    assert "DRIFTED (CRITICAL_RETURN_SHAPE_DRIFT)" in probe_text
    assert "ADDED (WARN_TOOL_ADDED)" in probe_text

    # Empty tools table renders gracefully
    empty_base = _make_lock(tools=[])
    empty_cand = _make_lock(tools=[])
    empty_diff = diff_locks(empty_base, empty_cand)
    empty_text = _render_plain(build_diff_probe_table(empty_base, empty_cand, empty_diff))
    assert "(no tools configured)" in empty_text

    # 3-Way tool contract table shows full severity and Jaccard/tokens
    nl_diff = NLContractDiff(
        changed=True,
        severity=ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT,
        critical_token_diffs=["-unit_or_tz:utc", "+unit_or_tz:local"],
        token_jaccard=0.75,
    )
    contract_table_text = _render_plain(
        build_tool_contract_table(
            [
                ToolContractDiff(
                    tool_name="mcp://repo-search/query_symbols",
                    nl_desc_changed=True,
                    nl_diff=nl_diff,
                    severity=ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT,
                )
            ]
        )
    )
    assert "mcp://repo-search/query_symbols" in contract_table_text
    assert "CRITICAL_NL_CONTRACT_SHIFT" in contract_table_text
    assert "jaccard=0.75" in contract_table_text
    assert "-unit_or_tz:utc" in contract_table_text


def test_lock_probe_table_and_diagnostic_panels_handle_all_statuses_and_brackets() -> None:
    tools = [
        _ro_tool("mcp://repo/search", probe_sha=SHA_D),
        _mutating_tool(
            "mcp://db/query_fx",
            probe_sha=SHA_E,
            probes=[ToolProbeSpec(id="fx1", mode="fixture_server")],
        ),
        _mutating_tool("mcp://fs/write_file"),
    ]
    reports = [
        ToolProbeReport(
            tool_name="mcp://repo/search",
            golden_probe_sha256=SHA_D,
            status="passed",
            records=[
                ProbeExecutionRecord(
                    tool_name="mcp://repo/search",
                    probe_id="smoke",
                    mode="read_only_sandbox",
                    golden_probe_sha256=SHA_D,
                    status="passed",
                    invariants_checked=["not_error", "$.ok == true"],
                )
            ],
        ),
        ToolProbeReport(
            tool_name="mcp://db/query_fx",
            golden_probe_sha256=None,
            status="validated_only",
            records=[
                ProbeExecutionRecord(
                    tool_name="mcp://db/query_fx",
                    probe_id="fx1",
                    mode="fixture_server",
                    golden_probe_sha256=None,
                    status="skipped",
                    invariants_checked=["not_error"],
                    detail="validated_only",
                )
            ],
        ),
        ToolProbeReport(
            tool_name="mcp://fs/write_file",
            golden_probe_sha256=None,
            status="no_probes",
            records=[],
        ),
        ToolProbeReport(
            tool_name="mcp://fs/blocked_example",
            golden_probe_sha256=None,
            status="blocked_unsafe",
            records=[
                ProbeExecutionRecord(
                    tool_name="mcp://fs/blocked_example",
                    probe_id="bad",
                    mode="read_only_sandbox",
                    status="blocked_unsafe",
                )
            ],
        ),
    ]
    lock_table_text = _render_plain(build_lock_probe_table(tools, reports))
    assert "passed" in lock_table_text
    assert "validated_only" in lock_table_text
    assert "no_probes" in lock_table_text
    assert "blocked_unsafe" in lock_table_text
    assert "SAFE (read_only_sandbox)" in lock_table_text
    assert "SAFE (fixture_server)" in lock_table_text
    assert "BLOCKED (unsafe; needs fixture)" in lock_table_text

    # Empty reports renders cleanly
    assert "(no probes executed)" in _render_plain(build_lock_probe_table([], []))

    # ExitCode 2 panels: verify bracket-containing exceptions never raise MarkupError
    cases: list[tuple[BaseException, str, str]] = [
        (UnsafeProbeError("Refusing live golden probe"), "lock", "fixture_server"),
        (LockIntegrityError("Lockfile integrity check failed"), "diff", "--no-verify"),
        (ProbeConfigError("Unknown tool in tool_probes.yaml"), "lock", "--probe-fixtures"),
        (ProbeExecutionError("Missing fixture"), "lock", "--probe-fixtures"),
        (ProbeInvariantError("Invariant failed"), "lock", "not_error"),
        (ConstraintConfigError("Invalid regex '[unclosed'"), "lock", "forbidden_arg_regexes"),
        (BaselineIntegrityError("Checksum mismatch"), "baseline", "--expected-sha256"),
        (yaml.YAMLError("could not find expected ':'"), "lock", "Malformed YAML"),
        (tomllib.TOMLDecodeError("Invalid value [1", "x", 1), "lock", "Malformed YAML, TOML"),
        (json.JSONDecodeError("Expecting value", "{", 1), "lock", "Malformed YAML, TOML"),
        (FileNotFoundError("missing.yaml"), "diff", "Filesystem path"),
        (ValueError("bad field [1]"), "lock", "Harbor task.toml"),
    ]
    for exc, ctx, expected_hint in cases:
        prefix = "Lockfile error:" if ctx == "diff" else "Error:"
        rendered = _render_plain(build_exit2_panel(exc, context=ctx, prefix=prefix))
        assert prefix in rendered
        assert str(exc) in rendered
        assert expected_hint in rendered

    exit5_text = _render_plain(
        build_exit5_panel(
            BaselineIOError("Tag 'v1' not found"),
            context="baseline",
            prefix="Baseline I/O error:",
        )
    )
    assert "Baseline I/O error:" in exit5_text
    assert "not found" in exit5_text
    assert "ExitCode 5 (INFRA_ERROR)" in exit5_text


def test_cli_diff_five_layer_cards_isolation_and_multi_layer_non_blocking(
    tmp_path: Path,
) -> None:
    desc_a = "Search repository symbols across project files using indexed AST metadata."
    desc_b = "Search repository symbols across project files using indexed AST metadata quickly."
    base = _make_lock(tools=[_ro_tool(nl_desc=desc_a, probe_sha=SHA_D), _mutating_tool()])
    cand_clean = _make_lock(tools=[_ro_tool(nl_desc=desc_a, probe_sha=SHA_D), _mutating_tool()])
    cand_env = _make_lock(
        memory_mb=16384, tools=[_ro_tool(nl_desc=desc_a, probe_sha=SHA_D), _mutating_tool()]
    )
    cand_multi = _make_lock(
        model_id="qwen2.5-coder:72b",
        harness_version="2.0.0",
        memory_mb=16384,
        tools=[_ro_tool(nl_sha=SHA_E, nl_desc=desc_b, probe_sha=SHA_D), _mutating_tool()],
    )

    p_base = tmp_path / "base.lock.yaml"
    p_clean = tmp_path / "clean.lock.yaml"
    p_env = tmp_path / "env.lock.yaml"
    p_multi = tmp_path / "multi.lock.yaml"
    save_lock(base, p_base)
    save_lock(cand_clean, p_clean)
    save_lock(cand_env, p_env)
    save_lock(cand_multi, p_multi)

    # Clean diff -> ExitCode 0, all 5 layers present, no ExitCode 3 panel
    res_clean = runner.invoke(app, ["diff", str(p_base), str(p_clean)], env=WIDE_ENV)
    assert res_clean.exit_code == ExitCode.OK, res_clean.output
    assert "OK (ExitCode 0)" in res_clean.stdout
    for title in ("1. Model", "2. Harness", "3. Tools", "4. Environment", "5. Scorer"):
        assert title in res_clean.stdout
    assert "Golden Probe Status" in res_clean.stdout
    assert "Remediation Guide" not in res_clean.stdout

    # Environment-only diff -> ExitCode 0, Tools OK, Environment CHANGED, --json keeps TOOL_ENV
    res_env = runner.invoke(app, ["diff", str(p_base), str(p_env)], env=WIDE_ENV)
    assert res_env.exit_code == ExitCode.OK
    assert "OK (ExitCode 0)" in res_env.stdout
    assert "0 blocking, 0 warn" in res_env.stdout
    res_env_json = runner.invoke(app, ["diff", str(p_base), str(p_env), "--json"])
    assert res_env_json.exit_code == ExitCode.OK
    env_payload = json.loads(res_env_json.stdout)
    assert set(env_payload.keys()) == EXPECTED_LOCK_DIFF_KEYS
    assert env_payload["changed_axes"] == ["TOOL_ENV"]
    assert env_payload["environment_changed"] is True

    # Multi-layer non-blocking change (Model + Harness + Environment + WARN_NL_COSMETIC)
    cand_warn = cand_multi
    save_lock(cand_warn, p_multi)
    res_multi = runner.invoke(app, ["diff", str(p_base), str(p_multi)], env=WIDE_ENV)
    assert res_multi.exit_code == ExitCode.OK
    assert "WARN_NL_COSMETIC" in res_multi.stdout
    assert "0 blocking, 1 warn" in res_multi.stdout
    assert "Remediation Guide" not in res_multi.stdout


def test_cli_diff_probe_modes_strict_vs_non_strict_and_exit3_panels(tmp_path: Path) -> None:
    base = _make_lock(tools=[_ro_tool("mcp://repo/search", probe_sha=SHA_D)])
    cand_no_probe = _make_lock(
        tools=[_ro_tool("mcp://repo/search", probe_sha=None, probes=[])]
    )
    cand_added_probe = _make_lock(
        tools=[_ro_tool("mcp://repo/search", probe_sha=SHA_D)]
    )
    base_no_probe = _make_lock(
        tools=[_ro_tool("mcp://repo/search", probe_sha=None, probes=[])]
    )
    cand_scorer = _make_lock(
        scorer_sha256=SHA_E,
        tools=[_ro_tool("mcp://repo/search", probe_sha=SHA_D)],
    )
    cand_empty = _make_lock(tools=[])
    base_empty = _make_lock(tools=[])

    p_base = tmp_path / "base.lock.yaml"
    p_no_probe = tmp_path / "no_probe.lock.yaml"
    p_base_no_probe = tmp_path / "base_no_probe.lock.yaml"
    p_added = tmp_path / "added.lock.yaml"
    p_scorer = tmp_path / "scorer.lock.yaml"
    p_empty_a = tmp_path / "empty_a.lock.yaml"
    p_empty_b = tmp_path / "empty_b.lock.yaml"

    for obj, path in (
        (base, p_base),
        (cand_no_probe, p_no_probe),
        (base_no_probe, p_base_no_probe),
        (cand_added_probe, p_added),
        (cand_scorer, p_scorer),
        (base_empty, p_empty_a),
        (cand_empty, p_empty_b),
    ):
        save_lock(obj, path)

    # Probe removed + strict -> ExitCode 3 + ExitCode 3 Remediation Panel on stdout
    res_strict = runner.invoke(app, ["diff", str(p_base), str(p_no_probe)], env=WIDE_ENV)
    assert res_strict.exit_code == ExitCode.CONTRACT_MISMATCH
    assert "CRITICAL_PROBE_REMOVED" in res_strict.stdout
    assert "ExitCode 3 (CONTRACT_MISMATCH) - Remediation Guide" in res_strict.stdout
    assert "--no-strict-probes" in res_strict.stdout

    # Probe removed + --no-strict-probes -> ExitCode 0 + WARN_PROBE_REMOVED, no ExitCode 3 panel
    res_non_strict = runner.invoke(
        app,
        ["diff", str(p_base), str(p_no_probe), "--no-strict-probes"],
        env=WIDE_ENV,
    )
    assert res_non_strict.exit_code == ExitCode.OK
    assert "WARN_PROBE_REMOVED" in res_non_strict.stdout
    assert "ExitCode 3 (CONTRACT_MISMATCH) - Remediation Guide" not in res_non_strict.stdout

    # Probe added -> ExitCode 0 + WARN_PROBE_ADDED
    res_added = runner.invoke(app, ["diff", str(p_base_no_probe), str(p_added)], env=WIDE_ENV)
    assert res_added.exit_code == ExitCode.OK
    assert "WARN_PROBE_ADDED" in res_added.stdout

    # Scorer drift -> ExitCode 3 + SCORER_DRIFT panel mentioning regrade
    res_scorer = runner.invoke(app, ["diff", str(p_base), str(p_scorer)], env=WIDE_ENV)
    assert res_scorer.exit_code == ExitCode.CONTRACT_MISMATCH
    assert "SCORER_DRIFT" in res_scorer.stdout
    assert "harbor job regrade" in res_scorer.stdout

    # Empty tools list diff -> ExitCode 0 without crashing
    res_empty = runner.invoke(app, ["diff", str(p_empty_a), str(p_empty_b)], env=WIDE_ENV)
    assert res_empty.exit_code == ExitCode.OK
    assert "1. Model" in res_empty.stdout
    assert "3. Tools" in res_empty.stdout

    # Verify build_exit3_panel covers all critical tool drift severities
    for sev in (
        ToolDriftSeverity.CRITICAL_WIRE_SCHEMA_DRIFT,
        ToolDriftSeverity.CRITICAL_RETURN_SHAPE_DRIFT,
        ToolDriftSeverity.CRITICAL_TOOL_REMOVED,
    ):
        synthetic_diff = LockDiff(
            baseline_lock_sha256=base.lock_sha256,
            candidate_lock_sha256=base.lock_sha256,
            changed_axes=["TOOL_ENV"],
            tool_contract_diffs=[
                ToolContractDiff(tool_name="mcp://repo/search", severity=sev)
            ],
            recommended_exit_code=int(ExitCode.CONTRACT_MISMATCH),
        )
        panel_text = _render_plain(build_exit3_panel(synthetic_diff, base, base))
        assert str(sev) in panel_text
        assert "keelci lock" in panel_text


def test_cli_lock_renders_golden_probe_table_and_exit2_diagnostics(tmp_path: Path) -> None:
    tools_json = tmp_path / "tools.json"
    tools_json.write_text(
        json.dumps(
            [
                {
                    "name": "mcp://repo/search",
                    "transport": "mcp-stdio",
                    "description": "Search repo symbols.",
                    "annotations": {"readOnlyHint": True, "destructiveHint": False},
                },
                {
                    "name": "mcp://fs/write_file",
                    "transport": "mcp-stdio",
                    "description": "Write file to disk.",
                    "annotations": {"readOnlyHint": False, "destructiveHint": True},
                },
            ]
        ),
        encoding="utf-8",
    )
    probes_yaml = tmp_path / "tool_probes.yaml"
    probes_yaml.write_text(
        """
schema_version: "1.0"
probes:
  "mcp://repo/search":
    - id: smoke
      mode: read_only_sandbox
      invariants:
        - "not_error"
  "mcp://fs/write_file":
    - id: fx_write
      mode: fixture_server
      invariants:
        - "not_error"
""",
        encoding="utf-8",
    )
    fixtures_json = tmp_path / "fixtures.json"
    fixtures_json.write_text(
        json.dumps(
            {
                "mcp://repo/search#smoke": {
                    "isError": False,
                    "structuredContent": {"ok": True},
                },
                "mcp://fs/write_file#fx_write": {
                    "isError": False,
                    "structuredContent": {"ok": True},
                },
            }
        ),
        encoding="utf-8",
    )

    # Validate-only lock (without --probe-fixtures) renders probe status table with validated_only
    out_val = tmp_path / "val.lock.yaml"
    res_val = runner.invoke(
        app,
        [
            "lock",
            "--tools-json",
            str(tools_json),
            "--tool-probes",
            str(probes_yaml),
            "--output",
            str(out_val),
        ],
        env=WIDE_ENV,
    )
    assert res_val.exit_code == ExitCode.OK, res_val.output
    assert "Golden Probe Status" in res_val.stdout
    assert "validated_only" in res_val.stdout
    assert "SAFE (read_only_sandbox)" in res_val.stdout
    assert "SAFE (fixture_server)" in res_val.stdout

    # Executed probe lock (with --probe-fixtures) renders passed + SEALED SHA
    out_exec = tmp_path / "exec.lock.yaml"
    res_exec = runner.invoke(
        app,
        [
            "lock",
            "--tools-json",
            str(tools_json),
            "--tool-probes",
            str(probes_yaml),
            "--probe-fixtures",
            str(fixtures_json),
            "--output",
            str(out_exec),
        ],
        env=WIDE_ENV,
    )
    assert res_exec.exit_code == ExitCode.OK, res_exec.output
    assert "passed" in res_exec.stdout
    assert "SEALED sha256:" in res_exec.stdout

    # Unsafe probe -> ExitCode 2 diagnostic panel on stderr, empty stdout
    unsafe_probes = tmp_path / "unsafe.yaml"
    unsafe_probes.write_text(
        """
schema_version: "1.0"
probes:
  "mcp://fs/write_file":
    - id: danger
      mode: read_only_sandbox
""",
        encoding="utf-8",
    )
    res_unsafe = runner.invoke(
        app,
        [
            "lock",
            "--tools-json",
            str(tools_json),
            "--tool-probes",
            str(unsafe_probes),
            "--output",
            str(tmp_path / "bad.yaml"),
        ],
        env=WIDE_ENV,
    )
    assert res_unsafe.exit_code == ExitCode.USAGE_CONFIG
    assert res_unsafe.stdout == ""
    assert "Traceback" not in res_unsafe.output
    assert "Error:" in res_unsafe.stderr
    assert "ExitCode 2 (USAGE_CONFIG)" in res_unsafe.stderr
    assert "fixture_server" in res_unsafe.stderr

    # Malformed TOML / JSON -> ExitCode 2 diagnostic panel on stderr
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("[environment\nbroken", encoding="utf-8")
    res_toml = runner.invoke(
        app,
        ["lock", "--task-toml", str(bad_toml), "--output", str(tmp_path / "o1.yaml")],
        env=WIDE_ENV,
    )
    assert res_toml.exit_code == ExitCode.USAGE_CONFIG
    assert res_toml.stdout == ""
    assert "Error:" in res_toml.stderr
    assert "Malformed YAML, TOML, or JSON" in res_toml.stderr

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{broken", encoding="utf-8")
    res_json_err = runner.invoke(
        app,
        ["lock", "--tools-json", str(bad_json), "--output", str(tmp_path / "o2.yaml")],
        env=WIDE_ENV,
    )
    assert res_json_err.exit_code == ExitCode.USAGE_CONFIG
    assert res_json_err.stdout == ""
    assert "Error:" in res_json_err.stderr
    assert "Malformed YAML, TOML, or JSON" in res_json_err.stderr


def test_cli_json_purity_under_force_color_and_tamper_diagnostics(tmp_path: Path) -> None:
    base = _make_lock(tools=[_ro_tool("mcp://repo/search", probe_sha=SHA_D)])
    cand_drift = _make_lock(scorer_sha256=SHA_E, tools=[_ro_tool("mcp://repo/search")])
    p_base = tmp_path / "base.lock.yaml"
    p_drift = tmp_path / "drift.lock.yaml"
    save_lock(base, p_base)
    save_lock(cand_drift, p_drift)

    noisy_env = {"FORCE_COLOR": "1", "COLUMNS": "60"}

    # Clean --json under FORCE_COLOR=1
    res_ok = runner.invoke(app, ["diff", str(p_base), str(p_base), "--json"], env=noisy_env)
    assert res_ok.exit_code == ExitCode.OK
    assert res_ok.stderr == ""
    assert "\x1b[" not in res_ok.stdout
    ok_payload = json.loads(res_ok.stdout)
    assert set(ok_payload.keys()) == EXPECTED_LOCK_DIFF_KEYS

    # ExitCode 3 --json under FORCE_COLOR=1 (no Rich panel on stdout)
    res_mismatch = runner.invoke(
        app, ["diff", str(p_base), str(p_drift), "--json"], env=noisy_env
    )
    assert res_mismatch.exit_code == ExitCode.CONTRACT_MISMATCH
    assert res_mismatch.stderr == ""
    assert "\x1b[" not in res_mismatch.stdout
    mismatch_payload = json.loads(res_mismatch.stdout)
    assert set(mismatch_payload.keys()) == EXPECTED_LOCK_DIFF_KEYS
    assert mismatch_payload["recommended_exit_code"] == ExitCode.CONTRACT_MISMATCH

    # Tampered lockfile --json -> ExitCode 2, stdout empty, Lockfile error panel on stderr
    p_tampered = tmp_path / "tampered.lock.yaml"
    p_tampered.write_text(
        p_base.read_text(encoding="utf-8").replace("8192", "4096"),
        encoding="utf-8",
    )
    res_tamper = runner.invoke(
        app, ["diff", str(p_base), str(p_tampered), "--json"], env=WIDE_ENV
    )
    assert res_tamper.exit_code == ExitCode.USAGE_CONFIG
    assert res_tamper.stdout == ""
    assert "Lockfile error:" in res_tamper.stderr
    assert "ExitCode 2 (USAGE_CONFIG)" in res_tamper.stderr
    assert "--no-verify" in res_tamper.stderr

    # Baseline pull ExitCode 2 & ExitCode 5 diagnostic panels preserve required strings
    store_dir = tmp_path / "store"
    res_push = runner.invoke(
        app,
        [
            "baseline",
            "push",
            str(p_base),
            "--tag",
            "v1",
            "--store-dir",
            str(store_dir),
            "--json",
        ],
    )
    assert res_push.exit_code == ExitCode.OK

    res_bad_sha = runner.invoke(
        app,
        [
            "baseline",
            "pull",
            "v1",
            str(tmp_path / "pulled_bad"),
            "--store-dir",
            str(store_dir),
            "--expected-sha256",
            "sha256:" + "0" * 64,
            "--json",
        ],
        env=WIDE_ENV,
    )
    assert res_bad_sha.exit_code == ExitCode.USAGE_CONFIG
    assert res_bad_sha.stdout == ""
    assert "Baseline integrity error:" in res_bad_sha.stderr
    assert "mismatch" in res_bad_sha.stderr.lower()

    res_missing = runner.invoke(
        app,
        [
            "baseline",
            "pull",
            "missing-tag",
            str(tmp_path / "pulled_missing"),
            "--store-dir",
            str(store_dir),
            "--json",
        ],
        env=WIDE_ENV,
    )
    assert res_missing.exit_code == ExitCode.INFRA_ERROR
    assert res_missing.stdout == ""
    assert "Baseline I/O error:" in res_missing.stderr
    assert "not found" in res_missing.stderr.lower()


def test_cli_escapes_rich_markup_in_paths_tags_and_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buf = io.StringIO()
    color_console = Console(
        file=buf,
        width=160,
        soft_wrap=True,
        force_terminal=True,
        color_system="truecolor",
        highlight=False,
    )
    monkeypatch.setattr(cli_main, "console", color_console)
    monkeypatch.setattr(cli_main, "__version__", "0.1.0+[/]_dev")

    res_ver = runner.invoke(app, ["version"])
    assert res_ver.exit_code == ExitCode.OK, res_ver.output
    assert "0.1.0+[/]_dev" in buf.getvalue()

    buf.seek(0)
    buf.truncate(0)

    evil_lock = tmp_path / "out_[bold red]evil.lock.yaml"
    res_lock_evil = runner.invoke(app, ["lock", "-o", str(evil_lock)])
    assert res_lock_evil.exit_code == ExitCode.OK, res_lock_evil.output
    assert evil_lock.exists()
    assert "out_[bold red]evil.lock.yaml" in buf.getvalue()

    buf.seek(0)
    buf.truncate(0)

    slash_lock = tmp_path / "out_[/]_bad.lock.yaml"
    res_lock_slash = runner.invoke(app, ["lock", "-o", str(slash_lock)])
    assert res_lock_slash.exit_code == ExitCode.OK, res_lock_slash.output
    assert slash_lock.exists()
    assert str(slash_lock) in buf.getvalue()

    buf.seek(0)
    buf.truncate(0)

    store_dir = tmp_path / "store"
    bad_tag = "v1_[/]_bad"
    res_push = runner.invoke(
        app,
        ["baseline", "push", str(slash_lock), "--tag", bad_tag, "--store-dir", str(store_dir)],
    )
    assert res_push.exit_code == ExitCode.OK, res_push.output
    assert bad_tag in buf.getvalue()

    buf.seek(0)
    buf.truncate(0)

    dest_dir = tmp_path / "dest_[bold red]_[/]_dir"
    res_pull = runner.invoke(
        app,
        ["baseline", "pull", bad_tag, str(dest_dir), "--store-dir", str(store_dir)],
    )
    assert res_pull.exit_code == ExitCode.OK, res_pull.output
    pull_out = buf.getvalue()
    assert bad_tag in pull_out
    assert str(dest_dir) in pull_out


def test_cli_validation_error_remediation_for_constraints_probes_and_lockfile(
    tmp_path: Path,
) -> None:
    bad_constraints = tmp_path / "constraints.yaml"
    bad_constraints.write_text(
        """
schema_version: "1.0"
rules:
  - id: r1
    tier: HARD_BOUNDARY
    description: Bad regex
    forbidden_arg_regexes:
      sql: "[unclosed"
""",
        encoding="utf-8",
    )
    res_c = runner.invoke(
        app,
        ["lock", "--constraints", str(bad_constraints), "-o", str(tmp_path / "c.lock.yaml")],
        env=WIDE_ENV,
    )
    assert res_c.exit_code == ExitCode.USAGE_CONFIG
    assert res_c.stdout == ""
    assert "Error:" in res_c.stderr
    assert "constraints.yaml" in res_c.stderr
    assert "forbidden_arg_regexes" in res_c.stderr
    assert "Harbor task.toml" not in res_c.stderr

    bad_probes = tmp_path / "tool_probes.yaml"
    bad_probes.write_text(
        """
schema_version: "2.0"
probes: {}
""",
        encoding="utf-8",
    )
    res_p = runner.invoke(
        app,
        ["lock", "--tool-probes", str(bad_probes), "-o", str(tmp_path / "p.lock.yaml")],
        env=WIDE_ENV,
    )
    assert res_p.exit_code == ExitCode.USAGE_CONFIG
    assert res_p.stdout == ""
    assert "Error:" in res_p.stderr
    assert "tool_probes.yaml" in res_p.stderr
    assert "schema_version" in res_p.stderr
    assert "Harbor task.toml" not in res_p.stderr

    valid_lock = tmp_path / "valid.lock.yaml"
    save_lock(_make_lock(), valid_lock)
    bad_lock = tmp_path / "bad_schema.lock.yaml"
    bad_lock.write_text('schema_version: "9.9"\n', encoding="utf-8")
    res_d = runner.invoke(
        app,
        ["diff", str(valid_lock), str(bad_lock)],
        env=WIDE_ENV,
    )
    assert res_d.exit_code == ExitCode.USAGE_CONFIG
    assert res_d.stdout == ""
    assert "Lockfile error:" in res_d.stderr
    assert "harness.lock.yaml" in res_d.stderr
    assert "Harbor task.toml" not in res_d.stderr


def test_narrow_terminal_preserves_tool_and_probe_id_columns_and_scorer_wording() -> None:
    ro = _ro_tool(
        "mcp://repo/read_db",
        probe_sha=SHA_D,
        probes=[
            ToolProbeSpec(id="smoke_1", mode="read_only_sandbox"),
            ToolProbeSpec(id="fx_1", mode="fixture_server"),
        ],
    )
    ro_cand = _ro_tool(
        "mcp://repo/read_db",
        probe_sha=SHA_E,
        probes=[
            ToolProbeSpec(id="smoke_1", mode="read_only_sandbox"),
            ToolProbeSpec(id="fx_1", mode="fixture_server"),
        ],
    )
    base = _make_lock(tools=[ro])
    cand = _make_lock(scorer_sha256=SHA_E, tools=[ro_cand])
    diff = diff_locks(base, cand)

    contract_tbl = build_tool_contract_table(
        [
            ToolContractDiff(
                tool_name="mcp://repo/read_db",
                wire_schema_changed=True,
                nl_desc_changed=True,
                golden_probe_changed=True,
                nl_diff=NLContractDiff(
                    changed=True,
                    severity=ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT,
                    critical_token_diffs=["-unit_or_tz:utc", "+unit_or_tz:local"],
                    token_jaccard=0.5,
                ),
                severity=ToolDriftSeverity.CRITICAL_RETURN_SHAPE_DRIFT,
            )
        ]
    )
    diff_probe_tbl = build_diff_probe_table(base, cand, diff)
    lock_probe_tbl = build_lock_probe_table(
        [ro],
        [
            ToolProbeReport(
                tool_name="mcp://repo/read_db",
                golden_probe_sha256=None,
                status="failed",
                records=[
                    ProbeExecutionRecord(
                        tool_name="mcp://repo/read_db",
                        probe_id="smoke_1",
                        mode="read_only_sandbox",
                        golden_probe_sha256=None,
                        status="failed",
                        invariants_checked=["not_error"],
                        detail="invariant mismatch",
                    )
                ],
            )
        ],
    )

    for width in (60, 80):
        for tbl in (contract_tbl, diff_probe_tbl, lock_probe_tbl):
            for legacy_windows in (False, True):
                buf = io.StringIO()
                con = Console(
                    file=buf,
                    width=width,
                    no_color=True,
                    highlight=False,
                    legacy_windows=legacy_windows,
                )
                con.print(tbl)
                rendered = buf.getvalue()
                lines = rendered.splitlines()
                assert "││" not in rendered
                assert "┃┃" not in rendered
                assert lines[1].endswith(("┐", "┓"))
                assert len(lines[1]) == width
                data_rows = [
                    line.split("│")[1:-1]
                    for line in lines
                    if line.startswith("│")
                ]
                col0_text = "".join(cells[0].strip() for cells in data_rows)
                assert "mcp://repo/read_db" in col0_text
                if tbl is lock_probe_tbl:
                    col1_text = "".join(cells[1].strip() for cells in data_rows)
                    assert "smoke_1" in col1_text
                    col4_text = "".join(cells[4].strip() for cells in data_rows)
                    assert "failed" in col4_text

    # Mixed fixture_server + read_only_sandbox posture in diff probe table
    wide_diff_probe = _render_plain(diff_probe_tbl, width=160)
    wide_rows = [
        line.split("│")[1:-1]
        for line in wide_diff_probe.splitlines()
        if line.startswith("│")
    ]
    safety_gate_text = " ".join(cells[3].strip() for cells in wide_rows if cells[3].strip())
    assert "SAFE (fixture_server + read_only_sandbox)" in safety_gate_text

    # ExitCode 3 SCORER_DRIFT wording avoids shell-variable-like "$0 regrade"
    exit3_text = _render_plain(build_exit3_panel(diff, base, cand), width=160)
    assert "zero-cost regrade (harbor job regrade)" in exit3_text
    assert "$0 regrade" not in exit3_text

    # Synthetic ToolDriftSeverity.NONE is not counted as warn
    none_diff = LockDiff(
        baseline_lock_sha256=base.lock_sha256,
        candidate_lock_sha256=base.lock_sha256,
        changed_axes=[],
        tool_contract_diffs=[
            ToolContractDiff(tool_name="mcp://repo/read_db", severity=ToolDriftSeverity.NONE)
        ],
        recommended_exit_code=int(ExitCode.OK),
    )
    summary_text = _render_plain(build_five_layer_summary(base, base, none_diff), width=160)
    assert "0 blocking, 0 warn" in summary_text


def test_ons_suspicion_meter_distinguishes_hard_boundary_halt_from_threshold_crossed() -> None:
    """HARD_BOUNDARY with E_dual < threshold prints HALTED (HARD_BOUNDARY), not THRESHOLD."""
    from keelci.cli.ui import RadarSnapshot, build_ons_suspicion_meter

    hb_below = RadarSnapshot(
        gate_run_id="gate-hb-below",
        evaluated_tasks=3,
        total_tasks=10,
        e_dual=1.25,
        threshold=20.0,
        hard_boundary_triggered=True,
        violated_rule_ids=["hb-no-root-rm"],
    )
    rendered_hb = _render_plain(build_ons_suspicion_meter(hb_below), width=120)
    assert "HALTED (HARD_BOUNDARY)" in rendered_hb
    assert "THRESHOLD CROSSED" not in rendered_hb

    crossed = RadarSnapshot(
        gate_run_id="gate-crossed",
        evaluated_tasks=8,
        total_tasks=10,
        e_dual=25.0,
        threshold=20.0,
        hard_boundary_triggered=False,
    )
    rendered_crossed = _render_plain(build_ons_suspicion_meter(crossed), width=120)
    assert "THRESHOLD CROSSED" in rendered_crossed
    assert "HALTED (HARD_BOUNDARY)" not in rendered_crossed

    crossed_and_hb = RadarSnapshot(
        gate_run_id="gate-crossed-hb",
        evaluated_tasks=8,
        total_tasks=10,
        e_dual=25.0,
        threshold=20.0,
        hard_boundary_triggered=True,
        violated_rule_ids=["hb-no-root-rm"],
    )
    rendered_both = _render_plain(build_ons_suspicion_meter(crossed_and_hb), width=120)
    assert "THRESHOLD CROSSED" in rendered_both
    assert "HALTED (HARD_BOUNDARY)" not in rendered_both

