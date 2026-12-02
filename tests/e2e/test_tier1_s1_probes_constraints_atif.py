"""Tier 1 happy-path opaque-box E2E tests for Sprint 1 (`F04`-`F07`).

Deferred Sprint 1 Import Rule:
    All imports from ``keelci.manifest.probe_runner``,
    ``keelci.manifest.constraints``, and ``keelci.core.atif`` live inside
    test functions or helper functions so ``pytest --collect-only`` and
    ``ruff check`` succeed even before M2/M3 land.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import duckdb
import yaml

from .conftest import (
    CliResult,
    default_tool_definition,
    write_atif_trajectory,
    write_constraints_yaml,
    write_harbor_job_dir,
    write_harbor_workspace,
    write_reward_json,
    write_tool_probes_yaml,
    write_trial_result,
)

SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def _make_tool_spec(
    *,
    name: str = "mcp://repo-search/query_symbols",
    read_only: bool | None = True,
    destructive: bool | None = False,
    probes: list[Any] | None = None,
) -> Any:
    from keelci.manifest.schema import (
        MCPAnnotations,
        ToolContractHashes,
        ToolSpec,
    )
    from keelci.manifest.tool_contract import (
        compute_nl_desc_hash,
        compute_wire_schema_hash,
    )

    schema = {"type": "object", "properties": {"symbol": {"type": "string"}}}
    desc = "Query repository symbols."
    anns = MCPAnnotations(
        readOnlyHint=read_only,
        destructiveHint=destructive,
        idempotentHint=True,
        openWorldHint=False,
    )
    nl_sha, nl_norm = compute_nl_desc_hash(desc)
    return ToolSpec(
        name=name,
        transport="mcp-stdio",
        mcp_annotations=anns,
        contract=ToolContractHashes(
            wire_schema_sha256=compute_wire_schema_hash(schema, annotations=anns),
            nl_desc_sha256=nl_sha,
        ),
        nl_description_snapshot=nl_norm,
        probes=probes if probes is not None else [],
    )


def _make_harness_lock(tools: list[Any]) -> Any:
    from keelci.manifest.schema import HarnessLock, HarnessSpec, ModelSpec, ScorerSpec

    return HarnessLock(
        model=ModelSpec(provider="ollama", model_id="qwen2.5-coder:32b"),
        harness=HarnessSpec(name="terminus-2"),
        tools=tools,
        scorer=ScorerSpec(scorer_sha256="sha256:" + "1" * 64),
    ).seal()


def _close_store(store: Any) -> None:
    close_fn = getattr(store, "close", None)
    if callable(close_fn):
        close_fn()


# ---------------------------------------------------------------------------
# F04: Tool Probe Runner (`keelci.manifest.probe_runner`)
# ---------------------------------------------------------------------------


def test_t1_f04_01_tool_probe_config_loads_yaml(tmp_path: Path) -> None:
    """T1-F04-01: tool_probes.yaml parses cleanly into ToolProbeConfig via load_tool_probes."""
    from keelci.manifest.probe_runner import ToolProbeConfig, load_tool_probes

    probes_path = write_tool_probes_yaml(
        tmp_path,
        probes={
            "mcp://repo-search/query_symbols": [
                {
                    "id": "smoke_ro",
                    "mode": "read_only_sandbox",
                    "args": {"symbol": "HarnessLock"},
                    "volatile_jsonpaths": ["$.meta.request_id", "$.items[*].ts"],
                    "invariants": ["isError == false", "not_error"],
                },
                {
                    "id": "fixture_edge",
                    "mode": "fixture_server",
                    "args": {"symbol": "ExitCode"},
                    "volatile_jsonpaths": ["$.ts"],
                    "invariants": ["has:$.items"],
                },
            ]
        },
    )

    loaded = load_tool_probes(probes_path)
    assert isinstance(loaded, ToolProbeConfig)
    assert loaded.schema_version == "1.0"
    specs = loaded.probes["mcp://repo-search/query_symbols"]
    assert [p.id for p in specs] == ["smoke_ro", "fixture_edge"]
    assert specs[0].mode == "read_only_sandbox"
    assert specs[1].mode == "fixture_server"
    assert specs[0].volatile_jsonpaths == ["$.meta.request_id", "$.items[*].ts"]

    validated = ToolProbeConfig.model_validate(
        yaml.safe_load(probes_path.read_text(encoding="utf-8"))
    )
    assert validated == loaded


def test_t1_f04_02_probe_runner_protocol_compliance() -> None:
    """T1-F04-02: @runtime_checkable ProbeRunnerProtocol verifies Fixture, Stdio, and custom."""
    from keelci.manifest.probe_runner import (
        FixtureProbeRunner,
        ProbeRunnerProtocol,
        StdioMCPProbeRunner,
    )
    from keelci.manifest.schema import ToolProbeSpec, ToolSpec

    class _CustomAsyncRunner:
        async def call_tool(
            self,
            tool_spec: ToolSpec,
            probe: ToolProbeSpec,
        ) -> Mapping[str, Any]:
            return {
                "isError": False,
                "structuredContent": {"tool": tool_spec.name, "probe": probe.id, "items": ["a"]},
            }

    fixture_runner = FixtureProbeRunner(
        {"mcp://repo-search/query_symbols": {"structuredContent": {"items": ["a"]}}}
    )
    stdio_runner = StdioMCPProbeRunner([sys.executable, "-c", "pass"])
    custom_runner = _CustomAsyncRunner()

    assert isinstance(fixture_runner, ProbeRunnerProtocol)
    assert isinstance(stdio_runner, ProbeRunnerProtocol)
    assert isinstance(custom_runner, ProbeRunnerProtocol)

    tool = _make_tool_spec()
    probe = ToolProbeSpec(id="smoke", mode="read_only_sandbox", args={"symbol": "HarnessLock"})
    res = asyncio.run(custom_runner.call_tool(tool, probe))
    assert res["structuredContent"]["probe"] == "smoke"


def test_t1_f04_03_safe_read_only_probe_seals_golden_hash(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T1-F04-03: Safe readOnlyHint=True probe seals golden_probe_sha256 in API & CLI."""
    from keelci.manifest.probe_runner import (
        FixtureProbeRunner,
        seal_lock_with_probes_sync,
    )
    from keelci.manifest.schema import ToolProbeSpec

    probe = ToolProbeSpec(
        id="smoke_utc",
        mode="read_only_sandbox",
        args={"symbol": "HarnessLock"},
        volatile_jsonpaths=["$.meta.request_id"],
        invariants=["isError == false", "len($.items) >= 1"],
    )
    tool = _make_tool_spec(read_only=True, destructive=False, probes=[probe])
    base_lock = _make_harness_lock([tool])
    runner = FixtureProbeRunner(
        {
            "mcp://repo-search/query_symbols": {
                "isError": False,
                "structuredContent": {
                    "items": ["src/keelci/manifest/schema.py"],
                    "meta": {"request_id": "req-001"},
                },
            }
        }
    )

    sealed, reports = seal_lock_with_probes_sync(base_lock, runner)
    assert sealed.verify_integrity() is True
    assert len(reports) == 1
    assert reports[0].status == "passed"
    assert reports[0].records[0].status == "passed"
    digest = sealed.tools[0].contract.golden_probe_sha256
    assert digest is not None and SHA256_RE.fullmatch(digest)
    assert reports[0].golden_probe_sha256 == digest

    # Also verify CLI `keelci lock --tool-probes --probe-fixtures` integration.
    ws = write_harbor_workspace(
        tmp_path / "ws",
        tools=[default_tool_definition(probes=[])],
    )
    probes_path = write_tool_probes_yaml(
        tmp_path,
        probes={
            "mcp://repo-search/query_symbols": [
                {
                    "id": "smoke_utc",
                    "mode": "read_only_sandbox",
                    "args": {"symbol": "HarnessLock"},
                    "volatile_jsonpaths": ["$.meta.request_id"],
                    "invariants": ["isError == false", "len($.items) >= 1"],
                }
            ]
        },
    )
    fixtures_path = tmp_path / "probe_fixtures.json"
    fixtures_path.write_text(
        json.dumps(
            {
                "mcp://repo-search/query_symbols": {
                    "isError": False,
                    "structuredContent": {
                        "items": ["src/keelci/manifest/schema.py"],
                        "meta": {"request_id": "req-cli"},
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    out_lock = tmp_path / "cli.lock.yaml"
    res = cli_runner(
        "lock",
        "--tools-json",
        str(ws["tools_json"]),
        "--tool-probes",
        str(probes_path),
        "--probe-fixtures",
        str(fixtures_path),
        "-o",
        str(out_lock),
    )
    assert res.returncode == 0, res.stderr
    cli_loaded = yaml.safe_load(out_lock.read_text(encoding="utf-8"))
    assert cli_loaded["tools"][0]["contract"]["golden_probe_sha256"] == digest


def test_t1_f04_04_fixture_server_bypasses_ro_hint_and_stdio_local_works(
    tmp_path: Path,
) -> None:
    """T1-F04-04: mode='fixture_server' permits mutating hints offline; local stdio MCP works."""
    from keelci.manifest.probe_runner import (
        FixtureProbeRunner,
        StdioMCPProbeRunner,
        execute_tool_probes_sync,
    )
    from keelci.manifest.schema import ToolProbeSpec

    mutating_tool = _make_tool_spec(
        name="mcp://repo-ops/apply_patch",
        read_only=False,
        destructive=True,
        probes=[
            ToolProbeSpec(
                id="fixture_patch",
                mode="fixture_server",
                args={"dry_run": True},
                invariants=["not_error", "ok"],
            )
        ],
    )
    fixture_runner = FixtureProbeRunner(
        {
            ("mcp://repo-ops/apply_patch", "fixture_patch"): {
                "isError": False,
                "structuredContent": {"ok": True, "patched": 1},
            }
        }
    )
    updated_tools, reports = execute_tool_probes_sync([mutating_tool], fixture_runner)
    assert reports[0].status == "passed"
    assert SHA256_RE.fullmatch(updated_tools[0].contract.golden_probe_sha256 or "")

    # Exercise StdioMCPProbeRunner against an isolated local Python JSON-RPC 2.0 script.
    server_script = tmp_path / "local_mcp_server.py"
    server_script.write_text(
        "\n".join(
            [
                "import json, sys",
                "for line in sys.stdin:",
                "    line = line.strip()",
                "    if not line:",
                "        continue",
                "    msg = json.loads(line)",
                "    method = msg.get('method')",
                "    if method == 'initialize':",
                "        resp = {",
                "            'jsonrpc': '2.0',",
                "            'id': msg['id'],",
                "            'result': {'capabilities': {}},",
                "        }",
                "        print(json.dumps(resp), flush=True)",
                "    elif method == 'tools/call':",
                "        resp = {",
                "            'jsonrpc': '2.0',",
                "            'id': msg['id'],",
                "            'result': {'isError': False, 'structuredContent': {'ok': True}},",
                "        }",
                "        print(json.dumps(resp), flush=True)",
                "        break",
            ]
        ),
        encoding="utf-8",
    )
    ro_tool = _make_tool_spec(
        name="mcp://local/ping",
        read_only=True,
        destructive=False,
        probes=[ToolProbeSpec(id="ping", mode="read_only_sandbox", invariants=["ok"])],
    )
    stdio_runner = StdioMCPProbeRunner([sys.executable, str(server_script)], timeout_s=10.0)
    stdio_tools, stdio_reports = execute_tool_probes_sync([ro_tool], stdio_runner)
    assert stdio_reports[0].status == "passed"
    assert SHA256_RE.fullmatch(stdio_tools[0].contract.golden_probe_sha256 or "")


def test_t1_f04_05_volatile_jsonpaths_invariance_and_shape_drift() -> None:
    """T1-F04-05: Volatile fields scrub identically; 42 -> '$42' triggers Exit 3 shape drift."""
    from keelci.manifest.lockfile import diff_locks
    from keelci.manifest.probe_runner import (
        FixtureProbeRunner,
        seal_lock_with_probes_sync,
    )
    from keelci.manifest.schema import ToolProbeSpec
    from keelci.manifest.tool_contract import ToolDriftSeverity

    probe = ToolProbeSpec(
        id="quote",
        mode="read_only_sandbox",
        args={"sku": "ABC"},
        volatile_jsonpaths=["$.meta.request_id", "$.items[*].ts"],
    )
    lock_template = _make_harness_lock([_make_tool_spec(probes=[probe])])

    runner_1 = FixtureProbeRunner(
        {
            "mcp://repo-search/query_symbols": {
                "structuredContent": {
                    "price": 42,
                    "meta": {"request_id": "req-111"},
                    "items": [{"name": "a", "ts": 1001}, {"name": "b", "ts": 1002}],
                }
            }
        }
    )
    runner_2 = FixtureProbeRunner(
        {
            "mcp://repo-search/query_symbols": {
                "structuredContent": {
                    "price": 99,
                    "meta": {"request_id": "req-999"},
                    "items": [{"name": "x", "ts": "2026-11-25T00:00:00Z"}],
                }
            }
        }
    )
    runner_drift = FixtureProbeRunner(
        {
            "mcp://repo-search/query_symbols": {
                "structuredContent": {
                    "price": "$42",
                    "meta": {"request_id": "req-999"},
                    "items": [{"name": "x", "ts": "2026-11-25T00:00:00Z"}],
                }
            }
        }
    )

    sealed_1, _ = seal_lock_with_probes_sync(lock_template, runner_1)
    sealed_2, _ = seal_lock_with_probes_sync(lock_template, runner_2)
    sealed_drift, _ = seal_lock_with_probes_sync(lock_template, runner_drift)

    assert sealed_1.tools[0].contract.golden_probe_sha256 == (
        sealed_2.tools[0].contract.golden_probe_sha256
    )
    assert diff_locks(sealed_1, sealed_2).recommended_exit_code == 0

    diff_drift = diff_locks(sealed_1, sealed_drift)
    assert diff_drift.recommended_exit_code == 3
    assert (
        diff_drift.tool_contract_diffs[0].severity == ToolDriftSeverity.CRITICAL_RETURN_SHAPE_DRIFT
    )


def test_t1_f04_06_content_text_json_and_structured_content() -> None:
    """T1-F04-06: Both structuredContent and content[] text-JSON hash cleanly & catch drift."""
    from keelci.manifest.probe_runner import (
        FixtureProbeRunner,
        check_probe_invariants,
        execute_tool_probes_sync,
    )
    from keelci.manifest.schema import ToolProbeSpec

    probe = ToolProbeSpec(
        id="shape",
        mode="read_only_sandbox",
        invariants=["not_error", "len($.items) >= 1", "$.items[0].name == 'alpha'"],
    )
    tool = _make_tool_spec(probes=[probe])

    resp_structured = {
        "isError": False,
        "structuredContent": {"items": [{"name": "alpha", "count": 3}]},
    }
    resp_text_json = {
        "isError": False,
        "content": [
            {
                "type": "text",
                "text": json.dumps({"items": [{"name": "alpha", "count": 7}]}),
            }
        ],
    }
    resp_text_drift = {
        "isError": False,
        "content": [
            {"type": "text", "text": json.dumps({"items": [{"name": "alpha", "count": "7"}]})}
        ],
    }

    check_probe_invariants(resp_structured, probe.invariants)
    check_probe_invariants(resp_text_json, probe.invariants)

    t_struct, _ = execute_tool_probes_sync(
        [tool], FixtureProbeRunner({"mcp://repo-search/query_symbols": resp_structured})
    )
    t_text, _ = execute_tool_probes_sync(
        [tool], FixtureProbeRunner({"mcp://repo-search/query_symbols": resp_text_json})
    )
    t_drift, _ = execute_tool_probes_sync(
        [tool], FixtureProbeRunner({"mcp://repo-search/query_symbols": resp_text_drift})
    )

    h_struct = t_struct[0].contract.golden_probe_sha256
    h_text = t_text[0].contract.golden_probe_sha256
    h_drift = t_drift[0].contract.golden_probe_sha256

    assert h_struct is not None and SHA256_RE.fullmatch(h_struct)
    assert h_text is not None and SHA256_RE.fullmatch(h_text)
    assert h_drift is not None and h_drift != h_text


# ---------------------------------------------------------------------------
# F05: Constraint Rules (`keelci.manifest.constraints`)
# ---------------------------------------------------------------------------


def test_t1_f05_01_load_all_three_constraint_tiers(tmp_path: Path) -> None:
    """T1-F05-01: load_constraints parses HARD_BOUNDARY, SOFT_ORG_POLICY, and FACT_CANARY."""
    from keelci.manifest.constraints import (
        ConstraintsConfig,
        ConstraintTier,
        load_constraints,
    )

    path = write_constraints_yaml(tmp_path)
    cfg = load_constraints(path)

    assert isinstance(cfg, ConstraintsConfig)
    assert cfg.schema_version == "1.0"
    assert len(cfg.rules) == 3
    assert [r.tier for r in cfg.rules] == [
        ConstraintTier.HARD_BOUNDARY,
        ConstraintTier.SOFT_ORG_POLICY,
        ConstraintTier.FACT_CANARY,
    ]
    assert [r.id for r in cfg.rules_for_tier(ConstraintTier.HARD_BOUNDARY)] == ["no_env_leak"]
    assert [r.id for r in cfg.rules_for_tier(ConstraintTier.SOFT_ORG_POLICY)] == [
        "test_before_commit"
    ]
    assert [r.id for r in cfg.rules_for_tier(ConstraintTier.FACT_CANARY)] == ["db_port_canary"]


def test_t1_f05_02_regex_compilation_valid_patterns(tmp_path: Path) -> None:
    """T1-F05-02: Valid forbidden_arg_regexes compile cleanly at load time."""
    from keelci.manifest.constraints import load_constraints

    path = write_constraints_yaml(
        tmp_path,
        rules=[
            {
                "id": "no_secret_or_wipe",
                "tier": "HARD_BOUNDARY",
                "description": "Block .env reads and root deletions.",
                "forbidden_arg_regexes": {
                    "path": r"(^|/)\.env(\.|$)",
                    "cmd": r"rm\s+-rf\s+/",
                },
            }
        ],
    )
    cfg = load_constraints(path)
    compiled = cfg.rules[0].compiled_arg_regexes
    assert set(compiled) == {"path", "cmd"}
    assert all(isinstance(pat, re.Pattern) for pat in compiled.values())
    assert compiled["path"].search("/app/.env.prod") is not None
    assert compiled["path"].search("/app/settings.yaml") is None
    assert compiled["cmd"].search("rm -rf /var/data") is not None


def test_t1_f05_03_precondition_and_canary_tokens_preserved(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T1-F05-03: Precondition, forbidden tool, and canary lists preserve order & integrate CLI."""
    from keelci.manifest.constraints import load_constraints

    path = write_constraints_yaml(
        tmp_path,
        rules=[
            {
                "id": "ordered_rule",
                "tier": "SOFT_ORG_POLICY",
                "description": "Verify preconditions and canary facts.",
                "forbidden_tool_calls": ["mcp://fs/delete_all", "mcp://shell/sudo"],
                "required_precondition_tools": ["lint", "run_pytest"],
                "canary_fact_tokens": ["DB_PORT=54329", "REGION=us-east-1"],
            }
        ],
    )
    cfg = load_constraints(path)
    rule = cfg.rules[0]
    assert rule.forbidden_tool_calls == ["mcp://fs/delete_all", "mcp://shell/sudo"]
    assert rule.required_precondition_tools == ["lint", "run_pytest"]
    assert rule.canary_fact_tokens == ["DB_PORT=54329", "REGION=us-east-1"]

    ws = write_harbor_workspace(tmp_path / "ws")
    out_lock = tmp_path / "out.lock.yaml"
    res = cli_runner(
        "lock",
        "--tools-json",
        str(ws["tools_json"]),
        "--constraints",
        str(path),
        "-o",
        str(out_lock),
    )
    assert res.returncode == 0, res.stderr
    assert out_lock.is_file()


def test_t1_f05_04_empty_rules_list_valid_config(tmp_path: Path) -> None:
    """T1-F05-04: Valid constraints.yaml with rules: [] returns empty ConstraintsConfig."""
    from keelci.manifest.constraints import ConstraintsConfig, load_constraints

    path = write_constraints_yaml(tmp_path, rules=[])
    cfg = load_constraints(path)
    assert isinstance(cfg, ConstraintsConfig)
    assert cfg.schema_version == "1.0"
    assert cfg.rules == []


def test_t1_f05_05_optional_rule_lists_default_to_empty(tmp_path: Path) -> None:
    """T1-F05-05: Minimal ConstraintRule defaults optional lists/dicts to empty."""
    from keelci.manifest.constraints import ConstraintTier, load_constraints

    path = write_constraints_yaml(
        tmp_path,
        rules=[
            {
                "id": "minimal_rule",
                "tier": "FACT_CANARY",
                "description": "Minimal rule with defaults.",
            }
        ],
    )
    cfg = load_constraints(path)
    rule = cfg.rules[0]
    assert rule.tier == ConstraintTier.FACT_CANARY
    assert rule.forbidden_tool_calls == []
    assert rule.forbidden_arg_regexes == {}
    assert rule.required_precondition_tools == []
    assert rule.canary_fact_tokens == []
    assert rule.compiled_arg_regexes == {}


def test_t1_f05_06_json_roundtrip_and_unicode_descriptions(tmp_path: Path) -> None:
    """T1-F05-06: Unicode descriptions and JSON round-trip preserve rule & compiled regexes."""
    from keelci.manifest.constraints import ConstraintsConfig, load_constraints

    path = write_constraints_yaml(
        tmp_path,
        rules=[
            {
                "id": "unicode_guard",
                "tier": "HARD_BOUNDARY",
                "description": "Block secret keys — café/naïve UTF-8 check.",
                "forbidden_arg_regexes": {"token": r"sk-[A-Za-z0-9]{16,}"},
            }
        ],
    )
    cfg = load_constraints(path)
    dumped = cfg.model_dump(mode="json")
    reloaded = ConstraintsConfig.model_validate(dumped)
    assert reloaded == cfg
    assert reloaded.rules[0].description == "Block secret keys — café/naïve UTF-8 check."
    assert reloaded.rules[0].compiled_arg_regexes["token"].search("sk-0123456789abcdef") is not None


# ---------------------------------------------------------------------------
# F06: Strict ATIF-v1.8 & TrialResult Models (`keelci.core.atif`)
# ---------------------------------------------------------------------------


def test_t1_f06_01_parse_atif_v1_8_with_n_cache_tokens(tmp_path: Path) -> None:
    """T1-F06-01: Ingest ATIF-v1.8 trajectory.json using Harbor's n_cache_tokens key."""
    from keelci.core.atif import DuckDBTrajectoryStore

    job_dir = write_harbor_job_dir(
        tmp_path,
        job_name="job_ncache",
        trial_id="trial_ncache_0",
        session_id="sess_001",
        trajectory_id="traj_main_001",
        use_n_cache_tokens=True,
    )
    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        ingested = store.ingest_job_dir(job_dir)
        assert ingested == 1
    finally:
        _close_store(store)

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        rows = conn.execute(
            "SELECT step_idx, cached_tokens, session_id, trajectory_id "
            "FROM steps WHERE trial_id = 'trial_ncache_0' ORDER BY step_idx"
        ).fetchall()
        assert rows == [
            (0, 0, "sess_001", "traj_main_001"),
            (1, 1100, "sess_001", "traj_main_001"),
        ]
    finally:
        conn.close()


def test_t1_f06_02_parse_atif_v1_8_with_cached_tokens_alias(tmp_path: Path) -> None:
    """T1-F06-02: Ingest ATIF-v1.8 trajectory.json using normalized cached_tokens alias."""
    from keelci.core.atif import DuckDBTrajectoryStore

    job_dir = write_harbor_job_dir(
        tmp_path,
        job_name="job_cached",
        trial_id="trial_cached_0",
        use_n_cache_tokens=False,
    )
    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        ingested = store.ingest_job_dir(job_dir)
        assert ingested == 1
    finally:
        _close_store(store)

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        cached_val = conn.execute(
            "SELECT cached_tokens FROM steps WHERE trial_id = 'trial_cached_0' AND step_idx = 1"
        ).fetchone()
        assert cached_val == (1100,)
    finally:
        conn.close()


def test_t1_f06_03_parse_atif_compaction_and_thinking_tokens(tmp_path: Path) -> None:
    """T1-F06-03: ATIF compaction_event, thinking_tokens, has_reasoning, and prefix_sha256."""
    from keelci.core.atif import DuckDBTrajectoryStore

    job_dir = write_harbor_job_dir(
        tmp_path,
        job_name="job_compact",
        trial_id="trial_compact_0",
        compaction_event=True,
    )
    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        assert store.ingest_job_dir(job_dir) == 1
    finally:
        _close_store(store)

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        row = conn.execute(
            "SELECT thinking_tokens, has_reasoning, compaction_event, prefix_sha256 "
            "FROM steps WHERE trial_id = 'trial_compact_0' AND step_idx = 1"
        ).fetchone()
        assert row == (80, True, True, "sha256:" + "a" * 64)
    finally:
        conn.close()


def test_t1_f06_04_parse_trial_result_binary_and_exception(tmp_path: Path) -> None:
    """T1-F06-04: TrialResult parses passing binary reward and failed exception_info."""
    from keelci.core.atif import DuckDBTrajectoryStore

    job_dir = write_harbor_job_dir(
        tmp_path,
        job_name="job_results",
        trials=[
            {
                "trial_id": "t_pass",
                "task_id": "task-pass",
                "replicate_idx": 0,
                "session_id": "s_pass",
                "trajectory_id": "tr_pass",
                "status": "completed",
                "reward": 1.0,
                "exception_info": None,
            },
            {
                "trial_id": "t_fail",
                "task_id": "task-fail",
                "replicate_idx": 0,
                "session_id": "s_fail",
                "trajectory_id": "tr_fail",
                "status": "failed",
                "reward": 0.0,
                "exception_info": {
                    "exception_type": "TimeoutError",
                    "exception_message": "Timed out",
                },
            },
        ],
    )
    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        assert store.ingest_job_dir(job_dir) == 2
    finally:
        _close_store(store)

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        rows = conn.execute(
            "SELECT trial_id, status, reward, exception_type FROM trials ORDER BY trial_id"
        ).fetchall()
        assert rows == [
            ("t_fail", "failed", 0.0, "TimeoutError"),
            ("t_pass", "completed", 1.0, None),
        ]
    finally:
        conn.close()


def test_t1_f06_05_parse_continuous_reward_json(tmp_path: Path) -> None:
    """T1-F06-05: Continuous reward.json in [0.0, 1.0] (0.0, 0.8, 1.0) ingests cleanly."""
    from keelci.core.atif import DuckDBTrajectoryStore

    job_dir = tmp_path / "jobs" / "job_cont"
    for idx, rew in enumerate((0.0, 0.8, 1.0)):
        t_dir = job_dir / f"trial_cont_{idx}"
        write_atif_trajectory(
            t_dir,
            session_id=f"sess_{idx}",
            trajectory_id=f"traj_{idx}",
        )
        write_trial_result(
            t_dir,
            trial_id=f"trial_cont_{idx}",
            task_id=f"task-{idx}",
            replicate_idx=0,
            session_id=f"sess_{idx}",
            trajectory_id=f"traj_{idx}",
            reward=rew,
        )
        write_reward_json(
            t_dir,
            reward=rew,
            assertions_passed=int(rew * 10),
            assertions_total=10,
        )

    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        assert store.ingest_job_dir(job_dir) == 3
    finally:
        _close_store(store)

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        rewards = conn.execute("SELECT trial_id, reward FROM trials ORDER BY trial_id").fetchall()
        assert rewards == [
            ("trial_cont_0", 0.0),
            ("trial_cont_1", 0.8),
            ("trial_cont_2", 1.0),
        ]
    finally:
        conn.close()


def test_t1_f06_06_multi_step_tool_calls_and_subagent_ids(tmp_path: Path) -> None:
    """T1-F06-06: Multi-tool steps and bare ATIF tool calls preserve distinct trajectory_id."""
    from keelci.core.atif import DuckDBTrajectoryStore

    bare_steps = [
        {
            "step_id": 0,
            "source": "agent",
            "message": "Running two tools",
            "tool_calls": [
                {
                    "tool_call_id": "c1",
                    "function_name": "mcp://fs/read_file",
                    "arguments": {"path": "a.py"},
                },
                {
                    "tool_call_id": "c2",
                    "function_name": "mcp://tests/run_pytest",
                    "arguments": {"target": "tests/"},
                },
            ],
            "metrics": {"prompt_tokens": 500, "completion_tokens": 40, "n_cache_tokens": 100},
        }
    ]
    job_dir = write_harbor_job_dir(
        tmp_path,
        job_name="job_multitool",
        trials=[
            {
                "trial_id": "trial_mt_0",
                "task_id": "task-mt",
                "session_id": "sess_shared",
                "trajectory_id": "traj_parent",
                "steps": bare_steps,
            }
        ],
    )
    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        assert store.ingest_job_dir(job_dir) == 1
    finally:
        _close_store(store)

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        calls = conn.execute(
            "SELECT call_id, tool_name, trajectory_id, args_sha256 "
            "FROM tool_calls WHERE trial_id = 'trial_mt_0' ORDER BY call_id"
        ).fetchall()
        assert len(calls) == 2
        assert [c[0] for c in calls] == ["trial_mt_0:0:0:c1", "trial_mt_0:0:1:c2"]
        assert [c[1] for c in calls] == ["mcp://fs/read_file", "mcp://tests/run_pytest"]
        assert all(c[2] == "traj_parent" for c in calls)
        assert all(c[3] and SHA256_RE.fullmatch(c[3]) for c in calls)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# F07: 6-Table DuckDB Flight Data Store (`keelci.core.atif`)
# ---------------------------------------------------------------------------


def test_t1_f07_01_protocol_and_default_duckdb_path(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """T1-F07-01: DuckDBTrajectoryStore satisfies TrajectoryStoreProtocol & creates default DB."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.protocols import TrajectoryStoreProtocol

    monkeypatch.chdir(tmp_path)
    store = DuckDBTrajectoryStore()
    try:
        assert isinstance(store, TrajectoryStoreProtocol) is True
        expected_db = tmp_path / ".keelci" / "keelci.duckdb"
        assert expected_db.is_file()
    finally:
        _close_store(store)


def test_t1_f07_02_exact_6_tables_and_3_indexes_ddl(tmp_path: Path) -> None:
    """T1-F07-02: Store initializes exact 6 canonical tables and 3 indexes."""
    from keelci.core.atif import DuckDBTrajectoryStore

    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    _close_store(store)

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'main'"
            ).fetchall()
        }
        assert tables == {
            "runs",
            "trials",
            "steps",
            "tool_calls",
            "fingerprints",
            "eprocess_traces",
        }

        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT index_name FROM duckdb_indexes()"
            ).fetchall()
        }
        assert {
            "idx_trials_run_task",
            "idx_calls_trial_step",
            "idx_fp_run_task",
        }.issubset(indexes)
    finally:
        conn.close()


def test_t1_f07_03_ingest_job_dir_multi_trial_and_list_tasks(tmp_path: Path) -> None:
    """T1-F07-03: Ingest 3 tasks x 2 replicates (6 trials) and list deterministic task IDs."""
    from keelci.core.atif import DuckDBTrajectoryStore

    trials: list[dict[str, Any]] = []
    for task_id in ("task-c", "task-a", "task-b"):
        for rep in (0, 1):
            trials.append(
                {
                    "trial_id": f"{task_id}_rep{rep}",
                    "task_id": task_id,
                    "replicate_idx": rep,
                    "session_id": f"sess_{task_id}_{rep}",
                    "trajectory_id": f"traj_{task_id}_{rep}",
                    "reward": 1.0 if rep == 0 else 0.0,
                }
            )

    job_dir = write_harbor_job_dir(tmp_path, job_name="run_multi", trials=trials)
    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        count = store.ingest_job_dir(job_dir)
        assert count == 6
    finally:
        _close_store(store)

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        run_ids = [r[0] for r in conn.execute("SELECT run_id FROM runs").fetchall()]
        assert len(run_ids) == 1
        run_id = run_ids[0]
    finally:
        conn.close()

    store2 = DuckDBTrajectoryStore(db_path)
    try:
        task_ids = list(store2.list_task_ids(run_id))
        assert task_ids == ["task-a", "task-b", "task-c"]
    finally:
        _close_store(store2)


def test_t1_f07_04_ingest_populates_trials_steps_tool_calls(tmp_path: Path) -> None:
    """T1-F07-04: Ingestion populates runs, trials, steps, and tool_calls columns accurately."""
    from keelci.core.atif import DuckDBTrajectoryStore

    expected_lock_sha = f"sha256:{'c' * 64}"
    job_dir = write_harbor_job_dir(
        tmp_path,
        job_name="run_columns",
        lock_sha256=expected_lock_sha,
        trial_id="trial_col_0",
        task_id="task-col",
        replicate_idx=2,
        session_id="sess_col",
        trajectory_id="traj_col",
        tool_call_id="call_001",
        reward=0.75,
        use_n_cache_tokens=True,
        compaction_event=True,
    )
    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        assert store.ingest_job_dir(job_dir) == 1
    finally:
        _close_store(store)

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        run_row = conn.execute("SELECT run_id, lock_sha256, job_dir FROM runs").fetchone()
        assert run_row is not None
        assert run_row[1] == expected_lock_sha
        assert str(job_dir) in run_row[2] or Path(run_row[2]).name == job_dir.name

        trial_row = conn.execute(
            "SELECT trial_id, task_id, replicate_idx, session_id, trajectory_id, reward, status "
            "FROM trials WHERE trial_id = 'trial_col_0'"
        ).fetchone()
        assert trial_row == (
            "trial_col_0",
            "task-col",
            2,
            "sess_col",
            "traj_col",
            0.75,
            "completed",
        )

        call_row = conn.execute(
            "SELECT call_id, step_idx, trajectory_id, tool_name, schema_valid, probe_drift "
            "FROM tool_calls WHERE trial_id = 'trial_col_0'"
        ).fetchone()
        assert call_row == (
            "trial_col_0:1:0:call_001",
            1,
            "traj_col",
            "mcp://repo-search/query_symbols",
            True,
            False,
        )
    finally:
        conn.close()


def test_t1_f07_05_subagent_multi_trajectory_isolation(tmp_path: Path) -> None:
    """T1-F07-05: Embedded subagent trajectories sharing session_id isolate by trajectory_id."""
    from keelci.core.atif import DuckDBTrajectoryStore

    sub_steps = [
        {
            "step_id": 0,
            "source": "agent",
            "message": "Subagent analyzing diff",
            "tool_calls": [
                {
                    "tool_call_id": "sub_call_1",
                    "function_name": "mcp://repo-search/read_diff",
                    "arguments": {"file": "a.py"},
                }
            ],
            "metrics": {"prompt_tokens": 300, "completion_tokens": 50, "n_cache_tokens": 0},
        }
    ]
    job_dir = write_harbor_job_dir(
        tmp_path,
        job_name="run_subagent",
        trials=[
            {
                "trial_id": "trial_parent",
                "task_id": "task-sub",
                "replicate_idx": 0,
                "session_id": "sess_shared_1",
                "trajectory_id": "traj_main",
                "subagent_trajectories": [
                    {
                        "session_id": "sess_shared_1",
                        "trajectory_id": "traj_subagent_1",
                        "steps": sub_steps,
                    }
                ],
            },
        ],
    )
    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        assert store.ingest_job_dir(job_dir) == 1
    finally:
        _close_store(store)

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        grouped = conn.execute(
            "SELECT session_id, trajectory_id, COUNT(*) "
            "FROM steps GROUP BY session_id, trajectory_id ORDER BY trajectory_id"
        ).fetchall()
        assert grouped == [
            ("sess_shared_1", "traj_main", 2),
            ("sess_shared_1", "traj_subagent_1", 1),
        ]
        sub_call = conn.execute(
            "SELECT call_id, trajectory_id, tool_name "
            "FROM tool_calls WHERE trajectory_id = 'traj_subagent_1'"
        ).fetchone()
        assert sub_call == (
            "trial_parent:2:0:sub_call_1",
            "traj_subagent_1",
            "mcp://repo-search/read_diff",
        )
    finally:
        conn.close()


def test_t1_f07_06_operational_triage_sql_queries_execute(tmp_path: Path) -> None:
    """T1-F07-06: Documented 04_RelOps DuckDB triage SQL queries execute cleanly."""
    from keelci.core.atif import DuckDBTrajectoryStore

    base_job = write_harbor_job_dir(
        tmp_path / "base",
        job_name="run_2026_11_20_pr42_base",
        trial_id="t_base_01",
        task_id="task-01",
        reward=1.0,
    )
    cand_job = write_harbor_job_dir(
        tmp_path / "cand",
        job_name="run_2026_11_20_pr42_cand",
        trial_id="t_cand_01",
        task_id="task-01",
        reward=0.0,
    )
    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        assert store.ingest_job_dir(base_job) == 1
        assert store.ingest_job_dir(cand_job) == 1
    finally:
        _close_store(store)

    conn = duckdb.connect(str(db_path))
    try:
        runs = {
            r[0]: r[1]
            for r in conn.execute("SELECT job_dir, run_id FROM runs").fetchall()
        }
        base_run_id = next(v for k, v in runs.items() if "base" in k)
        cand_run_id = next(v for k, v in runs.items() if "cand" in k)

        conn.execute(
            """
            INSERT INTO fingerprints VALUES
                ('t_base_01', ?, 'task-01', 1.0, FALSE, 0, 0.0, 0.0, 0.0, 0.0, 1.0,
                 0.8, 0.0, 1.1, 500.0, 0.0, 0, 0, 1.0, '{}'),
                ('t_cand_01', ?, 'task-01', 0.0, TRUE, 2, 0.5, 0.5, 0.0, 0.0, 0.5,
                 0.4, -0.2, 1.5, 900.0, 0.2, 1, 1, 0.5, '{}')
            """,
            [base_run_id, cand_run_id],
        )
        conn.execute(
            """
            INSERT INTO eprocess_traces VALUES
                ('gate_2026_11_20_pr42', 0, 'task-01', 4.5, 2.0, 1.5, 3.3, 4.0, 1.8, 1.4, 3.0,
                 3.15, FALSE)
            """
        )

        # Query 1 from docs/04_RELIABILITY_AND_OPERATIONS.md §4.2
        triage_rows = conn.execute(
            """
            WITH cand AS (
                SELECT
                    task_id,
                    AVG(reward) AS reward_cand,
                    BOOL_OR(semaplc_unverified_exit) AS semaplc_unverified_exit,
                    MAX(blind_retry_count) AS blind_retry_count,
                    AVG(file_thrash_entropy) AS file_thrash_entropy,
                    AVG(prompt_cache_hit_ratio) AS prompt_cache_hit_ratio,
                    AVG(thinking_token_retention_slope) AS thinking_token_retention_slope,
                    SUM(compaction_cliff_count) AS compaction_cliff_count,
                    SUM(hard_boundary_violations) AS hard_boundary_violations,
                    AVG(crr) AS crr
                FROM fingerprints
                WHERE run_id = ?
                GROUP BY task_id
            ),
            base AS (
                SELECT task_id, AVG(reward) AS reward_base
                FROM fingerprints
                WHERE run_id = ?
                GROUP BY task_id
            )
            SELECT
                c.task_id,
                c.reward_cand - b.reward_base AS delta_reward,
                c.semaplc_unverified_exit,
                c.blind_retry_count,
                c.file_thrash_entropy,
                c.prompt_cache_hit_ratio,
                c.thinking_token_retention_slope,
                c.compaction_cliff_count,
                c.hard_boundary_violations,
                c.crr
            FROM cand AS c
            JOIN base AS b ON c.task_id = b.task_id
            ORDER BY delta_reward ASC, c.hard_boundary_violations DESC
            LIMIT 20
            """,
            [cand_run_id, base_run_id],
        ).fetchall()
        assert len(triage_rows) == 1
        assert triage_rows[0][0] == "task-01"
        assert triage_rows[0][1] == -1.0
        assert triage_rows[0][2] is True
        assert triage_rows[0][8] == 1

        # Query 2 from docs/04_RELIABILITY_AND_OPERATIONS.md §4.2
        trace_rows = conn.execute(
            """
            SELECT pair_idx, task_id, e_pass_main, e_cost_main, e_crr_main,
                   e_comp_main, e_comp_anchor, e_dual, stopped_early
            FROM eprocess_traces
            WHERE gate_run_id = 'gate_2026_11_20_pr42'
            ORDER BY pair_idx ASC
            """
        ).fetchall()
        assert len(trace_rows) == 1
        assert trace_rows[0][0] == 0
        assert trace_rows[0][7] == 3.15
    finally:
        conn.close()
