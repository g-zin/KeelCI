"""Tier 5 white-box adversarial coverage and regression tests."""

from __future__ import annotations

import asyncio
import http.server
import json
import sys
import threading
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from keelci.cli.main import app
from keelci.cli.ui import (
    build_diff_probe_table,
    build_exit2_panel,
    build_exit3_panel,
    build_lock_probe_table,
)
from keelci.core.atif import (
    ATIFStepMetrics,
    ATIFTrajectory,
    ATIFValidationError,
    DuckDBTrajectoryStore,
    RewardPayload,
    TrialAgentResult,
    VerifierResult,
    load_reward_file,
    load_trial_result,
)
from keelci.core.baseline_store import (
    BaselineIntegrityError,
    BaselineIOError,
    GitHubReleaseBackend,
    HttpRequest,
    HttpResponse,
    LocalDirBackend,
    OCIGHCRBackend,
    UrllibHttpTransport,
)
from keelci.manifest.canonical import (
    CanonicalizationError,
    canonical_json_str,
    strip_schema_prose,
)
from keelci.manifest.lockfile import LockDiff, build_lock_from_harbor, diff_locks
from keelci.manifest.probe_runner import (
    FixtureProbeRunner,
    ProbeConfigError,
    ProbeExecutionError,
    ProbeInvariantError,
    StdioMCPProbeRunner,
    ToolProbeConfig,
    ToolProbeReport,
    aggregate_probe_hashes,
    check_probe_invariants,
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
    ToolContractDiff,
    ToolDriftSeverity,
    compute_golden_probe_hash,
    compute_nl_desc_hash,
    compute_wire_schema_hash,
    diff_nl_descriptions,
    diff_tool_contracts,
    extract_nl_descriptions,
    infer_return_shape_ast,
)
from keelci.protocols import ExitCode

SHA_A = "sha256:" + "a" * 64
SHA_B = "sha256:" + "b" * 64
SHA_C = "sha256:" + "c" * 64


def _make_ro_tool(name: str = "t1", probes: list[ToolProbeSpec] | None = None) -> ToolSpec:
    ann = MCPAnnotations(readOnlyHint=True, destructiveHint=False)
    wire = compute_wire_schema_hash({"type": "object"}, None, ann)
    nl_sha, nl_txt = compute_nl_desc_hash("Read item.")
    return ToolSpec(
        name=name,
        transport="mcp-stdio",
        mcp_annotations=ann,
        contract=ToolContractHashes(wire_schema_sha256=wire, nl_desc_sha256=nl_sha),
        nl_description_snapshot=nl_txt,
        probes=probes or [],
    )


def _make_lock(tools: list[ToolSpec] | None = None) -> HarnessLock:
    return HarnessLock(
        model=ModelSpec(provider="ollama", model_id="qwen"),
        harness=HarnessSpec(name="h1"),
        tools=tools if tools is not None else [],
        environment=EnvironmentSpec(),
        scorer=ScorerSpec(scorer_sha256=SHA_C),
    ).seal()


# ---------------------------------------------------------------------------
# Latent Bug Regressions (BUG-01 .. BUG-05)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("old_desc", "new_desc"),
    [
        ("Timestamps use UTC-8 offset.", "Timestamps use UTC-5 offset."),
        ("Use timeout-100ms limit.", "Use timeout-100s limit."),
        ("Set max_100ms delay.", "Set max_100s delay."),
        ("Protocol api_v1.2 enabled.", "Protocol api_v1.3 enabled."),
        ("Allow retry_10 attempts.", "Allow retry_20 attempts."),
        ("Verify sha-256 digest.", "Verify sha-512 digest."),
    ],
)
def test_tier5_nl_guard_catches_hyphenated_and_underscored_numeric_unit_shifts(
    old_desc: str, new_desc: str
) -> None:
    diff = diff_nl_descriptions(old_desc, new_desc)
    assert diff.changed is True
    assert diff.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT
    assert diff.severity.is_blocking is True
    assert diff.critical_token_diffs != []


def test_tier5_jsonpath_integer_index_scrubbing_parity() -> None:
    ro = MCPAnnotations(readOnlyHint=True, destructiveHint=False)

    # Object array with positive index [0]
    r1 = {"isError": False, "structuredContent": {"items": [{"ts": 100, "id": "a"}]}}
    r2 = {"isError": False, "structuredContent": {"items": [{"ts": "2026-01-01", "id": "a"}]}}
    ast1 = infer_return_shape_ast(r1, volatile_jsonpaths=["$.items[0].ts"])
    assert ast1["shape"] == {"items": {"array_of": [{"id": "str", "ts": "volatile"}]}}
    assert compute_golden_probe_hash(
        r1, annotations=ro, volatile_jsonpaths=["$.items[0].ts"]
    ) == compute_golden_probe_hash(r2, annotations=ro, volatile_jsonpaths=["$.items[0].ts"])

    # Root array $[0].ts, mixed matrix[0][*].ts, and negative index [-1]
    root_a = {"isError": False, "structuredContent": [{"ts": 1, "v": "ok"}]}
    root_b = {"isError": False, "structuredContent": [{"ts": "now", "v": "ok"}]}
    assert compute_golden_probe_hash(
        root_a, annotations=ro, volatile_jsonpaths=["$[0].ts"]
    ) == compute_golden_probe_hash(root_b, annotations=ro, volatile_jsonpaths=["$[0].ts"])

    mat_a = {"isError": False, "structuredContent": {"matrix": [[{"ts": 1, "v": 2}]]}}
    mat_b = {"isError": False, "structuredContent": {"matrix": [[{"ts": "x", "v": 2}]]}}
    assert compute_golden_probe_hash(
        mat_a, annotations=ro, volatile_jsonpaths=["$.matrix[0][*].ts"]
    ) == compute_golden_probe_hash(mat_b, annotations=ro, volatile_jsonpaths=["$.matrix[0][*].ts"])

    neg_a = {"isError": False, "structuredContent": {"items": [{"id": "a", "ts": 1}]}}
    neg_b = {"isError": False, "structuredContent": {"items": [{"id": "a", "ts": "x"}]}}
    assert compute_golden_probe_hash(
        neg_a, annotations=ro, volatile_jsonpaths=["$.items[-1].ts"]
    ) == compute_golden_probe_hash(neg_b, annotations=ro, volatile_jsonpaths=["$.items[-1].ts"])


def test_tier5_oversized_int_rejected_without_overflow_error(tmp_path: Path) -> None:
    huge = 10**400

    with pytest.raises(ValidationError):
        VerifierResult(rewards={"reward": huge})
    with pytest.raises(ValidationError):
        RewardPayload(reward=huge)
    with pytest.raises(ValidationError):
        ATIFStepMetrics(cost_usd=huge)
    with pytest.raises(ValidationError):
        TrialAgentResult(cost_usd=huge)

    # Bool rewards remain valid in VerifierResult per existing contract
    assert VerifierResult(rewards={"reward": True}).rewards == {"reward": True}

    rew_scalar = tmp_path / "rew_scalar.json"
    rew_scalar.write_text(json.dumps(huge), encoding="utf-8")
    with pytest.raises(ATIFValidationError):
        load_reward_file(rew_scalar)

    rew_map = tmp_path / "rew_map.json"
    rew_map.write_text(json.dumps({"reward": huge}), encoding="utf-8")
    with pytest.raises(ATIFValidationError):
        load_reward_file(rew_map)

    res_path = tmp_path / "result.json"
    res_path.write_text(
        json.dumps({"task_name": "t1", "verifier_result": {"rewards": {"reward": huge}}}),
        encoding="utf-8",
    )
    with pytest.raises(ATIFValidationError):
        load_trial_result(res_path)

    # lockfile.py + CLI lock must map oversized TOML numbers to ExitCode.USAGE_CONFIG (2)
    toml_path = tmp_path / "task.toml"
    toml_path.write_text(f"[environment]\ncpus = {huge}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        build_lock_from_harbor(task_toml_path=toml_path)

    cli = CliRunner()
    res = cli.invoke(
        app,
        ["lock", "--task-toml", str(toml_path), "--output", str(tmp_path / "out.lock.yaml")],
    )
    assert res.exit_code == ExitCode.USAGE_CONFIG
    assert res.stdout == ""
    assert "Traceback" not in res.stderr


def test_tier5_probe_invariants_without_spaces_and_runner_timeout_validation() -> None:
    resp = {"isError": False, "structuredContent": {"msg": "a<=b", "tag": "x==y"}}
    check_probe_invariants(resp, ['$.msg=="a<=b"', '$.tag=="x==y"'])

    for bad_timeout in (float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ProbeConfigError):
            StdioMCPProbeRunner([sys.executable, "-V"], timeout_s=bad_timeout)


# ---------------------------------------------------------------------------
# Pure Coverage Hardening (GAP-01 .. GAP-07)
# ---------------------------------------------------------------------------


def test_tier5_canonical_utf16be_order_default_description_and_bytes_rejection() -> None:
    assert canonical_json_str({"\ue000": 1, "\U00010000": 2}) == '{"\U00010000":2,"\ue000":1}'
    with pytest.raises(CanonicalizationError):
        canonical_json_str(b"raw-bytes")

    stripped = strip_schema_prose(
        {
            "type": "object",
            "default_description": "strip me",
            "if": {"properties": {"a": {"type": "string", "title": "strip"}}},
            "then": {"description": "strip me"},
            "else": {"$comment": "strip me"},
        }
    )
    assert "default_description" not in stripped
    assert stripped["if"] == {"properties": {"a": {"type": "string"}}}
    assert stripped["then"] == {}
    assert stripped["else"] == {}


def test_tier5_tool_contract_conditional_nl_raw_ast_and_multi_axis_priority() -> None:
    tool_def = {
        "name": "cond_tool",
        "inputSchema": {
            "type": "object",
            "if": {"description": "Condition branch."},
            "then": {"description": "Then branch."},
            "else": {"description": "Else branch."},
            "contains": {"description": "Contains item."},
            "propertyNames": {"description": "Property name rule."},
            "unevaluatedProperties": {"description": "Unevaluated rule."},
        },
        "outputSchema": {"type": "object", "description": "Output root."},
    }
    extracted = extract_nl_descriptions(tool_def)
    for expected in (
        "inputSchema.if.description:Condition branch.",
        "inputSchema.then.description:Then branch.",
        "inputSchema.else.description:Else branch.",
        "inputSchema.contains.description:Contains item.",
        "inputSchema.propertyNames.description:Property name rule.",
        "inputSchema.unevaluatedProperties.description:Unevaluated rule.",
        "outputSchema.description:Output root.",
    ):
        assert expected in extracted

    raw_ast = infer_return_shape_ast(
        {"isError": False, "custom": {"ts": "1", "n": 2}}, ["$.custom.ts"]
    )
    assert raw_ast["source"] == "raw"
    assert raw_ast["shape"]["custom"] == {"n": "int", "ts": "volatile"}

    base_empty = ToolSpec(
        name="t",
        transport="mcp-stdio",
        contract=ToolContractHashes(wire_schema_sha256=SHA_A, nl_desc_sha256=SHA_A),
        nl_description_snapshot="",
    )
    cand_empty = ToolSpec(
        name="t",
        transport="mcp-stdio",
        contract=ToolContractHashes(wire_schema_sha256=SHA_A, nl_desc_sha256=SHA_B),
        nl_description_snapshot="",
    )
    diffs = diff_tool_contracts([base_empty], [cand_empty])
    assert diffs[0].severity == ToolDriftSeverity.WARN_NL_CONTRACT_SHIFT
    assert diffs[0].nl_diff is not None and diffs[0].nl_diff.token_jaccard == 0.0

    cand_wire = ToolSpec(
        name="t",
        transport="mcp-stdio",
        contract=ToolContractHashes(
            wire_schema_sha256=SHA_B, nl_desc_sha256=SHA_B, golden_probe_sha256=SHA_C
        ),
        nl_description_snapshot="Changed",
    )
    base_wire = ToolSpec(
        name="t",
        transport="mcp-stdio",
        contract=ToolContractHashes(
            wire_schema_sha256=SHA_A, nl_desc_sha256=SHA_A, golden_probe_sha256=SHA_A
        ),
        nl_description_snapshot="Original",
    )
    assert diff_tool_contracts([base_wire], [cand_wire])[0].severity == (
        ToolDriftSeverity.CRITICAL_WIRE_SCHEMA_DRIFT
    )


def test_tier5_stdio_mcp_probe_runner_error_branches_and_mapping_commands(tmp_path: Path) -> None:
    bad_cmds: tuple[object, ...] = ("echo", [], {"t1": []}, {"t1": "echo"})
    for bad_cmd in bad_cmds:
        with pytest.raises(ProbeConfigError):
            StdioMCPProbeRunner(bad_cmd)  # type: ignore[arg-type]
    for bad_timeout in (0.0, -1.0):
        with pytest.raises(ProbeConfigError):
            StdioMCPProbeRunner([sys.executable, "-V"], timeout_s=bad_timeout)

    tool = _make_ro_tool("tool_a", [ToolProbeSpec(id="p1", mode="read_only_sandbox")])
    unmapped_runner = StdioMCPProbeRunner({"other_tool": [sys.executable, "-V"]})
    with pytest.raises(ProbeExecutionError, match="No stdio command configured"):
        asyncio.run(unmapped_runner.call_tool(tool, tool.probes[0]))

    missing_exe_runner = StdioMCPProbeRunner([str(tmp_path / "no_such_binary_xyz")])
    with pytest.raises(ProbeExecutionError, match="Failed to start stdio MCP server"):
        asyncio.run(missing_exe_runner.call_tool(tool, tool.probes[0]))

    eof_runner = StdioMCPProbeRunner(
        [sys.executable, "-c", "import sys; sys.stderr.write('boom_err'); sys.exit(1)"]
    )
    with pytest.raises(ProbeExecutionError, match="boom_err"):
        asyncio.run(eof_runner.call_tool(tool, tool.probes[0]))

    bad_json_runner = StdioMCPProbeRunner(
        [sys.executable, "-c", "import sys; sys.stdin.readline(); print('not-json', flush=True)"]
    )
    with pytest.raises(ProbeExecutionError, match="Invalid JSON-RPC line"):
        asyncio.run(bad_json_runner.call_tool(tool, tool.probes[0]))

    non_obj_runner = StdioMCPProbeRunner(
        [sys.executable, "-c", "import sys; sys.stdin.readline(); print('[1, 2]', flush=True)"]
    )
    with pytest.raises(ProbeExecutionError, match="Expected JSON-RPC object"):
        asyncio.run(non_obj_runner.call_tool(tool, tool.probes[0]))

    init_err_runner = StdioMCPProbeRunner(
        [
            sys.executable,
            "-c",
            (
                "import json,sys; sys.stdin.readline(); "
                "print(json.dumps({'jsonrpc':'2.0','id':1,'error':{'code':-1}}), flush=True)"
            ),
        ]
    )
    with pytest.raises(ProbeExecutionError, match="MCP initialize failed"):
        asyncio.run(init_err_runner.call_tool(tool, tool.probes[0]))

    notif_and_bad_res = (
        "import json, os, sys\n"
        "for line in sys.stdin:\n"
        "    if not line.strip(): continue\n"
        "    m = json.loads(line)\n"
        "    if m.get('method') == 'initialize':\n"
        "        notif = {'jsonrpc':'2.0','method':'notifications/progress'}\n"
        "        print(json.dumps(notif), flush=True)\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':1,'result':{}}), flush=True)\n"
        "    elif m.get('method') == 'tools/call':\n"
        "        assert os.environ.get('KEELCI_PROBE_ENV') == 'ok'\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':2,'result':['bad']}), flush=True)\n"
    )
    mapped_runner = StdioMCPProbeRunner(
        {"tool_a": [sys.executable, "-c", notif_and_bad_res]},
        env={"KEELCI_PROBE_ENV": "ok"},
    )
    with pytest.raises(ProbeExecutionError, match="must be a mapping"):
        asyncio.run(mapped_runner.call_tool(tool, tool.probes[0]))


def test_tier5_fixture_runner_invariants_and_aggregation_edge_cases(tmp_path: Path) -> None:
    with pytest.raises(ProbeConfigError):
        FixtureProbeRunner(responses={"t1": "bad"})  # type: ignore[dict-item]

    bad_responder = FixtureProbeRunner(
        responder=lambda _t, _p: ["bad"]  # type: ignore[arg-type,return-value]
    )
    tool = _make_ro_tool("t1", [ToolProbeSpec(id="p1", mode="fixture_server")])
    with pytest.raises(ProbeExecutionError, match="expected Mapping"):
        asyncio.run(bad_responder.call_tool(tool, tool.probes[0]))

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text('"": {"ok": true}\n', encoding="utf-8")
    with pytest.raises(ProbeConfigError, match="non-empty strings"):
        FixtureProbeRunner.from_file(bad_yaml)

    resp = {
        "isError": False,
        "structuredContent": {
            "ok": True,
            "items": [{"name": "alpha"}, {"name": "zeta"}],
            "tag": "v1",
            "count": 5,
        },
    }
    check_probe_invariants(
        resp,
        [
            '$.items[-1].name == "zeta"',
            '$.items[*].name != "omega"',
            '$.tag < "v2"',
        ],
    )
    check_probe_invariants({"isError": False, "structuredContent": True}, ["$ == true", "ok"])
    check_probe_invariants(
        {
            "isError": False,
            "content": [
                {"type": "text", "text": '{"ok": true}'},
                {"type": "text", "text": "plain"},
            ],
        },
        ["$[0].ok == true"],
    )

    for bad_inv in (
        "$.ok > false",
        "len($.count) > 0",
        '$.count contains "1"',
        "has:$.missing",
        "exists:$.items[99]",
    ):
        with pytest.raises(ProbeInvariantError):
            check_probe_invariants(resp, [bad_inv])

    with pytest.raises(ProbeConfigError, match="Duplicate probe id"):
        aggregate_probe_hashes([("p1", SHA_A), ("p1", SHA_B)])
    with pytest.raises(ProbeConfigError, match="Invalid probe digest"):
        aggregate_probe_hashes([("p1", "not-a-sha")])


def test_tier5_lockfile_endpoint_sanitization_and_build_lock_options(tmp_path: Path) -> None:
    job_ipv6 = tmp_path / "job_ipv6.json"
    job_ipv6.write_text(
        json.dumps(
            {
                "agents": [
                    {
                        "name": "t2",
                        "model_name": "openai/gpt-4o",
                        "base_url": "http://user:pass@[::1]:8080/v1?k=v",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    lock = build_lock_from_harbor(job_config_path=job_ipv6)
    assert lock.model.provider == "openai"
    assert lock.model.model_id == "gpt-4o"
    assert lock.model.endpoint_fingerprint == "http://[::1]:8080/v1"

    bad_port_job = tmp_path / "bad_port_job.json"
    bad_port_job.write_text(
        json.dumps(
            {"agents": [{"model_name": "openai/gpt-4o", "base_url": "http://localhost:bad/v1"}]}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        build_lock_from_harbor(job_config_path=bad_port_job)

    probes_yaml = tmp_path / "probes.yaml"
    probes_yaml.write_text('schema_version: "1.0"\nprobes: {}\n', encoding="utf-8")
    with pytest.raises(ProbeConfigError, match="not both"):
        build_lock_from_harbor(
            tool_probes_path=probes_yaml,
            tool_probes=ToolProbeConfig(),
        )


def test_tier5_atif_fallback_aggregations_and_strict_metadata_errors(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "step_fallback"
    trial_dir = job_dir / "t1"
    (trial_dir / "agent").mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "id": "tr-step-fb",
                "task_name": "task-fb",
                "exception_info": {"exception_type": "JobCancelledError"},
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "agent" / "trajectory.json").write_text(
        json.dumps(
            {
                "schema_version": "ATIF-v1.8",
                "session_id": "sess-root",
                "agent": {"name": "a"},
                "steps": [
                    {
                        "step_id": 0,
                        "source": "agent",
                        "tool_calls": [
                            {
                                "tool_call_id": "c1",
                                "function_name": "f",
                                "arguments": '{"bad": NaN}',
                            }
                        ],
                        "metrics": {
                            "prompt_tokens": 100,
                            "completion_tokens": 25,
                            "cost_usd": 0.01,
                        },
                    }
                ],
                "subagent_trajectories": [
                    {
                        "schema_version": "ATIF-v1.8",
                        "agent": {"name": "sub1"},
                        "steps": [
                            {
                                "step_id": 0,
                                "source": "agent",
                                "metrics": {
                                    "prompt_tokens": 50,
                                    "completion_tokens": 10,
                                    "cost_usd": 0.005,
                                },
                            }
                        ],
                        "subagent_trajectories": [
                            {
                                "schema_version": "ATIF-v1.8",
                                "agent": {"name": "sub2"},
                                "steps": [],
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with DuckDBTrajectoryStore(":memory:") as store:
        assert store.ingest_job_dir(job_dir, run_id="r-fb") == 1
        trials = store.list_trials("r-fb")
        assert trials[0].status == "cancelled"
        assert trials[0].total_tokens == 185
        assert trials[0].cost_usd == pytest.approx(0.015)
        steps = store.get_trial_steps("tr-step-fb")
        assert steps[1].session_id == "sess-root"
        assert steps[1].trajectory_id == "sess-root:root:subagent:0"

    for idx, content in enumerate(['{"passed": true}', '{"acc": 0.5, "f1": 0.8}']):
        p = tmp_path / f"rew_{idx}.json"
        p.write_text(content, encoding="utf-8")
        with pytest.raises(ATIFValidationError):
            load_reward_file(p)

    with pytest.raises(ValidationError):
        ATIFTrajectory.model_validate(
            {
                "schema_version": "ATIF-v1.8",
                "session_id": "s1",
                "trajectory_id": "   ",
                "agent": {"name": "a"},
                "steps": [],
            }
        )


def test_tier5_baseline_store_edge_paths_and_oci_token_refresh(tmp_path: Path) -> None:
    store = LocalDirBackend(tmp_path / "store")
    lock = _make_lock()
    store.push(lock, "releases/2026/v1")
    pulled = store.pull("releases/2026/v1", tmp_path / "dest_slash")
    assert pulled.tag == "releases/2026/v1"

    with pytest.raises(BaselineIntegrityError):
        store.exists("sha256:bad")
    with pytest.raises(BaselineIntegrityError):
        store.exists("../evil")

    manifest_file = next((tmp_path / "store" / "manifests").glob("*.json"))
    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    lock_hex = manifest_data["lock_file_sha256"].split(":", 1)[1]
    (tmp_path / "store" / "blobs" / "sha256" / lock_hex).write_bytes(b"corrupted")
    with pytest.raises(BaselineIntegrityError, match="Corrupted CAS blob"):
        store.push(lock, "releases/2026/v2")

    gh = GitHubReleaseBackend("octo/repo", transport=lambda _r: HttpResponse(status_code=404))
    with pytest.raises(BaselineIntegrityError):
        gh.exists("sha256:" + "a" * 64)

    gh_ftp = GitHubReleaseBackend(
        "octo/repo",
        transport=lambda _r: HttpResponse(
            status_code=302, headers={"Location": "ftp://evil.example.com/x"}
        ),
    )
    with pytest.raises(BaselineIOError, match="Unsupported redirect scheme"):
        gh_ftp.exists("v1")

    auth_calls = 0
    active_token = ""

    def _oci_refresh_transport(req: HttpRequest) -> HttpResponse:
        nonlocal auth_calls, active_token
        if req.url.startswith("https://ghcr.io/token"):
            auth_calls += 1
            active_token = f"tok_{auth_calls}"
            return HttpResponse(status_code=200, body=json.dumps({"token": active_token}).encode())
        if active_token and req.headers.get("Authorization") == f"Bearer {active_token}":
            return HttpResponse(status_code=404)
        return HttpResponse(
            status_code=401,
            headers={"WWW-Authenticate": 'Bearer realm="https://ghcr.io/token",service="ghcr.io"'},
        )

    oci = OCIGHCRBackend("octo/repo", token="pat", transport=_oci_refresh_transport)
    assert oci.exists("v1") is False
    assert auth_calls == 1
    active_token = "invalidated_on_server"
    assert oci.exists("v2") is False
    assert auth_calls == 2


def test_tier5_cli_baseline_error_options_and_ui_edge_renders(tmp_path: Path) -> None:
    cli = CliRunner()
    x_yaml = str(tmp_path / "x.yaml")
    for args in (
        ["baseline", "push", x_yaml, "-t", "v1", "-b", "bogus", "--json"],
        ["baseline", "push", x_yaml, "-t", "v1", "-b", "github", "--json"],
        ["baseline", "push", x_yaml, "-t", "v1", "-b", "oci", "--json"],
        ["baseline", "push", x_yaml, "-t", "v1", "--artifact", "badfmt", "--json"],
        [
            "baseline",
            "push",
            x_yaml,
            "-t",
            "v1",
            "--artifact",
            "a=1",
            "--artifact",
            "a=2",
            "--json",
        ],
    ):
        res = cli.invoke(app, args)
        assert res.exit_code == ExitCode.USAGE_CONFIG
        assert res.stdout == ""
        assert res.stderr.strip() != ""

    tool = _make_ro_tool("mcp://[evil]/t")
    lock = _make_lock([tool])
    tbl = build_lock_probe_table(
        [tool],
        [ToolProbeReport(tool_name="mcp://[evil]/t", status="blocked_unsafe", records=[])],
    )
    assert tbl.row_count == 1

    diff = LockDiff(
        baseline_lock_sha256=lock.lock_sha256,
        candidate_lock_sha256=lock.lock_sha256,
        changed_axes=["TOOL_ENV"],
        tool_contract_diffs=[
            ToolContractDiff(
                tool_name="mcp://[evil]/t",
                probe_coverage_changed=True,
                severity=ToolDriftSeverity.CRITICAL_PROBE_REMOVED,
            )
        ],
        recommended_exit_code=int(ExitCode.CONTRACT_MISMATCH),
    )
    diff_tbl = build_diff_probe_table(lock, lock, diff)
    assert diff_tbl.row_count == 1
    p3 = build_exit3_panel(diff, lock, lock)
    assert p3 is not None

    with pytest.raises(ValidationError) as exc_info:
        ToolProbeConfig.model_validate({"schema_version": "2.0"})
    p2 = build_exit2_panel(exc_info.value, context="lock", prefix="Error:")
    assert p2 is not None


# ---------------------------------------------------------------------------
# Iteration 2 Regressions & Coverage Hardening (BUG-06 .. BUG-08 + Gaps)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("old_desc", "new_desc"),
    [
        ("Timestamps use UTC+8 offset.", "Timestamps use UTC-8 offset."),
        ("Timestamps use UTC+08:00 offset.", "Timestamps use UTC-08:00 offset."),
        ("Use GMT+2 timezone.", "Use GMT-2 timezone."),
        ("Delay is x-1.0e-3s.", "Delay is x-1.0e+3s."),
        ("Limit step-1 to step-2.", "Limit step+1 to step+2."),
    ],
)
def test_tier5_nl_guard_catches_signed_timezone_and_sign_inversion_shifts(
    old_desc: str, new_desc: str
) -> None:
    diff = diff_nl_descriptions(old_desc, new_desc)
    assert diff.changed is True
    assert diff.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT
    assert diff.severity.is_blocking is True
    assert diff.critical_token_diffs != []


def test_tier5_stdio_mcp_probe_runner_large_payload_and_call_error() -> None:
    tool = _make_ro_tool("tool_big", [ToolProbeSpec(id="p1", mode="read_only_sandbox")])

    # 1) Valid >64KiB single-line JSON-RPC response must succeed (not hit 64KiB StreamReader limit)
    big_server = (
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    if not line.strip(): continue\n"
        "    m = json.loads(line)\n"
        "    if m.get('method') == 'initialize':\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':m['id'],'result':{}}), flush=True)\n"
        "    elif m.get('method') == 'tools/call':\n"
        "        big = 'x' * 100000\n"
        "        res = {'isError': False, 'structuredContent': {'blob': big}}\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':m['id'],'result':res}), flush=True)\n"
    )
    big_runner = StdioMCPProbeRunner([sys.executable, "-c", big_server], timeout_s=5.0)
    big_res = asyncio.run(big_runner.call_tool(tool, tool.probes[0]))
    assert len(big_res["structuredContent"]["blob"]) == 100_000

    # 2) tools/call JSON-RPC error payload raises ProbeExecutionError
    call_err_server = (
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    if not line.strip(): continue\n"
        "    m = json.loads(line)\n"
        "    if m.get('method') == 'initialize':\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':m['id'],'result':{}}), flush=True)\n"
        "    elif m.get('method') == 'tools/call':\n"
        "        err = {'code': -32000, 'message': 'boom'}\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':m['id'],'error':err}), flush=True)\n"
    )
    err_runner = StdioMCPProbeRunner([sys.executable, "-c", call_err_server], timeout_s=5.0)
    with pytest.raises(ProbeExecutionError, match="tools/call failed"):
        asyncio.run(err_runner.call_tool(tool, tool.probes[0]))


def test_tier5_urllib_transport_respects_follow_redirects_false_and_max_redirects() -> None:
    seen_dest_headers: list[dict[str, str]] = []
    seen_post_bodies: list[bytes] = []

    class _DestHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            seen_post_bodies.append(self.rfile.read(length))
            seen_dest_headers.append({k.lower(): v for k, v in self.headers.items()})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"post-ok")

        def log_message(self, format: str, *args: object) -> None:
            return

    dest_srv = http.server.HTTPServer(("127.0.0.1", 0), _DestHandler)
    dest_port = dest_srv.server_address[1]
    dest_th = threading.Thread(target=dest_srv.serve_forever, daemon=True)
    dest_th.start()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/hop":
                self.send_response(302)
                self.send_header("Location", "/dest")
                self.end_headers()
            elif self.path.startswith("/loop/"):
                n = int(self.path.rsplit("/", 1)[-1])
                self.send_response(302)
                self.send_header("Location", f"/loop/{n + 1}")
                self.end_headers()
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"reached-dest")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(307)
            self.send_header("Location", f"http://127.0.0.1:{dest_port}/target")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        no_redir = UrllibHttpTransport(follow_redirects=False)
        resp = no_redir.send(HttpRequest(method="GET", url=f"http://127.0.0.1:{port}/hop"))
        assert resp.status_code == 302
        assert resp.get_header("Location") == "/dest"

        with_redir = UrllibHttpTransport(follow_redirects=True)
        with pytest.raises(BaselineIOError, match=r"Exceeded maximum redirects \(5\)"):
            with_redir.send(HttpRequest(method="GET", url=f"http://127.0.0.1:{port}/loop/1"))

        post_resp = with_redir.send(
            HttpRequest(
                method="POST",
                url=f"http://127.0.0.1:{port}/redir307",
                headers={"Authorization": "Bearer secret-tok", "Content-Type": "text/plain"},
                body=b"payload-307",
            )
        )
        assert post_resp.status_code == 200
        assert post_resp.body == b"post-ok"
        assert seen_post_bodies == [b"payload-307"]
        assert seen_dest_headers and "authorization" not in seen_dest_headers[0]
    finally:
        srv.shutdown()
        srv.server_close()
        dest_srv.shutdown()
        dest_srv.server_close()


def test_tier5_atif_mismatched_reingest_and_cli_baseline_pull_errors(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "reingest_mismatch"
    trial_dir = job_dir / "t1"
    (trial_dir / "agent").mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps({"id": "same-trial-id", "task_name": "task-1"}),
        encoding="utf-8",
    )
    (trial_dir / "agent" / "trajectory.json").write_text(
        json.dumps(
            {
                "schema_version": "ATIF-v1.8",
                "session_id": "s1",
                "agent": {"name": "a"},
                "steps": [],
            }
        ),
        encoding="utf-8",
    )
    with DuckDBTrajectoryStore(":memory:") as store:
        assert store.ingest_job_dir(job_dir, run_id="run-1") == 1
        with pytest.raises(ATIFValidationError, match="mismatched identity"):
            store.ingest_job_dir(job_dir, run_id="run-2")

    cli = CliRunner()
    for args in (
        ["baseline", "pull", "v1", str(tmp_path / "d1"), "-b", "bogus", "--json"],
        ["baseline", "pull", "v1", str(tmp_path / "d2"), "-b", "github", "--json"],
        ["baseline", "pull", "v1", str(tmp_path / "d3"), "-b", "oci", "--json"],
    ):
        res = cli.invoke(app, args)
        assert res.exit_code == ExitCode.USAGE_CONFIG
        assert res.stdout == ""
        assert res.stderr.strip() != ""


# ---------------------------------------------------------------------------
# Iteration 3 Regressions & Coverage Hardening (BUG-09 .. BUG-11 + Gaps)
# ---------------------------------------------------------------------------


def test_tier5_probe_invariants_resolve_payload_content_key_without_shadowing() -> None:
    sc_resp = {
        "isError": False,
        "structuredContent": {"content": "hello world", "ok": True},
    }
    check_probe_invariants(
        sc_resp,
        [
            "has_content",
            "has:$.content",
            "exists:content",
            '$.content == "hello world"',
            '$.content contains "hello"',
            "len($.content) == 11",
        ],
    )

    text_json_resp = {
        "isError": False,
        "content": [{"type": "text", "text": '{"content": "hello world", "ok": true}'}],
    }
    check_probe_invariants(
        text_json_resp,
        [
            "has:$.content",
            '$.content == "hello world"',
            '$.content[0].type == "text"',
        ],
    )


@pytest.mark.parametrize(
    ("old_desc", "new_desc"),
    [
        ("Requires TLS1.2 protocol.", "Requires TLS1.3 protocol."),
        ("Uses Python3.11 runtime.", "Uses Python3.12 runtime."),
        ("Uses HTTP1.1 endpoint.", "Uses HTTP2.0 endpoint."),
        ("Use foo.1.2 mode.", "Use foo.1.3 mode."),
    ],
)
def test_tier5_nl_guard_catches_dotted_alphanumeric_version_shifts(
    old_desc: str, new_desc: str
) -> None:
    diff = diff_nl_descriptions(old_desc, new_desc)
    assert diff.changed is True
    assert diff.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT
    assert diff.severity.is_blocking is True
    assert diff.critical_token_diffs != []


def test_tier5_diff_locks_detects_mcp_server_cmd_and_transport_changes_and_inline_probe_runner(
    tmp_path: Path,
) -> None:
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    (ws1 / "task.toml").write_text(
        'schema_version = "1.4"\n'
        "[[environment.mcp_servers]]\n"
        'name = "srv"\n'
        'transport = "stdio"\n'
        'command = "python"\n'
        'args = ["-m", "good_mcp"]\n',
        encoding="utf-8",
    )
    (ws2 / "task.toml").write_text(
        'schema_version = "1.4"\n'
        "[[environment.mcp_servers]]\n"
        'name = "srv"\n'
        'transport = "sse"\n'
        'url = "https://mcp.example.com/sse"\n',
        encoding="utf-8",
    )
    lock_a = build_lock_from_harbor(task_toml_path=ws1 / "task.toml")
    lock_b = build_lock_from_harbor(task_toml_path=ws2 / "task.toml")
    assert lock_a.lock_sha256 != lock_b.lock_sha256
    assert lock_a.tools[0].server_cmd_sha256 != lock_b.tools[0].server_cmd_sha256

    diff = diff_locks(lock_a, lock_b)
    assert "TOOL_ENV" in diff.changed_axes
    assert "tools" in diff.field_changes
    assert diff.recommended_exit_code == ExitCode.OK

    # Cover build_lock_from_harbor(..., probe_runner=...) directly
    tools_json = tmp_path / "tools.json"
    tools_json.write_text(
        json.dumps(
            [
                {
                    "name": "ro_tool",
                    "transport": "mcp-stdio",
                    "annotations": {"readOnlyHint": True, "destructiveHint": False},
                    "probes": [{"id": "p1", "mode": "read_only_sandbox"}],
                }
            ]
        ),
        encoding="utf-8",
    )
    sealed = build_lock_from_harbor(
        tools_json_path=tools_json,
        probe_runner=FixtureProbeRunner(
            {"ro_tool#p1": {"isError": False, "structuredContent": {"ok": True}}}
        ),
    )
    assert sealed.tools[0].contract.golden_probe_sha256 is not None
    assert sealed.verify_integrity() is True


