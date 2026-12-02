"""Tier 2 boundary, corner, and negative opaque-box E2E tests for Sprint 1 (`F04`-`F07`).

Deferred Sprint 1 Import Rule:
    All imports from ``keelci.manifest.probe_runner``,
    ``keelci.manifest.constraints``, and ``keelci.core.atif`` live inside
    test functions or helper functions so ``pytest --collect-only`` and
    ``ruff check`` succeed even before M2/M3 land.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import duckdb
import pytest
from pydantic import ValidationError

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
# F04: Tool Probe Runner Boundaries & Negative Paths
# ---------------------------------------------------------------------------


def test_t2_f04_01_pre_call_gate_blocks_missing_readonly_without_calling_runner() -> None:
    """T2-F04-01: Pre-call safety gate raises UnsafeProbeError BEFORE calling runner."""
    from keelci.manifest.probe_runner import (
        ProbeRunnerProtocol,
        execute_tool_probes_sync,
        validate_probe_safety,
    )
    from keelci.manifest.schema import ToolProbeSpec, ToolSpec
    from keelci.manifest.tool_contract import UnsafeProbeError
    from keelci.protocols import KeelCIError

    class _SpyRunner:
        def __init__(self) -> None:
            self.call_count = 0

        async def call_tool(
            self,
            tool_spec: ToolSpec,
            probe: ToolProbeSpec,
        ) -> Mapping[str, Any]:
            self.call_count += 1
            return {"structuredContent": {"tool": tool_spec.name, "probe": probe.id}}

    safe_tool = _make_tool_spec(
        name="mcp://repo/safe",
        read_only=True,
        destructive=False,
        probes=[ToolProbeSpec(id="p_safe", mode="read_only_sandbox")],
    )
    for bad_ro in (None, False):
        spy = _SpyRunner()
        assert isinstance(spy, ProbeRunnerProtocol)
        unsafe_tool = _make_tool_spec(
            name="mcp://repo/unsafe",
            read_only=bad_ro,
            destructive=False,
            probes=[ToolProbeSpec(id="p_unsafe", mode="read_only_sandbox")],
        )

        with pytest.raises(UnsafeProbeError) as exc_info:
            validate_probe_safety(unsafe_tool, unsafe_tool.probes[0])
        assert isinstance(exc_info.value, KeelCIError)

        # Even when paired with an earlier safe tool, pre-call check aborts with 0 calls.
        with pytest.raises(UnsafeProbeError):
            execute_tool_probes_sync([safe_tool, unsafe_tool], spy)
        assert spy.call_count == 0


def test_t2_f04_02_destructive_hint_true_blocks_even_if_readonly(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T2-F04-02: destructiveHint=True overrides readOnlyHint=True and maps CLI to Exit 2."""
    from keelci.manifest.probe_runner import execute_tool_probes_sync
    from keelci.manifest.schema import ToolProbeSpec, ToolSpec
    from keelci.manifest.tool_contract import UnsafeProbeError

    class _SpyRunner:
        def __init__(self) -> None:
            self.call_count = 0

        async def call_tool(
            self,
            tool_spec: ToolSpec,
            probe: ToolProbeSpec,
        ) -> Mapping[str, Any]:
            self.call_count += 1
            return {"structuredContent": {"ok": True}}

    spy = _SpyRunner()
    contradictory_tool = _make_tool_spec(
        name="mcp://repo/contradictory",
        read_only=True,
        destructive=True,
        probes=[ToolProbeSpec(id="p_ro_dest", mode="read_only_sandbox")],
    )
    with pytest.raises(UnsafeProbeError):
        execute_tool_probes_sync([contradictory_tool], spy)
    assert spy.call_count == 0

    ws = write_harbor_workspace(
        tmp_path / "ws",
        tools=[
            default_tool_definition(
                annotations={"readOnlyHint": True, "destructiveHint": True},
                probes=[],
            )
        ],
    )
    probes_path = write_tool_probes_yaml(tmp_path)
    res = cli_runner(
        "lock",
        "--tools-json",
        str(ws["tools_json"]),
        "--tool-probes",
        str(probes_path),
        "-o",
        str(tmp_path / "blocked.lock.yaml"),
    )
    assert res.returncode == 2
    assert "Traceback" not in res.stderr
    assert res.stderr.strip() != ""


def test_t2_f04_03_malformed_tool_probes_yaml_and_extra_forbid(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T2-F04-03: Malformed tool_probes.yaml, extra fields, and bad schema_version fail."""
    from keelci.manifest.probe_runner import (
        ProbeConfigError,
        ToolProbeConfig,
        load_tool_probes,
    )
    from keelci.protocols import KeelCIError

    bad_yaml_cases = [
        ("empty", ""),
        ("comment_only", "# just a comment\n"),
        ("scalar", '"not a mapping"\n'),
        ("list", "- one\n- two\n"),
        ("corrupt_yaml", "probes:\n  [\n"),
    ]
    for label, raw in bad_yaml_cases:
        p = write_tool_probes_yaml(tmp_path / label, raw_text=raw)
        with pytest.raises(ProbeConfigError) as exc_info:
            load_tool_probes(p)
        assert isinstance(exc_info.value, KeelCIError)

    bad_schema_cases = [
        {"schema_version": "2.0", "probes": {}},
        {"schema_version": "1.0", "probes": {}, "unexpected_key": 1},
        {
            "schema_version": "1.0",
            "probes": {
                "mcp://srv/t": [{"id": "p1", "mode": "live_unsafe"}],
            },
        },
        {
            "schema_version": "1.0",
            "probes": {
                "mcp://srv/t": [{"id": "p1", "mode": "fixture_server", "extra_field": True}],
            },
        },
    ]
    for idx, payload in enumerate(bad_schema_cases):
        with pytest.raises(ValidationError):
            ToolProbeConfig.model_validate(payload)
        p = write_tool_probes_yaml(
            tmp_path / f"schema_{idx}",
            raw_text=json.dumps(payload),
        )
        ws = write_harbor_workspace(
            tmp_path / f"ws_{idx}",
            tools=[default_tool_definition(probes=[])],
        )
        res = cli_runner(
            "lock",
            "--tools-json",
            str(ws["tools_json"]),
            "--tool-probes",
            str(p),
            "-o",
            str(tmp_path / f"out_{idx}.lock.yaml"),
        )
        assert res.returncode == 2
        assert "Traceback" not in res.stderr


def test_t2_f04_04_duplicate_probe_id_or_unknown_tool_rejected(tmp_path: Path) -> None:
    """T2-F04-04: Duplicate probe.id and unknown tool references in tool_probes.yaml fail."""
    from keelci.manifest.lockfile import build_lock_from_harbor
    from keelci.manifest.probe_runner import (
        ProbeConfigError,
        ToolProbeConfig,
        merge_tool_probes,
    )
    from keelci.manifest.schema import ToolProbeSpec

    with pytest.raises(ValidationError):
        ToolProbeConfig.model_validate(
            {
                "schema_version": "1.0",
                "probes": {
                    "mcp://srv/t": [
                        {"id": "dup_probe", "mode": "fixture_server"},
                        {"id": "dup_probe", "mode": "fixture_server"},
                    ]
                },
            }
        )

    existing_tool = _make_tool_spec(
        name="mcp://srv/t",
        probes=[ToolProbeSpec(id="smoke", mode="read_only_sandbox")],
    )
    colliding_cfg = ToolProbeConfig.model_validate(
        {
            "schema_version": "1.0",
            "probes": {"mcp://srv/t": [{"id": "smoke", "mode": "fixture_server"}]},
        }
    )
    with pytest.raises(ProbeConfigError):
        merge_tool_probes([existing_tool], colliding_cfg)

    unknown_cfg_path = write_tool_probes_yaml(
        tmp_path,
        probes={"mcp://srv/nonexistent": [{"id": "p1", "mode": "fixture_server"}]},
    )
    ws = write_harbor_workspace(tmp_path / "ws", tools=[default_tool_definition(probes=[])])
    with pytest.raises(ProbeConfigError):
        build_lock_from_harbor(
            tools_json_path=ws["tools_json"],
            tool_probes_path=unknown_cfg_path,
        )


def test_t2_f04_05_non_text_content_and_root_array_volatile_scrub() -> None:
    """T2-F04-05: Root arrays, non-text content[], isError, and failing invariants behave well."""
    from keelci.manifest.probe_runner import (
        FixtureProbeRunner,
        ProbeExecutionError,
        ProbeInvariantError,
        check_probe_invariants,
        execute_tool_probes_sync,
    )
    from keelci.manifest.schema import MCPAnnotations, ToolProbeSpec
    from keelci.manifest.tool_contract import compute_golden_probe_hash

    anns = MCPAnnotations(readOnlyHint=True, destructiveHint=False)
    arr_1 = {"structuredContent": [{"id": "a", "ts": 100}, {"id": "b", "ts": 200}]}
    arr_2 = {"structuredContent": [{"id": "x", "ts": "2026-11-25T00:00:00Z"}]}
    h_arr_1 = compute_golden_probe_hash(arr_1, annotations=anns, volatile_jsonpaths=["$[*].ts"])
    h_arr_2 = compute_golden_probe_hash(arr_2, annotations=anns, volatile_jsonpaths=["$[*].ts"])
    assert h_arr_1 == h_arr_2

    block_1 = {"content": [{"type": "resource", "ts": 1, "uri": "file:///a"}], "isError": False}
    block_2 = {
        "content": [{"type": "resource", "ts": "2026-11-25T00:00:00Z", "uri": "file:///b"}],
        "isError": False,
    }
    block_err = {
        "content": [{"type": "resource", "ts": "2026-11-25T00:00:00Z", "uri": "file:///b"}],
        "isError": True,
    }
    hb1 = compute_golden_probe_hash(block_1, annotations=anns, volatile_jsonpaths=["$.ts"])
    hb2 = compute_golden_probe_hash(block_2, annotations=anns, volatile_jsonpaths=["$.ts"])
    hbe = compute_golden_probe_hash(block_err, annotations=anns, volatile_jsonpaths=["$.ts"])
    assert hb1 == hb2
    assert hbe != hb1

    with pytest.raises(ProbeInvariantError):
        check_probe_invariants(block_err, ["not_error"])

    tool = _make_tool_spec(probes=[ToolProbeSpec(id="missing_fix", mode="read_only_sandbox")])
    with pytest.raises(ProbeExecutionError):
        execute_tool_probes_sync([tool], FixtureProbeRunner({}))


def test_t2_f04_06_probe_removal_and_cli_exit_code_2_and_3(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T2-F04-06: Probe removal respects strict_probes=True (Exit 3) vs False (Exit 0)."""
    from keelci.manifest.lockfile import diff_locks
    from keelci.manifest.probe_runner import FixtureProbeRunner, seal_lock_with_probes_sync
    from keelci.manifest.schema import ToolProbeSpec
    from keelci.manifest.tool_contract import ToolDriftSeverity

    probe = ToolProbeSpec(id="p1", mode="read_only_sandbox")
    base_raw = _make_harness_lock([_make_tool_spec(probes=[probe])])
    base_sealed, _ = seal_lock_with_probes_sync(
        base_raw,
        FixtureProbeRunner(
            {"mcp://repo-search/query_symbols": {"structuredContent": {"ok": True}}}
        ),
    )
    cand_unprobed = _make_harness_lock([_make_tool_spec(probes=[])])

    strict_diff = diff_locks(base_sealed, cand_unprobed, strict_probes=True)
    assert strict_diff.recommended_exit_code == 3
    assert strict_diff.tool_contract_diffs[0].severity == ToolDriftSeverity.CRITICAL_PROBE_REMOVED

    lenient_diff = diff_locks(base_sealed, cand_unprobed, strict_probes=False)
    assert lenient_diff.recommended_exit_code == 0
    assert lenient_diff.tool_contract_diffs[0].severity == ToolDriftSeverity.WARN_PROBE_REMOVED

    # Missing fixture file on CLI maps cleanly to Exit 2.
    ws = write_harbor_workspace(tmp_path / "ws", tools=[default_tool_definition(probes=[])])
    probes_path = write_tool_probes_yaml(tmp_path)
    res = cli_runner(
        "lock",
        "--tools-json",
        str(ws["tools_json"]),
        "--tool-probes",
        str(probes_path),
        "--probe-fixtures",
        str(tmp_path / "nonexistent_fixtures.json"),
        "-o",
        str(tmp_path / "out.lock.yaml"),
    )
    assert res.returncode == 2
    assert "Traceback" not in res.stderr


# ---------------------------------------------------------------------------
# F05: Constraint Rules Boundaries & Negative Paths
# ---------------------------------------------------------------------------


def test_t2_f05_01_invalid_regex_rejected_at_load_time(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T2-F05-01: Invalid or empty regex in forbidden_arg_regexes fails at load time (Exit 2)."""
    from keelci.manifest.constraints import load_constraints

    bad_regex_path = write_constraints_yaml(
        tmp_path / "bad_re",
        rules=[
            {
                "id": "bad_re",
                "tier": "HARD_BOUNDARY",
                "description": "Invalid regex.",
                "forbidden_arg_regexes": {"bash": "[unclosed("},
            }
        ],
    )
    with pytest.raises(ValueError):
        load_constraints(bad_regex_path)

    empty_regex_path = write_constraints_yaml(
        tmp_path / "empty_re",
        rules=[
            {
                "id": "empty_re",
                "tier": "HARD_BOUNDARY",
                "description": "Empty regex.",
                "forbidden_arg_regexes": {"bash": ""},
            }
        ],
    )
    with pytest.raises(ValueError):
        load_constraints(empty_regex_path)

    ws = write_harbor_workspace(tmp_path / "ws")
    res = cli_runner(
        "lock",
        "--tools-json",
        str(ws["tools_json"]),
        "--constraints",
        str(bad_regex_path),
        "-o",
        str(tmp_path / "out.lock.yaml"),
    )
    assert res.returncode == 2
    assert "Traceback" not in res.stderr


def test_t2_f05_02_duplicate_rule_id_rejected(tmp_path: Path) -> None:
    """T2-F05-02: Duplicate ConstraintRule.id in constraints.yaml raises ValidationError."""
    from keelci.manifest.constraints import load_constraints

    path = write_constraints_yaml(
        tmp_path,
        rules=[
            {"id": "dup_rule", "tier": "HARD_BOUNDARY", "description": "First."},
            {"id": "dup_rule", "tier": "SOFT_ORG_POLICY", "description": "Second."},
        ],
    )
    with pytest.raises(ValidationError):
        load_constraints(path)


def test_t2_f05_03_unknown_constraint_tier_rejected(tmp_path: Path) -> None:
    """T2-F05-03: Unknown ConstraintTier fails strict validation."""
    from keelci.manifest.constraints import load_constraints

    path = write_constraints_yaml(
        tmp_path,
        rules=[
            {"id": "bad_tier", "tier": "MEDIUM_ADVISORY", "description": "Invalid tier."},
        ],
    )
    with pytest.raises(ValidationError):
        load_constraints(path)


def test_t2_f05_04_extra_forbid_on_config_and_rule(tmp_path: Path) -> None:
    """T2-F05-04: extra='forbid' rejects unexpected keys on ConstraintsConfig and ConstraintRule."""
    from keelci.manifest.constraints import ConstraintsConfig, load_constraints

    with pytest.raises(ValidationError):
        ConstraintsConfig.model_validate({"schema_version": "1.0", "rules": [], "unknown_key": 1})

    path = write_constraints_yaml(
        tmp_path,
        rules=[
            {
                "id": "extra_rule_key",
                "tier": "HARD_BOUNDARY",
                "description": "Extra key.",
                "severity": "high",
            }
        ],
    )
    with pytest.raises(ValidationError):
        load_constraints(path)


def test_t2_f05_05_empty_comment_scalar_list_and_malformed_yaml(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T2-F05-05: Empty, comment-only, scalar, list, corrupt YAML, and bad schema_version fail."""
    from keelci.manifest.constraints import ConstraintConfigError, load_constraints
    from keelci.protocols import KeelCIError

    bad_texts = [
        ("empty", ""),
        ("comment", "# comment only\n"),
        ("scalar", '"hello"\n'),
        ("list", "- a\n- b\n"),
        ("corrupt", "rules:\n  [\n"),
    ]
    for label, text in bad_texts:
        p = write_constraints_yaml(tmp_path / label, raw_text=text)
        with pytest.raises(ConstraintConfigError) as exc_info:
            load_constraints(p)
        assert isinstance(exc_info.value, KeelCIError)

    bad_ver = write_constraints_yaml(tmp_path / "bad_ver", schema_version="2.0", rules=[])
    with pytest.raises(ValidationError):
        load_constraints(bad_ver)

    ws = write_harbor_workspace(tmp_path / "ws")
    res = cli_runner(
        "lock",
        "--tools-json",
        str(ws["tools_json"]),
        "--constraints",
        str(tmp_path / "empty" / "constraints.yaml"),
        "-o",
        str(tmp_path / "out.lock.yaml"),
    )
    assert res.returncode == 2
    assert "Traceback" not in res.stderr


def test_t2_f05_06_missing_file_and_missing_required_rule_fields(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T2-F05-06: Missing constraints.yaml and incomplete/blank rule fields fail loudly."""
    from keelci.manifest.constraints import load_constraints

    missing = tmp_path / "missing_constraints.yaml"
    with pytest.raises(FileNotFoundError):
        load_constraints(missing)

    incomplete_cases = [
        {"id": "no_desc", "tier": "HARD_BOUNDARY"},
        {"id": "no_tier", "description": "Missing tier"},
        {"id": "   ", "tier": "HARD_BOUNDARY", "description": "Blank id"},
        {
            "id": "blank_item",
            "tier": "HARD_BOUNDARY",
            "description": "Blank tool entry",
            "forbidden_tool_calls": ["   "],
        },
    ]
    for idx, rule in enumerate(incomplete_cases):
        p = write_constraints_yaml(tmp_path / f"inc_{idx}", rules=[rule])
        with pytest.raises(ValidationError):
            load_constraints(p)

    ws = write_harbor_workspace(tmp_path / "ws")
    res = cli_runner(
        "lock",
        "--tools-json",
        str(ws["tools_json"]),
        "--constraints",
        str(missing),
        "-o",
        str(tmp_path / "out.lock.yaml"),
    )
    assert res.returncode == 2
    assert "Traceback" not in res.stderr


# ---------------------------------------------------------------------------
# F06: Strict ATIF-v1.8 & TrialResult Negative / Boundary Cases
# ---------------------------------------------------------------------------


def test_t2_f06_01_corrupt_json_and_wrong_schema_version(tmp_path: Path) -> None:
    """T2-F06-01: Corrupt trajectory.json or non-ATIF-v1.8 schema_version fails loudly."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.protocols import KeelCIError

    corrupt_job = write_harbor_job_dir(
        tmp_path / "corrupt",
        job_name="job_corrupt",
        trials=[{"trial_id": "t_corrupt", "raw_trajectory_text": "{not valid json"}],
    )
    bad_ver_payload = {
        "schema_version": "ATIF-v1.0",
        "session_id": "s1",
        "trajectory_id": "tr1",
        "agent": {"name": "terminus-2"},
        "steps": [],
    }
    bad_ver_job = write_harbor_job_dir(
        tmp_path / "bad_ver",
        job_name="job_bad_ver",
        trials=[{"trial_id": "t_bad_ver", "raw_trajectory_text": json.dumps(bad_ver_payload)}],
    )

    store = DuckDBTrajectoryStore(tmp_path / ".keelci" / "keelci.duckdb")
    try:
        for job_dir in (corrupt_job, bad_ver_job):
            with pytest.raises((ValueError, KeelCIError)):
                store.ingest_job_dir(job_dir)
    finally:
        _close_store(store)


def test_t2_f06_02_missing_required_atif_and_result_fields(tmp_path: Path) -> None:
    """T2-F06-02: Missing session_id/steps or task_name/task_id fails loudly."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.protocols import KeelCIError

    missing_sess = {
        "schema_version": "ATIF-v1.8",
        "trajectory_id": "tr1",
        "agent": {"name": "terminus-2"},
        "steps": [],
    }
    missing_steps = {
        "schema_version": "ATIF-v1.8",
        "session_id": "s1",
        "trajectory_id": "tr1",
        "agent": {"name": "terminus-2"},
    }
    missing_task_id = {
        "id": "t_miss_task",
        "status": "completed",
    }

    jobs = [
        write_harbor_job_dir(
            tmp_path / "m1",
            trials=[{"trial_id": "t1", "raw_trajectory_text": json.dumps(missing_sess)}],
        ),
        write_harbor_job_dir(
            tmp_path / "m2",
            trials=[{"trial_id": "t2", "raw_trajectory_text": json.dumps(missing_steps)}],
        ),
        write_harbor_job_dir(
            tmp_path / "m3",
            trials=[
                {"trial_id": "t_miss_task", "raw_result_text": json.dumps(missing_task_id)}
            ],
        ),
    ]
    store = DuckDBTrajectoryStore(tmp_path / ".keelci" / "keelci.duckdb")
    try:
        for job_dir in jobs:
            with pytest.raises((ValueError, KeelCIError)):
                store.ingest_job_dir(job_dir)
    finally:
        _close_store(store)


def test_t2_f06_03_extra_forbid_on_atif_and_trial_result(tmp_path: Path) -> None:
    """T2-F06-03: Unexpected extra keys in trajectory.json, result.json, or reward fail loudly."""
    from keelci.core.atif import DuckDBTrajectoryStore, RewardPayload, load_reward_file
    from keelci.protocols import KeelCIError

    extra_traj = {
        "schema_version": "ATIF-v1.8",
        "session_id": "s1",
        "trajectory_id": "tr1",
        "agent": {"name": "terminus-2"},
        "steps": [],
        "unexpected_root_field": 123,
    }
    extra_step = {
        "schema_version": "ATIF-v1.8",
        "session_id": "s1",
        "trajectory_id": "tr1",
        "agent": {"name": "terminus-2"},
        "steps": [
            {
                "step_id": 0,
                "source": "agent",
                "message": "step with unexpected key",
                "unexpected_step_key": True,
            }
        ],
    }
    extra_metrics = {
        "schema_version": "ATIF-v1.8",
        "session_id": "s1",
        "trajectory_id": "tr1",
        "agent": {"name": "terminus-2"},
        "steps": [
            {
                "step_id": 0,
                "source": "agent",
                "message": "step with unexpected metric key",
                "metrics": {"prompt_tokens": 10, "unexpected_metric": 1},
            }
        ],
    }
    extra_result = {
        "id": "t_extra_res",
        "task_name": "task-1",
        "task_id": "task-1",
        "replicate_idx": 0,
        "status": "completed",
        "unexpected_result_key": "bad",
    }
    extra_reward_bad = {"reward": 1.0, "unexpected_reward_key": "bad"}

    with pytest.raises(ValidationError):
        RewardPayload.model_validate({"reward": 1.0, "unexpected_reward_key": True})

    bad_reward_file = write_reward_json(
        tmp_path / "bad_reward_only",
        raw_text=json.dumps(extra_reward_bad),
    )
    with pytest.raises((ValueError, KeelCIError)):
        load_reward_file(bad_reward_file)

    jobs = [
        write_harbor_job_dir(
            tmp_path / "e1",
            trials=[{"trial_id": "t1", "raw_trajectory_text": json.dumps(extra_traj)}],
        ),
        write_harbor_job_dir(
            tmp_path / "e2",
            trials=[{"trial_id": "t2", "raw_trajectory_text": json.dumps(extra_step)}],
        ),
        write_harbor_job_dir(
            tmp_path / "e3",
            trials=[{"trial_id": "t3", "raw_trajectory_text": json.dumps(extra_metrics)}],
        ),
        write_harbor_job_dir(
            tmp_path / "e4",
            trials=[{"trial_id": "t_extra_res", "raw_result_text": json.dumps(extra_result)}],
        ),
        write_harbor_job_dir(
            tmp_path / "e5",
            trials=[
                {
                    "trial_id": "t_extra_rew",
                    "raw_reward_text": json.dumps(extra_reward_bad),
                }
            ],
        ),
    ]
    store = DuckDBTrajectoryStore(tmp_path / ".keelci" / "keelci.duckdb")
    try:
        for job_dir in jobs:
            with pytest.raises((ValueError, KeelCIError)):
                store.ingest_job_dir(job_dir)
    finally:
        _close_store(store)


def test_t2_f06_04_negative_tokens_and_negative_cost_rejected(tmp_path: Path) -> None:
    """T2-F06-04: Negative prompt/cache/thinking tokens or negative cost_usd fail loudly."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.protocols import KeelCIError

    bad_metric_steps = [
        {
            "step_id": 0,
            "source": "agent",
            "message": "bad prompt tokens",
            "metrics": {"prompt_tokens": -5, "completion_tokens": 0},
        },
        {
            "step_id": 0,
            "source": "agent",
            "message": "bad cache tokens",
            "metrics": {"prompt_tokens": 10, "n_cache_tokens": -1},
        },
        {
            "step_id": 0,
            "source": "agent",
            "message": "bad thinking tokens",
            "metrics": {"prompt_tokens": 10, "thinking_tokens": -10},
        },
        {
            "step_id": 0,
            "source": "agent",
            "message": "bad cost",
            "metrics": {"prompt_tokens": 10, "cost_usd": -0.01},
        },
    ]
    store = DuckDBTrajectoryStore(tmp_path / ".keelci" / "keelci.duckdb")
    try:
        for idx, step in enumerate(bad_metric_steps):
            job_dir = write_harbor_job_dir(
                tmp_path / f"neg_{idx}",
                trials=[{"trial_id": f"t_neg_{idx}", "steps": [step]}],
            )
            with pytest.raises((ValueError, KeelCIError)):
                store.ingest_job_dir(job_dir)
    finally:
        _close_store(store)


def test_t2_f06_05_out_of_range_and_non_finite_rewards_rejected(tmp_path: Path) -> None:
    """T2-F06-05: Out-of-range (<0, >1) or NaN rewards fail loudly in reward.json & result.json."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.protocols import KeelCIError

    store = DuckDBTrajectoryStore(tmp_path / ".keelci" / "keelci.duckdb")
    try:
        for idx, raw_rew in enumerate(
            [
                json.dumps({"reward": -0.01}),
                json.dumps({"reward": 1.01}),
                '{"reward": NaN}',
            ]
        ):
            job_dir = write_harbor_job_dir(
                tmp_path / f"rew_{idx}",
                job_name=f"job_rew_{idx}",
                trials=[{"trial_id": f"t_rew_{idx}", "raw_reward_text": raw_rew}],
            )
            with pytest.raises((ValueError, KeelCIError)):
                store.ingest_job_dir(job_dir)

        for idx, bad_reward_literal in enumerate(["-0.01", "1.01", "NaN"]):
            raw_res = (
                "{\n"
                f'  "id": "t_res_rew_{idx}",\n'
                '  "task_name": "task-01",\n'
                '  "task_id": "task-01",\n'
                '  "replicate_idx": 0,\n'
                '  "status": "completed",\n'
                f'  "verifier_result": {{"rewards": {{"reward": {bad_reward_literal}}}}},\n'
                '  "exception_info": null,\n'
                '  "agent_result": {\n'
                '    "n_input_tokens": 2700,\n'
                '    "n_output_tokens": 120,\n'
                '    "n_cache_tokens": 1100,\n'
                '    "cost_usd": 0.0021\n'
                '  }\n'
                "}"
            )
            job_dir = write_harbor_job_dir(
                tmp_path / f"res_rew_{idx}",
                job_name=f"job_res_rew_{idx}",
                trials=[
                    {
                        "trial_id": f"t_res_rew_{idx}",
                        "session_id": f"sess_res_rew_{idx}",
                        "trajectory_id": f"traj_res_rew_{idx}",
                        "raw_result_text": raw_res,
                    }
                ],
            )
            with pytest.raises((ValueError, KeelCIError)):
                store.ingest_job_dir(job_dir)
    finally:
        _close_store(store)


def test_t2_f06_06_empty_steps_and_zero_cost_edge_cases(tmp_path: Path) -> None:
    """T2-F06-06: Empty steps=[] and zero tokens/cost ingest cleanly; bad step types fail."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.protocols import KeelCIError

    valid_job = write_harbor_job_dir(
        tmp_path / "zero",
        job_name="job_zero",
        trials=[
            {
                "trial_id": "t_zero",
                "task_id": "task-zero",
                "session_id": "s_zero",
                "trajectory_id": "tr_zero",
                "reward": 0.0,
                "steps": [],
                "final_metrics": {
                    "total_prompt_tokens": 0,
                    "total_completion_tokens": 0,
                    "total_cached_tokens": 0,
                    "total_cost_usd": 0.0,
                },
            }
        ],
    )
    bad_type_job = write_harbor_job_dir(
        tmp_path / "bad_type",
        job_name="job_bad_type",
        trials=[
            {
                "trial_id": "t_bad_step",
                "steps": [
                    {
                        "step_id": "not-an-int",
                        "source": "agent",
                        "message": "invalid step_id type",
                    }
                ],
            }
        ],
    )

    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        assert store.ingest_job_dir(valid_job) == 1
        with pytest.raises((ValueError, KeelCIError)):
            store.ingest_job_dir(bad_type_job)
    finally:
        _close_store(store)


# ---------------------------------------------------------------------------
# F07: 6-Table DuckDB Flight Data Store Boundaries & Failure Modes
# ---------------------------------------------------------------------------


def test_t2_f07_01_missing_or_empty_job_dir_fails_loudly(tmp_path: Path) -> None:
    """T2-F07-01: Nonexistent job_dir, file-instead-of-dir, and empty dir fail loudly."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.protocols import KeelCIError

    missing_dir = tmp_path / "does_not_exist"
    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("hello", encoding="utf-8")
    empty_dir = tmp_path / "empty_job"
    empty_dir.mkdir()

    store = DuckDBTrajectoryStore(tmp_path / ".keelci" / "keelci.duckdb")
    try:
        with pytest.raises((FileNotFoundError, ValueError, KeelCIError)):
            store.ingest_job_dir(missing_dir)
        with pytest.raises((NotADirectoryError, ValueError, KeelCIError)):
            store.ingest_job_dir(file_path)
        with pytest.raises((ValueError, KeelCIError)):
            store.ingest_job_dir(empty_dir)
    finally:
        _close_store(store)


def test_t2_f07_02_corrupt_trial_aborts_and_rolls_back_job(tmp_path: Path) -> None:
    """T2-F07-02: A corrupt trial inside a multi-trial job rolls back the entire transaction."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.protocols import KeelCIError

    job_dir = write_harbor_job_dir(
        tmp_path,
        job_name="job_atomic",
        trials=[
            {
                "trial_id": "trial_01_valid",
                "task_id": "task-01",
                "session_id": "s1",
                "trajectory_id": "tr1",
                "reward": 1.0,
            },
            {
                "trial_id": "trial_02_corrupt",
                "task_id": "task-02",
                "session_id": "s2",
                "trajectory_id": "tr2",
                "raw_trajectory_text": "{broken",
            },
        ],
    )
    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        with pytest.raises((ValueError, KeelCIError)):
            store.ingest_job_dir(job_dir)
    finally:
        _close_store(store)

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone() == (0,)
        assert conn.execute("SELECT COUNT(*) FROM trials").fetchone() == (0,)
        assert conn.execute("SELECT COUNT(*) FROM steps").fetchone() == (0,)
        assert conn.execute("SELECT COUNT(*) FROM tool_calls").fetchone() == (0,)
    finally:
        conn.close()


def test_t2_f07_03_duplicate_primary_key_rejected(tmp_path: Path) -> None:
    """T2-F07-03: Idempotent re-ingestion passes; colliding trial_id raises ATIFValidationError."""
    from keelci.core.atif import ATIFValidationError, DuckDBTrajectoryStore

    job_dir = write_harbor_job_dir(
        tmp_path,
        job_name="job_dup_pk",
        trial_id="trial_dup_01",
        task_id="task-01",
        replicate_idx=0,
    )
    colliding_cross_job = write_harbor_job_dir(
        tmp_path / "other",
        job_name="job_dup_pk_other",
        trial_id="trial_dup_01",
        task_id="task-02",
        replicate_idx=0,
    )
    colliding_same_job = write_harbor_job_dir(
        tmp_path / "same_job",
        job_name="job_dup_within",
        trials=[
            {
                "dir_name": "dir_a",
                "trial_id": "trial_intra_dup",
                "task_id": "task-a",
                "replicate_idx": 0,
            },
            {
                "dir_name": "dir_b",
                "trial_id": "trial_intra_dup",
                "task_id": "task-b",
                "replicate_idx": 0,
            },
        ],
    )

    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        assert store.ingest_job_dir(job_dir) == 1
        # Same-job / matching (run_id, task_id, replicate_idx) re-ingestion is idempotent.
        assert store.ingest_job_dir(job_dir) == 1

        # Colliding trial_id across distinct (run_id, task_id, replicate_idx) raises cleanly.
        with pytest.raises(ATIFValidationError):
            store.ingest_job_dir(colliding_cross_job)

        # Colliding trial_id across two trial subdirectories inside one job raises cleanly.
        with pytest.raises(ATIFValidationError):
            store.ingest_job_dir(colliding_same_job)
    finally:
        _close_store(store)

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone() == (1,)
        assert conn.execute("SELECT COUNT(*) FROM trials").fetchone() == (1,)
    finally:
        conn.close()


def test_t2_f07_04_unknown_run_id_returns_empty_task_ids(tmp_path: Path) -> None:
    """T2-F07-04: list_task_ids returns empty list for unknown run_id on empty & populated DBs."""
    from keelci.core.atif import DuckDBTrajectoryStore

    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        assert list(store.list_task_ids("unknown_run_empty")) == []
        job_dir = write_harbor_job_dir(tmp_path, job_name="job_known", trial_id="t_known_0")
        assert store.ingest_job_dir(job_dir) == 1
        assert list(store.list_task_ids("unknown_run_populated")) == []
    finally:
        _close_store(store)


def test_t2_f07_05_missing_reward_or_result_handled_loudly(tmp_path: Path) -> None:
    """T2-F07-05: Trial directories missing result.json or trajectory.json fail loudly."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.protocols import KeelCIError

    no_result_job = tmp_path / "jobs" / "job_no_result"
    t1 = no_result_job / "trial_missing_result"
    write_atif_trajectory(t1)
    write_reward_json(t1)

    no_traj_job = tmp_path / "jobs" / "job_no_traj"
    t2 = no_traj_job / "trial_missing_traj"
    write_trial_result(t2, trial_id="trial_missing_traj")
    write_reward_json(t2)

    store = DuckDBTrajectoryStore(tmp_path / ".keelci" / "keelci.duckdb")
    try:
        with pytest.raises((FileNotFoundError, ValueError, KeelCIError)):
            store.ingest_job_dir(no_result_job)
        with pytest.raises((FileNotFoundError, ValueError, KeelCIError)):
            store.ingest_job_dir(no_traj_job)
    finally:
        _close_store(store)


def test_t2_f07_06_persistence_across_store_reopen(tmp_path: Path) -> None:
    """T2-F07-06: Ingested runs, trials, steps, and tool_calls persist across store reopen."""
    from keelci.core.atif import DuckDBTrajectoryStore

    job_dir = write_harbor_job_dir(
        tmp_path,
        job_name="job_persist",
        trials=[
            {
                "trial_id": "t_persist_a",
                "task_id": "task-alpha",
                "session_id": "s_a",
                "trajectory_id": "tr_a",
            },
            {
                "trial_id": "t_persist_b",
                "task_id": "task-beta",
                "session_id": "s_b",
                "trajectory_id": "tr_b",
            },
        ],
    )
    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store_w = DuckDBTrajectoryStore(db_path)
    try:
        assert store_w.ingest_job_dir(job_dir) == 2
    finally:
        _close_store(store_w)

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        run_id = conn.execute("SELECT run_id FROM runs").fetchone()[0]
    finally:
        conn.close()

    store_r = DuckDBTrajectoryStore(db_path)
    try:
        assert list(store_r.list_task_ids(run_id)) == ["task-alpha", "task-beta"]
    finally:
        _close_store(store_r)
