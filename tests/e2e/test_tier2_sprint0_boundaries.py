"""Tier 2 boundary, corner, and negative opaque-box E2E tests for Sprint 0 (`F01`-`F03`)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from .conftest import (
    CliResult,
    default_tool_definition,
    write_harbor_workspace,
    write_job_config,
    write_task_toml,
    write_tools_json,
    write_verifier_dir,
)


def test_t2_f01_01_canonical_json_rejects_non_finite_and_invalid_types() -> None:
    """[S0-Baseline] T2-F01-01: canonical_json_str rejects NaN, +Inf, -Inf, non-str keys, bytes."""
    from keelci.manifest.canonical import CanonicalizationError, canonical_json_str
    from keelci.protocols import KeelCIError

    bad_inputs: list[Any] = [
        {"x": float("nan")},
        {"x": float("inf")},
        {"x": float("-inf")},
        {1: "a"},
        {"a": b"bytes"},
    ]
    for bad in bad_inputs:
        with pytest.raises(CanonicalizationError) as exc_info:
            canonical_json_str(bad)
        assert isinstance(exc_info.value, KeelCIError)
        assert isinstance(exc_info.value, ValueError)


def test_t2_f01_02_strip_schema_prose_rejects_non_string_keys() -> None:
    """[S0-Baseline] T2-F01-02: strip_schema_prose rejects non-string keys in nested keywords."""
    from keelci.manifest.canonical import CanonicalizationError, strip_schema_prose

    bad_schemas: list[Any] = [
        {1: "root"},
        {"properties": {1: {"type": "string"}}},
        {"dependencies": {1: ["a"]}},
        {"dependentRequired": {1: ["a"]}},
        {"default": {1: "bad"}},
        {"const": {1: "bad"}},
    ]
    for bad in bad_schemas:
        with pytest.raises(CanonicalizationError):
            strip_schema_prose(bad)


def test_t2_f01_03_reject_duplicate_tool_name(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[M1-Hardening: A-02] T2-F01-03: Reject duplicate tool.name in tools.json (Exit 2)."""
    from keelci.manifest.lockfile import build_lock_from_harbor

    tools_path = write_tools_json(
        tmp_path,
        tools=[
            default_tool_definition(name="mcp://srv/dup", description="First."),
            default_tool_definition(name="mcp://srv/dup", description="Second."),
        ],
    )
    with pytest.raises(ValueError):
        build_lock_from_harbor(tools_json_path=tools_path)

    res = cli_runner(
        "lock",
        "--tools-json",
        str(tools_path),
        "-o",
        str(tmp_path / "out.lock.yaml"),
    )
    assert res.returncode == 2
    assert "Traceback" not in res.stdout
    assert "Traceback" not in res.stderr


def test_t2_f01_04_reject_duplicate_probe_id_and_control_id(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[M1-Hardening: A-02] T2-F01-04: Reject duplicate probe.id & duplicate control.id."""
    from keelci.manifest.lockfile import build_lock_from_harbor
    from keelci.manifest.schema import (
        HarnessControl,
        HarnessLock,
        HarnessSpec,
        ModelSpec,
        ScorerSpec,
    )

    dup_probe_tools = write_tools_json(
        tmp_path,
        tools=[
            default_tool_definition(
                name="mcp://srv/tool",
                probes=[
                    {"id": "p1", "mode": "read_only_sandbox"},
                    {"id": "p1", "mode": "fixture_server"},
                ],
            )
        ],
    )
    res = cli_runner(
        "lock",
        "--tools-json",
        str(dup_probe_tools),
        "-o",
        str(tmp_path / "dup_probe.yaml"),
    )
    assert res.returncode == 2
    assert "Traceback" not in res.stderr

    controls = [
        HarnessControl(id="c1", kind="prompt_block"),
        HarnessControl(id="c1", kind="retry_wrapper"),
    ]
    with pytest.raises(ValueError):
        build_lock_from_harbor(controls=controls)

    with pytest.raises(ValueError):
        HarnessLock(
            model=ModelSpec(provider="local", model_id="m"),
            harness=HarnessSpec(name="h", controls=controls),
            scorer=ScorerSpec(scorer_sha256=f"sha256:{'0' * 64}"),
        )


def test_t2_f01_05_strict_model_forbids_unknown_fields_and_bad_sha256(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[S0-Baseline] T2-F01-05: StrictModel forbids extra fields & malformed SHA-256 digests."""
    from keelci.manifest.lockfile import load_lock

    ws = write_harbor_workspace(tmp_path / "ws")
    valid_lock = tmp_path / "valid.lock.yaml"
    res = cli_runner("lock", "--tools-json", str(ws["tools_json"]), "-o", str(valid_lock))
    assert res.returncode == 0

    extra_lock = tmp_path / "extra.lock.yaml"
    extra_lock.write_text(
        valid_lock.read_text(encoding="utf-8") + "\nunknown_field: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_lock(extra_lock, verify=False)
    assert cli_runner("diff", str(extra_lock), str(valid_lock), "--no-verify").returncode == 2

    bad_sha_lock = tmp_path / "bad_sha.lock.yaml"
    bad_sha_text = valid_lock.read_text(encoding="utf-8").replace(
        load_lock(valid_lock).lock_sha256,
        "sha256:xyz",
    )
    bad_sha_lock.write_text(bad_sha_text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_lock(bad_sha_lock, verify=False)
    assert cli_runner("diff", str(bad_sha_lock), str(valid_lock)).returncode == 2


def test_t2_f01_06_sha256_path_missing_and_empty_directory_boundary(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[S0-Baseline] T2-F01-06: Missing paths exit 2; empty dir yields sha256_canonical([])."""
    from keelci.manifest.canonical import sha256_canonical, sha256_path

    empty_prompts = tmp_path / "empty_prompts"
    empty_prompts.mkdir()
    assert sha256_path(empty_prompts) == sha256_canonical([])

    missing = tmp_path / "does_not_exist"
    res_prompts = cli_runner("lock", "--prompts", str(missing), "-o", str(tmp_path / "a.yaml"))
    assert res_prompts.returncode == 2

    res_verifier = cli_runner("lock", "--verifier", str(missing), "-o", str(tmp_path / "b.yaml"))
    assert res_verifier.returncode == 2


def test_t2_f02_01_unsafe_probe_error_blocks_mutating_or_unannotated_tools() -> None:
    """[S0-Baseline] T2-F02-01: UnsafeProbeError blocks missing/false readOnlyHint."""
    from keelci.manifest.schema import MCPAnnotations
    from keelci.manifest.tool_contract import UnsafeProbeError, compute_golden_probe_hash
    from keelci.protocols import KeelCIError

    resp = {"structuredContent": {"ok": True}}
    unsafe_cases = [
        None,
        MCPAnnotations(readOnlyHint=False),
        MCPAnnotations(readOnlyHint=True, destructiveHint=True),
    ]
    for ann in unsafe_cases:
        with pytest.raises(UnsafeProbeError) as exc_info:
            compute_golden_probe_hash(resp, annotations=ann, probe_mode="read_only_sandbox")
        assert isinstance(exc_info.value, KeelCIError)
        assert isinstance(exc_info.value, ValueError)


def test_t2_f02_02_clause_swap_and_duplicate_critical_token_count_shift() -> None:
    """[S0-Baseline] T2-F02-02: Clause swap (~order:) & duplicate token drops trigger CRITICAL."""
    from keelci.manifest.tool_contract import ToolDriftSeverity, diff_nl_descriptions

    swap = diff_nl_descriptions("Returns UTC, not local.", "Returns local, not UTC.")
    assert swap.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT
    assert any(item.startswith("~order:") for item in swap.critical_token_diffs)

    dup_drop = diff_nl_descriptions(
        "Must validate A and must validate B.",
        "Must validate A and validate B.",
    )
    assert dup_drop.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT
    assert "-neg_or_modal:must" in dup_drop.critical_token_diffs


def test_t2_f02_03_major_non_critical_rewrite_yields_warn_nl_contract_shift() -> None:
    """[S0-Baseline] T2-F02-03: Jaccard < 0.85 without critical tokens yields non-blocking WARN."""
    from keelci.manifest.tool_contract import ToolDriftSeverity, diff_nl_descriptions

    res = diff_nl_descriptions(
        "Search project files.",
        "Inspect workspace artifacts across repositories.",
    )
    assert res.severity == ToolDriftSeverity.WARN_NL_CONTRACT_SHIFT
    assert res.severity.is_blocking is False
    assert res.token_jaccard < 0.85


def test_t2_f02_04_signed_numbers_sci_notation_adjoined_units_and_versions() -> None:
    """[S0-Baseline] T2-F02-04: Signed, sci-notation, adjoined units, & versions are CRITICAL."""
    from keelci.manifest.tool_contract import ToolDriftSeverity, diff_nl_descriptions

    pairs = [
        ("Offset is -5", "Offset is 5"),
        ("Tolerance is 1e-5", "Tolerance is 1e-4"),
        ("Timeout is 100ms", "Timeout is 100s"),
        ("Protocol v1.2 supported", "Protocol v1.3 supported"),
    ]
    for old, new in pairs:
        diff = diff_nl_descriptions(old, new)
        assert diff.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT, (old, new)


def test_t2_f02_05_return_shape_ast_boundary_cases() -> None:
    """[M1-Hardening: A-04] T2-F02-05: Empty list, mixed array union, mixed-key map, plain text."""
    from keelci.manifest.tool_contract import infer_return_shape_ast

    payload = {
        "structuredContent": {
            "arr": [],
            "mix": [1, "a", 2],
            "weird": {1: "x", "a": "y"},
        }
    }
    ast = infer_return_shape_ast(payload)
    assert ast["source"] == "structuredContent"
    assert ast["shape"]["arr"] == {"array_of": []}
    assert sorted(ast["shape"]["mix"]["array_of"]) == ["int", "str"]
    assert ast["shape"]["weird"] == {"1": "str", "a": "str"}

    plain = infer_return_shape_ast({"content": [{"type": "text", "text": "plain text"}]})
    assert plain["source"] == "content"
    assert plain["blocks"] == [{"type": "text", "format": "plain_str"}]


def test_t2_f02_06_tool_removal_priority_and_whitespace_descriptions() -> None:
    """[S0-Baseline] T2-F02-06: Removed tool -> CRITICAL_TOOL_REMOVED; whitespace NL -> NONE."""
    from keelci.manifest.schema import ToolContractHashes, ToolSpec
    from keelci.manifest.tool_contract import (
        ToolDriftSeverity,
        compute_nl_desc_hash,
        compute_wire_schema_hash,
        diff_nl_descriptions,
        diff_tool_contracts,
    )

    t1 = ToolSpec(
        name="t1",
        transport="mcp-stdio",
        contract=ToolContractHashes(
            wire_schema_sha256=compute_wire_schema_hash({}),
            nl_desc_sha256=compute_nl_desc_hash("t1")[0],
            golden_probe_sha256=f"sha256:{'d' * 64}",
        ),
    )
    diffs = diff_tool_contracts([t1], [])
    assert len(diffs) == 1
    assert diffs[0].severity == ToolDriftSeverity.CRITICAL_TOOL_REMOVED

    ws_diff = diff_nl_descriptions("   \t\n ", "")
    assert ws_diff.changed is False
    assert ws_diff.severity == ToolDriftSeverity.NONE


def test_t2_f03_01_tampered_lockfile_fails_with_exit_2_bypassed_by_no_verify(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """[S0-Baseline] T2-F03-01: Tampered YAML exits 2; --no-verify loads it and exits 0."""
    ws = write_harbor_workspace(tmp_path / "ws")
    base_lock = tmp_path / "base.lock.yaml"
    tampered_lock = tmp_path / "tampered.lock.yaml"

    assert (
        cli_subprocess(
            "lock",
            "--task-toml",
            str(ws["task_toml"]),
            "--tools-json",
            str(ws["tools_json"]),
            "-o",
            str(base_lock),
        ).returncode
        == 0
    )
    tampered_lock.write_text(
        base_lock.read_text(encoding="utf-8").replace("memory_mb: 8192", "memory_mb: 2048"),
        encoding="utf-8",
    )

    fail_res = cli_subprocess("diff", str(base_lock), str(tampered_lock))
    assert fail_res.returncode == 2

    bypass_res = cli_subprocess("diff", str(base_lock), str(tampered_lock), "--no-verify", "--json")
    assert bypass_res.returncode == 0
    payload = json.loads(bypass_res.stdout)
    assert payload["environment_changed"] is True
    assert "TOOL_ENV" in payload["changed_axes"]


def test_t2_f03_02_empty_or_non_dict_yaml_lockfile_fails_cleanly(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[M1-Hardening: empty/non-dict YAML] T2-F03-02: Bad YAML raises LockIntegrityError."""
    from keelci.manifest.lockfile import (
        LockIntegrityError,
        build_lock_from_harbor,
        load_lock,
        save_lock,
    )

    valid_lock = tmp_path / "valid.lock.yaml"
    save_lock(build_lock_from_harbor(), valid_lock)

    for idx, content in enumerate(("", "# comment only\n", "just-a-string\n", "- item1\n")):
        bad_path = tmp_path / f"bad_{idx}.lock.yaml"
        bad_path.write_text(content, encoding="utf-8")
        with pytest.raises(LockIntegrityError):
            load_lock(bad_path, verify=True)

        res = cli_runner("diff", str(bad_path), str(valid_lock))
        assert res.returncode == 2
        assert "Traceback" not in res.stdout
        assert "Traceback" not in res.stderr


def test_t2_f03_03_malformed_configs_and_mistyped_fields_exit_2_without_traceback(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[S0-Baseline] T2-F03-03: Malformed TOML/YAML/JSON & mistyped fields exit 2 cleanly."""
    bad_toml = write_task_toml(tmp_path / "bad_toml", raw_text="[environment\nbroken = true\n")
    bad_yaml = write_job_config(tmp_path / "bad_yaml", raw_text="agents:\n  - [unclosed\n")
    bad_json = write_tools_json(tmp_path / "bad_json", raw_text="{not valid json")
    scalar_agents = write_job_config(tmp_path / "scalar_agents", raw_text="agents: 123\n")
    bool_cpus = write_task_toml(
        tmp_path / "bool_cpus",
        raw_text='schema_version = "1.4"\n[environment]\ncpus = true\n',
    )
    bogus_verifier = write_task_toml(
        tmp_path / "bogus_verifier",
        verifier={"kind": "bogus", "environment_mode": "separate"},
    )

    cases = [
        ("--task-toml", bad_toml),
        ("--job-config", bad_yaml),
        ("--tools-json", bad_json),
        ("--job-config", scalar_agents),
        ("--task-toml", bool_cpus),
        ("--task-toml", bogus_verifier),
    ]
    for idx, (flag, path) in enumerate(cases):
        res = cli_runner("lock", flag, str(path), "-o", str(tmp_path / f"out_{idx}.yaml"))
        assert res.returncode == 2, (flag, path, res.stderr)
        assert "Traceback" not in res.stdout
        assert "Traceback" not in res.stderr


def test_t2_f03_04_oserror_directory_path_exits_2_cleanly(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[M1-Hardening: A-06] T2-F03-04: Passing directory where file expected exits 2 cleanly."""
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()

    res_lock = cli_runner("lock", "--task-toml", str(dir_a), "-o", str(tmp_path / "out.yaml"))
    assert res_lock.returncode == 2
    assert "Traceback" not in res_lock.stdout
    assert "Traceback" not in res_lock.stderr

    res_diff = cli_runner("diff", str(dir_a), str(dir_b))
    assert res_diff.returncode == 2
    assert "Traceback" not in res_diff.stdout
    assert "Traceback" not in res_diff.stderr


def test_t2_f03_05_diff_json_error_stream_hygiene(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """[M1-Hardening: A-06/Spec §2.3] T2-F03-05: --json errors go to stderr leaving stdout empty."""
    from keelci.manifest.lockfile import build_lock_from_harbor, save_lock

    valid_lock = tmp_path / "valid.lock.yaml"
    save_lock(build_lock_from_harbor(), valid_lock)
    missing_lock = tmp_path / "nonexistent.lock.yaml"

    res_missing = cli_subprocess("diff", str(missing_lock), str(valid_lock), "--json")
    assert res_missing.returncode == 2
    assert res_missing.stdout == ""
    assert res_missing.stderr.strip() != ""

    tampered = tmp_path / "tampered.lock.yaml"
    tampered.write_text(
        valid_lock.read_text(encoding="utf-8").replace("gpus: 0", "gpus: 2"),
        encoding="utf-8",
    )
    res_tampered = cli_subprocess("diff", str(tampered), str(valid_lock), "--json")
    assert res_tampered.returncode == 2
    assert res_tampered.stdout == ""
    assert res_tampered.stderr.strip() != ""


def test_t2_f03_06_secret_rotation_and_lockdiff_json_schema_stability(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[S0-Baseline] T2-F03-06: Secret rotation changes lock_sha256; LockDiff JSON schema intact."""
    from keelci.manifest.lockfile import load_lock

    job1 = write_job_config(
        tmp_path / "j1",
        model_params={"api_key": "sk-proj-alpha11111111", "clientSecret": "sec-one"},
    )
    job2 = write_job_config(
        tmp_path / "j2",
        model_params={"api_key": "sk-proj-omega99999999", "clientSecret": "sec-two"},
    )
    v_dir = write_verifier_dir(tmp_path / "v")

    lock1 = tmp_path / "l1.lock.yaml"
    lock2 = tmp_path / "l2.lock.yaml"
    res1 = cli_runner("lock", "--job-config", str(job1), "--verifier", str(v_dir), "-o", str(lock1))
    assert res1.returncode == 0
    res2 = cli_runner("lock", "--job-config", str(job2), "--verifier", str(v_dir), "-o", str(lock2))
    assert res2.returncode == 0

    text1 = lock1.read_text(encoding="utf-8")
    text2 = lock2.read_text(encoding="utf-8")
    for secret in ("sk-proj-alpha11111111", "sec-one", "sk-proj-omega99999999", "sec-two"):
        assert secret not in text1
        assert secret not in text2

    assert load_lock(lock1).lock_sha256 != load_lock(lock2).lock_sha256

    # Also check LockDiff JSON schema keys including "TOOL_ENV" on a tool/env diff.
    ws_env_a = write_harbor_workspace(tmp_path / "ea", cpus=2.0)
    ws_env_b = write_harbor_workspace(tmp_path / "eb", cpus=4.0)
    la, lb = tmp_path / "ea.yaml", tmp_path / "eb.yaml"
    for ws, out in ((ws_env_a, la), (ws_env_b, lb)):
        assert (
            cli_runner(
                "lock",
                "--task-toml",
                str(ws["task_toml"]),
                "--tools-json",
                str(ws["tools_json"]),
                "-o",
                str(out),
            ).returncode
            == 0
        )

    diff_res = cli_runner("diff", str(la), str(lb), "--json")
    assert diff_res.returncode == 0
    payload = json.loads(diff_res.stdout)
    expected_keys = {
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
    assert set(payload.keys()) == expected_keys
    assert "TOOL_ENV" in payload["changed_axes"]
