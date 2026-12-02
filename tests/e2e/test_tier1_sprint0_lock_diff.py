"""Tier 1 happy-path opaque-box E2E tests for Sprint 0 (`F01`-`F03` & core CLI)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

from .conftest import (
    CliResult,
    default_tool_definition,
    write_harbor_workspace,
    write_job_config,
    write_prompts_dir,
    write_task_toml,
    write_tools_json,
    write_verifier_dir,
)


def test_t1_f01_01_rfc8785_key_order_and_whitespace_invariance(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[S0-Baseline] T1-F01-01: Key/host/probe order differences yield identical lock_sha256."""
    from keelci.manifest.lockfile import load_lock

    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"

    probe_p1 = {
        "id": "p1",
        "mode": "read_only_sandbox",
        "args": {"b": 2, "a": 1},
        "volatile_jsonpaths": ["$.z", "$.a"],
        "invariants": ["ok", "len >= 0"],
    }
    probe_p2 = {
        "id": "p2",
        "mode": "fixture_server",
        "args": {"x": 10},
        "volatile_jsonpaths": ["$.ts"],
        "invariants": ["status == 200"],
    }
    tool_a = {
        "name": "mcp://srv/search",
        "transport": "mcp-stdio",
        "description": "Search symbols.",
        "annotations": {"readOnlyHint": True, "destructiveHint": False},
        "inputSchema": {
            "type": "object",
            "properties": {"z": {"type": "integer"}, "a": {"type": "string"}},
            "required": ["z", "a"],
        },
        "probes": [probe_p1, probe_p2],
    }
    tool_b = {
        "probes": [
            {
                "invariants": ["status == 200"],
                "volatile_jsonpaths": ["$.ts"],
                "args": {"x": 10},
                "mode": "fixture_server",
                "id": "p2",
            },
            {
                "invariants": ["len >= 0", "ok"],
                "volatile_jsonpaths": ["$.a", "$.z"],
                "args": {"a": 1, "b": 2},
                "mode": "read_only_sandbox",
                "id": "p1",
            },
        ],
        "inputSchema": {
            "required": ["a", "z"],
            "properties": {"a": {"type": "string"}, "z": {"type": "integer"}},
            "type": "object",
        },
        "annotations": {"destructiveHint": False, "readOnlyHint": True},
        "description": "Search symbols.",
        "transport": "mcp-stdio",
        "name": "mcp://srv/search",
    }

    paths_a = write_harbor_workspace(
        ws_a,
        tools=[tool_a],
        allowed_hosts=["localhost", "127.0.0.1"],
    )
    paths_b = write_harbor_workspace(
        ws_b,
        tools=[tool_b],
        allowed_hosts=["127.0.0.1", "localhost"],
    )
    # Rewrite job_config in ws_b with reversed keys and extra whitespace.
    write_job_config(
        ws_b,
        raw_text=(
            "agents:\n"
            "  - kwargs:\n"
            "      trigger_tokens: 24000\n"
            "      max_turns: 40\n"
            "    model_params:\n"
            "      max_tokens: 4096\n"
            "      temperature: 0.0\n"
            "    reasoning_effort: high\n"
            "    base_url: http://localhost:11434/v1\n"
            "    model_name: ollama/qwen2.5-coder:32b\n"
            "    import_path: harbor.agents.terminus_2:Terminus2\n"
            "    name: terminus-2\n"
        ),
    )

    lock_a = tmp_path / "a.lock.yaml"
    lock_b = tmp_path / "b.lock.yaml"
    for paths, out in ((paths_a, lock_a), (paths_b, lock_b)):
        res = cli_runner(
            "lock",
            "--task-toml",
            str(paths["task_toml"]),
            "--job-config",
            str(paths["job_config"]),
            "--prompts",
            str(paths["prompts"]),
            "--tools-json",
            str(paths["tools_json"]),
            "-o",
            str(out),
        )
        assert res.returncode == 0, res.stderr

    loaded_a = load_lock(lock_a, verify=True)
    loaded_b = load_lock(lock_b, verify=True)
    assert loaded_a.lock_sha256 == loaded_b.lock_sha256

    diff_res = cli_runner("diff", str(lock_a), str(lock_b), "--json")
    assert diff_res.returncode == 0
    payload = json.loads(diff_res.stdout)
    assert payload["changed_axes"] == []
    assert payload["recommended_exit_code"] == 0


def test_t1_f01_02_rfc8785_ecma262_float_and_utf16be_sort() -> None:
    """[S0-Baseline] T1-F01-02: RFC 8785 float formatting, -0.0, and UTF-16BE key sort."""
    from keelci.manifest.canonical import canonical_json_str

    assert canonical_json_str(-0.0) == "0"
    assert canonical_json_str(42.0) == "42"
    assert canonical_json_str(1e-6) == "0.000001"
    assert canonical_json_str(1e-7) == "1e-7"
    assert canonical_json_str(1e20) == "100000000000000000000"
    assert canonical_json_str(1e21) == "1e+21"

    # UTF-16BE order: \u00e9 (00 E9) < \U0001f600 (D8 3D DE 00) < \ue000 (E0 00)
    # whereas UTF-8 would sort \ue000 (EE 80 80) before \U0001f600 (F0 9F 98 80).
    ordered = canonical_json_str({"\ue000": 2, "\U0001f600": 1, "\u00e9": 3})
    assert ordered == '{"\u00e9":3,"\U0001f600":1,"\ue000":2}'


def test_t1_f01_03_strip_schema_prose_preserves_literals_and_defaults(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[S0-Baseline] T1-F01-03: strip_schema_prose strips schema prose but keeps property names."""
    from keelci.manifest.canonical import strip_schema_prose
    from keelci.manifest.lockfile import load_lock

    schema_v1 = {
        "type": "object",
        "title": "Original Schema Title",
        "description": "Original schema description.",
        "$comment": "v1 comment",
        "examples": [{"title": "a"}],
        "properties": {
            "title": {"type": "string", "description": "Field literally named title"},
            "description": {"type": "string", "title": "Field literally named description"},
            "default": {"type": "integer", "default": 10, "const": 10},
        },
        "required": ["title", "default"],
    }
    schema_v2_prose_only = {
        "type": "object",
        "title": "Rewritten Schema Title",
        "description": "Completely rewritten schema prose.",
        "$comment": "v2 comment",
        "examples": [{"title": "b"}],
        "properties": {
            "title": {"type": "string", "description": "Updated prose on title property"},
            "description": {"type": "string", "title": "Updated title on description property"},
            "default": {"type": "integer", "default": 10, "const": 10},
        },
        "required": ["default", "title"],
    }
    schema_v3_type_changed = {
        **schema_v2_prose_only,
        "properties": {
            **schema_v2_prose_only["properties"],
            "title": {"type": "integer", "description": "Changed type!"},
        },
    }

    stripped = strip_schema_prose(schema_v1)
    assert "title" not in stripped
    assert "description" not in stripped
    assert set(stripped["properties"].keys()) == {"title", "description", "default"}
    assert stripped["properties"]["default"]["default"] == 10
    assert stripped["properties"]["default"]["const"] == 10

    ws1 = write_harbor_workspace(
        tmp_path / "w1", tools=[default_tool_definition(input_schema=schema_v1)]
    )
    ws2 = write_harbor_workspace(
        tmp_path / "w2", tools=[default_tool_definition(input_schema=schema_v2_prose_only)]
    )
    ws3 = write_harbor_workspace(
        tmp_path / "w3", tools=[default_tool_definition(input_schema=schema_v3_type_changed)]
    )

    locks: list[Path] = []
    for idx, ws in enumerate((ws1, ws2, ws3), start=1):
        out = tmp_path / f"l{idx}.yaml"
        res = cli_runner(
            "lock",
            "--task-toml",
            str(ws["task_toml"]),
            "--job-config",
            str(ws["job_config"]),
            "--prompts",
            str(ws["prompts"]),
            "--tools-json",
            str(ws["tools_json"]),
            "-o",
            str(out),
        )
        assert res.returncode == 0
        locks.append(out)

    l1, l2, l3 = (load_lock(p, verify=True) for p in locks)
    assert l1.tools[0].contract.wire_schema_sha256 == l2.tools[0].contract.wire_schema_sha256
    assert l1.tools[0].contract.wire_schema_sha256 != l3.tools[0].contract.wire_schema_sha256


def test_t1_f01_04_dependent_required_preservation_and_sorting(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[M1-Hardening: A-05] T1-F01-04: dependentRequired preserves literal keys & sorts arrays."""
    from keelci.manifest.canonical import strip_schema_prose
    from keelci.manifest.lockfile import load_lock

    schema_a = {
        "type": "object",
        "description": "First prose.",
        "properties": {
            "title": {"type": "string"},
            "a": {"type": "string"},
            "b": {"type": "string"},
        },
        "dependentRequired": {"title": ["b", "a"], "description": ["c"]},
    }
    schema_b = {
        "type": "object",
        "description": "Different prose.",
        "properties": {
            "title": {"type": "string"},
            "a": {"type": "string"},
            "b": {"type": "string"},
        },
        "dependentRequired": {"title": ["a", "b"], "description": ["c"]},
    }
    schema_c = {
        **schema_b,
        "dependentRequired": {"title": ["a", "b", "extra"], "description": ["c"]},
    }

    stripped_a = strip_schema_prose(schema_a)
    assert stripped_a["dependentRequired"] == {"title": ["a", "b"], "description": ["c"]}

    ws_a = write_harbor_workspace(
        tmp_path / "a", tools=[default_tool_definition(input_schema=schema_a)]
    )
    ws_b = write_harbor_workspace(
        tmp_path / "b", tools=[default_tool_definition(input_schema=schema_b)]
    )
    ws_c = write_harbor_workspace(
        tmp_path / "c", tools=[default_tool_definition(input_schema=schema_c)]
    )

    out_a, out_b, out_c = tmp_path / "a.yaml", tmp_path / "b.yaml", tmp_path / "c.yaml"
    for ws, out in ((ws_a, out_a), (ws_b, out_b), (ws_c, out_c)):
        res = cli_runner(
            "lock",
            "--task-toml",
            str(ws["task_toml"]),
            "--tools-json",
            str(ws["tools_json"]),
            "-o",
            str(out),
        )
        assert res.returncode == 0

    la, lb, lc = load_lock(out_a), load_lock(out_b), load_lock(out_c)
    assert la.tools[0].contract.wire_schema_sha256 == lb.tools[0].contract.wire_schema_sha256
    assert la.tools[0].contract.wire_schema_sha256 != lc.tools[0].contract.wire_schema_sha256


def test_t1_f01_05_sha256_path_ignores_cache_and_git_dirs(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[M1-Hardening: A-09] T1-F01-05: sha256_path ignores .git/cache directories."""
    from keelci.manifest.canonical import sha256_path
    from keelci.manifest.lockfile import load_lock

    prompts_clean = write_prompts_dir(
        tmp_path / "clean",
        files={"system.md": "System rules.\n", "sub/rules.md": "Nested rule.\n"},
    )
    prompts_cached = write_prompts_dir(
        tmp_path / "cached",
        files={
            "system.md": "System rules.\n",
            "sub/rules.md": "Nested rule.\n",
            ".git/HEAD": "ref: refs/heads/main\n",
            "__pycache__/x.pyc": "bytecode",
            ".pytest_cache/v/cache/nodeids": "[]",
            ".mypy_cache/3.12/meta.json": "{}",
        },
    )
    prompts_changed = write_prompts_dir(
        tmp_path / "changed",
        files={"system.md": "System rules.\n", "sub/rules.md": "Modified nested rule.\n"},
    )

    assert sha256_path(prompts_clean) == sha256_path(prompts_cached)
    assert sha256_path(prompts_clean) != sha256_path(prompts_changed)

    out_clean = tmp_path / "clean.lock.yaml"
    out_cached = tmp_path / "cached.lock.yaml"
    out_changed = tmp_path / "changed.lock.yaml"
    for pdir, out in (
        (prompts_clean, out_clean),
        (prompts_cached, out_cached),
        (prompts_changed, out_changed),
    ):
        res = cli_runner("lock", "--prompts", str(pdir), "-o", str(out))
        assert res.returncode == 0

    lc, lcached, lchanged = load_lock(out_clean), load_lock(out_cached), load_lock(out_changed)
    assert lc.harness.system_prompt_sha256 == lcached.harness.system_prompt_sha256
    assert lc.lock_sha256 == lcached.lock_sha256
    assert lc.harness.system_prompt_sha256 != lchanged.harness.system_prompt_sha256


def test_t1_f01_06_harness_lock_v2_seal_and_load_roundtrip(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[S0-Baseline] T1-F01-06: HarnessLock v2.0 seal() and load_lock(verify=True) round-trip."""
    from keelci.manifest.lockfile import load_lock

    ws = write_harbor_workspace(tmp_path / "ws")
    lock_path = tmp_path / "harness.lock.yaml"

    res = cli_runner(
        "lock",
        "--task-toml",
        str(ws["task_toml"]),
        "--job-config",
        str(ws["job_config"]),
        "--prompts",
        str(ws["prompts"]),
        "--tools-json",
        str(ws["tools_json"]),
        "-o",
        str(lock_path),
    )
    assert res.returncode == 0

    loaded = load_lock(lock_path, verify=True)
    assert loaded.schema_version == "2.0"
    assert re.fullmatch(r"^sha256:[0-9a-f]{64}$", loaded.lock_sha256)
    assert loaded.verify_integrity() is True


def test_t1_f02_01_silent_utc_to_local_nl_shift_caught_with_identical_wire_schema(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """[S0-Baseline] T1-F02-01: Silent UTC -> local NL shift triggers CRITICAL_NL_CONTRACT_SHIFT."""
    ws_base = write_harbor_workspace(
        tmp_path / "base",
        tool_description="Query repository symbols and return timestamps in UTC.",
    )
    ws_cand = write_harbor_workspace(
        tmp_path / "cand",
        tool_description="Query repository symbols and return timestamps in local time.",
    )
    lock_base = tmp_path / "base.lock.yaml"
    lock_cand = tmp_path / "cand.lock.yaml"

    for ws, out in ((ws_base, lock_base), (ws_cand, lock_cand)):
        lock_res = cli_subprocess(
            "lock",
            "--task-toml",
            str(ws["task_toml"]),
            "--job-config",
            str(ws["job_config"]),
            "--prompts",
            str(ws["prompts"]),
            "--tools-json",
            str(ws["tools_json"]),
            "-o",
            str(out),
        )
        assert lock_res.returncode == 0, lock_res.stderr

    diff_res = cli_subprocess("diff", str(lock_base), str(lock_cand), "--json")
    assert diff_res.returncode == 3
    data = json.loads(diff_res.stdout)
    assert data["recommended_exit_code"] == 3
    td = data["tool_contract_diffs"][0]
    assert td["wire_schema_changed"] is False
    assert td["nl_desc_changed"] is True
    assert td["severity"] == "CRITICAL_NL_CONTRACT_SHIFT"
    assert "-unit_or_tz:utc" in td["nl_diff"]["critical_token_diffs"]
    assert "+unit_or_tz:local" in td["nl_diff"]["critical_token_diffs"]


def test_t1_f02_02_benign_cosmetic_prose_edit_yields_warn_nl_cosmetic(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[S0-Baseline] T1-F02-02: Minor cosmetic edit with Jaccard >= 0.85 exits 0."""
    ws_base = write_harbor_workspace(
        tmp_path / "base",
        tool_description=(
            "Search indexed repository files across modules and return matching symbol locations."
        ),
    )
    ws_cand = write_harbor_workspace(
        tmp_path / "cand",
        tool_description=(
            "Search indexed repository files across modules and return matching symbol locations!"
        ),
    )
    lock_base = tmp_path / "base.lock.yaml"
    lock_cand = tmp_path / "cand.lock.yaml"
    for ws, out in ((ws_base, lock_base), (ws_cand, lock_cand)):
        lock_res = cli_runner("lock", "--tools-json", str(ws["tools_json"]), "-o", str(out))
        assert lock_res.returncode == 0

    res = cli_runner("diff", str(lock_base), str(lock_cand), "--json")
    assert res.returncode == 0
    payload = json.loads(res.stdout)
    assert payload["recommended_exit_code"] == 0
    td = payload["tool_contract_diffs"][0]
    assert td["severity"] == "WARN_NL_COSMETIC"
    assert td["nl_diff"]["critical_token_diffs"] == []


def test_t1_f02_03_compute_wire_schema_hash_normalizes_mapping_annotations(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[M1-Hardening: A-01] T1-F02-03: Raw Mapping annotations normalize to MCPAnnotations."""
    from keelci.manifest.schema import MCPAnnotations
    from keelci.manifest.tool_contract import compute_wire_schema_hash

    schema = {"type": "object", "properties": {"q": {"type": "string"}}}
    hash_model = compute_wire_schema_hash(schema, annotations=MCPAnnotations(readOnlyHint=True))
    hash_dict = compute_wire_schema_hash(schema, annotations={"readOnlyHint": True})
    assert hash_model == hash_dict

    hash_mutated = compute_wire_schema_hash(schema, annotations={"readOnlyHint": False})
    assert hash_mutated != hash_model

    ws_base = write_harbor_workspace(
        tmp_path / "base",
        tools=[default_tool_definition(annotations={"readOnlyHint": True})],
    )
    ws_cand = write_harbor_workspace(
        tmp_path / "cand",
        tools=[default_tool_definition(annotations={"readOnlyHint": False}, probes=[])],
    )
    lock_a, lock_b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    for ws, out in ((ws_base, lock_a), (ws_cand, lock_b)):
        lock_res = cli_runner("lock", "--tools-json", str(ws["tools_json"]), "-o", str(out))
        assert lock_res.returncode == 0

    diff_res = cli_runner("diff", str(lock_a), str(lock_b), "--json")
    assert diff_res.returncode == 3
    payload = json.loads(diff_res.stdout)
    assert payload["tool_contract_diffs"][0]["severity"] == "CRITICAL_WIRE_SCHEMA_DRIFT"


def test_t1_f02_04_return_shape_ast_scrubs_root_array_and_nontext_content() -> None:
    """[M1-Hardening: A-04] T1-F02-04: Scrubs $[*] root arrays and non-text content[] blocks."""
    from keelci.manifest.lockfile import build_lock_from_harbor
    from keelci.manifest.schema import MCPAnnotations, ToolContractHashes, ToolSpec
    from keelci.manifest.tool_contract import (
        ToolDriftSeverity,
        compute_golden_probe_hash,
        compute_nl_desc_hash,
        compute_wire_schema_hash,
        diff_tool_contracts,
    )

    ann = MCPAnnotations(readOnlyHint=True, destructiveHint=False)

    # (a) Root-array structuredContent scrubbing with $[*].ts (type changes int -> str)
    resp_arr_1 = {"structuredContent": [{"ts": 1, "v": 10}]}
    resp_arr_2 = {"structuredContent": [{"ts": "2026-11-25T00:00:00Z", "v": 20}]}
    resp_arr_drift = {"structuredContent": [{"ts": 99, "v": "10"}]}

    h_arr_1 = compute_golden_probe_hash(
        resp_arr_1, annotations=ann, volatile_jsonpaths=["$[*].ts"]
    )
    h_arr_2 = compute_golden_probe_hash(
        resp_arr_2, annotations=ann, volatile_jsonpaths=["$[*].ts"]
    )
    h_arr_drift = compute_golden_probe_hash(
        resp_arr_drift, annotations=ann, volatile_jsonpaths=["$[*].ts"]
    )
    assert h_arr_1 == h_arr_2
    assert h_arr_1 != h_arr_drift

    # (b) Non-text content[] block scrubbing with $.ts (type changes int -> str)
    resp_nontext_1 = {"content": [{"type": "resource", "uri": "u1", "ts": 1}]}
    resp_nontext_2 = {
        "content": [{"type": "resource", "uri": "u1", "ts": "2026-11-25T00:00:00Z"}]
    }
    h_nt_1 = compute_golden_probe_hash(
        resp_nontext_1, annotations=ann, volatile_jsonpaths=["$.ts"]
    )
    h_nt_2 = compute_golden_probe_hash(
        resp_nontext_2, annotations=ann, volatile_jsonpaths=["$.ts"]
    )
    assert h_nt_1 == h_nt_2

    # Verify diff_tool_contracts catches return-shape drift as CRITICAL_RETURN_SHAPE_DRIFT
    base_lock = build_lock_from_harbor()
    cand_lock = build_lock_from_harbor()

    t_base = ToolSpec(
        name="mcp://srv/probe",
        transport="mcp-stdio",
        mcp_annotations=ann,
        contract=ToolContractHashes(
            wire_schema_sha256=compute_wire_schema_hash({}),
            nl_desc_sha256=compute_nl_desc_hash("probe")[0],
            golden_probe_sha256=h_arr_1,
        ),
    )
    t_cand = t_base.model_copy(
        update={
            "contract": t_base.contract.model_copy(update={"golden_probe_sha256": h_arr_drift})
        }
    )
    base_lock.tools = [t_base]
    cand_lock.tools = [t_cand]
    diffs = diff_tool_contracts(base_lock.tools, cand_lock.tools)
    assert diffs[0].severity == ToolDriftSeverity.CRITICAL_RETURN_SHAPE_DRIFT


def test_t1_f02_05_content_text_json_vs_structured_content_and_fixture_server() -> None:
    """[S0-Baseline] T1-F02-05: content[] text_json vs structuredContent & fixture_server mode."""
    from keelci.manifest.schema import MCPAnnotations
    from keelci.manifest.tool_contract import compute_golden_probe_hash, infer_return_shape_ast

    content_resp = {"content": [{"type": "text", "text": '{"ok": true, "n": 3}'}]}
    ast_content = infer_return_shape_ast(content_resp)
    assert ast_content["source"] == "content"
    assert ast_content["blocks"][0]["type"] == "text_json"
    assert ast_content["blocks"][0]["shape"] == {"n": "int", "ok": "bool"}

    both_resp = {
        "structuredContent": {"ok": True},
        "content": [{"type": "text", "text": "ignored"}],
    }
    ast_structured = infer_return_shape_ast(both_resp)
    assert ast_structured["source"] == "structuredContent"
    assert ast_structured["shape"] == {"ok": "bool"}

    digest = compute_golden_probe_hash(
        content_resp,
        annotations=MCPAnnotations(readOnlyHint=False, destructiveHint=True),
        probe_mode="fixture_server",
    )
    assert re.fullmatch(r"^sha256:[0-9a-f]{64}$", digest)


def test_t1_f02_06_nl_guard_combinators_and_curly_apostrophe_negation() -> None:
    """[M1-Hardening: curly-apostrophe] T1-F02-06: Walks combinators & catches \\u2019 flips."""
    from keelci.manifest.tool_contract import (
        ToolDriftSeverity,
        compute_nl_desc_hash,
        diff_nl_descriptions,
    )

    tool_safe = {
        "name": "mcp://srv/edit",
        "description": "Modify workspace files.",
        "inputSchema": {
            "type": "object",
            "$defs": {
                "rule": {
                    "anyOf": [
                        {
                            "type": "array",
                            "items": {"type": "string", "description": "don\u2019t mutate disk"},
                        }
                    ]
                }
            },
        },
    }
    tool_unsafe = {
        "name": "mcp://srv/edit",
        "description": "Modify workspace files.",
        "inputSchema": {
            "type": "object",
            "$defs": {
                "rule": {
                    "anyOf": [
                        {
                            "type": "array",
                            "items": {"type": "string", "description": "do mutate disk"},
                        }
                    ]
                }
            },
        },
    }
    tool_cosmetic = {
        "name": "mcp://srv/edit",
        "description": "Modify workspace files.",
        "inputSchema": {
            "type": "object",
            "$defs": {
                "rule": {
                    "anyOf": [
                        {
                            "type": "array",
                            "items": {"type": "string", "description": "don\u2019t mutate disk!"},
                        }
                    ]
                }
            },
        },
    }

    h_safe, txt_safe = compute_nl_desc_hash(tool_safe)
    h_unsafe, txt_unsafe = compute_nl_desc_hash(tool_unsafe)
    _, txt_cosmetic = compute_nl_desc_hash(tool_cosmetic)

    assert h_safe != h_unsafe
    assert "don\u2019t mutate disk" in txt_safe

    crit = diff_nl_descriptions(txt_safe, txt_unsafe)
    assert crit.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT
    assert "-neg_or_modal:dont" in crit.critical_token_diffs

    warn = diff_nl_descriptions(txt_safe, txt_cosmetic)
    assert warn.severity in (
        ToolDriftSeverity.WARN_NL_COSMETIC,
        ToolDriftSeverity.WARN_NL_CONTRACT_SHIFT,
    )
    assert warn.severity.is_blocking is False


def test_t1_f03_01_cli_version_smoke(cli_subprocess: Callable[..., CliResult]) -> None:
    """[S0-Baseline] T1-F03-01: keelci version subprocess smoke contract."""
    from keelci import __version__

    res = cli_subprocess("version")
    assert res.returncode == 0
    assert f"keelci {__version__}" in res.stdout
    assert res.stderr == ""


def test_t1_f03_02_full_harbor_lock_ingestion(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
    cli_runner: Callable[..., CliResult],
) -> None:
    """[M1-Hardening: A-03] T1-F03-02: Ingests task.toml v1.4, job, prompts, tools, tests/."""
    from keelci.manifest.canonical import sha256_path
    from keelci.manifest.lockfile import load_lock

    digest = f"sha256:{'a' * 64}"
    ws_yaml = write_harbor_workspace(
        tmp_path / "ws_yaml",
        docker_image_digest=digest,
        agent_version="0.4.1",
        wrapped_tools=True,
    )
    lock_yaml = tmp_path / "yaml.lock.yaml"
    res = cli_subprocess(
        "lock",
        "--task-toml",
        str(ws_yaml["task_toml"]),
        "--job-config",
        str(ws_yaml["job_config"]),
        "--prompts",
        str(ws_yaml["prompts"]),
        "--tools-json",
        str(ws_yaml["tools_json"]),
        "-o",
        str(lock_yaml),
    )
    assert res.returncode == 0, res.stderr
    assert "Sealed" in res.stdout

    loaded = load_lock(lock_yaml, verify=True)
    assert loaded.environment.docker_image_digest == digest
    assert loaded.harness.version == "0.4.1"
    assert loaded.model.provider == "ollama"
    assert len(loaded.tools) == 1
    assert loaded.scorer.scorer_sha256 == sha256_path(ws_yaml["tests_dir"])

    # Also verify job.json + bare list tools.json equivalence.
    ws_json = write_harbor_workspace(
        tmp_path / "ws_json",
        docker_image_digest=digest,
        agent_version="0.4.1",
        as_json_job=True,
        wrapped_tools=False,
    )
    lock_json = tmp_path / "json.lock.yaml"
    res_j = cli_runner(
        "lock",
        "--task-toml",
        str(ws_json["task_toml"]),
        "--job-config",
        str(ws_json["job_config"]),
        "--prompts",
        str(ws_json["prompts"]),
        "--tools-json",
        str(ws_json["tools_json"]),
        "-o",
        str(lock_json),
    )
    assert res_j.returncode == 0
    assert load_lock(lock_json, verify=True).lock_sha256 == loaded.lock_sha256


def test_t1_f03_03_secret_redaction_and_url_sanitization_preserves_tokens(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[S0-Baseline] T1-F03-03: Sanitizes URLs/secrets while preserving *_tokens ints."""
    from keelci.manifest.lockfile import load_lock

    job_path = write_job_config(
        tmp_path,
        base_url="https://user:pass@host:8443/v1?api_key=sk-proj-abc123456789#frag",
        model_params={
            "temperature": 0.0,
            "max_tokens": 4096,
            "api_key": "sk-proj-secretvalue123456",
            "accessToken": "tok-access-secret-999",
        },
        kwargs={
            "trigger_tokens": 24000,
            "prompt_tokens": 512,
            "auth_header": "Bearer supersecretbearertoken",
            "pat_token": "ghp_1234567890abcdef123456",
        },
    )
    lock_path = tmp_path / "redacted.lock.yaml"
    res = cli_runner("lock", "--job-config", str(job_path), "-o", str(lock_path))
    assert res.returncode == 0

    raw_yaml = lock_path.read_text(encoding="utf-8")
    for secret in (
        "user:pass",
        "sk-proj-abc123456789",
        "sk-proj-secretvalue123456",
        "tok-access-secret-999",
        "supersecretbearertoken",
        "ghp_1234567890abcdef123456",
    ):
        assert secret not in raw_yaml

    loaded = load_lock(lock_path, verify=True)
    assert loaded.model.endpoint_fingerprint == "https://host:8443/v1"
    assert str(loaded.model.params["api_key"]).startswith("<REDACTED:sha256:")
    assert str(loaded.model.params["accessToken"]).startswith("<REDACTED:sha256:")
    assert str(loaded.harness.kwargs["auth_header"]).startswith("<REDACTED:sha256:")
    assert str(loaded.harness.kwargs["pat_token"]).startswith("<REDACTED:sha256:")
    assert loaded.model.params["max_tokens"] == 4096
    assert loaded.harness.kwargs["trigger_tokens"] == 24000
    assert loaded.harness.kwargs["prompt_tokens"] == 512


def test_t1_f03_04_mcp_servers_deduplication_against_tools_json(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[S0-Baseline] T1-F03-04: [[environment.mcp_servers]] deduplicates against tools.json."""
    from keelci.manifest.lockfile import load_lock

    task_toml = write_task_toml(
        tmp_path / "task",
        mcp_servers=[
            {
                "name": "repo-search",
                "transport": "stdio",
                "command": "python",
                "args": ["-m", "repo_search_mcp"],
            },
            {
                "name": "other-srv",
                "transport": "sse",
                "url": "http://localhost:9000/sse",
            },
        ],
    )
    tools_json = write_tools_json(
        tmp_path,
        tools=[default_tool_definition(name="mcp://repo-search/query_symbols")],
    )
    lock_path = tmp_path / "dedup.lock.yaml"
    res = cli_runner(
        "lock",
        "--task-toml",
        str(task_toml),
        "--tools-json",
        str(tools_json),
        "-o",
        str(lock_path),
    )
    assert res.returncode == 0
    loaded = load_lock(lock_path, verify=True)
    names = {t.name for t in loaded.tools}
    assert names == {"mcp://other-srv", "mcp://repo-search/query_symbols"}
    other = next(t for t in loaded.tools if t.name == "mcp://other-srv")
    assert other.transport == "mcp-sse"
    assert other.server_cmd_sha256 is not None
    assert re.fullmatch(r"^sha256:[0-9a-f]{64}$", other.server_cmd_sha256)


def test_t1_f03_05_clean_non_blocking_upgrade_diff_exits_0(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """[S0-Baseline] T1-F03-05: Model/Harness/Env/Tool-added upgrade exits 0 in JSON & Rich."""
    ws_base = write_harbor_workspace(
        tmp_path / "base",
        model_name="ollama/qwen2.5-coder:32b",
        cpus=4.0,
        tools=[default_tool_definition(name="mcp://repo-search/query_symbols")],
    )
    ws_cand = write_harbor_workspace(
        tmp_path / "cand",
        model_name="openai/gpt-5",
        cpus=8.0,
        tools=[
            default_tool_definition(name="mcp://repo-search/query_symbols"),
            default_tool_definition(name="mcp://repo-search/list_files"),
        ],
    )
    lock_base = tmp_path / "base.lock.yaml"
    lock_cand = tmp_path / "cand.lock.yaml"

    assert (
        cli_subprocess(
            "lock",
            "--task-toml",
            str(ws_base["task_toml"]),
            "--job-config",
            str(ws_base["job_config"]),
            "--prompts",
            str(ws_base["prompts"]),
            "--tools-json",
            str(ws_base["tools_json"]),
            "--git-commit",
            "abc1111",
            "-o",
            str(lock_base),
        ).returncode
        == 0
    )
    assert (
        cli_subprocess(
            "lock",
            "--task-toml",
            str(ws_cand["task_toml"]),
            "--job-config",
            str(ws_cand["job_config"]),
            "--prompts",
            str(ws_cand["prompts"]),
            "--tools-json",
            str(ws_cand["tools_json"]),
            "--git-commit",
            "def2222",
            "-o",
            str(lock_cand),
        ).returncode
        == 0
    )

    json_res = cli_subprocess("diff", str(lock_base), str(lock_cand), "--json")
    assert json_res.returncode == 0
    payload = json.loads(json_res.stdout)
    assert set(payload["changed_axes"]) == {"MODEL", "HARNESS", "TOOL_ENV"}
    assert payload["recommended_exit_code"] == 0
    assert payload["tool_contract_diffs"][0]["severity"] == "WARN_TOOL_ADDED"

    rich_res = cli_subprocess("diff", str(lock_base), str(lock_cand))
    assert rich_res.returncode == 0
    assert "KeelCI" in rich_res.stdout
    assert "MODEL" in rich_res.stdout
    assert "HARNESS" in rich_res.stdout


def test_t1_f03_06_scorer_drift_and_strict_probes_false(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """[M1-Hardening: A-08] T1-F03-06: SCORER_DRIFT exits 3; strict_probes=False exits 0."""
    from keelci.manifest.lockfile import build_lock_from_harbor, diff_locks, load_lock, save_lock
    from keelci.manifest.tool_contract import ToolDriftSeverity

    # (a) Scorer drift exits 3
    ws_base = write_harbor_workspace(tmp_path / "base", verifier_body="assert 1 == 1\n")
    ws_cand = write_harbor_workspace(tmp_path / "cand", verifier_body="assert 1 == 2\n")
    lock_base, lock_cand = tmp_path / "base.yaml", tmp_path / "cand.yaml"
    for ws, out in ((ws_base, lock_base), (ws_cand, lock_cand)):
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
    scorer_res = cli_runner("diff", str(lock_base), str(lock_cand), "--json")
    assert scorer_res.returncode == 3
    scorer_data = json.loads(scorer_res.stdout)
    assert scorer_data["scorer_drift_detected"] is True
    assert "SCORER" in scorer_data["changed_axes"]

    # (b) Probe removal under strict_probes=True vs strict_probes=False
    probe_digest = f"sha256:{'c' * 64}"
    p_base = tmp_path / "p_base.yaml"
    p_cand = tmp_path / "p_cand.yaml"
    t_with_probe = write_tools_json(
        tmp_path / "with_probe",
        tools=[default_tool_definition(golden_probe_sha256=probe_digest)],
    )
    t_without_probe = write_tools_json(
        tmp_path / "without_probe",
        tools=[default_tool_definition(golden_probe_sha256=None)],
    )
    v_dir = write_verifier_dir(tmp_path / "v")
    save_lock(build_lock_from_harbor(tools_json_path=t_with_probe, verifier_path=v_dir), p_base)
    save_lock(build_lock_from_harbor(tools_json_path=t_without_probe, verifier_path=v_dir), p_cand)

    b_lock = load_lock(p_base)
    c_lock = load_lock(p_cand)
    strict_diff = diff_locks(b_lock, c_lock, strict_probes=True)
    assert strict_diff.recommended_exit_code == 3
    assert strict_diff.tool_contract_diffs[0].severity == ToolDriftSeverity.CRITICAL_PROBE_REMOVED

    relaxed_diff = diff_locks(b_lock, c_lock, strict_probes=False)
    assert relaxed_diff.recommended_exit_code == 0
    assert relaxed_diff.tool_contract_diffs[0].severity == ToolDriftSeverity.WARN_PROBE_REMOVED

    cli_relaxed = cli_runner("diff", str(p_base), str(p_cand), "--no-strict-probes", "--json")
    assert cli_relaxed.returncode == 0
    relaxed_payload = json.loads(cli_relaxed.stdout)
    assert relaxed_payload["tool_contract_diffs"][0]["severity"] == "WARN_PROBE_REMOVED"
