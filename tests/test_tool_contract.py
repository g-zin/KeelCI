"""Tests for 3-Way MCP/Tool Contract Fingerprinting & Critical-Token NL Guard."""

from __future__ import annotations

import pytest

from keelci.manifest.schema import (
    EnvironmentSpec,
    HarnessControl,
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
    ToolDriftSeverity,
    UnsafeProbeError,
    _infer_value_ast,
    compute_golden_probe_hash,
    compute_nl_desc_hash,
    compute_wire_schema_hash,
    diff_nl_descriptions,
    diff_tool_contracts,
    extract_nl_descriptions,
    infer_return_shape_ast,
)


@pytest.mark.parametrize(
    ("old_desc", "new_desc", "expected_token_substr"),
    [
        (
            "Returns event timestamps in UTC format.",
            "Returns event timestamps in local format.",
            "utc",
        ),
        (
            "Timeout value specified in seconds.",
            "Timeout value specified in milliseconds.",
            "seconds",
        ),
        (
            "Deletes empty directories safely.",
            "Deletes non-empty directories safely.",
            "non-empty",
        ),
        (
            "Must validate inputs before executing.",
            "Must not validate inputs before executing.",
            "not",
        ),
        (
            "Returns at most 100 items per page.",
            "Returns at most 10 items per page.",
            "100",
        ),
        (
            'Filter status accepts "open" or "closed".',
            'Filter status accepts "open" or "archived".',
            "archived",
        ),
    ],
)
def test_critical_token_guard_catches_silent_contract_inversions(
    old_desc: str, new_desc: str, expected_token_substr: str
) -> None:
    diff = diff_nl_descriptions(old_desc, new_desc)
    assert diff.changed is True
    assert diff.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT
    assert diff.severity.is_blocking is True
    assert any(expected_token_substr in tok for tok in diff.critical_token_diffs)


def test_benign_prose_typo_is_non_blocking_cosmetic_warning() -> None:
    old_desc = "Search repository symbols across indexed source files quickly."
    new_desc = "Search repository symbols across indexed source files rapidly."
    diff = diff_nl_descriptions(old_desc, new_desc, cosmetic_jaccard_threshold=0.75)
    assert diff.changed is True
    assert diff.severity == ToolDriftSeverity.WARN_NL_COSMETIC
    assert diff.severity.is_blocking is False
    assert diff.critical_token_diffs == []


def test_wire_schema_hash_includes_mcp_annotations() -> None:
    schema = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
    h1 = compute_wire_schema_hash(schema, None, MCPAnnotations(readOnlyHint=True))
    h2 = compute_wire_schema_hash(schema, None, MCPAnnotations(readOnlyHint=False))
    assert h1 != h2


def test_return_shape_ast_scrubs_volatiles_and_detects_silent_shape_drift() -> None:
    resp_a = {
        "isError": False,
        "structuredContent": {
            "meta": {"request_id": "req_001", "latency_ms": 12},
            "items": [{"file": "a.py", "line": 10}, {"file": "b.py", "line": 22}],
        },
    }
    resp_b = {
        "isError": False,
        "structuredContent": {
            "meta": {"request_id": "req_999", "latency_ms": 88},
            "items": [{"file": "c.py", "line": 5}],
        },
    }
    resp_drifted = {
        "isError": False,
        "structuredContent": {
            "meta": {"request_id": "req_999", "latency_ms": 88},
            "items": [{"file": "c.py", "line": "5"}],  # silent int -> str drift!
        },
    }
    volatiles = ["$.meta.request_id", "$.meta.latency_ms"]
    ro = MCPAnnotations(readOnlyHint=True, destructiveHint=False)

    h_a = compute_golden_probe_hash(resp_a, annotations=ro, volatile_jsonpaths=volatiles)
    h_b = compute_golden_probe_hash(resp_b, annotations=ro, volatile_jsonpaths=volatiles)
    h_drifted = compute_golden_probe_hash(
        resp_drifted, annotations=ro, volatile_jsonpaths=volatiles
    )

    assert h_a == h_b
    assert h_a != h_drifted


def test_return_shape_ast_parses_content_json_when_structured_content_absent() -> None:
    resp = {
        "isError": False,
        "content": [{"type": "text", "text": '{"ok": true, "count": 3}'}],
    }
    ast = infer_return_shape_ast(resp)
    assert ast["source"] == "content"
    assert ast["blocks"][0]["type"] == "text_json"
    assert ast["blocks"][0]["shape"] == {"count": "int", "ok": "bool"}


def test_golden_probe_refuses_mutating_tool_without_fixture_mode() -> None:
    with pytest.raises(UnsafeProbeError):
        compute_golden_probe_hash(
            {"isError": False, "structuredContent": {"ok": True}},
            annotations=MCPAnnotations(readOnlyHint=False),
            probe_mode="read_only_sandbox",
        )

    # Allowed explicitly in isolated fixture_server mode
    digest = compute_golden_probe_hash(
        {"isError": False, "structuredContent": {"ok": True}},
        annotations=MCPAnnotations(readOnlyHint=False),
        probe_mode="fixture_server",
    )
    assert digest.startswith("sha256:")


def test_diff_tool_contracts_flags_utc_to_local_with_identical_wire_schema() -> None:
    schema = {"type": "object", "properties": {"symbol": {"type": "string"}}}
    ann = MCPAnnotations(readOnlyHint=True)
    wire = compute_wire_schema_hash(schema, None, ann)

    old_nl_sha, old_nl_txt = compute_nl_desc_hash("Query commits with UTC timestamps.")
    new_nl_sha, new_nl_txt = compute_nl_desc_hash("Query commits with local timestamps.")

    base_tool = ToolSpec(
        name="mcp://repo-search/query_symbols",
        transport="mcp-stdio",
        mcp_annotations=ann,
        contract=ToolContractHashes(wire_schema_sha256=wire, nl_desc_sha256=old_nl_sha),
        nl_description_snapshot=old_nl_txt,
    )
    cand_tool = ToolSpec(
        name="mcp://repo-search/query_symbols",
        transport="mcp-stdio",
        mcp_annotations=ann,
        contract=ToolContractHashes(wire_schema_sha256=wire, nl_desc_sha256=new_nl_sha),
        nl_description_snapshot=new_nl_txt,
    )

    diffs = diff_tool_contracts([base_tool], [cand_tool])
    assert len(diffs) == 1
    assert diffs[0].wire_schema_changed is False
    assert diffs[0].nl_desc_changed is True
    assert diffs[0].severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT


def test_critical_token_guard_catches_clause_sentence_swaps_and_duplicate_removal() -> None:
    clause_diff = diff_nl_descriptions(
        "Returns timestamps in UTC, not local time.",
        "Returns timestamps in local time, not UTC.",
    )
    assert clause_diff.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT
    assert clause_diff.severity.is_blocking is True
    assert any(tok.startswith("~order:") for tok in clause_diff.critical_token_diffs)

    sent_diff = diff_nl_descriptions(
        "Read-only mode is enabled. Destructive actions are forbidden.",
        "Destructive actions are enabled. Read-only mode is forbidden.",
    )
    assert sent_diff.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT
    assert sent_diff.severity.is_blocking is True

    dup_diff = diff_nl_descriptions(
        "Must validate input and must validate output.",
        "Must validate input and validate output.",
    )
    assert dup_diff.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT
    assert "-neg_or_modal:must" in dup_diff.critical_token_diffs

    # Cosmetic non-critical word edit with critical tokens present stays non-blocking
    cosmetic = diff_nl_descriptions(
        "Returns UTC timestamps quickly.",
        "Returns UTC timestamps rapidly.",
        cosmetic_jaccard_threshold=0.5,
    )
    assert cosmetic.severity == ToolDriftSeverity.WARN_NL_COSMETIC
    assert cosmetic.severity.is_blocking is False


@pytest.mark.parametrize(
    ("old_desc", "new_desc"),
    [
        ("Minimum offset is -5.", "Minimum offset is 5."),
        ("Minimum delta is -0.5.", "Minimum delta is 0.5."),
        ("Max payload is 1e5 bytes.", "Max payload is 1e6 bytes."),
        ("Tolerance is 1e-5.", "Tolerance is 1e-4."),
        ("Timeout is 100ms.", "Timeout is 100s."),
        ("Delay is 1e-5s.", "Delay is 1e-5ms."),
        ("Encodes output in utf-8.", "Encodes output in utf-16."),
        ("Don't skip and can't fail.", "Do skip and can fail."),
    ],
)
def test_critical_token_guard_catches_signed_scientific_and_adjoined_units(
    old_desc: str, new_desc: str
) -> None:
    diff = diff_nl_descriptions(old_desc, new_desc)
    assert diff.changed is True
    assert diff.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT
    assert diff.severity.is_blocking is True


def test_critical_token_guard_preserves_utf8_and_contractions() -> None:
    punct_utf8 = diff_nl_descriptions("Encodes output in utf-8", "Encodes output in utf-8.")
    assert punct_utf8.severity == ToolDriftSeverity.WARN_NL_COSMETIC
    assert punct_utf8.severity.is_blocking is False
    assert punct_utf8.critical_token_diffs == []
    assert punct_utf8.token_jaccard == 1.0

    contraction = diff_nl_descriptions(
        "Don't skip and can't fail quickly.",
        "Don't skip and can't fail rapidly.",
        cosmetic_jaccard_threshold=0.5,
    )
    assert contraction.severity == ToolDriftSeverity.WARN_NL_COSMETIC


def test_extract_nl_descriptions_walks_combinators_defs_additional_and_tuple_items() -> None:
    def _make_tool(unit_word: str) -> dict[str, object]:
        return {
            "name": "complex_tool",
            "inputSchema": {
                "type": "object",
                "$defs": {"ts": {"type": "string", "description": f"Def time in {unit_word}."}},
                "definitions": {"legacy": {"type": "string", "description": "Legacy field."}},
                "anyOf": [{"type": "string", "description": "Branch zero."}],
                "oneOf": [{"type": "integer"}, {"type": "number", "description": "OneOf branch."}],
                "allOf": [{"type": "object", "description": "AllOf branch."}],
                "patternProperties": {"^x_": {"type": "string", "description": "Pattern prop."}},
                "dependentSchemas": {"a": {"description": "Dependent schema."}},
                "additionalProperties": {"type": "string", "description": "Extra prop."},
                "items": [{"type": "string", "description": "Tuple item zero."}],
                "prefixItems": [{"type": "integer", "description": "Prefix item."}],
                "not": {"description": "Negated schema."},
            },
        }

    base_text = extract_nl_descriptions(_make_tool("UTC"))
    assert "inputSchema.$defs.ts.description:Def time in UTC." in base_text
    assert "inputSchema.definitions.legacy.description:Legacy field." in base_text
    assert "inputSchema.anyOf[0].description:Branch zero." in base_text
    assert "inputSchema.oneOf[1].description:OneOf branch." in base_text
    assert "inputSchema.allOf[0].description:AllOf branch." in base_text
    assert "inputSchema.patternProperties[^x_].description:Pattern prop." in base_text
    assert "inputSchema.dependentSchemas.a.description:Dependent schema." in base_text
    assert "inputSchema.additionalProperties.description:Extra prop." in base_text
    assert "inputSchema[0].description:Tuple item zero." in base_text
    assert "inputSchema.prefixItems[0].description:Prefix item." in base_text
    assert "inputSchema.not.description:Negated schema." in base_text

    h_utc, txt_utc = compute_nl_desc_hash(_make_tool("UTC"))
    h_local, txt_local = compute_nl_desc_hash(_make_tool("local"))
    assert h_utc != h_local
    assert diff_nl_descriptions(txt_utc, txt_local).severity == (
        ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT
    )


def test_diff_tool_contracts_probe_coverage_transitions() -> None:
    schema = {"type": "object", "properties": {"id": {"type": "string"}}}
    wire = compute_wire_schema_hash(schema)
    nl_sha, nl_txt = compute_nl_desc_hash("Fetch item.")
    probe_sha = "sha256:" + "a" * 64
    other_probe_sha = "sha256:" + "b" * 64

    no_probe = ToolSpec(
        name="t1",
        transport="mcp-stdio",
        contract=ToolContractHashes(
            wire_schema_sha256=wire, nl_desc_sha256=nl_sha, golden_probe_sha256=None
        ),
        nl_description_snapshot=nl_txt,
    )
    with_probe = ToolSpec(
        name="t1",
        transport="mcp-stdio",
        contract=ToolContractHashes(
            wire_schema_sha256=wire, nl_desc_sha256=nl_sha, golden_probe_sha256=probe_sha
        ),
        nl_description_snapshot=nl_txt,
    )
    with_other_probe = ToolSpec(
        name="t1",
        transport="mcp-stdio",
        contract=ToolContractHashes(
            wire_schema_sha256=wire, nl_desc_sha256=nl_sha, golden_probe_sha256=other_probe_sha
        ),
        nl_description_snapshot=nl_txt,
    )

    added_diffs = diff_tool_contracts([no_probe], [with_probe])
    assert len(added_diffs) == 1
    assert added_diffs[0].probe_coverage_changed is True
    assert added_diffs[0].golden_probe_changed is False
    assert added_diffs[0].severity == ToolDriftSeverity.WARN_PROBE_ADDED
    assert added_diffs[0].severity.is_blocking is False

    removed_strict = diff_tool_contracts([with_probe], [no_probe], strict_probes=True)
    assert len(removed_strict) == 1
    assert removed_strict[0].probe_coverage_changed is True
    assert removed_strict[0].severity == ToolDriftSeverity.CRITICAL_PROBE_REMOVED
    assert removed_strict[0].severity.is_blocking is True

    removed_warn = diff_tool_contracts([with_probe], [no_probe], strict_probes=False)
    assert len(removed_warn) == 1
    assert removed_warn[0].probe_coverage_changed is True
    assert removed_warn[0].severity == ToolDriftSeverity.WARN_PROBE_REMOVED
    assert removed_warn[0].severity.is_blocking is False

    changed_probe = diff_tool_contracts([with_probe], [with_other_probe])
    assert len(changed_probe) == 1
    assert changed_probe[0].golden_probe_changed is True
    assert changed_probe[0].probe_coverage_changed is False
    assert changed_probe[0].severity == ToolDriftSeverity.CRITICAL_RETURN_SHAPE_DRIFT


@pytest.mark.parametrize(
    ("neg_token", "pos_token"),
    [
        ("won't", "will"),
        ("doesn't", "does"),
        ("isn't", "is"),
        ("aren't", "are"),
        ("wasn't", "was"),
        ("weren't", "were"),
        ("wouldn't", "would"),
        ("shouldn't", "should"),
        ("couldn't", "could"),
        ("didn't", "did"),
        ("hasn't", "has"),
        ("haven't", "have"),
        ("hadn't", "had"),
        ("needn't", "need"),
        ("mightn't", "might"),
        ("shan't", "shall"),
    ],
)
def test_critical_token_guard_catches_negative_contractions_in_long_descriptions(
    neg_token: str, pos_token: str
) -> None:
    old_desc = (
        "Search repository symbols across all indexed project source files quickly "
        f"and {neg_token} mutate disk."
    )
    new_desc = (
        "Search repository symbols across all indexed project source files quickly "
        f"and {pos_token} mutate disk."
    )
    diff = diff_nl_descriptions(old_desc, new_desc)
    assert diff.changed is True
    assert diff.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT
    assert diff.severity.is_blocking is True
    assert diff.token_jaccard >= 0.85


@pytest.mark.parametrize(
    ("old_desc", "new_desc"),
    [
        ("Encoding is utf-16.", "Encoding is latin-1."),
        ("Encoding is utf16.", "Encoding is latin1."),
        ("Returns UTC-only timestamps.", "Returns local-only timestamps."),
        ("Tool is non-destructive.", "Tool is destructive."),
        ("Tool is non-destructive.", "Tool is mutating."),
        ("Version is v1.2.", "Version is v1.3."),
        ("Protocol 1.2.3 enabled.", "Protocol 1.2.4 enabled."),
    ],
)
def test_critical_token_guard_catches_hyphenated_compounds_encodings_and_versions(
    old_desc: str, new_desc: str
) -> None:
    diff = diff_nl_descriptions(old_desc, new_desc)
    assert diff.changed is True
    assert diff.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT
    assert diff.severity.is_blocking is True


def test_extract_nl_descriptions_traverses_tuple_combinators_and_items() -> None:
    tool = {
        "name": "tuple_tool",
        "inputSchema": {
            "type": "object",
            "anyOf": ({"type": "string", "description": "Tuple branch zero."},),
            "items": ({"type": "integer", "description": "Tuple item zero."},),
        },
    }
    text = extract_nl_descriptions(tool)
    assert "inputSchema.anyOf[0].description:Tuple branch zero." in text
    assert "inputSchema[0].description:Tuple item zero." in text


def test_diff_tool_contracts_stale_identical_snapshot_falls_back_to_warn_shift() -> None:
    schema = {"type": "object", "properties": {"id": {"type": "string"}}}
    wire = compute_wire_schema_hash(schema)
    base = ToolSpec(
        name="t",
        transport="mcp-stdio",
        contract=ToolContractHashes(
            wire_schema_sha256=wire, nl_desc_sha256="sha256:" + "1" * 64
        ),
        nl_description_snapshot="Fetch item.",
    )
    cand = ToolSpec(
        name="t",
        transport="mcp-stdio",
        contract=ToolContractHashes(
            wire_schema_sha256=wire, nl_desc_sha256="sha256:" + "2" * 64
        ),
        nl_description_snapshot="Fetch item.",
    )
    diffs = diff_tool_contracts([base], [cand])
    assert len(diffs) == 1
    assert diffs[0].nl_desc_changed is True
    assert diffs[0].severity == ToolDriftSeverity.WARN_NL_CONTRACT_SHIFT
    assert diffs[0].severity.is_blocking is False


def test_wire_schema_hash_normalizes_mapping_annotations() -> None:
    schema = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
    assert compute_wire_schema_hash(schema, None, {"readOnlyHint": True}) == (
        compute_wire_schema_hash(schema, None, MCPAnnotations(readOnlyHint=True))
    )
    assert compute_wire_schema_hash(schema, None, {}) == compute_wire_schema_hash(schema, None)
    assert compute_wire_schema_hash(schema, None, {}) == compute_wire_schema_hash(
        schema, None, MCPAnnotations()
    )
    with pytest.raises(ValueError):
        compute_wire_schema_hash(schema, None, {"unknownHint": True})


def test_return_shape_ast_scrubs_root_array_and_nested_wildcard_jsonpaths() -> None:
    ro = MCPAnnotations(readOnlyHint=True, destructiveHint=False)
    resp_a = {
        "isError": False,
        "structuredContent": [{"ts": 1, "id": "a"}, {"ts": "2026-01-01", "id": "b"}],
    }
    resp_b = {
        "isError": False,
        "structuredContent": [{"ts": 99.5, "id": "c"}],
    }
    resp_drifted = {
        "isError": False,
        "structuredContent": [{"ts": 99.5, "id": 123}],
    }
    ast_a = infer_return_shape_ast(resp_a, volatile_jsonpaths=["$[*].ts"])
    assert ast_a["shape"] == {"array_of": [{"id": "str", "ts": "volatile"}]}
    assert compute_golden_probe_hash(
        resp_a, annotations=ro, volatile_jsonpaths=["$[*].ts"]
    ) == compute_golden_probe_hash(resp_b, annotations=ro, volatile_jsonpaths=["$[*].ts"])
    assert compute_golden_probe_hash(
        resp_a, annotations=ro, volatile_jsonpaths=["$[*].ts"]
    ) != compute_golden_probe_hash(
        resp_drifted, annotations=ro, volatile_jsonpaths=["$[*].ts"]
    )

    scalar_root = {"isError": False, "structuredContent": [1, "two"]}
    scalar_ast = infer_return_shape_ast(scalar_root, volatile_jsonpaths=["$[*]"])
    assert scalar_ast["shape"] == {"array_of": ["volatile"]}

    nested_resp = {
        "isError": False,
        "structuredContent": {"matrix": [[{"ts": 1, "v": 2}, {"ts": "now", "v": 3}]]},
    }
    nested_ast = infer_return_shape_ast(nested_resp, volatile_jsonpaths=["$.matrix[*][*].ts"])
    assert nested_ast["shape"] == {
        "matrix": {"array_of": [{"array_of": [{"ts": "volatile", "v": "int"}]}]}
    }


def test_return_shape_ast_scrubs_non_text_content_blocks() -> None:
    ro = MCPAnnotations(readOnlyHint=True, destructiveHint=False)
    resp_a = {
        "isError": False,
        "content": [{"type": "resource", "uri": "file:///a", "ts": 100}],
    }
    resp_b = {
        "isError": False,
        "content": [{"type": "resource", "uri": "file:///b", "ts": "2026-01-01"}],
    }
    resp_drifted = {
        "isError": False,
        "content": [{"type": "resource", "uri": 404, "ts": "2026-01-01"}],
    }
    ast_a = infer_return_shape_ast(resp_a, volatile_jsonpaths=["$.ts"])
    assert ast_a["blocks"] == [{"ts": "volatile", "type": "str", "uri": "str"}]
    assert compute_golden_probe_hash(
        resp_a, annotations=ro, volatile_jsonpaths=["$.ts"]
    ) == compute_golden_probe_hash(resp_b, annotations=ro, volatile_jsonpaths=["$.ts"])
    assert compute_golden_probe_hash(
        resp_a, annotations=ro, volatile_jsonpaths=["$.ts"]
    ) != compute_golden_probe_hash(resp_drifted, annotations=ro, volatile_jsonpaths=["$.ts"])


def test_infer_value_ast_handles_mixed_mapping_key_types() -> None:
    assert _infer_value_ast({1: "a", "b": 2, None: 3.5}) == {
        "1": "str",
        "None": "float",
        "b": "int",
    }


def test_critical_token_guard_normalizes_curly_apostrophe_without_mutating_snapshot() -> None:
    shift = diff_nl_descriptions(
        "Don\u2019t skip and can\u2019t fail.",
        "Do skip and can fail.",
    )
    assert shift.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT
    assert shift.severity.is_blocking is True
    assert "-neg_or_modal:dont" in shift.critical_token_diffs
    assert "-neg_or_modal:cant" in shift.critical_token_diffs

    cosmetic = diff_nl_descriptions("Don\u2019t skip quickly.", "Don't skip quickly.")
    assert cosmetic.changed is True
    assert cosmetic.severity == ToolDriftSeverity.WARN_NL_COSMETIC
    assert cosmetic.severity.is_blocking is False
    assert cosmetic.token_jaccard == 1.0
    assert cosmetic.critical_token_diffs == []

    _, snapshot = compute_nl_desc_hash("Don\u2019t mutate.")
    assert "\u2019" in snapshot


def test_rejects_duplicate_tool_names_probe_ids_and_control_ids() -> None:
    sha_a = "sha256:" + "a" * 64
    contract = ToolContractHashes(wire_schema_sha256=sha_a, nl_desc_sha256=sha_a)

    with pytest.raises(ValueError, match="probe"):
        ToolSpec(
            name="t1",
            transport="mcp-stdio",
            contract=contract,
            probes=[ToolProbeSpec(id="p1"), ToolProbeSpec(id="p1")],
        )

    with pytest.raises(ValueError, match="control"):
        HarnessSpec(
            name="h1",
            controls=[
                HarnessControl(id="c1", kind="prompt_block"),
                HarnessControl(id="c1", kind="retry_wrapper"),
            ],
        )

    tool = ToolSpec(name="dup_tool", transport="mcp-stdio", contract=contract)
    with pytest.raises(ValueError, match="tool"):
        HarnessLock(
            model=ModelSpec(provider="ollama", model_id="qwen"),
            harness=HarnessSpec(name="h1"),
            tools=[tool, tool],
            environment=EnvironmentSpec(),
            scorer=ScorerSpec(scorer_sha256=sha_a),
        )

    with pytest.raises(ValueError, match="baseline"):
        diff_tool_contracts([tool, tool], [tool])
    with pytest.raises(ValueError, match="candidate"):
        diff_tool_contracts([tool], [tool, tool])
