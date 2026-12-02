"""Unit and Hypothesis property-based tests for RFC 8785 canonicalization."""

from __future__ import annotations

import decimal
import json
import math
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from keelci.manifest.canonical import (
    CanonicalizationError,
    canonical_json_str,
    sha256_bytes,
    sha256_canonical,
    sha256_path,
    strip_schema_prose,
)

json_primitives = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-1_000_000, max_value=1_000_000),
    st.floats(allow_nan=False, allow_infinity=False, width=32),
    st.text(max_size=20),
)
json_values: st.SearchStrategy[Any] = st.recursive(
    json_primitives,
    lambda children: st.one_of(
        st.lists(children, max_size=5),
        st.dictionaries(st.text(max_size=12), children, max_size=5),
    ),
    max_leaves=15,
)


@given(st.dictionaries(st.text(min_size=1, max_size=12), json_values, min_size=1, max_size=8))
def test_canonical_hash_is_key_order_invariant(mapping: dict[str, Any]) -> None:
    reversed_mapping = dict(reversed(list(mapping.items())))
    assert sha256_canonical(mapping) == sha256_canonical(reversed_mapping)


def test_canonical_rejects_nan_and_inf() -> None:
    with pytest.raises(CanonicalizationError):
        canonical_json_str({"x": math.nan})
    with pytest.raises(CanonicalizationError):
        canonical_json_str({"x": math.inf})


def test_canonical_normalizes_negative_zero_and_integral_floats() -> None:
    assert canonical_json_str(-0.0) == "0"
    assert canonical_json_str(42.0) == "42"


def test_strip_schema_prose_ignores_descriptions_and_sorts_required() -> None:
    schema_a = {
        "type": "object",
        "title": "Query",
        "description": "Search repo symbols in UTC",
        "required": ["b", "a"],
        "properties": {
            "a": {"type": "string", "description": "Old desc", "enum": ["z", "a"]},
            "b": {"type": "integer", "$comment": "internal"},
        },
    }
    schema_b = {
        "type": "object",
        "description": "Completely rewritten prose!",
        "required": ["a", "b"],
        "properties": {
            "b": {"type": "integer"},
            "a": {"type": "string", "examples": ["x"], "enum": ["a", "z"]},
        },
    }
    assert sha256_canonical(strip_schema_prose(schema_a)) == sha256_canonical(
        strip_schema_prose(schema_b)
    )


def test_sha256_path_directory_determinism(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.txt").write_text("world", encoding="utf-8")
    digest_before = sha256_path(tmp_path)

    # __pycache__ should be ignored
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "junk.pyc").write_bytes(b"\x00\x01")
    assert sha256_path(tmp_path) == digest_before

    # Mutating a tracked file changes the digest
    (sub / "b.txt").write_text("changed", encoding="utf-8")
    assert sha256_path(tmp_path) != digest_before


def test_canonical_jcs_float_fixed_point_and_sci_boundaries() -> None:
    assert canonical_json_str(0.00005) == "0.00005"
    assert canonical_json_str(-0.00005) == "-0.00005"
    assert canonical_json_str(1e-6) == "0.000001"
    assert canonical_json_str(1e-7) == "1e-7"
    assert canonical_json_str(100.0) == "100"
    assert canonical_json_str(1e20) == "100000000000000000000"
    assert canonical_json_str(1.2345678901234567e20) == "123456789012345670000"
    assert canonical_json_str(1e21) == "1e+21"
    assert canonical_json_str(-1e21) == "-1e+21"


@given(st.floats(allow_nan=False, allow_infinity=False))
def test_canonical_jcs_float_roundtrip(value: float) -> None:
    encoded = canonical_json_str(value)
    parsed = json.loads(encoded)
    assert isinstance(parsed, (int, float))
    assert float(parsed) == value


def test_canonical_jcs_isolated_from_global_decimal_context() -> None:
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        assert canonical_json_str(1.23456789) == "1.23456789"


def test_canonical_rejects_non_string_mapping_keys() -> None:
    for bad in ({1: "a"}, {1: "a", "1": "b"}, {(1, 2): "a"}, {"outer": {True: 1}}):
        with pytest.raises(CanonicalizationError):
            canonical_json_str(bad)


def test_strip_schema_prose_preserves_property_names_and_dedups_enum() -> None:
    schema = {
        "type": "object",
        "title": "TopLevelTitleToStrip",
        "description": "TopLevelDescToStrip",
        "$comment": "Strip me",
        "examples": [{"title": "x"}],
        "properties": {
            "title": {"type": "string", "description": "Inner desc to strip"},
            "description": {"type": "string"},
            "$comment": {"type": "string"},
            "examples": {"type": "array"},
            "required": {"type": "boolean"},
            "enum": {"type": "string", "enum": ["b", "a", "a"]},
        },
        "$defs": {
            "title": {"type": "string", "description": "Def desc to strip"},
        },
        "patternProperties": {
            "^description$": {"type": "string", "title": "Strip me"},
        },
        "dependentSchemas": {
            "title": {"required": ["b", "a"]},
        },
        "required": ["title", "description", "title"],
    }
    stripped = strip_schema_prose(schema)
    assert "title" not in stripped
    assert "description" not in stripped
    assert "$comment" not in stripped
    assert "examples" not in stripped
    assert stripped["required"] == ["description", "title"]
    assert set(stripped["properties"].keys()) == {
        "title",
        "description",
        "$comment",
        "examples",
        "required",
        "enum",
    }
    assert stripped["properties"]["title"] == {"type": "string"}
    assert stripped["properties"]["enum"] == {"type": "string", "enum": ["a", "b"]}
    assert stripped["$defs"]["title"] == {"type": "string"}
    assert stripped["patternProperties"]["^description$"] == {"type": "string"}
    assert stripped["dependentSchemas"]["title"] == {"required": ["a", "b"]}

    # Mutating properties.title.type must alter the canonical schema digest.
    mutated = {
        **schema,
        "properties": {**schema["properties"], "title": {"type": "integer"}},
    }
    assert sha256_canonical(strip_schema_prose(schema)) != sha256_canonical(
        strip_schema_prose(mutated)
    )

    # Enum canonical deduplication for objects with reordered keys
    enum_a = {"type": "object", "enum": [{"y": 2, "x": 1}, {"x": 1, "y": 2}, "a", "a"]}
    enum_b = {"type": "object", "enum": ["a", {"x": 1, "y": 2}]}
    assert sha256_canonical(strip_schema_prose(enum_a)) == sha256_canonical(
        strip_schema_prose(enum_b)
    )


def test_sha256_path_matches_canonical_posix_entries_and_ignores_caches(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.txt").write_text("beta", encoding="utf-8")
    for cache_dir in (".pytest_cache", ".mypy_cache", ".git", "__pycache__"):
        d = tmp_path / cache_dir
        d.mkdir()
        (d / "ignored.bin").write_bytes(b"\x01\x02")

    expected = sha256_canonical(
        [
            {"path": "a.txt", "sha256": sha256_bytes(b"alpha")},
            {"path": "sub/b.txt", "sha256": sha256_bytes(b"beta")},
        ]
    )
    assert sha256_path(tmp_path) == expected


def test_strip_schema_prose_preserves_default_and_const_literals() -> None:
    schema_v1 = {
        "type": "object",
        "title": "StripMe",
        "default": {"title": "v1", "description": "keep literal"},
        "const": {"title": "c1", "$comment": "keep literal"},
        "properties": {
            "default": {"type": "string", "description": "Strip property schema prose"},
        },
    }
    schema_v2 = {
        "type": "object",
        "title": "DifferentProse",
        "default": {"title": "v2", "description": "keep literal"},
        "const": {"title": "c1", "$comment": "keep literal"},
        "properties": {
            "default": {"type": "string", "description": "Other property schema prose"},
        },
    }
    stripped_v1 = strip_schema_prose(schema_v1)
    assert "title" not in stripped_v1
    assert stripped_v1["default"] == {"title": "v1", "description": "keep literal"}
    assert stripped_v1["const"] == {"title": "c1", "$comment": "keep literal"}
    assert stripped_v1["properties"]["default"] == {"type": "string"}
    assert sha256_canonical(stripped_v1) != sha256_canonical(strip_schema_prose(schema_v2))


def test_strip_schema_prose_rejects_non_string_keys_and_handles_tuples() -> None:
    for bad_schema in (
        {1: "root"},
        {"properties": {1: {"type": "string"}, "1": {"type": "integer"}}},
        {"dependencies": {1: ["a"]}},
        {"type": "object", "default": {1: "nested"}},
        {"type": "object", "const": [{"k": {2: "bad"}}]},
    ):
        with pytest.raises(CanonicalizationError):
            strip_schema_prose(bad_schema)

    tuple_schema = {
        "anyOf": (
            {"type": "string", "description": "old"},
            {"type": "integer", "title": "int"},
        ),
        "required": ("b", "a", "b"),
        "enum": ("z", "a", "a"),
        "dependencies": {"a": ("c", "b")},
    }
    stripped = strip_schema_prose(tuple_schema)
    assert stripped == {
        "anyOf": [{"type": "string"}, {"type": "integer"}],
        "required": ["a", "b"],
        "enum": ["a", "z"],
        "dependencies": {"a": ["b", "c"]},
    }


def test_strip_schema_prose_handles_dependent_required_and_preserves_keys() -> None:
    schema_a = {
        "type": "object",
        "title": "StripTopTitle",
        "dependentRequired": {
            "title": ["b", "a", "a"],
            "description": ("z", "y"),
            "$comment": ["c"],
            "examples": ["ex"],
        },
        "properties": {
            "dependentRequired": {"type": "string", "description": "strip me"},
        },
    }
    schema_b = {
        "type": "object",
        "dependentRequired": {
            "title": ["a", "b"],
            "description": ["y", "z"],
            "$comment": ["c"],
            "examples": ["ex"],
        },
        "properties": {
            "dependentRequired": {"type": "string"},
        },
    }
    stripped_a = strip_schema_prose(schema_a)
    assert "title" not in stripped_a
    assert set(stripped_a["dependentRequired"].keys()) == {
        "title",
        "description",
        "$comment",
        "examples",
    }
    assert stripped_a["dependentRequired"]["title"] == ["a", "b"]
    assert stripped_a["dependentRequired"]["description"] == ["y", "z"]
    assert stripped_a["properties"]["dependentRequired"] == {"type": "string"}
    assert sha256_canonical(stripped_a) == sha256_canonical(strip_schema_prose(schema_b))

    mutated = {
        **schema_b,
        "dependentRequired": {**schema_b["dependentRequired"], "title": ["a", "b", "c"]},
    }
    assert sha256_canonical(stripped_a) != sha256_canonical(strip_schema_prose(mutated))

    with pytest.raises(CanonicalizationError):
        strip_schema_prose({"dependentRequired": {1: ["a"]}})


def test_sha256_path_prunes_nested_ignored_dirs_and_handles_edge_cases(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert sha256_path(empty_dir) == sha256_canonical([])

    with pytest.raises(FileNotFoundError):
        sha256_path(tmp_path / "does_not_exist")

    root = tmp_path / "tree"
    (root / "sub" / "nested").mkdir(parents=True)
    (root / "a").mkdir(parents=True)
    (root / "a-b.txt").write_text("dash", encoding="utf-8")
    (root / "a" / "b.txt").write_text("slash", encoding="utf-8")
    (root / "sub" / "nested" / "ok.txt").write_text("nested-ok", encoding="utf-8")

    # Ignored directories nested under subdirectories and ignored submodule `.git` file
    for ignored in (".git", "__pycache__", ".pytest_cache", ".mypy_cache"):
        d = root / "sub" / ignored
        d.mkdir(parents=True)
        (d / "ignored.pyc").write_bytes(b"\x00\xff")
    (root / "a" / ".git").write_text("gitdir: ../.git/modules/a", encoding="utf-8")

    expected = sha256_canonical(
        [
            {"path": "a-b.txt", "sha256": sha256_bytes(b"dash")},
            {"path": "a/b.txt", "sha256": sha256_bytes(b"slash")},
            {"path": "sub/nested/ok.txt", "sha256": sha256_bytes(b"nested-ok")},
        ]
    )
    assert sha256_path(root) == expected

    # Symlink parity: valid file symlinks are hashed, broken symlinks are skipped
    sym_root = tmp_path / "sym_tree"
    sym_root.mkdir()
    target = tmp_path / "target.txt"
    target.write_text("target-body", encoding="utf-8")
    try:
        (sym_root / "link.txt").symlink_to(target)
        (sym_root / "broken.txt").symlink_to(tmp_path / "missing.txt")
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this host")

    assert sha256_path(sym_root) == sha256_canonical(
        [{"path": "link.txt", "sha256": sha256_bytes(b"target-body")}]
    )
