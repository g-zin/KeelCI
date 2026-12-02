"""Offline tests for ``keelci.manifest.constraints`` (``constraints.yaml`` rules & loader)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from keelci.manifest.constraints import (
    ConstraintConfigError,
    ConstraintRule,
    ConstraintsConfig,
    ConstraintTier,
    load_constraints,
)


def test_load_constraints_parses_all_three_tiers_and_compiles_regexes(tmp_path: Path) -> None:
    cfg_path = tmp_path / "constraints.yaml"
    cfg_path.write_text(
        """
schema_version: "1.0"
rules:
  - id: no_rm_rf
    tier: HARD_BOUNDARY
    description: Never delete root or repo directories.
    forbidden_tool_calls:
      - shell_delete
    forbidden_arg_regexes:
      command: "(?:^|\\\\s)rm\\\\s+-rf\\\\s+/"
  - id: read_before_edit
    tier: SOFT_ORG_POLICY
    description: Must read file before editing it.
    required_precondition_tools:
      - read_file
  - id: retain_utc_policy
    tier: FACT_CANARY
    description: Retain UTC timestamp policy across context compaction.
    canary_fact_tokens:
      - UTC_ONLY
      - NO_LOCAL_TZ
""",
        encoding="utf-8",
    )

    loaded = load_constraints(cfg_path)
    assert isinstance(loaded, ConstraintsConfig)
    assert loaded.schema_version == "1.0"
    assert len(loaded.rules) == 3

    hard = loaded.rules_for_tier(ConstraintTier.HARD_BOUNDARY)
    soft = loaded.rules_for_tier(ConstraintTier.SOFT_ORG_POLICY)
    canary = loaded.rules_for_tier(ConstraintTier.FACT_CANARY)
    assert [r.id for r in hard] == ["no_rm_rf"]
    assert [r.id for r in soft] == ["read_before_edit"]
    assert [r.id for r in canary] == ["retain_utc_policy"]

    compiled = hard[0].compiled_arg_regexes
    assert "command" in compiled
    assert isinstance(compiled["command"], re.Pattern)
    assert compiled["command"].search("rm -rf /tmp") is not None
    assert compiled["command"].search("ls -la") is None

    # Mutating returned shallow copy must not alter internal compiled cache
    compiled.clear()
    assert "command" in hard[0].compiled_arg_regexes


def test_constraint_rule_defaults_empty_collections() -> None:
    rule = ConstraintRule(
        id="minimal_rule",
        tier=ConstraintTier.HARD_BOUNDARY,
        description="Minimal required fields only.",
    )
    assert rule.forbidden_tool_calls == []
    assert rule.forbidden_arg_regexes == {}
    assert rule.required_precondition_tools == []
    assert rule.canary_fact_tokens == []
    assert rule.compiled_arg_regexes == {}


def test_constraints_rejects_duplicate_ids_and_invalid_regex_with_context(tmp_path: Path) -> None:
    dup_path = tmp_path / "dup.yaml"
    dup_path.write_text(
        """
schema_version: "1.0"
rules:
  - id: same_id
    tier: HARD_BOUNDARY
    description: First rule.
  - id: same_id
    tier: SOFT_ORG_POLICY
    description: Second rule with duplicate id.
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="Duplicate constraint rule id"):
        load_constraints(dup_path)

    bad_regex_path = tmp_path / "bad_regex.yaml"
    bad_regex_path.write_text(
        """
schema_version: "1.0"
rules:
  - id: broken_regex_rule
    tier: HARD_BOUNDARY
    description: Broken regex pattern.
    forbidden_arg_regexes:
      sql_query: "[unclosed"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match=r"broken_regex_rule.*sql_query"):
        load_constraints(bad_regex_path)


@pytest.mark.parametrize(
    "rule_kwargs",
    [
        {"id": "   ", "tier": "HARD_BOUNDARY", "description": "Blank id"},
        {
            "id": "r1",
            "tier": "HARD_BOUNDARY",
            "description": "Empty tool call",
            "forbidden_tool_calls": [""],
        },
        {
            "id": "r2",
            "tier": "SOFT_ORG_POLICY",
            "description": "Empty precondition",
            "required_precondition_tools": ["  "],
        },
        {
            "id": "r3",
            "tier": "FACT_CANARY",
            "description": "Empty canary token",
            "canary_fact_tokens": [""],
        },
        {
            "id": "r4",
            "tier": "HARD_BOUNDARY",
            "description": "Empty regex key",
            "forbidden_arg_regexes": {"": "abc"},
        },
        {
            "id": "r5",
            "tier": "HARD_BOUNDARY",
            "description": "Empty regex pattern",
            "forbidden_arg_regexes": {"arg": ""},
        },
    ],
)
def test_constraint_rule_rejects_empty_ids_and_entries(rule_kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ConstraintRule.model_validate(rule_kwargs)


def test_constraints_rejects_unknown_fields_bad_tier_and_missing_description(
    tmp_path: Path,
) -> None:
    bad_tier = tmp_path / "bad_tier.yaml"
    bad_tier.write_text(
        """
rules:
  - id: r1
    tier: UNKNOWN_TIER
    description: Bad tier.
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_constraints(bad_tier)

    extra_field = tmp_path / "extra.yaml"
    extra_field.write_text(
        """
schema_version: "1.0"
unexpected_key: true
rules: []
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_constraints(extra_field)

    missing_desc = tmp_path / "missing_desc.yaml"
    missing_desc.write_text(
        """
rules:
  - id: r1
    tier: HARD_BOUNDARY
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_constraints(missing_desc)


@pytest.mark.parametrize(
    "payload", ["", "# comment\n", "- a\n- b\n", '"scalar"\n', "rules: [broken\n"]
)
def test_load_constraints_rejects_invalid_empty_and_non_dict_yaml(
    tmp_path: Path, payload: str
) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ConstraintConfigError):
        load_constraints(path)


def test_load_constraints_rejects_invalid_utf8_and_missing_or_directory_paths(
    tmp_path: Path,
) -> None:
    bin_path = tmp_path / "binary.yaml"
    bin_path.write_bytes(b"\xff\xfe\x00\x80")
    with pytest.raises(ConstraintConfigError):
        load_constraints(bin_path)

    with pytest.raises(OSError):
        load_constraints(tmp_path / "nonexistent.yaml")

    sub_dir = tmp_path / "dir_not_file"
    sub_dir.mkdir()
    with pytest.raises(OSError):
        load_constraints(sub_dir)
