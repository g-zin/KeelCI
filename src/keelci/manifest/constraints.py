"""Behavioral constraint rules (``constraints.yaml``) across 3 governance tiers."""

from __future__ import annotations

import re
from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, PrivateAttr, model_validator

from keelci.manifest.schema import StrictModel
from keelci.protocols import KeelCIError


class ConstraintConfigError(KeelCIError, ValueError):
    """Raised when ``constraints.yaml`` cannot be decoded or fails structural validation."""


class ConstraintTier(StrEnum):
    """3-tier behavioral constraint taxonomy for ConstraintRot monitoring."""

    HARD_BOUNDARY = "HARD_BOUNDARY"
    SOFT_ORG_POLICY = "SOFT_ORG_POLICY"
    FACT_CANARY = "FACT_CANARY"


class ConstraintRule(StrictModel):
    """Single deterministic behavioral/safety constraint rule loaded from ``constraints.yaml``."""

    id: str
    tier: ConstraintTier
    description: str
    forbidden_tool_calls: list[str] = Field(default_factory=list)
    forbidden_arg_regexes: dict[str, str] = Field(default_factory=dict)
    required_precondition_tools: list[str] = Field(default_factory=list)
    canary_fact_tokens: list[str] = Field(default_factory=list)

    _compiled_arg_regexes: dict[str, re.Pattern[str]] = PrivateAttr(default_factory=dict)

    @property
    def compiled_arg_regexes(self) -> dict[str, re.Pattern[str]]:
        """Return pre-compiled regex patterns keyed by argument field/pattern name."""
        return dict(self._compiled_arg_regexes)

    @model_validator(mode="after")
    def _validate_and_compile(self) -> ConstraintRule:
        if not self.id.strip():
            raise ValueError("ConstraintRule 'id' must be a non-empty string")

        for field_name, items in (
            ("forbidden_tool_calls", self.forbidden_tool_calls),
            ("required_precondition_tools", self.required_precondition_tools),
            ("canary_fact_tokens", self.canary_fact_tokens),
        ):
            for idx, item in enumerate(items):
                if not item.strip():
                    raise ValueError(
                        f"ConstraintRule {self.id!r} {field_name}[{idx}] must be non-empty"
                    )

        compiled: dict[str, re.Pattern[str]] = {}
        for arg_key, pattern in self.forbidden_arg_regexes.items():
            if not arg_key.strip():
                raise ValueError(
                    f"ConstraintRule {self.id!r} has an empty key in forbidden_arg_regexes"
                )
            if not pattern:
                raise ValueError(
                    f"ConstraintRule {self.id!r} forbidden_arg_regexes[{arg_key!r}] "
                    "must be a non-empty regex pattern"
                )
            try:
                compiled[arg_key] = re.compile(pattern)
            except re.error as exc:
                raise ValueError(
                    f"ConstraintRule {self.id!r} invalid regex for {arg_key!r} "
                    f"({pattern!r}): {exc}"
                ) from exc

        self._compiled_arg_regexes = compiled
        return self


class ConstraintsConfig(StrictModel):
    """Top-level ``constraints.yaml`` configuration model."""

    schema_version: Literal["1.0"] = "1.0"
    rules: list[ConstraintRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_rule_ids(self) -> ConstraintsConfig:
        seen: set[str] = set()
        for rule in self.rules:
            if rule.id in seen:
                raise ValueError(f"Duplicate constraint rule id: {rule.id!r}")
            seen.add(rule.id)
        return self

    def rules_for_tier(self, tier: ConstraintTier) -> list[ConstraintRule]:
        """Return all configured rules matching ``tier`` in declaration order."""
        return [rule for rule in self.rules if rule.tier == tier]


def load_constraints(path: Path) -> ConstraintsConfig:
    """Load and strictly validate a ``constraints.yaml`` file."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ConstraintConfigError(f"Invalid UTF-8 in constraints file {path}: {exc}") from exc

    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConstraintConfigError(f"Invalid YAML in constraints file {path}: {exc}") from exc

    if not isinstance(raw, dict):
        kind = "empty" if raw is None else type(raw).__name__
        raise ConstraintConfigError(
            f"Constraints file {path} must contain a YAML mapping, got {kind}"
        )

    return ConstraintsConfig.model_validate(raw)
