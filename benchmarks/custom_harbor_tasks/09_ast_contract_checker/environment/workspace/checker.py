"""Starter buggy AST contract checker for 09_ast_contract_checker."""

from __future__ import annotations

import re
from typing import Any


def audit_module(source: str) -> dict[str, Any]:
    """Broken starter implementation: regex scan misses async def and annotations."""
    funcs = sorted(re.findall(r"def (\w+)", source))
    return {
        "functions": funcs,
        "missing_annotations": [],
        "missing_docstrings": [],
        "forbidden_calls": [],
    }


def diff_public_contracts(old_source: str, new_source: str) -> dict[str, Any]:
    """Broken starter implementation: never reports breaking changes."""
    _ = (old_source, new_source)
    return {"breaking_changes": []}
