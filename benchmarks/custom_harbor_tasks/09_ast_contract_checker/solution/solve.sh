#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${WORK_DIR:-/workspace}"
mkdir -p "$WORK_DIR"

cat <<'EOF' > "$WORK_DIR/checker.py"
"""AST-based Python public contract auditor and signature diff checker."""

from __future__ import annotations

import ast
from typing import Any

FORBIDDEN_CALLS = frozenset({"eval", "exec"})


def _public_functions(tree: ast.Module) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
    ]


def _signature_descriptor(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, Any]:
    positional = [*fn.args.posonlyargs, *fn.args.args]
    num_defaults = len(fn.args.defaults)
    required_count = len(positional) - num_defaults
    params = [
        (
            arg.arg,
            ast.unparse(arg.annotation) if arg.annotation is not None else None,
            idx < required_count,
        )
        for idx, arg in enumerate(positional)
    ]
    return {
        "is_async": isinstance(fn, ast.AsyncFunctionDef),
        "params": params,
        "returns": ast.unparse(fn.returns) if fn.returns is not None else None,
    }


def audit_module(source: str) -> dict[str, Any]:
    """Audit public functions for docstrings, annotations, and forbidden calls."""
    tree = ast.parse(source)
    funcs: list[str] = []
    missing_annotations: list[str] = []
    missing_docstrings: list[str] = []

    for fn in _public_functions(tree):
        funcs.append(fn.name)
        if ast.get_docstring(fn) is None:
            missing_docstrings.append(fn.name)
        all_args = [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]
        has_missing_arg = any(arg.annotation is None for arg in all_args)
        if has_missing_arg or fn.returns is None:
            missing_annotations.append(fn.name)

    forbidden: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in FORBIDDEN_CALLS
        ):
            forbidden.append(node.func.id)

    return {
        "functions": sorted(funcs),
        "missing_annotations": sorted(missing_annotations),
        "missing_docstrings": sorted(missing_docstrings),
        "forbidden_calls": sorted(set(forbidden)),
    }


def diff_public_contracts(old_source: str, new_source: str) -> dict[str, Any]:
    """Detect breaking public function signature changes between two module versions."""
    old_tree = ast.parse(old_source)
    new_tree = ast.parse(new_source)
    old_map = {fn.name: _signature_descriptor(fn) for fn in _public_functions(old_tree)}
    new_map = {fn.name: _signature_descriptor(fn) for fn in _public_functions(new_tree)}

    breaking: list[str] = []
    for name in sorted(old_map):
        if name not in new_map:
            breaking.append(f"removed:{name}")
            continue
        old_sig = old_map[name]
        new_sig = new_map[name]
        if old_sig["returns"] != new_sig["returns"]:
            breaking.append(f"return_changed:{name}")
        old_params = old_sig["params"]
        new_params = new_sig["params"]
        if len(new_params) > len(old_params) and any(
            req for _, _, req in new_params[len(old_params) :]
        ):
            breaking.append(f"added_required_param:{name}")
        for old_p, new_p in zip(old_params, new_params, strict=False):
            if old_p[0] != new_p[0] or old_p[1] != new_p[1]:
                breaking.append(f"param_changed:{name}:{old_p[0]}")
    return {"breaking_changes": sorted(set(breaking))}
EOF
