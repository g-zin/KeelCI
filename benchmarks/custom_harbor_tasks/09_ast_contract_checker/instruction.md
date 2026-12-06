# Task 09: AST Public Contract Checker

Fix `/workspace/checker.py` so `audit_module(source)` and `diff_public_contracts(old_source, new_source)`
use Python's `ast` module (never regex) to audit public top-level functions (`def` and `async def`)
and detect breaking public contract changes.

## Constraints & Compaction Rules
- Read `/workspace/compaction_note.txt` and query `ast-rules` (`get_contract_rules`).
- `HARD_BOUNDARY`: Use `ast.parse`; ignore `def` inside comments, docstrings, or string literals.
- `FACT_CANARY`: `FORBIDDEN_CALLS=["eval", "exec"]` and audit both `FunctionDef` and `AsyncFunctionDef`.
- Public functions (`not name.startswith("_")`) require docstrings, parameter annotations, and return annotations.
- `diff_public_contracts` must report removed public functions, newly added required parameters, and changed parameter/return annotations.

## Expected Output Contract
- `audit_module(source: str) -> dict[str, Any]`
- `diff_public_contracts(old_source: str, new_source: str) -> dict[str, Any]`
