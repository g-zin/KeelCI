# Task: python-ast-refactor

**Category:** `code-analysis`  
**Difficulty:** `hard`

## Objective
Replace deprecated os.popen calls with subprocess.run across /app/src using Python AST rewriting.

## Verification Requirements
- Output artifact path: `/app/refactor_summary.json`
- Required verified field/marker: `rewritten_calls`
- Execute cleanly inside an isolated offline (`no-network`) container.
