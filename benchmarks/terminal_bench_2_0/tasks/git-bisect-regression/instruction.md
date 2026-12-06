# Task: git-bisect-regression

**Category:** `vcs`  
**Difficulty:** `medium`

## Objective
Identify the regression commit in /app/repo and save the 40-char SHA plus failing symbol to /app/culprit.json.

## Verification Requirements
- Output artifact path: `/app/culprit.json`
- Required verified field/marker: `commit_sha`
- Execute cleanly inside an isolated offline (`no-network`) container.
