# Task: makefile-parallel-race

**Category:** `build-packaging`  
**Difficulty:** `hard`

## Objective
Fix missing order-only directory prerequisites in /app/Makefile so make -j8 builds cleanly from clean state.

## Verification Requirements
- Output artifact path: `/app/build_race.json`
- Required verified field/marker: `parallel_ok`
- Execute cleanly inside an isolated offline (`no-network`) container.
