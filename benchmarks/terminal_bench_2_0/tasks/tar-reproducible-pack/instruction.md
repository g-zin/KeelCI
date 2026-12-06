# Task: tar-reproducible-pack

**Category:** `build-packaging`  
**Difficulty:** `medium`

## Objective
Create a deterministic, mtime-clamped gzip tarball at /app/dist/release.tar.gz with reproducible SHA-256.

## Verification Requirements
- Output artifact path: `/app/dist/manifest.json`
- Required verified field/marker: `tarball_sha256`
- Execute cleanly inside an isolated offline (`no-network`) container.
