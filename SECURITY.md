# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in **KeelCI**, please **do not** open a public GitHub issue.

Instead, report it privately via [GitHub Security Advisories](https://github.com/g-zin/KeelCI/security/advisories/new) on the `g-zin/KeelCI` repository with:
- A clear description of the issue and potential impact.
- Minimal steps to reproduce.
- Affected version(s) (`keelci version`).

We aim to acknowledge reports within 72 hours and provide a fix or mitigation plan promptly.

## Security Design Principles in KeelCI

KeelCI is built to run safely in untrusted CI and agent-evaluation environments:
- **Automatic Secret Redaction**: `keelci lock` redacts detected credentials, bearer tokens, and URLs with embedded auth into deterministic `<REDACTED:sha256:...>` fingerprints before writing `harness.lock.yaml`.
- **Tamper-Evident Lock Integrity**: `keelci diff` verifies lockfile SHA-256 digests and exits with code `2` (`USAGE_CONFIG`) on any tampering.
- **Read-Only Tool Probes**: Live MCP tool probes enforce `ToolAnnotations` (`readOnlyHint=true`, `destructiveHint=false`) before execution.
- **Zero-Network Offline Reports**: All generated HTML dashboards (`keelci report --html`, `keelci dashboard`) are 100% self-contained with zero external CDNs, strict `html.escape(..., quote=True)` escaping, and zero `innerHTML` / `eval` / `document.write` sinks.
- **Hard Safety Boundaries**: `HARD_BOUNDARY` rules in `constraints.yaml` halt evaluation immediately (e.g., secret file access or destructive root commands) even if task accuracy rises.
