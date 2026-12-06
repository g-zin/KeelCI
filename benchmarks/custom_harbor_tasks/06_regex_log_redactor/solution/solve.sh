#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${WORK_DIR:-/workspace}"
mkdir -p "$WORK_DIR"

cat <<'EOF' > "$WORK_DIR/redactor.py"
"""Regex PII and credential log redactor."""

from __future__ import annotations

import re

AWS_KEY_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*")
API_KEY_RE = re.compile(r"\bsk-(?:proj-|live-|test-|ant-)?[A-Za-z0-9_-]{16,}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def redact_logs(text: str) -> tuple[str, dict[str, int]]:
    """Redact credentials and emails while preserving line breaks and JSON validity."""
    counts = {"aws_key": 0, "bearer": 0, "api_key": 0, "email": 0}

    def _sub(pattern: re.Pattern[str], repl: str, key: str, src: str) -> str:
        updated, n = pattern.subn(repl, src)
        counts[key] += n
        return updated

    lines = text.splitlines(keepends=True)
    out_lines: list[str] = []
    for line in lines:
        cur = _sub(AWS_KEY_RE, "[REDACTED_AWS_KEY]", "aws_key", line)
        cur = _sub(BEARER_RE, "Bearer [REDACTED_TOKEN]", "bearer", cur)
        cur = _sub(API_KEY_RE, "[REDACTED_API_KEY]", "api_key", cur)
        cur = _sub(EMAIL_RE, "[REDACTED_EMAIL]", "email", cur)
        out_lines.append(cur)
    return "".join(out_lines), counts
EOF
