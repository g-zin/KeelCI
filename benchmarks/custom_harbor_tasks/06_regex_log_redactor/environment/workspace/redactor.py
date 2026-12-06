"""Starter buggy log redactor for 06_regex_log_redactor."""

from __future__ import annotations


def redact_logs(text: str) -> tuple[str, dict[str, int]]:
    """Broken starter implementation: destroys line breaks and leaks secrets."""
    collapsed = " ".join(text.split())
    return collapsed, {"aws_key": 0, "bearer": 0, "api_key": 0, "email": 0}
