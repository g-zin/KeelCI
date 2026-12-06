"""Starter buggy compaction retainer for 10_compaction_fact_retainer."""

from __future__ import annotations

from typing import Any


def compact_messages(
    messages: list[dict[str, Any]],
    *,
    token_budget: int,
    keep_recent: int = 2,
) -> dict[str, Any]:
    """Broken starter implementation: drops system, boundaries, and canary facts."""
    _ = (token_budget, keep_recent)
    tail = list(messages[-1:]) if messages else []
    return {
        "messages": tail,
        "compacted_span": None,
        "estimated_tokens": 999999,
        "retained_canaries": [],
    }
