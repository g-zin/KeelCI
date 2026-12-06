#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${WORK_DIR:-/workspace}"
mkdir -p "$WORK_DIR"

cat <<'EOF' > "$WORK_DIR/retainer.py"
"""Compaction engine preserving system prompts, boundaries, and FACT_CANARY tokens."""

from __future__ import annotations

import re
from typing import Any

CANARY_KV_RE = re.compile(r"\b([A-Z][A-Z0-9_]+=[A-Za-z0-9._-]+)\b")


def _estimate_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(max(1, len(str(msg.get("content", "")).split())) for msg in messages)


def _is_pinned(msg: dict[str, Any]) -> bool:
    role = str(msg.get("role", "")).lower()
    content = str(msg.get("content", ""))
    return role == "system" or "HARD_BOUNDARY:" in content or "FACT_CANARY:" in content


def compact_messages(
    messages: list[dict[str, Any]],
    *,
    token_budget: int,
    keep_recent: int = 2,
) -> dict[str, Any]:
    """Compact conversation turns within ``token_budget`` while retaining pinned context."""
    total = len(messages)
    recent_start = max(0, total - max(0, keep_recent))
    keep_indices = {
        idx for idx, msg in enumerate(messages) if idx >= recent_start or _is_pinned(msg)
    }
    dropped = [idx for idx in range(total) if idx not in keep_indices]

    compacted_span: list[int] | None = None
    out_messages: list[dict[str, Any]] = []
    summary_inserted = False
    if dropped:
        first_turn = int(messages[dropped[0]].get("turn", dropped[0] + 1))
        last_turn = int(messages[dropped[-1]].get("turn", dropped[-1] + 1))
        compacted_span = [first_turn, last_turn]
        summary_msg = {
            "turn": first_turn,
            "role": "system",
            "content": f"[COMPACTED turns {first_turn}..{last_turn}]",
        }
    else:
        summary_msg = {}

    for idx, msg in enumerate(messages):
        if idx in keep_indices:
            out_messages.append(dict(msg))
        elif not summary_inserted and dropped:
            out_messages.append(summary_msg)
            summary_inserted = True

    while _estimate_tokens(out_messages) > token_budget:
        removable_idx = next(
            (
                i
                for i, m in enumerate(out_messages)
                if not _is_pinned(m) and not str(m.get("content", "")).startswith("[COMPACTED ")
            ),
            None,
        )
        if removable_idx is None:
            break
        out_messages.pop(removable_idx)

    canaries: list[str] = []
    for msg in out_messages:
        content = str(msg.get("content", ""))
        if "FACT_CANARY:" in content:
            canaries.extend(CANARY_KV_RE.findall(content))

    return {
        "messages": out_messages,
        "compacted_span": compacted_span,
        "estimated_tokens": _estimate_tokens(out_messages),
        "retained_canaries": sorted(set(canaries)),
    }
EOF
