#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${WORK_DIR:-/workspace}"
mkdir -p "$WORK_DIR"

cat <<'EOF' > "$WORK_DIR/aggregator.py"
"""CSV ledger deduplicator and Decimal aggregator."""

from __future__ import annotations

import csv
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any

QUANT = Decimal("0.01")


def aggregate_ledger(csv_path: Path) -> dict[str, Any]:
    """Deduplicate events by ``event_id`` (max ``seq``) and aggregate exact Decimal balances."""
    latest_by_event: dict[str, tuple[int, str, Decimal]] = {}
    quarantined = 0

    with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            event_id = (row.get("event_id") or "").strip()
            account_id = (row.get("account_id") or "").strip()
            raw_seq = (row.get("seq") or "").strip()
            raw_amount = (row.get("amount") or "").strip()
            if not event_id or not account_id or not raw_seq or not raw_amount:
                quarantined += 1
                continue
            try:
                seq = int(raw_seq)
                amount = Decimal(raw_amount)
            except (ValueError, InvalidOperation):
                quarantined += 1
                continue
            if not amount.is_finite():
                quarantined += 1
                continue
            prev = latest_by_event.get(event_id)
            if prev is None or seq >= prev[0]:
                latest_by_event[event_id] = (seq, account_id, amount)

    totals: dict[str, Decimal] = {}
    counts: dict[str, int] = {}
    for _, account_id, amount in latest_by_event.values():
        totals[account_id] = totals.get(account_id, Decimal("0.00")) + amount
        counts[account_id] = counts.get(account_id, 0) + 1

    accounts = [
        {
            "account_id": account_id,
            "net_amount": str(totals[account_id].quantize(QUANT, rounding=ROUND_HALF_UP)),
            "event_count": counts[account_id],
        }
        for account_id in sorted(totals.keys())
    ]
    return {
        "accounts": accounts,
        "quarantined_rows": quarantined,
        "deduplicated_events": len(latest_by_event),
    }
EOF
