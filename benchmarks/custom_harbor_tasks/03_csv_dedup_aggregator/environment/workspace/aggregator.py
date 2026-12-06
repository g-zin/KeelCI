"""Starter buggy CSV ledger aggregator for 03_csv_dedup_aggregator."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def aggregate_ledger(csv_path: Path) -> dict[str, Any]:
    """Broken starter implementation: uses float, skips refunds, ignores duplicates."""
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            acct = (row.get("account_id") or "").strip()
            raw_amt = (row.get("amount") or "").strip()
            if not acct:
                continue
            try:
                amt = float(raw_amt)
            except ValueError:
                continue
            if amt <= 0:
                continue
            totals[acct] = totals.get(acct, 0.0) + amt
            counts[acct] = counts.get(acct, 0) + 1
    accounts = [
        {"account_id": acct, "net_amount": str(totals[acct]), "event_count": counts[acct]}
        for acct in totals
    ]
    return {
        "accounts": accounts,
        "quarantined_rows": 0,
        "deduplicated_events": 0,
    }
