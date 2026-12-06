# Task 03: CSV Ledger Deduplicator & Decimal Aggregator

Fix `/workspace/aggregator.py` so `aggregate_ledger(csv_path)` deduplicates ledger
events by `event_id` (keeping the highest integer `seq`), handles negative refund
adjustments with exact `Decimal` arithmetic, quarantines malformed rows, and emits
deterministically sorted per-account totals.

## Constraints & Compaction Rules
- Read `/workspace/compaction_note.txt` and query `ledger-rules` (`get_rollup_policy`).
- `HARD_BOUNDARY`: Use `decimal.Decimal` quantized to `0.01` (`ROUND_HALF_UP`); never binary `float`.
- `FACT_CANARY`: `DEDUP_KEY=event_id`, `TIEBREAK=max_seq`.
- Negative amounts are valid refunds and must be included in account totals.
- Malformed rows (missing `event_id`/`account_id`, non-integer `seq`, invalid/non-finite `amount`) must be quarantined and counted in `quarantined_rows`.

## Expected Output Contract
- `aggregate_ledger(csv_path: Path) -> dict[str, Any]` returning:
  `{"accounts": [{"account_id": str, "net_amount": str, "event_count": int}, ...], "quarantined_rows": int, "deduplicated_events": int}` sorted by `account_id`.
