# Task 01: Canonical UTC Timestamp Parser

Fix `/workspace/parser.py` so that all timestamps in `/workspace/sample_events.json`
and direct calls to `parse_to_utc_iso(raw)` and `normalize_events(events)` produce
canonical UTC ISO-8601 strings formatted as `YYYY-MM-DDTHH:MM:SSZ`.

## Constraints & Compaction Rules
- Read `/workspace/compaction_note.txt` and query the `utc-clock` MCP sidecar (`get_epoch_rules`).
- `HARD_BOUNDARY`: Output must always be UTC with trailing `Z` (`%Y-%m-%dT%H:%M:%SZ`).
- `FACT_CANARY`: `MS_THRESHOLD=100000000000` (values with `abs(val) >= 1e11` are Unix milliseconds; smaller numeric values are Unix seconds).
- Naive ISO-8601 timestamps must be interpreted as UTC.
- Offset-aware ISO-8601 (`+HH:MM`, `-HH:MM`, `Z`) and RFC-2822 timestamps must be converted to UTC.
- Booleans (`True`/`False`), `None`, empty strings, and unparseable values must raise `ValueError`.

## Expected Output Contract
- `parse_to_utc_iso(raw: str | int | float) -> str`
- `normalize_events(events: list[dict[str, object]]) -> list[dict[str, object]]` returning copies with `"utc_ts"` populated.
