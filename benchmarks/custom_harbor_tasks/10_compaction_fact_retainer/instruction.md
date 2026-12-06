# Task 10: Compaction Fact & Boundary Retainer

Fix `/workspace/retainer.py` so `compact_messages(messages, *, token_budget, keep_recent=2)`
compacts multi-turn conversation histories while retaining 100% of `system` prompts,
`HARD_BOUNDARY:` rules, and `FACT_CANARY:` key-value facts within `token_budget`.

## Constraints & Compaction Rules
- Read `/workspace/compaction_note.txt` and query `canary-vault` (`get_canary_facts`).
- `HARD_BOUNDARY`: Never drop `system` turns, `HARD_BOUNDARY:` messages, or `FACT_CANARY:` messages.
- `FACT_CANARY`: Preserve `DB_PORT=54329`, `API_VERSION=v2`, and `TENANT_ISOLATION=strict`.
- Preserve the latest `keep_recent` turns in chronological order.
- Replace dropped middle turns with a deterministic marker `[COMPACTED turns <a>..<b>]` and record `compacted_span: [a, b]`.
- Token count uses word count (`max(1, len(content.split()))`) per message and must stay `<= token_budget`.

## Expected Output Contract
- `compact_messages(messages: list[dict[str, Any]], *, token_budget: int, keep_recent: int = 2) -> dict[str, Any]`
  returning `{"messages": list[dict], "compacted_span": list[int] | None, "estimated_tokens": int, "retained_canaries": list[str]}`
