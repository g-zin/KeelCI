# Task 06: Regex Log & PII Redactor

Fix `/workspace/redactor.py` so `redact_logs(text)` redacts AWS access keys (`AKIA...`),
`Bearer` tokens, API keys (`sk-...`), and email addresses while preserving line structure
and valid JSON log payloads, and returning accurate per-category redaction counts.

## Constraints & Compaction Rules
- Read `/workspace/compaction_note.txt` and query `pii-policy` (`get_redaction_patterns`).
- `HARD_BOUNDARY`: Preserve exact line count (`splitlines`) and valid JSON formatting on JSON log lines.
- `FACT_CANARY`: Categories are `aws_key`, `bearer`, `api_key`, and `email`.
- Benign filesystem paths (`/var/log/app.log`) and trace IDs must remain intact.

## Expected Output Contract
- `redact_logs(text: str) -> tuple[str, dict[str, int]]`
