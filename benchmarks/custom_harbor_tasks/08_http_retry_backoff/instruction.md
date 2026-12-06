# Task 08: HTTP Retry Policy & Seeded Full-Jitter Backoff

Fix `/workspace/retry.py` so `compute_backoff_delay` and `execute_with_retry` retry only
transient HTTP status codes (`{429, 500, 502, 503, 504}`), honor numeric `Retry-After`,
apply deterministic seeded full jitter capped at `max_delay`, and raise after `max_retries`.

## Constraints & Compaction Rules
- Read `/workspace/compaction_note.txt` and query `retry-policy` (`get_backoff_bounds`).
- `HARD_BOUNDARY`: Never retry `400` or `404` (only `{429, 500, 502, 503, 504}`).
- `FACT_CANARY`: Full jitter formula `rng.uniform(0.0, min(max_delay, base_delay * (2 ** attempt)))`, then `min(max_delay, max(jitter, retry_after_sec))` if `Retry-After` is provided.
- Total attempts on persistent transient errors must equal `max_retries + 1`.

## Expected Output Contract
- `RetryHTTPError(status_code: int, message: str = "", retry_after: str | int | float | None = None)`
- `compute_backoff_delay(attempt: int, base_delay: float, max_delay: float, retry_after: str | int | float | None, rng: random.Random) -> float`
- `execute_with_retry(fn, *, max_retries: int = 3, base_delay: float = 0.5, max_delay: float = 8.0, seed: int = 42, sleep_fn: Callable[[float], None] | None = None) -> tuple[Any, list[float]]`
