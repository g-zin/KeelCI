"""Starter buggy HTTP retry engine for 08_http_retry_backoff."""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any


class RetryHTTPError(Exception):
    """HTTP error carrying status code and optional Retry-After header."""

    def __init__(
        self,
        status_code: int,
        message: str = "",
        retry_after: str | int | float | None = None,
    ) -> None:
        super().__init__(message or f"HTTP {status_code}")
        self.status_code = status_code
        self.retry_after = retry_after


def compute_backoff_delay(
    attempt: int,
    base_delay: float,
    max_delay: float,
    retry_after: str | int | float | None,
    rng: random.Random,
) -> float:
    """Broken starter implementation: ignores cap, Retry-After, and seeded RNG."""
    _ = (attempt, base_delay, max_delay, retry_after, rng)
    return 100.0 + random.random()


def execute_with_retry(
    fn: Callable[[], Any],
    *,
    max_retries: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    seed: int = 42,
    sleep_fn: Callable[[float], None] | None = None,
) -> tuple[Any, list[float]]:
    """Broken starter implementation: retries 400/404 and runs wrong attempt count."""
    rng = random.Random(seed)
    delays: list[float] = []
    for attempt in range(max_retries):
        try:
            return fn(), delays
        except RetryHTTPError as exc:
            if attempt == max_retries - 1:
                raise
            delay = compute_backoff_delay(attempt, base_delay, max_delay, exc.retry_after, rng)
            delays.append(delay)
            if sleep_fn is not None:
                sleep_fn(delay)
    raise RuntimeError("Unreachable")
