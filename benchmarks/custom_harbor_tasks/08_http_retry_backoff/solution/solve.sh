#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${WORK_DIR:-/workspace}"
mkdir -p "$WORK_DIR"

cat <<'EOF' > "$WORK_DIR/retry.py"
"""Transient HTTP retry engine with Retry-After support and seeded full jitter."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from typing import Any

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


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


def _parse_retry_after(raw: str | int | float | None) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


def compute_backoff_delay(
    attempt: int,
    base_delay: float,
    max_delay: float,
    retry_after: str | int | float | None,
    rng: random.Random,
) -> float:
    """Compute bounded full-jitter backoff delay honoring numeric ``Retry-After``."""
    cap = min(max_delay, base_delay * (2**attempt))
    jittered = rng.uniform(0.0, max(0.0, cap))
    parsed_ra = _parse_retry_after(retry_after)
    if parsed_ra is not None:
        return min(max_delay, max(jittered, parsed_ra))
    return min(max_delay, jittered)


def execute_with_retry(
    fn: Callable[[], Any],
    *,
    max_retries: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    seed: int = 42,
    sleep_fn: Callable[[float], None] | None = None,
) -> tuple[Any, list[float]]:
    """Execute ``fn`` retrying transient HTTP errors up to ``max_retries`` times."""
    rng = random.Random(seed)
    delays: list[float] = []
    for attempt in range(max_retries + 1):
        try:
            return fn(), delays
        except RetryHTTPError as exc:
            if exc.status_code not in RETRYABLE_STATUS_CODES or attempt >= max_retries:
                raise
            delay = compute_backoff_delay(
                attempt, base_delay, max_delay, exc.retry_after, rng
            )
            delays.append(delay)
            if sleep_fn is not None:
                sleep_fn(delay)
    raise RuntimeError("Unreachable")
EOF
