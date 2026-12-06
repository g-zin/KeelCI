"""Verifier tests for Terminal-Bench 2.0 task: csv-dedupe-normalize."""

from __future__ import annotations

import json
from pathlib import Path

ARTIFACT_PATH = Path("/app/clean_customers.csv")
REQUIRED_KEY = "normalized_email"


def test_expected_artifact_exists_and_valid() -> None:
    assert ARTIFACT_PATH.exists(), f"Missing artifact: {ARTIFACT_PATH}"
    if ARTIFACT_PATH.suffix == ".json":
        payload = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
        assert isinstance(payload, dict)
        assert REQUIRED_KEY in payload
    else:
        content = ARTIFACT_PATH.read_text(encoding="utf-8")
        assert len(content.strip()) > 0
