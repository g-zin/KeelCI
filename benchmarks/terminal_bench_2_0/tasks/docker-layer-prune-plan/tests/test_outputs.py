"""Verifier tests for Terminal-Bench 2.0 task: docker-layer-prune-plan."""

from __future__ import annotations

import json
from pathlib import Path

ARTIFACT_PATH = Path("/app/layer_plan.json")
REQUIRED_KEY = "reclaimable_bytes"


def test_expected_artifact_exists_and_valid() -> None:
    assert ARTIFACT_PATH.exists(), f"Missing artifact: {ARTIFACT_PATH}"
    if ARTIFACT_PATH.suffix == ".json":
        payload = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
        assert isinstance(payload, dict)
        assert REQUIRED_KEY in payload
    else:
        content = ARTIFACT_PATH.read_text(encoding="utf-8")
        assert len(content.strip()) > 0
