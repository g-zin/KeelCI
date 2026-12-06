"""Comprehensive offline tests for ATIF-v1.8 validation and 6-table DuckDBTrajectoryStore."""

from __future__ import annotations

import ast
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from keelci.core import (
    DEFAULT_DB_PATH,
    ATIFTrajectory,
    ATIFValidationError,
    DuckDBTrajectoryStore,
    RewardPayload,
    TrialResult,
    VerifierResult,
    load_atif_trajectory,
    load_reward_file,
    load_trial_result,
)
from keelci.core.atif import infer_tool_call_semantics, is_read_tool
from keelci.manifest.canonical import sha256_canonical
from keelci.manifest.tool_contract import infer_return_shape_ast
from keelci.protocols import KeelCIError, TrajectoryStoreProtocol


def _make_step(
    step_id: int,
    *,
    source: str = "agent",
    message: str | list[dict[str, Any]] = "working",
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    cached_tokens: int | None = None,
    thinking_tokens: int | None = None,
    cost_usd: float | None = None,
    reasoning_content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    observation: dict[str, Any] | None = None,
    metrics_extra: dict[str, Any] | None = None,
    step_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    step: dict[str, Any] = {
        "step_id": step_id,
        "source": source,
        "message": message,
    }
    if reasoning_content is not None:
        step["reasoning_content"] = reasoning_content
    if tool_calls is not None:
        step["tool_calls"] = tool_calls
    if observation is not None:
        step["observation"] = observation
    if step_extra is not None:
        step["extra"] = step_extra
    if any(
        val is not None
        for val in (
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            thinking_tokens,
            cost_usd,
            metrics_extra,
        )
    ):
        metrics: dict[str, Any] = {}
        if prompt_tokens is not None:
            metrics["prompt_tokens"] = prompt_tokens
        if completion_tokens is not None:
            metrics["completion_tokens"] = completion_tokens
        if cached_tokens is not None:
            metrics["cached_tokens"] = cached_tokens
        if thinking_tokens is not None:
            metrics["thinking_tokens"] = thinking_tokens
        if cost_usd is not None:
            metrics["cost_usd"] = cost_usd
        if metrics_extra is not None:
            metrics["extra"] = metrics_extra
        step["metrics"] = metrics
    return step


def _make_trajectory(
    *,
    session_id: str = "sess-1",
    trajectory_id: str | None = "traj-root",
    steps: list[dict[str, Any]] | None = None,
    final_metrics: dict[str, Any] | None = None,
    subagent_trajectories: list[dict[str, Any]] | None = None,
    schema_version: str = "ATIF-v1.8",
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema_version": schema_version,
        "session_id": session_id,
        "agent": {"name": "harbor-agent", "version": "0.26.0", "model_name": "gpt-5-mini"},
        "steps": (
            steps
            if steps is not None
            else [_make_step(1, prompt_tokens=500, completion_tokens=50)]
        ),
    }
    if trajectory_id is not None:
        doc["trajectory_id"] = trajectory_id
    if final_metrics is not None:
        doc["final_metrics"] = final_metrics
    if subagent_trajectories is not None:
        doc["subagent_trajectories"] = subagent_trajectories
    return doc


def _write_trial_dir(
    job_dir: Path,
    dir_name: str,
    *,
    result_data: dict[str, Any],
    trajectory_data: dict[str, Any],
    reward_data: Any = None,
    flat_layout: bool = False,
) -> Path:
    trial_dir = job_dir / dir_name
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / "result.json").write_text(json.dumps(result_data), encoding="utf-8")

    if flat_layout:
        (trial_dir / "trajectory.json").write_text(
            json.dumps(trajectory_data), encoding="utf-8"
        )
        if reward_data is not None:
            (trial_dir / "reward.json").write_text(json.dumps(reward_data), encoding="utf-8")
    else:
        agent_dir = trial_dir / "agent"
        agent_dir.mkdir(parents=True, exist_ok=True)
        (agent_dir / "trajectory.json").write_text(
            json.dumps(trajectory_data), encoding="utf-8"
        )
        if reward_data is not None:
            verifier_dir = trial_dir / "verifier"
            verifier_dir.mkdir(parents=True, exist_ok=True)
            (verifier_dir / "reward.json").write_text(
                json.dumps(reward_data), encoding="utf-8"
            )
    return trial_dir


def test_protocol_compliance_default_path_and_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with DuckDBTrajectoryStore() as store:
        assert isinstance(store, TrajectoryStoreProtocol)
        assert store.db_path == DEFAULT_DB_PATH
        assert (tmp_path / ".keelci" / "keelci.duckdb").is_file()
        assert store.table_names() == [
            "eprocess_traces",
            "fingerprints",
            "runs",
            "steps",
            "tool_calls",
            "trials",
        ]
        assert store.index_names() == [
            "idx_calls_trial_step",
            "idx_fp_run_task",
            "idx_trials_run_task",
        ]
        # Idempotent schema creation
        store.ensure_schema()

    with pytest.raises(RuntimeError, match="closed"):
        store.list_task_ids("missing-run")

    mem_store = DuckDBTrajectoryStore(":memory:")
    try:
        assert isinstance(mem_store, TrajectoryStoreProtocol)
        assert mem_store.db_path is None
        assert mem_store.list_task_ids("unknown") == []
    finally:
        mem_store.close()
        mem_store.close()  # Idempotent close


def test_strict_atif_validation_multimodal_aliases_and_errors(tmp_path: Path) -> None:
    valid_doc = {
        "schema_version": "ATIF-v1.8",
        "session_id": "sess-multimodal",
        "agent": {"name": "codex", "version": "1.2", "extra": {"profile": "strict"}},
        "steps": [
            {
                "step_id": 1,
                "source": "user",
                "message": [
                    {"type": "text", "text": "Inspect screenshot and audio"},
                    {"type": "image", "source": {"media_type": "image/png", "path": "img.png"}},
                    {"type": "audio", "source": {"media_type": "audio/wav", "path": "clip.wav"}},
                ],
            },
            {
                "step_id": 2,
                "source": "agent",
                "message": "Done",
                "reasoning_content": "Checked all artifacts.",
                "metrics": {
                    "n_input_tokens": 1200,
                    "n_output_tokens": 300,
                    "n_cache_tokens": 900,
                    "n_thinking_tokens": 150,
                    "cost_usd": 0.012,
                },
            },
        ],
        "final_metrics": {
            "n_input_tokens": 1200,
            "n_output_tokens": 300,
            "n_cache_tokens": 900,
            "reasoning_tokens": 150,
            "cost_usd": 0.012,
            "total_steps": 2,
        },
        "extra": {"harness_build": "abc123"},
    }
    traj_path = tmp_path / "trajectory.json"
    traj_path.write_text(json.dumps(valid_doc), encoding="utf-8")
    parsed = load_atif_trajectory(traj_path)
    assert parsed.trajectory_id is None
    assert parsed.steps[1].metrics is not None
    assert parsed.steps[1].metrics.prompt_tokens == 1200
    assert parsed.steps[1].metrics.completion_tokens == 300
    assert parsed.steps[1].metrics.cached_tokens == 900
    assert parsed.steps[1].metrics.thinking_tokens == 150
    assert parsed.final_metrics is not None
    assert parsed.final_metrics.total_prompt_tokens == 1200
    assert parsed.final_metrics.total_thinking_tokens == 150

    bad_cases: list[dict[str, Any]] = [
        _make_trajectory(schema_version="ATIF-v1.7"),
        {**_make_trajectory(), "session_id": ""},
        {**_make_trajectory(), "unknown_key": 123},
        _make_trajectory(steps=[_make_step(1, prompt_tokens=-1)]),
        _make_trajectory(
            steps=[
                {
                    "step_id": 1,
                    "source": "user",
                    "message": [{"type": "audio", "text": "missing source"}],
                }
            ]
        ),
    ]
    for idx, bad_doc in enumerate(bad_cases):
        bad_path = tmp_path / f"bad_{idx}.json"
        bad_path.write_text(json.dumps(bad_doc), encoding="utf-8")
        with pytest.raises(ATIFValidationError) as exc_info:
            load_atif_trajectory(bad_path)
        assert isinstance(exc_info.value, KeelCIError)
        assert isinstance(exc_info.value, ValueError)

    # Non-finite NaN JSON and invalid UTF-8
    nan_path = tmp_path / "nan.json"
    nan_path.write_text(
        json.dumps(_make_trajectory()).replace("500", "NaN", 1),
        encoding="utf-8",
    )
    with pytest.raises(ATIFValidationError):
        load_atif_trajectory(nan_path)

    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(ATIFValidationError):
        load_atif_trajectory(bad_utf8)

    with pytest.raises(ValueError):
        ATIFTrajectory.model_validate({**_make_trajectory(), "session_id": "   "})


def test_trial_result_and_reward_payload_validation(tmp_path: Path) -> None:
    res_path = tmp_path / "result.json"
    res_path.write_text(
        json.dumps(
            {
                "id": "trial-01",
                "task_id": {"name": "swe_task_1", "path": "/tasks/swe_task_1"},
                "config": {"replicate_idx": 2},
                "agent_result": {
                    "n_input_tokens": 1000,
                    "n_cache_tokens": 800,
                    "n_output_tokens": 200,
                    "cost_usd": 0.05,
                },
                "verifier_result": {"rewards": {"reward": 0.8}},
            }
        ),
        encoding="utf-8",
    )
    trial_model, raw_json = load_trial_result(res_path)
    assert isinstance(trial_model, TrialResult)
    assert trial_model.resolved_task_id() == "swe_task_1"
    assert trial_model.resolved_replicate_idx() == 2
    assert json.loads(raw_json)["id"] == "trial-01"

    reward_dict_path = tmp_path / "reward_dict.json"
    reward_dict_path.write_text(json.dumps({"reward": 0.8, "speed": 1.0}), encoding="utf-8")
    reward_payload = load_reward_file(reward_dict_path)
    assert isinstance(reward_payload, RewardPayload)
    assert reward_payload.reward == pytest.approx(0.8)
    assert reward_payload.passed is False

    reward_scalar_path = tmp_path / "reward_scalar.json"
    reward_scalar_path.write_text("1.0", encoding="utf-8")
    assert load_reward_file(reward_scalar_path).passed is True

    # Reject invalid reward files
    for idx, content in enumerate(["true", "{}", '{"reward": NaN}', '["bad"]']):
        bad_r = tmp_path / f"bad_reward_{idx}.json"
        bad_r.write_text(content, encoding="utf-8")
        with pytest.raises(ATIFValidationError):
            load_reward_file(bad_r)

    # Reject missing task identity and unknown fields on TrialResult
    for idx, bad_res in enumerate([{"id": "no-task"}, {"task_name": "t1", "typo_field": 1}]):
        bad_r = tmp_path / f"bad_result_{idx}.json"
        bad_r.write_text(json.dumps(bad_res), encoding="utf-8")
        with pytest.raises(ATIFValidationError):
            load_trial_result(bad_r)


def test_subagent_flattening_and_thread_scoped_compaction_cliff(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "compaction_job"
    traj = _make_trajectory(
        session_id="sess-main",
        trajectory_id=None,  # Verify deterministic root fallback
        steps=[
            _make_step(1, source="agent", prompt_tokens=7999, completion_tokens=50),
            # prev < 8000 -> False
            _make_step(2, source="agent", prompt_tokens=4000, completion_tokens=50),
            _make_step(3, source="agent", prompt_tokens=10000, completion_tokens=50),
            # exact -25% -> False
            _make_step(4, source="agent", prompt_tokens=7500, completion_tokens=50),
            _make_step(5, source="agent", prompt_tokens=10000, completion_tokens=50),
            _make_step(6, source="user", message="tool output"),  # metrics=None
            # -40% across user step -> True
            _make_step(7, source="agent", prompt_tokens=6000, completion_tokens=50),
        ],
        subagent_trajectories=[
            {
                "schema_version": "ATIF-v1.8",
                # Omit session_id & trajectory_id to verify inheritance & deterministic fallback
                "agent": {"name": "sub-explorer"},
                "steps": [
                    _make_step(1, source="agent", prompt_tokens=500, completion_tokens=20),
                    _make_step(2, source="agent", prompt_tokens=9000, completion_tokens=20),
                    _make_step(3, source="agent", prompt_tokens=6000, completion_tokens=20),
                ],
            }
        ],
    )
    _write_trial_dir(
        job_dir,
        "task_compaction__t1",
        result_data={
            "id": "trial-comp-1",
            "task_name": "task_compaction",
            "agent_result": {
                "n_input_tokens": 1000,
                "n_cache_tokens": 800,
                "n_output_tokens": 200,
                "cost_usd": 0.03,
            },
        },
        trajectory_data=traj,
        reward_data={"reward": 0.8},
    )

    with DuckDBTrajectoryStore(tmp_path / "store.duckdb") as store:
        count = store.ingest_job_dir(job_dir, run_id="run-comp", lock_sha256="sha256:" + "a" * 64)
        assert count == 1
        trials = store.list_trials("run-comp")
        assert len(trials) == 1
        trial = trials[0]
        assert trial.trajectory_id == "sess-main:root"
        assert trial.total_tokens == 1200  # 1000 + 200 (must NOT double-count 800 cached)
        assert trial.reward == pytest.approx(0.8)
        assert trial.passed is False
        assert trial.status == "completed"

        steps = store.get_trial_steps("trial-comp-1")
        assert [s.step_idx for s in steps] == list(range(10))
        # Root: idx 6 (10000 -> 6000) is True; idx 1 (7999 -> 4000) & 3 (10000 -> 7500) are False
        assert [s.compaction_event for s in steps[:7]] == [
            False,
            False,
            False,
            False,
            False,
            False,
            True,
        ]
        # Subagent steps: index 7 starts at 500 after parent's 6000/10000 -> False!
        # Index 9 drops 9000 -> 6000 (-33.3%) within subagent thread -> True!
        assert steps[7].trajectory_id == "sess-main:root:subagent:0"
        assert [s.compaction_event for s in steps[7:]] == [False, False, True]


def test_multitask_ingestion_tool_calls_hashes_and_flat_fallback(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "multi_job"
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "job_result.json").write_text(json.dumps({"id": "job-multi"}), encoding="utf-8")

    # Task B (written first in filesystem, but list_task_ids must sort deterministically)
    args_a = {"b": 2, "a": 1}
    args_b = {"a": 1, "b": 2}
    obs_payload = {"ok": True, "count": 3}

    _write_trial_dir(
        job_dir,
        "task_b__rep1",
        result_data={
            "id": "trial-b-1",
            "task_name": "task_b",
            "replicate_idx": 1,
            "exception_info": {
                "exception_type": "AgentTimeoutError",
                "exception_message": "timed out",
            },
        },
        trajectory_data=_make_trajectory(
            session_id="sess-b",
            steps=[
                _make_step(
                    1,
                    source="agent",
                    tool_calls=[
                        {
                            "tool_call_id": "call_1",
                            "function_name": "search_repo",
                            "arguments": args_a,
                            "extra": {"is_verify_step": True},
                        }
                    ],
                    observation={
                        "results": [
                            {
                                "source_call_id": "call_1",
                                "content": json.dumps(obs_payload),
                            }
                        ]
                    },
                    metrics_extra={"reasoning_tokens": 42},
                )
            ],
        ),
        flat_layout=True,
    )

    # Task A rep 0 (reuses tool_call_id="call_1" with reordered args keys!)
    _write_trial_dir(
        job_dir,
        "task_a__rep0",
        result_data={
            "id": "trial-a-0",
            "task_name": "task_a",
            "replicate_idx": 0,
        },
        trajectory_data=_make_trajectory(
            session_id="sess-a0",
            steps=[
                _make_step(
                    1,
                    source="agent",
                    tool_calls=[
                        {
                            "tool_call_id": "call_1",
                            "function_name": "search_repo",
                            "arguments": args_b,
                        }
                    ],
                    observation={
                        "results": [
                            {
                                "source_call_id": "call_1",
                                "content": obs_payload,
                                "extra": {"isError": True, "error_kind": "timeout"},
                            }
                        ]
                    },
                )
            ],
        ),
        reward_data={"reward": 1.0},
    )

    # Task A rep 1 with zero tool calls (must not trigger executemany([]) failure)
    _write_trial_dir(
        job_dir,
        "task_a__rep1",
        result_data={"id": "trial-a-1", "task_name": "task_a", "replicate_idx": 1},
        trajectory_data=_make_trajectory(session_id="sess-a1", steps=[]),
        reward_data={"reward": 1.0},
    )

    with DuckDBTrajectoryStore(tmp_path / "multi.duckdb") as store:
        n = store.ingest_job_dir(job_dir, anchor_tag="v1-anchor", metadata={"env": "offline"})
        assert n == 3
        assert store.list_run_ids() == ["job-multi"]
        assert store.list_task_ids("job-multi") == ["task_a", "task_b"]

        run = store.get_run("job-multi")
        assert run is not None
        assert run.anchor_tag == "v1-anchor"
        assert run.metadata_json is not None
        assert run.metadata_json["user_metadata"] == {"env": "offline"}

        trials = store.list_trials("job-multi")
        assert [(t.task_id, t.replicate_idx, t.status, t.passed) for t in trials] == [
            ("task_a", 0, "completed", True),
            ("task_a", 1, "completed", True),
            ("task_b", 1, "error", None),
        ]
        assert trials[2].exception_type == "AgentTimeoutError"

        calls_a0 = store.get_trial_tool_calls("trial-a-0")
        calls_b1 = store.get_trial_tool_calls("trial-b-1")
        assert len(calls_a0) == 1
        assert len(calls_b1) == 1
        assert calls_a0[0].call_id == "trial-a-0:0:0:call_1"
        assert calls_b1[0].call_id == "trial-b-1:0:0:call_1"
        assert calls_a0[0].args_sha256 == calls_b1[0].args_sha256 == sha256_canonical(args_a)
        assert calls_a0[0].error_kind == "timeout"
        assert calls_b1[0].is_verify_step is True

        expected_ast_b1 = infer_return_shape_ast(
            {"content": [{"type": "text", "text": json.dumps(obs_payload)}], "isError": False}
        )
        assert calls_b1[0].response_ast_sha == sha256_canonical(expected_ast_b1)
        assert calls_a0[0].response_ast_sha is not None

        steps_b1 = store.get_trial_steps("trial-b-1")
        assert steps_b1[0].thinking_tokens == 42
        assert steps_b1[0].has_reasoning is True


def test_idempotent_reingestion_with_fingerprints_and_atomic_rollback(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "reingest_job"
    _write_trial_dir(
        job_dir,
        "task_1__t1",
        result_data={"id": "trial-r1", "task_name": "task_1"},
        trajectory_data=_make_trajectory(
            session_id="sess-r1",
            steps=[
                _make_step(
                    1,
                    tool_calls=[{"tool_call_id": "c1", "function_name": "read", "arguments": {}}],
                )
            ],
        ),
        reward_data={"reward": 0.0},
    )

    db_path = tmp_path / "reingest.duckdb"
    with DuckDBTrajectoryStore(db_path) as store:
        assert store.ingest_job_dir(job_dir, run_id="run-re") == 1

        # Insert a referencing fingerprints row (Sprint 2 FK) to verify DuckDB 2.0.0 safe re-ingest
        store.connection.execute(
            "INSERT INTO fingerprints VALUES ("
            "'trial-r1', 'run-re', 'task_1', 0.0, FALSE, 0, 0.0, 0.0, 0.0, 0.0, "
            "1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 1.0, '{}'"
            ")"
        )

        # Modify trial steps and reward, then re-ingest same job
        _write_trial_dir(
            job_dir,
            "task_1__t1",
            result_data={"id": "trial-r1", "task_name": "task_1"},
            trajectory_data=_make_trajectory(
                session_id="sess-r1",
                steps=[_make_step(1), _make_step(2)],
            ),
            reward_data={"reward": 1.0},
        )
        assert store.ingest_job_dir(job_dir, run_id="run-re") == 1
        trials = store.list_trials("run-re")
        assert len(trials) == 1
        assert trials[0].passed is True
        assert len(store.get_trial_steps("trial-r1")) == 2
        assert store.get_trial_tool_calls("trial-r1") == []

        # Re-ingesting same trial_id under a different run_id or task_id must fail loudly
        with pytest.raises(ATIFValidationError, match="mismatched identity"):
            store.ingest_job_dir(job_dir, run_id="run-re-different")
        assert store.get_run("run-re-different") is None

        # Flat reward.json + final_metrics fallback (must not double-count total_cached_tokens)
        flat_job = tmp_path / "jobs" / "flat_reward_job"
        _write_trial_dir(
            flat_job,
            "task_flat__t1",
            result_data={"id": "trial-flat-1", "task_name": "task_flat"},
            trajectory_data=_make_trajectory(
                session_id="sess-flat",
                final_metrics={
                    "total_prompt_tokens": 900,
                    "total_cached_tokens": 700,
                    "total_completion_tokens": 100,
                    "total_cost_usd": 0.02,
                },
            ),
            reward_data={"reward": 1.0},
            flat_layout=True,
        )
        assert store.ingest_job_dir(flat_job, run_id="run-flat") == 1
        flat_trials = store.list_trials("run-flat")
        assert len(flat_trials) == 1
        assert flat_trials[0].passed is True
        assert flat_trials[0].reward == pytest.approx(1.0)
        assert flat_trials[0].total_tokens == 1000
        assert flat_trials[0].cost_usd == pytest.approx(0.02)

        # Mid-job failure on trial #2 must fail loudly AND leave zero partial rows
        bad_job = tmp_path / "jobs" / "atomic_fail_job"
        _write_trial_dir(
            bad_job,
            "task_ok__t1",
            result_data={"id": "trial-ok", "task_name": "task_ok"},
            trajectory_data=_make_trajectory(session_id="sess-ok"),
            reward_data={"reward": 1.0},
        )
        corrupt_dir = bad_job / "task_bad__t2"
        corrupt_dir.mkdir(parents=True)
        (corrupt_dir / "result.json").write_text(
            json.dumps({"id": "trial-bad", "task_name": "task_bad"}), encoding="utf-8"
        )
        (corrupt_dir / "agent").mkdir()
        (corrupt_dir / "agent" / "trajectory.json").write_text("{corrupt", encoding="utf-8")

        with pytest.raises(ATIFValidationError):
            store.ingest_job_dir(bad_job, run_id="run-atomic-fail")

        assert store.get_run("run-atomic-fail") is None
        assert store.list_trials("run-atomic-fail") == []
        assert store.get_trial_steps("trial-ok") == []

        # Missing trajectory inside existing agent/ must NOT fall back to flat trajectory.json
        mixed_job = tmp_path / "jobs" / "mixed_layout_job"
        mixed_trial = mixed_job / "task_m__t1"
        mixed_trial.mkdir(parents=True)
        (mixed_trial / "result.json").write_text(
            json.dumps({"id": "trial-m", "task_name": "task_m"}), encoding="utf-8"
        )
        (mixed_trial / "agent").mkdir()
        (mixed_trial / "trajectory.json").write_text(
            json.dumps(_make_trajectory()), encoding="utf-8"
        )
        with pytest.raises(ATIFValidationError):
            store.ingest_job_dir(mixed_job, run_id="run-mixed")

        empty_job = tmp_path / "jobs" / "empty_job"
        empty_job.mkdir(parents=True)
        with pytest.raises(ATIFValidationError):
            store.ingest_job_dir(empty_job, run_id="run-empty")

        with pytest.raises(FileNotFoundError):
            store.ingest_job_dir(tmp_path / "jobs" / "does_not_exist")


def test_reward_bounds_and_validation_errors(tmp_path: Path) -> None:
    # 1. [0.0, 1.0] boundary acceptance on VerifierResult, RewardPayload, load_reward_file,
    #    and load_trial_result (including bool semantics and unbounded finite metrics).
    assert VerifierResult(rewards=None).rewards is None
    for ok_val in (0.0, 0.5, 1.0, 0, 1):
        vr = VerifierResult(rewards={"reward": ok_val})
        assert vr.rewards is not None
        assert vr.rewards["reward"] == ok_val

        rp = RewardPayload(reward=ok_val)
        assert rp.reward == pytest.approx(float(ok_val))

        scalar_path = tmp_path / f"ok_scalar_{ok_val!r}.json"
        scalar_path.write_text(json.dumps(ok_val), encoding="utf-8")
        loaded_scalar = load_reward_file(scalar_path)
        assert loaded_scalar.reward == pytest.approx(float(ok_val))

        dict_path = tmp_path / f"ok_dict_{ok_val!r}.json"
        dict_path.write_text(
            json.dumps({"reward": ok_val, "assertions_passed": 8, "assertions_total": 10}),
            encoding="utf-8",
        )
        loaded_dict = load_reward_file(dict_path)
        assert loaded_dict.reward == pytest.approx(float(ok_val))
        assert loaded_dict.metrics["assertions_passed"] == pytest.approx(8.0)
        assert loaded_dict.metrics["assertions_total"] == pytest.approx(10.0)

        res_path = tmp_path / f"ok_res_{ok_val!r}.json"
        res_path.write_text(
            json.dumps(
                {"task_name": "task-ok", "verifier_result": {"rewards": {"reward": ok_val}}}
            ),
            encoding="utf-8",
        )
        parsed_res, _ = load_trial_result(res_path)
        assert parsed_res.verifier_result is not None
        assert parsed_res.verifier_result.rewards == {"reward": ok_val}

    # Bool semantics: VerifierResult preserves bool; {"reward": true} maps to 1.0;
    # RewardPayload(reward=True) and top-level "true" reject bool.
    for bool_val in (True, False):
        vr_bool = VerifierResult.model_validate({"rewards": {"reward": bool_val}})
        assert vr_bool.rewards is not None
        assert vr_bool.rewards["reward"] is bool_val

        res_bool_path = tmp_path / f"ok_res_bool_{bool_val}.json"
        res_bool_path.write_text(
            json.dumps(
                {
                    "task_name": "task-bool",
                    "verifier_result": {"rewards": {"reward": bool_val}},
                }
            ),
            encoding="utf-8",
        )
        parsed_bool_res, _ = load_trial_result(res_bool_path)
        assert parsed_bool_res.verifier_result is not None
        assert parsed_bool_res.verifier_result.rewards == {"reward": bool_val}

        with pytest.raises(ValidationError):
            RewardPayload(reward=bool_val)  # type: ignore[arg-type]

    bool_dict_path = tmp_path / "reward_bool_dict.json"
    bool_dict_path.write_text('{"reward": true}', encoding="utf-8")
    loaded_bool_dict = load_reward_file(bool_dict_path)
    assert loaded_bool_dict.reward == pytest.approx(1.0)
    assert loaded_bool_dict.passed is True

    # Non-(int, float, bool) values inside VerifierResult.rewards must be rejected.
    for bad_type_val in ("0.5", None):
        with pytest.raises(ValidationError):
            VerifierResult.model_validate({"rewards": {"reward": bad_type_val}})

    # 2. Out-of-range rejection (<0.0 or >1.0)
    out_of_range_vals: tuple[float | int, ...] = (-0.1, -0.01, 1.1, 1.01, -1, 2)
    for idx, bad_val in enumerate(out_of_range_vals):
        with pytest.raises(ValidationError):
            VerifierResult(rewards={"reward": bad_val})
        with pytest.raises(ValidationError):
            RewardPayload(reward=bad_val)

        bad_scalar_path = tmp_path / f"oor_scalar_{idx}.json"
        bad_scalar_path.write_text(json.dumps(bad_val), encoding="utf-8")
        with pytest.raises(ATIFValidationError) as scalar_exc:
            load_reward_file(bad_scalar_path)
        assert type(scalar_exc.value) is ATIFValidationError

        for key in ("reward", "score", "custom"):
            bad_map_path = tmp_path / f"oor_map_{key}_{idx}.json"
            bad_map_path.write_text(json.dumps({key: bad_val}), encoding="utf-8")
            with pytest.raises(ATIFValidationError) as map_exc:
                load_reward_file(bad_map_path)
            assert type(map_exc.value) is ATIFValidationError

        bad_res_path = tmp_path / f"oor_res_{idx}.json"
        bad_res_path.write_text(
            json.dumps(
                {
                    "task_name": "task-oor",
                    "verifier_result": {"rewards": {"reward": bad_val}},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ATIFValidationError):
            load_trial_result(bad_res_path)

    # 3. Non-finite rejection (NaN, Inf, -Inf)
    non_finite_floats = (float("nan"), float("inf"), float("-inf"))
    for bad_nf in non_finite_floats:
        with pytest.raises(ValidationError):
            VerifierResult(rewards={"reward": bad_nf})
        with pytest.raises(ValidationError):
            RewardPayload(reward=bad_nf)

    for idx, raw_nf in enumerate(
        ['NaN', 'Inf', '-Inf', '{"reward": NaN}', '{"reward": Inf}', '{"reward": -Inf}']
    ):
        nf_path = tmp_path / f"nf_reward_{idx}.json"
        nf_path.write_text(raw_nf, encoding="utf-8")
        with pytest.raises(ATIFValidationError):
            load_reward_file(nf_path)

    for idx, lit in enumerate(("NaN", "Inf", "-Inf")):
        nf_res_path = tmp_path / f"nf_res_{idx}.json"
        nf_res_path.write_text(
            '{"task_name": "task-nf", "verifier_result": {"rewards": {"reward": '
            + lit
            + "}}}",
            encoding="utf-8",
        )
        with pytest.raises(ATIFValidationError):
            load_trial_result(nf_res_path)

    # 4. DuckDBTrajectoryStore.ingest_job_dir rejects out-of-range rewards in both
    #    reward.json and result.json (even when a valid reward.json coexists).
    with DuckDBTrajectoryStore(tmp_path / "bounds.duckdb") as store:
        for idx, bad_val in enumerate((-0.01, 1.01, -1, 2)):
            bad_rew_job = tmp_path / "jobs" / f"bad_rew_job_{idx}"
            _write_trial_dir(
                bad_rew_job,
                f"task_bad_rew__{idx}",
                result_data={"id": f"t-bad-rew-{idx}", "task_name": "task-bad-rew"},
                trajectory_data=_make_trajectory(session_id=f"sess-bad-rew-{idx}"),
                reward_data={"reward": bad_val},
            )
            with pytest.raises(ATIFValidationError):
                store.ingest_job_dir(bad_rew_job, run_id=f"run-bad-rew-{idx}")
            assert store.get_run(f"run-bad-rew-{idx}") is None

            bad_res_job = tmp_path / "jobs" / f"bad_res_job_{idx}"
            _write_trial_dir(
                bad_res_job,
                f"task_bad_res__{idx}",
                result_data={
                    "id": f"t-bad-res-{idx}",
                    "task_name": "task-bad-res",
                    "verifier_result": {"rewards": {"reward": bad_val}},
                },
                trajectory_data=_make_trajectory(session_id=f"sess-bad-res-{idx}"),
                reward_data={"reward": 1.0},
            )
            with pytest.raises(ATIFValidationError):
                store.ingest_job_dir(bad_res_job, run_id=f"run-bad-res-{idx}")
            assert store.get_run(f"run-bad-res-{idx}") is None


def test_core_zero_harbor_imports() -> None:
    assert "harbor" not in sys.modules
    core_dir = Path(__file__).resolve().parents[1] / "src" / "keelci" / "core"
    for py_file in sorted(core_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "harbor" and not alias.name.startswith("harbor.")
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module != "harbor" and not node.module.startswith("harbor.")


def test_pyproject_harbor_plugin_entry_point() -> None:
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    entry_points = data["project"]["entry-points"]
    assert entry_points["harbor.plugins"]["keelci"] == "keelci.harbor.plugin:KeelCIPlugin"
    assert data["project"]["optional-dependencies"]["harbor"] == ["harbor>=0.1.0"]


def test_ingest_trial_dir_complete_incomplete_corrupt_and_idempotent(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "stream_job"
    t1_dir = _write_trial_dir(
        job_dir,
        "task_b__t1",
        result_data={
            "id": "stream-trial-b",
            "task_name": "task_b",
            "replicate_idx": 0,
            "agent_result": {"n_input_tokens": 400, "n_output_tokens": 100, "cost_usd": 0.01},
        },
        trajectory_data=_make_trajectory(session_id="sess-sb"),
        reward_data={"reward": 1.0},
    )
    t2_dir = _write_trial_dir(
        job_dir,
        "task_a__t2",
        result_data={"id": "stream-trial-a", "task_name": "task_a", "replicate_idx": 0},
        trajectory_data=_make_trajectory(session_id="sess-sa"),
        flat_layout=True,
    )

    with DuckDBTrajectoryStore(tmp_path / "stream.duckdb") as store:
        # 1. Complete incremental ingestion (agent/ + flat layout) preserving runs metadata.
        stored_b = store.ingest_trial_dir(
            "run-stream",
            "task_b",
            t1_dir,
            lock_sha256="sha256:" + "1" * 64,
            anchor_tag="anchor-v1",
            metadata={"mode": "live"},
        )
        assert stored_b is not None
        assert stored_b.trial_id == "stream-trial-b"
        assert stored_b.task_id == "task_b"
        assert stored_b.passed is True
        assert stored_b.raw_result_json is not None
        assert stored_b.raw_result_json["id"] == "stream-trial-b"

        # Second trial uses default empty/None metadata -> must NOT clobber existing runs row.
        stored_a = store.ingest_trial_dir("run-stream", "task_a", t2_dir)
        assert stored_a is not None
        assert stored_a.trial_id == "stream-trial-a"
        assert stored_a.passed is None
        assert store.list_task_ids("run-stream") == ["task_a", "task_b"]

        run = store.get_run("run-stream")
        assert run is not None
        assert run.lock_sha256 == "sha256:" + "1" * 64
        assert run.anchor_tag == "anchor-v1"
        assert run.metadata_json == {"mode": "live"}

        # Conflicting non-empty lock_sha256 on existing run must fail loudly.
        with pytest.raises(ATIFValidationError, match="conflicting lock_sha256"):
            store.ingest_trial_dir(
                "run-stream",
                "task_a",
                t2_dir,
                lock_sha256="sha256:" + "2" * 64,
            )

        # 2. FK-safe re-ingestion when fingerprints row exists.
        store.connection.execute(
            "INSERT INTO fingerprints VALUES ("
            "'stream-trial-b', 'run-stream', 'task_b', 1.0, FALSE, 0, 0.0, 0.0, 0.0, 0.0, "
            "1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 1.0, '{}'"
            ")"
        )
        reingested_b = store.ingest_trial_dir("run-stream", "task_b", t1_dir)
        assert reingested_b is not None
        assert reingested_b.trial_id == "stream-trial-b"

        # 3. Missing directory / missing artifacts with allow_incomplete=True vs False.
        missing_dir = job_dir / "does_not_exist"
        assert (
            store.ingest_trial_dir("run-stream", "task_x", missing_dir, allow_incomplete=True)
            is None
        )
        with pytest.raises(FileNotFoundError):
            store.ingest_trial_dir("run-stream", "task_x", missing_dir, allow_incomplete=False)

        file_not_dir = job_dir / "not_a_dir.txt"
        file_not_dir.write_text("hi", encoding="utf-8")
        with pytest.raises(NotADirectoryError):
            store.ingest_trial_dir("run-stream", "task_x", file_not_dir, allow_incomplete=True)

        # Cancelled Harbor trial: result.json exists, agent/trajectory.json absent.
        cancelled_dir = job_dir / "cancelled__t3"
        cancelled_dir.mkdir()
        (cancelled_dir / "result.json").write_text(
            json.dumps({"id": "trial-cancel", "task_name": "task_c"}), encoding="utf-8"
        )
        assert (
            store.ingest_trial_dir("run-stream", "task_c", cancelled_dir, allow_incomplete=True)
            is None
        )
        with pytest.raises(ATIFValidationError):
            store.ingest_trial_dir("run-stream", "task_c", cancelled_dir, allow_incomplete=False)

        # Missing result.json when trajectory.json exists.
        no_res_dir = job_dir / "no_res__t4"
        no_res_dir.mkdir()
        (no_res_dir / "trajectory.json").write_text(
            json.dumps(_make_trajectory()), encoding="utf-8"
        )
        assert (
            store.ingest_trial_dir("run-stream", "task_d", no_res_dir, allow_incomplete=True)
            is None
        )
        with pytest.raises(ATIFValidationError):
            store.ingest_trial_dir("run-stream", "task_d", no_res_dir, allow_incomplete=False)

        # agent/ exists without agent/trajectory.json (must NOT fall back to flat trajectory.json).
        mixed_dir = job_dir / "mixed__t5"
        mixed_dir.mkdir()
        (mixed_dir / "result.json").write_text(
            json.dumps({"id": "trial-mixed", "task_name": "task_m"}), encoding="utf-8"
        )
        (mixed_dir / "agent").mkdir()
        (mixed_dir / "trajectory.json").write_text(
            json.dumps(_make_trajectory()), encoding="utf-8"
        )
        assert (
            store.ingest_trial_dir("run-stream", "task_m", mixed_dir, allow_incomplete=True)
            is None
        )
        with pytest.raises(ATIFValidationError):
            store.ingest_trial_dir("run-stream", "task_m", mixed_dir, allow_incomplete=False)

        # 4. Corrupt JSON / invalid schema / NaN raise ATIFValidationError even if incomplete ok.
        corrupt_dir = job_dir / "corrupt__t6"
        corrupt_dir.mkdir()
        (corrupt_dir / "result.json").write_text(
            json.dumps({"id": "trial-corrupt", "task_name": "task_corrupt"}), encoding="utf-8"
        )
        (corrupt_dir / "trajectory.json").write_text("{broken json", encoding="utf-8")
        with pytest.raises(ATIFValidationError):
            store.ingest_trial_dir("run-stream", "task_corrupt", corrupt_dir, allow_incomplete=True)

        bad_schema_dir = job_dir / "bad_schema__t7"
        bad_schema_dir.mkdir()
        (bad_schema_dir / "result.json").write_text(
            json.dumps({"id": "trial-badver", "task_name": "task_badver"}), encoding="utf-8"
        )
        (bad_schema_dir / "trajectory.json").write_text(
            json.dumps(_make_trajectory(schema_version="ATIF-v1.7")), encoding="utf-8"
        )
        with pytest.raises(ATIFValidationError):
            store.ingest_trial_dir(
                "run-stream", "task_badver", bad_schema_dir, allow_incomplete=True
            )

        # 5. task_id mismatch, cross-run identity mismatch rollback, and blank IDs.
        with pytest.raises(ATIFValidationError, match="task_id mismatch"):
            store.ingest_trial_dir("run-stream", "wrong_task", t1_dir)
        with pytest.raises(ATIFValidationError, match="mismatched identity"):
            store.ingest_trial_dir("other-run", "task_b", t1_dir)
        assert store.get_run("other-run") is None
        with pytest.raises(ATIFValidationError):
            store.ingest_trial_dir("   ", "task_b", t1_dir)
        with pytest.raises(ATIFValidationError):
            store.ingest_trial_dir("run-stream", " ", t1_dir)


def _sample_fingerprint(
    *,
    trial_id: str,
    run_id: str,
    task_id: str,
    reward: float | None = 0.8,
    fingerprint_json: Any = None,
) -> dict[str, Any]:
    fp: dict[str, Any] = {
        "trial_id": trial_id,
        "run_id": run_id,
        "task_id": task_id,
        "reward": reward,
        "semaplc_unverified_exit": False,
        "blind_retry_count": 1,
        "file_thrash_entropy": 0.75,
        "unverified_edit_ratio": 0.25,
        "schema_violation_rate": 0.05,
        "silent_tool_response_drift": 0.0,
        "tool_error_recovery_rate": 0.9,
        "prompt_cache_hit_ratio": 0.65,
        "thinking_token_retention_slope": -0.02,
        "context_growth_rate": 120.5,
        "tokens_per_verified_step": 450.0,
        "redundant_read_ratio": 0.1,
        "compaction_cliff_count": 0,
        "hard_boundary_violations": 0,
        "crr": 1.0,
    }
    if fingerprint_json is not None:
        fp["fingerprint_json"] = fingerprint_json
    return fp


def test_fingerprint_crud_roundtrip_and_upsert(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "fp_job"
    t_b = _write_trial_dir(
        job_dir,
        "task_b__t1",
        result_data={"id": "fp-trial-b", "task_name": "task_b"},
        trajectory_data=_make_trajectory(session_id="sess-fp-b"),
    )
    t_a1 = _write_trial_dir(
        job_dir,
        "task_a__t1",
        result_data={"id": "fp-trial-a2", "task_name": "task_a"},
        trajectory_data=_make_trajectory(session_id="sess-fp-a2"),
    )
    t_a0 = _write_trial_dir(
        job_dir,
        "task_a__t0",
        result_data={"id": "fp-trial-a1", "task_name": "task_a"},
        trajectory_data=_make_trajectory(session_id="sess-fp-a1"),
    )

    with DuckDBTrajectoryStore(tmp_path / "fp.duckdb") as store:
        assert store.get_fingerprint("missing") is None
        assert store.list_fingerprints("missing-run") == []

        store.ingest_trial_dir("run-fp", "task_b", t_b)
        store.ingest_trial_dir("run-fp", "task_a", t_a1)
        store.ingest_trial_dir("run-fp", "task_a", t_a0)

        # 1. Dict fingerprint_json, str fingerprint_json, and omitted auto-serialization.
        fp_b = _sample_fingerprint(
            trial_id="fp-trial-b",
            run_id="run-fp",
            task_id="task_b",
            reward=None,
            fingerprint_json={"custom": "dict-payload", "violated_rule_ids": []},
        )
        fp_a2 = _sample_fingerprint(
            trial_id="fp-trial-a2",
            run_id="run-fp",
            task_id="task_a",
            reward=1.0,
            fingerprint_json=json.dumps({"custom": "str-payload"}),
        )
        fp_a1 = _sample_fingerprint(
            trial_id="fp-trial-a1",
            run_id="run-fp",
            task_id="task_a",
            reward=0.8,
        )

        store.save_fingerprint(fp_b)
        store.save_fingerprint(fp_a2)
        store.save_fingerprint(fp_a1)

        got_b = store.get_fingerprint("fp-trial-b")
        assert got_b is not None
        assert got_b["reward"] is None
        assert got_b["blind_retry_count"] == 1
        assert got_b["crr"] == pytest.approx(1.0)
        assert got_b["fingerprint_json"] == {"custom": "dict-payload", "violated_rule_ids": []}

        got_a1 = store.get_fingerprint("fp-trial-a1")
        assert got_a1 is not None
        assert got_a1["reward"] == pytest.approx(0.8)
        assert got_a1["fingerprint_json"]["trial_id"] == "fp-trial-a1"

        listed = store.list_fingerprints("run-fp")
        assert [row["trial_id"] for row in listed] == [
            "fp-trial-a1",
            "fp-trial-a2",
            "fp-trial-b",
        ]
        assert listed[1]["fingerprint_json"] == {"custom": "str-payload"}

        # 2. Upsert updates existing row cleanly.
        updated_a1 = _sample_fingerprint(
            trial_id="fp-trial-a1",
            run_id="run-fp",
            task_id="task_a",
            reward=0.95,
            fingerprint_json={"updated": True},
        )
        updated_a1["hard_boundary_violations"] = 2
        updated_a1["crr"] = 0.25
        store.save_fingerprint(updated_a1)

        got_a1_updated = store.get_fingerprint("fp-trial-a1")
        assert got_a1_updated is not None
        assert got_a1_updated["reward"] == pytest.approx(0.95)
        assert got_a1_updated["hard_boundary_violations"] == 2
        assert got_a1_updated["crr"] == pytest.approx(0.25)
        assert got_a1_updated["fingerprint_json"] == {"updated": True}

        # 3. Rejections: NaN/Inf, bool in int/float, negative int, unknown trial FK, mismatch.
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            bad_fp = _sample_fingerprint(trial_id="fp-trial-a1", run_id="run-fp", task_id="task_a")
            bad_fp["file_thrash_entropy"] = bad_val
            with pytest.raises(ATIFValidationError):
                store.save_fingerprint(bad_fp)

        bad_bool_int = _sample_fingerprint(
            trial_id="fp-trial-a1", run_id="run-fp", task_id="task_a"
        )
        bad_bool_int["blind_retry_count"] = True
        with pytest.raises(ATIFValidationError):
            store.save_fingerprint(bad_bool_int)

        bad_bool_float = _sample_fingerprint(
            trial_id="fp-trial-a1", run_id="run-fp", task_id="task_a"
        )
        bad_bool_float["crr"] = False
        with pytest.raises(ATIFValidationError):
            store.save_fingerprint(bad_bool_float)

        bad_neg = _sample_fingerprint(trial_id="fp-trial-a1", run_id="run-fp", task_id="task_a")
        bad_neg["compaction_cliff_count"] = -1
        with pytest.raises(ATIFValidationError):
            store.save_fingerprint(bad_neg)

        with pytest.raises(ATIFValidationError, match="unknown trial_id"):
            store.save_fingerprint(
                _sample_fingerprint(trial_id="no-such-trial", run_id="run-fp", task_id="task_a")
            )
        with pytest.raises(ATIFValidationError, match="identity mismatch"):
            store.save_fingerprint(
                _sample_fingerprint(trial_id="fp-trial-a1", run_id="run-fp", task_id="task_b")
            )


def _sample_trace(
    *,
    gate_run_id: str = "gate-1",
    pair_idx: int = 0,
    task_id: str = "task_0",
    e_dual: float = 2.5,
    stopped_early: bool | None = False,
) -> dict[str, Any]:
    trace: dict[str, Any] = {
        "gate_run_id": gate_run_id,
        "pair_idx": pair_idx,
        "task_id": task_id,
        "e_pass_main": 2.0,
        "e_cost_main": 1.2,
        "e_crr_main": 1.0,
        "e_comp_main": 1.7,
        "e_pass_anchor": 3.0,
        "e_cost_anchor": 1.5,
        "e_crr_anchor": 1.1,
        "e_comp_anchor": 3.3,
        "e_dual": e_dual,
    }
    if stopped_early is not None:
        trace["stopped_early"] = stopped_early
    return trace


def test_eprocess_trace_crud_ordering_and_upsert(tmp_path: Path) -> None:
    with DuckDBTrajectoryStore(tmp_path / "eproc.duckdb") as store:
        assert store.list_eprocess_traces("missing-gate") == []

        # Insert out-of-order pair_idx values (2, 0, 1); list must sort ASC.
        store.save_eprocess_trace(
            _sample_trace(pair_idx=2, task_id="task_2", e_dual=21.4, stopped_early=True)
        )
        store.save_eprocess_trace(
            _sample_trace(pair_idx=0, task_id="task_0", e_dual=1.1, stopped_early=None)
        )
        store.save_eprocess_trace(
            _sample_trace(pair_idx=1, task_id="task_1", e_dual=5.4, stopped_early=False)
        )

        traces = store.list_eprocess_traces("gate-1")
        assert [row["pair_idx"] for row in traces] == [0, 1, 2]
        assert [row["task_id"] for row in traces] == ["task_0", "task_1", "task_2"]
        assert traces[0]["stopped_early"] is False
        assert traces[1]["stopped_early"] is False
        assert traces[2]["stopped_early"] is True
        assert traces[2]["e_dual"] == pytest.approx(21.4)

        # Upsert on (gate_run_id, pair_idx) overwrites existing row cleanly.
        store.save_eprocess_trace(
            _sample_trace(pair_idx=1, task_id="task_1_updated", e_dual=9.9, stopped_early=True)
        )
        traces_after = store.list_eprocess_traces("gate-1")
        assert len(traces_after) == 3
        assert traces_after[1]["task_id"] == "task_1_updated"
        assert traces_after[1]["e_dual"] == pytest.approx(9.9)
        assert traces_after[1]["stopped_early"] is True

        # Validation rejections: NaN/Inf, negative pair_idx, bool pair_idx, blank IDs.
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            bad_tr = _sample_trace(pair_idx=3)
            bad_tr["e_dual"] = bad_val
            with pytest.raises(ATIFValidationError):
                store.save_eprocess_trace(bad_tr)

        with pytest.raises(ATIFValidationError):
            store.save_eprocess_trace(_sample_trace(pair_idx=-1))
        with pytest.raises(ATIFValidationError):
            store.save_eprocess_trace(_sample_trace(pair_idx=True))
        with pytest.raises(ATIFValidationError):
            store.save_eprocess_trace(_sample_trace(gate_run_id="  "))
        with pytest.raises(ATIFValidationError):
            store.save_eprocess_trace(_sample_trace(task_id=""))


def test_tool_call_semantic_extraction_fallbacks_and_overrides(tmp_path: Path) -> None:
    # 1. Direct unit coverage for infer_tool_call_semantics and is_read_tool.
    assert infer_tool_call_semantics("str_replace_editor", {"command": "view", "path": "a.py"}) == (
        False,
        False,
        None,
    )
    assert is_read_tool("str_replace_editor", {"command": "view", "path": "a.py"}) is True
    assert is_read_tool("str_replace_editor", None, is_mutating_edit=False) is True
    assert is_read_tool("str_replace_editor", None, is_mutating_edit=True) is False
    assert is_read_tool(
        "str_replace_editor", {"command": "str_replace", "path": "a.py"}
    ) is False

    assert infer_tool_call_semantics(
        "str_replace_editor",
        {"command": "str_replace", "path": "src/app.py", "old_str": "a", "new_str": "b"},
    ) == (True, False, "src/app.py")
    assert infer_tool_call_semantics("Edit", {"file_path": "src/e.py"}) == (True, False, "src/e.py")
    assert infer_tool_call_semantics("Write", {"file_path": "src/w.py"}) == (
        True,
        False,
        "src/w.py",
    )
    assert infer_tool_call_semantics(
        "mcp://repo-ops/apply_patch",
        {"patch": "*** Begin Patch\n*** Update File: src/p.py\n@@\n-a\n+b\n*** End Patch"},
    ) == (True, False, "src/p.py")
    assert infer_tool_call_semantics(
        "apply_patch",
        "--- a/old.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n",
    ) == (True, False, "old.py")
    assert infer_tool_call_semantics("mcp://tests/run_pytest", {}) == (False, True, None)

    # Shell tools: verify, mutating, heredoc, redirect, read, and chained edge cases.
    assert infer_tool_call_semantics("bash", {"command": "pytest -q"}) == (False, True, None)
    assert infer_tool_call_semantics(
        "execute_command",
        {"command": "PYTHONPATH=src uv run --extra dev pytest -q > test.log 2>&1"},
    ) == (False, True, None)
    assert infer_tool_call_semantics("bash", {"command": "mypy src && ruff check src"}) == (
        False,
        True,
        None,
    )
    assert infer_tool_call_semantics("bash", {"command": "cargo test --workspace"}) == (
        False,
        True,
        None,
    )
    assert infer_tool_call_semantics("bash", {"command": "go test ./..."}) == (False, True, None)
    assert infer_tool_call_semantics("bash", {"command": "npm test"}) == (False, True, None)

    # Heredoc containing "pytest" must NOT be classified as verify!
    heredoc_cmd = "cat <<'EOF' > tests/test_gen.py\nimport pytest\npytest.main()\nEOF"
    assert infer_tool_call_semantics("bash", {"command": heredoc_cmd}) == (
        True,
        False,
        "tests/test_gen.py",
    )
    assert infer_tool_call_semantics("bash", {"command": "sed -i 's/a/b/' src/x.py"}) == (
        True,
        False,
        "src/x.py",
    )
    assert infer_tool_call_semantics("bash", {"command": "echo hi | tee out.log"}) == (
        True,
        False,
        "out.log",
    )
    assert infer_tool_call_semantics("bash", {"command": "echo 'a > b' > /dev/null"}) == (
        False,
        False,
        None,
    )
    assert infer_tool_call_semantics(
        "bash", {"command": "sed -i 's/x/y/' src/fix.py && pytest -q"}
    ) == (True, True, "src/fix.py")

    # Read-only shell vs non-read shell.
    assert is_read_tool("bash", {"command": "grep pytest README.md"}) is True
    assert infer_tool_call_semantics("bash", {"command": "grep pytest README.md"}) == (
        False,
        False,
        None,
    )
    assert is_read_tool("bash", {"command": "cd /repo && git diff src/"}) is True
    assert is_read_tool("bash", {"command": "sed -n '1,20p' src/app.py"}) is True
    assert is_read_tool("bash", {"command": "cat a.py > b.py"}, is_mutating_edit=True) is False
    assert is_read_tool("bash", None, is_mutating_edit=False, is_verify_step=False) is False
    assert is_read_tool("Read", None) is True
    assert is_read_tool("mcp://fs/read_file", None) is True
    assert is_read_tool("Grep", None) is True
    assert is_read_tool("Read", None, is_verify_step=True) is False

    # 2. Full ingestion precedence check: tc.extra > obs_result.extra > deterministic heuristic.
    job_dir = tmp_path / "jobs" / "sem_job"
    _write_trial_dir(
        job_dir,
        "task_sem__t1",
        result_data={"id": "trial-sem-1", "task_name": "task_sem"},
        trajectory_data=_make_trajectory(
            session_id="sess-sem",
            steps=[
                _make_step(
                    1,
                    tool_calls=[
                        # Heuristic fallback edit + path extraction
                        {
                            "tool_call_id": "c1",
                            "function_name": "edit_file",
                            "arguments": {"file_path": "src/a.py"},
                        },
                        # Explicit tc.extra False + None overrides heuristic edit & path
                        {
                            "tool_call_id": "c2",
                            "function_name": "edit_file",
                            "arguments": {"file_path": "src/b.py"},
                            "extra": {"is_mutating_edit": False, "edited_file_path": None},
                        },
                        # Explicit tc.extra False overrides obs_extra True and bash("pytest")
                        {
                            "tool_call_id": "c3",
                            "function_name": "bash",
                            "arguments": {"command": "pytest -q"},
                            "extra": {
                                "is_verify_step": False,
                                "schema_valid": False,
                                "probe_drift": True,
                                "error_recovered": False,
                            },
                        },
                        # obs_result.extra overrides heuristic when tc.extra omits key
                        {
                            "tool_call_id": "c4",
                            "function_name": "custom_tool",
                            "arguments": {"path": "src/c.py"},
                        },
                    ],
                    observation={
                        "results": [
                            {"source_call_id": "c2", "extra": {"edited_file_path": "src/obs.py"}},
                            {"source_call_id": "c3", "extra": {"is_verify_step": True}},
                            {"source_call_id": "c4", "extra": {"is_mutating_edit": True}},
                        ]
                    },
                )
            ],
        ),
    )

    with DuckDBTrajectoryStore(tmp_path / "sem.duckdb") as store:
        assert store.ingest_job_dir(job_dir, run_id="run-sem") == 1
        calls = store.get_trial_tool_calls("trial-sem-1")
        assert len(calls) == 4

        assert calls[0].is_mutating_edit is True
        assert calls[0].edited_file_path == "src/a.py"
        assert calls[0].is_verify_step is False

        assert calls[1].is_mutating_edit is False
        assert calls[1].edited_file_path is None

        assert calls[2].is_verify_step is False
        assert calls[2].schema_valid is False
        assert calls[2].probe_drift is True
        assert calls[2].error_recovered is False

        assert calls[3].is_mutating_edit is True
        assert calls[3].edited_file_path == "src/c.py"

    # Invalid metadata types in extra must still raise ATIFValidationError.
    bad_meta_job = tmp_path / "jobs" / "bad_meta_job"
    _write_trial_dir(
        bad_meta_job,
        "task_bad__t1",
        result_data={"id": "trial-bad-meta", "task_name": "task_bad"},
        trajectory_data=_make_trajectory(
            session_id="sess-bad-meta",
            steps=[
                _make_step(
                    1,
                    tool_calls=[
                        {
                            "tool_call_id": "c1",
                            "function_name": "bash",
                            "arguments": {"command": "pytest"},
                            "extra": {"is_verify_step": "yes"},
                        }
                    ],
                )
            ],
        ),
    )
    with (
        DuckDBTrajectoryStore(tmp_path / "bad_meta.duckdb") as store,
        pytest.raises(ATIFValidationError),
    ):
        store.ingest_job_dir(bad_meta_job, run_id="run-bad-meta")


def test_shell_redirection_heredoc_perl_patch_python_env_and_nan_args_regressions(
    tmp_path: Path,
) -> None:
    # 1. Quoted shell redirection targets (including spaces, heredocs, and trailing args).
    assert infer_tool_call_semantics("bash", {"command": 'echo "hello" > "src/out.py"'}) == (
        True,
        False,
        "src/out.py",
    )
    assert infer_tool_call_semantics("bash", {"command": 'echo "hello" > "my dir/foo.py"'}) == (
        True,
        False,
        "my dir/foo.py",
    )
    assert infer_tool_call_semantics("bash", {"command": 'printf "x" >> "src/a b.py"'}) == (
        True,
        False,
        "src/a b.py",
    )
    quoted_heredoc = "cat <<'EOF' > 'tests/test_gen.py'\nprint(1)\nEOF"
    assert infer_tool_call_semantics("bash", {"command": quoted_heredoc}) == (
        True,
        False,
        "tests/test_gen.py",
    )
    assert is_read_tool("bash", {"command": quoted_heredoc}) is False
    assert infer_tool_call_semantics("bash", {"command": 'echo "hi" > "foo.py" bar'}) == (
        True,
        False,
        "foo.py",
    )

    # 2. NaN / Infinity inside JSON-string tool arguments still classify cleanly.
    assert infer_tool_call_semantics(
        "str_replace_editor",
        '{"command": "str_replace", "path": "a.py", "x": NaN}',
    ) == (True, False, "a.py")
    assert infer_tool_call_semantics(
        "bash",
        '{"command": "pytest -q", "timeout": Infinity}',
    ) == (False, True, None)
    assert (
        is_read_tool(
            "str_replace_editor",
            '{"command": "view", "path": "a.py", "x": NaN}',
        )
        is True
    )

    # 3. Heredoc delimiter edges: backslash-escaped <<\EOF and quoted '<<EOF' literals.
    assert infer_tool_call_semantics(
        "bash", {"command": "cat <<\\EOF > esc.py\npytest\nEOF"}
    ) == (True, False, "esc.py")
    assert infer_tool_call_semantics("bash", {"command": "echo '<<EOF'\npytest -q"}) == (
        False,
        True,
        None,
    )
    assert infer_tool_call_semantics(
        "bash", {"command": "python -c \"print('<<EOF')\"\npytest -q"}
    ) == (False, True, None)

    # 4. Shell edge cases: perl -pi -e, patch < ..., python -u -m, env -u ...
    assert infer_tool_call_semantics(
        "bash", {"command": "perl -pi -e 's/a/b/' src/x.py"}
    ) == (True, False, "src/x.py")
    assert infer_tool_call_semantics(
        "bash", {"command": "perl -i -pe 's/a/b/' src/y.py"}
    ) == (True, False, "src/y.py")
    assert infer_tool_call_semantics("bash", {"command": "patch -p1 < fix.patch"}) == (
        True,
        False,
        None,
    )
    assert infer_tool_call_semantics("bash", {"command": "git apply < fix.patch"}) == (
        True,
        False,
        None,
    )
    assert infer_tool_call_semantics("bash", {"command": "python -u -m pytest -q"}) == (
        False,
        True,
        None,
    )
    assert infer_tool_call_semantics(
        "bash", {"command": "python -W ignore -B -m mypy src"}
    ) == (False, True, None)
    assert infer_tool_call_semantics(
        "bash", {"command": 'python -u -c "import pytest"'}
    ) == (False, False, None)
    assert infer_tool_call_semantics(
        "bash", {"command": "env -u PYTHONPATH pytest -q"}
    ) == (False, True, None)
    assert infer_tool_call_semantics(
        "bash", {"command": "env -i --unset=FOO -C /repo BAR=1 ruff check src"}
    ) == (False, True, None)

    # 5. Ingestion with JSON-string NaN args + corrupt single-artifact allow_incomplete=True.
    job_dir = tmp_path / "jobs" / "reg_job"
    t_nan = _write_trial_dir(
        job_dir,
        "task_nan__t1",
        result_data={"id": "trial-nan-str", "task_name": "task_nan"},
        trajectory_data=_make_trajectory(
            session_id="sess-nan",
            steps=[
                _make_step(
                    1,
                    tool_calls=[
                        {
                            "tool_call_id": "c1",
                            "function_name": "str_replace_editor",
                            "arguments": '{"command": "str_replace", "path": "src/d.py", "x": NaN}',
                        }
                    ],
                )
            ],
        ),
    )

    corrupt_res_only = job_dir / "corrupt_res_only__t2"
    corrupt_res_only.mkdir(parents=True)
    (corrupt_res_only / "result.json").write_text("{corrupt", encoding="utf-8")

    corrupt_traj_only = job_dir / "corrupt_traj_only__t3"
    (corrupt_traj_only / "agent").mkdir(parents=True)
    (corrupt_traj_only / "agent" / "trajectory.json").write_text("{corrupt", encoding="utf-8")

    with DuckDBTrajectoryStore(tmp_path / "reg.duckdb") as store:
        stored = store.ingest_trial_dir("run-reg", "task_nan", t_nan)
        assert stored is not None
        calls = store.get_trial_tool_calls("trial-nan-str")
        assert len(calls) == 1
        assert calls[0].is_mutating_edit is True
        assert calls[0].edited_file_path == "src/d.py"

        with pytest.raises(ATIFValidationError):
            store.ingest_trial_dir(
                "run-reg", "task_corrupt_res", corrupt_res_only, allow_incomplete=True
            )
        with pytest.raises(ATIFValidationError):
            store.ingest_trial_dir(
                "run-reg", "task_corrupt_traj", corrupt_traj_only, allow_incomplete=True
            )


def test_patch_git_apply_perl_multiline_heredoc_and_redir_env_regressions() -> None:
    # Challenge A: patch & git apply dry-run flags, value flags, and patch-input files.
    for dry_cmd in (
        "git apply --check patch.diff",
        "git apply --stat patch.diff",
        "git apply --summary patch.diff",
        "git apply --numstat patch.diff",
        "patch --dry-run -p1 < fix.patch",
        "patch --dry-run -p1 target.py < fix.patch",
    ):
        assert infer_tool_call_semantics("bash", {"command": dry_cmd}) == (False, False, None)

    for no_target_mut_cmd in (
        "patch -i fix.patch",
        "patch -p1 -i fix.patch",
        "patch -p 1 < fix.patch",
        "patch -ifix.patch",
        "patch --input=fix.patch",
        "patch -d src -p 1 --input ../fix.patch",
        "git apply fix.patch < input",
        "git apply changes.patch",
        "git apply -p 1 --directory src fix.diff",
        "git apply --whitespace=fix --include *.py --build-fake-ancestor anc.tmp patch.diff",
    ):
        assert infer_tool_call_semantics("bash", {"command": no_target_mut_cmd}) == (
            True,
            False,
            None,
        )

    assert infer_tool_call_semantics("bash", {"command": "patch -p1 target.py < fix.patch"}) == (
        True,
        False,
        "target.py",
    )
    assert infer_tool_call_semantics(
        "bash", {"command": "patch --input fix.patch target.py"}
    ) == (True, False, "target.py")

    # Challenge B: perl -pie and perl -pi.<suffix> containing 'e'/'f' vs non-inplace perl -e.
    for perl_cmd in (
        "perl -pie 's/a/b/' file.py",
        "perl -pi.save -e 's/a/b/' file.py",
        "perl -pi.diff -e 's/a/b/' file.py",
        "perl -pi.ref -e 's/a/b/' file.py",
        "perl -pi.bak -e 's/a/b/' file.py",
    ):
        assert infer_tool_call_semantics("bash", {"command": perl_cmd}) == (
            True,
            False,
            "file.py",
        )
    assert infer_tool_call_semantics("bash", {"command": "perl -e 'print \"i\"' file.py"}) == (
        False,
        False,
        None,
    )

    # Challenge C: Multi-line quoted string containing <<EOF does not swallow trailing verify.
    multiline_quoted = "python -c \"print('''\n<<EOF\n''')\"\npytest -q"
    assert infer_tool_call_semantics("bash", {"command": multiline_quoted}) == (
        False,
        True,
        None,
    )
    assert infer_tool_call_semantics(
        "bash", {"command": "cat <<'EOF' > out.py\n# don't do this\nEOF\npytest -q"}
    ) == (True, True, "out.py")

    # Challenge D: &> / &>> / >| redirections and bundled env -iv flags.
    assert infer_tool_call_semantics("bash", {"command": "echo hi &> out.py"}) == (
        True,
        False,
        "out.py",
    )
    assert infer_tool_call_semantics("bash", {"command": "echo hi &>> out.py"}) == (
        True,
        False,
        "out.py",
    )
    assert infer_tool_call_semantics("bash", {"command": "echo hi &>/dev/null"}) == (
        False,
        False,
        None,
    )
    assert infer_tool_call_semantics("bash", {"command": "echo hi >| out.py"}) == (
        True,
        False,
        "out.py",
    )
    assert infer_tool_call_semantics("bash", {"command": "echo hi 1>| out.py"}) == (
        True,
        False,
        "out.py",
    )
    for non_mut_cmd in (
        "echo hi 2>/dev/null",
        "echo hi 2>&1",
        "echo hi >&2",
        "echo hi && echo bye",
    ):
        assert infer_tool_call_semantics("bash", {"command": non_mut_cmd}) == (
            False,
            False,
            None,
        )
    assert infer_tool_call_semantics("bash", {"command": "env -iv pytest -q"}) == (
        False,
        True,
        None,
    )


def test_sed_perl_redirections_perl_value_flags_patch_backup_and_env_bundled_regressions() -> None:
    # Challenge E: Trailing redirections on sed -i / perl -i do not corrupt edited_file_path.
    for cmd in (
        "sed -i 's/a/b/' file.py 2>/dev/null",
        "sed -i 's/a/b/' file.py 2> /dev/null",
        "sed -i 's/a/b/' file.py 2>err.log",
        "sed -i 's/a/b/' file.py < input.txt",
        "sed -i 's/a/b/' file.py > /dev/null",
        "sed -i --expression='s/a/b/' file.py 2>&1",
        "perl -pi -e 's/a/b/' file.py &>/dev/null",
        "perl -pi -e 's/a/b/' file.py 2>/dev/null",
    ):
        assert infer_tool_call_semantics("bash", {"command": cmd}) == (
            True,
            False,
            "file.py",
        )

    # Challenge F: Perl value-taking short options (M, m, I, C, d, D, x) stop flag scanning
    # so 'i' inside module/include names does not trigger false-positive in-place edit.
    for readonly_perl in (
        "perl -Mstrict -e 'print 1' file.py",
        "perl -Mwarnings -e 'print 1' file.py",
        "perl -mstrict -e 'print 1' file.py",
        "perl -Iinclude -e 'print 1' file.py",
        "perl -I include -e 'print 1' file.py",
        "perl -pIinclude -e 'print 1' file.py",
        "perl -Cutf8 -e 'print 1' file.py",
        "perl -d:NYTProf -e 'print 1' file.py",
        "perl -Di -e 'print 1' file.py",
        "perl -xinclude -e 'print 1' file.py",
    ):
        assert infer_tool_call_semantics("bash", {"command": readonly_perl}) == (
            False,
            False,
            None,
        )

    for inplace_perl in (
        "perl -i -Mstrict -e 's/a/b/' file.py",
        "perl -pi -Mstrict -e 's/a/b/' file.py",
        "perl -I include -pi -e 's/a/b/' file.py",
    ):
        assert infer_tool_call_semantics("bash", {"command": inplace_perl}) == (
            True,
            False,
            "file.py",
        )

    # Challenge G: patch -b (--backup) is boolean (does not swallow target.py); -B still takes arg.
    for patch_cmd in (
        "patch -b target.py < fix.patch",
        "patch -p1 -b target.py < fix.patch",
        "patch -bp1 target.py < fix.patch",
        "patch -B orig_ target.py < fix.patch",
    ):
        assert infer_tool_call_semantics("bash", {"command": patch_cmd}) == (
            True,
            False,
            "target.py",
        )

    # Challenge H: env bundled short boolean flags ending in value-taking flags (u, C, S).
    for env_cmd in (
        "env -iu PYTHONPATH pytest -q",
        "env -ivC /repo pytest -q",
        "env -iuPYTHONPATH pytest -q",
        "env -i0S 'FOO=1' ruff check src",
    ):
        assert infer_tool_call_semantics("bash", {"command": env_cmd}) == (
            False,
            True,
            None,
        )


def test_shell_tool_aliases_and_inline_python_or_test_script_verify_classification() -> None:
    """run_shell_command/shell_command and non-mutating inline/script Python verify checks."""
    # 1. qwen-coder / gemini-cli / codex official shell tool aliases: edit, verify, and read.
    for shell_tool in ("run_shell_command", "shell_command"):
        assert infer_tool_call_semantics(
            shell_tool, {"command": "sed -i 's/old/new/' app.py"}
        ) == (True, False, "app.py")
        assert infer_tool_call_semantics(
            shell_tool, {"command": "pytest -q"}
        ) == (False, True, None)
        assert infer_tool_call_semantics(
            shell_tool, {"command": "cat app.py"}
        ) == (False, False, None)
        assert infer_tool_call_semantics(
            shell_tool,
            {"command": 'python3 -c "import json; d = json.load(open(\'sample.json\')); assert d"'},
        ) == (False, True, None)

    # 2. Non-mutating inline python -c / python3 -c verification scripts -> is_verify=True.
    positive_inline_cmds = (
        'python -c "assert 1 + 1 == 2"',
        'python3 -u -c "assert True"',
        'python3 -c"assert True"',
        'python3 -c "data = open(\'sample.json\').read(); assert len(data) > 0"',
        'python3 -c "data = open(\'sample.json\', \'r\').read(); assert data"',
        'python3 -c "import pytest; pytest.main([\'-q\'])"',
        'python3 -c "import unittest; unittest.main()"',
        'python3 -c "import unittest; unittest.TextTestRunner().run(unittest.TestSuite())"',
        'python3 -c "import doctest; doctest.testmod()"',
        'python3 -c "import doctest; doctest.testfile(\'README.md\')"',
        'python3 -c "import pytest as pt; pt.main([\'-q\'])"',
        'python3 -c "from pytest import main; main([\'-q\'])"',
        (
            'python3 -c "from pathlib import Path; '
            'data = Path(\'sample.json\').open(\'r\').read(); assert data"'
        ),
        'python3 -c "import io; data = io.open(\'sample.json\', \'r\').read(); assert data"',
    )
    for cmd in positive_inline_cmds:
        assert infer_tool_call_semantics("run_shell_command", {"command": cmd}) == (
            False,
            True,
            None,
        ), f"Expected is_verify=True for {cmd!r}"

    # 3. Dedicated Python test/verify script invocations -> is_verify=True vs non-test -> False.
    for test_script_cmd in (
        "python3 test_parser.py",
        "python tests/verify.py",
        "python3 -u suite/parser_test.py",
        "python3 verify_contract.py",
    ):
        assert infer_tool_call_semantics("shell_command", {"command": test_script_cmd}) == (
            False,
            True,
            None,
        ), f"Expected is_verify=True for {test_script_cmd!r}"

    for non_test_script_cmd in ("python3 app.py", "python scripts/build.py"):
        assert infer_tool_call_semantics("shell_command", {"command": non_test_script_cmd}) == (
            False,
            False,
            None,
        ), f"Expected is_verify=False for {non_test_script_cmd!r}"

    # 4. Adversarial / mutating / aliased / starred-open / non-verifying inline python -c
    # MUST remain is_verify=False.
    negative_inline_cmds = (
        'python -u -c "import pytest"',
        'python -c "print(\'ok\')"',
        'python -c "open(\'x.py\',\'w\').write(\'1\'); assert True"',
        'python -c "open(\'x.py\', mode=m); assert True"',
        'python -c "Path(\'x.py\').write_text(\'1\'); assert True"',
        'python -c "os.remove(\'x.py\'); assert True"',
        'python -c "subprocess.run([\'rm\']); assert True"',
        'python -c "exec(\'assert True\')"',
        'python -c "eval(\'1 == 1\'); assert True"',
        'python -c "assert ("',
        'python -c "import os as o; o.remove(\'x.py\'); assert True"',
        'python -c "from os import remove; remove(\'x.py\'); assert True"',
        'python -c "from subprocess import run as r; r([\'rm\', \'x\']); assert True"',
        'python -c "from shutil import rmtree; rmtree(\'dir\'); assert True"',
        'python -c "from os import *; assert True"',
        'python -c "__import__(\'os\').remove(\'x.py\'); assert True"',
        (
            'python -c "from pathlib import Path; '
            'Path(\'x.py\').open(\'w\').write(\'1\'); assert True"'
        ),
        'python -c "import io; io.open(\'x.py\', \'w\').write(\'1\'); assert True"',
        'python -c "from io import open as o; o(\'x.py\', \'w\'); assert True"',
        'python -c "import builtins; builtins.open(\'x.py\', \'w\'); assert True"',
        'python -c "import os; os.open(\'x.py\', os.O_WRONLY | os.O_CREAT); assert True"',
        'python -c "args = (\'x.py\', \'w\'); open(*args); assert True"',
        'python -c "open(\'x.py\', **{\'mode\': \'w\'}); assert True"',
    )
    for cmd in negative_inline_cmds:
        _, is_verify, _ = infer_tool_call_semantics("run_shell_command", {"command": cmd})
        assert is_verify is False, f"Expected is_verify=False for {cmd!r}"

