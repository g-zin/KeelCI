"""End-to-end tests for Harbor task.toml/job.yaml lockfile generation, tamper checks, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from keelci.cli.main import app
from keelci.manifest.lockfile import (
    LockIntegrityError,
    build_lock_from_harbor,
    diff_locks,
    load_lock,
    save_lock,
)
from keelci.manifest.schema import (
    EnvironmentSpec,
    HarnessControl,
    HarnessLock,
    HarnessSpec,
    ModelSpec,
    ScorerSpec,
    ToolContractHashes,
    ToolProbeSpec,
    ToolSpec,
)
from keelci.manifest.tool_contract import (
    ToolDriftSeverity,
    UnsafeProbeError,
    diff_tool_contracts,
)
from keelci.protocols import ExitCode

runner = CliRunner()

SAMPLE_TASK_TOML = """
schema_version = "1.4"

[environment]
docker_image = "python:3.12-slim"
os = "linux"
cpus = 4
memory_mb = 8192
network_mode = "allowlist"
allowed_hosts = ["localhost"]

[[environment.mcp_servers]]
name = "repo-search"
transport = "stdio"
command = "python"
args = ["-m", "repo_search_mcp"]

[agent]
timeout_sec = 300

[verifier]
environment_mode = "separate"
"""

SAMPLE_JOB_YAML = """
agents:
  - name: terminus-2
    model_name: ollama/qwen2.5-coder:32b
    base_url: http://localhost:11434/v1
    reasoning_effort: high
    kwargs:
      max_turns: 40
"""


def _write_harbor_fixture(
    root: Path, tool_desc: str, verifier_body: str = "assert True\n"
) -> dict[str, Path]:
    task_dir = root / "task"
    tests_dir = task_dir / "tests"
    prompts_dir = root / "prompts"
    tests_dir.mkdir(parents=True)
    prompts_dir.mkdir(parents=True)

    task_toml = task_dir / "task.toml"
    task_toml.write_text(SAMPLE_TASK_TOML, encoding="utf-8")
    (tests_dir / "test_outputs.py").write_text(verifier_body, encoding="utf-8")
    (prompts_dir / "system.md").write_text("Always run pytest after edits.", encoding="utf-8")

    job_yaml = root / "job.yaml"
    job_yaml.write_text(SAMPLE_JOB_YAML, encoding="utf-8")

    tools_json = root / "tools.json"
    tools_json.write_text(
        json.dumps(
            [
                {
                    "name": "mcp://repo-search/query_symbols",
                    "transport": "mcp-stdio",
                    "description": tool_desc,
                    "annotations": {"readOnlyHint": True, "destructiveHint": False},
                    "inputSchema": {
                        "type": "object",
                        "properties": {"symbol": {"type": "string", "description": "Symbol name"}},
                        "required": ["symbol"],
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    return {
        "task_toml": task_toml,
        "job_yaml": job_yaml,
        "prompts": prompts_dir,
        "tools_json": tools_json,
    }


def test_cli_lock_and_clean_diff(tmp_path: Path) -> None:
    fx = _write_harbor_fixture(tmp_path / "base", "Query repo symbols using UTC timestamps.")
    lock_a = tmp_path / "base.lock.yaml"
    lock_b = tmp_path / "cand.lock.yaml"

    for out in (lock_a, lock_b):
        res = runner.invoke(
            app,
            [
                "lock",
                "--task-toml",
                str(fx["task_toml"]),
                "--job-config",
                str(fx["job_yaml"]),
                "--prompts",
                str(fx["prompts"]),
                "--tools-json",
                str(fx["tools_json"]),
                "--output",
                str(out),
            ],
        )
        assert res.exit_code == ExitCode.OK, res.output

    loaded = load_lock(lock_a)
    assert loaded.verify_integrity() is True
    assert loaded.model.provider == "ollama"
    assert loaded.model.model_id == "qwen2.5-coder:32b"
    assert loaded.harness.name == "terminus-2"
    assert loaded.environment.cpus == 4
    assert loaded.environment.memory_mb == 8192

    diff_res = runner.invoke(app, ["diff", str(lock_a), str(lock_b), "--json"])
    assert diff_res.exit_code == ExitCode.OK, diff_res.output
    payload = json.loads(diff_res.output)
    assert payload["changed_axes"] == []
    assert payload["recommended_exit_code"] == 0


def test_cli_diff_exits_3_on_utc_to_local_tool_contract_drift(tmp_path: Path) -> None:
    fx_base = _write_harbor_fixture(tmp_path / "base", "Query repo symbols using UTC timestamps.")
    fx_cand = _write_harbor_fixture(tmp_path / "cand", "Query repo symbols using local timestamps.")
    lock_base = tmp_path / "base.lock.yaml"
    lock_cand = tmp_path / "cand.lock.yaml"

    for fx, out in ((fx_base, lock_base), (fx_cand, lock_cand)):
        res = runner.invoke(
            app,
            [
                "lock",
                "--task-toml",
                str(fx["task_toml"]),
                "--job-config",
                str(fx["job_yaml"]),
                "--prompts",
                str(fx["prompts"]),
                "--tools-json",
                str(fx["tools_json"]),
                "--output",
                str(out),
            ],
        )
        assert res.exit_code == ExitCode.OK

    diff_res = runner.invoke(app, ["diff", str(lock_base), str(lock_cand), "--json"])
    assert diff_res.exit_code == ExitCode.CONTRACT_MISMATCH
    payload = json.loads(diff_res.output)
    assert "TOOL_ENV" in payload["changed_axes"]
    assert payload["tool_contract_diffs"][0]["severity"] == "CRITICAL_NL_CONTRACT_SHIFT"


def test_cli_diff_exits_3_on_scorer_drift(tmp_path: Path) -> None:
    fx_base = _write_harbor_fixture(
        tmp_path / "base", "Same desc.", verifier_body="assert 1 == 1\n"
    )
    fx_cand = _write_harbor_fixture(
        tmp_path / "cand", "Same desc.", verifier_body="assert 1 == 2\n"
    )
    lock_base = tmp_path / "base.lock.yaml"
    lock_cand = tmp_path / "cand.lock.yaml"

    for fx, out in ((fx_base, lock_base), (fx_cand, lock_cand)):
        res = runner.invoke(
            app,
            [
                "lock",
                "--task-toml",
                str(fx["task_toml"]),
                "--job-config",
                str(fx["job_yaml"]),
                "--output",
                str(out),
            ],
        )
        assert res.exit_code == ExitCode.OK

    diff_res = runner.invoke(app, ["diff", str(lock_base), str(lock_cand), "--json"])
    assert diff_res.exit_code == ExitCode.CONTRACT_MISMATCH
    payload = json.loads(diff_res.output)
    assert payload["scorer_drift_detected"] is True
    assert "SCORER" in payload["changed_axes"]


def test_load_lock_rejects_tampered_lockfile(tmp_path: Path) -> None:
    fx = _write_harbor_fixture(tmp_path / "base", "Same desc.")
    lock_path = tmp_path / "tampered.lock.yaml"
    res = runner.invoke(
        app,
        ["lock", "--task-toml", str(fx["task_toml"]), "--output", str(lock_path)],
    )
    assert res.exit_code == ExitCode.OK

    # Tamper with memory_mb without re-sealing
    tampered = lock_path.read_text(encoding="utf-8").replace("memory_mb: 8192", "memory_mb: 2048")
    lock_path.write_text(tampered, encoding="utf-8")

    with pytest.raises(LockIntegrityError):
        load_lock(lock_path, verify=True)

    # CLI exits with USAGE_CONFIG (2) on tampered lockfile
    cli_res = runner.invoke(app, ["diff", str(lock_path), str(lock_path)])
    assert cli_res.exit_code == ExitCode.USAGE_CONFIG


def test_harness_lock_canonical_payload_is_order_invariant_for_controls_probes_and_hosts() -> None:
    sha_a = "sha256:" + "a" * 64
    sha_b = "sha256:" + "b" * 64
    sha_c = "sha256:" + "c" * 64

    ctrl_1 = HarnessControl(id="c1", kind="prompt_block")
    ctrl_2 = HarnessControl(id="c2", kind="retry_wrapper")
    probe_1 = ToolProbeSpec(
        id="p1",
        volatile_jsonpaths=["$.z", "$.a"],
        invariants=["len > 0", "has_id"],
    )
    probe_2 = ToolProbeSpec(
        id="p2",
        volatile_jsonpaths=["$.b"],
        invariants=["ok"],
    )
    tool_1 = ToolSpec(
        name="tool_a",
        transport="mcp-stdio",
        contract=ToolContractHashes(wire_schema_sha256=sha_a, nl_desc_sha256=sha_b),
        probes=[probe_1, probe_2],
    )
    tool_2 = ToolSpec(
        name="tool_b",
        transport="mcp-stdio",
        contract=ToolContractHashes(wire_schema_sha256=sha_a, nl_desc_sha256=sha_b),
        probes=[],
    )

    lock_a = HarnessLock(
        model=ModelSpec(provider="ollama", model_id="qwen"),
        harness=HarnessSpec(name="h1", controls=[ctrl_1, ctrl_2]),
        tools=[tool_1, tool_2],
        environment=EnvironmentSpec(allowed_hosts=["b.local", "a.local"]),
        scorer=ScorerSpec(scorer_sha256=sha_c),
    ).seal()

    probe_1_rev = ToolProbeSpec(
        id="p1",
        volatile_jsonpaths=["$.a", "$.z"],
        invariants=["has_id", "len > 0"],
    )
    tool_1_rev = ToolSpec(
        name="tool_a",
        transport="mcp-stdio",
        contract=ToolContractHashes(wire_schema_sha256=sha_a, nl_desc_sha256=sha_b),
        probes=[probe_2, probe_1_rev],
    )
    lock_b = HarnessLock(
        model=ModelSpec(provider="ollama", model_id="qwen"),
        harness=HarnessSpec(name="h1", controls=[ctrl_2, ctrl_1]),
        tools=[tool_2, tool_1_rev],
        environment=EnvironmentSpec(allowed_hosts=["a.local", "b.local"]),
        scorer=ScorerSpec(scorer_sha256=sha_c),
    ).seal()

    assert lock_a.lock_sha256 == lock_b.lock_sha256
    diff = diff_locks(lock_a, lock_b)
    assert diff.changed_axes == []
    assert diff.recommended_exit_code == ExitCode.OK


def test_cli_exits_usage_config_on_malformed_yaml_toml_and_non_mapping_job(
    tmp_path: Path,
) -> None:
    bad_job = tmp_path / "bad_job.yaml"
    bad_job.write_text("agents:\n  - [unclosed\n", encoding="utf-8")
    res_bad_yaml = runner.invoke(
        app, ["lock", "--job-config", str(bad_job), "--output", str(tmp_path / "out.yaml")]
    )
    assert res_bad_yaml.exit_code == ExitCode.USAGE_CONFIG

    list_job = tmp_path / "list_job.yaml"
    list_job.write_text("- not-a-mapping\n", encoding="utf-8")
    res_list_yaml = runner.invoke(
        app, ["lock", "--job-config", str(list_job), "--output", str(tmp_path / "out2.yaml")]
    )
    assert res_list_yaml.exit_code == ExitCode.USAGE_CONFIG

    bad_toml = tmp_path / "bad_task.toml"
    bad_toml.write_text("schema_version = [unclosed\n", encoding="utf-8")
    res_bad_toml = runner.invoke(
        app, ["lock", "--task-toml", str(bad_toml), "--output", str(tmp_path / "out3.yaml")]
    )
    assert res_bad_toml.exit_code == ExitCode.USAGE_CONFIG

    bad_lock = tmp_path / "bad.lock.yaml"
    bad_lock.write_text("model: {broken: [yaml\n", encoding="utf-8")
    with pytest.raises(LockIntegrityError):
        load_lock(bad_lock)
    res_diff_bad_yaml = runner.invoke(app, ["diff", str(bad_lock), str(bad_lock)])
    assert res_diff_bad_yaml.exit_code == ExitCode.USAGE_CONFIG


def test_lock_sanitizes_endpoint_url_and_redacts_secrets_without_touching_max_tokens(
    tmp_path: Path,
) -> None:
    def _build_with_secret(secret_suffix: str) -> tuple[Path, str]:
        sub = tmp_path / f"run_{secret_suffix}"
        sub.mkdir()
        job = sub / "job.yaml"
        job.write_text(
            f"""
agents:
  - name: terminus-2
    model_name: openai/gpt-4.1
    base_url: "https://alice:s3cr3t_{secret_suffix}@api.example.com:8443/v1?api_key=sk-proj-{secret_suffix}1234567890#frag"
    reasoning_effort: medium
    model_params:
      max_tokens: 4096
      api_key: "sk-live-{secret_suffix}99999999"
    kwargs:
      max_turns: 40
      max_tokens: 8192
      trigger_tokens: 24000
      api_key: "sk-live-{secret_suffix}12345678"
      nested:
        Authorization: "Bearer tok_{secret_suffix}"
        auth_token: "ghp_{secret_suffix}abcdefghijklmnop1234"
        hf_token: "hf_{secret_suffix}abcdefghijklmnop1234"
        note: "inline AIzaSyD_{secret_suffix}12345678901234567890"
""",
            encoding="utf-8",
        )
        out = sub / "harness.lock.yaml"
        res = runner.invoke(app, ["lock", "--job-config", str(job), "--output", str(out)])
        assert res.exit_code == ExitCode.OK, res.output
        return out, out.read_text(encoding="utf-8")

    lock_path_a, yaml_a = _build_with_secret("alpha")
    lock_path_b, yaml_b = _build_with_secret("beta")
    loaded_a = load_lock(lock_path_a)
    loaded_b = load_lock(lock_path_b)

    assert loaded_a.model.endpoint_fingerprint == "https://api.example.com:8443/v1"
    assert loaded_a.model.params["max_tokens"] == 4096
    assert str(loaded_a.model.params["api_key"]).startswith("<REDACTED:sha256:")
    assert loaded_a.harness.kwargs["max_turns"] == 40
    assert loaded_a.harness.kwargs["max_tokens"] == 8192
    assert loaded_a.harness.kwargs["trigger_tokens"] == 24000
    assert str(loaded_a.harness.kwargs["api_key"]).startswith("<REDACTED:sha256:")
    nested = loaded_a.harness.kwargs["nested"]
    assert str(nested["Authorization"]).startswith("<REDACTED:sha256:")
    assert str(nested["auth_token"]).startswith("<REDACTED:sha256:")
    assert str(nested["hf_token"]).startswith("<REDACTED:sha256:")
    assert str(nested["note"]).startswith("<REDACTED:sha256:")

    for leaked in (
        "s3cr3t_alpha",
        "sk-proj-alpha",
        "sk-live-alpha",
        "tok_alpha",
        "ghp_alpha",
        "hf_alpha",
        "AIzaSyD_alpha",
    ):
        assert leaked not in yaml_a
    assert "s3cr3t_beta" not in yaml_b

    # Rotating secret changes lock_sha256 deterministically without leaking plaintext
    assert loaded_a.lock_sha256 != loaded_b.lock_sha256


def test_mcp_server_dedup_probes_ingestion_and_verifier_kind(tmp_path: Path) -> None:
    task_toml = tmp_path / "task.toml"
    task_toml.write_text(
        """
schema_version = "1.4"

[environment]
os = "linux"

[[environment.mcp_servers]]
name = "repo-search"
transport = "stdio"
command = "python"
args = ["-m", "repo_search_mcp"]

[[environment.mcp_servers]]
name = "other-srv"
transport = "sse"
url = "http://localhost:9000/sse"

[verifier]
kind = "llm_judge"
judge_model_id = "openai/gpt-5"
environment_mode = "shared"
""",
        encoding="utf-8",
    )
    tools_json = tmp_path / "tools.json"
    tools_json.write_text(
        json.dumps(
            {
                "tools": [
                    {
                        "name": "mcp://repo-search/query_symbols",
                        "transport": "mcp-stdio",
                        "description": "Query symbols in UTC.",
                        "probes": [
                            {
                                "id": "smoke",
                                "mode": "fixture_server",
                                "volatile_jsonpaths": ["$.ts"],
                                "invariants": ["ok"],
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    lock = build_lock_from_harbor(task_toml_path=task_toml, tools_json_path=tools_json)
    tool_names = [t.name for t in lock.tools]
    assert tool_names == ["mcp://other-srv", "mcp://repo-search/query_symbols"]
    repo_tool = next(t for t in lock.tools if t.name == "mcp://repo-search/query_symbols")
    assert len(repo_tool.probes) == 1
    assert repo_tool.probes[0].id == "smoke"
    assert repo_tool.probes[0].mode == "fixture_server"
    assert repo_tool.probes[0].volatile_jsonpaths == ["$.ts"]

    assert lock.scorer.kind == "llm_judge"
    assert lock.scorer.judge_model_id == "openai/gpt-5"
    assert lock.scorer.verifier_environment_mode == "shared"


@pytest.mark.parametrize(
    "bad_tools_payload",
    [
        '{"not_tools": []}',
        '"scalar"',
        "123",
        '[{"description": "missing name"}]',
        '["not-an-object"]',
    ],
)
def test_invalid_tools_json_exits_usage_config(tmp_path: Path, bad_tools_payload: str) -> None:
    tools_path = tmp_path / "bad_tools.json"
    tools_path.write_text(bad_tools_payload, encoding="utf-8")

    with pytest.raises(ValueError):
        build_lock_from_harbor(tools_json_path=tools_path)

    res = runner.invoke(
        app, ["lock", "--tools-json", str(tools_path), "--output", str(tmp_path / "out.yaml")]
    )
    assert res.exit_code == ExitCode.USAGE_CONFIG


def test_invalid_verifier_kind_exits_usage_config(tmp_path: Path) -> None:
    task_toml = tmp_path / "task.toml"
    task_toml.write_text('[verifier]\nkind = "bogus_kind"\n', encoding="utf-8")
    res = runner.invoke(
        app, ["lock", "--task-toml", str(task_toml), "--output", str(tmp_path / "out.yaml")]
    )
    assert res.exit_code == ExitCode.USAGE_CONFIG


@pytest.mark.parametrize(
    ("config_kind", "content"),
    [
        ("job", "agents:\n  - model_name: openai/gpt-4o\n    kwargs: 123\n"),
        ("job", "agents: 123\n"),
        ("job", "agents:\n  - 123\n"),
        ("job", "agents:\n  - model_name: openai/gpt-4o\n    model_params: 123\n"),
        ("job", "agents:\n  - model_name: 123\n"),
        ("task", "environment = 123\n"),
        ("task", "agent = 123\n"),
        ("task", "verifier = 123\n"),
        ("task", "[environment]\nallowed_hosts = 123\n"),
        ("task", '[environment]\nallowed_hosts = "localhost"\n'),
        ("task", "[environment]\ngpus = [1]\n"),
        ("task", "[environment]\ngpus = true\n"),
        ("task", "[environment]\ncpus = true\n"),
        ("task", "[environment]\nmemory_mb = 1.5\n"),
        ("task", "[environment]\nmcp_servers = 123\n"),
        ("task", "[agent]\ntimeout_sec = [30]\n"),
        ("task", "[verifier]\ntimeout_sec = true\n"),
    ],
)
def test_mistyped_nested_config_fields_exit_usage_config_without_traceback(
    tmp_path: Path, config_kind: str, content: str
) -> None:
    out_path = tmp_path / "out.lock.yaml"
    if config_kind == "job":
        job_path = tmp_path / "job.yaml"
        job_path.write_text(content, encoding="utf-8")
        args = ["lock", "--job-config", str(job_path), "--output", str(out_path)]
    else:
        task_path = tmp_path / "task.toml"
        task_path.write_text(content, encoding="utf-8")
        args = ["lock", "--task-toml", str(task_path), "--output", str(out_path)]

    res = runner.invoke(app, args)
    assert res.exit_code == ExitCode.USAGE_CONFIG, res.output
    assert "Traceback" not in res.output
    assert "Error:" in res.output


def test_secret_redaction_hardening_schemeless_url_deep_context_and_camelcase_plural(
    tmp_path: Path,
) -> None:
    job = tmp_path / "job.yaml"
    job.write_text(
        """
agents:
  - name: terminus-2
    model_name: openai/gpt-4.1
    base_url: "user:s3cr3tpass@localhost:8443/v1?token=leak#frag"
    model_params:
      max_tokens: 4096
      maxTokens: 2048
      accessToken: "opaque_access_tok_123"
      clientSecret: "opaque_client_sec_456"
    kwargs:
      max_turns: 20
      trigger_tokens: 16384
      prompt_tokens: 512
      apiKeys:
        - "key_one"
        - "key_two"
      credentials:
        primary: "cred_alpha"
      secrets:
        nested:
          opaque: "deep_opaque_secret_789"
      auth:
        nested:
          opaque: "plaintext_secret_999"
""",
        encoding="utf-8",
    )
    out = tmp_path / "hardened.lock.yaml"
    res = runner.invoke(app, ["lock", "--job-config", str(job), "--output", str(out)])
    assert res.exit_code == ExitCode.OK, res.output
    yaml_text = out.read_text(encoding="utf-8")
    loaded = load_lock(out)

    assert loaded.model.endpoint_fingerprint == "localhost:8443/v1"
    assert loaded.model.params["max_tokens"] == 4096
    assert loaded.model.params["maxTokens"] == 2048
    assert str(loaded.model.params["accessToken"]).startswith("<REDACTED:sha256:")
    assert str(loaded.model.params["clientSecret"]).startswith("<REDACTED:sha256:")

    assert loaded.harness.kwargs["max_turns"] == 20
    assert loaded.harness.kwargs["trigger_tokens"] == 16384
    assert loaded.harness.kwargs["prompt_tokens"] == 512
    assert all(str(k).startswith("<REDACTED:sha256:") for k in loaded.harness.kwargs["apiKeys"])
    assert str(loaded.harness.kwargs["credentials"]["primary"]).startswith("<REDACTED:sha256:")
    assert str(loaded.harness.kwargs["secrets"]["nested"]["opaque"]).startswith(
        "<REDACTED:sha256:"
    )
    assert str(loaded.harness.kwargs["auth"]["nested"]["opaque"]).startswith("<REDACTED:sha256:")

    for leaked in (
        "s3cr3tpass",
        "opaque_access_tok_123",
        "opaque_client_sec_456",
        "key_one",
        "key_two",
        "cred_alpha",
        "deep_opaque_secret_789",
        "plaintext_secret_999",
    ):
        assert leaked not in yaml_text


def test_build_lock_extracts_docker_image_digest_and_harness_version(tmp_path: Path) -> None:
    task_toml = tmp_path / "task.toml"
    task_toml.write_text(
        """
schema_version = "1.4"

[environment]
docker_image = "python:3.12-slim"
docker_image_digest = "sha256:1111111111111111111111111111111111111111111111111111111111111111"
os = "linux"
""",
        encoding="utf-8",
    )
    job_yaml = tmp_path / "job.yaml"
    job_yaml.write_text(
        """
agents:
  - name: terminus-2
    version: "2.1.4"
    model_name: ollama/qwen2.5-coder:32b
""",
        encoding="utf-8",
    )

    base_lock = build_lock_from_harbor(task_toml_path=task_toml, job_config_path=job_yaml)
    assert (
        base_lock.environment.docker_image_digest
        == "sha256:1111111111111111111111111111111111111111111111111111111111111111"
    )
    assert base_lock.harness.version == "2.1.4"

    # Mutating either extracted field triggers diff on the corresponding axis
    cand_task = tmp_path / "task_cand.toml"
    cand_task.write_text(
        """
schema_version = "1.4"

[environment]
docker_image = "python:3.12-slim"
docker_image_digest = "sha256:2222222222222222222222222222222222222222222222222222222222222222"
os = "linux"
""",
        encoding="utf-8",
    )
    cand_job = tmp_path / "job_cand.yaml"
    cand_job.write_text(
        """
agents:
  - name: terminus-2
    version: "2.2.0"
    model_name: ollama/qwen2.5-coder:32b
""",
        encoding="utf-8",
    )
    cand_lock = build_lock_from_harbor(task_toml_path=cand_task, job_config_path=cand_job)
    diff = diff_locks(base_lock, cand_lock)
    assert diff.environment_changed is True
    assert diff.harness_changed is True
    assert "HARNESS" in diff.changed_axes
    assert "TOOL_ENV" in diff.changed_axes
    assert diff.recommended_exit_code == ExitCode.OK

    # Absent fields default to None without breaking seal
    minimal_lock = build_lock_from_harbor()
    assert minimal_lock.environment.docker_image_digest is None
    assert minimal_lock.harness.version is None
    assert minimal_lock.verify_integrity() is True

    # Mistyped digest or version fails with ExitCode.USAGE_CONFIG (2) and clean stdout
    bad_task = tmp_path / "bad_task.toml"
    bad_task.write_text('[environment]\ndocker_image_digest = 123\n', encoding="utf-8")
    with pytest.raises(ValueError, match="docker_image_digest"):
        build_lock_from_harbor(task_toml_path=bad_task)
    res_bad_task = runner.invoke(
        app, ["lock", "--task-toml", str(bad_task), "--output", str(tmp_path / "o1.yaml")]
    )
    assert res_bad_task.exit_code == ExitCode.USAGE_CONFIG
    assert res_bad_task.stdout == ""
    assert "Error:" in res_bad_task.stderr

    bad_job = tmp_path / "bad_job.yaml"
    bad_job.write_text("agents:\n  - name: terminus-2\n    version: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        build_lock_from_harbor(job_config_path=bad_job)
    res_bad_job = runner.invoke(
        app, ["lock", "--job-config", str(bad_job), "--output", str(tmp_path / "o2.yaml")]
    )
    assert res_bad_job.exit_code == ExitCode.USAGE_CONFIG
    assert res_bad_job.stdout == ""
    assert "Error:" in res_bad_job.stderr


def test_diff_locks_forwards_strict_probes_and_preserves_json_schema(tmp_path: Path) -> None:
    sha_a = "sha256:" + "a" * 64
    sha_b = "sha256:" + "b" * 64
    sha_c = "sha256:" + "c" * 64
    sha_p = "sha256:" + "d" * 64

    tool_with_probe = ToolSpec(
        name="t1",
        transport="mcp-stdio",
        contract=ToolContractHashes(
            wire_schema_sha256=sha_a, nl_desc_sha256=sha_b, golden_probe_sha256=sha_p
        ),
    )
    tool_without_probe = ToolSpec(
        name="t1",
        transport="mcp-stdio",
        contract=ToolContractHashes(
            wire_schema_sha256=sha_a, nl_desc_sha256=sha_b, golden_probe_sha256=None
        ),
    )
    base_lock = HarnessLock(
        model=ModelSpec(provider="ollama", model_id="qwen"),
        harness=HarnessSpec(name="h1"),
        tools=[tool_with_probe],
        environment=EnvironmentSpec(),
        scorer=ScorerSpec(scorer_sha256=sha_c),
    ).seal()
    cand_lock = HarnessLock(
        model=ModelSpec(provider="ollama", model_id="qwen"),
        harness=HarnessSpec(name="h1"),
        tools=[tool_without_probe],
        environment=EnvironmentSpec(),
        scorer=ScorerSpec(scorer_sha256=sha_c),
    ).seal()

    strict_default = diff_locks(base_lock, cand_lock)
    strict_explicit = diff_locks(base_lock, cand_lock, strict_probes=True)
    for d in (strict_default, strict_explicit):
        assert d.tool_contract_diffs[0].severity == ToolDriftSeverity.CRITICAL_PROBE_REMOVED
        assert d.recommended_exit_code == ExitCode.CONTRACT_MISMATCH
        assert "TOOL_ENV" in d.changed_axes

    non_strict = diff_locks(base_lock, cand_lock, strict_probes=False)
    assert non_strict.tool_contract_diffs[0].severity == ToolDriftSeverity.WARN_PROBE_REMOVED
    assert non_strict.recommended_exit_code == ExitCode.OK
    assert "TOOL_ENV" in non_strict.changed_axes

    expected_keys = {
        "baseline_lock_sha256",
        "candidate_lock_sha256",
        "changed_axes",
        "model_changed",
        "harness_changed",
        "environment_changed",
        "scorer_drift_detected",
        "tool_contract_diffs",
        "field_changes",
        "recommended_exit_code",
    }
    assert set(non_strict.model_dump(mode="json").keys()) == expected_keys

    base_path = tmp_path / "base.lock.yaml"
    cand_path = tmp_path / "cand.lock.yaml"

    save_lock(base_lock, base_path)
    save_lock(cand_lock, cand_path)

    res_strict = runner.invoke(app, ["diff", str(base_path), str(cand_path), "--json"])
    assert res_strict.exit_code == ExitCode.CONTRACT_MISMATCH
    assert res_strict.stderr == ""
    assert json.loads(res_strict.stdout)["recommended_exit_code"] == ExitCode.CONTRACT_MISMATCH

    res_warn = runner.invoke(
        app, ["diff", str(base_path), str(cand_path), "--no-strict-probes", "--json"]
    )
    assert res_warn.exit_code == ExitCode.OK
    assert res_warn.stderr == ""
    parsed = json.loads(res_warn.stdout)
    assert set(parsed.keys()) == expected_keys
    assert parsed["recommended_exit_code"] == ExitCode.OK
    assert parsed["tool_contract_diffs"][0]["severity"] == "WARN_PROBE_REMOVED"


@pytest.mark.parametrize("payload", ["", "# comment only\n", "- list\n", '"scalar"\n', "42\n"])
def test_load_lock_rejects_empty_and_non_dict_yaml_as_lock_integrity_error(
    tmp_path: Path, payload: str
) -> None:
    bad_path = tmp_path / "invalid.lock.yaml"
    bad_path.write_text(payload, encoding="utf-8")

    with pytest.raises(LockIntegrityError):
        load_lock(bad_path)

    res = runner.invoke(app, ["diff", str(bad_path), str(bad_path), "--json"])
    assert res.exit_code == ExitCode.USAGE_CONFIG
    assert res.stdout == ""
    assert "Lockfile error:" in res.stderr


def test_load_lock_rejects_invalid_utf8_as_lock_integrity_error(tmp_path: Path) -> None:
    bin_path = tmp_path / "binary.lock.yaml"
    bin_path.write_bytes(b"\xff\xfe\x00\x80")
    with pytest.raises(LockIntegrityError):
        load_lock(bin_path)


def test_duplicate_tool_probe_and_control_ids_rejected(tmp_path: Path) -> None:
    dup_tools = tmp_path / "dup_tools.json"
    dup_tools.write_text(
        json.dumps([{"name": "t1", "description": "a"}, {"name": "t1", "description": "b"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate tool name"):
        build_lock_from_harbor(tools_json_path=dup_tools)
    res_dup_tool = runner.invoke(
        app, ["lock", "--tools-json", str(dup_tools), "--output", str(tmp_path / "out.yaml")]
    )
    assert res_dup_tool.exit_code == ExitCode.USAGE_CONFIG
    assert res_dup_tool.stdout == ""
    assert "Error:" in res_dup_tool.stderr

    dup_servers = tmp_path / "dup_servers.toml"
    dup_servers.write_text(
        """
[[environment.mcp_servers]]
name = "srv"
transport = "stdio"
command = "echo"

[[environment.mcp_servers]]
name = "srv"
transport = "stdio"
command = "echo"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate tool name"):
        build_lock_from_harbor(task_toml_path=dup_servers)

    dup_probes = tmp_path / "dup_probes.json"
    dup_probes.write_text(
        json.dumps(
            [
                {
                    "name": "t_probe",
                    "probes": [
                        {"id": "p1", "mode": "fixture_server"},
                        {"id": "p1", "mode": "fixture_server"},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate probe id"):
        build_lock_from_harbor(tools_json_path=dup_probes)

    with pytest.raises(ValueError, match=r"Duplicate control\.id"):
        build_lock_from_harbor(
            controls=[
                HarnessControl(id="c1", kind="prompt_block"),
                HarnessControl(id="c1", kind="retry_wrapper"),
            ]
        )

    # Hand-edited lockfile with duplicate tool names fails on load_lock(..., verify=False)
    sha_a = "sha256:" + "a" * 64
    valid_lock = build_lock_from_harbor()
    raw_dict = valid_lock.model_dump(mode="json")
    raw_tool = {
        "name": "dup_t",
        "transport": "mcp-stdio",
        "contract": {"wire_schema_sha256": sha_a, "nl_desc_sha256": sha_a},
    }
    raw_dict["tools"] = [raw_tool, raw_tool]
    dup_lock_path = tmp_path / "dup.lock.yaml"

    dup_lock_path.write_text(yaml.safe_dump(raw_dict), encoding="utf-8")
    with pytest.raises(ValueError, match=r"Duplicate tool\.name"):
        load_lock(dup_lock_path, verify=False)

    res_dup_diff = runner.invoke(
        app, ["diff", str(dup_lock_path), str(dup_lock_path), "--no-verify", "--json"]
    )
    assert res_dup_diff.exit_code == ExitCode.USAGE_CONFIG
    assert res_dup_diff.stdout == ""
    assert "Lockfile error:" in res_dup_diff.stderr

    # diff_tool_contracts rejects duplicates directly
    t_spec = ToolSpec(
        name="t_dup",
        transport="mcp-stdio",
        contract=ToolContractHashes(wire_schema_sha256=sha_a, nl_desc_sha256=sha_a),
    )
    with pytest.raises(ValueError, match="Duplicate baseline"):
        diff_tool_contracts([t_spec, t_spec], [t_spec])
    with pytest.raises(ValueError, match="Duplicate candidate"):
        diff_tool_contracts([t_spec], [t_spec, t_spec])


def test_cli_oserror_and_json_stderr_purity(tmp_path: Path) -> None:
    dir_path = tmp_path / "a_dir"
    dir_path.mkdir()

    res_lock_dir_input = runner.invoke(
        app,
        ["lock", "--task-toml", str(dir_path), "--output", str(tmp_path / "out.yaml")],
    )
    assert res_lock_dir_input.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_lock_dir_input.output
    assert res_lock_dir_input.stdout == ""
    assert "Error:" in res_lock_dir_input.stderr

    res_lock_dir_output = runner.invoke(app, ["lock", "--output", str(dir_path)])
    assert res_lock_dir_output.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_lock_dir_output.output
    assert res_lock_dir_output.stdout == ""
    assert "Error:" in res_lock_dir_output.stderr

    res_diff_dir = runner.invoke(app, ["diff", str(dir_path), str(dir_path), "--json"])
    assert res_diff_dir.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_diff_dir.output
    assert res_diff_dir.stdout == ""
    assert "Lockfile error:" in res_diff_dir.stderr

    missing = tmp_path / "missing.lock.yaml"
    res_diff_missing = runner.invoke(app, ["diff", str(missing), str(missing), "--json"])
    assert res_diff_missing.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_diff_missing.output
    assert res_diff_missing.stdout == ""
    assert "Lockfile error:" in res_diff_missing.stderr

    tampered = tmp_path / "tampered.lock.yaml"
    res_create = runner.invoke(app, ["lock", "--output", str(tampered)])
    assert res_create.exit_code == ExitCode.OK
    tampered.write_text(
        tampered.read_text(encoding="utf-8").replace("linux", "windows"),
        encoding="utf-8",
    )
    res_diff_tampered = runner.invoke(app, ["diff", str(tampered), str(tampered), "--json"])
    assert res_diff_tampered.exit_code == ExitCode.USAGE_CONFIG
    assert "Traceback" not in res_diff_tampered.output
    assert res_diff_tampered.stdout == ""
    assert "Lockfile error:" in res_diff_tampered.stderr


def test_cli_lock_with_tool_probes_fixtures_and_constraints_and_diff_drift(
    tmp_path: Path,
) -> None:
    fx_base = _write_harbor_fixture(tmp_path / "base", "Query repo symbols using UTC timestamps.")
    fx_cand = _write_harbor_fixture(tmp_path / "cand", "Query repo symbols using UTC timestamps.")

    probes_yaml = tmp_path / "tool_probes.yaml"
    probes_yaml.write_text(
        """
schema_version: "1.0"
probes:
  "mcp://repo-search/query_symbols":
    - id: smoke
      mode: read_only_sandbox
      args:
        symbol: "HarnessLock"
      volatile_jsonpaths:
        - "$.meta.request_id"
      invariants:
        - "not_error"
        - "$.ok == true"
        - "len($.matches) > 0"
""",
        encoding="utf-8",
    )

    constraints_yaml = tmp_path / "constraints.yaml"
    constraints_yaml.write_text(
        """
schema_version: "1.0"
rules:
  - id: no_rm
    tier: HARD_BOUNDARY
    description: Block destructive shell rm calls.
    forbidden_arg_regexes:
      cmd: "rm\\\\s+-rf"
  - id: read_first
    tier: SOFT_ORG_POLICY
    description: Read before writing.
    required_precondition_tools:
      - read_file
  - id: utc_fact
    tier: FACT_CANARY
    description: Keep UTC contract.
    canary_fact_tokens:
      - UTC
""",
        encoding="utf-8",
    )

    fixtures_base = tmp_path / "fixtures_base.json"
    fixtures_base.write_text(
        json.dumps(
            {
                "mcp://repo-search/query_symbols#smoke": {
                    "isError": False,
                    "structuredContent": {
                        "ok": True,
                        "meta": {"request_id": "req-001"},
                        "matches": [{"file": "schema.py", "line": 162}],
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    fixtures_cand = tmp_path / "fixtures_cand.json"
    fixtures_cand.write_text(
        json.dumps(
            {
                "mcp://repo-search/query_symbols#smoke": {
                    "isError": False,
                    "structuredContent": {
                        "ok": True,
                        "meta": {"request_id": "req-999"},
                        "matches": [{"file": "schema.py", "line": "162"}],  # int -> str drift!
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    lock_base = tmp_path / "base.lock.yaml"
    lock_cand = tmp_path / "cand.lock.yaml"

    for fx, fixtures_path, out_lock in (
        (fx_base, fixtures_base, lock_base),
        (fx_cand, fixtures_cand, lock_cand),
    ):
        res = runner.invoke(
            app,
            [
                "lock",
                "--task-toml",
                str(fx["task_toml"]),
                "--job-config",
                str(fx["job_yaml"]),
                "--prompts",
                str(fx["prompts"]),
                "--tools-json",
                str(fx["tools_json"]),
                "--tool-probes",
                str(probes_yaml),
                "--probe-fixtures",
                str(fixtures_path),
                "--constraints",
                str(constraints_yaml),
                "--output",
                str(out_lock),
            ],
        )
        assert res.exit_code == ExitCode.OK, res.output

    loaded_base = load_lock(lock_base)
    assert loaded_base.verify_integrity() is True
    query_tool = next(
        t for t in loaded_base.tools if t.name == "mcp://repo-search/query_symbols"
    )
    assert query_tool.contract.golden_probe_sha256 is not None
    assert query_tool.contract.golden_probe_sha256.startswith("sha256:")

    diff_res = runner.invoke(app, ["diff", str(lock_base), str(lock_cand), "--json"])
    assert diff_res.exit_code == ExitCode.CONTRACT_MISMATCH
    assert diff_res.stderr == ""
    payload = json.loads(diff_res.stdout)
    assert payload["recommended_exit_code"] == ExitCode.CONTRACT_MISMATCH
    assert payload["tool_contract_diffs"][0]["golden_probe_changed"] is True
    assert payload["tool_contract_diffs"][0]["severity"] == "CRITICAL_RETURN_SHAPE_DRIFT"


def test_cli_lock_exits_usage_config_on_unsafe_probe_and_bad_configs(tmp_path: Path) -> None:
    tools_json = tmp_path / "tools.json"
    tools_json.write_text(
        json.dumps(
            [
                {
                    "name": "mcp://fs/write_file",
                    "transport": "mcp-stdio",
                    "description": "Write file to disk.",
                    "annotations": {"readOnlyHint": False, "destructiveHint": True},
                }
            ]
        ),
        encoding="utf-8",
    )
    unsafe_probes = tmp_path / "unsafe_probes.yaml"
    unsafe_probes.write_text(
        """
schema_version: "1.0"
probes:
  "mcp://fs/write_file":
    - id: dangerous
      mode: read_only_sandbox
""",
        encoding="utf-8",
    )

    with pytest.raises(UnsafeProbeError):
        build_lock_from_harbor(tools_json_path=tools_json, tool_probes_path=unsafe_probes)

    res_unsafe = runner.invoke(
        app,
        [
            "lock",
            "--tools-json",
            str(tools_json),
            "--tool-probes",
            str(unsafe_probes),
            "--output",
            str(tmp_path / "out_unsafe.yaml"),
        ],
    )
    assert res_unsafe.exit_code == ExitCode.USAGE_CONFIG
    assert res_unsafe.stdout == ""
    assert "Traceback" not in res_unsafe.output
    assert "Error:" in res_unsafe.stderr

    bad_constraints = tmp_path / "bad_constraints.yaml"
    bad_constraints.write_text(
        """
schema_version: "1.0"
rules:
  - id: broken
    tier: HARD_BOUNDARY
    description: Invalid regex.
    forbidden_arg_regexes:
      cmd: "[unclosed"
""",
        encoding="utf-8",
    )
    res_bad_constraints = runner.invoke(
        app,
        [
            "lock",
            "--constraints",
            str(bad_constraints),
            "--output",
            str(tmp_path / "out_bad_c.yaml"),
        ],
    )
    assert res_bad_constraints.exit_code == ExitCode.USAGE_CONFIG
    assert res_bad_constraints.stdout == ""
    assert "Traceback" not in res_bad_constraints.output
    assert "Error:" in res_bad_constraints.stderr

    bad_probes = tmp_path / "bad_probes.yaml"
    bad_probes.write_text("probes: [unclosed\n", encoding="utf-8")
    res_bad_probes = runner.invoke(
        app,
        [
            "lock",
            "--tool-probes",
            str(bad_probes),
            "--output",
            str(tmp_path / "out_bad_p.yaml"),
        ],
    )
    assert res_bad_probes.exit_code == ExitCode.USAGE_CONFIG
    assert res_bad_probes.stdout == ""
    assert "Traceback" not in res_bad_probes.output
    assert "Error:" in res_bad_probes.stderr
