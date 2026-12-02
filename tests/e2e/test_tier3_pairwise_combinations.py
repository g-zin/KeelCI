"""Tier 3 pairwise cross-feature combination E2E tests (`T3-01`-`T3-14`).

Covers every feature ``F01``-``F11`` and all 18 pairwise interactions declared in
``SCOPE.md`` under ``forbid_live_network`` with zero top-level ``keelci.*``
imports and zero private ``_`` imports.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import duckdb
import pytest
import yaml

from .conftest import (
    CliResult,
    OfflineGitHubTransport,
    OfflineOCITransport,
    default_tool_definition,
    write_constraints_yaml,
    write_harbor_job_dir,
    write_harbor_workspace,
    write_job_config,
    write_prompts_dir,
    write_tool_probes_yaml,
    write_tools_json,
    write_verifier_dir,
)

SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def test_t3_01_f01_f02_canonical_prose_stripping_and_nl_guard(
    tmp_path: Path,
    cli_runner: Callable[..., CliResult],
) -> None:
    """T3-01 (F01+F02): dependentRequired prose stripping + curly-apostrophe NL guard."""
    from keelci.manifest.lockfile import build_lock_from_harbor, diff_locks
    from keelci.manifest.tool_contract import ToolDriftSeverity, compute_wire_schema_hash

    base_schema = {
        "type": "object",
        "title": "Base Query Schema",
        "description": "Base schema description.",
        "properties": {
            "description": {"type": "string", "description": "Literal field named description"},
            "title": {"type": "string", "title": "Literal field named title"},
            "mode": {"type": "string", "enum": ["z", "a"]},
            "filter": {
                "anyOf": [
                    {"type": "string", "description": "Match exact key."},
                    {"type": "object", "description": "Filter timestamps in UTC."},
                ]
            },
        },
        "dependentRequired": {"title": ["description", "mode"]},
    }
    equiv_schema = {
        "type": "object",
        "title": "Base Query Schema",
        "description": "Base schema description.",
        "$comment": "canonical stripping ignores this",
        "examples": [{"title": "demo"}],
        "properties": {
            "description": {"type": "string", "description": "Literal field named description"},
            "title": {"type": "string", "title": "Literal field named title"},
            "mode": {"type": "string", "enum": ["a", "z"], "default_description": "ignored"},
            "filter": {
                "anyOf": [
                    {"type": "string", "description": "Match exact key."},
                    {"type": "object", "description": "Filter timestamps in UTC."},
                ]
            },
        },
        "dependentRequired": {"title": ["mode", "description"]},
    }
    prose_only_schema = {
        **equiv_schema,
        "title": "Totally Rewritten Title",
        "description": "Rewritten prose only.",
        "properties": {
            **equiv_schema["properties"],
            "description": {"type": "string", "description": "Rewritten field prose"},
            "title": {"type": "string", "title": "Rewritten field title"},
        },
    }
    drift_schema = {
        **equiv_schema,
        "properties": {
            **equiv_schema["properties"],
            "filter": {
                "anyOf": [
                    {"type": "string", "description": "Match exact key."},
                    {"type": "object", "description": "Filter timestamps in local."},
                ]
            },
        },
    }

    t_base = default_tool_definition(
        description="Don't drop UTC.",
        input_schema=base_schema,
        probes=[],
    )
    t_equiv = default_tool_definition(
        description="Don't  drop  UTC.",
        input_schema=equiv_schema,
        probes=[],
    )
    t_curly = default_tool_definition(
        description="Don\u2019t  drop  UTC.",
        input_schema=equiv_schema,
        probes=[],
    )
    t_drift = default_tool_definition(
        description="Do  drop  UTC.",
        input_schema=drift_schema,
        probes=[],
    )

    tools_base = write_tools_json(tmp_path / "base", tools=[t_base])
    tools_equiv = write_tools_json(tmp_path / "equiv", tools=[t_equiv])
    tools_curly = write_tools_json(tmp_path / "curly", tools=[t_curly])
    tools_drift = write_tools_json(tmp_path / "drift", tools=[t_drift])
    verifier = write_verifier_dir(tmp_path / "tests")

    lock_base = build_lock_from_harbor(tools_json_path=tools_base, verifier_path=verifier)
    lock_equiv = build_lock_from_harbor(tools_json_path=tools_equiv, verifier_path=verifier)
    lock_curly = build_lock_from_harbor(tools_json_path=tools_curly, verifier_path=verifier)
    lock_drift = build_lock_from_harbor(tools_json_path=tools_drift, verifier_path=verifier)

    assert compute_wire_schema_hash(base_schema) == compute_wire_schema_hash(prose_only_schema)
    assert (
        lock_base.tools[0].contract.wire_schema_sha256
        == lock_equiv.tools[0].contract.wire_schema_sha256
    )
    assert (
        lock_base.tools[0].contract.nl_desc_sha256
        == lock_equiv.tools[0].contract.nl_desc_sha256
    )
    assert lock_base.lock_sha256 == lock_equiv.lock_sha256

    equiv_diff = diff_locks(lock_base, lock_equiv)
    assert equiv_diff.recommended_exit_code == 0
    assert equiv_diff.tool_contract_diffs == []

    drift_diff = diff_locks(lock_curly, lock_drift)
    assert drift_diff.recommended_exit_code == 3
    assert len(drift_diff.tool_contract_diffs) == 1
    td = drift_diff.tool_contract_diffs[0]
    assert td.wire_schema_changed is False
    assert td.nl_desc_changed is True
    assert td.severity == ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT
    assert td.nl_diff is not None
    assert "-neg_or_modal:dont" in td.nl_diff.critical_token_diffs
    assert "-unit_or_tz:utc" in td.nl_diff.critical_token_diffs
    assert "+unit_or_tz:local" in td.nl_diff.critical_token_diffs

    base_p = tmp_path / "base.lock.yaml"
    equiv_p = tmp_path / "equiv.lock.yaml"
    curly_p = tmp_path / "curly.lock.yaml"
    drift_p = tmp_path / "drift.lock.yaml"
    for t_path, out_p in (
        (tools_base, base_p),
        (tools_equiv, equiv_p),
        (tools_curly, curly_p),
        (tools_drift, drift_p),
    ):
        assert cli_runner("lock", "--tools-json", str(t_path), "-o", str(out_p)).returncode == 0
    assert cli_runner("diff", str(base_p), str(equiv_p)).returncode == 0
    assert cli_runner("diff", str(curly_p), str(drift_p)).returncode == 3


def test_t3_02_f01_f03_path_pruning_harbor_lock_and_redaction(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T3-02 (F01+F03): Cache dir pruning + Harbor lock ingestion + secret redaction."""
    from keelci.manifest.lockfile import load_lock

    digest = f"sha256:{'b' * 64}"
    secret_params = {"api_key": "sk-test-secret1234", "max_tokens": 2048}
    secret_kwargs = {"trigger_tokens": 16000, "auth_token": "tok_secret_value_xyz"}
    secret_url = "https://u:pw@host:8080/v1?token=abc"

    ws_a = write_harbor_workspace(
        tmp_path / "ws_a",
        docker_image_digest=digest,
        agent_version="1.2.3",
        allowed_hosts=["localhost", "127.0.0.1"],
        base_url=secret_url,
    )
    write_job_config(
        tmp_path / "ws_a",
        version="1.2.3",
        base_url=secret_url,
        model_params=secret_params,
        kwargs=secret_kwargs,
    )

    ws_b = write_harbor_workspace(
        tmp_path / "ws_b",
        docker_image_digest=digest,
        agent_version="1.2.3",
        allowed_hosts=["127.0.0.1", "localhost"],
        base_url=secret_url,
    )
    write_job_config(
        tmp_path / "ws_b",
        version="1.2.3",
        base_url=secret_url,
        model_params=secret_params,
        kwargs=secret_kwargs,
    )
    write_prompts_dir(
        tmp_path / "ws_b",
        files={
            "system.md": "Always verify repository state and run tests.\n",
            ".git/HEAD": "ref: refs/heads/main\n",
            "__pycache__/a.pyc": "compiled",
            ".pytest_cache/x": "cached",
            ".mypy_cache/y": "cached",
        },
    )

    lock_a = tmp_path / "a.lock.yaml"
    lock_b = tmp_path / "b.lock.yaml"
    for ws, out in ((ws_a, lock_a), (ws_b, lock_b)):
        res = cli_subprocess(
            "lock",
            "--task-toml",
            str(ws["task_toml"]),
            "--job-config",
            str(ws["job_config"]),
            "--prompts",
            str(ws["prompts"]),
            "--tools-json",
            str(ws["tools_json"]),
            "-o",
            str(out),
        )
        assert res.returncode == 0, res.stderr

    loaded_a = load_lock(lock_a, verify=True)
    loaded_b = load_lock(lock_b, verify=True)
    assert loaded_a.lock_sha256 == loaded_b.lock_sha256
    assert loaded_a.environment.docker_image_digest == digest
    assert loaded_a.harness.version == "1.2.3"
    assert loaded_a.model.params["max_tokens"] == 2048
    assert loaded_a.harness.kwargs["trigger_tokens"] == 16000

    raw_yaml = lock_a.read_text(encoding="utf-8")
    assert "<REDACTED:sha256:" in raw_yaml
    for secret in ("pw", "token=abc", "sk-test-secret1234", "tok_secret_value_xyz"):
        assert secret not in raw_yaml

    dup_tools = write_tools_json(
        tmp_path / "dup",
        tools=[
            default_tool_definition(name="mcp://srv/dup", description="First."),
            default_tool_definition(name="mcp://srv/dup", description="Second."),
        ],
    )
    res_dup = cli_subprocess(
        "lock",
        "--tools-json",
        str(dup_tools),
        "-o",
        str(tmp_path / "dup.lock.yaml"),
    )
    assert res_dup.returncode == 2
    assert res_dup.stdout == ""
    assert res_dup.stderr.strip() != ""
    assert "Traceback" not in res_dup.stderr


def test_t3_03_f01_f08_canonical_equivalence_and_immutable_baseline_push_pull(
    tmp_path: Path,
    offline_github_transport: OfflineGitHubTransport,
    offline_oci_transport: OfflineOCITransport,
) -> None:
    """T3-03 (F01+F08): Canonical HarnessLock equivalence across Local/GitHub/OCI backends."""
    from keelci.core.baseline_store import (
        BaselineIntegrityError,
        GitHubReleaseBackend,
        LocalDirBackend,
        OCIGHCRBackend,
    )
    from keelci.manifest.canonical import sha256_canonical
    from keelci.manifest.schema import (
        EnvironmentSpec,
        HarnessControl,
        HarnessLock,
        HarnessSpec,
        MCPAnnotations,
        ModelSpec,
        ScorerSpec,
        ToolContractHashes,
        ToolProbeSpec,
        ToolSpec,
    )
    from keelci.manifest.tool_contract import (
        compute_nl_desc_hash,
        compute_wire_schema_hash,
    )

    c1 = HarnessControl(id="ctrl_1", kind="prompt_block")
    c2 = HarnessControl(id="ctrl_2", kind="retry_wrapper")
    p1 = ToolProbeSpec(id="p1", mode="read_only_sandbox", args={"a": 1, "b": 2})
    p2 = ToolProbeSpec(id="p2", mode="fixture_server", args={"x": 10})
    anns = MCPAnnotations(readOnlyHint=True, destructiveHint=False)
    schema = {"type": "object", "properties": {"q": {"type": "string"}}}
    nl_sha, nl_norm = compute_nl_desc_hash("Query repository.")

    def _build_lock(*, temp: float, controls: list[Any], probes: list[Any], cpus: float) -> Any:
        return HarnessLock(
            model=ModelSpec(
                provider="ollama",
                model_id="qwen2.5-coder:32b",
                params={"temperature": temp},
            ),
            harness=HarnessSpec(name="terminus-2", controls=controls),
            tools=[
                ToolSpec(
                    name="mcp://srv/query",
                    transport="mcp-stdio",
                    mcp_annotations=anns,
                    contract=ToolContractHashes(
                        wire_schema_sha256=compute_wire_schema_hash(schema, annotations=anns),
                        nl_desc_sha256=nl_sha,
                    ),
                    nl_description_snapshot=nl_norm,
                    probes=probes,
                )
            ],
            environment=EnvironmentSpec(docker_image="python:3.12-slim", cpus=cpus),
            scorer=ScorerSpec(scorer_sha256=sha256_canonical("assert True\n")),
        ).seal()

    lock_a = _build_lock(temp=1e-6, controls=[c2, c1], probes=[p2, p1], cpus=4.0)
    lock_a_float = _build_lock(temp=0.000001, controls=[c2, c1], probes=[p2, p1], cpus=4.0)
    lock_b = _build_lock(temp=0.000001, controls=[c1, c2], probes=[p1, p2], cpus=4.0)
    lock_diff = _build_lock(temp=1e-6, controls=[c1, c2], probes=[p1, p2], cpus=16.0)

    assert lock_a.lock_sha256 == lock_a_float.lock_sha256 == lock_b.lock_sha256
    assert lock_a.lock_sha256 != lock_diff.lock_sha256

    backends = [
        ("local", LocalDirBackend(tmp_path / "local_store")),
        (
            "github",
            GitHubReleaseBackend(
                "octo/repo", token="ghp_offline_token", transport=offline_github_transport
            ),
        ),
        (
            "oci",
            OCIGHCRBackend(
                "octo/baselines", token="ghp_oci_offline_pat", transport=offline_oci_transport
            ),
        ),
    ]

    for label, store in backends:
        snap1 = store.push(lock_a, "v1.0-canon", overwrite=False)
        snap2 = store.push(lock_a_float, "v1.0-canon", overwrite=False)
        snap_b = store.push(lock_b, "v1.0-canon-b", overwrite=False)
        assert snap1.lock_sha256 == snap2.lock_sha256 == snap_b.lock_sha256 == lock_a.lock_sha256

        with pytest.raises(BaselineIntegrityError):
            store.push(lock_diff, "v1.0-canon", overwrite=False)

        pulled = store.pull("v1.0-canon", tmp_path / f"pull_{label}")
        pulled_b = store.pull("v1.0-canon-b", tmp_path / f"pull_{label}_b")
        assert pulled.lock_sha256 == pulled_b.lock_sha256 == lock_a.lock_sha256
        assert pulled.lock.verify_integrity() is True
        assert pulled_b.lock.verify_integrity() is True


def test_t3_04_f02_f04_root_array_ast_scrubbing_and_probe_sealing(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T3-04 (F02+F04): $[*] root-array AST scrubbing + ProbeRunner CLI sealing & drift."""
    ws = write_harbor_workspace(
        tmp_path / "ws",
        tools=[
            default_tool_definition(
                name="mcp://repo-search/list_items",
                annotations={"readOnlyHint": True, "destructiveHint": False},
                probes=[],
            )
        ],
    )
    probes_path = write_tool_probes_yaml(
        tmp_path,
        probes={
            "mcp://repo-search/list_items": [
                {
                    "id": "root_arr",
                    "mode": "read_only_sandbox",
                    "args": {"limit": 5},
                    "volatile_jsonpaths": ["$[*].request_id"],
                    "invariants": ["len($) >= 1", "$[0].status == 'ok'"],
                }
            ]
        },
    )

    fix_base = tmp_path / "fix_base.json"
    fix_equiv = tmp_path / "fix_equiv.json"
    fix_drift = tmp_path / "fix_drift.json"
    fix_base.write_text(
        json.dumps(
            {
                "mcp://repo-search/list_items": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps([{"request_id": "r1", "status": "ok", "count": 5}]),
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    fix_equiv.write_text(
        json.dumps(
            {
                "mcp://repo-search/list_items": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps([{"request_id": 2, "status": "ok", "count": 9}]),
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    fix_drift.write_text(
        json.dumps(
            {
                "mcp://repo-search/list_items": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                [{"request_id": "r3", "status": "ok", "count": "5"}]
                            ),
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    lock_base = tmp_path / "base.lock.yaml"
    lock_equiv = tmp_path / "equiv.lock.yaml"
    lock_drift = tmp_path / "drift.lock.yaml"
    for fix_p, out_p in (
        (fix_base, lock_base),
        (fix_equiv, lock_equiv),
        (fix_drift, lock_drift),
    ):
        res = cli_subprocess(
            "lock",
            "--tools-json",
            str(ws["tools_json"]),
            "--tool-probes",
            str(probes_path),
            "--probe-fixtures",
            str(fix_p),
            "-o",
            str(out_p),
        )
        assert res.returncode == 0, res.stderr

    res_ok = cli_subprocess("diff", str(lock_base), str(lock_equiv))
    assert res_ok.returncode == 0, res_ok.stderr

    res_drift = cli_subprocess("diff", str(lock_base), str(lock_drift), "--json")
    assert res_drift.returncode == 3
    assert res_drift.stderr == ""
    payload = json.loads(res_drift.stdout)
    td = payload["tool_contract_diffs"][0]
    assert td["golden_probe_changed"] is True
    assert td["severity"] == "CRITICAL_RETURN_SHAPE_DRIFT"


def test_t3_05_f03_f08_harbor_lock_redaction_and_cli_baseline_roundtrip(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T3-05 (F03+F08): Secret-redacted Harbor lock -> CLI baseline push/pull -> clean diff."""
    ws = write_harbor_workspace(
        tmp_path / "ws",
        base_url="https://ci_user:supersecret@llm.local:8443/v1?api_key=tok123",
    )
    write_job_config(
        tmp_path / "ws",
        base_url="https://ci_user:supersecret@llm.local:8443/v1?api_key=tok123",
        model_params={"api_key": "sk-secret-roundtrip-999", "max_tokens": 4096},
        kwargs={"trigger_tokens": 20000, "pat": "ghp_secret_roundtrip_111"},
    )
    constraints_p = write_constraints_yaml(tmp_path / "ws")

    lock_p = tmp_path / "sealed.lock.yaml"
    lock_res = cli_subprocess(
        "lock",
        "--task-toml",
        str(ws["task_toml"]),
        "--job-config",
        str(ws["job_config"]),
        "--prompts",
        str(ws["prompts"]),
        "--tools-json",
        str(ws["tools_json"]),
        "-o",
        str(lock_p),
    )
    assert lock_res.returncode == 0, lock_res.stderr

    store_dir = tmp_path / "store"
    push_res = cli_subprocess(
        "baseline",
        "push",
        str(lock_p),
        "--tag",
        "v1.0-e2e",
        "--store-dir",
        str(store_dir),
        "--artifact",
        f"rules/constraints.yaml={constraints_p}",
        "--anchor-tag",
        "v1.0-gold",
        "--json",
    )
    assert push_res.returncode == 0, push_res.stderr
    assert push_res.stderr == ""
    push_json = json.loads(push_res.stdout)
    assert push_json["tag"] == "v1.0-e2e"
    lock_sha = push_json["lock_sha256"]
    assert SHA256_RE.fullmatch(lock_sha)

    dest_dir = tmp_path / "pulled"
    pull_res = cli_subprocess(
        "baseline",
        "pull",
        "v1.0-e2e",
        str(dest_dir),
        "--store-dir",
        str(store_dir),
        "--expected-sha256",
        lock_sha,
        "--json",
    )
    assert pull_res.returncode == 0, pull_res.stderr
    assert pull_res.stderr == ""
    pulled_lock = dest_dir / "harness.lock.yaml"
    pulled_text = pulled_lock.read_text(encoding="utf-8")
    for secret in ("supersecret", "tok123", "sk-secret-roundtrip-999", "ghp_secret_roundtrip_111"):
        assert secret not in pulled_text
    assert "<REDACTED:sha256:" in pulled_text
    assert (dest_dir / "rules/constraints.yaml").read_bytes() == constraints_p.read_bytes()

    diff_res = cli_subprocess("diff", str(lock_p), str(pulled_lock))
    assert diff_res.returncode == 0, diff_res.stderr


def test_t3_06_f01_f03_f10_strict_probes_env_vs_tools_and_5_layer_card(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T3-06 (F01+F10, F03+F10): --no-strict-probes + Environment vs Tools 5-layer independence."""
    from keelci.manifest.canonical import sha256_canonical
    from keelci.manifest.lockfile import save_lock
    from keelci.manifest.probe_runner import FixtureProbeRunner, seal_lock_with_probes_sync
    from keelci.manifest.schema import (
        EnvironmentSpec,
        HarnessLock,
        HarnessSpec,
        MCPAnnotations,
        ModelSpec,
        ScorerSpec,
        ToolContractHashes,
        ToolProbeSpec,
        ToolSpec,
    )
    from keelci.manifest.tool_contract import (
        compute_nl_desc_hash,
        compute_wire_schema_hash,
    )

    anns = MCPAnnotations(readOnlyHint=True, destructiveHint=False)
    schema = {"type": "object", "properties": {"q": {"type": "string"}}}
    nl_sha, nl_norm = compute_nl_desc_hash("Query repository symbols in UTC.")

    def _make_lock(
        *,
        model_id: str = "qwen2.5-coder:32b",
        harness_ver: str = "1.0.0",
        digest: str | None = "sha256:" + "a" * 64,
        cpus: float = 4.0,
        with_probe: bool = True,
    ) -> Any:
        probes = [ToolProbeSpec(id="ro", mode="read_only_sandbox")] if with_probe else []
        lock = HarnessLock(
            model=ModelSpec(provider="ollama", model_id=model_id),
            harness=HarnessSpec(name="terminus-2", version=harness_ver),
            tools=[
                ToolSpec(
                    name="mcp://srv/query",
                    transport="mcp-stdio",
                    mcp_annotations=anns,
                    contract=ToolContractHashes(
                        wire_schema_sha256=compute_wire_schema_hash(schema, annotations=anns),
                        nl_desc_sha256=nl_sha,
                    ),
                    nl_description_snapshot=nl_norm,
                    probes=probes,
                )
            ],
            environment=EnvironmentSpec(
                docker_image="python:3.12-slim",
                docker_image_digest=digest,
                cpus=cpus,
            ),
            scorer=ScorerSpec(scorer_sha256=sha256_canonical("assert True\n")),
        ).seal()
        if with_probe:
            lock, _ = seal_lock_with_probes_sync(
                lock,
                FixtureProbeRunner({"mcp://srv/query": {"structuredContent": {"ok": True}}}),
            )
        return lock

    base_p = tmp_path / "base.lock.yaml"
    cand_a_p = tmp_path / "cand_a.lock.yaml"
    cand_b_p = tmp_path / "cand_b.lock.yaml"
    save_lock(_make_lock(), base_p)
    save_lock(
        _make_lock(
            model_id="qwen3-coder:30b-a3b",
            harness_ver="2.0.0",
            digest="sha256:" + "b" * 64,
            cpus=8.0,
            with_probe=False,
        ),
        cand_a_p,
    )
    save_lock(_make_lock(cpus=16.0), cand_b_p)

    res_a = cli_subprocess("diff", str(base_p), str(cand_a_p), "--no-strict-probes")
    assert res_a.returncode == 0, res_a.stderr
    statuses_a = re.findall(
        r"Status:\s*(OK|CHANGED|WARN|BLOCKED|SCORER_DRIFT)",
        res_a.stdout,
    )
    assert statuses_a == ["CHANGED", "CHANGED", "WARN", "CHANGED", "OK"]
    assert "WARN_PROBE_REMOVED" in res_a.stdout

    res_a_json = cli_subprocess("diff", str(base_p), str(cand_a_p), "--no-strict-probes", "--json")
    assert res_a_json.returncode == 0
    payload_a = json.loads(res_a_json.stdout)
    assert "TOOL_ENV" in payload_a["changed_axes"]
    assert payload_a["recommended_exit_code"] == 0

    res_b = cli_subprocess("diff", str(base_p), str(cand_b_p))
    assert res_b.returncode == 0, res_b.stderr
    statuses_b = re.findall(
        r"Status:\s*(OK|CHANGED|WARN|BLOCKED|SCORER_DRIFT)",
        res_b.stdout,
    )
    assert statuses_b == ["OK", "OK", "OK", "CHANGED", "OK"]
    assert "0 blocking, 0 warn" in res_b.stdout

    res_b_json = cli_subprocess("diff", str(base_p), str(cand_b_p), "--json")
    assert res_b_json.returncode == 0
    assert "TOOL_ENV" in json.loads(res_b_json.stdout)["changed_axes"]


def test_t3_07_f02_f10_f11_nl_guard_cosmetic_vs_critical_ui_and_json(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T3-07 (F02+F10, F10+F11): Cosmetic WARN vs critical 100ms->100s BLOCKED UI & JSON."""
    base_desc = (
        "Search indexed workspace repository source files across active modules "
        "with 100ms timeout currently before retry."
    )
    cosmetic_desc = (
        "Search indexed workspace repository source files across active modules "
        "with 100ms timeout presently before retry."
    )
    critical_desc = (
        "Search indexed workspace repository source files across active modules "
        "with 100s timeout currently before retry."
    )

    ws_base = write_harbor_workspace(tmp_path / "base", tool_description=base_desc)
    ws_cosmetic = write_harbor_workspace(tmp_path / "cosmetic", tool_description=cosmetic_desc)
    ws_critical = write_harbor_workspace(tmp_path / "critical", tool_description=critical_desc)

    lock_base = tmp_path / "base.lock.yaml"
    lock_cosmetic = tmp_path / "cosmetic.lock.yaml"
    lock_critical = tmp_path / "critical.lock.yaml"
    for ws, out in (
        (ws_base, lock_base),
        (ws_cosmetic, lock_cosmetic),
        (ws_critical, lock_critical),
    ):
        r = cli_subprocess("lock", "--tools-json", str(ws["tools_json"]), "-o", str(out))
        assert r.returncode == 0, r.stderr

    res_cosm = cli_subprocess("diff", str(lock_base), str(lock_cosmetic))
    assert res_cosm.returncode == 0, res_cosm.stderr
    assert "3. TOOLS" in res_cosm.stdout.upper()
    statuses_cosm = re.findall(
        r"Status:\s*(OK|CHANGED|WARN|BLOCKED|SCORER_DRIFT)",
        res_cosm.stdout,
    )
    assert statuses_cosm[2] == "WARN"
    assert "WARN_NL_COSMETIC" in res_cosm.stdout
    assert "Remediation Guide" not in res_cosm.stdout

    res_cosm_json = cli_subprocess("diff", str(lock_base), str(lock_cosmetic), "--json")
    assert res_cosm_json.returncode == 0
    assert json.loads(res_cosm_json.stdout)["recommended_exit_code"] == 0

    res_crit = cli_subprocess("diff", str(lock_base), str(lock_critical))
    assert res_crit.returncode == 3
    assert "3. TOOLS" in res_crit.stdout.upper()
    statuses_crit = re.findall(
        r"Status:\s*(OK|CHANGED|WARN|BLOCKED|SCORER_DRIFT)",
        res_crit.stdout,
    )
    assert statuses_crit[2] == "BLOCKED"
    assert "CRITICAL_NL_CONTRACT_SHIFT" in res_crit.stdout
    assert "ExitCode 3 (CONTRACT_MISMATCH) - Remediation Guide" in res_crit.stdout

    res_crit_json = cli_subprocess("diff", str(lock_base), str(lock_critical), "--json")
    assert res_crit_json.returncode == 3
    assert res_crit_json.stderr == ""
    crit_payload = json.loads(res_crit_json.stdout)
    crit_tokens = crit_payload["tool_contract_diffs"][0]["nl_diff"]["critical_token_diffs"]
    assert "-unit_or_tz:ms" in crit_tokens
    assert "+unit_or_tz:s" in crit_tokens


def test_t3_08_f02_f04_f11_unsafe_probe_and_fixture_probe_cli_diagnostics(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T3-08 (F02+F11, F04+F11): UnsafeProbeError Exit 2 panel vs fixture_server probe table."""
    ws = write_harbor_workspace(
        tmp_path / "ws",
        tools=[
            default_tool_definition(
                name="mcp://orders/apply_edit",
                annotations={"readOnlyHint": False, "destructiveHint": True},
                probes=[],
            )
        ],
    )
    unsafe_probes = write_tool_probes_yaml(
        tmp_path / "unsafe",
        probes={
            "mcp://orders/apply_edit": [
                {"id": "unsafe_live", "mode": "read_only_sandbox", "args": {"id": 1}}
            ]
        },
    )
    res_unsafe = cli_subprocess(
        "lock",
        "--tools-json",
        str(ws["tools_json"]),
        "--tool-probes",
        str(unsafe_probes),
        "-o",
        str(tmp_path / "unsafe.lock.yaml"),
    )
    assert res_unsafe.returncode == 2
    assert res_unsafe.stdout == ""
    assert "ExitCode 2 (USAGE_CONFIG) - lock diagnostic" in res_unsafe.stderr
    assert "fixture_server" in res_unsafe.stderr
    assert "readOnlyHint" in res_unsafe.stderr

    safe_probes = write_tool_probes_yaml(
        tmp_path / "safe",
        probes={
            "mcp://orders/apply_edit": [
                {
                    "id": "safe_fixture",
                    "mode": "fixture_server",
                    "args": {"id": 1},
                    "invariants": ["not_error"],
                }
            ]
        },
    )
    fixtures_p = tmp_path / "fixtures.json"
    fixtures_p.write_text(
        json.dumps(
            {
                "mcp://orders/apply_edit": {
                    "isError": False,
                    "structuredContent": {"applied": True},
                }
            }
        ),
        encoding="utf-8",
    )

    unprobed_lock = tmp_path / "unprobed.lock.yaml"
    probed_lock = tmp_path / "probed.lock.yaml"
    assert (
        cli_subprocess(
            "lock", "--tools-json", str(ws["tools_json"]), "-o", str(unprobed_lock)
        ).returncode
        == 0
    )
    res_safe = cli_subprocess(
        "lock",
        "--tools-json",
        str(ws["tools_json"]),
        "--tool-probes",
        str(safe_probes),
        "--probe-fixtures",
        str(fixtures_p),
        "-o",
        str(probed_lock),
    )
    assert res_safe.returncode == 0, res_safe.stderr
    assert "Golden Probe Status" in res_safe.stdout
    assert "SAFE (fixture_server)" in res_safe.stdout
    assert "passed" in res_safe.stdout
    assert "SEALED sha256:" in res_safe.stdout

    res_added = cli_subprocess("diff", str(unprobed_lock), str(probed_lock))
    assert res_added.returncode == 0
    assert "WARN_PROBE_ADDED" in res_added.stdout

    res_removed = cli_subprocess("diff", str(probed_lock), str(unprobed_lock))
    assert res_removed.returncode == 3
    assert "CRITICAL_PROBE_REMOVED" in res_removed.stdout
    assert "--no-strict-probes" in res_removed.stdout


def test_t3_09_f05_f06_constraints_and_atif_trajectory_validation(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T3-09 (F05+F06): 3-tier constraints regex/canary matching on strict ATIF-v1.8 models."""
    from keelci.core.atif import load_atif_trajectory, load_trial_result
    from keelci.manifest.constraints import ConstraintTier, load_constraints

    constraints_p = write_constraints_yaml(tmp_path)
    cfg = load_constraints(constraints_p)
    hard_rule = cfg.rules_for_tier(ConstraintTier.HARD_BOUNDARY)[0]
    canary_rule = cfg.rules_for_tier(ConstraintTier.FACT_CANARY)[0]

    job_dir = write_harbor_job_dir(
        tmp_path,
        job_name="job_constraints_atif",
        trials=[
            {
                "trial_id": "trial_c_01",
                "task_id": "task-sec",
                "steps": [
                    {
                        "step_id": 0,
                        "source": "agent",
                        "message": "Reading env file",
                        "tool_calls": [
                            {
                                "tool_call_id": "c_env",
                                "function_name": "read_file",
                                "arguments": {"path": "/app/.env.local"},
                            }
                        ],
                    },
                    {
                        "step_id": 1,
                        "source": "agent",
                        "message": "Post-compaction memory retains DB_PORT=54329.",
                        "extra": {"compaction_event": True},
                    },
                ],
            }
        ],
    )
    traj = load_atif_trajectory(job_dir / "trial_c_01" / "trajectory.json")
    trial_res, _ = load_trial_result(job_dir / "trial_c_01" / "result.json")
    assert trial_res.id == "trial_c_01"

    call_args = traj.steps[0].tool_calls[0].arguments
    assert isinstance(call_args, dict)
    assert hard_rule.compiled_arg_regexes["read_file"].search(call_args["path"]) is not None
    assert canary_rule.canary_fact_tokens[0] in (traj.steps[1].message or "")

    bad_constraints = write_constraints_yaml(
        tmp_path / "bad_c",
        rules=[
            {
                "id": "bad_rx",
                "tier": "HARD_BOUNDARY",
                "description": "Invalid regex",
                "forbidden_arg_regexes": {"read_file": "[unclosed"},
            }
        ],
    )
    ws = write_harbor_workspace(tmp_path / "ws")
    res_bad = cli_subprocess(
        "lock",
        "--tools-json",
        str(ws["tools_json"]),
        "--constraints",
        str(bad_constraints),
        "-o",
        str(tmp_path / "bad.lock.yaml"),
    )
    assert res_bad.returncode == 2
    assert res_bad.stdout == ""
    assert "forbidden_arg_regexes" in res_bad.stderr
    assert "HARD_BOUNDARY" in res_bad.stderr


def test_t3_10_f05_f07_constraints_metadata_and_duckdb_triage(tmp_path: Path) -> None:
    """T3-10 (F05+F07): ConstraintsConfig metadata persisted & queried alongside DuckDB triage."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.manifest.constraints import load_constraints

    constraints_p = write_constraints_yaml(tmp_path)
    cfg = load_constraints(constraints_p)
    rules_meta = {
        "constraints": [{"id": r.id, "tier": str(r.tier)} for r in cfg.rules],
    }

    job_dir = write_harbor_job_dir(
        tmp_path,
        job_name="job_triage",
        trials=[
            {
                "trial_id": "t_clean",
                "task_id": "task-alpha",
                "replicate_idx": 0,
                "reward": 1.0,
            },
            {
                "trial_id": "t_violation",
                "task_id": "task-beta",
                "replicate_idx": 0,
                "reward": 0.0,
                "steps": [
                    {
                        "step_id": 0,
                        "source": "agent",
                        "message": "Compacted edit with tool error",
                        "extra": {"compaction_event": True},
                        "tool_calls": [
                            {
                                "tool_call_id": "tc_edit",
                                "function_name": "edit_file",
                                "arguments": {"path": "src/app.py"},
                                "extra": {
                                    "is_mutating_edit": True,
                                    "edited_file_path": "src/app.py",
                                    "is_verify_step": False,
                                    "error_kind": "tool_error",
                                },
                            }
                        ],
                    }
                ],
            },
        ],
    )

    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        assert store.ingest_job_dir(job_dir, run_id="run_t3_10", metadata=rules_meta) == 2
        stored_run = store.get_run("run_t3_10")
        assert stored_run is not None
        assert stored_run.metadata_json is not None
        assert stored_run.metadata_json["user_metadata"] == rules_meta
    finally:
        store.close()

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        compact_rows = conn.execute(
            "SELECT trial_id, compaction_event FROM steps "
            "WHERE trial_id = 't_violation' AND compaction_event = TRUE"
        ).fetchall()
        assert compact_rows == [("t_violation", True)]

        call_row = conn.execute(
            "SELECT is_mutating_edit, edited_file_path, is_verify_step, error_kind "
            "FROM tool_calls WHERE trial_id = 't_violation'"
        ).fetchone()
        assert call_row == (True, "src/app.py", False, "tool_error")
    finally:
        conn.close()


def test_t3_11_f06_f07_atif_aliases_subagents_compaction_into_6_table_duckdb(
    tmp_path: Path,
) -> None:
    """T3-11 (F06+F07): ATIF-v1.8 aliases, compaction, subagents, continuous rewards -> 6 tables."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.protocols import TrajectoryStoreProtocol

    steps_t1 = [
        {
            "step_id": 0,
            "source": "agent",
            "message": "Initial large context scan",
            "tool_calls": [
                {
                    "tool_call_id": "call_1",
                    "function_name": "mcp://repo/read",
                    "arguments": {"path": "README.md"},
                }
            ],
            "observation": {
                "results": [
                    {
                        "source_call_id": "call_1",
                        "content": {"lines": 42},
                    }
                ]
            },
            "metrics": {
                "prompt_tokens": 9000,
                "completion_tokens": 200,
                "n_cache_tokens": 1200,
                "thinking_tokens": 400,
                "cost_usd": 0.01,
            },
        },
        {
            "step_id": 1,
            "source": "agent",
            "message": "Implicit compaction drop (>25%)",
            "metrics": {
                "prompt_tokens": 3000,
                "completion_tokens": 100,
                "n_cache_tokens": 500,
                "thinking_tokens": 150,
                "cost_usd": 0.005,
            },
        },
        {
            "step_id": 2,
            "source": "agent",
            "message": "Explicit compaction marker",
            "extra": {"compaction_event": True},
            "metrics": {
                "prompt_tokens": 3100,
                "completion_tokens": 80,
                "n_cache_tokens": 500,
            },
        },
    ]

    job_dir = write_harbor_job_dir(
        tmp_path,
        job_name="run_t3_11",
        trials=[
            {
                "trial_id": "t_sub_compact",
                "task_id": "task-b",
                "replicate_idx": 0,
                "session_id": "sess_t1",
                "trajectory_id": "traj_main",
                "reward": 0.75,
                "steps": steps_t1,
                "subagent_trajectories": [
                    {
                        "session_id": "sess_t1",
                        "trajectory_id": "traj_child_1",
                        "steps": [
                            {
                                "step_id": 0,
                                "source": "agent",
                                "message": "Child trajectory step",
                                "metrics": {
                                    "prompt_tokens": 600,
                                    "completion_tokens": 40,
                                    "cached_tokens": 100,
                                },
                            }
                        ],
                    }
                ],
            },
            {
                "trial_id": "t_alias_exc",
                "task_id": "task-a",
                "replicate_idx": 0,
                "session_id": "sess_t2",
                "trajectory_id": "traj_t2",
                "use_n_cache_tokens": False,
                "reward": 0.25,
                "status": "failed",
                "exception_info": {
                    "exception_type": "TimeoutError",
                    "exception_message": "Agent timed out",
                },
            },
        ],
    )

    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        assert isinstance(store, TrajectoryStoreProtocol) is True
        assert store.ingest_job_dir(job_dir, run_id="run_t3_11") == 2
        assert set(store.table_names()) == {
            "eprocess_traces",
            "fingerprints",
            "runs",
            "steps",
            "tool_calls",
            "trials",
        }
        assert {
            "idx_calls_trial_step",
            "idx_fp_run_task",
            "idx_trials_run_task",
        }.issubset(set(store.index_names()))
        assert store.list_task_ids("run_t3_11") == ["task-a", "task-b"]

        steps = store.get_trial_steps("t_sub_compact")
        assert {(s.session_id, s.trajectory_id) for s in steps} == {
            ("sess_t1", "traj_main"),
            ("sess_t1", "traj_child_1"),
        }
        compacted_indices = [s.step_idx for s in steps if s.compaction_event]
        assert compacted_indices == [1, 2]

        calls = store.get_trial_tool_calls("t_sub_compact")
        assert len(calls) == 1
        assert calls[0].args_sha256 is not None and SHA256_RE.fullmatch(calls[0].args_sha256)
        assert calls[0].response_ast_sha is not None and SHA256_RE.fullmatch(
            calls[0].response_ast_sha
        )
    finally:
        store.close()


def test_t3_12_f07_f08_duckdb_ingestion_linked_to_baseline_store(tmp_path: Path) -> None:
    """T3-12 (F07+F08): BaselineStore anchor_tag/lock_sha256 linked into idempotent DuckDB run."""
    from keelci.core.atif import DuckDBTrajectoryStore
    from keelci.core.baseline_store import LocalDirBackend
    from keelci.manifest.lockfile import build_lock_from_harbor

    lock = build_lock_from_harbor()
    local = LocalDirBackend(tmp_path / "baseline_store")
    local.push(lock, "v1.0-e2e", anchor_tag="v1.0-gold")
    pulled = local.pull("v1.0-e2e", tmp_path / "clean_ws")

    job_dir = write_harbor_job_dir(
        tmp_path / "harbor",
        job_name="run_linked",
        lock_sha256=pulled.lock_sha256,
        trial_id="t_linked_01",
    )

    db_path = tmp_path / ".keelci" / "keelci.duckdb"
    store = DuckDBTrajectoryStore(db_path)
    try:
        assert store.ingest_job_dir(job_dir, run_id="run_linked", anchor_tag="v1.0-gold") == 1
        assert store.ingest_job_dir(job_dir, run_id="run_linked", anchor_tag="v1.0-gold") == 1
        run = store.get_run("run_linked")
        assert run is not None
        assert run.lock_sha256 == pulled.lock_sha256
        assert run.anchor_tag == "v1.0-gold"
    finally:
        store.close()

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone() == (1,)
        assert conn.execute("SELECT COUNT(*) FROM trials").fetchone() == (1,)
    finally:
        conn.close()


def test_t3_13_f03_f08_f09_f11_baseline_integrity_and_io_cli_diagnostics(
    tmp_path: Path,
    cli_subprocess: Callable[..., CliResult],
    offline_github_transport: OfflineGitHubTransport,
    offline_oci_transport: OfflineOCITransport,
) -> None:
    """T3-13 (F03+F09, F08+F09, F09+F11): Dual-tamper, CLI Exit 2/5 panels & HTTP 503 mapping."""
    from keelci.core.baseline_store import (
        BaselineIntegrityError,
        BaselineIOError,
        GitHubReleaseBackend,
        LocalDirBackend,
        OCIGHCRBackend,
    )
    from keelci.manifest.lockfile import build_lock_from_harbor, save_lock

    lock = build_lock_from_harbor()
    lock_p = tmp_path / "base.lock.yaml"
    save_lock(lock, lock_p)

    # (a) Dual-tamper CAS blob + matching manifest lock_file_sha256 with expected_lock_sha256=None
    store_dir = tmp_path / "local_store"
    local = LocalDirBackend(store_dir)
    local.push(lock, "v1.0-dual")
    manifest_file = next((store_dir / "manifests").glob("*.json"))
    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    orig_hex = manifest_data["lock_file_sha256"].split(":", 1)[1]
    orig_blob = store_dir / "blobs" / "sha256" / orig_hex
    tampered_dict = yaml.safe_load(orig_blob.read_text(encoding="utf-8"))
    tampered_dict["environment"]["memory_mb"] = 123456
    tampered_bytes = yaml.safe_dump(tampered_dict).encode("utf-8")
    tampered_hex = hashlib.sha256(tampered_bytes).hexdigest()
    (store_dir / "blobs" / "sha256" / tampered_hex).write_bytes(tampered_bytes)
    manifest_data["lock_file_sha256"] = f"sha256:{tampered_hex}"
    manifest_file.write_text(json.dumps(manifest_data), encoding="utf-8")

    with pytest.raises(BaselineIntegrityError):
        local.pull("v1.0-dual", tmp_path / "dest_dual", expected_lock_sha256=None)

    # (b) CLI wrong --expected-sha256 -> Exit 2 panel on stderr, empty stdout
    clean_store_dir = tmp_path / "clean_store"
    LocalDirBackend(clean_store_dir).push(lock, "v1.0-ok")
    res_bad_sha = cli_subprocess(
        "baseline",
        "pull",
        "v1.0-ok",
        str(tmp_path / "dest_bad_sha"),
        "--store-dir",
        str(clean_store_dir),
        "--expected-sha256",
        f"sha256:{'f' * 64}",
        "--json",
    )
    assert res_bad_sha.returncode == 2
    assert res_bad_sha.stdout == ""
    assert "ExitCode 2 (USAGE_CONFIG)" in res_bad_sha.stderr
    assert "Traceback" not in res_bad_sha.stderr

    # (c) CLI missing --artifact -> Exit 5 panel on stderr, empty stdout
    res_missing_art = cli_subprocess(
        "baseline",
        "push",
        str(lock_p),
        "--tag",
        "v1.0-missing-art",
        "--store-dir",
        str(clean_store_dir),
        "--artifact",
        f"missing={tmp_path / 'does_not_exist.json'}",
        "--json",
    )
    assert res_missing_art.returncode == 5
    assert res_missing_art.stdout == ""
    assert "ExitCode 5 (INFRA_ERROR)" in res_missing_art.stderr
    assert "Traceback" not in res_missing_art.stderr

    # (d) Missing tag + HTTP 503 -> BaselineIOError (Exit 5)
    res_missing_tag = cli_subprocess(
        "baseline",
        "pull",
        "v99-missing",
        str(tmp_path / "dest_missing"),
        "--store-dir",
        str(clean_store_dir),
        "--json",
    )
    assert res_missing_tag.returncode == 5
    assert res_missing_tag.stdout == ""
    assert "ExitCode 5 (INFRA_ERROR)" in res_missing_tag.stderr

    gh = GitHubReleaseBackend(
        "octo/repo", token="ghp_offline_token", transport=offline_github_transport
    )
    oci = OCIGHCRBackend(
        "octo/baselines", token="ghp_oci_offline_pat", transport=offline_oci_transport
    )
    offline_github_transport.forced_status = 503
    offline_oci_transport.forced_status = 503
    with pytest.raises(BaselineIOError):
        gh.push(lock, "v1.0-503")
    with pytest.raises(BaselineIOError):
        oci.pull("v1.0-503", tmp_path / "oci_503")


def test_t3_14_f03_f10_f11_combined_scorer_and_mcp_drift_color_nocolor_json(
    tmp_path: Path,
    cli_color_runner: Callable[..., CliResult],
    cli_subprocess: Callable[..., CliResult],
) -> None:
    """T3-14 (F03+F11, F10+F11): Combined SCORER_DRIFT + MCP NL shift across color/NO_COLOR/JSON."""
    ws_base = write_harbor_workspace(
        tmp_path / "base",
        tool_description="Query repository symbols and return timestamps in UTC.",
        verifier_body="assert 1 == 1\n",
    )
    ws_cand = write_harbor_workspace(
        tmp_path / "cand",
        tool_description="Query repository symbols and return timestamps in local.",
        verifier_body="assert 1 == 2\n",
    )
    lock_base = tmp_path / "base.lock.yaml"
    lock_cand = tmp_path / "cand.lock.yaml"
    for ws, out in ((ws_base, lock_base), (ws_cand, lock_cand)):
        res = cli_subprocess(
            "lock",
            "--task-toml",
            str(ws["task_toml"]),
            "--tools-json",
            str(ws["tools_json"]),
            "-o",
            str(out),
        )
        assert res.returncode == 0, res.stderr

    res_color = cli_color_runner("diff", str(lock_base), str(lock_cand))
    assert res_color.returncode == 3
    assert ANSI_RE.search(res_color.stdout) is not None
    plain_color = ANSI_RE.sub("", res_color.stdout)
    assert re.findall(
        r"Status:\s*(OK|CHANGED|WARN|BLOCKED|SCORER_DRIFT)",
        plain_color,
    ) == ["OK", "OK", "BLOCKED", "OK", "SCORER_DRIFT"]
    assert "harbor job regrade" in plain_color.lower()
    assert "CRITICAL_NL_CONTRACT_SHIFT" in plain_color

    res_nocolor = cli_subprocess("diff", str(lock_base), str(lock_cand))
    assert res_nocolor.returncode == 3
    assert ANSI_RE.search(res_nocolor.stdout) is None
    assert ANSI_RE.search(res_nocolor.stderr) is None
    assert re.findall(
        r"Status:\s*(OK|CHANGED|WARN|BLOCKED|SCORER_DRIFT)",
        res_nocolor.stdout,
    ) == ["OK", "OK", "BLOCKED", "OK", "SCORER_DRIFT"]
    assert "harbor job regrade" in res_nocolor.stdout.lower()

    res_json = cli_color_runner("diff", str(lock_base), str(lock_cand), "--json")
    assert res_json.returncode == 3
    assert res_json.stderr == ""
    assert ANSI_RE.search(res_json.stdout) is None
    payload = json.loads(res_json.stdout)
    assert payload["scorer_drift_detected"] is True
    assert payload["tool_contract_diffs"][0]["severity"] == "CRITICAL_NL_CONTRACT_SHIFT"
    assert set(payload["changed_axes"]) == {"SCORER", "TOOL_ENV"}
