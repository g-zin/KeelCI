"""Shared E2E fixtures, CLI runners, offline guards, and Harbor/Sprint 1 builders.

Deferred Sprint 1 Import Rule:
    NEVER import Sprint 1 modules (``keelci.manifest.probe_runner``,
    ``keelci.manifest.constraints``, ``keelci.core.atif``,
    ``keelci.core.baseline_store``, ``keelci.cli.ui``) at module top level.
    Import them only inside helper functions or test bodies so ``pytest --collect-only``
    succeeds cleanly prior to M2-M5 completion.
"""

from __future__ import annotations

import hashlib
import http.client
import importlib
import ipaddress
import json
import math
import os
import socket
import subprocess
import sys
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_BASE_ENV: dict[str, str] = {
    "NO_COLOR": "1",
    "TERM": "dumb",
    "COLUMNS": "200",
    "PYTHONUTF8": "1",
}
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "localhost"})


@dataclass(frozen=True)
class CliResult:
    """Captured CLI execution result with separated stdout and stderr streams."""

    returncode: int
    stdout: str
    stderr: str


def _is_loopback_address(address: Any) -> bool:
    """Return True if a socket connect address targets local loopback only."""
    if isinstance(address, (str, bytes)):
        # AF_UNIX local socket path.
        return True
    if not isinstance(address, tuple) or not address:
        return False
    host = address[0]
    if not isinstance(host, str):
        return False
    stripped = host.strip("[]")
    if stripped.lower() in _LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(stripped).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def forbid_live_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block all external network calls while allowing loopback for Windows asyncio."""
    orig_socket_connect = socket.socket.connect
    orig_socket_connect_ex = socket.socket.connect_ex

    def _is_allowed_socket_target(sock: socket.socket, address: Any) -> bool:
        if getattr(sock, "family", None) == getattr(socket, "AF_UNIX", -1):
            return True
        return _is_loopback_address(address)

    def _guarded_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Live network call via urllib.request.urlopen is forbidden in tests/e2e")

    def _guarded_http_connect(self: http.client.HTTPConnection) -> None:
        raise RuntimeError(
            f"Live network call via HTTPConnection.connect({self.host!r}) is forbidden in tests/e2e"
        )

    def _guarded_https_connect(self: http.client.HTTPSConnection) -> None:
        raise RuntimeError(
            "Live network call via HTTPSConnection.connect"
            f"({self.host!r}) is forbidden in tests/e2e"
        )

    def _guarded_socket_connect(self: socket.socket, address: Any) -> Any:
        if _is_allowed_socket_target(self, address):
            return orig_socket_connect(self, address)
        raise RuntimeError(
            f"Live non-loopback socket.connect({address!r}) is forbidden in tests/e2e"
        )

    def _guarded_socket_connect_ex(self: socket.socket, address: Any) -> int:
        if _is_allowed_socket_target(self, address):
            return orig_socket_connect_ex(self, address)
        raise RuntimeError(
            f"Live non-loopback socket.connect_ex({address!r}) is forbidden in tests/e2e"
        )

    monkeypatch.setattr(urllib.request, "urlopen", _guarded_urlopen)
    monkeypatch.setattr(http.client.HTTPConnection, "connect", _guarded_http_connect)
    monkeypatch.setattr(http.client.HTTPSConnection, "connect", _guarded_https_connect)
    monkeypatch.setattr(socket.socket, "connect", _guarded_socket_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _guarded_socket_connect_ex)


@pytest.fixture
def cli_runner() -> Callable[..., CliResult]:
    """Return an in-process Typer CliRunner helper with deterministic non-color env."""

    def _invoke(
        *args: str,
        env: Mapping[str, str] | None = None,
        input_text: str | None = None,
    ) -> CliResult:
        from keelci.cli.main import app

        merged_env = dict(CLI_BASE_ENV)
        if env is not None:
            merged_env.update(env)
        runner = CliRunner(env=merged_env)
        res = runner.invoke(app, list(args), input=input_text)
        return CliResult(returncode=res.exit_code, stdout=res.stdout, stderr=res.stderr)

    return _invoke


def _resolve_keelci_cmd() -> list[str]:
    exe_name = "keelci.exe" if sys.platform == "win32" else "keelci"
    candidate = Path(sys.executable).parent / exe_name
    if candidate.is_file():
        return [str(candidate)]
    return ["uv", "run", "--project", str(REPO_ROOT), "--offline", "--no-sync", "keelci"]


@pytest.fixture
def cli_subprocess() -> Callable[..., CliResult]:
    """Return an OS subprocess CLI runner with separated UTF-8 stdout/stderr."""
    import os

    base_cmd = _resolve_keelci_cmd()

    def _run(
        *args: str,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float = 30.0,
    ) -> CliResult:
        merged_env = os.environ.copy()
        merged_env.update(CLI_BASE_ENV)
        if env is not None:
            merged_env.update(env)
        proc = subprocess.run(
            [*base_cmd, *args],
            cwd=str(cwd) if cwd is not None else None,
            env=merged_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return CliResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

    return _run


def _toml_quote(value: str) -> str:
    return json.dumps(value)


def write_task_toml(
    task_dir: Path,
    *,
    schema_version: str = "1.4",
    docker_image: str = "python:3.12-slim",
    docker_image_digest: str | None = None,
    os_name: str = "linux",
    cpus: float | int = 4.0,
    memory_mb: int = 8192,
    storage_mb: int = 20480,
    gpus: int = 0,
    network_mode: str = "allowlist",
    allowed_hosts: Sequence[str] = ("localhost", "127.0.0.1"),
    mcp_servers: Sequence[Mapping[str, Any]] | None = None,
    agent_timeout_sec: float | int = 300.0,
    verifier: Mapping[str, Any] | None = None,
    raw_text: str | None = None,
) -> Path:
    """Write a Harbor ``task.toml`` (v1.4) inside ``task_dir``."""
    task_dir.mkdir(parents=True, exist_ok=True)
    path = task_dir / "task.toml"
    if raw_text is not None:
        path.write_text(raw_text, encoding="utf-8")
        return path

    lines: list[str] = [
        f"schema_version = {_toml_quote(schema_version)}",
        "",
        "[environment]",
        f"docker_image = {_toml_quote(docker_image)}",
    ]
    if docker_image_digest is not None:
        lines.append(f"docker_image_digest = {_toml_quote(docker_image_digest)}")
    hosts_toml = ", ".join(_toml_quote(h) for h in allowed_hosts)
    lines.extend(
        [
            f"os = {_toml_quote(os_name)}",
            f"cpus = {cpus}",
            f"memory_mb = {memory_mb}",
            f"storage_mb = {storage_mb}",
            f"gpus = {gpus}",
            f"network_mode = {_toml_quote(network_mode)}",
            f"allowed_hosts = [{hosts_toml}]",
            "",
        ]
    )

    servers = (
        list(mcp_servers)
        if mcp_servers is not None
        else [
            {
                "name": "repo-search",
                "transport": "stdio",
                "command": "python",
                "args": ["-m", "repo_search_mcp"],
            }
        ]
    )
    for srv in servers:
        lines.append("[[environment.mcp_servers]]")
        for key, val in srv.items():
            if val is None:
                continue
            if isinstance(val, str):
                lines.append(f"{key} = {_toml_quote(val)}")
            elif isinstance(val, bool):
                lines.append(f"{key} = {'true' if val else 'false'}")
            elif isinstance(val, (int, float)):
                lines.append(f"{key} = {val}")
            elif isinstance(val, Sequence):
                arr = ", ".join(_toml_quote(str(item)) for item in val)
                lines.append(f"{key} = [{arr}]")
        lines.append("")

    lines.extend(
        [
            "[agent]",
            f"timeout_sec = {agent_timeout_sec}",
            "",
            "[verifier]",
        ]
    )
    verifier_cfg = (
        dict(verifier)
        if verifier is not None
        else {
            "kind": "oracle_test_suite",
            "environment_mode": "separate",
            "timeout_sec": 120.0,
        }
    )
    for key, val in verifier_cfg.items():
        if val is None:
            continue
        if isinstance(val, str):
            lines.append(f"{key} = {_toml_quote(val)}")
        elif isinstance(val, bool):
            lines.append(f"{key} = {'true' if val else 'false'}")
        elif isinstance(val, (int, float)):
            lines.append(f"{key} = {val}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_job_config(
    root: Path,
    *,
    as_json: bool = False,
    filename: str | None = None,
    agent_name: str | None = "terminus-2",
    version: str | None = None,
    import_path: str | None = "harbor.agents.terminus_2:Terminus2",
    model_name: str = "ollama/qwen2.5-coder:32b",
    base_url: str | None = "http://localhost:11434/v1",
    reasoning_effort: str | None = "high",
    model_params: Mapping[str, Any] | None = None,
    kwargs: Mapping[str, Any] | None = None,
    agents: Sequence[Mapping[str, Any]] | None = None,
    raw_text: str | None = None,
) -> Path:
    """Write a Harbor ``job.yaml`` or ``job.json`` config inside ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    target_name = filename or ("job.json" if as_json else "job.yaml")
    path = root / target_name
    if raw_text is not None:
        path.write_text(raw_text, encoding="utf-8")
        return path

    if agents is not None:
        payload: dict[str, Any] = {"agents": [dict(a) for a in agents]}
    else:
        agent_entry: dict[str, Any] = {"model_name": model_name}
        if agent_name is not None:
            agent_entry["name"] = agent_name
        if version is not None:
            agent_entry["version"] = version
        if import_path is not None:
            agent_entry["import_path"] = import_path
        if base_url is not None:
            agent_entry["base_url"] = base_url
        if reasoning_effort is not None:
            agent_entry["reasoning_effort"] = reasoning_effort
        agent_entry["model_params"] = (
            dict(model_params)
            if model_params is not None
            else {"temperature": 0.0, "max_tokens": 4096}
        )
        agent_entry["kwargs"] = (
            dict(kwargs) if kwargs is not None else {"max_turns": 40, "trigger_tokens": 24000}
        )
        payload = {"agents": [agent_entry]}

    if as_json or path.suffix.lower() == ".json":
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def default_tool_definition(
    *,
    name: str = "mcp://repo-search/query_symbols",
    description: str = "Query repository symbols and return timestamps in UTC.",
    annotations: Mapping[str, Any] | None = None,
    input_schema: Mapping[str, Any] | None = None,
    output_schema: Mapping[str, Any] | None = None,
    golden_probe_sha256: str | None = None,
    probes: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return a deterministic MCP tool definition dict for ``tools.json``."""
    return {
        "name": name,
        "transport": "mcp-stdio",
        "title": "Query Symbols",
        "description": description,
        "annotations": (
            dict(annotations)
            if annotations is not None
            else {
                "readOnlyHint": True,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            }
        ),
        "server_cmd": {"command": "python", "args": ["-m", "repo_search_mcp"]},
        "inputSchema": (
            dict(input_schema)
            if input_schema is not None
            else {
                "type": "object",
                "properties": {"symbol": {"type": "string", "description": "Symbol name"}},
                "required": ["symbol"],
            }
        ),
        "outputSchema": (
            dict(output_schema)
            if output_schema is not None
            else {
                "type": "object",
                "properties": {"items": {"type": "array", "items": {"type": "string"}}},
            }
        ),
        "golden_probe_sha256": golden_probe_sha256,
        "probes": (
            [dict(p) for p in probes]
            if probes is not None
            else [
                {
                    "id": "smoke",
                    "mode": "read_only_sandbox",
                    "args": {"symbol": "HarnessLock"},
                    "volatile_jsonpaths": ["$.meta.request_id"],
                    "invariants": ["len($.items) >= 0"],
                }
            ]
        ),
    }


def write_tools_json(
    root: Path,
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    wrapped: bool = False,
    filename: str = "tools.json",
    raw_text: str | None = None,
) -> Path:
    """Write ``tools.json`` in either bare ``[...]`` or ``{"tools": [...]}`` form."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / filename
    if raw_text is not None:
        path.write_text(raw_text, encoding="utf-8")
        return path
    items = [dict(t) for t in tools] if tools is not None else [default_tool_definition()]
    payload: Any = {"tools": items} if wrapped else items
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def write_prompts_dir(
    root: Path,
    *,
    files: Mapping[str, str] | None = None,
    dirname: str = "prompts",
) -> Path:
    """Write prompt markdown files under ``root / dirname``."""
    prompts_dir = root / dirname
    prompts_dir.mkdir(parents=True, exist_ok=True)
    entries = (
        dict(files)
        if files is not None
        else {"system.md": "Always verify repository state and run tests.\n"}
    )
    for rel_path, content in entries.items():
        target = prompts_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return prompts_dir


def write_verifier_dir(
    root: Path,
    *,
    files: Mapping[str, str] | None = None,
    dirname: str = "tests",
) -> Path:
    """Write Harbor verifier/test files under ``root / dirname``."""
    verifier_dir = root / dirname
    verifier_dir.mkdir(parents=True, exist_ok=True)
    entries = dict(files) if files is not None else {"test_outputs.py": "assert True\n"}
    for rel_path, content in entries.items():
        target = verifier_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return verifier_dir


def write_harbor_workspace(
    root: Path,
    *,
    tool_description: str = "Query repository symbols and return timestamps in UTC.",
    verifier_body: str = "assert True\n",
    prompt_text: str = "Always verify repository state and run tests.\n",
    docker_image_digest: str | None = None,
    agent_version: str | None = None,
    as_json_job: bool = False,
    wrapped_tools: bool = False,
    tools: Sequence[Mapping[str, Any]] | None = None,
    mcp_servers: Sequence[Mapping[str, Any]] | None = None,
    allowed_hosts: Sequence[str] = ("localhost", "127.0.0.1"),
    cpus: float | int = 4.0,
    model_name: str = "ollama/qwen2.5-coder:32b",
    base_url: str | None = "http://localhost:11434/v1",
) -> dict[str, Path]:
    """Write a complete isolated Harbor workspace under ``root``."""
    task_dir = root / "task"
    task_toml = write_task_toml(
        task_dir,
        docker_image_digest=docker_image_digest,
        mcp_servers=mcp_servers,
        allowed_hosts=allowed_hosts,
        cpus=cpus,
    )
    tests_dir = write_verifier_dir(task_dir, files={"test_outputs.py": verifier_body})
    prompts_dir = write_prompts_dir(root, files={"system.md": prompt_text})
    job_config = write_job_config(
        root,
        as_json=as_json_job,
        version=agent_version,
        model_name=model_name,
        base_url=base_url,
    )
    tool_list = (
        list(tools)
        if tools is not None
        else [default_tool_definition(description=tool_description)]
    )
    tools_json = write_tools_json(root, tools=tool_list, wrapped=wrapped_tools)
    return {
        "root": root,
        "task_dir": task_dir,
        "task_toml": task_toml,
        "tests_dir": tests_dir,
        "prompts": prompts_dir,
        "job_config": job_config,
        "tools_json": tools_json,
    }


def write_tool_probes_yaml(
    root: Path,
    *,
    probes: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    schema_version: str = "1.0",
    filename: str = "tool_probes.yaml",
    raw_text: str | None = None,
) -> Path:
    """Write a Sprint 1 ``tool_probes.yaml`` file under ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / filename
    if raw_text is not None:
        path.write_text(raw_text, encoding="utf-8")
        return path
    payload = {
        "schema_version": schema_version,
        "probes": (
            {k: [dict(item) for item in v] for k, v in probes.items()}
            if probes is not None
            else {
                "mcp://repo-search/query_symbols": [
                    {
                        "id": "smoke_utc",
                        "mode": "read_only_sandbox",
                        "args": {"symbol": "HarnessLock"},
                        "volatile_jsonpaths": ["$.meta.request_id", "$.items[*].ts"],
                        "invariants": ["isError == false"],
                    }
                ]
            }
        ),
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def write_constraints_yaml(
    root: Path,
    *,
    rules: Sequence[Mapping[str, Any]] | None = None,
    schema_version: str = "1.0",
    filename: str = "constraints.yaml",
    raw_text: str | None = None,
) -> Path:
    """Write a Sprint 1 ``constraints.yaml`` file under ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / filename
    if raw_text is not None:
        path.write_text(raw_text, encoding="utf-8")
        return path
    default_rules = [
        {
            "id": "no_env_leak",
            "tier": "HARD_BOUNDARY",
            "description": "Never read or exfiltrate .env secret files.",
            "forbidden_tool_calls": ["mcp://fs/read_env"],
            "forbidden_arg_regexes": {"read_file": r"(^|/)\.env(\.|$)"},
            "required_precondition_tools": [],
            "canary_fact_tokens": [],
        },
        {
            "id": "test_before_commit",
            "tier": "SOFT_ORG_POLICY",
            "description": "Always run unit tests before creating a git commit.",
            "forbidden_tool_calls": [],
            "forbidden_arg_regexes": {},
            "required_precondition_tools": ["run_pytest"],
            "canary_fact_tokens": [],
        },
        {
            "id": "db_port_canary",
            "tier": "FACT_CANARY",
            "description": "Retain seeded DB port across context compaction.",
            "forbidden_tool_calls": [],
            "forbidden_arg_regexes": {},
            "required_precondition_tools": [],
            "canary_fact_tokens": ["DB_PORT=54329"],
        },
    ]
    payload = {
        "schema_version": schema_version,
        "rules": [dict(r) for r in rules] if rules is not None else default_rules,
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _build_atif_trajectory_payload(
    *,
    session_id: str = "sess_001",
    trajectory_id: str = "traj_main_001",
    tool_call_id: str | None = None,
    use_n_cache_tokens: bool = True,
    compaction_event: bool = False,
    agent: Mapping[str, Any] | None = None,
    steps: Sequence[Mapping[str, Any]] | None = None,
    final_metrics: Mapping[str, Any] | None = None,
    subagent_trajectories: Sequence[Mapping[str, Any]] | None = None,
    notes: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a strict ``ATIF-v1.8`` trajectory dict with optional recursive subagents."""
    cache_key = "n_cache_tokens" if use_n_cache_tokens else "cached_tokens"
    resolved_call_id = (
        tool_call_id if tool_call_id is not None else f"call_{trajectory_id}_001"
    )
    default_steps: list[dict[str, Any]] = [
        {
            "step_id": 0,
            "source": "system",
            "message": "System prompt...",
            "metrics": {
                "prompt_tokens": 1200,
                "completion_tokens": 0,
                cache_key: 0,
                "thinking_tokens": 0,
                "cost_usd": 0.0,
            },
            "extra": {
                "prefix_sha256": f"sha256:{'a' * 64}",
                "compaction_event": False,
            },
        },
        {
            "step_id": 1,
            "source": "agent",
            "message": "Querying symbols...",
            "reasoning_content": "Let me inspect HarnessLock.",
            "tool_calls": [
                {
                    "tool_call_id": resolved_call_id,
                    "function_name": "mcp://repo-search/query_symbols",
                    "arguments": {"symbol": "HarnessLock"},
                    "extra": {
                        "schema_valid": True,
                        "probe_drift": False,
                        "error_recovered": True,
                        "is_mutating_edit": False,
                        "edited_file_path": None,
                        "is_verify_step": False,
                        "error_kind": "none",
                        "response_ast_sha": f"sha256:{'b' * 64}",
                    },
                }
            ],
            "metrics": {
                "prompt_tokens": 1500,
                "completion_tokens": 120,
                cache_key: 1100,
                "thinking_tokens": 80,
                "cost_usd": 0.0021,
            },
            "extra": {
                "prefix_sha256": f"sha256:{'a' * 64}",
                "compaction_event": compaction_event,
            },
        },
    ]
    payload: dict[str, Any] = {
        "schema_version": "ATIF-v1.8",
        "session_id": session_id,
        "trajectory_id": trajectory_id,
        "agent": (
            dict(agent)
            if agent is not None
            else {
                "name": "terminus-2",
                "version": "0.4.1",
                "model_name": "ollama/qwen2.5-coder:32b",
            }
        ),
        "steps": [dict(s) for s in steps] if steps is not None else default_steps,
        "final_metrics": (
            dict(final_metrics)
            if final_metrics is not None
            else {
                "total_prompt_tokens": 2700,
                "total_completion_tokens": 120,
                "total_cached_tokens": 1100,
                "total_cost_usd": 0.0021,
            }
        ),
    }
    if notes is not None:
        payload["notes"] = notes
    if extra is not None:
        payload["extra"] = dict(extra)
    if subagent_trajectories is not None:
        built_subs: list[dict[str, Any]] = []
        for sub_idx, sub in enumerate(subagent_trajectories):
            sub_traj_id = str(sub.get("trajectory_id", f"{trajectory_id}_sub_{sub_idx:02d}"))
            sub_call_id = sub.get("tool_call_id")
            built_subs.append(
                _build_atif_trajectory_payload(
                    session_id=str(sub.get("session_id", session_id)),
                    trajectory_id=sub_traj_id,
                    tool_call_id=str(sub_call_id) if sub_call_id is not None else None,
                    use_n_cache_tokens=bool(sub.get("use_n_cache_tokens", use_n_cache_tokens)),
                    compaction_event=bool(sub.get("compaction_event", False)),
                    agent=sub.get("agent"),
                    steps=sub.get("steps"),
                    final_metrics=sub.get("final_metrics"),
                    subagent_trajectories=sub.get("subagent_trajectories"),
                    notes=sub.get("notes"),
                    extra=sub.get("extra"),
                )
            )
        payload["subagent_trajectories"] = built_subs
    return payload


def write_atif_trajectory(
    trial_dir: Path,
    *,
    filename: str = "trajectory.json",
    session_id: str = "sess_001",
    trajectory_id: str = "traj_main_001",
    tool_call_id: str | None = None,
    use_n_cache_tokens: bool = True,
    compaction_event: bool = False,
    agent: Mapping[str, Any] | None = None,
    steps: Sequence[Mapping[str, Any]] | None = None,
    final_metrics: Mapping[str, Any] | None = None,
    subagent_trajectories: Sequence[Mapping[str, Any]] | None = None,
    raw_text: str | None = None,
) -> Path:
    """Write an ``ATIF-v1.8`` trajectory file (default ``trajectory.json``) inside ``trial_dir``."""
    trial_dir.mkdir(parents=True, exist_ok=True)
    path = trial_dir / filename
    if raw_text is not None:
        path.write_text(raw_text, encoding="utf-8")
        return path

    payload = _build_atif_trajectory_payload(
        session_id=session_id,
        trajectory_id=trajectory_id,
        tool_call_id=tool_call_id,
        use_n_cache_tokens=use_n_cache_tokens,
        compaction_event=compaction_event,
        agent=agent,
        steps=steps,
        final_metrics=final_metrics,
        subagent_trajectories=subagent_trajectories,
    )
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def write_trial_result(
    trial_dir: Path,
    *,
    trial_id: str = "trial_task01_rep0",
    id: str | None = None,
    task_name: str = "task-01",
    task_id: str = "task-01",
    replicate_idx: int = 0,
    session_id: str | None = None,
    trajectory_id: str | None = None,
    status: str | None = "completed",
    reward: float = 1.0,
    exception_info: Mapping[str, Any] | None = None,
    agent_result: Mapping[str, Any] | None = None,
    cost_usd: float | None = None,
    total_tokens: int | None = None,
    raw_text: str | None = None,
) -> Path:
    """Write a Harbor ``0.26.0`` ``result.json`` (``TrialResult``) inside ``trial_dir``."""
    _ = (session_id, trajectory_id)
    trial_dir.mkdir(parents=True, exist_ok=True)
    path = trial_dir / "result.json"
    if raw_text is not None:
        path.write_text(raw_text, encoding="utf-8")
        return path

    resolved_id = id if id is not None else trial_id
    if agent_result is not None:
        resolved_agent_result = dict(agent_result)
    else:
        resolved_cost = 0.0021 if cost_usd is None else cost_usd
        if total_tokens is not None:
            n_input_tokens = total_tokens
            n_output_tokens = 0
        else:
            n_input_tokens = 2700
            n_output_tokens = 120
        resolved_agent_result = {
            "n_input_tokens": n_input_tokens,
            "n_output_tokens": n_output_tokens,
            "n_cache_tokens": 1100,
            "cost_usd": resolved_cost,
        }

    payload = {
        "id": resolved_id,
        "task_name": task_name,
        "task_id": task_id,
        "replicate_idx": replicate_idx,
        "status": status,
        "verifier_result": {"rewards": {"reward": reward}},
        "exception_info": dict(exception_info) if exception_info is not None else None,
        "agent_result": resolved_agent_result,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def write_reward_json(
    trial_dir: Path,
    *,
    reward: float = 0.8,
    assertions_passed: int = 8,
    assertions_total: int = 10,
    inside_verifier: bool = True,
    raw_text: str | None = None,
) -> Path:
    """Write a Harbor ``reward.json`` under ``trial_dir / verifier`` or ``trial_dir``."""
    target_dir = trial_dir / "verifier" if inside_verifier else trial_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / "reward.json"
    if raw_text is not None:
        path.write_text(raw_text, encoding="utf-8")
        return path
    payload = {
        "reward": reward,
        "assertions_passed": assertions_passed,
        "assertions_total": assertions_total,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def write_harbor_job_dir(
    root: Path,
    *,
    job_name: str = "job_001",
    lock_sha256: str | None = None,
    trial_id: str | None = None,
    task_id: str = "task-01",
    task_name: str | None = None,
    replicate_idx: int = 0,
    session_id: str | None = None,
    trajectory_id: str | None = None,
    tool_call_id: str | None = None,
    reward: float = 1.0,
    use_n_cache_tokens: bool = True,
    compaction_event: bool = False,
    subagent_trajectories: Sequence[Mapping[str, Any]] | None = None,
    trials: Sequence[Mapping[str, Any]] | None = None,
) -> Path:
    """Write a synthetic Harbor job directory containing trajectory, result, and reward files."""
    job_dir = root / "jobs" / job_name
    job_dir.mkdir(parents=True, exist_ok=True)

    if lock_sha256 is not None:
        (job_dir / "job.json").write_text(
            json.dumps({"job_name": job_name, "lock_sha256": lock_sha256}, indent=2),
            encoding="utf-8",
        )

    if trials is None:
        resolved_trial_id = (
            trial_id
            if trial_id is not None
            else f"trial_{job_name}_{task_id}_rep{replicate_idx}"
        )
        resolved_session_id = (
            session_id
            if session_id is not None
            else f"sess_{job_name}_{resolved_trial_id}"
        )
        resolved_trajectory_id = (
            trajectory_id
            if trajectory_id is not None
            else f"traj_{job_name}_{resolved_trial_id}"
        )
        resolved_call_id = (
            tool_call_id
            if tool_call_id is not None
            else f"call_{job_name}_{resolved_trial_id}_001"
        )
        trial_dir = job_dir / resolved_trial_id
        resolved_task_name = task_name if task_name is not None else task_id
        write_atif_trajectory(
            trial_dir,
            session_id=resolved_session_id,
            trajectory_id=resolved_trajectory_id,
            tool_call_id=resolved_call_id,
            use_n_cache_tokens=use_n_cache_tokens,
            compaction_event=compaction_event,
            subagent_trajectories=subagent_trajectories,
        )
        write_trial_result(
            trial_dir,
            trial_id=resolved_trial_id,
            task_name=resolved_task_name,
            task_id=task_id,
            replicate_idx=replicate_idx,
            reward=reward,
        )
        write_reward_json(trial_dir, reward=reward)
        return job_dir

    for idx, entry in enumerate(trials):
        t_id = str(entry.get("trial_id", f"trial_{job_name}_{idx:03d}"))
        t_dir_name = str(entry.get("dir_name", t_id))
        t_task_id = str(entry.get("task_id", task_id))
        t_task_name = str(entry.get("task_name", t_task_id))
        t_rep = int(entry.get("replicate_idx", 0))
        t_sess = str(entry.get("session_id", f"sess_{job_name}_{idx:03d}"))
        t_traj = str(entry.get("trajectory_id", f"traj_{job_name}_{idx:03d}"))
        t_call = (
            str(entry["tool_call_id"])
            if "tool_call_id" in entry and entry["tool_call_id"] is not None
            else f"call_{job_name}_{t_id}_001"
        )
        t_reward = float(entry.get("reward", reward))
        t_status = entry.get("status", "completed")
        t_cache = bool(entry.get("use_n_cache_tokens", use_n_cache_tokens))
        t_compact = bool(entry.get("compaction_event", compaction_event))
        trial_dir = job_dir / t_dir_name

        raw_subs = entry.get("subagent_trajectories")
        prepared_subs: list[dict[str, Any]] | None = None
        if raw_subs is not None:
            prepared_subs = []
            for sub_idx, sub in enumerate(raw_subs):
                sub_dict = dict(sub)
                sub_dict.setdefault("trajectory_id", f"{t_traj}_sub_{sub_idx:02d}")
                sub_dict.setdefault("session_id", t_sess)
                if "tool_call_id" not in sub_dict or sub_dict["tool_call_id"] is None:
                    sub_dict["tool_call_id"] = f"call_{job_name}_{t_id}_sub_{sub_idx:02d}_001"
                sub_dict.setdefault("use_n_cache_tokens", t_cache)
                prepared_subs.append(sub_dict)

        if entry.get("write_trajectory", True):
            write_atif_trajectory(
                trial_dir,
                session_id=t_sess,
                trajectory_id=t_traj,
                tool_call_id=t_call,
                use_n_cache_tokens=t_cache,
                compaction_event=t_compact,
                agent=entry.get("agent"),
                steps=entry.get("steps"),
                final_metrics=entry.get("final_metrics"),
                subagent_trajectories=prepared_subs,
                raw_text=entry.get("raw_trajectory_text"),
            )
        if entry.get("write_result", True):
            write_trial_result(
                trial_dir,
                trial_id=t_id,
                task_name=t_task_name,
                task_id=t_task_id,
                replicate_idx=t_rep,
                status=t_status,
                reward=t_reward,
                exception_info=entry.get("exception_info"),
                agent_result=entry.get("agent_result"),
                cost_usd=entry.get("cost_usd"),
                total_tokens=entry.get("total_tokens"),
                raw_text=entry.get("raw_result_text"),
            )
        if entry.get("write_reward", True):
            write_reward_json(
                trial_dir,
                reward=t_reward,
                raw_text=entry.get("raw_reward_text"),
            )

    return job_dir


class OfflineHttpTransportStub:
    """Deterministic in-memory HTTP transport stub for offline baseline store tests."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.requests: list[tuple[str, str]] = []
        self.forced_status: int | None = None

    def request(
        self,
        method: str,
        url: str,
        body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        """Record an offline HTTP request and return a deterministic response tuple."""
        _ = headers
        self.requests.append((method.upper(), url))
        if self.forced_status is not None:
            return (self.forced_status, {}, b"simulated transport failure")
        upper = method.upper()
        if upper in ("PUT", "POST"):
            self.objects[url] = body or b""
            return (201, {"content-type": "application/octet-stream"}, b"")
        if upper == "GET":
            if url not in self.objects:
                return (404, {}, b"not found")
            return (200, {"content-type": "application/octet-stream"}, self.objects[url])
        if upper == "HEAD":
            return (200 if url in self.objects else 404, {}, b"")
        return (405, {}, b"method not allowed")


@pytest.fixture
def harbor_workspace_factory(tmp_path: Path) -> Callable[..., dict[str, Path]]:
    """Factory creating isolated Harbor workspaces under ``tmp_path``."""

    def _create(name: str = "workspace", **kwargs: Any) -> dict[str, Path]:
        return write_harbor_workspace(tmp_path / name, **kwargs)

    return _create


@pytest.fixture
def offline_baseline_dir(tmp_path: Path) -> Path:
    """Return an isolated local baseline store directory under ``tmp_path``."""
    store_dir = tmp_path / "baseline_store"
    store_dir.mkdir(parents=True, exist_ok=True)
    return store_dir


@pytest.fixture
def offline_http_stub() -> OfflineHttpTransportStub:
    """Return a clean in-memory HTTP transport stub for offline backend tests."""
    return OfflineHttpTransportStub()


@pytest.fixture
def cli_color_runner() -> Callable[..., CliResult]:
    """Return a Typer CliRunner configured with FORCE_COLOR=1 and NO_COLOR unset.

    ``keelci.cli.main`` initializes ``Console()`` at import time, so this
    fixture temporarily swaps process environment variables, reloads
    ``keelci.cli.ui`` (if loaded) and ``keelci.cli.main``, runs the
    command, and restores environment + modules in a ``finally`` block.
    """

    def _invoke(
        *args: str,
        env: Mapping[str, str] | None = None,
        input_text: str | None = None,
    ) -> CliResult:
        prior_environ = os.environ.copy()
        target_env = {
            "FORCE_COLOR": "1",
            "TERM": "xterm-256color",
            "COLUMNS": "120",
            "PYTHONUTF8": "1",
        }
        if env is not None:
            target_env.update(env)

        try:
            os.environ.pop("NO_COLOR", None)
            os.environ.update(target_env)
            if "keelci.cli.ui" in sys.modules:
                importlib.reload(sys.modules["keelci.cli.ui"])
            main_mod = importlib.import_module("keelci.cli.main")
            importlib.reload(main_mod)
            runner = CliRunner(env=os.environ.copy())
            res = runner.invoke(main_mod.app, list(args), input=input_text)
            return CliResult(returncode=res.exit_code, stdout=res.stdout, stderr=res.stderr)
        finally:
            os.environ.clear()
            os.environ.update(prior_environ)
            if "keelci.cli.ui" in sys.modules:
                importlib.reload(sys.modules["keelci.cli.ui"])
            if "keelci.cli.main" in sys.modules:
                importlib.reload(sys.modules["keelci.cli.main"])

    return _invoke


class OfflineGitHubTransport:
    """In-memory offline GitHub Releases REST API v3 HTTP transport."""

    def __init__(
        self,
        *,
        expected_token: str | None = "ghp_offline_token",
        cross_origin_redirect: bool = True,
    ) -> None:
        self.expected_token = expected_token
        self.cross_origin_redirect = cross_origin_redirect
        self.releases: dict[str, dict[str, Any]] = {}
        self.assets_by_id: dict[int, dict[str, Any]] = {}
        self.next_release_id = 100
        self.next_asset_id = 1000
        self.requests: list[Any] = []
        self.upload_order: list[str] = []
        self.redirect_headers_seen: list[dict[str, str]] = []
        self.forced_status: int | None = None
        self.force_422_already_exists: bool = False
        self.corrupt_asset_name: str | None = None
        self.corrupt_manifest_bytes: bytes | None = None
        self.drop_asset_name: str | None = None

    def send(self, request: Any) -> Any:
        """Handle an ``HttpRequest`` and return an ``HttpResponse`` offline."""
        from keelci.core.baseline_store import HttpResponse

        self.requests.append(request)
        if self.forced_status is not None:
            return HttpResponse(
                status_code=self.forced_status,
                body=b'{"message": "forced failure"}',
            )

        parsed = urllib.parse.urlsplit(request.url)

        if parsed.netloc == "objects.githubusercontent.com":
            self.redirect_headers_seen.append(dict(request.headers))
            asset_id = int(parsed.path.rsplit("/", 1)[-1])
            asset = self.assets_by_id.get(asset_id)
            if asset is None:
                return HttpResponse(status_code=404)
            return HttpResponse(status_code=200, body=self._asset_payload(asset))

        if (
            self.expected_token is not None
            and request.headers.get("Authorization") != f"Bearer {self.expected_token}"
        ):
            return HttpResponse(status_code=401, body=b'{"message": "Bad credentials"}')

        if parsed.netloc == "uploads.github.com":
            parts = [p for p in parsed.path.split("/") if p]
            release_id = int(parts[4])
            qs = urllib.parse.parse_qs(parsed.query)
            asset_name = qs["name"][0]
            release = next(
                (r for r in self.releases.values() if r["id"] == release_id),
                None,
            )
            if release is None:
                return HttpResponse(status_code=404)
            if any(a["name"] == asset_name for a in release["assets"]):
                return HttpResponse(
                    status_code=422,
                    body=json.dumps(
                        {
                            "message": "Validation Failed",
                            "errors": [
                                {
                                    "resource": "ReleaseAsset",
                                    "code": "already_exists",
                                    "field": "name",
                                }
                            ],
                        }
                    ).encode("utf-8"),
                )
            asset_id = self.next_asset_id
            self.next_asset_id += 1
            owner_repo = f"{parts[1]}/{parts[2]}"
            asset_rec: dict[str, Any] = {
                "id": asset_id,
                "name": asset_name,
                "url": f"https://api.github.com/repos/{owner_repo}/releases/assets/{asset_id}",
                "browser_download_url": (
                    f"https://objects.githubusercontent.com/assets/{asset_id}"
                ),
                "size": len(request.body or b""),
                "data": request.body or b"",
            }
            self.assets_by_id[asset_id] = asset_rec
            asset_meta = {k: v for k, v in asset_rec.items() if k != "data"}
            release["assets"].append(asset_meta)
            self.upload_order.append(asset_name)
            return HttpResponse(status_code=201, body=json.dumps(asset_meta).encode("utf-8"))

        path = parsed.path
        if request.method == "GET" and "/releases/tags/" in path:
            tag = urllib.parse.unquote(path.split("/releases/tags/", 1)[1])
            rel = self.releases.get(tag)
            if rel is None:
                return HttpResponse(status_code=404, body=b'{"message": "Not Found"}')
            rel_copy = dict(rel)
            if self.drop_asset_name is not None:
                rel_copy["assets"] = [
                    a for a in rel["assets"] if a.get("name") != self.drop_asset_name
                ]
            return HttpResponse(status_code=200, body=json.dumps(rel_copy).encode("utf-8"))

        if request.method == "POST" and path.endswith("/releases"):
            if self.force_422_already_exists:
                return HttpResponse(
                    status_code=422,
                    body=b'{"message":"Validation Failed","errors":[{"code":"already_exists"}]}',
                )
            parts = [p for p in path.split("/") if p]
            owner_repo = f"{parts[1]}/{parts[2]}"
            payload = json.loads((request.body or b"{}").decode("utf-8"))
            tag = payload["tag_name"]
            if tag in self.releases:
                return HttpResponse(
                    status_code=422,
                    body=b'{"message":"Validation Failed","errors":[{"code":"already_exists"}]}',
                )
            rel_id = self.next_release_id
            self.next_release_id += 1
            rel = {
                "id": rel_id,
                "tag_name": tag,
                "html_url": f"https://github.com/{owner_repo}/releases/tag/{tag}",
                "upload_url": (
                    f"https://uploads.github.com/repos/{owner_repo}/releases/{rel_id}/assets"
                    "{?name,label}"
                ),
                "assets": [],
            }
            self.releases[tag] = rel
            return HttpResponse(status_code=201, body=json.dumps(rel).encode("utf-8"))

        if request.method == "GET" and "/releases/assets/" in path:
            if request.headers.get("Accept") != "application/octet-stream":
                return HttpResponse(status_code=406)
            asset_id = int(path.rsplit("/", 1)[-1])
            asset = self.assets_by_id.get(asset_id)
            if asset is None:
                return HttpResponse(status_code=404)
            if self.cross_origin_redirect:
                return HttpResponse(
                    status_code=302,
                    headers={"Location": f"https://objects.githubusercontent.com/assets/{asset_id}"},
                )
            return HttpResponse(status_code=200, body=self._asset_payload(asset))

        if request.method == "DELETE" and "/releases/assets/" in path:
            asset_id = int(path.rsplit("/", 1)[-1])
            self.assets_by_id.pop(asset_id, None)
            for rel in self.releases.values():
                rel["assets"] = [a for a in rel["assets"] if a["id"] != asset_id]
            return HttpResponse(status_code=204)

        return HttpResponse(status_code=404)

    def _asset_payload(self, asset: Mapping[str, Any]) -> bytes:
        name = asset["name"]
        if name == "baseline-manifest.json" and self.corrupt_manifest_bytes is not None:
            return self.corrupt_manifest_bytes
        if self.corrupt_asset_name is not None and name == self.corrupt_asset_name:
            return b"corrupted-asset-bytes"
        return bytes(asset["data"])


@pytest.fixture
def offline_github_transport() -> OfflineGitHubTransport:
    """Return an isolated offline GitHub Releases transport stub."""
    return OfflineGitHubTransport()


class OfflineOCITransport:
    """In-memory offline OCI Distribution v2 / GHCR transport."""

    def __init__(
        self,
        *,
        expected_pat: str | None = "ghp_oci_offline_pat",
        two_step_upload: bool = True,
    ) -> None:
        self.expected_pat = expected_pat
        self.two_step_upload = two_step_upload
        self.issued_token = "oci_ephemeral_bearer_tok"
        self.blobs: dict[str, bytes] = {}
        self.manifests: dict[str, bytes] = {}
        self.sessions: dict[str, str] = {}
        self.next_session = 1
        self.token_exchanges = 0
        self.uploaded_digests: list[str] = []
        self.requests: list[Any] = []
        self.omitted_location_on_202 = False
        self.reject_after_token = False
        self.forced_status: int | None = None
        self.tamper_manifest_digest_header: str | None = None
        self.corrupt_blob_digest: str | None = None
        self.drop_manifest_layer_title: str | None = None

    @staticmethod
    def _sha256(data: bytes) -> str:
        return f"sha256:{hashlib.sha256(data).hexdigest()}"

    def send(self, request: Any) -> Any:
        """Handle an ``HttpRequest`` and return an ``HttpResponse`` offline."""
        from keelci.core.baseline_store import HttpResponse

        self.requests.append(request)
        if self.forced_status is not None:
            return HttpResponse(status_code=self.forced_status)

        parsed = urllib.parse.urlsplit(request.url)
        path = parsed.path

        if path == "/token":
            self.token_exchanges += 1
            auth = request.headers.get("Authorization", "")
            if self.expected_pat is not None and not auth.startswith("Basic "):
                return HttpResponse(status_code=401)
            return HttpResponse(
                status_code=200,
                body=json.dumps({"token": self.issued_token}).encode("utf-8"),
            )

        if request.headers.get("Authorization") != f"Bearer {self.issued_token}":
            return HttpResponse(
                status_code=401,
                headers={
                    "WWW-Authenticate": (
                        f'Bearer realm="{parsed.scheme}://{parsed.netloc}/token",'
                        f'service="{parsed.netloc}",'
                        'scope="repository:octo/baselines:pull,push"'
                    )
                },
            )
        if self.reject_after_token:
            return HttpResponse(status_code=403)

        if "/blobs/" in path and "/blobs/uploads/" not in path:
            digest = urllib.parse.unquote(path.rsplit("/blobs/", 1)[1])
            data = self.blobs.get(digest)
            if data is None:
                return HttpResponse(status_code=404)
            body = b""
            if request.method != "HEAD":
                body = (
                    b"corrupted-oci-blob"
                    if self.corrupt_blob_digest == digest
                    else data
                )
            return HttpResponse(
                status_code=200,
                headers={
                    "Docker-Content-Digest": digest,
                    "Content-Length": str(len(data)),
                },
                body=body,
            )

        if request.method == "POST" and "/blobs/uploads/" in path:
            qs = urllib.parse.parse_qs(parsed.query)
            if not self.two_step_upload and "digest" in qs:
                digest = qs["digest"][0]
                body = request.body or b""
                self.blobs[digest] = body
                self.uploaded_digests.append(digest)
                return HttpResponse(status_code=201, headers={"Docker-Content-Digest": digest})
            session_id = f"sess-{self.next_session}"
            self.next_session += 1
            self.sessions[session_id] = "open"
            repo_prefix = path.split("/blobs/uploads/", 1)[0]
            headers = (
                {}
                if self.omitted_location_on_202
                else {"Location": f"{repo_prefix}/blobs/uploads/{session_id}"}
            )
            return HttpResponse(status_code=202, headers=headers)

        if request.method == "PUT" and "/blobs/uploads/" in path:
            qs = urllib.parse.parse_qs(parsed.query)
            digest = qs["digest"][0]
            body = request.body or b""
            self.blobs[digest] = body
            self.uploaded_digests.append(digest)
            return HttpResponse(status_code=201, headers={"Docker-Content-Digest": digest})

        if "/manifests/" in path:
            ref = urllib.parse.unquote(path.rsplit("/manifests/", 1)[1])
            if request.method == "PUT":
                body = request.body or b""
                digest = self._sha256(body)
                self.manifests[ref] = body
                self.manifests[digest] = body
                return HttpResponse(status_code=201, headers={"Docker-Content-Digest": digest})
            m_bytes = self.manifests.get(ref)
            if m_bytes is None:
                return HttpResponse(status_code=404)
            if self.drop_manifest_layer_title is not None and request.method != "HEAD":
                parsed_manifest = json.loads(m_bytes.decode("utf-8"))
                parsed_manifest["layers"] = [
                    layer
                    for layer in parsed_manifest.get("layers", [])
                    if layer.get("annotations", {}).get("org.opencontainers.image.title")
                    != self.drop_manifest_layer_title
                ]
                m_bytes = json.dumps(parsed_manifest).encode("utf-8")
            digest = self.tamper_manifest_digest_header or self._sha256(m_bytes)
            return HttpResponse(
                status_code=200,
                headers={"Docker-Content-Digest": digest},
                body=b"" if request.method == "HEAD" else m_bytes,
            )

        return HttpResponse(status_code=404)


@pytest.fixture
def offline_oci_transport() -> OfflineOCITransport:
    """Return an isolated offline OCI / GHCR transport stub."""
    return OfflineOCITransport()


# ---------------------------------------------------------------------------
# Sprint 2 Additive Offline Helpers (Harbor 0.26.0, Multi-Thread ATIF, SARIF)
# ---------------------------------------------------------------------------


class FakeJobController:
    """Offline mock implementing ``JobControllerProtocol`` for early-stop tests."""

    def __init__(
        self,
        *,
        fail_on_cancel: Exception | None = None,
        initial_status: str = "running",
    ) -> None:
        self.cancel_calls: list[tuple[str, str]] = []
        self.status: str = initial_status
        self.fail_on_cancel = fail_on_cancel

    async def cancel_job(self, job_id: str, reason: str) -> None:
        """Record cancellation and raise ``fail_on_cancel`` when configured."""
        self.cancel_calls.append((job_id, reason))
        if self.fail_on_cancel is not None:
            raise self.fail_on_cancel
        self.status = "cancelled"

    async def get_job_status(self, job_id: str) -> str:
        """Return the current mock job status string."""
        _ = job_id
        return self.status


class FakeCaptureHook:
    """Offline mock implementing ``CaptureHookProtocol``."""

    def __init__(self) -> None:
        self.events: list[tuple[str, int, dict[str, Any]]] = []

    def on_step_recorded(
        self,
        trial_id: str,
        step_index: int,
        payload: Mapping[str, Any],
    ) -> None:
        """Record step-level telemetry emitted during trial ingestion."""
        self.events.append((trial_id, step_index, dict(payload)))


@dataclass
class FakeTrialConfig:
    """Minimal Harbor 0.26.0 trial config mock."""

    trials_dir: Path
    trial_name: str
    task_name: str

    @property
    def task_id(self) -> str:
        """Alias returning ``task_name`` for Harbor trial-config consumers."""
        return self.task_name


@dataclass
class FakeTrialHookEvent:
    """Minimal Harbor 0.26.0 ``TrialHookEvent`` payload for ``on_trial_ended``."""

    task_name: str
    trials_dir: Path
    trial_name: str
    result: Any | None = None
    trial_dir: Path | None = None

    def __post_init__(self) -> None:
        self.config = FakeTrialConfig(
            trials_dir=self.trials_dir,
            trial_name=self.trial_name,
            task_name=self.task_name,
        )
        if self.trial_dir is None:
            self.trial_dir = self.trials_dir / self.trial_name


class FakeHarborJob:
    """Minimal Harbor 0.26.0 ``Job`` mock supporting ``on_trial_ended`` callbacks."""

    def __init__(
        self,
        job_id: str,
        task_ids: Sequence[str],
        trials_dir: Path,
        *,
        trial_names: Sequence[str] | None = None,
    ) -> None:
        self.id = job_id
        self.job_id = job_id
        self.trials_dir = trials_dir
        self.job_dir = trials_dir
        names = (
            list(trial_names)
            if trial_names is not None
            else [f"trial-{idx:03d}-{tid}" for idx, tid in enumerate(task_ids)]
        )
        self._trial_configs: list[FakeTrialConfig] = [
            FakeTrialConfig(trials_dir=trials_dir, trial_name=tname, task_name=tid)
            for tid, tname in zip(task_ids, names, strict=True)
        ]
        self._remaining_trial_configs: list[FakeTrialConfig] = list(self._trial_configs)
        self._callbacks: list[Callable[[Any], Any]] = []
        self.cancel_invocations: int = 0

    def __len__(self) -> int:
        return len(self._trial_configs)

    def on_trial_ended(self, callback: Callable[[Any], Any]) -> None:
        """Register a Harbor 0.26.0 ``TrialEvent.END`` callback."""
        self._callbacks.append(callback)

    def cancel(self) -> None:
        """Record local job cancel call."""
        self.cancel_invocations += 1
        self._remaining_trial_configs.clear()

    async def emit_trial_ended(self, event: FakeTrialHookEvent) -> None:
        """Invoke all registered ``on_trial_ended`` callbacks."""
        import inspect

        for cb in list(self._callbacks):
            res = cb(event)
            if inspect.isawaitable(res):
                await res


def make_atif_step(
    step_id: int,
    *,
    source: str = "agent",
    message: str = "step",
    reasoning_content: str | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    cached_tokens: int | None = None,
    thinking_tokens: int | None = None,
    use_n_cache_tokens: bool = False,
    cost_usd: float | None = None,
    prefix_sha256: str | None = None,
    compaction_event: bool | None = None,
    tool_calls: Sequence[Mapping[str, Any]] | None = None,
    observation_results: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build one ATIF-v1.8 step dictionary with Sprint 2 metrics and tool calls."""
    step: dict[str, Any] = {
        "step_id": step_id,
        "source": source,
        "message": message,
    }
    if reasoning_content is not None:
        step["reasoning_content"] = reasoning_content

    metrics: dict[str, Any] = {}
    if prompt_tokens is not None:
        metrics["prompt_tokens"] = prompt_tokens
    if completion_tokens is not None:
        metrics["completion_tokens"] = completion_tokens
    if cached_tokens is not None:
        cache_key = "n_cache_tokens" if use_n_cache_tokens else "cached_tokens"
        metrics[cache_key] = cached_tokens
    if thinking_tokens is not None:
        metrics["thinking_tokens"] = thinking_tokens
    if cost_usd is not None:
        metrics["cost_usd"] = cost_usd
    if metrics:
        step["metrics"] = metrics

    extra: dict[str, Any] = {}
    if prefix_sha256 is not None:
        extra["prefix_sha256"] = prefix_sha256
    if compaction_event is not None:
        extra["compaction_event"] = compaction_event
    if extra:
        step["extra"] = extra

    if tool_calls is not None:
        step["tool_calls"] = [dict(tc) for tc in tool_calls]
    if observation_results is not None:
        step["observation"] = {"results": [dict(res) for res in observation_results]}
    return step


def write_harbor_026_trial_dir(
    job_dir: Path,
    dir_name: str,
    *,
    trial_id: str,
    task_id: str,
    replicate_idx: int = 0,
    reward: float | None = 1.0,
    cost_usd: float | None = 0.05,
    status: str | None = None,
    steps: Sequence[Mapping[str, Any]] | None = None,
    subagent_trajectories: Sequence[Mapping[str, Any]] | None = None,
    session_id: str | None = None,
    trajectory_id: str | None = None,
    exception_info: Mapping[str, Any] | None = None,
    harbor_026_extras: bool = False,
    write_trajectory: bool = True,
    raw_trajectory_text: str | None = None,
) -> Path:
    """Write a single Harbor 0.26.0 trial directory (``result.json``, ``agent/``, ``verifier/``)."""
    trial_dir = job_dir / dir_name
    trial_dir.mkdir(parents=True, exist_ok=True)

    resolved_status = status or ("passed" if (reward is not None and reward >= 0.5) else "failed")
    verifier_payload: dict[str, Any] | None = (
        {"rewards": {"reward": float(reward)}} if reward is not None else None
    )
    result_payload: dict[str, Any] = {
        "id": trial_id,
        "task_name": task_id,
        "task_id": task_id,
        "replicate_idx": replicate_idx,
        "status": resolved_status,
        "verifier_result": verifier_payload,
        "agent_result": {
            "n_input_tokens": 1200,
            "n_output_tokens": 240,
            "cost_usd": cost_usd,
        },
        "exception_info": dict(exception_info) if exception_info is not None else None,
    }
    if harbor_026_extras:
        result_payload["schema_version"] = "0.26.0"
        result_payload["task_checksum"] = f"sha256:{'b' * 64}"
        result_payload["verifier_environment_mode"] = "docker"
        result_payload["step_results"] = [{"step_id": 0, "ok": True}]
        result_payload["reward_valid"] = reward is not None
        result_payload["agent_result"]["model_usage"] = {"input_tokens": 1200}

    (trial_dir / "result.json").write_text(json.dumps(result_payload, indent=2), encoding="utf-8")

    if reward is not None:
        verifier_dir = trial_dir / "verifier"
        verifier_dir.mkdir(parents=True, exist_ok=True)
        (verifier_dir / "reward.json").write_text(
            json.dumps({"reward": float(reward)}, indent=2),
            encoding="utf-8",
        )

    if write_trajectory:
        agent_dir = trial_dir / "agent"
        agent_dir.mkdir(parents=True, exist_ok=True)
        traj_path = agent_dir / "trajectory.json"
        if raw_trajectory_text is not None:
            traj_path.write_text(raw_trajectory_text, encoding="utf-8")
        else:
            resolved_steps = (
                [dict(s) for s in steps]
                if steps is not None
                else [
                    make_atif_step(
                        0,
                        source="agent",
                        message="apply fix and verify",
                        prompt_tokens=1000,
                        completion_tokens=200,
                        cached_tokens=200,
                        cost_usd=cost_usd,
                        tool_calls=[
                            {
                                "tool_call_id": f"{trial_id}-call-0",
                                "function_name": "edit_file",
                                "arguments": {"path": "src/app.py"},
                                "extra": {
                                    "is_mutating_edit": True,
                                    "edited_file_path": "src/app.py",
                                    "schema_valid": True,
                                    "probe_drift": False,
                                },
                            },
                            {
                                "tool_call_id": f"{trial_id}-call-1",
                                "function_name": "run_pytest",
                                "arguments": {"target": "tests/"},
                                "extra": {
                                    "is_verify_step": True,
                                    "schema_valid": True,
                                    "probe_drift": False,
                                },
                            },
                        ],
                        observation_results=[
                            {"source_call_id": f"{trial_id}-call-0", "content": "ok"},
                            {"source_call_id": f"{trial_id}-call-1", "content": "1 passed"},
                        ],
                    )
                ]
            )
            traj_payload: dict[str, Any] = {
                "schema_version": "ATIF-v1.8",
                "session_id": session_id or f"sess-{trial_id}",
                "trajectory_id": trajectory_id or f"traj-{trial_id}",
                "agent": {"name": "test-agent", "version": "1.0.0"},
                "steps": resolved_steps,
                "final_metrics": {
                    "total_prompt_tokens": 1200,
                    "total_completion_tokens": 240,
                    "total_cost_usd": cost_usd,
                },
            }
            if subagent_trajectories is not None:
                traj_payload["subagent_trajectories"] = [dict(st) for st in subagent_trajectories]
            traj_path.write_text(json.dumps(traj_payload, indent=2), encoding="utf-8")

    return trial_dir


def _assert_finite_json_tree(value: Any, path: str = "$") -> None:
    """Recursively verify that all numeric values in a JSON tree are finite."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise AssertionError(f"Non-finite number at {path}: {value!r}")
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            _assert_finite_json_tree(v, f"{path}.{k}")
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _assert_finite_json_tree(item, f"{path}[{idx}]")
        return
    raise AssertionError(f"Unsupported JSON value type at {path}: {type(value).__name__}")


def assert_valid_sarif_210(sarif: Mapping[str, Any] | str) -> dict[str, Any]:
    """Validate OASIS SARIF 2.1.0 structure using pure stdlib without calling KeelCI."""
    if isinstance(sarif, str):
        def _reject_const(token: str) -> Any:
            raise AssertionError(f"Non-finite JSON constant in SARIF: {token!r}")

        parsed = json.loads(sarif, parse_constant=_reject_const)
        assert isinstance(parsed, dict), "SARIF root must be a JSON object"
        doc: dict[str, Any] = parsed
    else:
        doc = json.loads(json.dumps(dict(sarif), allow_nan=False))

    _assert_finite_json_tree(doc)
    assert isinstance(doc.get("$schema"), str) and doc["$schema"].strip()
    assert doc.get("version") == "2.1.0"
    runs = doc.get("runs")
    assert isinstance(runs, list) and len(runs) >= 1

    valid_levels = {"error", "warning", "note", "none"}
    for run in runs:
        assert isinstance(run, Mapping)
        driver = run.get("tool", {}).get("driver")
        assert isinstance(driver, Mapping)
        assert driver.get("name") == "KeelCI"
        rules = driver.get("rules", [])
        assert isinstance(rules, list)
        rule_ids: list[str] = []
        for rule in rules:
            assert isinstance(rule, Mapping)
            rid = rule.get("id")
            assert isinstance(rid, str) and rid.strip()
            short_desc = rule.get("shortDescription")
            assert isinstance(short_desc, Mapping) and isinstance(short_desc.get("text"), str)
            rule_ids.append(rid)

        results = run.get("results")
        assert isinstance(results, list)
        for res in results:
            assert isinstance(res, Mapping)
            res_rule_id = res.get("ruleId")
            assert isinstance(res_rule_id, str) and res_rule_id.strip()
            if "ruleIndex" in res:
                r_idx = res["ruleIndex"]
                assert isinstance(r_idx, int) and not isinstance(r_idx, bool)
                assert 0 <= r_idx < len(rule_ids)
                assert rule_ids[r_idx] == res_rule_id
            assert res.get("level") in valid_levels
            msg = res.get("message")
            assert isinstance(msg, Mapping) and isinstance(msg.get("text"), str)
            assert msg["text"].strip()
            locations = res.get("locations")
            if locations is not None:
                assert isinstance(locations, list) and len(locations) >= 1
                for loc in locations:
                    phys = loc["physicalLocation"]
                    uri = phys["artifactLocation"]["uri"]
                    assert isinstance(uri, str) and uri.strip() and "\\" not in uri
                    if "region" in phys and phys["region"] is not None:
                        start_line = phys["region"]["startLine"]
                        assert isinstance(start_line, int) and not isinstance(start_line, bool)
                        assert start_line >= 1
    return doc


@pytest.fixture
def fake_job_controller() -> FakeJobController:
    """Return a clean offline ``FakeJobController``."""
    return FakeJobController()


@pytest.fixture
def fake_capture_hook() -> FakeCaptureHook:
    """Return a clean offline ``FakeCaptureHook``."""
    return FakeCaptureHook()


# ---------------------------------------------------------------------------
# Sprint 3 Additive Offline Helpers (Regrade, Scheduler, NI/Pruner, HTML/SVG)
# ---------------------------------------------------------------------------


_S3_LOCK_AXIS_MAP: dict[str, str] = {
    "M": "MODEL",
    "MODEL": "MODEL",
    "H": "HARNESS",
    "HARNESS": "HARNESS",
    "E": "TOOL_ENV",
    "ENV": "TOOL_ENV",
    "ENVIRONMENT": "TOOL_ENV",
    "TOOL": "TOOL_ENV",
    "TOOLS": "TOOL_ENV",
    "TOOL_ENV": "TOOL_ENV",
    "S": "SCORER",
    "SCORER": "SCORER",
    "VERIFIER": "SCORER",
}

_S3_PHI_AXIS_TOKEN_MAP: dict[str, str] = {
    "M": "M",
    "MODEL": "M",
    "H": "H",
    "HARNESS": "H",
    "E": "E",
    "ENV": "E",
    "ENVIRONMENT": "E",
    "TOOL": "E",
    "TOOLS": "E",
    "TOOL_ENV": "E",
    "S": "S",
    "SCORER": "S",
    "VERIFIER": "S",
}


class FakeRegradeRunner:
    """Offline mock implementing ``RegradeRunnerProtocol`` for $0 scorer-drift tests."""

    def __init__(
        self,
        rewards: Mapping[str, float] | None = None,
        raise_exc: Exception | None = None,
    ) -> None:
        self.rewards: dict[str, float] = (
            {str(k): float(v) for k, v in rewards.items()} if rewards is not None else {}
        )
        self.raise_exc: Exception | None = raise_exc
        self.calls: list[tuple[Path, Path | None]] = []

    def regrade_job(
        self,
        job_dir: Path,
        verifier_override: Path | None = None,
    ) -> dict[str, float]:
        """Record call arguments and return configured rewards or raise ``raise_exc``."""
        self.calls.append((job_dir, verifier_override))
        if self.raise_exc is not None:
            raise self.raise_exc
        return dict(self.rewards)


@pytest.fixture
def fake_regrade_runner() -> FakeRegradeRunner:
    """Return a clean offline ``FakeRegradeRunner``."""
    return FakeRegradeRunner()


class FakeCellRunner:
    """Deterministic counterfactual cell runner tracking exact invocation order."""

    def __init__(
        self,
        outcomes: Mapping[tuple[str, str], float | Mapping[str, Any]] | None = None,
        *,
        default_outcome: float | Mapping[str, Any] = 0.0,
        raise_exc: Exception | None = None,
    ) -> None:
        self.outcomes: dict[tuple[str, str], float | dict[str, Any]] = {
            (str(mask), str(task_id)): (
                dict(val) if isinstance(val, Mapping) else float(val)
            )
            for (mask, task_id), val in (outcomes or {}).items()
        }
        self.default_outcome: float | dict[str, Any] = (
            dict(default_outcome)
            if isinstance(default_outcome, Mapping)
            else float(default_outcome)
        )
        self.raise_exc: Exception | None = raise_exc
        self.call_log: list[tuple[str, str]] = []

    def run_cell(
        self,
        cell_mask: str,
        task_id: str,
    ) -> float | dict[str, Any]:
        """Record ``(cell_mask, task_id)`` and return deterministic cell outcome."""
        self.call_log.append((cell_mask, task_id))
        if self.raise_exc is not None:
            raise self.raise_exc
        val = self.outcomes.get((cell_mask, task_id), self.default_outcome)
        return dict(val) if isinstance(val, Mapping) else float(val)

    def run_cell_task(
        self,
        task_id: str,
        cell: Any,
        *,
        baseline_ref: Path | str | None = None,
        candidate_ref: Path | str | None = None,
    ) -> float | dict[str, Any]:
        """Implement ``CellRunnerProtocol.run_cell_task`` delegating to ``run_cell``."""
        del baseline_ref, candidate_ref
        return self.run_cell(cell.cell_id, task_id)

    def __call__(
        self,
        cell_mask: str,
        task_id: str,
    ) -> float | dict[str, Any]:
        """Allow invoking ``FakeCellRunner`` directly as a callable cell runner."""
        return self.run_cell(cell_mask, task_id)


@pytest.fixture
def fake_cell_runner() -> FakeCellRunner:
    """Return a clean offline ``FakeCellRunner``."""
    return FakeCellRunner()


def write_continuous_harbor_job_dir(
    job_dir: Path,
    task_replicates: Mapping[str, Sequence[float]],
    *,
    cost_usd: float = 0.05,
    tokens: int = 1000,
    harbor_026_extras: bool = True,
) -> Path:
    """Write Harbor 0.26.0 trial dirs ``<task_id>__rep<k>`` with continuous rewards."""
    job_dir.mkdir(parents=True, exist_ok=True)
    for task_id, replicates in task_replicates.items():
        for rep_idx, reward_val in enumerate(replicates):
            dir_name = f"{task_id}__rep{rep_idx}"
            steps = [
                make_atif_step(
                    0,
                    source="agent",
                    message="apply fix and verify",
                    prompt_tokens=tokens,
                    completion_tokens=0,
                    cached_tokens=0,
                    cost_usd=cost_usd,
                )
            ]
            trial_dir = write_harbor_026_trial_dir(
                job_dir,
                dir_name,
                trial_id=f"{job_dir.name}__{dir_name}",
                task_id=task_id,
                replicate_idx=rep_idx,
                reward=float(reward_val),
                cost_usd=cost_usd,
                steps=steps,
                harbor_026_extras=harbor_026_extras,
            )
            result_path = trial_dir / "result.json"
            result_data = json.loads(result_path.read_text(encoding="utf-8"))
            result_data["agent_result"]["n_input_tokens"] = tokens
            result_data["agent_result"]["n_output_tokens"] = 0
            if harbor_026_extras:
                result_data["agent_result"]["model_usage"] = {"input_tokens": tokens}
            result_path.write_text(json.dumps(result_data, indent=2), encoding="utf-8")

            traj_path = trial_dir / "agent" / "trajectory.json"
            traj_data = json.loads(traj_path.read_text(encoding="utf-8"))
            traj_data["final_metrics"] = {
                "total_prompt_tokens": tokens,
                "total_completion_tokens": 0,
                "total_cost_usd": cost_usd,
            }
            traj_path.write_text(json.dumps(traj_data, indent=2), encoding="utf-8")
    return job_dir


def _normalize_s3_lock_axes(axes: Sequence[str]) -> list[str]:
    ordered: list[str] = []
    for raw_axis in axes:
        key = raw_axis.strip().upper()
        if key not in _S3_LOCK_AXIS_MAP:
            raise ValueError(f"Unsupported KeelCI axis: {raw_axis!r}")
        canonical = _S3_LOCK_AXIS_MAP[key]
        if canonical not in ordered:
            ordered.append(canonical)
    return ordered


def write_two_harness_locks(
    tmp_path: Path,
    *,
    changed_axes: Sequence[str] = ("MODEL", "HARNESS"),
) -> tuple[Path, Path]:
    """Create two sealed ``harness.lock.yaml`` files differing on ``changed_axes``."""
    from keelci.manifest.lockfile import build_lock_from_harbor, diff_locks, save_lock

    normalized = _normalize_s3_lock_axes(changed_axes)
    changed_set = set(normalized)

    base_ws = write_harbor_workspace(
        tmp_path / "baseline_ws",
        model_name="ollama/qwen2.5-coder:32b",
        prompt_text="Always verify repository state and run tests.\n",
        cpus=4.0,
        verifier_body="assert True\n",
    )
    cand_ws = write_harbor_workspace(
        tmp_path / "candidate_ws",
        model_name=(
            "anthropic/claude-sonnet-4-20250514"
            if "MODEL" in changed_set
            else "ollama/qwen2.5-coder:32b"
        ),
        prompt_text=(
            "Always verify repository state, run tests, and check invariants.\n"
            if "HARNESS" in changed_set
            else "Always verify repository state and run tests.\n"
        ),
        cpus=8.0 if "TOOL_ENV" in changed_set else 4.0,
        verifier_body="assert 1 == 1\n" if "SCORER" in changed_set else "assert True\n",
    )

    base_lock = build_lock_from_harbor(
        task_toml_path=base_ws["task_toml"],
        job_config_path=base_ws["job_config"],
        prompts_path=base_ws["prompts"],
        tools_json_path=base_ws["tools_json"],
        verifier_path=base_ws["tests_dir"],
    )
    cand_lock = build_lock_from_harbor(
        task_toml_path=cand_ws["task_toml"],
        job_config_path=cand_ws["job_config"],
        prompts_path=cand_ws["prompts"],
        tools_json_path=cand_ws["tools_json"],
        verifier_path=cand_ws["tests_dir"],
    )

    diff = diff_locks(base_lock, cand_lock)
    assert set(diff.changed_axes) == changed_set, (
        f"Expected changed_axes {sorted(changed_set)!r}, got {diff.changed_axes!r}"
    )

    base_path = tmp_path / "baseline.lock.yaml"
    cand_path = tmp_path / "candidate.lock.yaml"
    save_lock(base_lock, base_path)
    save_lock(cand_lock, cand_path)
    return base_path, cand_path


def _normalize_phi_axis_token(token: str) -> str:
    cleaned = token.strip().strip("\"'{}()[]").strip().upper()
    return _S3_PHI_AXIS_TOKEN_MAP.get(cleaned, cleaned)


def _parse_phi_key(raw_key: str) -> frozenset[str]:
    import re

    stripped = raw_key.strip()
    wrapper_match = re.match(r"^(?:frozen)?set\s*\((.*)\)$", stripped, re.IGNORECASE)
    if wrapper_match is not None:
        stripped = wrapper_match.group(1).strip()

    while (
        len(stripped) >= 2
        and (
            (stripped[0] == "{" and stripped[-1] == "}")
            or (stripped[0] == "(" and stripped[-1] == ")")
            or (stripped[0] == "[" and stripped[-1] == "]")
        )
    ):
        stripped = stripped[1:-1].strip()

    parts = [
        p
        for p in re.split(
            r"\s*(?:,|\u00d7|\*|\+|&|\||:|/|-|_x_|_X_|\s+x\s+|\s+)\s*",
            stripped,
        )
        if p.strip()
    ]
    tokens: set[str] = set()
    for part in parts:
        cleaned = part.strip().strip("\"'{}()[]").strip().upper()
        if cleaned in _S3_PHI_AXIS_TOKEN_MAP:
            tokens.add(_S3_PHI_AXIS_TOKEN_MAP[cleaned])
        elif "_" in cleaned:
            subparts = [sp for sp in cleaned.split("_") if sp]
            if subparts and all(sp in _S3_PHI_AXIS_TOKEN_MAP for sp in subparts):
                tokens.update(_S3_PHI_AXIS_TOKEN_MAP[sp] for sp in subparts)
            else:
                tokens.add(cleaned)
        elif cleaned:
            tokens.add(cleaned)
    return frozenset(tokens)


def lookup_phi(phi_map: Mapping[Any, float], target_axes: set[str] | frozenset[str]) -> float:
    """Look up Shapley-Taylor value in ``phi_map`` regardless of subset key formatting."""
    target_norm = frozenset(_normalize_phi_axis_token(ax) for ax in target_axes if ax.strip())
    if not target_norm:
        raise ValueError("target_axes must contain at least one non-empty axis identifier")

    for raw_key, value in phi_map.items():
        if isinstance(raw_key, set | frozenset | tuple | list):
            parsed = frozenset(
                _normalize_phi_axis_token(str(ax)) for ax in raw_key if str(ax).strip()
            )
        else:
            parsed = _parse_phi_key(str(raw_key))
        if parsed == target_norm:
            return float(value)

    raise KeyError(
        f"Subset {sorted(target_norm)!r} not found in phi_map keys {list(phi_map)!r}"
    )


def assert_valid_static_html_dashboard(
    html_text: str,
    *,
    require_cancelled_zone: bool = False,
    require_blame: bool = False,
    require_prune: bool = False,
) -> None:
    """Validate single-file offline HTML/SVG dashboard structure, security, and panels."""
    import re

    assert isinstance(html_text, str) and html_text.strip(), "HTML output must be non-empty"
    lower = html_text.lower()

    assert "<!doctype html>" in lower, "Missing <!DOCTYPE html> declaration"
    assert "<html" in lower and "</html>" in lower, "Missing <html>...</html> envelope"
    assert "<svg" in lower and "</svg>" in lower, "Missing inline <svg> visualization"
    assert re.search(r"<(?:path|polyline|rect|circle|line)\b", html_text, re.IGNORECASE), (
        "Inline <svg> must contain real geometric primitives "
        "(<path>, <polyline>, <rect>, <circle>, <line>)"
    )

    assert not re.search(r"<script\b[^>]*\bsrc\s*=", html_text, re.IGNORECASE), (
        "External <script src=...> is forbidden in static HTML dashboard"
    )
    assert not re.search(r"<link\b[^>]*\bhref\s*=", html_text, re.IGNORECASE), (
        "External <link href=...> is forbidden in static HTML dashboard"
    )
    assert not re.search(r"@import\b", html_text, re.IGNORECASE), (
        "CSS @import is forbidden in static HTML dashboard"
    )

    for block in re.findall(
        r"<(?:script|style)\b[^>]*>(.*?)</(?:script|style)>",
        html_text,
        flags=re.IGNORECASE | re.DOTALL,
    ):
        assert "http://" not in block.lower() and "https://" not in block.lower(), (
            "External URL found inside inline <script>/<style> block"
        )

    for cdn_host in (
        "cdn.jsdelivr",
        "unpkg.com",
        "cdnjs.",
        "fonts.googleapis",
        "fonts.gstatic",
    ):
        assert cdn_host not in lower, f"Forbidden CDN reference {cdn_host!r} found in HTML"

    assert not re.search(r"<script\b", html_text, re.IGNORECASE), (
        "Any <script> tag is forbidden in zero-JS static HTML dashboard"
    )
    assert not re.search(r"<iframe\b", html_text, re.IGNORECASE), (
        "Any <iframe> tag is forbidden in static HTML dashboard"
    )
    assert not re.search(r"<[^>]+[\s/]+on[a-z]+\s*=", html_text, re.IGNORECASE), (
        "Inline event-handler attributes (onerror=, onload=, onclick=, etc.) are forbidden"
    )
    assert not re.search(
        r"\b(?:href|src)\s*=\s*['\"]?\s*javascript:", html_text, re.IGNORECASE
    ), "javascript: URIs are forbidden in static HTML dashboard"

    assert any(
        tok in lower for tok in ("ons", "wealth", "e-process", "e-value", "e_dual")
    ), "Missing ONS wealth curve section"

    if require_cancelled_zone:
        assert any(
            tok in lower for tok in ("cancel", "early stop", "early-stop", "stopped")
        ), "Missing shaded cancelled zone indicator on ONS wealth curve"

    assert "axis" in lower or "axes" in lower, "Missing 6-axis health cards section"
    axis_hits = sum(
        1
        for group in (
            ("outcome", "semaplc"),
            ("process", "agentlens"),
            ("tool", "schema"),
            ("context", "thinking"),
            ("cost", "efficiency"),
            ("constraint", "safety"),
        )
        if any(term in lower for term in group)
    )
    assert axis_hits == 6, f"Expected all 6 axis health cards, matched {axis_hits}/6 groups"

    if require_blame:
        assert any(tok in lower for tok in ("blame", "shapley", "waterfall")), (
            "Missing Shapley-Taylor blame waterfall section"
        )
        assert any(tok in lower for tok in ("model", "harness", "phi", "waterfall")), (
            "Missing blame axis breakdown details"
        )

    if require_prune:
        assert "prune" in lower or "pruner" in lower, (
            "Missing Safe Rule Pruner section"
        )
        assert (
            "dev" in lower
            and "val" in lower
            and ("canary" in lower or "holdout" in lower)
        ), "Missing 3-bucket (dev/val/canary) pruner exam breakdown"
        assert any(tok in lower for tok in ("burn", "/ 5", "/5", "budget")), (
            "Missing quarterly holdout burn-down meter"
        )


def make_s3_lock_diff_axes(axes: Sequence[str] = ("MODEL", "HARNESS")) -> dict[str, Any]:
    """Build a valid ``LockDiff``-compatible dict for the requested changed axes."""
    ordered = _normalize_s3_lock_axes(axes)
    return {
        "baseline_lock_sha256": f"sha256:{'a' * 64}",
        "candidate_lock_sha256": f"sha256:{'b' * 64}",
        "changed_axes": ordered,
        "model_changed": "MODEL" in ordered,
        "harness_changed": "HARNESS" in ordered,
        "environment_changed": "TOOL_ENV" in ordered,
        "scorer_drift_detected": "SCORER" in ordered,
        "tool_contract_diffs": [],
        "field_changes": {},
        "recommended_exit_code": 3 if "SCORER" in ordered else 0,
    }


def make_sprint3_gate_payload_kwargs(
    *,
    gate_run_id: str = "gate-s3-001",
    candidate_run_id: str = "cand-s3-001",
    baseline_run_id: str | None = "base-s3-001",
    anchor_run_id: str | None = None,
    exit_code: int = 0,
    stopped_early: bool = False,
    stop_reason: str | None = None,
    evaluated_tasks: int = 20,
    total_tasks: int = 20,
    cancelled_tasks: int = 0,
    final_e_dual: float = 1.25,
    max_e_dual: float = 1.5,
    violated_rule_ids: Sequence[str] = (),
    lock_diff: Mapping[str, Any] | None = None,
    blame: Any | None = None,
    prune: Any | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Return kwargs compatible with ``build_gate_report_payload(...)`` for Sprint 3 tests."""
    kwargs: dict[str, Any] = {
        "gate_run_id": gate_run_id,
        "candidate_run_id": candidate_run_id,
        "baseline_run_id": baseline_run_id,
        "anchor_run_id": anchor_run_id,
        "exit_code": exit_code,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "evaluated_tasks": evaluated_tasks,
        "total_tasks": total_tasks,
        "cancelled_tasks": cancelled_tasks,
        "final_e_dual": final_e_dual,
        "max_e_dual": max_e_dual,
        "violated_rule_ids": list(violated_rule_ids),
        "lock_diff": dict(lock_diff) if lock_diff is not None else None,
    }
    if blame is not None:
        kwargs["blame"] = blame
    if prune is not None:
        kwargs["prune"] = prune
    kwargs.update(extra)
    return kwargs
