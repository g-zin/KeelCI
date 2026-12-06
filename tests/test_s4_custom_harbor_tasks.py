"""Tests for S4-01 custom Harbor v1.4 benchmark tasks and offline $0 runner."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.custom_harbor_tasks import (  # noqa: E402
    CustomSuiteSummary,
    CustomTaskEvalResult,
    list_custom_tasks,
    resolve_bash_executable,
    run_all_custom_tasks_offline,
    run_task_offline,
)

from keelci.core.atif import load_reward_file  # noqa: E402
from keelci.harbor.regrade_bridge import _read_reward_json_strict  # noqa: E402
from keelci.manifest.lockfile import build_lock_from_harbor  # noqa: E402
from keelci.manifest.probe_runner import StdioMCPProbeRunner  # noqa: E402

EXPECTED_SLUGS: tuple[str, ...] = (
    "01_utc_timestamp_parser",
    "02_json_schema_normalizer",
    "03_csv_dedup_aggregator",
    "04_cli_exitcode_router",
    "05_sqlite_migration_guard",
    "06_regex_log_redactor",
    "07_yaml_lock_canonicalizer",
    "08_http_retry_backoff",
    "09_ast_contract_checker",
    "10_compaction_fact_retainer",
)


def test_all_ten_task_slugs_and_required_files_exist() -> None:
    tasks = list_custom_tasks()
    assert tuple(t.name for t in tasks) == EXPECTED_SLUGS

    required_rel = (
        "instruction.md",
        "task.toml",
        "environment/Dockerfile",
        "environment/mcp_sidecar.py",
        "environment/tools.json",
        "environment/tool_probes.yaml",
        "solution/solve.sh",
        "tests/test.sh",
        "tests/verify.py",
    )
    for task_dir in tasks:
        for rel in required_rel:
            assert (task_dir / rel).is_file(), f"Missing {rel} in {task_dir.name}"
        workspace_dir = task_dir / "environment" / "workspace"
        assert workspace_dir.is_dir() and any(workspace_dir.iterdir())


def test_strict_lf_line_endings_in_shell_and_dockerfiles() -> None:
    tasks = list_custom_tasks()
    assert len(tasks) == 10
    for task_dir in tasks:
        dockerfile_text = (task_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
        assert "tmux" in dockerfile_text, (
            f"Dockerfile missing tmux for airgapped agents: {task_dir}"
        )
        assert "asciinema" in dockerfile_text, (
            f"Dockerfile missing asciinema for airgapped agents: {task_dir}"
        )
        for path in [
            *task_dir.rglob("*.sh"),
            *task_dir.rglob("Dockerfile"),
            task_dir / "task.toml",
        ]:
            raw = path.read_bytes()
            assert b"\r\n" not in raw, f"CRLF detected in {path}"
            assert b"\n" in raw


def test_task_toml_v14_schema_fields() -> None:
    for task_dir in list_custom_tasks():
        data = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
        assert data["schema_version"] == "1.4"
        assert "task" in data and data["task"]["name"].endswith(task_dir.name)
        meta = data["metadata"]
        assert meta["base_image"] == "python:3.12-slim"
        env = data["environment"]
        # Omit environment.docker_image so Harbor 0.26.0 builds environment/Dockerfile
        # (which installs /workspace and /opt/mcp/mcp_sidecar.py).
        assert "docker_image" not in env
        assert env["os"] == "linux"
        assert env["network_mode"] == "no-network"
        assert env["allowed_hosts"] == []
        mcp_servers = env["mcp_servers"]
        assert len(mcp_servers) >= 1
        for srv in mcp_servers:
            assert srv["transport"] == "stdio"
            assert srv["command"] == "python3"
            assert srv["args"] == ["/opt/mcp/mcp_sidecar.py"]
        # Store multi-turn compaction metadata under [metadata.steps] so Harbor 0.26.0
        # treats each task as a single-directory task (not multi-dir steps/<name>/).
        assert "steps" not in data
        steps = meta["steps"]
        assert len(steps) >= 3
        assert any(step.get("compaction_checkpoint") is True for step in steps)
        assert data["agent"]["timeout_sec"] == 120
        verifier = data["verifier"]
        assert "kind" not in verifier
        assert verifier["environment_mode"] == "shared"
        assert verifier["timeout_sec"] == 60


@pytest.mark.parametrize("slug", EXPECTED_SLUGS)
def test_build_lock_from_harbor_with_stdio_probes(slug: str) -> None:
    task_dir = next(t for t in list_custom_tasks() if t.name == slug)
    sidecar = task_dir / "environment" / "mcp_sidecar.py"
    runner = StdioMCPProbeRunner([sys.executable, str(sidecar)], timeout_s=10.0)
    lock = build_lock_from_harbor(
        task_toml_path=task_dir / "task.toml",
        tools_json_path=task_dir / "environment" / "tools.json",
        tool_probes_path=task_dir / "environment" / "tool_probes.yaml",
        probe_runner=runner,
    )
    assert lock.lock_sha256.startswith("sha256:")
    assert len(lock.lock_sha256) == 71
    assert lock.environment.harbor_task_schema_version == "1.4"
    assert len(lock.tools) >= 1
    for tool in lock.tools:
        assert tool.contract.golden_probe_sha256 is not None
        assert tool.contract.golden_probe_sha256.startswith("sha256:")
        assert len(tool.contract.golden_probe_sha256) == 71


@pytest.mark.parametrize("slug", EXPECTED_SLUGS)
def test_mcp_sidecar_stdio_jsonrpc_protocol(slug: str) -> None:
    task_dir = next(t for t in list_custom_tasks() if t.name == slug)
    sidecar = task_dir / "environment" / "mcp_sidecar.py"
    tools_json = json.loads((task_dir / "environment" / "tools.json").read_text(encoding="utf-8"))
    qualified_name = tools_json["tools"][0]["name"]
    bare_name = qualified_name.rsplit("/", 1)[-1]

    async def _exercise() -> None:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            str(sidecar),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            requests = [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "pytest", "version": "1.0"},
                    },
                },
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": qualified_name, "arguments": {}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": bare_name, "arguments": {}},
                },
            ]
            payload = "".join(json.dumps(r) + "\n" for r in requests).encode("utf-8")
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(input=payload), timeout=10.0
            )
            assert proc.returncode == 0, stderr_bytes.decode("utf-8", errors="replace")
            lines = [
                json.loads(line)
                for line in stdout_bytes.decode("utf-8").splitlines()
                if line.strip()
            ]
            by_id = {msg["id"]: msg for msg in lines}
            assert by_id[1]["result"]["protocolVersion"] == "2025-06-18"
            listed = by_id[2]["result"]["tools"]
            assert listed[0]["name"] == bare_name
            for call_id in (3, 4):
                res = by_id[call_id]["result"]
                assert res["readOnlyHint"] is True
                assert res["destructiveHint"] is False
                assert res["isError"] is False
                assert isinstance(res["structuredContent"], dict)
                assert res["structuredContent"]["ok"] is True
                assert isinstance(res["content"], list)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    asyncio.run(_exercise())


def test_resolve_bash_never_returns_wsl_or_windowsapps() -> None:
    resolved = resolve_bash_executable()
    if sys.platform.startswith("win"):
        assert resolved is not None
        lowered = resolved.replace("/", "\\").lower()
        assert "\\system32\\bash.exe" not in lowered
        assert "\\windowsapps\\bash.exe" not in lowered


def test_run_all_custom_tasks_offline_oracle_and_nop() -> None:
    summary = run_all_custom_tasks_offline()
    assert isinstance(summary, CustomSuiteSummary)
    assert summary.total_tasks == 10
    assert len(summary.results) == 20
    assert summary.oracle_pass_rate == 1.0
    assert summary.oracle_mean_reward == 1.0
    assert summary.nop_pass_rate == 0.0
    assert summary.nop_mean_reward == 0.0

    for item in summary.results:
        assert isinstance(item, CustomTaskEvalResult)
        assert item.num_steps >= 3
        assert item.lock_sha256.startswith("sha256:")
        assert len(item.lock_sha256) == 71
        assert len(item.mcp_servers) >= 1
        assert item.total_checks >= 5
        if item.mode == "oracle":
            assert item.passed is True
            assert item.reward == 1.0
            assert item.passed_checks == item.total_checks
        else:
            assert item.passed is False
            assert item.reward == 0.0
            assert item.passed_checks == 0


def test_invalid_mode_raises_value_error() -> None:
    task_dir = list_custom_tasks()[0]
    with pytest.raises(ValueError, match="Unsupported evaluation mode"):
        run_task_offline(task_dir, "invalid")  # type: ignore[arg-type]


def test_fractional_partial_credit_reward_and_atif_compatibility(tmp_path: Path) -> None:
    task_dir = next(t for t in list_custom_tasks() if t.name == "04_cli_exitcode_router")
    work_dir = tmp_path / "workspace"
    shutil.copytree(task_dir / "environment" / "workspace", work_dir)
    # Partially fix router.py: handle OK (0) and INCONCLUSIVE (4) and DRIFT_DETECTED (1),
    # leaving CONTRACT_MISMATCH (3), INFRA_ERROR (5), OVERFIT_WARNING (6), unknown (2) broken.
    (work_dir / "router.py").write_text(
        'from __future__ import annotations\n'
        'def route_exit_code(signals: list[str]) -> dict[str, object]:\n'
        '    if not signals or signals == ["OK"]:\n'
        '        return {"exit_code": 0, "primary_signal": "OK", "signals": list(signals)}\n'
        '    if signals == ["OK", "INCONCLUSIVE"]:\n'
        '        return {"exit_code": 4, "primary_signal": "INCONCLUSIVE", '
        '"signals": list(signals)}\n'
        '    return {"exit_code": 1, "primary_signal": "DRIFT_DETECTED", '
        '"signals": list(signals)}\n',
        encoding="utf-8",
    )

    reward_path = tmp_path / "verifier" / "reward.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(task_dir / "tests" / "verify.py"),
            "--workspace",
            str(work_dir),
            "--reward-out",
            str(reward_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    raw = json.loads(reward_path.read_text(encoding="utf-8"))
    assert 0.0 < raw["reward"] < 1.0
    assert raw["passed"] is False
    assert 0 < raw["passed_checks"] < raw["total_checks"]

    atif_reward = load_reward_file(reward_path)
    assert atif_reward.reward == pytest.approx(raw["reward"])
    assert atif_reward.passed is False
    assert atif_reward.metrics["passed_checks"] == float(raw["passed_checks"])
    assert atif_reward.metrics["total_checks"] == float(raw["total_checks"])
    assert _read_reward_json_strict(reward_path) == pytest.approx(raw["reward"])


def test_strict_lf_line_endings_across_all_custom_harbor_task_files() -> None:
    tasks = list_custom_tasks()
    assert len(tasks) == 10
    for task_dir in tasks:
        for path in task_dir.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            raw = path.read_bytes()
            assert b"\r\n" not in raw, f"CRLF detected in {path}"


@pytest.mark.parametrize("slug", EXPECTED_SLUGS)
def test_mcp_sidecar_rejects_malformed_json_invalid_params_and_bad_tool_targets(
    slug: str,
) -> None:
    task_dir = next(t for t in list_custom_tasks() if t.name == slug)
    sidecar = task_dir / "environment" / "mcp_sidecar.py"
    tools_json = json.loads((task_dir / "environment" / "tools.json").read_text(encoding="utf-8"))
    qualified_name = str(tools_json["tools"][0]["name"])
    server_and_tool = qualified_name.removeprefix("mcp://")
    server_name, bare_name = server_and_tool.split("/", 1)
    schema_props = tools_json["tools"][0].get("inputSchema", {}).get("properties", {})
    prop_key = next(iter(schema_props))

    async def _exercise_errors() -> None:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            str(sidecar),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            raw_lines = [
                "{not_json",
                json.dumps(["not_an_object"]),
                json.dumps({"jsonrpc": "2.0", "id": 10}),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 11,
                        "method": "tools/call",
                        "params": ["not_a_dict"],
                    }
                ),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 12,
                        "method": "tools/call",
                        "params": {"name": f"mcp://wrong-server/{bare_name}", "arguments": {}},
                    }
                ),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 13,
                        "method": "tools/call",
                        "params": {"name": server_name, "arguments": {}},
                    }
                ),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 14,
                        "method": "tools/call",
                        "params": {
                            "name": qualified_name,
                            "arguments": {"bogus_extra": 123},
                        },
                    }
                ),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 15,
                        "method": "tools/call",
                        "params": {
                            "name": qualified_name,
                            "arguments": ["not_a_dict"],
                        },
                    }
                ),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 16,
                        "method": "tools/call",
                        "params": {
                            "name": qualified_name,
                            "arguments": {prop_key: 12345},
                        },
                    }
                ),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 17,
                        "method": "tools/call",
                        "params": {
                            "name": qualified_name,
                            "arguments": {prop_key: "valid_value"},
                        },
                    }
                ),
            ]
            payload = ("\n".join(raw_lines) + "\n").encode("utf-8")
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(input=payload), timeout=10.0
            )
            assert proc.returncode == 0, stderr_bytes.decode("utf-8", errors="replace")
            responses = [
                json.loads(line)
                for line in stdout_bytes.decode("utf-8").splitlines()
                if line.strip()
            ]
            assert len(responses) == 10
            assert responses[0]["id"] is None and responses[0]["error"]["code"] == -32700
            assert responses[1]["id"] is None and responses[1]["error"]["code"] == -32600
            by_id = {msg["id"]: msg for msg in responses[2:]}
            assert by_id[10]["error"]["code"] == -32600
            assert by_id[11]["error"]["code"] == -32602
            assert by_id[12]["error"]["code"] == -32601
            assert by_id[13]["error"]["code"] == -32601
            assert by_id[14]["error"]["code"] == -32602
            assert by_id[15]["error"]["code"] == -32602
            assert by_id[16]["error"]["code"] == -32602
            assert by_id[17]["result"]["isError"] is False
            assert by_id[17]["result"]["structuredContent"]["ok"] is True
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    asyncio.run(_exercise_errors())


def test_test_sh_falls_back_on_broken_python3_stub_and_honors_python_bin(
    tmp_path: Path,
) -> None:
    bash_exe = resolve_bash_executable()
    if bash_exe is None:
        pytest.skip("POSIX bash executable not available")

    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir(parents=True, exist_ok=True)
    python_exe_posix = Path(sys.executable).resolve().as_posix()

    stub_python3 = fake_bin / "python3"
    stub_python3.write_bytes(
        b"#!/usr/bin/env bash\n"
        b'echo "Python was not found (Microsoft Store stub)" >&2\n'
        b"exit 49\n"
    )
    stub_python3.chmod(0o755)

    real_python = fake_bin / "python"
    real_python.write_bytes(
        f'#!/usr/bin/env bash\nexec "{python_exe_posix}" "$@"\n'.encode()
    )
    real_python.chmod(0o755)

    base_env = dict(os.environ)
    base_env.pop("PYTHON_BIN", None)
    base_env["MSYS_NO_PATHCONV"] = "1"
    base_env["PYTHONUTF8"] = "1"
    base_env["PATH"] = f"{fake_bin}{os.pathsep}{base_env.get('PATH', '')}"

    for task_dir in list_custom_tasks():
        work_dir = tmp_path / task_dir.name / "workspace"
        shutil.copytree(task_dir / "environment" / "workspace", work_dir)
        reward_path = tmp_path / task_dir.name / "verifier" / "reward.json"
        reward_path.parent.mkdir(parents=True, exist_ok=True)

        env = dict(base_env)
        env["WORK_DIR"] = work_dir.resolve().as_posix()
        env["REWARD_FILE"] = reward_path.resolve().as_posix()

        proc = subprocess.run(
            [bash_exe, (task_dir / "tests" / "test.sh").resolve().as_posix()],
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"{task_dir.name} failed: {proc.stderr or proc.stdout}"
        raw = json.loads(reward_path.read_text(encoding="utf-8"))
        assert raw["reward"] == 0.0
        assert raw["passed"] is False

    # Also confirm explicit PYTHON_BIN overrides PATH lookup even when python3 stub is broken
    first_task = list_custom_tasks()[0]
    work_dir = tmp_path / "explicit_python_bin" / "workspace"
    shutil.copytree(first_task / "environment" / "workspace", work_dir)
    reward_path = tmp_path / "explicit_python_bin" / "verifier" / "reward.json"
    reward_path.parent.mkdir(parents=True, exist_ok=True)

    explicit_env = dict(base_env)
    explicit_env["PYTHON_BIN"] = python_exe_posix
    explicit_env["WORK_DIR"] = work_dir.resolve().as_posix()
    explicit_env["REWARD_FILE"] = reward_path.resolve().as_posix()

    proc = subprocess.run(
        [bash_exe, (first_task / "tests" / "test.sh").resolve().as_posix()],
        cwd=str(work_dir),
        env=explicit_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert json.loads(reward_path.read_text(encoding="utf-8"))["reward"] == 0.0
