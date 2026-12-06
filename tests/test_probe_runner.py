"""Offline tests for ``keelci.manifest.probe_runner``."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from keelci.manifest.lockfile import diff_locks
from keelci.manifest.probe_runner import (
    FixtureProbeRunner,
    ProbeConfigError,
    ProbeExecutionError,
    ProbeInvariantError,
    ProbeRunnerProtocol,
    StdioMCPProbeRunner,
    ToolProbeConfig,
    UnsafeProbeError,
    aggregate_probe_hashes,
    check_probe_invariants,
    execute_tool_probes,
    execute_tool_probes_sync,
    load_tool_probes,
    merge_tool_probes,
    seal_lock_with_probes_sync,
    validate_probe_safety,
)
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
    ToolDriftSeverity,
    compute_golden_probe_hash,
    compute_nl_desc_hash,
    compute_wire_schema_hash,
)
from keelci.protocols import ExitCode


def _make_tool(
    name: str = "mcp://repo/read_item",
    *,
    read_only: bool | None = True,
    destructive: bool | None = False,
    probes: list[ToolProbeSpec] | None = None,
) -> ToolSpec:
    schema = {"type": "object", "properties": {"id": {"type": "string"}}}
    ann = MCPAnnotations(readOnlyHint=read_only, destructiveHint=destructive)
    wire = compute_wire_schema_hash(schema, None, ann)
    nl_sha, nl_txt = compute_nl_desc_hash("Read item safely.")
    return ToolSpec(
        name=name,
        transport="mcp-stdio",
        mcp_annotations=ann,
        contract=ToolContractHashes(wire_schema_sha256=wire, nl_desc_sha256=nl_sha),
        nl_description_snapshot=nl_txt,
        probes=probes or [],
    )


class _SpyProbeRunner:
    def __init__(self, response: Mapping[str, Any] | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self._response = dict(
            response
            or {"isError": False, "structuredContent": {"ok": True, "id": "123", "items": [1]}}
        )

    async def call_tool(
        self,
        tool_spec: ToolSpec,
        probe: ToolProbeSpec,
    ) -> Mapping[str, Any]:
        self.calls.append((tool_spec.name, probe.id))
        return dict(self._response)


def test_runners_satisfy_runtime_checkable_probe_runner_protocol() -> None:
    assert isinstance(FixtureProbeRunner(), ProbeRunnerProtocol)
    assert isinstance(StdioMCPProbeRunner([sys.executable, "-V"]), ProbeRunnerProtocol)
    assert isinstance(_SpyProbeRunner(), ProbeRunnerProtocol)


def test_load_tool_probes_valid_and_error_cases(tmp_path: Path) -> None:
    cfg_path = tmp_path / "tool_probes.yaml"
    cfg_path.write_text(
        """
schema_version: "1.0"
probes:
  mcp://repo/read_item:
    - id: smoke
      mode: read_only_sandbox
      args:
        id: "42"
      volatile_jsonpaths:
        - "$.meta.request_id"
      invariants:
        - "not_error"
        - "$.ok == true"
""",
        encoding="utf-8",
    )
    loaded = load_tool_probes(cfg_path)
    assert isinstance(loaded, ToolProbeConfig)
    assert loaded.schema_version == "1.0"
    assert len(loaded.probes["mcp://repo/read_item"]) == 1
    assert loaded.probes["mcp://repo/read_item"][0].id == "smoke"

    dup_probe_path = tmp_path / "dup.yaml"
    dup_probe_path.write_text(
        """
probes:
  t1:
    - id: p1
    - id: p1
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match=r"Duplicate probe\.id"):
        load_tool_probes(dup_probe_path)

    extra_field = tmp_path / "extra.yaml"
    extra_field.write_text("schema_version: '1.0'\nextra: 1\nprobes: {}\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_tool_probes(extra_field)

    blank_tool = tmp_path / "blank_tool.yaml"
    blank_tool.write_text("probes:\n  '   ':\n    - id: p1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_tool_probes(blank_tool)

    for bad_payload in ("", "# only comment\n", "- list\n", "probes: [unclosed\n"):
        bad_path = tmp_path / "bad.yaml"
        bad_path.write_text(bad_payload, encoding="utf-8")
        with pytest.raises(ProbeConfigError):
            load_tool_probes(bad_path)

    bin_path = tmp_path / "bin.yaml"
    bin_path.write_bytes(b"\xff\xfe\x00\x80")
    with pytest.raises(ProbeConfigError):
        load_tool_probes(bin_path)


def test_merge_tool_probes_sorts_and_rejects_unknown_or_duplicates() -> None:
    tool = _make_tool("t1", probes=[ToolProbeSpec(id="p_existing", mode="fixture_server")])
    cfg = ToolProbeConfig(
        probes={
            "t1": [
                ToolProbeSpec(id="p_z", mode="fixture_server"),
                ToolProbeSpec(id="p_a", mode="fixture_server"),
            ]
        }
    )
    merged = merge_tool_probes([tool], cfg)
    assert [p.id for p in merged[0].probes] == ["p_a", "p_existing", "p_z"]
    assert len(tool.probes) == 1  # original ToolSpec not mutated

    unknown_cfg = ToolProbeConfig(probes={"nonexistent": [ToolProbeSpec(id="p1")]})
    with pytest.raises(ProbeConfigError, match="unknown tool"):
        merge_tool_probes([tool], unknown_cfg)
    allowed = merge_tool_probes([tool], unknown_cfg, allow_unknown_tools=True)
    assert len(allowed) == 1

    dup_cfg = ToolProbeConfig(probes={"t1": [ToolProbeSpec(id="p_existing")]})
    with pytest.raises(ProbeConfigError, match=r"Duplicate probe\.id"):
        merge_tool_probes([tool], dup_cfg)


@pytest.mark.parametrize(
    ("mode", "read_only", "destructive", "should_pass"),
    [
        ("read_only_sandbox", None, None, False),
        ("read_only_sandbox", False, False, False),
        ("read_only_sandbox", True, True, False),
        ("read_only_sandbox", True, None, True),
        ("read_only_sandbox", True, False, True),
        ("fixture_server", False, True, True),
        ("fixture_server", None, True, True),
    ],
)
def test_pre_call_probe_safety_gate_matrix(
    mode: str,
    read_only: bool | None,
    destructive: bool | None,
    should_pass: bool,
) -> None:
    probe = ToolProbeSpec(id="p1", mode=mode)  # type: ignore[arg-type]
    tool = _make_tool("t1", read_only=read_only, destructive=destructive, probes=[probe])
    spy = _SpyProbeRunner()

    if should_pass:
        validate_probe_safety(tool, probe)
        updated, reports = execute_tool_probes_sync([tool], spy)
        assert spy.calls == [("t1", "p1")]
        assert updated[0].contract.golden_probe_sha256 is not None
        assert reports[0].status == "passed"
    else:
        with pytest.raises(UnsafeProbeError):
            validate_probe_safety(tool, probe)
        with pytest.raises(UnsafeProbeError):
            execute_tool_probes_sync([tool], spy)
        assert spy.calls == []


def test_pre_call_safety_gate_blocks_all_calls_if_any_tool_has_unsafe_probe() -> None:
    safe_tool = _make_tool(
        "safe_tool",
        read_only=True,
        destructive=False,
        probes=[ToolProbeSpec(id="p_safe", mode="read_only_sandbox")],
    )
    unsafe_tool = _make_tool(
        "mutating_tool",
        read_only=False,
        destructive=True,
        probes=[ToolProbeSpec(id="p_bad", mode="read_only_sandbox")],
    )
    spy = _SpyProbeRunner()
    with pytest.raises(UnsafeProbeError):
        execute_tool_probes_sync([safe_tool, unsafe_tool], spy)
    assert spy.calls == []


def test_fixture_probe_runner_precedence_callable_and_from_file(tmp_path: Path) -> None:
    tool = _make_tool(
        "calc",
        probes=[
            ToolProbeSpec(id="p1", mode="fixture_server"),
            ToolProbeSpec(id="p2", mode="fixture_server"),
            ToolProbeSpec(id="p3", mode="fixture_server"),
        ],
    )
    runner = FixtureProbeRunner(
        responses={
            ("calc", "p1"): {"isError": False, "structuredContent": {"source": "tuple"}},
            "calc#p2": {"isError": False, "structuredContent": {"source": "hash"}},
            "calc": {"isError": False, "structuredContent": {"source": "tool_default"}},
        }
    )

    async def _run() -> list[Mapping[str, Any]]:
        return [await runner.call_tool(tool, p) for p in tool.probes]

    r1, r2, r3 = asyncio.run(_run())
    assert r1["structuredContent"]["source"] == "tuple"
    assert r2["structuredContent"]["source"] == "hash"
    assert r3["structuredContent"]["source"] == "tool_default"

    async def _async_responder(t: ToolSpec, p: ToolProbeSpec) -> Mapping[str, Any]:
        return {"isError": False, "structuredContent": {"tool": t.name, "probe": p.id}}

    dyn_runner = FixtureProbeRunner(responder=_async_responder)
    dyn_res = asyncio.run(dyn_runner.call_tool(tool, tool.probes[0]))
    assert dyn_res["structuredContent"] == {"tool": "calc", "probe": "p1"}

    empty_runner = FixtureProbeRunner()
    with pytest.raises(ProbeExecutionError, match="No offline fixture"):
        asyncio.run(empty_runner.call_tool(tool, tool.probes[0]))

    fx_json = tmp_path / "fixtures.json"
    fx_json.write_text(
        json.dumps({"calc#p1": {"isError": False, "structuredContent": {"ok": True}}}),
        encoding="utf-8",
    )
    from_json = FixtureProbeRunner.from_file(fx_json)
    assert asyncio.run(from_json.call_tool(tool, tool.probes[0]))["structuredContent"] == {
        "ok": True
    }

    bad_fx = tmp_path / "bad_fx.yaml"
    bad_fx.write_text("calc: 123\n", encoding="utf-8")
    with pytest.raises(ProbeConfigError):
        FixtureProbeRunner.from_file(bad_fx)


def test_single_and_multi_probe_hashing_volatility_and_lock_sealing() -> None:
    volatiles = ["$.meta.request_id", "$[*].ts"]
    probe_single = ToolProbeSpec(
        id="p1",
        mode="read_only_sandbox",
        volatile_jsonpaths=["$.meta.request_id"],
        invariants=["not_error", "$.ok == true"],
    )
    tool_single = _make_tool("t1", read_only=True, destructive=False, probes=[probe_single])

    resp_a = {
        "isError": False,
        "structuredContent": {"ok": True, "meta": {"request_id": "r1"}, "count": 3},
    }
    resp_b = {
        "isError": False,
        "structuredContent": {"ok": True, "meta": {"request_id": "r999"}, "count": 99},
    }
    resp_drifted = {
        "isError": False,
        "structuredContent": {"ok": True, "meta": {"request_id": "r999"}, "count": "99"},
    }

    runner_a = FixtureProbeRunner({"t1": resp_a})
    runner_b = FixtureProbeRunner({"t1": resp_b})
    runner_drifted = FixtureProbeRunner({"t1": resp_drifted})

    sha_c = "sha256:" + "c" * 64
    base_lock = HarnessLock(
        model=ModelSpec(provider="ollama", model_id="qwen"),
        harness=HarnessSpec(name="h1"),
        tools=[tool_single],
        environment=EnvironmentSpec(),
        scorer=ScorerSpec(scorer_sha256=sha_c),
    )

    sealed_a, reports_a = seal_lock_with_probes_sync(base_lock, runner_a)
    sealed_b, _ = seal_lock_with_probes_sync(base_lock, runner_b)
    sealed_drifted, _ = seal_lock_with_probes_sync(base_lock, runner_drifted)

    expected_single = compute_golden_probe_hash(
        resp_a,
        annotations=tool_single.mcp_annotations,
        probe_mode="read_only_sandbox",
        volatile_jsonpaths=["$.meta.request_id"],
    )
    assert sealed_a.tools[0].contract.golden_probe_sha256 == expected_single
    assert sealed_a.tools[0].contract.golden_probe_sha256 == (
        sealed_b.tools[0].contract.golden_probe_sha256
    )
    assert sealed_a.verify_integrity() is True
    assert reports_a[0].records[0].status == "passed"

    drift_diff = diff_locks(sealed_a, sealed_drifted)
    assert drift_diff.recommended_exit_code == ExitCode.CONTRACT_MISMATCH
    assert (
        drift_diff.tool_contract_diffs[0].severity == ToolDriftSeverity.CRITICAL_RETURN_SHAPE_DRIFT
    )

    # Multi-probe aggregation is order-invariant and sensitive to drift in any probe
    p1 = ToolProbeSpec(id="p1", mode="fixture_server", volatile_jsonpaths=volatiles)
    p2 = ToolProbeSpec(id="p2", mode="fixture_server")
    tool_order_1 = _make_tool("multi", read_only=False, probes=[p1, p2])
    tool_order_2 = _make_tool("multi", read_only=False, probes=[p2, p1])

    multi_runner = FixtureProbeRunner(
        {
            "multi#p1": {"isError": False, "structuredContent": [{"ts": 1, "v": 10}]},
            "multi#p2": {"isError": False, "structuredContent": {"status": "ok"}},
        }
    )
    multi_runner_changed = FixtureProbeRunner(
        {
            "multi#p1": {"isError": False, "structuredContent": [{"ts": 1, "v": "10"}]},
            "multi#p2": {"isError": False, "structuredContent": {"status": "ok"}},
        }
    )
    res_1, _ = execute_tool_probes_sync([tool_order_1], multi_runner)
    res_2, _ = execute_tool_probes_sync([tool_order_2], multi_runner)
    res_changed, _ = execute_tool_probes_sync([tool_order_1], multi_runner_changed)
    assert res_1[0].contract.golden_probe_sha256 == res_2[0].contract.golden_probe_sha256
    assert res_1[0].contract.golden_probe_sha256 != res_changed[0].contract.golden_probe_sha256
    assert aggregate_probe_hashes([]) is None


def test_sync_wrappers_work_inside_active_event_loop() -> None:
    tool = _make_tool("t1", probes=[ToolProbeSpec(id="p1", mode="fixture_server")])
    runner = FixtureProbeRunner({"t1": {"isError": False, "structuredContent": {"ok": True}}})

    async def _inside_loop() -> ToolSpec:
        updated, _ = execute_tool_probes_sync([tool], runner)
        return updated[0]

    result = asyncio.run(_inside_loop())
    assert result.contract.golden_probe_sha256 is not None


def test_check_probe_invariants_supported_expressions_and_failures() -> None:
    resp = {
        "isError": False,
        "structuredContent": {
            "ok": True,
            "id": "item-1",
            "count": 3,
            "items": [{"name": "alpha"}, {"name": "beta"}],
            "tags": ["v1", "stable"],
            "message": "server ready",
        },
    }
    check_probe_invariants(
        resp,
        [
            "not_error",
            "isError == false",
            "ok",
            "has_id",
            "len > 0",
            "exists:$.id",
            "has:$.items",
            "len($.items) == 2",
            "len($.items) > 0",
            "$.ok == true",
            "$.count >= 3",
            '$.tags contains "v1"',
            '$.message contains "ready"',
        ],
    )

    # Also parses JSON inside content[] text blocks prior to AST erasure
    content_resp = {
        "isError": False,
        "content": [{"type": "text", "text": '{"ok": true, "id": "abc", "rows": [1, 2]}'}],
    }
    check_probe_invariants(content_resp, ["ok", "has_id", "len($.rows) == 2"])

    # Failures
    with pytest.raises(ProbeInvariantError):
        check_probe_invariants({"isError": True, "structuredContent": {"ok": True}}, ["not_error"])
    with pytest.raises(ProbeInvariantError):
        check_probe_invariants(
            {"isError": False, "structuredContent": {"count": 1}}, ["$.count == true"]
        )
    with pytest.raises(ProbeInvariantError):
        check_probe_invariants({"isError": False, "structuredContent": {"id": None}}, ["has_id"])
    with pytest.raises(ProbeInvariantError):
        check_probe_invariants(resp, ["len($.items) > 5"])
    with pytest.raises(ProbeInvariantError):
        check_probe_invariants(resp, ['$.tags contains "v2"'])

    # Adversarial / unsupported expressions must fail closed without eval()
    for bad_expr in ("", "__import__('os').system('echo pwned')", "1 + 1 == 2", "lambda x: True"):
        with pytest.raises(ProbeInvariantError):
            check_probe_invariants(resp, [bad_expr])


def test_stdio_mcp_probe_runner_offline_subprocess_and_safety() -> None:
    server_script = (
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    line = line.strip()\n"
        "    if not line:\n"
        "        continue\n"
        "    msg = json.loads(line)\n"
        "    mid = msg.get('id')\n"
        "    method = msg.get('method')\n"
        "    if method == 'initialize':\n"
        "        init_res = {'protocolVersion': '2025-06-18'}\n"
        "        resp = {'jsonrpc': '2.0', 'id': mid, 'result': init_res}\n"
        "        print(json.dumps(resp), flush=True)\n"
        "    elif method == 'tools/call':\n"
        "        args = msg.get('params', {}).get('arguments', {})\n"
        "        payload = {'echo': args.get('q', ''), 'ok': True}\n"
        "        res = {'isError': False, 'structuredContent': payload}\n"
        "        resp = {'jsonrpc': '2.0', 'id': mid, 'result': res}\n"
        "        print(json.dumps(resp), flush=True)\n"
    )
    tool = _make_tool(
        "stdio_search",
        read_only=True,
        destructive=False,
        probes=[
            ToolProbeSpec(
                id="p_stdio",
                mode="read_only_sandbox",
                args={"q": "keelci"},
                invariants=["not_error", "$.ok == true", '$.echo == "keelci"'],
            )
        ],
    )
    stdio_runner = StdioMCPProbeRunner([sys.executable, "-c", server_script], timeout_s=5.0)
    updated, reports = execute_tool_probes_sync([tool], stdio_runner)
    assert reports[0].status == "passed"
    assert updated[0].contract.golden_probe_sha256 is not None

    # Direct unsafe call on StdioMCPProbeRunner refuses before spawning
    unsafe_tool = _make_tool("mutator", read_only=False, destructive=True)
    with pytest.raises(UnsafeProbeError):
        asyncio.run(
            stdio_runner.call_tool(
                unsafe_tool, ToolProbeSpec(id="bad", mode="read_only_sandbox")
            )
        )

    # Timeout raises ProbeExecutionError and cleans up child process
    slow_runner = StdioMCPProbeRunner(
        [sys.executable, "-c", "import time; time.sleep(5)"], timeout_s=0.1
    )
    with pytest.raises(ProbeExecutionError, match="timed out"):
        asyncio.run(slow_runner.call_tool(tool, tool.probes[0]))


def test_execute_tool_probes_validate_all_only_skips_call_tool() -> None:
    tool = _make_tool("t1", probes=[ToolProbeSpec(id="p1", mode="read_only_sandbox")])
    spy = _SpyProbeRunner()
    updated, reports = asyncio.run(execute_tool_probes([tool], spy, validate_all_only=True))
    assert spy.calls == []
    assert reports[0].status == "validated_only"
    assert reports[0].records[0].status == "skipped"
    assert updated[0].contract.golden_probe_sha256 is None


def test_stdio_mcp_probe_runner_stream_limit_value_error_maps_to_probe_execution_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = _make_tool("t1", probes=[ToolProbeSpec(id="p1", mode="read_only_sandbox")])

    async def _raise_limit_err(_self: asyncio.StreamReader) -> bytes:
        raise ValueError("Separator is found, but chunk is longer than limit")

    monkeypatch.setattr(asyncio.StreamReader, "readline", _raise_limit_err)
    runner = StdioMCPProbeRunner(
        [sys.executable, "-c", "import time; time.sleep(0.2)"],
        timeout_s=2.0,
    )
    with pytest.raises(ProbeExecutionError, match="Stdio MCP stream error"):
        asyncio.run(runner.call_tool(tool, tool.probes[0]))


@pytest.mark.parametrize("wait_raises_on_cleanup", [False, True])
def test_stdio_mcp_probe_runner_ignores_process_lookup_error_on_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    wait_raises_on_cleanup: bool,
) -> None:
    tool = _make_tool("t1", probes=[ToolProbeSpec(id="p1", mode="read_only_sandbox")])

    class _FakeStdout:
        def __init__(self) -> None:
            self._queue: asyncio.Queue[bytes] = asyncio.Queue()

        def push_json(self, payload: dict[str, Any]) -> None:
            self._queue.put_nowait((json.dumps(payload) + "\n").encode("utf-8"))

        async def readline(self) -> bytes:
            return await self._queue.get()

    class _FakeStderr:
        async def read(self) -> bytes:
            return b""

    class _FakeStdin:
        def __init__(self, stdout: _FakeStdout) -> None:
            self._stdout = stdout
            self._closed = False

        def is_closing(self) -> bool:
            return self._closed

        def close(self) -> None:
            self._closed = True

        def write(self, data: bytes) -> None:
            msg = json.loads(data.decode("utf-8"))
            method = msg.get("method")
            if method == "initialize":
                self._stdout.push_json(
                    {
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "result": {"protocolVersion": "2025-06-18"},
                    }
                )
            elif method == "tools/call":
                self._stdout.push_json(
                    {
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "result": {"isError": False, "structuredContent": {"ok": True}},
                    }
                )

        async def drain(self) -> None:
            return None

    class _RaceProc:
        def __init__(self) -> None:
            self.stdout = _FakeStdout()
            self.stderr = _FakeStderr()
            self.stdin = _FakeStdin(self.stdout)
            self.returncode: int | None = None
            self.wait_calls = 0
            self.kill_calls = 0

        async def wait(self) -> int:
            self.wait_calls += 1
            if self.wait_calls == 1:
                await asyncio.sleep(5.0)
                return 0
            if wait_raises_on_cleanup:
                raise ProcessLookupError("process already exited")
            self.returncode = 0
            return 0

        def kill(self) -> None:
            self.kill_calls += 1
            raise ProcessLookupError("process already exited")

    race_proc = _RaceProc()

    async def _fake_create_subprocess_exec(*_args: Any, **_kwargs: Any) -> _RaceProc:
        return race_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_create_subprocess_exec)
    runner = StdioMCPProbeRunner(["fake-mcp"], timeout_s=2.0)
    result = asyncio.run(runner.call_tool(tool, tool.probes[0]))
    assert result == {"isError": False, "structuredContent": {"ok": True}}
    assert race_proc.kill_calls == 1
    assert race_proc.wait_calls == 2
    assert race_proc.stdin.is_closing() is True
