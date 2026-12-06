"""Live read-only & offline-fixture tool probe runner for ``golden_probe_sha256`` sealing."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import inspect
import json
import math
import os
import re
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import yaml
from pydantic import Field, model_validator

from keelci.manifest.canonical import sha256_canonical
from keelci.manifest.schema import (
    SHA256_PATTERN,
    HarnessLock,
    StrictModel,
    ToolProbeSpec,
    ToolSpec,
)
from keelci.manifest.tool_contract import UnsafeProbeError, compute_golden_probe_hash
from keelci.protocols import KeelCIError

_HAS_SHORT_RE = re.compile(r"^has_([A-Za-z0-9_.\-]+)$")
_LEN_SHORT_RE = re.compile(r"^len\s*(==|!=|>=|<=|>|<)\s*(-?\d+)$")
_LEN_PATH_RE = re.compile(r"^len\(\s*([^)]+?)\s*\)\s*(==|!=|>=|<=|>|<)\s*(-?\d+)$")
_CONTAINS_RE = re.compile(
    r"^(isError|\$(?:\.[^\s=!<>&\"'\[\]]+|\[[^\]]+\])*)\s+contains\s+(.+)$"
)
_COMPARE_RE = re.compile(
    r"^(isError|\$(?:\.[^\s=!<>&\"'\[\]]+|\[[^\]]+\])*)\s*(==|!=|>=|<=|>|<)\s*(.+)$"
)
_SHA256_RE = re.compile(SHA256_PATTERN)
_STDIO_STREAM_LIMIT = 16 * 1024 * 1024


class ProbeConfigError(KeelCIError, ValueError):
    """Raised when ``tool_probes.yaml`` or fixture files are invalid or reference unknown tools."""


class ProbeExecutionError(KeelCIError, ValueError):
    """Raised when a probe transport fails, times out, or lacks a fixture response."""


class ProbeInvariantError(KeelCIError, ValueError):
    """Raised when a probe invariant assertion fails or uses unsupported/invalid syntax."""


class ToolProbeConfig(StrictModel):
    """Top-level ``tool_probes.yaml`` configuration mapping tool names to probe specs."""

    schema_version: Literal["1.0"] = "1.0"
    probes: dict[str, list[ToolProbeSpec]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_probe_config(self) -> ToolProbeConfig:
        for tool_name, probe_list in self.probes.items():
            if not tool_name.strip():
                raise ValueError("ToolProbeConfig tool name keys must be non-empty strings")
            seen_ids: set[str] = set()
            for probe in probe_list:
                if not probe.id.strip():
                    raise ValueError(
                        f"ToolProbeConfig for tool {tool_name!r} contains a blank probe.id"
                    )
                if probe.id in seen_ids:
                    raise ValueError(
                        f"Duplicate probe.id {probe.id!r} for tool {tool_name!r} in ToolProbeConfig"
                    )
                seen_ids.add(probe.id)
        return self


@runtime_checkable
class ProbeRunnerProtocol(Protocol):
    """Protocol for executing read-only sandbox or isolated fixture tool probes."""

    async def call_tool(
        self,
        tool_spec: ToolSpec,
        probe: ToolProbeSpec,
    ) -> Mapping[str, Any]:
        """Invoke ``tool_spec`` with ``probe.args`` and return an MCP-shaped response mapping."""
        ...


class ProbeExecutionRecord(StrictModel):
    """Structured execution record for a single golden probe run."""

    tool_name: str
    probe_id: str
    mode: Literal["read_only_sandbox", "fixture_server"]
    golden_probe_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    status: Literal["passed", "blocked_unsafe", "failed", "skipped"]
    invariants_checked: list[str] = Field(default_factory=list)
    detail: str = ""


class ToolProbeReport(StrictModel):
    """Per-tool summary report emitted by ``execute_tool_probes``."""

    tool_name: str
    golden_probe_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    status: Literal["passed", "blocked_unsafe", "failed", "no_probes", "validated_only"]
    records: list[ProbeExecutionRecord] = Field(default_factory=list)


def validate_probe_safety(tool_spec: ToolSpec, probe: ToolProbeSpec) -> None:
    """Enforce the pre-call safety invariant BEFORE invoking any ``ProbeRunnerProtocol``.

    Live probes are permitted ONLY when ``probe.mode == "fixture_server"`` OR
    ``(tool_spec.mcp_annotations.readOnlyHint is True and
    tool_spec.mcp_annotations.destructiveHint is not True)``.
    """
    if probe.mode == "fixture_server":
        return
    annotations = tool_spec.mcp_annotations
    if annotations.readOnlyHint is not True:
        raise UnsafeProbeError(
            f"Refusing live golden probe {probe.id!r} on tool {tool_spec.name!r} without "
            "MCP annotations.readOnlyHint=True "
            "(use mode='fixture_server' against an isolated local fixture instead)."
        )
    if annotations.destructiveHint is True:
        raise UnsafeProbeError(
            f"Refusing live golden probe {probe.id!r} on tool {tool_spec.name!r} with "
            "MCP annotations.destructiveHint=True."
        )


def load_tool_probes(path: Path) -> ToolProbeConfig:
    """Load and strictly validate a ``tool_probes.yaml`` file."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ProbeConfigError(f"Invalid UTF-8 in tool probes file {path}: {exc}") from exc

    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ProbeConfigError(f"Invalid YAML in tool probes file {path}: {exc}") from exc

    if not isinstance(raw, dict):
        kind = "empty" if raw is None else type(raw).__name__
        raise ProbeConfigError(
            f"Tool probes file {path} must contain a YAML mapping, got {kind}"
        )

    return ToolProbeConfig.model_validate(raw)


def merge_tool_probes(
    tools: Sequence[ToolSpec],
    config: ToolProbeConfig,
    *,
    allow_unknown_tools: bool = False,
) -> list[ToolSpec]:
    """Attach/merge configured probes onto matching ``ToolSpec`` instances deterministically."""
    seen_tools: set[str] = set()
    for tool in tools:
        if tool.name in seen_tools:
            raise ProbeConfigError(f"Duplicate tool.name {tool.name!r} in tool list")
        seen_tools.add(tool.name)

    if not allow_unknown_tools:
        for configured_name in config.probes:
            if configured_name not in seen_tools:
                raise ProbeConfigError(
                    f"ToolProbeConfig references unknown tool {configured_name!r}"
                )

    merged: list[ToolSpec] = []
    for tool in tools:
        extra_probes = config.probes.get(tool.name, [])
        if not extra_probes:
            merged.append(tool)
            continue

        combined = [*tool.probes, *extra_probes]
        seen_probe_ids: set[str] = set()
        for probe in combined:
            if probe.id in seen_probe_ids:
                raise ProbeConfigError(
                    f"Duplicate probe.id {probe.id!r} when merging probes onto tool {tool.name!r}"
                )
            seen_probe_ids.add(probe.id)

        sorted_probes = sorted(combined, key=lambda p: p.id)
        merged.append(tool.model_copy(update={"probes": sorted_probes}))
    return merged


class FixtureProbeRunner:
    """100% offline ``ProbeRunnerProtocol`` backed by static response maps or callables."""

    def __init__(
        self,
        responses: Mapping[str | tuple[str, str], Mapping[str, Any]] | None = None,
        *,
        responder: (
            Callable[
                [ToolSpec, ToolProbeSpec],
                Mapping[str, Any] | Awaitable[Mapping[str, Any]],
            ]
            | None
        ) = None,
    ) -> None:
        self._responses: dict[str | tuple[str, str], dict[str, Any]] = {}
        if responses is not None:
            for key, value in responses.items():
                if not isinstance(value, Mapping):
                    raise ProbeConfigError(
                        f"Fixture response for {key!r} must be a mapping, "
                        f"got {type(value).__name__}"
                    )
                self._responses[key] = dict(value)
        self._responder = responder

    @classmethod
    def from_file(cls, path: Path) -> FixtureProbeRunner:
        """Load an offline JSON or YAML fixture map keyed by ``tool_name`` or ``tool#probe``."""
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ProbeConfigError(f"Invalid UTF-8 in probe fixture file {path}: {exc}") from exc

        if path.suffix.lower() == ".json":
            try:
                raw = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ProbeConfigError(f"Invalid JSON in probe fixture file {path}: {exc}") from exc
        else:
            try:
                raw = yaml.safe_load(text)
            except yaml.YAMLError as exc:
                raise ProbeConfigError(f"Invalid YAML in probe fixture file {path}: {exc}") from exc

        if not isinstance(raw, dict):
            kind = "empty" if raw is None else type(raw).__name__
            raise ProbeConfigError(
                f"Probe fixture file {path} must contain a mapping, got {kind}"
            )

        responses: dict[str | tuple[str, str], Mapping[str, Any]] = {}
        for key, value in raw.items():
            if not isinstance(key, str) or not key.strip():
                raise ProbeConfigError(
                    f"Probe fixture file {path} keys must be non-empty strings, got {key!r}"
                )
            if not isinstance(value, Mapping):
                raise ProbeConfigError(
                    f"Probe fixture {path}[{key!r}] must be a mapping, got {type(value).__name__}"
                )
            responses[key] = dict(value)
        return cls(responses=responses)

    async def call_tool(
        self,
        tool_spec: ToolSpec,
        probe: ToolProbeSpec,
    ) -> Mapping[str, Any]:
        """Return a fixture MCP response for ``(tool_spec.name, probe.id)``."""
        for key in (
            (tool_spec.name, probe.id),
            f"{tool_spec.name}#{probe.id}",
            tool_spec.name,
        ):
            if key in self._responses:
                return dict(self._responses[key])

        if self._responder is not None:
            result = self._responder(tool_spec, probe)
            if inspect.isawaitable(result):
                result = await result
            if not isinstance(result, Mapping):
                raise ProbeExecutionError(
                    f"Fixture responder for {tool_spec.name!r}/{probe.id!r} returned "
                    f"{type(result).__name__}, expected Mapping"
                )
            return dict(result)

        raise ProbeExecutionError(
            f"No offline fixture response registered for tool {tool_spec.name!r} "
            f"(probe {probe.id!r})"
        )


class StdioMCPProbeRunner:
    """Pure-stdlib JSON-RPC 2.0 stdio transport implementing ``ProbeRunnerProtocol``."""

    def __init__(
        self,
        command: Sequence[str] | Mapping[str, Sequence[str]],
        *,
        timeout_s: float = 10.0,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if isinstance(command, (str, bytes)):
            raise ProbeConfigError(
                "StdioMCPProbeRunner command must be an argv sequence or mapping"
            )
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ProbeConfigError(
                f"StdioMCPProbeRunner timeout_s must be a finite number > 0, got {timeout_s!r}"
            )

        self._default_cmd: list[str] | None = None
        self._cmd_map: dict[str, list[str]] = {}
        if isinstance(command, Mapping):
            for tool_name, argv in command.items():
                if isinstance(argv, (str, bytes)) or not argv:
                    raise ProbeConfigError(
                        f"StdioMCPProbeRunner argv for tool {tool_name!r} must be a non-empty list"
                    )
                self._cmd_map[str(tool_name)] = [str(part) for part in argv]
        else:
            argv_list = [str(part) for part in command]
            if not argv_list:
                raise ProbeConfigError("StdioMCPProbeRunner command sequence must be non-empty")
            self._default_cmd = argv_list

        self._timeout_s = timeout_s
        self._cwd = cwd
        self._env = dict(env) if env is not None else None

    def _resolve_command(self, tool_name: str) -> list[str]:
        if tool_name in self._cmd_map:
            return self._cmd_map[tool_name]
        if self._default_cmd is not None:
            return self._default_cmd
        raise ProbeExecutionError(f"No stdio command configured for tool {tool_name!r}")

    async def call_tool(
        self,
        tool_spec: ToolSpec,
        probe: ToolProbeSpec,
    ) -> Mapping[str, Any]:
        """Spawn a local stdio MCP server, run ``initialize`` + ``tools/call``, and clean up."""
        validate_probe_safety(tool_spec, probe)
        cmd = self._resolve_command(tool_spec.name)
        proc_env: dict[str, str] | None = None
        if self._env is not None:
            proc_env = dict(os.environ)
            proc_env.update(self._env)

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=_STDIO_STREAM_LIMIT,
                cwd=str(self._cwd) if self._cwd is not None else None,
                env=proc_env,
            )
        except OSError as exc:
            raise ProbeExecutionError(
                f"Failed to start stdio MCP server for {tool_spec.name!r}: {exc}"
            ) from exc

        async def _exchange() -> Mapping[str, Any]:
            assert proc.stdin is not None and proc.stdout is not None

            async def _send(payload: dict[str, Any]) -> None:
                line = json.dumps(payload, separators=(",", ":")) + "\n"
                proc.stdin.write(line.encode("utf-8"))  # type: ignore[union-attr]
                await proc.stdin.drain()  # type: ignore[union-attr]

            async def _recv_for_id(expected_id: int) -> dict[str, Any]:
                while True:
                    raw_line = await proc.stdout.readline()  # type: ignore[union-attr]
                    if not raw_line:
                        stderr_bytes = (
                            await proc.stderr.read() if proc.stderr is not None else b""
                        )
                        stderr_txt = stderr_bytes.decode("utf-8", errors="replace").strip()
                        raise ProbeExecutionError(
                            f"Stdio MCP server exited before responding to id={expected_id}"
                            + (f": {stderr_txt}" if stderr_txt else "")
                        )
                    decoded = raw_line.decode("utf-8", errors="replace").strip()
                    if not decoded:
                        continue
                    try:
                        msg = json.loads(decoded)
                    except json.JSONDecodeError as exc:
                        raise ProbeExecutionError(
                            f"Invalid JSON-RPC line from stdio MCP server: {exc}"
                        ) from exc
                    if not isinstance(msg, dict):
                        raise ProbeExecutionError(
                            f"Expected JSON-RPC object from stdio server, got {type(msg).__name__}"
                        )
                    msg_id = msg.get("id")
                    if not isinstance(msg_id, bool) and msg_id == expected_id:
                        return msg

            await _send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "keelci", "version": "0.1.0"},
                    },
                }
            )
            init_resp = await _recv_for_id(1)
            if "error" in init_resp:
                raise ProbeExecutionError(
                    f"MCP initialize failed for {tool_spec.name!r}: {init_resp['error']}"
                )

            await _send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            await _send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": tool_spec.name, "arguments": dict(probe.args)},
                }
            )
            call_resp = await _recv_for_id(2)
            if "error" in call_resp:
                raise ProbeExecutionError(
                    f"MCP tools/call failed for {tool_spec.name!r}: {call_resp['error']}"
                )
            result = call_resp.get("result")
            if not isinstance(result, Mapping):
                raise ProbeExecutionError(
                    f"MCP tools/call result for {tool_spec.name!r} must be a mapping, "
                    f"got {type(result).__name__}"
                )
            return dict(result)

        try:
            return await asyncio.wait_for(_exchange(), timeout=self._timeout_s)
        except ProbeExecutionError:
            raise
        except TimeoutError as exc:
            raise ProbeExecutionError(
                f"Stdio MCP probe {probe.id!r} for {tool_spec.name!r} timed out "
                f"after {self._timeout_s}s"
            ) from exc
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            raise ProbeExecutionError(
                f"Stdio MCP I/O failure for {tool_spec.name!r}: {exc}"
            ) from exc
        except (ValueError, asyncio.LimitOverrunError) as exc:
            raise ProbeExecutionError(
                f"Stdio MCP stream error for {tool_spec.name!r}: {exc}"
            ) from exc
        finally:
            if proc.stdin is not None and not proc.stdin.is_closing():
                proc.stdin.close()
            if proc.returncode is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
                except TimeoutError:
                    if proc.returncode is None:
                        with contextlib.suppress(ProcessLookupError):
                            proc.kill()
                    with contextlib.suppress(ProcessLookupError):
                        await proc.wait()
                except BaseException:
                    if proc.returncode is None:
                        with contextlib.suppress(ProcessLookupError):
                            proc.kill()
                    with contextlib.suppress(BaseException):
                        await asyncio.wait_for(proc.wait(), timeout=0.5)
                    raise


class _WildcardToken:
    pass


_WILDCARD = _WildcardToken()


def _extract_invariant_payload(response: Mapping[str, Any]) -> Any:
    """Extract the un-erased payload from an MCP response for deterministic invariant checks."""
    if "structuredContent" in response and response["structuredContent"] is not None:
        return response["structuredContent"]

    content = response.get("content")
    if isinstance(content, list):
        if (
            len(content) == 1
            and isinstance(content[0], Mapping)
            and content[0].get("type") == "text"
        ):
            raw_text = str(content[0].get("text", ""))
            try:
                return json.loads(raw_text)
            except json.JSONDecodeError:
                return raw_text
        extracted_blocks: list[Any] = []
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "text":
                raw_text = str(block.get("text", ""))
                try:
                    extracted_blocks.append(json.loads(raw_text))
                except json.JSONDecodeError:
                    extracted_blocks.append(block)
            else:
                extracted_blocks.append(block)
        return extracted_blocks

    return response


def _parse_invariant_path(
    raw_path: str, *, allow_bare: bool = False
) -> list[str | int | _WildcardToken]:
    cleaned = raw_path.strip()
    if not cleaned:
        raise ProbeInvariantError("Empty path in probe invariant")
    if allow_bare and not cleaned.startswith("$"):
        cleaned = f"$.{cleaned}"
    if cleaned == "$":
        return []
    if cleaned.startswith("$."):
        rest = cleaned[2:]
    elif cleaned.startswith("$["):
        rest = cleaned[1:]
    else:
        raise ProbeInvariantError(f"Invalid JSONPath {raw_path!r} in probe invariant")
    if not rest:
        raise ProbeInvariantError(f"Trailing dot in JSONPath {raw_path!r}")

    tokens: list[str | int | _WildcardToken] = []
    pos = 0
    while pos < len(rest):
        if rest[pos] == ".":
            pos += 1
            if pos >= len(rest) or rest[pos] == ".":
                raise ProbeInvariantError(f"Invalid JSONPath {raw_path!r}")
            continue
        if rest[pos] == "[":
            close = rest.find("]", pos + 1)
            if close == -1:
                raise ProbeInvariantError(f"Unclosed bracket in JSONPath {raw_path!r}")
            inner = rest[pos + 1 : close].strip()
            if inner == "*":
                tokens.append(_WILDCARD)
            else:
                try:
                    idx = int(inner)
                except ValueError as exc:
                    raise ProbeInvariantError(
                        f"Unsupported bracket selector [{inner}] in JSONPath {raw_path!r}"
                    ) from exc
                tokens.append(idx)
            pos = close + 1
            continue
        next_dot = rest.find(".", pos)
        next_br = rest.find("[", pos)
        candidates = [c for c in (next_dot, next_br) if c != -1]
        end = min(candidates) if candidates else len(rest)
        segment = rest[pos:end]
        if not segment:
            raise ProbeInvariantError(f"Invalid JSONPath {raw_path!r}")
        tokens.append(segment)
        pos = end
    return tokens


def _resolve_path_values(root: Any, tokens: Sequence[str | int | _WildcardToken]) -> list[Any]:
    current: list[Any] = [root]
    for tok in tokens:
        nxt: list[Any] = []
        for node in current:
            if isinstance(tok, _WildcardToken):
                if isinstance(node, list):
                    nxt.extend(node)
            elif isinstance(tok, int):
                if isinstance(node, list) and -len(node) <= tok < len(node):
                    nxt.append(node[tok])
            else:
                if isinstance(node, Mapping) and tok in node:
                    nxt.append(node[tok])
        current = nxt
        if not current:
            break
    return current


def _resolve_invariant_target(
    raw_path: str,
    payload: Any,
    response: Mapping[str, Any],
    *,
    allow_bare: bool = False,
) -> list[Any]:
    stripped = raw_path.strip()
    if stripped == "isError":
        return [bool(response.get("isError", False))]
    if stripped == "$.isError":
        if isinstance(payload, Mapping) and "isError" in payload:
            return [payload["isError"]]
        return [bool(response.get("isError", False))]
    tokens = _parse_invariant_path(stripped, allow_bare=allow_bare)
    payload_vals = _resolve_path_values(payload, tokens)
    if (
        not payload_vals
        and payload is not response
        and tokens
        and tokens[0] in ("structuredContent", "content")
        and tokens[0] in response
    ):
        return _resolve_path_values(response, tokens)
    return payload_vals


def _ensure_finite_literal(value: Any, *, raw_rhs: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ProbeInvariantError(f"Non-finite float literal {raw_rhs!r} in probe invariant")
    if isinstance(value, list):
        for item in value:
            _ensure_finite_literal(item, raw_rhs=raw_rhs)
    elif isinstance(value, dict):
        for item in value.values():
            _ensure_finite_literal(item, raw_rhs=raw_rhs)


def _parse_literal(raw_rhs: str) -> Any:
    rhs = raw_rhs.strip()
    if not rhs:
        raise ProbeInvariantError("Missing literal value in probe invariant")
    if rhs in ("true", "True"):
        return True
    if rhs in ("false", "False"):
        return False
    if rhs in ("null", "None"):
        return None
    if len(rhs) >= 2 and rhs[0] == "'" and rhs[-1] == "'":
        return rhs[1:-1]

    def _reject_non_finite(const: str) -> Any:
        raise ProbeInvariantError(f"Non-finite literal {const!r} in probe invariant")

    try:
        parsed = json.loads(rhs, parse_constant=_reject_non_finite)
    except json.JSONDecodeError as exc:
        raise ProbeInvariantError(f"Invalid literal {rhs!r} in probe invariant") from exc
    _ensure_finite_literal(parsed, raw_rhs=rhs)
    return parsed


def _compare_values(actual: Any, op: str, expected: Any, *, invariant: str) -> bool:
    if op in ("==", "!="):
        if isinstance(actual, bool) != isinstance(expected, bool):
            equal = False
        else:
            equal = bool(actual == expected)
        return equal if op == "==" else not equal

    if isinstance(actual, bool) or isinstance(expected, bool):
        raise ProbeInvariantError(
            f"Ordering comparison {op!r} cannot compare bool values in invariant {invariant!r}"
        )
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        if op == ">":
            return actual > expected
        if op == ">=":
            return actual >= expected
        if op == "<":
            return actual < expected
        return actual <= expected
    if isinstance(actual, str) and isinstance(expected, str):
        if op == ">":
            return actual > expected
        if op == ">=":
            return actual >= expected
        if op == "<":
            return actual < expected
        return actual <= expected
    raise ProbeInvariantError(
        f"Cannot compare {type(actual).__name__} with {type(expected).__name__} using {op!r} "
        f"in invariant {invariant!r}"
    )


def _sized_len(value: Any, *, invariant: str) -> int:
    if isinstance(value, (Mapping, str, bytes, bytearray)):
        return len(value)
    if isinstance(value, Sequence):
        return len(value)
    raise ProbeInvariantError(
        f"Target of type {type(value).__name__} has no length for invariant {invariant!r}"
    )


def check_probe_invariants(response: Mapping[str, Any], invariants: Sequence[str]) -> None:
    """Evaluate declarative, non-``eval`` probe invariants against raw MCP response payloads."""
    if not invariants:
        return

    is_error = bool(response.get("isError", False))
    payload = _extract_invariant_payload(response)

    for raw_inv in invariants:
        inv = raw_inv.strip()
        if not inv:
            raise ProbeInvariantError("Empty invariant expression is not allowed")

        if inv == "not_error":
            if is_error:
                raise ProbeInvariantError(
                    "Probe invariant 'not_error' failed: response has isError=True"
                )
            continue

        if inv == "ok":
            if is_error:
                raise ProbeInvariantError(
                    "Probe invariant 'ok' failed: response has isError=True"
                )
            if isinstance(payload, Mapping) and "ok" in payload:
                if payload["ok"] is not True:
                    raise ProbeInvariantError(
                        f"Probe invariant 'ok' failed: payload['ok']={payload['ok']!r}"
                    )
            elif isinstance(payload, bool):
                if payload is not True:
                    raise ProbeInvariantError("Probe invariant 'ok' failed: payload is False")
            else:
                raise ProbeInvariantError(
                    "Probe invariant 'ok' failed: payload has no True 'ok' field"
                )
            continue

        if match_has := _HAS_SHORT_RE.match(inv):
            field = match_has.group(1)
            if not isinstance(payload, Mapping) or field not in payload or payload[field] is None:
                raise ProbeInvariantError(
                    f"Probe invariant {inv!r} failed: field {field!r} missing or null"
                )
            continue

        if inv.startswith("exists:"):
            target_path = inv[len("exists:") :].strip()
            vals = _resolve_invariant_target(target_path, payload, response, allow_bare=True)
            if not vals:
                raise ProbeInvariantError(
                    f"Probe invariant {inv!r} failed: path {target_path!r} not found"
                )
            continue

        if inv.startswith("has:"):
            target_path = inv[len("has:") :].strip()
            vals = _resolve_invariant_target(target_path, payload, response, allow_bare=True)
            if not vals or any(v is None for v in vals):
                raise ProbeInvariantError(
                    f"Probe invariant {inv!r} failed: path {target_path!r} missing or null"
                )
            continue

        if match_len_short := _LEN_SHORT_RE.match(inv):
            op, rhs_int_s = match_len_short.groups()
            actual_len = _sized_len(payload, invariant=inv)
            if not _compare_values(actual_len, op, int(rhs_int_s), invariant=inv):
                raise ProbeInvariantError(
                    f"Probe invariant {inv!r} failed: len={actual_len}"
                )
            continue

        if match_len_path := _LEN_PATH_RE.match(inv):
            raw_path, op, rhs_int_s = match_len_path.groups()
            vals = _resolve_invariant_target(raw_path, payload, response, allow_bare=False)
            if not vals:
                raise ProbeInvariantError(
                    f"Probe invariant {inv!r} failed: path {raw_path!r} matched no values"
                )
            expected_int = int(rhs_int_s)
            for val in vals:
                actual_len = _sized_len(val, invariant=inv)
                if not _compare_values(actual_len, op, expected_int, invariant=inv):
                    raise ProbeInvariantError(
                        f"Probe invariant {inv!r} failed: len({raw_path})={actual_len}"
                    )
            continue

        if match_contains := _CONTAINS_RE.match(inv):
            raw_path, raw_rhs = match_contains.groups()
            expected = _parse_literal(raw_rhs)
            vals = _resolve_invariant_target(raw_path, payload, response, allow_bare=False)
            if not vals:
                raise ProbeInvariantError(
                    f"Probe invariant {inv!r} failed: path {raw_path!r} matched no values"
                )
            for val in vals:
                if isinstance(val, str):
                    if not isinstance(expected, str) or expected not in val:
                        raise ProbeInvariantError(
                            f"Probe invariant {inv!r} failed: {expected!r} not in {val!r}"
                        )
                elif isinstance(val, Mapping) or (
                    isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray))
                ):
                    if expected not in val:
                        raise ProbeInvariantError(
                            f"Probe invariant {inv!r} failed: {expected!r} not in {val!r}"
                        )
                else:
                    raise ProbeInvariantError(
                        f"Probe invariant {inv!r} failed: {type(val).__name__} is not a container"
                    )
            continue

        if match_cmp := _COMPARE_RE.match(inv):
            raw_path, op, raw_rhs = match_cmp.groups()
            expected = _parse_literal(raw_rhs)
            vals = _resolve_invariant_target(raw_path, payload, response, allow_bare=False)
            if not vals:
                raise ProbeInvariantError(
                    f"Probe invariant {inv!r} failed: path {raw_path!r} matched no values"
                )
            for val in vals:
                if not _compare_values(val, op, expected, invariant=inv):
                    raise ProbeInvariantError(
                        f"Probe invariant {inv!r} failed: {val!r} {op} {expected!r} is False"
                    )
            continue

        raise ProbeInvariantError(f"Unsupported or invalid probe invariant: {raw_inv!r}")


def aggregate_probe_hashes(probe_digests: Sequence[tuple[str, str]]) -> str | None:
    """Deterministically combine per-probe digests into ``golden_probe_sha256``."""
    if not probe_digests:
        return None
    seen_ids: set[str] = set()
    for probe_id, digest in probe_digests:
        if probe_id in seen_ids:
            raise ProbeConfigError(f"Duplicate probe id {probe_id!r} in aggregate_probe_hashes")
        seen_ids.add(probe_id)
        if not _SHA256_RE.match(digest):
            raise ProbeConfigError(f"Invalid probe digest for {probe_id!r}: {digest!r}")
    if len(probe_digests) == 1:
        return probe_digests[0][1]
    canonical_entries = [
        {"id": probe_id, "golden_probe_sha256": digest}
        for probe_id, digest in sorted(probe_digests, key=lambda item: item[0])
    ]
    return sha256_canonical(canonical_entries)


async def execute_tool_probes(
    tools: Sequence[ToolSpec],
    runner: ProbeRunnerProtocol,
    *,
    validate_all_only: bool = False,
) -> tuple[list[ToolSpec], list[ToolProbeReport]]:
    """Validate probe safety up front, execute probes, check invariants, and compute digests."""
    for tool in tools:
        for probe in sorted(tool.probes, key=lambda p: p.id):
            validate_probe_safety(tool, probe)

    updated_tools: list[ToolSpec] = []
    reports: list[ToolProbeReport] = []

    for tool in tools:
        if not tool.probes:
            updated_tools.append(tool)
            reports.append(
                ToolProbeReport(
                    tool_name=tool.name,
                    golden_probe_sha256=tool.contract.golden_probe_sha256,
                    status="no_probes",
                    records=[],
                )
            )
            continue

        sorted_probes = sorted(tool.probes, key=lambda p: p.id)
        if validate_all_only:
            updated_tools.append(tool.model_copy(update={"probes": sorted_probes}))
            reports.append(
                ToolProbeReport(
                    tool_name=tool.name,
                    golden_probe_sha256=tool.contract.golden_probe_sha256,
                    status="validated_only",
                    records=[
                        ProbeExecutionRecord(
                            tool_name=tool.name,
                            probe_id=p.id,
                            mode=p.mode,
                            status="skipped",
                            invariants_checked=list(p.invariants),
                            detail="validated_only",
                        )
                        for p in sorted_probes
                    ],
                )
            )
            continue

        probe_digests: list[tuple[str, str]] = []
        records: list[ProbeExecutionRecord] = []
        for probe in sorted_probes:
            validate_probe_safety(tool, probe)
            response = await runner.call_tool(tool, probe)
            if not isinstance(response, Mapping):
                raise ProbeExecutionError(
                    f"Probe runner returned {type(response).__name__} for "
                    f"{tool.name!r}/{probe.id!r}, expected Mapping"
                )
            check_probe_invariants(response, probe.invariants)
            digest = compute_golden_probe_hash(
                response,
                annotations=tool.mcp_annotations,
                probe_mode=probe.mode,
                volatile_jsonpaths=probe.volatile_jsonpaths,
            )
            probe_digests.append((probe.id, digest))
            records.append(
                ProbeExecutionRecord(
                    tool_name=tool.name,
                    probe_id=probe.id,
                    mode=probe.mode,
                    golden_probe_sha256=digest,
                    status="passed",
                    invariants_checked=list(probe.invariants),
                )
            )

        agg_digest = aggregate_probe_hashes(probe_digests)
        updated_contract = tool.contract.model_copy(update={"golden_probe_sha256": agg_digest})
        updated_tools.append(
            tool.model_copy(update={"contract": updated_contract, "probes": sorted_probes})
        )
        reports.append(
            ToolProbeReport(
                tool_name=tool.name,
                golden_probe_sha256=agg_digest,
                status="passed",
                records=records,
            )
        )

    return updated_tools, reports


def _run_coro_sync[T](coro: Coroutine[Any, Any, T]) -> T:
    """Run an async coroutine safely whether or not an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def execute_tool_probes_sync(
    tools: Sequence[ToolSpec],
    runner: ProbeRunnerProtocol,
    *,
    validate_all_only: bool = False,
) -> tuple[list[ToolSpec], list[ToolProbeReport]]:
    """Synchronous wrapper for :func:`execute_tool_probes`."""
    return _run_coro_sync(
        execute_tool_probes(tools, runner, validate_all_only=validate_all_only)
    )


async def seal_lock_with_probes(
    lock: HarnessLock,
    runner: ProbeRunnerProtocol,
) -> tuple[HarnessLock, list[ToolProbeReport]]:
    """Execute probes across ``lock.tools``, populate ``golden_probe_sha256``, and re-seal."""
    updated_tools, reports = await execute_tool_probes(lock.tools, runner)
    sealed = lock.model_copy(update={"tools": updated_tools}).seal()
    return sealed, reports


def seal_lock_with_probes_sync(
    lock: HarnessLock,
    runner: ProbeRunnerProtocol,
) -> tuple[HarnessLock, list[ToolProbeReport]]:
    """Synchronous wrapper for :func:`seal_lock_with_probes`."""
    return _run_coro_sync(seal_lock_with_probes(lock, runner))
