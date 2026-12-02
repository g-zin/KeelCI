"""Build, persist, verify, and diff 5-layer ``harness.lock.yaml`` files from Harbor configs."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field

from keelci.manifest.canonical import sha256_canonical, sha256_path
from keelci.manifest.constraints import load_constraints
from keelci.manifest.probe_runner import (
    ProbeConfigError,
    ProbeRunnerProtocol,
    ToolProbeConfig,
    execute_tool_probes_sync,
    load_tool_probes,
    merge_tool_probes,
    validate_probe_safety,
)
from keelci.manifest.schema import (
    CompactionPolicy,
    EnvironmentSpec,
    HarnessControl,
    HarnessLock,
    HarnessSpec,
    MCPAnnotations,
    ModelSpec,
    RetryPolicy,
    ScorerSpec,
    ToolContractHashes,
    ToolProbeSpec,
    ToolSpec,
)
from keelci.manifest.tool_contract import (
    ToolContractDiff,
    compute_nl_desc_hash,
    compute_wire_schema_hash,
    diff_tool_contracts,
)
from keelci.protocols import ExitCode, KeelCIError

_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_SECRET_KEY_RE = re.compile(
    r"(?:^|[_\-])(?:"
    r"api_?keys?"
    r"|secrets?(?:_?keys?)?"
    r"|password|passwd|passphrase"
    r"|private_?keys?"
    r"|access_?keys?"
    r"|credentials?"
    r"|auth(?:_?tokens?|_?headers?)?"
    r"|authorization|bearer"
    r"|(?:api|auth|access|refresh|id|session|oauth|bearer|pat|github|hf)_?tokens?"
    r")$"
    r"|^(?:tokens?|auth|x[-_]api[-_]key)$",
    re.IGNORECASE,
)
_SECRET_VALUE_RE = re.compile(
    r"(?:"
    r"Bearer\s+[A-Za-z0-9\-._~+/]+=*"
    r"|\bsk-(?:proj-|live-|test-|ant-)?[A-Za-z0-9_\-]{8,}\b"
    r"|\bgh[pousr]_[A-Za-z0-9_]{16,}\b"
    r"|\bhf_[A-Za-z0-9]{16,}\b"
    r"|\bAIza[0-9A-Za-z_\-]{20,}\b"
    r"|https?://[^/\s:@]+:[^/\s@]+@"
    r")",
    re.IGNORECASE,
)


class LockIntegrityError(KeelCIError, ValueError):
    """Raised when a loaded ``harness.lock.yaml`` fails SHA-256 tamper verification."""


class LockDiff(BaseModel):
    """Structural 5-layer diff between baseline and candidate ``harness.lock.yaml`` files."""

    model_config = ConfigDict(extra="forbid")

    baseline_lock_sha256: str
    candidate_lock_sha256: str
    changed_axes: list[str] = Field(default_factory=list)
    model_changed: bool = False
    harness_changed: bool = False
    environment_changed: bool = False
    scorer_drift_detected: bool = False
    tool_contract_diffs: list[ToolContractDiff] = Field(default_factory=list)
    field_changes: dict[str, dict[str, Any]] = Field(default_factory=dict)
    recommended_exit_code: int = int(ExitCode.OK)

    @property
    def has_blocking_contract_drift(self) -> bool:
        return self.scorer_drift_detected or any(
            d.severity.is_blocking for d in self.tool_contract_diffs
        )


def _parse_model_slug(model_name: str) -> tuple[str, str]:
    """Split a Harbor/LiteLLM model slug ``provider/model_id`` cleanly."""
    if "/" in model_name:
        provider, model_id = model_name.split("/", 1)
        return provider, model_id
    return "local", model_name


def _is_secret_key(key: str) -> bool:
    """Return True if ``key`` (snake_case, kebab-case, or camelCase) names a secret."""
    normalized = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", key)
    return bool(_SECRET_KEY_RE.search(normalized))


def _redacted_tag(value: Any) -> str:
    digest = hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:16]
    return f"<REDACTED:sha256:{digest}>"


def _redact_secrets(value: Any, *, in_secret_context: bool = False) -> Any:
    """Recursively redact secret keys and credential-shaped strings deterministically."""
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            child_secret_ctx = in_secret_context or _is_secret_key(key_str)
            sanitized[key_str] = _redact_secrets(v, in_secret_context=child_secret_ctx)
        return sanitized
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_redact_secrets(item, in_secret_context=in_secret_context) for item in value]
    if in_secret_context:
        return None if value is None else _redacted_tag(value)
    if isinstance(value, str) and _SECRET_VALUE_RE.search(value):
        return _redacted_tag(value)
    return value


def _sanitize_endpoint_url(raw_url: str) -> str:
    """Strip URL userinfo, query string, and fragment from ``base_url`` endpoints."""
    cleaned = raw_url.strip()
    if not cleaned:
        return ""
    has_scheme = "://" in cleaned
    parts = urlsplit(cleaned if has_scheme else f"//{cleaned}")
    if parts.netloc and (has_scheme or "@" in parts.netloc or parts.query or parts.fragment):
        host = parts.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = f"{host}:{parts.port}" if parts.port is not None else host
        sanitized = urlunsplit((parts.scheme, netloc, parts.path, "", ""))
        return sanitized if has_scheme else sanitized.lstrip("/")
    return str(_redact_secrets(cleaned))


def _build_tool_specs_from_definitions(
    tool_defs: Sequence[Mapping[str, Any]],
) -> list[ToolSpec]:
    specs: list[ToolSpec] = []
    seen_names: set[str] = set()
    for raw in tool_defs:
        name = str(raw["name"])
        if name in seen_names:
            raise ValueError(f"Duplicate tool name '{name}' in tool definitions")
        seen_names.add(name)
        transport = str(raw.get("transport", "mcp-stdio"))
        raw_ann = raw.get("annotations") or {}
        annotations = MCPAnnotations.model_validate(raw_ann)
        input_schema = raw.get("inputSchema") or {}
        output_schema = raw.get("outputSchema")
        wire_sha = compute_wire_schema_hash(input_schema, output_schema, annotations)
        nl_sha, nl_snapshot = compute_nl_desc_hash(raw)
        golden_sha = raw.get("golden_probe_sha256")
        cmd_val = raw.get("server_cmd")
        server_cmd_sha = sha256_canonical(cmd_val) if cmd_val is not None else None

        raw_probes = raw.get("probes")
        if raw_probes is None:
            probes: list[ToolProbeSpec] = []
        elif isinstance(raw_probes, list):
            validated_probes: list[ToolProbeSpec] = []
            seen_probe_ids: set[str] = set()
            for raw_probe in raw_probes:
                probe = ToolProbeSpec.model_validate(raw_probe)
                if probe.id in seen_probe_ids:
                    raise ValueError(f"Duplicate probe id '{probe.id}' on tool '{name}'")
                seen_probe_ids.add(probe.id)
                validated_probes.append(probe)
            probes = sorted(validated_probes, key=lambda p: p.id)
        else:
            raise ValueError(f"Tool '{name}' field 'probes' must be a list")

        specs.append(
            ToolSpec(
                name=name,
                transport=transport,  # type: ignore[arg-type]
                server_cmd_sha256=server_cmd_sha,
                mcp_annotations=annotations,
                contract=ToolContractHashes(
                    wire_schema_sha256=wire_sha,
                    nl_desc_sha256=nl_sha,
                    golden_probe_sha256=golden_sha,
                ),
                nl_description_snapshot=nl_snapshot,
                probes=probes,
            )
        )
    return sorted(specs, key=lambda t: t.name)


def _require_optional_mapping(value: Any, *, field_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"Field '{field_name}' must be a mapping, got {type(value).__name__}")
    return {str(k): v for k, v in value.items()}


def _require_optional_str(value: Any, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Field '{field_name}' must be a string, got {type(value).__name__}")
    return value


def _require_optional_int(value: Any, *, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Field '{field_name}' must be an integer, got {type(value).__name__}")
    return value


def _require_optional_number(value: Any, *, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Field '{field_name}' must be a number, got {type(value).__name__}")
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"Field '{field_name}' overflows IEEE-754 float range: {value!r}"
        ) from exc
    if not math.isfinite(num):
        raise ValueError(f"Field '{field_name}' must be finite, got {value!r}")
    return num


def build_lock_from_harbor(
    *,
    task_toml_path: Path | None = None,
    job_config_path: Path | None = None,
    prompts_path: Path | None = None,
    tools_json_path: Path | None = None,
    verifier_path: Path | None = None,
    model_name: str | None = None,
    harness_name: str | None = None,
    harness_git_commit: str | None = None,
    controls: Sequence[HarnessControl] = (),
    tool_probes_path: Path | None = None,
    tool_probes: ToolProbeConfig | None = None,
    probe_runner: ProbeRunnerProtocol | None = None,
    constraints_path: Path | None = None,
) -> HarnessLock:
    """Build and cryptographically seal a ``HarnessLock`` v2 from Harbor artifacts.

    Reads Harbor ``task.toml`` (schema v1.4) and optional ``job.yaml``/``job.json``,
    prompt directories, MCP tool schemas JSON, verifier test directories, and
    optional ``tool_probes.yaml`` / ``constraints.yaml`` configurations.
    """
    if tool_probes_path is not None and tool_probes is not None:
        raise ProbeConfigError("Specify either tool_probes_path or tool_probes, not both")

    if constraints_path is not None:
        load_constraints(constraints_path)

    task_data: dict[str, Any] = {}
    if task_toml_path is not None:
        try:
            task_data = tomllib.loads(task_toml_path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"Invalid TOML in {task_toml_path}: {exc}") from exc

    job_data: dict[str, Any] = {}
    if job_config_path is not None:
        raw_text = job_config_path.read_text(encoding="utf-8")
        if job_config_path.suffix.lower() == ".json":
            try:
                loaded = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {job_config_path}: {exc}") from exc
        else:
            try:
                loaded = yaml.safe_load(raw_text)
            except yaml.YAMLError as exc:
                raise ValueError(f"Invalid YAML in {job_config_path}: {exc}") from exc
        if loaded is not None and not isinstance(loaded, dict):
            raise ValueError(
                f"Job config in {job_config_path} must be a mapping, got {type(loaded).__name__}"
            )
        if isinstance(loaded, dict):
            job_data = loaded

    # 1. Model layer (CLI override > Harbor job.yaml agents[0] > defaults)
    first_agent: Mapping[str, Any] = {}
    agents_list = job_data.get("agents")
    if agents_list is not None:
        if not isinstance(agents_list, list) or not all(
            isinstance(item, Mapping) for item in agents_list
        ):
            raise ValueError(
                "Job config 'agents' must be a list of mappings, "
                f"got {type(agents_list).__name__}"
            )
        if agents_list:
            first_agent = agents_list[0]

    cfg_model_name = _require_optional_str(
        first_agent.get("model_name"), field_name="agents[0].model_name"
    )
    override_model_name = _require_optional_str(model_name, field_name="model")
    resolved_model_slug = override_model_name or cfg_model_name or "local/unspecified"
    provider, model_id = _parse_model_slug(resolved_model_slug)
    model_params: dict[str, Any] = {}
    if first_agent.get("reasoning_effort") is not None:
        model_params["reasoning_effort"] = first_agent["reasoning_effort"]
    raw_model_params = _require_optional_mapping(
        first_agent.get("model_params"), field_name="agents[0].model_params"
    )
    for k, v in raw_model_params.items():
        model_params[k] = v
    sanitized_model_params = _redact_secrets(model_params)
    cfg_base_url = _require_optional_str(
        first_agent.get("base_url"), field_name="agents[0].base_url"
    )
    endpoint_fp = _sanitize_endpoint_url(cfg_base_url or "")
    model_spec = ModelSpec(
        provider=provider,
        model_id=model_id,
        endpoint_fingerprint=endpoint_fp,
        params=sanitized_model_params if isinstance(sanitized_model_params, dict) else {},
    )

    # 2. Harness layer
    cfg_harness_name = _require_optional_str(first_agent.get("name"), field_name="agents[0].name")
    cfg_harness_version = _require_optional_str(
        first_agent.get("version"), field_name="agents[0].version"
    )
    cfg_import_path = _require_optional_str(
        first_agent.get("import_path"), field_name="agents[0].import_path"
    )
    override_harness = _require_optional_str(harness_name, field_name="harness")
    resolved_harness = override_harness or cfg_harness_name or cfg_import_path or "custom-harness"
    prompt_sha = sha256_path(prompts_path) if prompts_path is not None else None
    raw_harness_kwargs = _require_optional_mapping(
        first_agent.get("kwargs"), field_name="agents[0].kwargs"
    )
    sanitized_kwargs = _redact_secrets(raw_harness_kwargs)
    harness_spec = HarnessSpec(
        name=resolved_harness,
        version=cfg_harness_version,
        git_commit=harness_git_commit,
        system_prompt_sha256=prompt_sha,
        compaction_policy=CompactionPolicy(),
        retry_policy=RetryPolicy(),
        controls=sorted(controls, key=lambda c: c.id),
        kwargs=sanitized_kwargs if isinstance(sanitized_kwargs, dict) else {},
    )

    # 3a. Environment layer (from Harbor task.toml [environment])
    env_tbl = _require_optional_mapping(task_data.get("environment"), field_name="environment")
    agent_tbl = _require_optional_mapping(task_data.get("agent"), field_name="agent")
    raw_allowed_hosts = env_tbl.get("allowed_hosts")
    if raw_allowed_hosts is None:
        allowed_hosts: list[str] = []
    elif isinstance(raw_allowed_hosts, (list, tuple)) and all(
        isinstance(h, str) for h in raw_allowed_hosts
    ):
        allowed_hosts = sorted(raw_allowed_hosts)
    else:
        raise ValueError(
            "Field 'environment.allowed_hosts' must be a list of strings, "
            f"got {type(raw_allowed_hosts).__name__}"
        )

    raw_gpus = env_tbl.get("gpus")
    gpus = (
        _require_optional_int(raw_gpus, field_name="environment.gpus")
        if raw_gpus is not None
        else 0
    )
    assert gpus is not None

    env_spec = EnvironmentSpec(
        docker_image=_require_optional_str(
            env_tbl.get("docker_image"), field_name="environment.docker_image"
        ),
        docker_image_digest=_require_optional_str(
            env_tbl.get("docker_image_digest"), field_name="environment.docker_image_digest"
        ),
        os=env_tbl.get("os", "linux"),
        cpus=_require_optional_number(env_tbl.get("cpus"), field_name="environment.cpus"),
        memory_mb=_require_optional_int(
            env_tbl.get("memory_mb"), field_name="environment.memory_mb"
        ),
        storage_mb=_require_optional_int(
            env_tbl.get("storage_mb"), field_name="environment.storage_mb"
        ),
        gpus=gpus,
        network_mode=env_tbl.get("network_mode", "public"),
        allowed_hosts=allowed_hosts,
        tool_timeout_s=_require_optional_number(
            agent_tbl.get("timeout_sec"), field_name="agent.timeout_sec"
        ),
        harbor_task_schema_version=_require_optional_str(
            task_data.get("schema_version"), field_name="schema_version"
        ),
    )

    # 3b. Tools layer (explicit MCP tool definitions JSON + Harbor [[environment.mcp_servers]])
    tool_defs: list[Mapping[str, Any]] = []
    if tools_json_path is not None:
        try:
            loaded_tools = json.loads(tools_json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {tools_json_path}: {exc}") from exc
        if isinstance(loaded_tools, dict) and "tools" in loaded_tools:
            loaded_tools = loaded_tools["tools"]
        if not isinstance(loaded_tools, list):
            raise ValueError(
                f"tools_json {tools_json_path} must be a JSON array or {{\"tools\": [...]}}"
            )
        for idx, item in enumerate(loaded_tools):
            if not isinstance(item, Mapping):
                raise ValueError(
                    f"tools_json {tools_json_path}[{idx}] must be an object, "
                    f"got {type(item).__name__}"
                )
            raw_name = item.get("name")
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError(
                    f"tools_json {tools_json_path}[{idx}] is missing a non-empty string 'name'"
                )
            tool_defs.append(item)

    # Also capture Harbor [[environment.mcp_servers]] declarations if not already in tools_json
    known_names = {str(t["name"]) for t in tool_defs}
    raw_mcp_servers = env_tbl.get("mcp_servers")
    if raw_mcp_servers is not None and (
        not isinstance(raw_mcp_servers, (list, tuple))
        or not all(isinstance(srv, Mapping) for srv in raw_mcp_servers)
    ):
        raise ValueError(
            "Field 'environment.mcp_servers' must be a list of mappings, "
            f"got {type(raw_mcp_servers).__name__}"
        )
    for srv in raw_mcp_servers or []:
        raw_srv_name = str(srv.get("name", "unnamed"))
        srv_name = f"mcp://{raw_srv_name}"
        if any(
            name in (srv_name, raw_srv_name)
            or name.startswith(f"{srv_name}/")
            or name.startswith(f"{raw_srv_name}/")
            for name in known_names
        ):
            continue
        raw_transport = str(srv.get("transport", "stdio"))
        transport_map = {
            "stdio": "mcp-stdio",
            "streamable-http": "mcp-streamable-http",
            "sse": "mcp-sse",
        }
        tool_defs.append(
            {
                "name": srv_name,
                "transport": transport_map.get(raw_transport, "mcp-stdio"),
                "server_cmd": {
                    "command": srv.get("command"),
                    "args": srv.get("args", []),
                    "url": srv.get("url"),
                },
                "inputSchema": {},
                "description": "",
            }
        )
    tool_specs = _build_tool_specs_from_definitions(tool_defs)

    resolved_probes = (
        load_tool_probes(tool_probes_path) if tool_probes_path is not None else tool_probes
    )
    if resolved_probes is not None:
        tool_specs = merge_tool_probes(tool_specs, resolved_probes)

    for tool_spec in tool_specs:
        for probe in tool_spec.probes:
            validate_probe_safety(tool_spec, probe)

    if probe_runner is not None:
        tool_specs, _ = execute_tool_probes_sync(tool_specs, probe_runner)

    # 4. Scorer / Verifier layer
    verifier_tbl = _require_optional_mapping(task_data.get("verifier"), field_name="verifier")
    _require_optional_number(verifier_tbl.get("timeout_sec"), field_name="verifier.timeout_sec")
    resolved_verifier_path = verifier_path
    if resolved_verifier_path is None and task_toml_path is not None:
        candidate_tests = task_toml_path.parent / "tests"
        if candidate_tests.exists():
            resolved_verifier_path = candidate_tests
    scorer_sha = (
        sha256_path(resolved_verifier_path)
        if resolved_verifier_path is not None
        else sha256_canonical(verifier_tbl)
    )
    scorer_spec = ScorerSpec(
        kind=verifier_tbl.get("kind", "oracle_test_suite"),
        scorer_sha256=scorer_sha,
        verifier_environment_mode=verifier_tbl.get("environment_mode", "separate"),
        judge_model_id=verifier_tbl.get("judge_model_id"),
    )

    return HarnessLock(
        model=model_spec,
        harness=harness_spec,
        tools=tool_specs,
        environment=env_spec,
        scorer=scorer_spec,
    ).seal()


def save_lock(lock: HarnessLock, output_path: Path) -> Path:
    """Seal and write ``HarnessLock`` to YAML deterministically."""
    lock.seal()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dumped = yaml.safe_dump(
        lock.model_dump(mode="json"),
        sort_keys=False,
        allow_unicode=True,
    )
    output_path.write_text(dumped, encoding="utf-8")
    return output_path


def load_lock(path: Path, *, verify: bool = True) -> HarnessLock:
    """Load a ``harness.lock.yaml`` file and optionally verify its cryptographic digest."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise LockIntegrityError(f"Invalid UTF-8 in lockfile {path}: {exc}") from exc
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise LockIntegrityError(f"Invalid YAML in lockfile {path}: {exc}") from exc
    if not isinstance(raw, dict):
        kind = "empty" if raw is None else type(raw).__name__
        raise LockIntegrityError(f"Lockfile {path} must contain a YAML mapping, got {kind}")
    lock = HarnessLock.model_validate(raw)
    if verify and not lock.verify_integrity():
        raise LockIntegrityError(
            f"Lockfile integrity check failed for {path}: "
            f"recorded={lock.lock_sha256}, computed={lock.compute_lock_sha256()}"
        )
    return lock


def diff_locks(
    baseline: HarnessLock,
    candidate: HarnessLock,
    *,
    strict_probes: bool = True,
) -> LockDiff:
    """Compare two sealed ``HarnessLock`` objects across all 5 drift axes."""
    changed_axes: list[str] = []
    field_changes: dict[str, dict[str, Any]] = {}

    base_canon = baseline.canonical_payload()
    cand_canon = candidate.canonical_payload()

    model_changed = base_canon["model"] != cand_canon["model"]
    if model_changed:
        changed_axes.append("MODEL")
        field_changes["model"] = {
            "baseline": base_canon["model"],
            "candidate": cand_canon["model"],
        }

    harness_changed = base_canon["harness"] != cand_canon["harness"]
    if harness_changed:
        changed_axes.append("HARNESS")
        field_changes["harness"] = {
            "baseline": base_canon["harness"],
            "candidate": cand_canon["harness"],
        }

    env_changed = base_canon["environment"] != cand_canon["environment"]
    tools_canon_changed = base_canon["tools"] != cand_canon["tools"]
    tool_diffs = diff_tool_contracts(
        baseline.tools,
        candidate.tools,
        strict_probes=strict_probes,
    )
    if env_changed or tool_diffs or tools_canon_changed:
        changed_axes.append("TOOL_ENV")
        if env_changed:
            field_changes["environment"] = {
                "baseline": base_canon["environment"],
                "candidate": cand_canon["environment"],
            }
        if tools_canon_changed:
            field_changes["tools"] = {
                "baseline": base_canon["tools"],
                "candidate": cand_canon["tools"],
            }

    scorer_changed = base_canon["scorer"] != cand_canon["scorer"]
    if scorer_changed:
        changed_axes.append("SCORER")
        field_changes["scorer"] = {
            "baseline": base_canon["scorer"],
            "candidate": cand_canon["scorer"],
        }

    has_blocking = scorer_changed or any(d.severity.is_blocking for d in tool_diffs)
    rec_exit = int(ExitCode.CONTRACT_MISMATCH) if has_blocking else int(ExitCode.OK)

    return LockDiff(
        baseline_lock_sha256=baseline.lock_sha256 or baseline.compute_lock_sha256(),
        candidate_lock_sha256=candidate.lock_sha256 or candidate.compute_lock_sha256(),
        changed_axes=changed_axes,
        model_changed=model_changed,
        harness_changed=harness_changed,
        environment_changed=env_changed,
        scorer_drift_detected=scorer_changed,
        tool_contract_diffs=tool_diffs,
        field_changes=field_changes,
        recommended_exit_code=rec_exit,
    )
