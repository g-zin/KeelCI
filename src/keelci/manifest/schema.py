"""Strict Pydantic v2 schemas for KeelCI's 5-layer ``harness.lock.yaml`` (v2.0)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from keelci.manifest.canonical import sha256_canonical

SHA256_PATTERN = r"^sha256:[0-9a-f]{64}$"


class StrictModel(BaseModel):
    """Base model forbidding unexpected fields for cryptographic lock integrity."""

    model_config = ConfigDict(extra="forbid", frozen=False)


class ModelSpec(StrictModel):
    """Layer 1: Model identity, routing endpoint, and inference parameters."""

    provider: str
    model_id: str
    endpoint_fingerprint: str = ""
    quantization: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class CompactionPolicy(StrictModel):
    """Context-compaction configuration inside the harness."""

    strategy: str = "none"
    trigger_tokens: int | None = Field(default=None, ge=1)
    preserve_thinking: bool = True


class RetryPolicy(StrictModel):
    """Tool retry and verification gating policy."""

    max_tool_retries: int = Field(default=0, ge=0)
    verifier_gate: str | None = None


class ExpiryCanary(StrictModel):
    """Non-inferiority contract governing when a legacy harness control may be pruned."""

    metric: str = "pass_rate"
    ni_margin_pp: float = Field(default=5.0, gt=0.0, le=50.0)
    min_cost_save_pct: float = Field(default=5.0, ge=0.0, le=100.0)


class HarnessControl(StrictModel):
    """A taggable compensating control eligible for ``keelci prune``."""

    id: str
    kind: Literal["prompt_block", "postprocessor", "retry_wrapper", "skill", "compaction_rule"]
    added_for_model: str | None = None
    token_overhead: int = Field(default=0, ge=0)
    expiry_canary: ExpiryCanary | None = None


class HarnessSpec(StrictModel):
    """Layer 2: Agent harness identity, prompt digest, policies, and compensating controls."""

    name: str
    version: str | None = None
    git_commit: str | None = None
    system_prompt_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    compaction_policy: CompactionPolicy = Field(default_factory=CompactionPolicy)
    retry_policy: RetryPolicy = Field(default_factory=RetryPolicy)
    controls: list[HarnessControl] = Field(default_factory=list)
    kwargs: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_unique_control_ids(self) -> HarnessSpec:
        seen: set[str] = set()
        for control in self.controls:
            if control.id in seen:
                raise ValueError(f"Duplicate control.id in HarnessSpec: {control.id!r}")
            seen.add(control.id)
        return self


class MCPAnnotations(StrictModel):
    """MCP 2025/2026 ToolAnnotations metadata locked alongside structural schemas."""

    readOnlyHint: bool | None = None  # noqa: N815
    destructiveHint: bool | None = None  # noqa: N815
    idempotentHint: bool | None = None  # noqa: N815
    openWorldHint: bool | None = None  # noqa: N815


class ToolContractHashes(StrictModel):
    """3-Way MCP/Tool contract digests catching wire, NL-prose, and return-shape drift."""

    wire_schema_sha256: str = Field(pattern=SHA256_PATTERN)
    nl_desc_sha256: str = Field(pattern=SHA256_PATTERN)
    golden_probe_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)


class ToolProbeSpec(StrictModel):
    """Deterministic read-only canary probe validating live tool return shapes."""

    id: str
    mode: Literal["read_only_sandbox", "fixture_server"] = "read_only_sandbox"
    args: dict[str, Any] = Field(default_factory=dict)
    volatile_jsonpaths: list[str] = Field(default_factory=list)
    invariants: list[str] = Field(default_factory=list)


class ToolSpec(StrictModel):
    """Layer 3a: Individual MCP or native tool contract specification."""

    name: str
    transport: Literal[
        "mcp-stdio", "mcp-streamable-http", "mcp-sse", "http-rest", "python-callable"
    ]
    server_cmd_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    mcp_annotations: MCPAnnotations = Field(default_factory=MCPAnnotations)
    contract: ToolContractHashes
    nl_description_snapshot: str = ""
    probes: list[ToolProbeSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_probe_ids(self) -> ToolSpec:
        seen: set[str] = set()
        for probe in self.probes:
            if probe.id in seen:
                raise ValueError(f"Duplicate probe.id {probe.id!r} in ToolSpec {self.name!r}")
            seen.add(probe.id)
        return self


class EnvironmentSpec(StrictModel):
    """Layer 3b: Harbor ``task.toml`` [environment] container & resource envelope."""

    docker_image: str | None = None
    docker_image_digest: str | None = None
    os: Literal["linux", "windows"] = "linux"
    cpus: float | None = Field(default=None, gt=0)
    memory_mb: int | None = Field(default=None, ge=1)
    storage_mb: int | None = Field(default=None, ge=1)
    gpus: int = Field(default=0, ge=0)
    network_mode: Literal["public", "no-network", "allowlist"] = "public"
    allowed_hosts: list[str] = Field(default_factory=list)
    tool_timeout_s: float | None = Field(default=None, gt=0)
    harbor_task_schema_version: str | None = None


class ScorerSpec(StrictModel):
    """Layer 4: Harbor verifier/scorer digest preventing unattributed Scorer Drift."""

    kind: Literal["oracle_test_suite", "llm_judge", "rewardkit", "custom_verifier"] = (
        "oracle_test_suite"
    )
    scorer_sha256: str = Field(pattern=SHA256_PATTERN)
    verifier_environment_mode: Literal["shared", "separate"] = "separate"
    judge_model_id: str | None = None


class HarnessLock(StrictModel):
    """Top-level cryptographic 5-layer lockfile (``harness.lock.yaml`` v2.0)."""

    schema_version: Literal["2.0"] = "2.0"
    lock_sha256: str = Field(default="", pattern=r"^$|^sha256:[0-9a-f]{64}$")
    model: ModelSpec
    harness: HarnessSpec
    tools: list[ToolSpec] = Field(default_factory=list)
    environment: EnvironmentSpec = Field(default_factory=EnvironmentSpec)
    scorer: ScorerSpec

    @model_validator(mode="after")
    def _validate_unique_tool_names(self) -> HarnessLock:
        seen: set[str] = set()
        for tool in self.tools:
            if tool.name in seen:
                raise ValueError(f"Duplicate tool.name in HarnessLock: {tool.name!r}")
            seen.add(tool.name)
        return self

    def canonical_payload(self) -> dict[str, Any]:
        """Return the lockfile body excluding ``lock_sha256`` for integrity hashing."""
        data = self.model_dump(mode="json")
        data.pop("lock_sha256", None)

        harness_data = data.get("harness")
        if isinstance(harness_data, dict) and isinstance(harness_data.get("controls"), list):
            harness_data["controls"] = sorted(
                harness_data["controls"], key=lambda c: str(c["id"])
            )

        env_data = data.get("environment")
        if isinstance(env_data, dict) and isinstance(env_data.get("allowed_hosts"), list):
            env_data["allowed_hosts"] = sorted(str(h) for h in env_data["allowed_hosts"])

        # Sort tools, probes, and probe sub-lists for order-invariant lock hashing.
        sorted_tools = sorted(data["tools"], key=lambda t: str(t["name"]))
        for tool in sorted_tools:
            probes = tool.get("probes")
            if isinstance(probes, list):
                sorted_probes = sorted(probes, key=lambda p: str(p["id"]))
                for probe in sorted_probes:
                    if isinstance(probe.get("volatile_jsonpaths"), list):
                        probe["volatile_jsonpaths"] = sorted(
                            str(jp) for jp in probe["volatile_jsonpaths"]
                        )
                    if isinstance(probe.get("invariants"), list):
                        probe["invariants"] = sorted(str(inv) for inv in probe["invariants"])
                tool["probes"] = sorted_probes
        data["tools"] = sorted_tools
        return data

    def compute_lock_sha256(self) -> str:
        """Compute the deterministic RFC 8785 SHA-256 digest of this lockfile."""
        return sha256_canonical(self.canonical_payload())

    def seal(self) -> HarnessLock:
        """Populate and return ``self`` with a verified ``lock_sha256``."""
        self.lock_sha256 = self.compute_lock_sha256()
        return self

    def verify_integrity(self) -> bool:
        """Return True iff ``lock_sha256`` matches the recomputed canonical digest."""
        return bool(self.lock_sha256) and self.lock_sha256 == self.compute_lock_sha256()
