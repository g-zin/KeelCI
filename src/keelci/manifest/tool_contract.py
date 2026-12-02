"""3-Way MCP/Tool Contract Fingerprinting & Deterministic Critical-Token NL Guard.

Catches all three independent axes of Tool Schema Drift:
  1. Wire Schema Axis (``wire_schema_sha256``): JCS structural input/outputSchema + MCP annotations.
  2. Natural-Language Axis (``nl_desc_sha256``): 2-stage deterministic Critical-Token/Unit/Negation
     guard followed by token-Jaccard scope classification.
  3. Behavioral Return-Shape Axis (``golden_probe_sha256``): Volatile-scrubbed AST of live tool
     responses (``structuredContent`` or parsed ``content[]`` blocks), enforcing read-only safety.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from keelci.manifest.canonical import normalize_prose, sha256_canonical, strip_schema_prose
from keelci.manifest.schema import MCPAnnotations, ToolSpec
from keelci.protocols import KeelCIError

# Stage-1 deterministic critical-token vocabularies.
# Any addition, removal, or substitution touching these tokens triggers CRITICAL_NL_CONTRACT_SHIFT.
NEGATION_AND_MODAL_TOKENS: frozenset[str] = frozenset(
    {
        "not",
        "no",
        "non",
        "never",
        "none",
        "only",
        "must",
        "mustnt",
        "cannot",
        "cant",
        "dont",
        "do_not",
        "wont",
        "doesnt",
        "isnt",
        "arent",
        "wasnt",
        "werent",
        "wouldnt",
        "shouldnt",
        "couldnt",
        "didnt",
        "hasnt",
        "havent",
        "hadnt",
        "neednt",
        "mightnt",
        "shant",
        "except",
        "unless",
        "without",
        "required",
        "optional",
        "forbidden",
        "prohibited",
        "always",
        "readonly",
        "read-only",
        "destructive",
        "idempotent",
        "non-empty",
        "empty",
        "inclusive",
        "exclusive",
        "ascending",
        "descending",
        "asc",
        "desc",
    }
)

UNIT_AND_TIMEZONE_TOKENS: frozenset[str] = frozenset(
    {
        "ns",
        "us",
        "ms",
        "msec",
        "millisecond",
        "milliseconds",
        "s",
        "sec",
        "secs",
        "second",
        "seconds",
        "min",
        "mins",
        "minute",
        "minutes",
        "hr",
        "hrs",
        "hour",
        "hours",
        "day",
        "days",
        "utc",
        "gmt",
        "local",
        "pst",
        "pdt",
        "est",
        "edt",
        "cst",
        "cet",
        "iso8601",
        "rfc3339",
        "epoch",
        "unix",
        "b",
        "kb",
        "mb",
        "gb",
        "tb",
        "kib",
        "mib",
        "gib",
        "bytes",
        "byte",
        "bits",
        "bit",
        "usd",
        "cents",
        "percent",
        "pct",
        "bps",
        "base64",
        "hex",
        "utf8",
        "utf-8",
        "utf16",
        "utf-16",
        "latin1",
        "latin-1",
        "ascii",
    }
)

_CRITICAL_SCANNER_RE = re.compile(
    r"""(?P<quoted>"[^"]+"|(?<![a-zA-Z0-9_])'[^']+'|`[^`]+`)"""
    r"""|(?P<op><=|>=|!=|==|<|>)"""
    r"""|(?P<version>(?<![a-zA-Z0-9_])[vV]\d+(?:\.\d+)+|(?<![a-zA-Z0-9_.])\d+(?:\.\d+){2,})"""
    r"""|(?P<word>[a-zA-Z][a-zA-Z0-9_\-']*(?:\.\d+[a-zA-Z0-9_\-']*)*)"""
    r"""|(?P<num>(?:\+|(?<![a-zA-Z0-9_.])[+-]?)\d+(?:\.\d+)?(?:[eE][+-]?\d+)?%?)(?P<unit>[a-zA-Z]+)?"""
)
_SUB_VERSION_RE = re.compile(r"^[vV]\d+(?:\.\d+)+$|^\d+(?:\.\d+){2,}$")
_DOTTED_NUM_RE = re.compile(r"\d+(?:\.\d+)+")
_SUB_NUM_UNIT_RE = re.compile(
    r"^([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?%?)([a-zA-Z]+)?$"
)
_WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_\-']*")


class ToolDriftSeverity(StrEnum):
    """Severity classification for 3-way tool contract comparisons."""

    NONE = "NONE"
    WARN_NL_COSMETIC = "WARN_NL_COSMETIC"
    WARN_NL_CONTRACT_SHIFT = "WARN_NL_CONTRACT_SHIFT"
    CRITICAL_NL_CONTRACT_SHIFT = "CRITICAL_NL_CONTRACT_SHIFT"
    CRITICAL_WIRE_SCHEMA_DRIFT = "CRITICAL_WIRE_SCHEMA_DRIFT"
    CRITICAL_RETURN_SHAPE_DRIFT = "CRITICAL_RETURN_SHAPE_DRIFT"
    CRITICAL_TOOL_REMOVED = "CRITICAL_TOOL_REMOVED"
    WARN_TOOL_ADDED = "WARN_TOOL_ADDED"
    WARN_PROBE_ADDED = "WARN_PROBE_ADDED"
    WARN_PROBE_REMOVED = "WARN_PROBE_REMOVED"
    CRITICAL_PROBE_REMOVED = "CRITICAL_PROBE_REMOVED"

    @property
    def is_blocking(self) -> bool:
        """Return True if this severity must fail CI with EXIT_CONTRACT_MISMATCH (3)."""
        return self.value.startswith("CRITICAL_")


class NLContractDiff(BaseModel):
    """Structured result of the 2-stage deterministic NL tool-description guard."""

    model_config = ConfigDict(extra="forbid")

    changed: bool
    severity: ToolDriftSeverity
    critical_token_diffs: list[str] = Field(default_factory=list)
    token_jaccard: float = Field(ge=0.0, le=1.0)


class ToolContractDiff(BaseModel):
    """3-Way diff report for a single MCP or native tool."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str
    wire_schema_changed: bool = False
    nl_desc_changed: bool = False
    golden_probe_changed: bool = False
    probe_coverage_changed: bool = False
    nl_diff: NLContractDiff | None = None
    severity: ToolDriftSeverity = ToolDriftSeverity.NONE


class UnsafeProbeError(KeelCIError, ValueError):
    """Raised when a golden probe targets a potentially mutating tool outside a fixture."""


def compute_wire_schema_hash(
    input_schema: Mapping[str, Any],
    output_schema: Mapping[str, Any] | None = None,
    annotations: MCPAnnotations | Mapping[str, Any] | None = None,
) -> str:
    """Compute Axis 1 (``wire_schema_sha256``) over stripped structural schemas + annotations."""
    ann_dict: dict[str, Any]
    if isinstance(annotations, MCPAnnotations):
        ann_dict = annotations.model_dump(mode="json")
    elif annotations is not None:
        ann_dict = MCPAnnotations.model_validate(annotations).model_dump(mode="json")
    else:
        ann_dict = MCPAnnotations().model_dump(mode="json")

    payload: dict[str, Any] = {
        "inputSchema": strip_schema_prose(input_schema),
        "outputSchema": strip_schema_prose(output_schema) if output_schema is not None else None,
        "annotations": ann_dict,
    }
    return sha256_canonical(payload)


def extract_nl_descriptions(tool_def: Mapping[str, Any]) -> str:
    """Deterministically collect top-level and parameter-level natural-language descriptions."""
    parts: list[str] = []
    for top_key in ("title", "description"):
        val = tool_def.get(top_key)
        if isinstance(val, str) and val.strip():
            parts.append(f"{top_key}:{normalize_prose(val)}")

    def _walk_schema(node: Any, prefix: str) -> None:
        if not isinstance(node, Mapping):
            return
        for key in ("title", "description"):
            val = node.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(f"{prefix}.{key}:{normalize_prose(val)}")

        props = node.get("properties")
        if isinstance(props, Mapping):
            for prop_name in sorted(props.keys(), key=str):
                _walk_schema(props[prop_name], f"{prefix}.{prop_name}")

        pattern_props = node.get("patternProperties")
        if isinstance(pattern_props, Mapping):
            for pattern in sorted(pattern_props.keys(), key=str):
                _walk_schema(pattern_props[pattern], f"{prefix}.patternProperties[{pattern}]")

        for named_map_key in ("$defs", "definitions", "dependentSchemas"):
            named_map = node.get(named_map_key)
            if isinstance(named_map, Mapping):
                for entry_name in sorted(named_map.keys(), key=str):
                    _walk_schema(named_map[entry_name], f"{prefix}.{named_map_key}.{entry_name}")

        deps = node.get("dependencies")
        if isinstance(deps, Mapping):
            for dep_name in sorted(deps.keys(), key=str):
                dep_val = deps[dep_name]
                if isinstance(dep_val, Mapping):
                    _walk_schema(dep_val, f"{prefix}.dependencies.{dep_name}")

        for combinator in ("anyOf", "oneOf", "allOf", "prefixItems"):
            branches = node.get(combinator)
            if isinstance(branches, Sequence) and not isinstance(branches, (str, bytes, bytearray)):
                for idx, branch in enumerate(branches):
                    _walk_schema(branch, f"{prefix}.{combinator}[{idx}]")

        items = node.get("items")
        if isinstance(items, Mapping):
            _walk_schema(items, f"{prefix}[]")
        elif isinstance(items, Sequence) and not isinstance(items, (str, bytes, bytearray)):
            for idx, item_schema in enumerate(items):
                _walk_schema(item_schema, f"{prefix}[{idx}]")

        for subschema_key in (
            "additionalProperties",
            "not",
            "if",
            "then",
            "else",
            "contains",
            "propertyNames",
            "unevaluatedProperties",
        ):
            subschema = node.get(subschema_key)
            if isinstance(subschema, Mapping):
                _walk_schema(subschema, f"{prefix}.{subschema_key}")

    for schema_key in ("inputSchema", "outputSchema"):
        schema_val = tool_def.get(schema_key)
        if isinstance(schema_val, Mapping):
            _walk_schema(schema_val, schema_key)

    return " | ".join(parts)


def compute_nl_desc_hash(tool_def_or_text: Mapping[str, Any] | str) -> tuple[str, str]:
    """Compute Axis 2 (``nl_desc_sha256``) and return ``(digest, normalized_text)``."""
    text = (
        normalize_prose(tool_def_or_text)
        if isinstance(tool_def_or_text, str)
        else extract_nl_descriptions(tool_def_or_text)
    )
    return sha256_canonical({"nl_description": text}), text


def _normalize_nl_guard_text(text: str) -> str:
    """Normalize prose and curly apostrophes for NL guard tokenization only."""
    return normalize_prose(text).replace("\u2019", "'")


def _extract_critical_token_sequence(text: str) -> list[str]:
    """Extract ordered negations, modals, units, timezones, numbers/operators, and literals."""
    critical: list[str] = []
    normalized = _normalize_nl_guard_text(text)

    for match in _CRITICAL_SCANNER_RE.finditer(normalized):
        quoted = match.group("quoted")
        if quoted is not None:
            critical.append(f"literal:{quoted}")
            continue

        op = match.group("op")
        if op is not None:
            critical.append(f"num_or_op:{op}")
            continue

        version = match.group("version")
        if version is not None:
            critical.append(f"num_or_op:{version.lower()}")
            continue

        raw_word = match.group("word")
        if raw_word is not None:
            token = raw_word.lower().replace("'", "")
            is_known_compound = (
                token in NEGATION_AND_MODAL_TOKENS or token in UNIT_AND_TIMEZONE_TOKENS
            )
            if token in NEGATION_AND_MODAL_TOKENS:
                critical.append(f"neg_or_modal:{token}")
            if token in UNIT_AND_TIMEZONE_TOKENS:
                critical.append(f"unit_or_tz:{token}")
            if "-" in token or "_" in token:
                parts: list[str] = []
                for under_part in token.split("_"):
                    if not under_part:
                        continue
                    if _SUB_NUM_UNIT_RE.fullmatch(under_part):
                        parts.append(under_part)
                    else:
                        parts.extend(p for p in under_part.split("-") if p)
                for sub in parts:
                    if not sub or sub == token:
                        continue
                    if sub in NEGATION_AND_MODAL_TOKENS:
                        critical.append(f"neg_or_modal:{sub}")
                    if sub in UNIT_AND_TIMEZONE_TOKENS:
                        critical.append(f"unit_or_tz:{sub}")
                    if not is_known_compound:
                        if _SUB_VERSION_RE.fullmatch(sub):
                            critical.append(f"num_or_op:{sub}")
                        elif m_num := _SUB_NUM_UNIT_RE.fullmatch(sub):
                            critical.append(f"num_or_op:{m_num.group(1)}")
                            sub_unit = m_num.group(2)
                            if sub_unit is not None and sub_unit in UNIT_AND_TIMEZONE_TOKENS:
                                critical.append(f"unit_or_tz:{sub_unit}")
                        elif "." in sub:
                            for ver in _DOTTED_NUM_RE.findall(sub):
                                critical.append(f"num_or_op:{ver}")
            elif "." in token and not is_known_compound:
                for ver in _DOTTED_NUM_RE.findall(token):
                    critical.append(f"num_or_op:{ver}")
            continue

        num = match.group("num")
        if num is not None:
            critical.append(f"num_or_op:{num}")
            unit = match.group("unit")
            if unit is not None:
                unit_token = unit.lower()
                if unit_token in UNIT_AND_TIMEZONE_TOKENS:
                    critical.append(f"unit_or_tz:{unit_token}")
    return critical


def _extract_critical_tokens(text: str) -> set[str]:
    """Extract the unique set of critical tokens (for compatibility with set callers)."""
    return set(_extract_critical_token_sequence(text))


def _word_set(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(_normalize_nl_guard_text(text))}


def diff_nl_descriptions(
    old_text: str,
    new_text: str,
    *,
    cosmetic_jaccard_threshold: float = 0.85,
) -> NLContractDiff:
    """Run the 2-stage deterministic NL Contract Guard between two tool descriptions.

    Stage 1 checks whether any critical token (negation/modal, unit/timezone, numeric bound,
    or quoted literal) was added, removed, or reordered (catching clause/sentence swaps).
    Stage 2 uses token-Jaccard similarity on the remaining prose to separate harmless
    typo/formatting edits from scope shifts.
    """
    norm_old = normalize_prose(old_text)
    norm_new = normalize_prose(new_text)
    if norm_old == norm_new:
        return NLContractDiff(changed=False, severity=ToolDriftSeverity.NONE, token_jaccard=1.0)

    old_words = _word_set(norm_old)
    new_words = _word_set(norm_new)
    union = old_words | new_words
    jaccard = len(old_words & new_words) / len(union) if union else 1.0

    old_seq = _extract_critical_token_sequence(norm_old)
    new_seq = _extract_critical_token_sequence(norm_new)
    old_counts = Counter(old_seq)
    new_counts = Counter(new_seq)
    removed = sorted((old_counts - new_counts).elements())
    added = sorted((new_counts - old_counts).elements())

    if removed or added:
        diffs = [f"-{tok}" for tok in removed] + [f"+{tok}" for tok in added]
        return NLContractDiff(
            changed=True,
            severity=ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT,
            critical_token_diffs=diffs,
            token_jaccard=round(jaccard, 4),
        )

    if old_seq != new_seq:
        return NLContractDiff(
            changed=True,
            severity=ToolDriftSeverity.CRITICAL_NL_CONTRACT_SHIFT,
            critical_token_diffs=[f"~order:{' '.join(old_seq)} -> {' '.join(new_seq)}"],
            token_jaccard=round(jaccard, 4),
        )

    severity = (
        ToolDriftSeverity.WARN_NL_COSMETIC
        if jaccard >= cosmetic_jaccard_threshold
        else ToolDriftSeverity.WARN_NL_CONTRACT_SHIFT
    )
    return NLContractDiff(
        changed=True,
        severity=severity,
        critical_token_diffs=[],
        token_jaccard=round(jaccard, 4),
    )


class _JsonPathWildcard:
    pass


_JSONPATH_WILDCARD = _JsonPathWildcard()


def _parse_jsonpath_segments(path: str) -> list[str | int | _JsonPathWildcard]:
    cleaned = path.strip()
    if cleaned == "$":
        return []
    if cleaned.startswith("$."):
        cleaned = cleaned[2:]
    elif cleaned.startswith("$["):
        cleaned = cleaned[1:]
    segments: list[str | int | _JsonPathWildcard] = []
    for part in cleaned.split("."):
        if not part:
            continue
        bracket_pos = part.find("[")
        if bracket_pos == -1:
            segments.append(part)
            continue
        key_part = part[:bracket_pos]
        if key_part:
            segments.append(key_part)
        rest = part[bracket_pos:]
        pos = 0
        while pos < len(rest):
            if rest[pos] != "[":
                segments.append(rest[pos:])
                break
            close = rest.find("]", pos + 1)
            if close == -1:
                segments.append(rest[pos:])
                break
            inner = rest[pos + 1 : close].strip()
            if inner == "*":
                segments.append(_JSONPATH_WILDCARD)
            else:
                try:
                    segments.append(int(inner))
                except ValueError:
                    segments.append(f"[{inner}]")
            pos = close + 1
    return segments


def _scrub_segments(obj: Any, segments: Sequence[str | int | _JsonPathWildcard]) -> Any:
    if not segments:
        return "<VOLATILE>"
    head, *tail = segments
    if isinstance(head, _JsonPathWildcard) and isinstance(obj, list):
        return [_scrub_segments(item, tail) for item in obj]
    if isinstance(head, int) and isinstance(obj, list):
        if -len(obj) <= head < len(obj):
            updated_list = list(obj)
            idx = head if head >= 0 else len(obj) + head
            updated_list[idx] = _scrub_segments(updated_list[idx], tail)
            return updated_list
        return obj
    if isinstance(head, str) and isinstance(obj, Mapping) and head in obj:
        updated = dict(obj)
        updated[head] = _scrub_segments(updated[head], tail)
        return updated
    return obj


def scrub_volatile_jsonpaths(payload: Any, volatile_jsonpaths: Sequence[str]) -> Any:
    """Replace declared volatile JSONPaths (e.g., ``$.meta.request_id``, ``$.items[*].ts``)."""
    current = payload
    for jp in volatile_jsonpaths:
        segments = _parse_jsonpath_segments(jp)
        if segments:
            current = _scrub_segments(current, segments)
    return current


def _infer_value_ast(value: Any) -> Any:
    """Infer a deterministic structural type AST (keys, primitive types, array type unions)."""
    if value == "<VOLATILE>":
        return "volatile"
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, Mapping):
        sorted_items = sorted(
            value.items(),
            key=lambda kv: (str(kv[0]), type(kv[0]).__qualname__),
        )
        return {str(k): _infer_value_ast(v) for k, v in sorted_items}
    if isinstance(value, list):
        if not value:
            return {"array_of": []}
        elem_asts = [_infer_value_ast(item) for item in value]
        # Deduplicate element shapes canonically to form a deterministic type union.
        seen: dict[str, Any] = {}
        for ast in elem_asts:
            key = sha256_canonical(ast)
            seen[key] = ast
        ordered_union = [seen[k] for k in sorted(seen.keys())]
        return {"array_of": ordered_union}
    return f"unknown:{type(value).__name__}"


def infer_return_shape_ast(
    response: Mapping[str, Any],
    volatile_jsonpaths: Sequence[str] = (),
) -> dict[str, Any]:
    """Infer the return-shape AST of an MCP ``tools/call`` response.

    Prefers MCP ``structuredContent`` when present; otherwise parses JSON inside ``content[]``
    text blocks when valid JSON, falling back to text block shape.
    """
    is_error = bool(response.get("isError", False))
    if "structuredContent" in response and response["structuredContent"] is not None:
        scrubbed = scrub_volatile_jsonpaths(response["structuredContent"], volatile_jsonpaths)
        return {
            "source": "structuredContent",
            "isError": is_error,
            "shape": _infer_value_ast(scrubbed),
        }

    content = response.get("content")
    if isinstance(content, list):
        block_shapes: list[Any] = []
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "text":
                raw_text = str(block.get("text", ""))
                try:
                    parsed = json.loads(raw_text)
                except json.JSONDecodeError:
                    block_shapes.append({"type": "text", "format": "plain_str"})
                else:
                    scrubbed = scrub_volatile_jsonpaths(parsed, volatile_jsonpaths)
                    block_shapes.append({"type": "text_json", "shape": _infer_value_ast(scrubbed)})
            else:
                scrubbed_block = scrub_volatile_jsonpaths(block, volatile_jsonpaths)
                block_shapes.append(_infer_value_ast(scrubbed_block))
        return {"source": "content", "isError": is_error, "blocks": block_shapes}

    scrubbed = scrub_volatile_jsonpaths(response, volatile_jsonpaths)
    return {"source": "raw", "isError": is_error, "shape": _infer_value_ast(scrubbed)}


def compute_golden_probe_hash(
    response: Mapping[str, Any],
    *,
    annotations: MCPAnnotations | None = None,
    probe_mode: str = "read_only_sandbox",
    volatile_jsonpaths: Sequence[str] = (),
) -> str:
    """Compute Axis 3 (``golden_probe_sha256``), enforcing read-only safety on live probes."""
    if probe_mode != "fixture_server":
        if annotations is None or annotations.readOnlyHint is not True:
            raise UnsafeProbeError(
                "Refusing live golden probe on tool without MCP annotations.readOnlyHint=True "
                "(use mode='fixture_server' against an isolated local fixture instead)."
            )
        if annotations.destructiveHint is True:
            raise UnsafeProbeError("Refusing live golden probe on tool with destructiveHint=True.")

    ast = infer_return_shape_ast(response, volatile_jsonpaths=volatile_jsonpaths)
    return sha256_canonical(ast)


def _index_tools_by_name(
    tools: Sequence[ToolSpec],
    *,
    role: str,
) -> dict[str, ToolSpec]:
    indexed: dict[str, ToolSpec] = {}
    for tool in tools:
        if tool.name in indexed:
            raise ValueError(f"Duplicate {role} tool.name in diff_tool_contracts: {tool.name!r}")
        indexed[tool.name] = tool
    return indexed


def diff_tool_contracts(
    baseline_tools: Sequence[ToolSpec],
    candidate_tools: Sequence[ToolSpec],
    *,
    strict_probes: bool = True,
) -> list[ToolContractDiff]:
    """Compare baseline vs. candidate tool lists across all 3 contract axes."""
    base_map = _index_tools_by_name(baseline_tools, role="baseline")
    cand_map = _index_tools_by_name(candidate_tools, role="candidate")
    all_names = sorted(set(base_map) | set(cand_map))
    diffs: list[ToolContractDiff] = []

    for name in all_names:
        base = base_map.get(name)
        cand = cand_map.get(name)
        if base is not None and cand is None:
            diffs.append(
                ToolContractDiff(
                    tool_name=name,
                    wire_schema_changed=True,
                    severity=ToolDriftSeverity.CRITICAL_TOOL_REMOVED,
                )
            )
            continue
        if base is None and cand is not None:
            diffs.append(
                ToolContractDiff(
                    tool_name=name,
                    severity=ToolDriftSeverity.WARN_TOOL_ADDED,
                )
            )
            continue

        assert base is not None and cand is not None
        wire_changed = base.contract.wire_schema_sha256 != cand.contract.wire_schema_sha256
        nl_changed = base.contract.nl_desc_sha256 != cand.contract.nl_desc_sha256
        base_probe = base.contract.golden_probe_sha256
        cand_probe = cand.contract.golden_probe_sha256
        probe_changed = (
            base_probe is not None and cand_probe is not None and base_probe != cand_probe
        )
        probe_added = base_probe is None and cand_probe is not None
        probe_removed = base_probe is not None and cand_probe is None
        probe_coverage_changed = probe_added or probe_removed

        nl_diff: NLContractDiff | None = None
        if nl_changed:
            if base.nl_description_snapshot or cand.nl_description_snapshot:
                nl_diff = diff_nl_descriptions(
                    base.nl_description_snapshot, cand.nl_description_snapshot
                )
            else:
                nl_diff = NLContractDiff(
                    changed=True,
                    severity=ToolDriftSeverity.WARN_NL_CONTRACT_SHIFT,
                    token_jaccard=0.0,
                )

        # Pick the highest-priority severity across all 3 axes.
        severity = ToolDriftSeverity.NONE
        if wire_changed:
            severity = ToolDriftSeverity.CRITICAL_WIRE_SCHEMA_DRIFT
        elif probe_changed:
            severity = ToolDriftSeverity.CRITICAL_RETURN_SHAPE_DRIFT
        elif probe_removed and strict_probes:
            severity = ToolDriftSeverity.CRITICAL_PROBE_REMOVED
        elif nl_diff is not None and nl_diff.changed:
            severity = nl_diff.severity
        elif nl_changed:
            severity = ToolDriftSeverity.WARN_NL_CONTRACT_SHIFT
        elif probe_removed:
            severity = ToolDriftSeverity.WARN_PROBE_REMOVED
        elif probe_added:
            severity = ToolDriftSeverity.WARN_PROBE_ADDED

        if wire_changed or nl_changed or probe_changed or probe_coverage_changed:
            diffs.append(
                ToolContractDiff(
                    tool_name=name,
                    wire_schema_changed=wire_changed,
                    nl_desc_changed=nl_changed,
                    golden_probe_changed=probe_changed,
                    probe_coverage_changed=probe_coverage_changed,
                    nl_diff=nl_diff,
                    severity=severity,
                )
            )
    return diffs
