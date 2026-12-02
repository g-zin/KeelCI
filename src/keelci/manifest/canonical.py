"""RFC 8785 (JCS) deterministic JSON canonicalization, SHA-256 hashing, and schema normalization."""

from __future__ import annotations

import hashlib
import json
import math
import os
import unicodedata
from collections.abc import Mapping, Sequence
from decimal import Context
from pathlib import Path
from typing import Any

from keelci.protocols import KeelCIError

PROSE_SCHEMA_KEYWORDS: frozenset[str] = frozenset(
    {"description", "title", "$comment", "examples", "default_description"}
)
_NAMED_SCHEMA_MAPS: frozenset[str] = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
)
_IGNORED_PATH_DIRS: frozenset[str] = frozenset(
    {".git", "__pycache__", ".pytest_cache", ".mypy_cache"}
)
_JCS_DECIMAL_CTX = Context(prec=64)


class CanonicalizationError(KeelCIError, ValueError):
    """Raised when a value cannot be canonically represented per RFC 8785 (e.g., NaN/Inf)."""


def _utf16_sort_key(key: str) -> bytes:
    """RFC 8785 §3.2.3 sorts object property names by UTF-16 code units."""
    return key.encode("utf-16-be")


def _encode_jcs(value: Any) -> str:
    """Serialize a JSON-compatible Python value into an RFC 8785 canonical JSON string."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise CanonicalizationError(f"RFC 8785 forbids non-finite floats: {value!r}")
        if value == 0.0:
            return "0"
        # RFC 8785 §3.2.2.3 (ECMA-262 Number.prototype.toString):
        # fixed-point decimal notation is required for 1e-6 <= |x| < 1e21.
        if 1e-6 <= abs(value) < 1e21:
            dec = _JCS_DECIMAL_CTX.create_decimal(repr(value)).normalize(_JCS_DECIMAL_CTX)
            return format(dec, "f")
        rendered = repr(value)
        if "e" in rendered or "E" in rendered:
            mantissa, exp = rendered.lower().split("e", 1)
            sign = exp[0] if exp[0] in "+-" else "+"
            digits = exp[1:] if exp[0] in "+-" else exp
            digits = digits.lstrip("0") or "0"
            return f"{mantissa}e{sign}{digits}"
        return rendered
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    if isinstance(value, Mapping):
        str_items: list[tuple[str, Any]] = []
        for k, v in value.items():
            if not isinstance(k, str):
                raise CanonicalizationError(
                    f"RFC 8785 requires string object keys, got {type(k).__name__}: {k!r}"
                )
            str_items.append((k, v))
        items = sorted(str_items, key=lambda kv: _utf16_sort_key(kv[0]))
        encoded_pairs = [
            f"{json.dumps(k, ensure_ascii=False, allow_nan=False)}:{_encode_jcs(v)}"
            for k, v in items
        ]
        return "{" + ",".join(encoded_pairs) + "}"
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return "[" + ",".join(_encode_jcs(item) for item in value) + "]"
    raise CanonicalizationError(f"Unsupported type for RFC 8785 canonicalization: {type(value)!r}")


def canonical_json_str(value: Any) -> str:
    """Return the RFC 8785 canonical JSON string for ``value``."""
    return _encode_jcs(value)


def canonical_json_bytes(value: Any) -> bytes:
    """Return the UTF-8 encoded RFC 8785 canonical JSON bytes for ``value``."""
    return _encode_jcs(value).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Return a ``sha256:<hex>`` digest for raw bytes."""
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def sha256_canonical(value: Any) -> str:
    """Return a ``sha256:<hex>`` digest over the RFC 8785 canonical encoding of ``value``."""
    return sha256_bytes(canonical_json_bytes(value))


def normalize_prose(text: str) -> str:
    """Normalize natural-language text via Unicode NFC and collapsed whitespace."""
    nfc = unicodedata.normalize("NFC", text)
    return " ".join(nfc.split())


def _is_json_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _validate_no_non_string_keys(value: Any) -> None:
    """Reject non-string mapping keys anywhere inside literal JSON schema values."""
    if isinstance(value, Mapping):
        for k, v in value.items():
            if not isinstance(k, str):
                raise CanonicalizationError(
                    f"RFC 8785 requires string object keys, got {type(k).__name__}: {k!r}"
                )
            _validate_no_non_string_keys(v)
    elif _is_json_sequence(value):
        for item in value:
            _validate_no_non_string_keys(item)


def _strip_schema_node(node: Any, *, is_named_map: bool = False) -> Any:
    """Recursively strip schema-keyword prose while preserving named map entries."""
    if isinstance(node, Mapping):
        cleaned: dict[str, Any] = {}
        if is_named_map:
            for k, v in node.items():
                if not isinstance(k, str):
                    raise CanonicalizationError(
                        f"RFC 8785 requires string object keys, got {type(k).__name__}: {k!r}"
                    )
                cleaned[k] = _strip_schema_node(v, is_named_map=False)
            return cleaned

        for k, v in node.items():
            if not isinstance(k, str):
                raise CanonicalizationError(
                    f"RFC 8785 requires string object keys, got {type(k).__name__}: {k!r}"
                )
            if k in PROSE_SCHEMA_KEYWORDS:
                continue
            if k in ("default", "const"):
                _validate_no_non_string_keys(v)
                cleaned[k] = v
            elif k in _NAMED_SCHEMA_MAPS and isinstance(v, Mapping):
                cleaned[k] = _strip_schema_node(v, is_named_map=True)
            elif k == "dependencies" and isinstance(v, Mapping):
                deps: dict[str, Any] = {}
                for dep_k, dep_v in v.items():
                    if not isinstance(dep_k, str):
                        raise CanonicalizationError(
                            "RFC 8785 requires string object keys, "
                            f"got {type(dep_k).__name__}: {dep_k!r}"
                        )
                    if _is_json_sequence(dep_v):
                        deps[dep_k] = sorted({str(item) for item in dep_v})
                    else:
                        deps[dep_k] = _strip_schema_node(dep_v, is_named_map=False)
                cleaned[k] = deps
            elif k == "dependentRequired" and isinstance(v, Mapping):
                dep_req: dict[str, Any] = {}
                for dep_k, dep_v in v.items():
                    if not isinstance(dep_k, str):
                        raise CanonicalizationError(
                            "RFC 8785 requires string object keys, "
                            f"got {type(dep_k).__name__}: {dep_k!r}"
                        )
                    if _is_json_sequence(dep_v):
                        dep_req[dep_k] = sorted({str(item) for item in dep_v})
                    else:
                        dep_req[dep_k] = _strip_schema_node(dep_v, is_named_map=False)
                cleaned[k] = dep_req
            elif k == "required" and _is_json_sequence(v):
                cleaned[k] = sorted({str(item) for item in v})
            elif k == "enum" and _is_json_sequence(v):
                deduped = {canonical_json_str(item): item for item in v}
                cleaned[k] = [deduped[ck] for ck in sorted(deduped)]
            else:
                cleaned[k] = _strip_schema_node(v, is_named_map=False)
        return cleaned
    if _is_json_sequence(node):
        return [_strip_schema_node(item, is_named_map=False) for item in node]
    return node


def strip_schema_prose(schema: Any) -> Any:
    """Recursively strip prose keywords from a JSON Schema and normalize set-like arrays.

    Strips ``description``, ``title``, ``$comment``, ``examples``, ``default_description``
    at JSON Schema keyword positions (while preserving identically named keys inside
    ``properties``, ``patternProperties``, ``$defs``, ``definitions``,
    ``dependentSchemas``, ``dependentRequired``, and ``dependencies``) so
    ``wire_schema_sha256`` only changes when wire contracts change.
    Also sorts ``required`` and deduplicates/sorts ``enum`` canonically.
    """
    return _strip_schema_node(schema, is_named_map=False)


def sha256_path(path: Path) -> str:
    """Compute a deterministic content digest for a single file or directory tree.

    Directory hashing collects ``{"path": "<rel_posix_path>", "sha256": "sha256:<hex>"}``
    records sorted by POSIX ``"path"`` and returns ``sha256_canonical(entries)``, skipping
    ``.git``, ``__pycache__``, ``.pytest_cache``, and ``.mypy_cache`` directories.
    """
    if not path.exists():
        raise FileNotFoundError(f"Cannot hash missing path: {path}")
    if path.is_file():
        return sha256_bytes(path.read_bytes())

    entries: list[dict[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_PATH_DIRS)
        dir_path = Path(dirpath)
        for filename in filenames:
            if filename in _IGNORED_PATH_DIRS:
                continue
            child = dir_path / filename
            if not child.is_file():
                continue
            rel = child.relative_to(path)
            entries.append({"path": rel.as_posix(), "sha256": sha256_bytes(child.read_bytes())})
    entries.sort(key=lambda entry: entry["path"])
    return sha256_canonical(entries)
